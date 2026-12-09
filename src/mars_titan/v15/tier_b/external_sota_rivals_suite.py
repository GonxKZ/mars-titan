"""V15 Tier B Add-On: External International SOTA Rivals Benchmark Suite & Victory Gate.

Clean-room, adversarially hardened external international SOTA benchmark harness grounded in
``docs/research/v15_carbon_arch_sota_killer_blueprint.md`` (``§3.1–§3.2``, ``#2242``) for
apples-to-apples head-to-head certification on Rung 1 (``1y GB10``), Rung 2 (``~4y+ GB10``),
and Rung 3 (``RTX PRO 6000 Blackwell sm_120``) under identical data, executable ``H_O2O``
(``HorizonSlot12 = 7``), dated venue costs, and frozen ``B7`` 45 metrics.

Strictly enforces all non-negotiable V15 invariants:
1. **External Benchmark Role ONLY (Zero 6th Family):** Canonical families remain strictly
   ``("F1", "F2", "F3", "F4", "F5")``. Every rival carries ``role="EXTERNAL_SOTA_BENCHMARK"``
   and ``is_canonical_family=False``.
2. **Pure IEEE-754 ``FP32`` ``nn.Parameter``s + Upward ``FP64`` Reductions (``#1934``):**
   Rejects sub-FP32 dtypes (``FP16``, ``BF16``, ``FP8``), non-FP32 neural parameters/inputs,
   active ``autocast``, ``allow_tf32=True`` (both matmul and cuDNN), non-``"highest"`` matmul
   precision, non-IEEE ``fp32_precision``, and non-FP32 ``grad_output`` in ``backward()``
   fail-closed via ``PrecisionPolicyViolationError``.
3. **Strict Causality (``0.000e+00`` Future Drift) & ``FM-8`` Isolation (``0.000e+00`` Bleed):**
   Zero future lookahead (even under future ``NaN`` injection) and zero cross-market bleed
   (even under ``1e6`` and ``NaN`` other-market injection). Honest ``ERA_ABSENT (-1)`` masking.
4. **Strict ``Kronos`` Pretrain-Cutoff Quarantine (``2024-06-30``):**
   Official ``NeoQuasar/Kronos`` weights were pretrained through June 2024
   (``arXiv:2508.02739``). ``KronosQuarantineGuard`` programmatically blocks ``EXT-KRONOS``
   on any timestamp ``< 2024-07-01T00:00:00Z`` (all of Mode A and early Mode B
   ``2024-01..2024-06``) with ``PretrainContaminationError(ValueError)``.
5. **6 Clean Mode-A International SOTA Rivals (Strong, Non-Strawman):**
   - ``EXT-1``: ``PurgedGBDTExternalAdapter`` (wraps frozen ``B1`` ``PurgedGBDTResidualTeacher``)
   - ``EXT-2``: ``TabMRealMLPExternalRival`` (``TabM`` ICLR 2025 + ``RealMLP`` NeurIPS 2024)
   - ``EXT-3``: ``MasterAAAI24ExternalRival`` (Li et al. AAAI 2024 ``MASTER``)
   - ``EXT-4``: ``PatchTSTExternalRival`` (Nie et al. ICLR 2023 ``PatchTST``)
   - ``EXT-5``: ``ITransformerExternalRival`` (Liu et al. ICLR 2024 ``iTransformer``)
   - ``EXT-6``: ``DLinearExternalRival`` (Zeng et al. AAAI 2023, strictly left-aligned causal MA)
6. **``ExternalSotaVictoryGate`` (``K_total = 51``):**
   Evaluates head-to-head superiority of a canonical ``F1–F5`` winner against ALL 6 external
   SOTA rivals simultaneously via ``DSR(K=51) >= 0.95``, embargoed ``CSCV PBO < 0.20``,
   Hansen ``SPA p < 0.05`` & Romano-Wolf ``StepM p_adj < 0.05`` vs ALL ``6/6`` rivals (on
   both ``net_returns_2x`` and ``CRPS_mix``), ``0/6`` external rivals surviving in
   ``MCS_95%``, ``delta_sharpe_2x >= +0.30``, ``crps_skill >= +1.5%``, optional extended
   blueprint ``§3.2`` gates, and exact SHA-256 verdict digest.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
import math
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torch import Tensor, nn

from mars_titan.evaluation.predictive_ability import (
    diebold_mariano,
    model_confidence_set,
)
from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_19Q_TAUS,
    CANONICAL_19Q_WEIGHTS,
    NS_PER_DAY,
    HorizonSlot12,
)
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
    dsr_dependent_bootstrap,
    dsr_ls,
    effective_trials_from_correlation,
    hansen_spa_test,
    lo_2002_sharpe,
    romano_wolf_stepm,
)
from mars_titan.v15.tier_b.gbdt_neural_residual import (
    FoldPurgeReceipt,
    PurgedGBDTOOFResult,
    PurgedGBDTResidualTeacher,
    PurgedGBDTTeacherConfig,
    fp64_safe_rmsnorm,
    realmlp_smooth_clip,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    LEGAL_FM8_PARTITION_IDS,
)
from mars_titan.v15.tier_b.unified_2dataset_tape import (
    _exchange_session_open_close_ns,
    as_checked_int64_1d,
    coerce_data_mode,
    coerce_instrument_type,
    coerce_market_id,
    compute_fm8_partition_codes,
    enforce_mode_a_timestamps,
    resolve_exchange_session_ordinals,
)

if TYPE_CHECKING:
    from mars_titan.v15.tier_b.metrics_45_autosize_audit import MetricEvaluationRecord

CANONICAL_FIVE_FAMILIES: Final[tuple[str, ...]] = ("F1", "F2", "F3", "F4", "F5")
FM8_INSTRUMENT_STRIDE: Final[int] = 16


def _iter_fp32_precision_knobs() -> tuple[tuple[str, Any], ...]:
    """Return all PyTorch ``fp32_precision`` backend objects available in this runtime."""
    backends = torch.backends
    knobs: list[tuple[str, Any]] = [("backends", backends)]
    mkldnn_be = getattr(backends, "mkldnn", None)
    if mkldnn_be is not None:
        knobs.append(("mkldnn", mkldnn_be))
        for sub in ("matmul", "conv", "rnn"):
            so = getattr(mkldnn_be, sub, None)
            if so is not None:
                knobs.append((f"mkldnn.{sub}", so))
    cuda_be = getattr(backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        knobs.append(("cuda.matmul", matmul_be))
    cudnn_be = getattr(backends, "cudnn", None)
    if cudnn_be is not None:
        knobs.append(("cudnn", cudnn_be))
        for sub in ("conv", "rnn"):
            so = getattr(cudnn_be, sub, None)
            if so is not None:
                knobs.append((f"cudnn.{sub}", so))
    return tuple(knobs)


# P0-5: Do NOT mutate torch.backends.cudnn.allow_tf32 at module import time; callers invoke
# enforce_strict_ieee_fp32() explicitly at runtime entrypoints.

__all__ = [
    "CANONICAL_19Q_TAUS",
    "CANONICAL_19Q_WEIGHTS",
    "CANONICAL_EXTERNAL_RIVAL_IDS",
    "CANONICAL_EXTERNAL_TRIALS_K",
    "CANONICAL_FIVE_FAMILIES",
    "CANONICAL_INTERNAL_TRIALS_K",
    "CANONICAL_K_TOTAL",
    "EXTERNAL_RIVAL_ROLE",
    "H_O2O_HORIZON_SLOT",
    "KRONOS_EARLIEST_CLEAN_DATE",
    "KRONOS_EARLIEST_CLEAN_TS_NS",
    "KRONOS_OFFICIAL_COMMIT",
    "KRONOS_PRETRAIN_CUTOFF_INCLUSIVE_TS_NS",
    "KRONOS_PRETRAIN_DATA_END_DATE",
    "NUM_CANONICAL_QUANTILES",
    "QUARANTINED_KRONOS_RIVAL_ID",
    "SCHEMA_VERSION",
    "STRICT_FP32_PRECISION_POLICY",
    "CandidateSeriesInput",
    "CausalLeftMovingAverage",
    "DLinearExternalConfig",
    "DLinearExternalRival",
    "EmbargoedCSCVPBOResult",
    "ExternalRivalMetadata",
    "ExternalRivalSeriesInput",
    "ExternalSotaRivalRegistry",
    "ExternalSotaVictoryGate",
    "ExternalSotaVictoryGateConfig",
    "ExternalSotaVictoryVerdict",
    "ITransformerExternalConfig",
    "ITransformerExternalRival",
    "KronosQuarantineGuard",
    "KronosQuarantineReceipt",
    "MasterAAAI24ExternalConfig",
    "MasterAAAI24ExternalRival",
    "MonotoneQuantile19Head",
    "OutputMode",
    "PatchTSTExternalConfig",
    "PatchTSTExternalRival",
    "PeriodicNumericalEmbedding",
    "PrecisionPolicyViolationError",
    "PretrainContaminationError",
    "PurgedGBDTExternalAdapter",
    "PurgedGBDTExternalConfig",
    "PurgedGBDTExternalOOFOutput",
    "PurgedGBDTExternalPredictOutput",
    "RivalPairwiseComparison",
    "StrictIEEEFP32AutogradGuard",
    "TabMBatchEnsembleLinear",
    "TabMRealMLPExternalConfig",
    "TabMRealMLPExternalRival",
    "assert_strict_ieee_fp32_runtime",
    "causal_scale_only_rms_normalize",
    "compute_embargoed_cscv_pbo_fp64",
    "enforce_strict_ieee_fp32",
    "extract_point_prediction",
    "strict_fp32_backward",
    "to_b7_panel_inputs",
]

# ---------------------------------------------------------------------------
# Canonical Constants & Role Locks
# ---------------------------------------------------------------------------

SCHEMA_VERSION: str = "v15.external_sota_rivals_suite.1"
EXTERNAL_RIVAL_ROLE: Literal["EXTERNAL_SOTA_BENCHMARK"] = "EXTERNAL_SOTA_BENCHMARK"
STRICT_FP32_PRECISION_POLICY: str = "ieee_fp32_strict_fp64_reductions"

CANONICAL_INTERNAL_TRIALS_K: int = 44
CANONICAL_EXTERNAL_TRIALS_K: int = 7  # EXT-1..EXT-6 (EXT-5 logs both iTransformer & MambaStock)
CANONICAL_K_TOTAL: int = CANONICAL_INTERNAL_TRIALS_K + CANONICAL_EXTERNAL_TRIALS_K  # 51

CANONICAL_EXTERNAL_RIVAL_IDS: tuple[str, ...] = (
    "EXT-1",
    "EXT-2",
    "EXT-3",
    "EXT-4",
    "EXT-5",
    "EXT-6",
)
QUARANTINED_KRONOS_RIVAL_ID: str = "EXT-KRONOS"

# Kronos pretrain corpus extends through 2024-06-30 (Shi et al., AAAI 2026, arXiv:2508.02739;
# verified in src/mars_titan/models/rivals_v13/kronos.py:45 PRETRAIN_DATA_END = "2024-06").
KRONOS_PRETRAIN_DATA_END_DATE: str = "2024-06-30"
KRONOS_EARLIEST_CLEAN_DATE: str = "2024-07-01"
KRONOS_EARLIEST_CLEAN_TS_NS: int = 1_719_792_000_000_000_000  # 2024-07-01T00:00:00Z
KRONOS_PRETRAIN_CUTOFF_INCLUSIVE_TS_NS: int = KRONOS_EARLIEST_CLEAN_TS_NS - 1
KRONOS_OFFICIAL_COMMIT: str = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"

NUM_CANONICAL_QUANTILES: int = len(CANONICAL_19Q_TAUS)  # 19
_MEDIAN_Q_IDX: int = 9  # CANONICAL_19Q_TAUS[9] == 0.50
if not (NUM_CANONICAL_QUANTILES == 19 and CANONICAL_19Q_TAUS[_MEDIAN_Q_IDX] == 0.50):
    raise RuntimeError(
        "Canonical 19-quantile invariant violated: "
        f"NUM_CANONICAL_QUANTILES={NUM_CANONICAL_QUANTILES}"
    )

H_O2O_HORIZON_SLOT: int = int(HorizonSlot12.H_O2O)  # 7
_MAX_VALID_TS_NS_EXCLUSIVE: int = 1 << 62
_MCS_CONSTANT_REL_TOL: float = float(64.0 * np.finfo(np.float64).eps)
_Z_19Q_FP64: np.ndarray = np.asarray(stats.norm.ppf(CANONICAL_19Q_TAUS), dtype=np.float64)
_Z_19Q_FP64.setflags(write=False)
_GAUSS_GAP_LO_INIT: np.ndarray = np.diff(_Z_19Q_FP64[: _MEDIAN_Q_IDX + 1])[::-1].copy()
_GAUSS_GAP_HI_INIT: np.ndarray = np.diff(_Z_19Q_FP64[_MEDIAN_Q_IDX:]).copy()
_EPOCH_DATE: dt.date = dt.date(1970, 1, 1)

OutputMode = Literal["quantiles_19", "point"]


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions
# ---------------------------------------------------------------------------


class PretrainContaminationError(ValueError):
    """Raised fail-closed when a pretrained external rival overlaps evaluation timestamps."""


class PrecisionPolicyViolationError(ValueError):
    """Raised fail-closed on any violation of V15 #1934 pure IEEE-754 FP32 discipline."""


# ---------------------------------------------------------------------------
# Strict #1934 Precision Runtime & Autograd Guards
# ---------------------------------------------------------------------------


def enforce_strict_ieee_fp32() -> None:
    """Explicitly configure PyTorch runtime flags (new + legacy APIs) for IEEE-754 FP32 (#1934)."""
    torch.set_default_dtype(torch.float32)
    # Reset new PyTorch 2.14 fp32_precision knobs first, then align legacy setters directly
    # (never via hasattr()/dir(), since PyTorch 2.14 backend modules expose custom properties
    # whose getters can raise mixed-API RuntimeError and omit names from dir()).
    for _, obj in _iter_fp32_precision_knobs():
        try:
            obj.fp32_precision = "ieee"
        except AttributeError:
            continue
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None:
        try:
            if bool(mkldnn_be.allow_tf32):
                mkldnn_be.allow_tf32 = False
        except (AttributeError, RuntimeError):
            try:
                mkldnn_be.fp32_precision = "ieee"
            except AttributeError:
                _ = mkldnn_be
    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        try:
            matmul_be.allow_tf32 = False
        except AttributeError:
            _ = matmul_be
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        try:
            cudnn_be.allow_tf32 = False
        except AttributeError:
            _ = cudnn_be
    torch.set_float32_matmul_precision("highest")


def assert_strict_ieee_fp32_runtime(device: torch.device | None = None) -> None:
    """Fail closed on active autocast, TF32, MKLDNN BF16, mixed precision, or sub-FP32 default."""
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise PrecisionPolicyViolationError(
            "V15 #1934 precision violation: active mixed-precision autocast context is forbidden; "
            "pure IEEE FP32 is mandatory."
        )
    if device is not None and device.type not in ("cpu", "cuda"):
        if torch.is_autocast_enabled(device.type):
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: active autocast on device {device.type!r}."
            )

    default_dt = torch.get_default_dtype()
    if default_dt not in (torch.float32, torch.float64):
        raise PrecisionPolicyViolationError(
            "V15 #1934 precision violation: default dtype must be IEEE FP32/FP64, "
            f"got {default_dt}."
        )

    # Check ALL PyTorch 2.14 fp32_precision knobs FIRST (safe against mixed-API RuntimeError!).
    knob_vals: dict[str, str] = {}
    for kname, obj in _iter_fp32_precision_knobs():
        raw_val = getattr(obj, "fp32_precision", None)
        if raw_val is not None:
            norm = str(raw_val).lower()
            knob_vals[kname] = norm
            if norm not in ("ieee", "none"):
                raise PrecisionPolicyViolationError(
                    f"V15 #1934 precision violation: torch.backends.{kname}.fp32_precision="
                    f"{raw_val!r} is forbidden; pure IEEE FP32 is mandatory."
                )

    # Check legacy getters whenever the corresponding new knob is not already locked to 'ieee',
    # converting any PyTorch 2.14 mixed-API RuntimeError into PrecisionPolicyViolationError.
    matmul_new_ieee = (
        knob_vals.get("cuda.matmul") == "ieee"
        and knob_vals.get("mkldnn.matmul", "ieee") == "ieee"
        and knob_vals.get("mkldnn", "ieee") in ("ieee", "none")
    )
    if not matmul_new_ieee:
        try:
            matmul_prec = torch.get_float32_matmul_precision()
        except RuntimeError as exc:
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: ambiguous/mixed matmul precision state ({exc})"
            ) from exc
        if matmul_prec != "highest":
            raise PrecisionPolicyViolationError(
                "V15 #1934 precision violation: float32_matmul_precision must be 'highest', "
                f"got {matmul_prec!r}."
            )

    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None and knob_vals.get("cuda.matmul") != "ieee":
        try:
            tf32_mm = bool(getattr(matmul_be, "allow_tf32", False))
        except RuntimeError as exc:
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: mixed cuda.matmul TF32 state ({exc})"
            ) from exc
        if tf32_mm:
            raise PrecisionPolicyViolationError(
                "V15 #1934 precision violation: torch.backends.cuda.matmul.allow_tf32=True "
                "is forbidden; pure IEEE FP32 is mandatory."
            )

    cudnn_new_ieee = (
        knob_vals.get("cudnn") == "ieee"
        and knob_vals.get("cudnn.conv") == "ieee"
        and knob_vals.get("cudnn.rnn") == "ieee"
    )
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None and not cudnn_new_ieee:
        try:
            tf32_cd = bool(getattr(cudnn_be, "allow_tf32", False))
        except RuntimeError as exc:
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: mixed cudnn TF32 state ({exc})"
            ) from exc
        if tf32_cd:
            raise PrecisionPolicyViolationError(
                "V15 #1934 precision violation: torch.backends.cudnn.allow_tf32=True "
                "is forbidden; pure IEEE FP32 is mandatory."
            )

    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None and knob_vals.get("mkldnn") != "ieee":
        try:
            tf32_mk = bool(getattr(mkldnn_be, "allow_tf32", False))
        except RuntimeError as exc:
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: mixed mkldnn TF32 state ({exc})"
            ) from exc
        if tf32_mk:
            raise PrecisionPolicyViolationError(
                "V15 #1934 precision violation: torch.backends.mkldnn.allow_tf32=True "
                "is forbidden; pure IEEE FP32 is mandatory."
            )


def _assert_strict_fp32_tensor(tensor: Any, name: str) -> Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype != torch.float32:
        raise PrecisionPolicyViolationError(
            f"V15 #1934 precision violation: {name} must be strictly torch.float32, "
            f"got {tensor.dtype}."
        )
    return tensor


def _assert_module_params_strict_fp32(module: nn.Module) -> None:
    """Fail closed if any parameter or floating buffer violates strict IEEE ``torch.float32``."""
    for p_name, param in module.named_parameters():
        if param.dtype != torch.float32:
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: parameter {p_name!r} must be strictly "
                f"torch.float32, got {param.dtype}."
            )
    for b_name, buf in module.named_buffers():
        if buf.is_floating_point() and buf.dtype != torch.float32:
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: floating buffer {b_name!r} must be strictly "
                f"torch.float32, got {buf.dtype}."
            )
        if buf.is_complex():
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: complex buffer {b_name!r} ({buf.dtype}) forbidden."
            )


class StrictIEEEFP32AutogradGuard(torch.autograd.Function):
    """Autograd boundary enforcing V15 #1934 pure IEEE ``FP32`` invariants during ``backward()``.

    Rejects active ``autocast``, ``allow_tf32=True``, non-``"highest"`` matmul precision,
    non-``torch.float32`` ``grad_output``, and mutated non-``torch.float32`` module parameters.
    """

    @staticmethod
    def forward(ctx: Any, x: Tensor, module_ref: nn.Module | None) -> Tensor:
        assert_strict_ieee_fp32_runtime(x.device)
        _assert_strict_fp32_tensor(x, "forward_output")
        ctx.module_ref = module_ref
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor | None) -> tuple[Tensor | None, None]:
        mod_ref: nn.Module | None = getattr(ctx, "module_ref", None)
        if grad_output is None:
            assert_strict_ieee_fp32_runtime()
            if mod_ref is not None:
                _assert_module_params_strict_fp32(mod_ref)
            return None, None
        if not isinstance(grad_output, torch.Tensor):
            raise PrecisionPolicyViolationError(
                "V15 #1934 precision violation in backward(): grad_output must be a "
                f"torch.Tensor of dtype torch.float32, got {type(grad_output).__name__}."
            )
        assert_strict_ieee_fp32_runtime(grad_output.device)
        if grad_output.dtype != torch.float32:
            raise PrecisionPolicyViolationError(
                "V15 #1934 precision violation in backward(): grad_output must be strictly "
                f"torch.float32, got {grad_output.dtype}."
            )
        if mod_ref is not None:
            _assert_module_params_strict_fp32(mod_ref)
        return grad_output, None


def _guard_backward_fp32(tensor: Tensor, module_ref: nn.Module | None) -> Tensor:
    """Attach ``StrictIEEEFP32AutogradGuard`` when autograd tracks ``tensor``."""
    if torch.is_grad_enabled() and tensor.requires_grad:
        guarded: Tensor = StrictIEEEFP32AutogradGuard.apply(tensor, module_ref)
        return guarded
    return tensor


class _StrictIEEEFP32ModuleMixin(nn.Module):
    """Shared ``nn.Module`` mixin locking constructor & dtype-cast methods to IEEE ``FP32``."""

    def __init__(self) -> None:
        assert_strict_ieee_fp32_runtime()
        super().__init__()

    def _label(self) -> str:
        return str(getattr(self, "rival_id", type(self).__name__))

    def half(self) -> Any:
        raise PrecisionPolicyViolationError(
            f"V15 #1934 precision violation: {self._label()}.half() (FP16) is forbidden."
        )

    def bfloat16(self) -> Any:
        raise PrecisionPolicyViolationError(
            f"V15 #1934 precision violation: {self._label()}.bfloat16() (BF16) is forbidden."
        )

    def double(self) -> Any:
        raise PrecisionPolicyViolationError(
            f"V15 #1934 precision violation: {self._label()}.double() (FP64 params) is forbidden; "
            "neural nn.Parameters must stay strictly torch.float32."
        )

    def to(self, *args: Any, **kwargs: Any) -> Any:
        assert_strict_ieee_fp32_runtime()
        for a in args:
            if isinstance(a, torch.dtype) and a != torch.float32:
                raise PrecisionPolicyViolationError(
                    f"V15 #1934 precision violation: casting {self._label()} to {a} is "
                    "forbidden; neural nn.Parameters must remain strictly torch.float32."
                )
            if isinstance(a, torch.Tensor) and a.dtype != torch.float32:
                raise PrecisionPolicyViolationError(
                    f"V15 #1934 precision violation: casting {self._label()} via tensor of dtype "
                    f"{a.dtype} is forbidden; neural nn.Parameters must stay torch.float32."
                )
        for k, v in kwargs.items():
            if isinstance(v, torch.dtype) and v != torch.float32:
                raise PrecisionPolicyViolationError(
                    f"V15 #1934 precision violation: casting {self._label()} via {k}={v} is "
                    "forbidden; neural nn.Parameters must remain strictly torch.float32."
                )
            if isinstance(v, torch.Tensor) and v.dtype != torch.float32:
                raise PrecisionPolicyViolationError(
                    f"V15 #1934 precision violation: casting {self._label()} via {k} tensor of "
                    f"dtype {v.dtype} is forbidden; neural nn.Parameters must stay torch.float32."
                )
        return super().to(*args, **kwargs)

    def type(self, dst_type: Any) -> Any:
        assert_strict_ieee_fp32_runtime()
        if dst_type != torch.float32 and str(dst_type) not in (
            "torch.FloatTensor",
            "torch.cuda.FloatTensor",
        ):
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: {self._label()}.type({dst_type!r}) is forbidden."
            )
        return super().type(dst_type)


def strict_fp32_backward(
    tensor: Tensor,
    grad_output: Tensor | None = None,
    *,
    retain_graph: bool | None = None,
    create_graph: bool = False,
) -> None:
    """Invoke ``tensor.backward`` after enforcing strict ``#1934`` ``FP32`` on ``grad_output``.

    PyTorch's C++ autograd entrypoint silently casts non-FP32 ``grad_output`` passed to
    ``float32_tensor.backward(grad)`` before Python ``Function.backward`` executes; calling
    ``strict_fp32_backward`` fails closed on ANY non-``torch.float32`` ``grad_output`` as well
    as active ``autocast`` / ``allow_tf32=True`` / non-``"highest"`` matmul precision.
    """
    _assert_strict_fp32_tensor(tensor, "tensor")
    assert_strict_ieee_fp32_runtime(tensor.device)
    if grad_output is not None:
        _assert_strict_fp32_tensor(grad_output, "grad_output")
        assert_strict_ieee_fp32_runtime(grad_output.device)
    tensor.backward(gradient=grad_output, retain_graph=retain_graph, create_graph=create_graph)


# ---------------------------------------------------------------------------
# Strict Scalar, Array, Clock, Presence & FM-8 Validators
# ---------------------------------------------------------------------------


def _require_strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(value).__name__} ({value!r})")
    return value


def _safe_int_repr_esr(val: int) -> str:
    if val.bit_length() > 128:
        sign = "-" if val < 0 else "+"
        return f"<int sign={sign} bit_length={val.bit_length()}>"
    return str(val)


def _safe_val_repr_esr(val: Any) -> str:
    if isinstance(val, int) and not isinstance(val, bool):
        return _safe_int_repr_esr(val)
    return repr(val)


def _require_strict_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if type(value) is int:
        iv = value
    elif (
        isinstance(value, np.signedinteger)
        and not isinstance(value, (np.timedelta64, np.datetime64, np.bool_))
        and value.dtype.kind == "i"
    ):
        iv = int(value)
    else:
        raise TypeError(
            f"{name} must be strict int, got {type(value).__name__} ({_safe_val_repr_esr(value)})"
        )
    if iv.bit_length() > 2048:
        raise ValueError(
            f"INTEGER_MAGNITUDE_EXCEEDED: {name} exceeds 2048-bit limit ({_safe_int_repr_esr(iv)})"
        )
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {_safe_int_repr_esr(iv)}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {_safe_int_repr_esr(iv)}")
    return iv


def _require_exact_stripped_str(value: Any, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be exact str, got {type(value).__name__}")
    if len(value) == 0 or value != value.strip():
        raise ValueError(
            f"{name} must be non-empty stripped str without leading/trailing whitespace, "
            f"got {value!r}"
        )
    return value


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64, Enum)):
        raise TypeError(
            f"{name} must be finite float, got {type(value).__name__} ({_safe_val_repr_esr(value)})"
        )
    if isinstance(value, np.floating) and not isinstance(value, (np.float32, np.float64)):
        raise PrecisionPolicyViolationError(
            f"V15 #1934 precision violation: {name} must be IEEE float32/float64, "
            f"got {type(value).__name__}."
        )
    if type(value) is int:
        if value.bit_length() > 1024:
            raise ValueError(f"{name} overflows IEEE float64 range ({_safe_int_repr_esr(value)})")
    elif type(value) is float:
        pass
    elif isinstance(value, (np.float32, np.float64)):
        pass
    elif isinstance(value, np.signedinteger) and value.dtype.kind == "i":
        pass
    else:
        raise TypeError(
            f"{name} must be finite float, got {type(value).__name__} ({_safe_val_repr_esr(value)})"
        )
    try:
        fv = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE float64 range") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {fv!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fv}")
    if min_value is not None and fv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fv}")
    if max_value is not None and fv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fv}")
    return fv


def _validate_output_mode(mode: Any) -> OutputMode:
    if type(mode) is not str or mode not in ("quantiles_19", "point"):
        raise ValueError(f"output_mode must be 'quantiles_19' or 'point', got {mode!r}")
    return mode  # type: ignore[return-value]


def _validate_ieee_float_ndarray(
    values: Any,
    name: str,
    *,
    ndim: int | None = None,
    require_finite: bool = True,
    min_value: float | None = None,
) -> np.ndarray:
    """Validate an IEEE-754 ``float32`` or ``float64`` NumPy array (or Torch FP32/FP64 tensor)."""
    if isinstance(values, torch.Tensor):
        if values.dtype not in (torch.float32, torch.float64):
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: {name} must be IEEE float32/float64, "
                f"got torch.{values.dtype}."
            )
        arr = values.detach().cpu().numpy()
    elif isinstance(values, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    elif isinstance(values, np.ndarray):
        if type(values) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(values).__name__}"
            )
        if values.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: {name} must have dtype float32 or float64, "
                f"got {values.dtype}."
            )
        arr = values
    else:
        raise TypeError(
            f"{name} must be numpy.ndarray or torch.Tensor of IEEE float32/float64, "
            f"got {type(values).__name__}"
        )
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {arr.shape}")
    out = np.array(arr, dtype=np.float64, copy=True)
    if require_finite and not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    if min_value is not None and out.size > 0 and float(np.min(out)) < min_value:
        raise ValueError(f"{name} min={float(np.min(out))} < required {min_value}")
    out.setflags(write=False)
    return out


def _as_checked_signed_int64_tensor_or_array(values: Any, name: str) -> np.ndarray:
    """Validate signed integer values (no bool, float, uint64 overflow, or foreign Enum)."""
    if isinstance(values, torch.Tensor):
        if values.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError(
                f"{name} must be strictly signed integer tensor "
                f"(int8/int16/int32/int64), got {values.dtype}"
            )
        arr = values.detach().cpu().numpy()
    elif isinstance(values, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    elif isinstance(values, np.ndarray):
        if type(values) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(values).__name__}"
            )
        if values.dtype.kind != "i":
            raise TypeError(f"{name} must be signed integer ndarray, got {values.dtype}")
        arr = values
    else:
        raise TypeError(f"{name} must be signed integer Tensor or ndarray, got {type(values)}")
    return np.asarray(arr, dtype=np.int64)


def _validate_timestamps_ns(
    timestamps_ns: Any,
    *,
    batch_size: int,
    time_len: int,
    data_mode: DataMode,
) -> np.ndarray:
    """Validate UTC int64 nanosecond timestamps against Mode A seal and monotonicity."""
    arr = _as_checked_signed_int64_tensor_or_array(timestamps_ns, "timestamps_ns")
    if arr.shape not in ((time_len,), (batch_size, time_len)):
        raise ValueError(
            f"timestamps_ns shape {arr.shape} must be ({time_len},) or ({batch_size}, {time_len})"
        )
    if arr.size == 0:
        raise ValueError("timestamps_ns must be non-empty")
    # CARBON-XSEAM-P0-5: 0 ns (1970-01-01T00:00:00Z) is a legitimate UTC timestamp present in
    # 7 real Mode A macro Parquets; reserve ONLY INT64_MIN (PADDING_TS_NS) as forbidden sentinel.
    if bool(np.any(arr == INT64_MIN)):
        raise ValueError("timestamps_ns contains forbidden INT64_MIN sentinel")
    min_ts = int(np.min(arr))
    max_ts = int(np.max(arr))
    if min_ts < EARLIEST_VALID_TS_NS:
        raise ValueError(
            f"timestamps_ns min={min_ts} < EARLIEST_VALID_TS_NS ({EARLIEST_VALID_TS_NS})"
        )
    if max_ts >= _MAX_VALID_TS_NS_EXCLUSIVE or max_ts > INT64_MAX:
        raise ValueError(f"timestamps_ns max={max_ts} >= exclusive upper bound 2**62")
    if data_mode == DataMode.MODE_A_PRE2024 and max_ts >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"MODE_A_PRE2024 seal violation: max(timestamps_ns)={max_ts} >= "
            f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
        )
    if time_len >= 2 and bool(np.any(arr[..., 1:] < arr[..., :-1])):
        raise ValueError("timestamps_ns must be chronologically non-decreasing along time axis")
    return arr


def _resolve_fm8_codes_bn(
    *,
    batch_size: int,
    num_assets: int,
    fm8_partition_ids: Any | None,
    market_ids: Any | None,
    instrument_types: Any | None,
    required: bool,
) -> np.ndarray | None:
    """Validate & resolve canonical FM-8 partition codes of shape ``(B, N)`` or ``(N,)``."""
    has_fm8 = fm8_partition_ids is not None
    has_mkt = market_ids is not None
    has_inst = instrument_types is not None
    if has_mkt != has_inst:
        raise ValueError("market_ids and instrument_types must be provided together")

    derived: np.ndarray | None = None
    if has_mkt and has_inst:
        mkt_arr = _as_checked_signed_int64_tensor_or_array(market_ids, "market_ids")
        inst_arr = _as_checked_signed_int64_tensor_or_array(instrument_types, "instrument_types")
        if mkt_arr.shape != inst_arr.shape:
            raise ValueError(
                f"market_ids shape {mkt_arr.shape} != instrument_types shape {inst_arr.shape}"
            )
        if mkt_arr.shape == (num_assets,):
            derived = compute_fm8_partition_codes(mkt_arr, inst_arr)
        elif mkt_arr.shape == (batch_size, num_assets):
            flat_codes = compute_fm8_partition_codes(mkt_arr.reshape(-1), inst_arr.reshape(-1))
            derived = flat_codes.reshape(batch_size, num_assets)
        else:
            raise ValueError(
                f"market_ids/instrument_types shape {mkt_arr.shape} must be "
                f"({num_assets},) or ({batch_size}, {num_assets})"
            )

    explicit: np.ndarray | None = None
    if has_fm8:
        raw = _as_checked_signed_int64_tensor_or_array(fm8_partition_ids, "fm8_partition_ids")
        if raw.shape not in ((num_assets,), (batch_size, num_assets)):
            raise ValueError(
                f"fm8_partition_ids shape {raw.shape} must be "
                f"({num_assets},) or ({batch_size}, {num_assets})"
            )
        uniq = {int(v) for v in np.unique(raw)}
        illegal = uniq - set(LEGAL_FM8_PARTITION_IDS)
        if illegal:
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_CODE: {sorted(illegal)} not in canonical legal "
                f"allowlist {sorted(LEGAL_FM8_PARTITION_IDS)}"
            )
        explicit = raw

    if explicit is not None and derived is not None:
        exp_b = np.broadcast_to(explicit, (batch_size, num_assets))
        der_b = np.broadcast_to(derived, (batch_size, num_assets))
        if not bool(np.array_equal(exp_b, der_b)):
            raise ValueError(
                "FM8_PARTITION_MISMATCH: explicit fm8_partition_ids disagrees with "
                "market_ids * 16 + instrument_types"
            )
        return explicit
    resolved = explicit if explicit is not None else derived
    if resolved is None and required:
        raise ValueError(
            "FM8_PARTITION_REQUIRED: cross-asset rival requires explicit fm8_partition_ids "
            "or (market_ids, instrument_types) to enforce FM-8 cross-market isolation."
        )
    return resolved


def _resolve_presence_mask_bntf(
    presence_i8: Tensor | None,
    *,
    shape_bntf: tuple[int, int, int, int],
    device: torch.device,
) -> Tensor:
    """Validate tristate ``int8`` ``presence_i8`` in ``{-1, 0, +1}`` -> active bool ``(B,N,T,F)``.

    ``ERA_ABSENT (-1)`` maps to ``False``; ``0`` (stale) and ``+1`` (fresh) map to ``True``.
    """
    bsz, n_assets, t_len, n_feat = shape_bntf
    if presence_i8 is None:
        return torch.ones(shape_bntf, dtype=torch.bool, device=device)
    if not isinstance(presence_i8, torch.Tensor):
        raise TypeError(f"presence_i8 must be torch.Tensor, got {type(presence_i8).__name__}")
    if presence_i8.dtype != torch.int8:
        raise TypeError(f"presence_i8 must have dtype torch.int8, got {presence_i8.dtype}")
    if presence_i8.device != device:
        raise ValueError(f"presence_i8 device {presence_i8.device} != input tensor device {device}")
    valid_vals = (presence_i8 == ERA_ABSENT) | (presence_i8 == 0) | (presence_i8 == 1)
    if not bool(valid_vals.all().item()):
        raise ValueError("presence_i8 contains values outside canonical tristate {-1, 0, +1}")
    active = presence_i8 != ERA_ABSENT
    if active.shape == (bsz, n_assets, t_len, n_feat):
        return active
    if active.shape == (bsz, n_assets, t_len):
        return active.unsqueeze(-1).expand(shape_bntf)
    if active.shape == (bsz, n_assets):
        return active.unsqueeze(-1).unsqueeze(-1).expand(shape_bntf)
    if active.shape == (n_assets, t_len, n_feat):
        return active.unsqueeze(0).expand(shape_bntf)
    if active.shape == (n_assets,):
        return active.view(1, n_assets, 1, 1).expand(shape_bntf)
    raise ValueError(
        f"presence_i8 shape {tuple(presence_i8.shape)} incompatible with input shape {shape_bntf}"
    )


def _normalize_decision_step(decision_step: int | None, time_len: int) -> int:
    if decision_step is None:
        return time_len - 1
    step = _require_strict_int(decision_step, "decision_step")
    if step < 0:
        step += time_len
    if step < 0 or step >= time_len:
        raise IndexError(f"decision_step {decision_step} out of range for time_len={time_len}")
    return step


def _sanitize_inputs_and_prefix_finite(
    x: Tensor,
    active_mask: Tensor,
    *,
    strict_finite_inputs: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(x_safe, active_step_mask, step_finite_ok)`` without ``0.0 * NaN`` poisoning.

    - ``ERA_ABSENT`` cells (``~active_mask``) are unconditionally masked to exact ``0.0`` even if
      the underlying tensor holds ``NaN``/``Inf``/``1e38``.
    - Active cells with non-finite values raise ``ValueError`` when ``strict_finite_inputs=True``;
      otherwise they are zeroed strictly inside intermediate tensor ops and flagged via
      ``step_finite_ok == False`` so downstream steps re-emit honest ``NaN`` without polluting
      earlier timestamps or distinct assets/``FM-8`` partitions (in either forward or backward!).
    """
    is_fin = torch.isfinite(x)
    active_nonfin = active_mask & (~is_fin)
    if strict_finite_inputs and bool(active_nonfin.any().item()):
        raise ValueError("Non-finite value (NaN or Inf) detected in active input cells")
    cell_ok = active_mask & is_fin
    x_safe = torch.where(cell_ok, x, torch.zeros_like(x))
    active_step = active_mask.any(dim=-1)  # (B, N, T)
    step_finite_ok = (~active_nonfin).all(dim=-1)  # (B, N, T)
    return x_safe, active_step, step_finite_ok


def _prefix_all_true(mask_bnt: Tensor) -> Tensor:
    """Cumulative logical AND along the last (time) axis: ``prefix[t] = all(mask[0..t])``."""
    return torch.cumprod(mask_bnt.to(dtype=torch.int64), dim=-1).to(dtype=torch.bool)


def _masked_softmax_fp64(scores: Tensor, valid_mask: Tensor) -> Tensor:
    """Overflow-safe, all-masked-safe masked softmax computed in upward IEEE ``FP64``."""
    s64 = scores.to(dtype=torch.float64)
    has_any = valid_mask.any(dim=-1, keepdim=True)
    neg_inf = torch.full_like(s64, float("-inf"))
    s_for_max = torch.where(valid_mask, s64, neg_inf)
    row_max = torch.where(has_any, s_for_max.amax(dim=-1, keepdim=True), 0.0).detach()
    shifted = torch.where(valid_mask, s64 - row_max, 0.0)
    exp_v = torch.where(valid_mask, torch.exp(shifted), 0.0)
    denom = exp_v.sum(dim=-1, keepdim=True)
    ok = has_any & (denom > 0.0)
    safe_denom = torch.where(ok, denom, 1.0)
    probs = torch.where(ok, exp_v / safe_denom, 0.0)
    return probs.to(dtype=torch.float32)


def _sinusoidal_positions_fp32(
    positions: Tensor,
    d_model: int,
    *,
    base: float = 10000.0,
) -> Tensor:
    """Deterministic sinusoidal encoding computed in IEEE ``FP64`` and cast to ``FP32``."""
    pos64 = positions.to(dtype=torch.float64).unsqueeze(-1)
    half = d_model // 2
    if half == 0:
        return torch.zeros(
            (*positions.shape, d_model), dtype=torch.float32, device=positions.device
        )
    freqs = torch.exp(
        -math.log(base)
        * (2.0 * torch.arange(half, dtype=torch.float64, device=positions.device))
        / float(d_model)
    )
    angles = pos64 * freqs
    parts = [torch.sin(angles), torch.cos(angles)]
    if d_model % 2 == 1:
        parts.append(
            torch.zeros((*positions.shape, 1), dtype=torch.float64, device=positions.device)
        )
    return torch.cat(parts, dim=-1).to(dtype=torch.float32)


def causal_scale_only_revin_fe2_fp32(
    x: Tensor,
    *,
    window: int = 20,
    scale_mode: Literal["welford", "mad", "rms"] = "rms",
    valid_mask: Tensor | None = None,
    era_tag: Tensor | None = None,
    time_dim: int = 2,
    eps_floor: float = 1e-6,
    return_scale: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    """Wire certified ``FE-2`` ``scale_only_causal_revin_fp32`` (ZERO ``+mu_w`` mean re-add)."""
    from mars_titan.v15.kernels.triton_v15_fe_and_targets import scale_only_causal_revin_fp32

    is_capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
    return scale_only_causal_revin_fp32(
        x,
        window=window,
        scale_mode=scale_mode,
        valid_mask=valid_mask,
        era_tag=era_tag,
        time_dim=time_dim,
        eps_floor=eps_floor,
        return_scale=return_scale,
        check_finite=not is_capturing,
    )


def causal_scale_only_rms_normalize(
    x_safe: Tensor,
    active_mask: Tensor,
    *,
    window: int | None = None,
    prior_var: float = 1e-4,
    use_fused_fe2: bool = False,
) -> tuple[Tensor, Tensor]:
    """Strictly causal scale-only RMS normalization in upward IEEE ``FP64`` (NO mean re-addition).

    Per ``v15_carbon_arch_sota_killer_blueprint.md §2.2 [W1-RevIN-Trap]``, adding trailing mean
    back to return predictions destroys short-horizon reversal IC. This normalizes solely by
    strictly causal Bayesian-shrunk RMS scale ``s_{t,f} = sqrt((sum_{s<=t} x^2 + prior_var) /
    (count_{s<=t} + 1))`` computed over exact left-aligned windows (zero ``cumsum`` subtraction
    cancellation when ``window`` is given!).

    Returns ``(x_norm_fp32, scale_fp32)`` of shape ``(B, N, T, F)``.
    """
    _assert_strict_fp32_tensor(x_safe, "x_safe")
    assert_strict_ieee_fp32_runtime(x_safe.device)
    if x_safe.ndim != 4:
        raise ValueError(f"x_safe must be 4D (B, N, T, F), got shape {tuple(x_safe.shape)}")
    if not isinstance(active_mask, torch.Tensor) or active_mask.dtype != torch.bool:
        raise TypeError("active_mask must be a boolean torch.Tensor")
    if active_mask.device != x_safe.device:
        raise ValueError(
            f"active_mask device {active_mask.device} != x_safe device {x_safe.device}"
        )
    if active_mask.shape != x_safe.shape:
        raise ValueError(
            f"active_mask shape {tuple(active_mask.shape)} != x_safe shape {tuple(x_safe.shape)}"
        )
    pv = _require_finite_float(prior_var, "prior_var", strictly_positive=True)
    if type(use_fused_fe2) is not bool:
        raise TypeError(f"use_fused_fe2 must be strict bool, got {type(use_fused_fe2).__name__}")
    win: int | None = None if window is None else _require_strict_int(window, "window", min_value=1)
    bsz, n_assets, t_len, n_feat = x_safe.shape
    if use_fused_fe2 and win is not None and bsz > 0 and n_assets > 0 and t_len > 0 and n_feat > 0:
        xn_fe2, sc_fe2 = causal_scale_only_revin_fe2_fp32(
            x_safe,
            window=win,
            scale_mode="rms",
            valid_mask=active_mask,
            time_dim=2,
            eps_floor=math.sqrt(pv),
            return_scale=True,
        )
        return _guard_backward_fp32(xn_fe2, None), _guard_backward_fp32(sc_fe2, None)
    if bsz == 0 or n_assets == 0 or t_len == 0 or n_feat == 0:
        zero_x = x_safe * 0.0
        fill_s = min(max(math.sqrt(pv), 1e-30), 1e30)
        zero_s = torch.full_like(x_safe, fill_s)
        return _guard_backward_fp32(zero_x, None), _guard_backward_fp32(zero_s, None)

    # Zero inactive cells BEFORE squaring or dividing (eliminates double-where 0*NaN bwd leak!).
    zero64 = torch.zeros((), dtype=torch.float64, device=x_safe.device)
    x64 = torch.where(active_mask, x_safe.to(dtype=torch.float64), zero64)
    m64 = active_mask.to(dtype=torch.float64)
    sq64 = x64 * x64

    if win is None:
        sum_sq = torch.cumsum(sq64, dim=2)
        cnt = torch.cumsum(m64, dim=2)
    else:
        pad_left = win - 1
        sq_p = F.pad(sq64.permute(0, 1, 3, 2), (pad_left, 0), value=0.0)
        m_p = F.pad(m64.permute(0, 1, 3, 2), (pad_left, 0), value=0.0)
        sum_sq = sq_p.unfold(dimension=-1, size=win, step=1).sum(dim=-1).permute(0, 1, 3, 2)
        cnt = m_p.unfold(dimension=-1, size=win, step=1).sum(dim=-1).permute(0, 1, 3, 2)

    ms = (sum_sq + pv) / (cnt + 1.0)
    scale64 = torch.sqrt(ms)
    # Gate output with torch.where so grad_output[inactive]=NaN is zeroed before division backward
    # (prevents NaN cotangents from leaking backward through scale64 into active earlier steps!).
    x_norm64 = torch.where(active_mask, x64 / scale64, zero64)
    x_norm32 = x_norm64.to(dtype=torch.float32)
    scale32 = scale64.clamp(min=1e-30, max=1e30).to(dtype=torch.float32)
    if x_norm32.shape != (bsz, n_assets, t_len, n_feat):
        raise RuntimeError(f"Unexpected x_norm32 shape {tuple(x_norm32.shape)}")
    return _guard_backward_fp32(x_norm32, None), _guard_backward_fp32(scale32, None)


def _softplus_inv_fp64(y: float) -> float:
    """Stable inverse of softplus ``log(exp(y) - 1)`` for ``y > 0``."""
    if y > 30.0:
        return y
    return math.log(math.expm1(max(y, 1e-12)))


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def _format_fp64_exact(val: float) -> str:
    """Lossless deterministic IEEE-754 binary64 encoding for cryptographic SHA-256 digests."""
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite scalar cannot be hashed into verdict digest: {val!r}")
    if fv == 0.0:
        fv = 0.0  # Canonicalize -0.0 -> +0.0
    return fv.hex()


def _utc_ns_to_iso(ts_ns: int) -> str:
    iv = int(ts_ns)
    sec, rem_ns = divmod(iv, 1_000_000_000)
    try:
        stamp = dt.datetime.fromtimestamp(sec, tz=dt.UTC)
    except (OverflowError, OSError, ValueError):
        return f"out-of-range-utc-ns:{iv}"
    return f"{stamp.strftime('%Y-%m-%dT%H:%M:%S')}.{rem_ns:09d}Z"


# ---------------------------------------------------------------------------
# Shared Metadata & Output Helpers (Directly Consumable by B7 Engine)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExternalRivalMetadata:
    """Immutable audit descriptor for an external international SOTA benchmark rival."""

    rival_id: str
    name: str
    paradigm: str
    citation: str
    param_count: int
    role: Literal["EXTERNAL_SOTA_BENCHMARK"] = EXTERNAL_RIVAL_ROLE
    is_canonical_family: Literal[False] = False
    canonical_families: tuple[str, ...] = CANONICAL_FIVE_FAMILIES
    precision_policy: str = STRICT_FP32_PRECISION_POLICY
    mode_a_eligible: bool = True
    pretrain_cutoff_date: str | None = None
    earliest_clean_ts_ns: int | None = None

    def __post_init__(self) -> None:
        if type(self.role) is not str or self.role != EXTERNAL_RIVAL_ROLE:
            raise ValueError(
                f"INVALID_EXTERNAL_RIVAL_ROLE: expected {EXTERNAL_RIVAL_ROLE!r}, got {self.role!r}"
            )
        if self.is_canonical_family is not False:
            raise ValueError("External SOTA rivals can NEVER be marked as a canonical family!")
        if (
            type(self.canonical_families) is not tuple
            or not all(type(fam) is str for fam in self.canonical_families)
            or self.canonical_families != CANONICAL_FIVE_FAMILIES
        ):
            raise ValueError(
                f"canonical_families must be exact immutable tuple {CANONICAL_FIVE_FAMILIES}, "
                f"got {type(self.canonical_families).__name__}({self.canonical_families!r})"
            )
        if type(self.precision_policy) is not str or (
            self.precision_policy != STRICT_FP32_PRECISION_POLICY
        ):
            raise PrecisionPolicyViolationError(
                f"V15 #1934 precision violation: precision_policy must be "
                f"{STRICT_FP32_PRECISION_POLICY!r}, got {self.precision_policy!r}"
            )
        rid = _require_exact_stripped_str(self.rival_id, "rival_id")
        _require_exact_stripped_str(self.name, "name")
        _require_exact_stripped_str(self.paradigm, "paradigm")
        _require_exact_stripped_str(self.citation, "citation")
        if rid in CANONICAL_FIVE_FAMILIES or rid.upper().startswith("F"):
            raise ValueError(
                f"FORBIDDEN_FAMILY_ALIAS: external rival_id {self.rival_id!r} cannot impersonate "
                f"a canonical family or invent a 6th family."
            )
        _require_strict_int(self.param_count, "param_count", min_value=0)
        _require_strict_bool(self.mode_a_eligible, "mode_a_eligible")


class MonotoneQuantile19Head(_StrictIEEEFP32ModuleMixin):
    """Pure IEEE ``FP32`` monotone 19-quantile / point readout head (upward ``FP64`` cumsum).

    Avoids dead-gradient ``torch.cummax`` by predicting median location ``q_0.50`` and 9 strictly
    positive lower + 9 strictly positive upper ``softplus`` increments summed outward in IEEE
    ``FP64``. IEEE round-to-nearest-even preserves ``q_{j} <= q_{j+1}`` bit-for-bit on cast back
    to ``torch.float32``.
    """

    def __init__(
        self,
        d_model: int,
        num_horizons: int,
        *,
        output_mode: OutputMode = "quantiles_19",
        init_scale: float = 0.02,
        min_gap: float = 1e-6,
        use_spread_modulation: bool = False,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        self.d_model = _require_strict_int(d_model, "d_model", min_value=1)
        self.num_horizons = _require_strict_int(num_horizons, "num_horizons", min_value=1)
        self.output_mode: OutputMode = _validate_output_mode(output_mode)
        self.init_scale = _require_finite_float(init_scale, "init_scale", strictly_positive=True)
        self.min_gap = _require_finite_float(min_gap, "min_gap", min_value=0.0)
        self.use_spread_modulation = _require_strict_bool(
            use_spread_modulation, "use_spread_modulation"
        )
        _require_strict_int(init_seed, "init_seed")

        with torch.random.fork_rng(devices=()):
            torch.default_generator.manual_seed(int(init_seed) & 0x7FFFFFFF)
            if self.output_mode == "quantiles_19":
                self.proj = nn.Linear(
                    self.d_model,
                    self.num_horizons * NUM_CANONICAL_QUANTILES,
                    dtype=torch.float32,
                )
                nn.init.xavier_uniform_(self.proj.weight, gain=0.5)
                bias = torch.zeros(self.num_horizons, NUM_CANONICAL_QUANTILES, dtype=torch.float32)
                for j, g in enumerate(_GAUSS_GAP_LO_INIT):
                    bias[:, 1 + j] = float(_softplus_inv_fp64(float(g) * self.init_scale))
                for j, g in enumerate(_GAUSS_GAP_HI_INIT):
                    bias[:, 10 + j] = float(_softplus_inv_fp64(float(g) * self.init_scale))
                with torch.no_grad():
                    self.proj.bias.copy_(bias.reshape(-1))
                if self.use_spread_modulation:
                    self.spread_proj: nn.Linear | None = nn.Linear(
                        1, self.num_horizons, dtype=torch.float32
                    )
                    nn.init.zeros_(self.spread_proj.weight)
                    nn.init.zeros_(self.spread_proj.bias)
                else:
                    self.spread_proj = None
            else:
                self.proj = nn.Linear(self.d_model, self.num_horizons, dtype=torch.float32)
                nn.init.xavier_uniform_(self.proj.weight, gain=0.5)
                nn.init.zeros_(self.proj.bias)
                self.spread_proj = None

    def forward(
        self,
        h: Tensor,
        *,
        log_scale: Tensor | None = None,
        output_mode: OutputMode | None = None,
    ) -> Tensor:
        """Project ``(..., d_model)`` to ``(..., H, 19)`` or ``(..., H)`` in pure ``FP32``."""
        _assert_strict_fp32_tensor(h, "h")
        assert_strict_ieee_fp32_runtime(h.device)
        _assert_module_params_strict_fp32(self)
        if h.ndim < 1 or h.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected >=1D tensor h with trailing dim {self.d_model}, got {tuple(h.shape)}"
            )
        if log_scale is not None:
            _assert_strict_fp32_tensor(log_scale, "log_scale")
            if self.spread_proj is not None and (log_scale.ndim < 1 or log_scale.shape[-1] != 1):
                raise ValueError(
                    f"Expected >=1D log_scale with trailing dim 1, got {tuple(log_scale.shape)}"
                )
        req_mode = self.output_mode if output_mode is None else _validate_output_mode(output_mode)
        fp32_max = float(torch.finfo(torch.float32).max)
        if self.output_mode == "point":
            if req_mode == "quantiles_19":
                raise ValueError(
                    "Cannot request output_mode='quantiles_19' from a rival constructed with "
                    "output_mode='point'."
                )
            p64 = F.linear(
                h.to(dtype=torch.float64),
                self.proj.weight.to(dtype=torch.float64),
                self.proj.bias.to(dtype=torch.float64),
            ).clamp(min=-fp32_max, max=fp32_max)
            return _guard_backward_fp32(p64.to(dtype=torch.float32), self)

        # Evaluate linear projection in upward FP64 so extreme h (e.g. 1e38) cannot produce
        # inf - inf = NaN during outward quantile cumsum.
        raw64 = F.linear(
            h.to(dtype=torch.float64),
            self.proj.weight.to(dtype=torch.float64),
            self.proj.bias.to(dtype=torch.float64),
        ).reshape(*h.shape[:-1], self.num_horizons, NUM_CANONICAL_QUANTILES)
        median = raw64[..., 0:1]  # (..., H, 1)
        if req_mode == "point":
            return _guard_backward_fp32(
                median.squeeze(-1).clamp(min=-fp32_max, max=fp32_max).to(dtype=torch.float32),
                self,
            )

        d_lo = F.softplus(raw64[..., 1:10]) + float(self.min_gap)
        d_hi = F.softplus(raw64[..., 10:19]) + float(self.min_gap)

        if self.spread_proj is not None and log_scale is not None:
            clipped_ls = realmlp_smooth_clip(log_scale, bound=4.0)
            ratio_logit = F.linear(
                clipped_ls.to(dtype=torch.float64),
                self.spread_proj.weight.to(dtype=torch.float64),
                self.spread_proj.bias.to(dtype=torch.float64),
            )
            # Bounded positive volatility-ratio multiplier in (exp(-1.5), exp(1.5))
            ratio = torch.exp(1.5 * torch.tanh(ratio_logit / 1.5)).unsqueeze(-1)
            d_lo = d_lo * ratio
            d_hi = d_hi * ratio

        lower = median - torch.cumsum(d_lo, dim=-1).flip(dims=(-1,))
        upper = median + torch.cumsum(d_hi, dim=-1)
        q19_64 = torch.cat([lower, median, upper], dim=-1).clamp(min=-fp32_max, max=fp32_max)
        return _guard_backward_fp32(q19_64.to(dtype=torch.float32), self)


def extract_point_prediction(
    predictions: Tensor | np.ndarray,
    *,
    method: Literal["median", "quadrature_mean"] = "median",
) -> Tensor | np.ndarray:
    """Extract point predictions ``(..., H)`` from ``(..., H, 19)`` in upward ``FP64``."""
    if type(method) is not str or method not in ("median", "quadrature_mean"):
        raise ValueError(f"method must be 'median' or 'quadrature_mean', got {method!r}")
    if isinstance(predictions, torch.Tensor):
        _assert_strict_fp32_tensor(predictions, "predictions")
        assert_strict_ieee_fp32_runtime(predictions.device)
        if predictions.ndim < 1 or predictions.shape[-1] != NUM_CANONICAL_QUANTILES:
            raise ValueError(
                f"Expected >=1D tensor with trailing dimension {NUM_CANONICAL_QUANTILES}, "
                f"got {tuple(predictions.shape)}"
            )
        if method == "median":
            return _guard_backward_fp32(predictions[..., _MEDIAN_Q_IDX], None)
        w = torch.tensor(CANONICAL_19Q_WEIGHTS, dtype=torch.float64, device=predictions.device)
        out_t = (predictions.to(dtype=torch.float64) * w).sum(dim=-1).to(dtype=torch.float32)
        return _guard_backward_fp32(out_t, None)

    assert_strict_ieee_fp32_runtime()
    arr = _validate_ieee_float_ndarray(predictions, "predictions", require_finite=False)
    if arr.ndim < 1 or arr.shape[-1] != NUM_CANONICAL_QUANTILES:
        raise ValueError(
            f"Expected >=1D array with trailing dimension {NUM_CANONICAL_QUANTILES}, "
            f"got {arr.shape}"
        )
    if method == "median":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return arr[..., _MEDIAN_Q_IDX].astype(np.float32, copy=True)
    w_np = np.asarray(CANONICAL_19Q_WEIGHTS, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return np.sum(arr * w_np, axis=-1).astype(np.float32, copy=True)


def to_b7_panel_inputs(
    predictions: Tensor | np.ndarray,
    *,
    horizon_index: int = 0,
    point_method: Literal["median", "quadrature_mean"] = "median",
) -> dict[str, Any]:
    """Convert ``(B, N, H, 19)`` or ``(B, N, H)`` rival output for ``V15Canonical45MetricsEngine``.

    Returns a dictionary with keys ``pred`` (``[B*N]`` ``float64``), ``q`` (``[B*N, 19]``
    ``float64`` or ``None``), ``quantile_levels`` (``CANONICAL_19Q_TAUS`` or ``None``),
    and ``bounds`` (``[(0, N), (N, 2*N), ..., ((B-1)*N, B*N)]``).
    """
    dev = predictions.device if isinstance(predictions, torch.Tensor) else None
    assert_strict_ieee_fp32_runtime(dev)
    if type(point_method) is not str or point_method not in ("median", "quadrature_mean"):
        raise ValueError(f"Unknown point_method={point_method!r}")
    h_idx = _require_strict_int(horizon_index, "horizon_index", min_value=0)
    arr = _validate_ieee_float_ndarray(predictions, "predictions", require_finite=True)
    if arr.ndim == 4:
        bsz, n_assets, n_h, n_q = arr.shape
        if n_q != NUM_CANONICAL_QUANTILES:
            raise ValueError(f"Expected 19 quantiles, got shape {arr.shape}")
        if h_idx >= n_h:
            raise IndexError(f"horizon_index={h_idx} >= num_horizons={n_h}")
        q_slice = np.ascontiguousarray(arr[:, :, h_idx, :].reshape(bsz * n_assets, n_q))
        if np.any(np.diff(q_slice, axis=-1) < 0.0):
            raise ValueError("Quantile predictions violate monotonicity across CANONICAL_19Q_TAUS")
        if point_method == "median":
            pred_1d = np.ascontiguousarray(q_slice[:, _MEDIAN_Q_IDX], dtype=np.float64)
        else:
            w_np = np.asarray(CANONICAL_19Q_WEIGHTS, dtype=np.float64)
            pred_1d = np.ascontiguousarray(np.sum(q_slice * w_np[None, :], axis=-1))
        bounds = tuple((b * n_assets, (b + 1) * n_assets) for b in range(bsz))
        return {
            "pred": pred_1d,
            "q": q_slice,
            "quantile_levels": CANONICAL_19Q_TAUS,
            "bounds": bounds,
        }
    if arr.ndim == 3:
        bsz, n_assets, n_h = arr.shape
        if h_idx >= n_h:
            raise IndexError(f"horizon_index={h_idx} >= num_horizons={n_h}")
        pred_1d = np.ascontiguousarray(arr[:, :, h_idx].reshape(bsz * n_assets), dtype=np.float64)
        bounds = tuple((b * n_assets, (b + 1) * n_assets) for b in range(bsz))
        return {
            "pred": pred_1d,
            "q": None,
            "quantile_levels": None,
            "bounds": bounds,
        }
    raise ValueError(f"predictions must be 4D (B, N, H, 19) or 3D (B, N, H), got shape {arr.shape}")


# ---------------------------------------------------------------------------
# Strict FP32 Base Class for Neural External Rivals (EXT-2..EXT-6)
# ---------------------------------------------------------------------------


class _BaseExternalNeuralRival(_StrictIEEEFP32ModuleMixin):
    """Abstract base enforcing pure IEEE ``FP32`` (#1934), Mode A seal, and external role."""

    rival_id: ClassVar[str]
    rival_name: ClassVar[str]
    paradigm: ClassVar[str]
    reference_citation: ClassVar[str]
    role: ClassVar[Literal["EXTERNAL_SOTA_BENCHMARK"]] = EXTERNAL_RIVAL_ROLE
    is_canonical_family: ClassVar[Literal[False]] = False
    canonical_families: ClassVar[tuple[str, ...]] = CANONICAL_FIVE_FAMILIES
    requires_fm8_partitions: ClassVar[bool] = False

    input_dim: int
    num_horizons: int
    output_mode: OutputMode
    data_mode: DataMode

    def parameter_count(self) -> int:
        """Exact count of trainable IEEE ``FP32`` scalar parameters."""
        return sum(int(p.numel()) for p in self.parameters())

    def describe(self) -> ExternalRivalMetadata:
        return ExternalRivalMetadata(
            rival_id=self.rival_id,
            name=self.rival_name,
            paradigm=self.paradigm,
            citation=self.reference_citation,
            param_count=self.parameter_count(),
            role=EXTERNAL_RIVAL_ROLE,
            is_canonical_family=False,
            canonical_families=CANONICAL_FIVE_FAMILIES,
            precision_policy=STRICT_FP32_PRECISION_POLICY,
            mode_a_eligible=True,
            pretrain_cutoff_date=None,
            earliest_clean_ts_ns=None,
        )

    def _validate_common_4d(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None,
        fm8_partition_ids: Any | None,
        market_ids: Any | None,
        instrument_types: Any | None,
        timestamps_ns: Any | None,
        data_mode: DataMode | str | int | None,
    ) -> tuple[Tensor, Tensor, np.ndarray | None, DataMode]:
        _assert_strict_fp32_tensor(x, "x")
        assert_strict_ieee_fp32_runtime(x.device)
        _assert_module_params_strict_fp32(self)
        if x.ndim != 4:
            raise ValueError(f"{self.rival_id} expects 4D input (B, N, T, F), got {tuple(x.shape)}")
        bsz, n_assets, t_len, n_feat = x.shape
        if bsz < 1 or n_assets < 1 or t_len < 1:
            raise ValueError(
                f"{self.rival_id} received empty batch/asset/time dim {tuple(x.shape)}"
            )
        if n_feat != self.input_dim:
            raise ValueError(f"{self.rival_id} expected input_dim={self.input_dim}, got {n_feat}")
        mode = self.data_mode if data_mode is None else coerce_data_mode(data_mode)
        if timestamps_ns is not None:
            _validate_timestamps_ns(
                timestamps_ns,
                batch_size=bsz,
                time_len=t_len,
                data_mode=mode,
            )
        fm8_codes = _resolve_fm8_codes_bn(
            batch_size=bsz,
            num_assets=n_assets,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            required=self.requires_fm8_partitions and n_assets > 1,
        )
        active_mask = _resolve_presence_mask_bntf(
            presence_i8,
            shape_bntf=(bsz, n_assets, t_len, n_feat),
            device=x.device,
        )
        return x, active_mask, fm8_codes, mode

    def _finalize_masked_output(
        self,
        raw_out: Tensor,
        active_mask: Tensor,
        finite_ok: Tensor,
    ) -> Tensor:
        """Apply exact ``ERA_ABSENT -> 0.0``, honest ``~finite_ok -> NaN``, and backward guard."""
        while active_mask.ndim < raw_out.ndim:
            active_mask = active_mask.unsqueeze(-1)
        while finite_ok.ndim < raw_out.ndim:
            finite_ok = finite_ok.unsqueeze(-1)
        zeroed = torch.where(active_mask, raw_out, torch.zeros_like(raw_out))
        nan_fill = torch.full_like(zeroed, float("nan"))
        out = torch.where(finite_ok, zeroed, nan_fill)
        return _guard_backward_fp32(out, self)


# ---------------------------------------------------------------------------
# EXT-1: PurgedGBDTExternalAdapter (Wraps Frozen B1 PurgedGBDTResidualTeacher)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PurgedGBDTExternalConfig:
    """Configuration for ``EXT-1`` (``PurgedGBDTExternalAdapter``)."""

    num_horizons: int = 1
    teacher_config: PurgedGBDTTeacherConfig = PurgedGBDTTeacherConfig()
    output_mode: OutputMode = "quantiles_19"
    min_cal_residuals: int = 19
    default_residual_scale: float = 0.02
    min_residual_scale: float = 1e-4

    def __post_init__(self) -> None:
        _require_strict_int(self.num_horizons, "num_horizons", min_value=1)
        if not isinstance(self.teacher_config, PurgedGBDTTeacherConfig):
            raise TypeError(
                f"teacher_config must be PurgedGBDTTeacherConfig, "
                f"got {type(self.teacher_config).__name__}"
            )
        _validate_output_mode(self.output_mode)
        _require_strict_int(self.min_cal_residuals, "min_cal_residuals", min_value=2)
        _require_finite_float(
            self.default_residual_scale, "default_residual_scale", strictly_positive=True
        )
        _require_finite_float(self.min_residual_scale, "min_residual_scale", strictly_positive=True)


@dataclass(frozen=True)
class PurgedGBDTExternalOOFOutput:
    """Strictly purged OOF output of ``EXT-1`` (``PurgedGBDTExternalAdapter``)."""

    point_fp32: np.ndarray  # [N, H] float32
    quantiles_19_fp32: np.ndarray  # [N, H, 19] float32 (monotone across CANONICAL_19Q_TAUS)
    oof_valid_mask: np.ndarray  # [N, H] bool
    leaf_embeddings_fp32: np.ndarray  # [N, H, E_leaf] float32
    backend_used: str
    fold_receipts_by_horizon: tuple[tuple[FoldPurgeReceipt, ...], ...]
    partition_keys: tuple[tuple[MarketId, InstrumentType], ...]
    role: Literal["EXTERNAL_SOTA_BENCHMARK"] = EXTERNAL_RIVAL_ROLE
    rival_id: str = "EXT-1"

    def __post_init__(self) -> None:
        for arr in (
            self.point_fp32,
            self.quantiles_19_fp32,
            self.oof_valid_mask,
            self.leaf_embeddings_fp32,
        ):
            arr.setflags(write=False)


@dataclass(frozen=True)
class PurgedGBDTExternalPredictOutput:
    """Causal live/historical-fold prediction output of ``EXT-1``."""

    point_fp32: np.ndarray  # [N, H] float32
    quantiles_19_fp32: np.ndarray  # [N, H, 19] float32
    leaf_embeddings_fp32: np.ndarray  # [N, H, E_leaf] float32
    role: Literal["EXTERNAL_SOTA_BENCHMARK"] = EXTERNAL_RIVAL_ROLE
    rival_id: str = "EXT-1"

    def __post_init__(self) -> None:
        for arr in (self.point_fp32, self.quantiles_19_fp32, self.leaf_embeddings_fp32):
            arr.setflags(write=False)


@dataclass(frozen=True)
class _PartitionResidualArchive:
    """Sorted strictly causal residual history inside one ``FM-8`` partition for 19Q calibration."""

    session_ids: np.ndarray  # [M] int64
    decision_ts_ns: np.ndarray  # [M] int64
    matured_at_ts_ns: np.ndarray | None  # [M] int64 or None
    release_ts_ns: np.ndarray  # [M] int64 (earliest permissible query decision_ts_ns incl. gap!)
    residuals: np.ndarray  # [M] float64 (y - oof_pred)
    has_verified_maturity: bool


def _calibrate_quantiles_from_residuals_fp64(
    point_pred: float,
    elig_residuals: np.ndarray,
    *,
    min_cal_residuals: int,
    default_scale: float,
    min_scale: float,
) -> np.ndarray:
    """Compute monotone 19-quantile vector from strictly prior matured residuals in ``FP64``."""
    n_el = int(elig_residuals.size)
    if n_el >= min_cal_residuals:
        r_scaled, r_shift = _dyadic_prescale_fp64(elig_residuals)
        q_scaled = np.asarray(
            np.quantile(r_scaled, CANONICAL_19Q_TAUS),
            dtype=np.float64,
        )
        q_off = np.empty_like(q_scaled)
        for qi, qv in enumerate(q_scaled.tolist()):
            try:
                q_off[qi] = math.ldexp(qv, -r_shift)
            except OverflowError:
                q_off[qi] = math.copysign(_FP64_MAX, qv)
    elif n_el >= 2:
        r_scaled, r_shift = _dyadic_prescale_fp64(elig_residuals)
        sd_scaled = float(np.std(r_scaled, ddof=1))
        try:
            sd = math.ldexp(sd_scaled, -r_shift)
        except OverflowError:
            sd = default_scale
        sd = max(sd if math.isfinite(sd) else default_scale, min_scale)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            q_off = _Z_19Q_FP64 * sd
    else:
        q_off = _Z_19Q_FP64 * default_scale
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        q_row = float(point_pred) + q_off
    return np.maximum.accumulate(q_row)


class PurgedGBDTExternalAdapter:
    """``EXT-1``: External non-neural tabular SOTA wrapping ``B1`` ``PurgedGBDTResidualTeacher``.

    Fits one independent ``PurgedGBDTResidualTeacher`` per horizon ``h`` (zero ``sqrt(h)`` target
    fabrication!), strictly per ``FM-8`` partition, with strictly causal matured-only empirical
    residual 19-quantile calibration directly consumable by ``B7`` ``V15Canonical45MetricsEngine``.
    """

    rival_id: ClassVar[str] = "EXT-1"
    rival_name: ClassVar[str] = "Qlib-LightGBM / PurgedGBDT (B1 Adapter)"
    paradigm: ClassVar[str] = "Tabular Gradient-Boosted Decision Trees (Non-Neural)"
    reference_citation: ClassVar[str] = (
        "Ke et al. (NeurIPS 2017, LightGBM) / Qlib Alpha158 / V15 B1 PurgedGBDTResidualTeacher"
    )
    role: ClassVar[Literal["EXTERNAL_SOTA_BENCHMARK"]] = EXTERNAL_RIVAL_ROLE
    is_canonical_family: ClassVar[Literal[False]] = False
    canonical_families: ClassVar[tuple[str, ...]] = CANONICAL_FIVE_FAMILIES

    def __init__(self, config: PurgedGBDTExternalConfig | None = None, **kwargs: Any) -> None:
        assert_strict_ieee_fp32_runtime()
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword arguments, not both")
        self.config = config if config is not None else PurgedGBDTExternalConfig(**kwargs)
        self._teachers: list[PurgedGBDTResidualTeacher] = []
        base_cfg = self.config.teacher_config
        for h in range(self.config.num_horizons):
            h_cfg = PurgedGBDTTeacherConfig(
                backend=base_cfg.backend,
                max_horizon_sessions=base_cfg.max_horizon_sessions,
                purge_gap_sessions=base_cfg.purge_gap_sessions,
                embargo_sessions=base_cfg.embargo_sessions,
                val_block_sessions=base_cfg.val_block_sessions,
                val_fold_boundaries=base_cfg.val_fold_boundaries,
                min_train_sessions=base_cfg.min_train_sessions,
                n_estimators=base_cfg.n_estimators,
                max_depth=base_cfg.max_depth,
                learning_rate=base_cfg.learning_rate,
                l2_regularization=base_cfg.l2_regularization,
                leaf_embedding_dim=base_cfg.leaf_embedding_dim,
                calibrate_oof=base_cfg.calibrate_oof,
                data_mode=base_cfg.data_mode,
                require_cert_clocks=base_cfg.require_cert_clocks,
                scale_min=base_cfg.scale_min,
                clip_limit=base_cfg.clip_limit,
                min_active_samples=base_cfg.min_active_samples,
                seed=(int(base_cfg.seed) + h * 1009) & 0x7FFFFFFF,
            )
            self._teachers.append(PurgedGBDTResidualTeacher(h_cfg))
        self._residual_archives: list[
            dict[tuple[MarketId, InstrumentType], _PartitionResidualArchive]
        ] = [{} for _ in range(self.config.num_horizons)]
        self._n_features: int = 0
        self._fitted_with_matured_ts: bool = False

    @property
    def is_fitted(self) -> bool:
        return bool(self._teachers) and all(t.is_fitted for t in self._teachers)

    @property
    def backend_used(self) -> str:
        return self._teachers[0].backend_used

    def parameter_count(self) -> int:
        """Non-neural tree baseline carries strictly ``0`` neural ``nn.Parameter`` scalars."""
        return 0

    def describe(self) -> ExternalRivalMetadata:
        return ExternalRivalMetadata(
            rival_id=self.rival_id,
            name=f"{self.rival_name} [{self.backend_used}]",
            paradigm=self.paradigm,
            citation=self.reference_citation,
            param_count=0,
            role=EXTERNAL_RIVAL_ROLE,
            is_canonical_family=False,
            canonical_families=CANONICAL_FIVE_FAMILIES,
            precision_policy=STRICT_FP32_PRECISION_POLICY,
            mode_a_eligible=True,
        )

    def get_teacher(self, horizon_index: int = 0) -> PurgedGBDTResidualTeacher:
        h = _require_strict_int(
            horizon_index, "horizon_index", min_value=0, max_value=self.config.num_horizons - 1
        )
        return self._teachers[h]

    @staticmethod
    def _normalize_presence_2d(
        presence_i8: np.ndarray | None, n_rows: int, n_feat: int
    ) -> np.ndarray | None:
        if presence_i8 is None:
            return None
        if not isinstance(presence_i8, np.ndarray) or presence_i8.dtype != np.dtype(np.int8):
            raise TypeError(
                f"presence_i8 must be numpy int8 array, got "
                f"{type(presence_i8).__name__} ({getattr(presence_i8, 'dtype', None)})"
            )
        if not bool(np.all((presence_i8 == ERA_ABSENT) | (presence_i8 == 0) | (presence_i8 == 1))):
            raise ValueError("presence_i8 contains values outside {-1, 0, +1}")
        if presence_i8.shape == (n_rows, n_feat):
            return presence_i8
        if presence_i8.shape == (n_rows,):
            return np.broadcast_to(presence_i8[:, None], (n_rows, n_feat)).copy()
        raise ValueError(
            f"presence_i8 shape {presence_i8.shape} must be ({n_rows},) or ({n_rows}, {n_feat})"
        )

    def fit_predict_oof(
        self,
        features: np.ndarray | Tensor,
        targets: np.ndarray | Tensor,
        *,
        session_ids: np.ndarray,
        market_ids: np.ndarray,
        instrument_types: np.ndarray,
        decision_ts_ns: np.ndarray,
        origin_session_ts_ns: np.ndarray | None = None,
        public_avail_ts_ns: np.ndarray | None = None,
        matured_at_ts_ns: np.ndarray | None = None,
        presence_i8: np.ndarray | None = None,
        fold_calendar: Mapping[Any, Any] | None = None,
        fit_final_live_models: bool = True,
        crypto_midnight_event: Literal["open", "close"] = "open",
    ) -> PurgedGBDTExternalOOFOutput:
        """Fit per-horizon purged walk-forward GBDTs and produce causal 19Q OOF outputs."""
        assert_strict_ieee_fp32_runtime()
        feat_raw = _validate_ieee_float_ndarray(features, "features", ndim=2, require_finite=False)
        n_rows, n_feat = feat_raw.shape
        if n_rows == 0 or n_feat == 0:
            raise ValueError(f"features must be non-empty 2D, got {feat_raw.shape}")

        pres_2d = self._normalize_presence_2d(presence_i8, n_rows, n_feat)
        if pres_2d is not None:
            active_cell = pres_2d >= 0
            row_active = np.any(active_cell, axis=1)
            if not bool(np.all(np.isfinite(feat_raw[active_cell]))):
                raise ValueError("features contains non-finite value in active cell")
            feat_clean = np.where(active_cell, feat_raw, 0.0)
        else:
            if not bool(np.all(np.isfinite(feat_raw))):
                raise ValueError("features contains non-finite values")
            row_active = np.ones(n_rows, dtype=np.bool_)
            feat_clean = np.array(feat_raw, dtype=np.float64, copy=True)

        y_raw = _validate_ieee_float_ndarray(targets, "targets", require_finite=False)
        n_h = self.config.num_horizons
        if y_raw.ndim == 1:
            if n_h != 1:
                raise ValueError(f"1D targets requires num_horizons=1, got num_horizons={n_h}")
            y_2d = y_raw.reshape(n_rows, 1)
        elif y_raw.ndim == 2:
            if y_raw.shape != (n_rows, n_h):
                raise ValueError(f"targets shape {y_raw.shape} != ({n_rows}, {n_h})")
            y_2d = y_raw
        else:
            raise ValueError(f"targets must be 1D or 2D, got shape {y_raw.shape}")

        if not bool(np.all(np.isfinite(y_2d[row_active]))):
            raise ValueError("targets contains non-finite values on active rows")
        y_clean = np.where(row_active[:, None], y_2d, 0.0)

        sess_i = as_checked_int64_1d(session_ids, "session_ids", expected_len=n_rows)
        mkt_i = as_checked_int64_1d(
            market_ids, "market_ids", expected_len=n_rows, expected_enum_cls=MarketId
        )
        inst_i = as_checked_int64_1d(
            instrument_types,
            "instrument_types",
            expected_len=n_rows,
            expected_enum_cls=InstrumentType,
        )
        dec_i = as_checked_int64_1d(decision_ts_ns, "decision_ts_ns", expected_len=n_rows)
        mat_i = (
            None
            if matured_at_ts_ns is None
            else as_checked_int64_1d(matured_at_ts_ns, "matured_at_ts_ns", expected_len=n_rows)
        )
        enforce_mode_a_timestamps(
            self.config.teacher_config.data_mode,
            decision_ts_ns=dec_i,
            label_avail_ts_ns=mat_i,
            forbid_zero_sentinel=False,
        )

        leaf_dim = self.config.teacher_config.leaf_embedding_dim
        point_out = np.zeros((n_rows, n_h), dtype=np.float32)
        q19_out = np.zeros((n_rows, n_h, NUM_CANONICAL_QUANTILES), dtype=np.float32)
        valid_out = np.zeros((n_rows, n_h), dtype=np.bool_)
        leaf_out = np.zeros((n_rows, n_h, leaf_dim), dtype=np.float32)
        receipts_all: list[tuple[FoldPurgeReceipt, ...]] = []
        part_keys_ref: tuple[tuple[MarketId, InstrumentType], ...] = ()
        total_gap = (
            self.config.teacher_config.purge_gap_sessions
            + self.config.teacher_config.embargo_sessions
        )

        for h in range(n_h):
            oof_res: PurgedGBDTOOFResult = self._teachers[h].fit_predict_oof(
                feat_clean,
                y_clean[:, h],
                session_ids=sess_i,
                market_ids=mkt_i,
                instrument_types=inst_i,
                decision_ts_ns=dec_i,
                origin_session_ts_ns=origin_session_ts_ns,
                public_avail_ts_ns=public_avail_ts_ns,
                matured_at_ts_ns=mat_i,
                presence_i8=pres_2d,
                fold_calendar=fold_calendar,
                fit_final_live_models=fit_final_live_models,
                crypto_midnight_event=crypto_midnight_event,
            )
            if h == 0:
                part_keys_ref = oof_res.partition_keys
            receipts_all.append(oof_res.fold_receipts)
            oof_p = oof_res.oof_predictions
            oof_v = oof_res.oof_valid_mask & row_active
            valid_out[:, h] = oof_v
            point_out[:, h] = np.where(oof_v, oof_p, 0.0).astype(np.float32)
            leaf_out[:, h, :] = np.where(oof_v[:, None], oof_res.leaf_embeddings, 0.0).astype(
                np.float32
            )

            pub_i_fit = (
                None
                if public_avail_ts_ns is None
                else as_checked_int64_1d(
                    public_avail_ts_ns, "public_avail_ts_ns", expected_len=n_rows
                )
            )
            orig_i_fit = (
                None
                if origin_session_ts_ns is None
                else as_checked_int64_1d(
                    origin_session_ts_ns, "origin_session_ts_ns", expected_len=n_rows
                )
            )
            archives_h: dict[tuple[MarketId, InstrumentType], _PartitionResidualArchive] = {}
            for key in oof_res.partition_keys:
                mkt_e, inst_e = key
                in_part = (mkt_i == int(mkt_e)) & (inst_i == int(inst_e)) & oof_v
                p_idxs = np.nonzero(in_part)[0]
                if p_idxs.size == 0:
                    continue
                p_sess = sess_i[p_idxs]
                p_dec = dec_i[p_idxs]
                p_orig = p_dec if orig_i_fit is None else orig_i_fit[p_idxs]
                p_pub = None if pub_i_fit is None else pub_i_fit[p_idxs]
                p_mat = None if mat_i is None else mat_i[p_idxs]
                p_resid = y_clean[p_idxs, h] - oof_p[p_idxs]

                # Compute exact per-row causal release timestamp enforcing decision < query,
                # public_avail < query, matured_at < query, AND full (purge + embargo)
                # exchange sessions strictly between residual origin and query (B1 L909 rule!).
                ex_ords = resolve_exchange_session_ordinals(
                    mkt_e, p_orig, crypto_midnight_event=crypto_midnight_event
                )
                uniq_ex = {int(v) for v in np.unique(ex_ords)}
                ex_release_map: dict[int, int] = {}
                for ex_v in uniq_ex:
                    try:
                        ex_release_map[ex_v] = int(
                            _exchange_session_open_close_ns(
                                mkt_e,
                                ex_v + total_gap + 1,
                                crypto_midnight_event=crypto_midnight_event,
                            )[0]
                        )
                    except ValueError:
                        ex_release_map[ex_v] = INT64_MAX
                # Also incorporate partition session_id embargo release timestamp so sparse/weekly
                # panels keep bit-exact OOF vs predict(allow_historical_fold_routing=True) parity!
                all_part = (mkt_i == int(mkt_e)) & (inst_i == int(inst_e)) & row_active
                ap_sess = sess_i[all_part]
                ap_dec = dec_i[all_part]
                sorted_ap_sess = [int(v) for v in np.unique(ap_sess)]
                ap_min_dec = [int(np.min(ap_dec[ap_sess == sv])) for sv in sorted_ap_sess]
                # Suffix minimum guards against any non-increasing intraday ordering across IDs.
                for idx_s in range(len(ap_min_dec) - 2, -1, -1):
                    if ap_min_dec[idx_s + 1] < ap_min_dec[idx_s]:
                        ap_min_dec[idx_s] = ap_min_dec[idx_s + 1]
                max_fit_dec_part = int(np.max(ap_dec))
                post_fit_floor = max_fit_dec_part + 1 if max_fit_dec_part < INT64_MAX else INT64_MAX
                sess_release_map: dict[int, int] = {}
                ptr = 0
                n_ap_s = len(sorted_ap_sess)
                for sv in sorted_ap_sess:
                    target_s = sv + total_gap + 1
                    while ptr < n_ap_s and sorted_ap_sess[ptr] < target_s:
                        ptr += 1
                    sess_release_map[sv] = ap_min_dec[ptr] if ptr < n_ap_s else post_fit_floor

                p_release = np.empty(p_idxs.size, dtype=np.int64)
                for lk in range(p_idxs.size):
                    rel = max(
                        int(p_dec[lk]) + 1,
                        ex_release_map[int(ex_ords[lk])],
                        sess_release_map[int(p_sess[lk])],
                    )
                    if p_pub is not None:
                        rel = max(rel, int(p_pub[lk]) + 1)
                    if p_mat is not None:
                        rel = max(rel, int(p_mat[lk]) + 1)
                    p_release[lk] = rel

                archives_h[key] = _PartitionResidualArchive(
                    session_ids=p_sess.copy(),
                    decision_ts_ns=p_dec.copy(),
                    matured_at_ts_ns=None if p_mat is None else p_mat.copy(),
                    release_ts_ns=p_release,
                    residuals=p_resid.copy(),
                    has_verified_maturity=(p_mat is not None),
                )
                for local_k, row_idx in enumerate(p_idxs):
                    s_cur = int(p_sess[local_k])
                    d_cur = int(p_dec[local_k])
                    elig = (p_sess <= s_cur - total_gap - 1) & (p_release <= d_cur)
                    q_row = _calibrate_quantiles_from_residuals_fp64(
                        float(oof_p[row_idx]),
                        p_resid[elig],
                        min_cal_residuals=self.config.min_cal_residuals,
                        default_scale=self.config.default_residual_scale,
                        min_scale=self.config.min_residual_scale,
                    )
                    q19_out[row_idx, h, :] = q_row.astype(np.float32)
            self._residual_archives[h] = archives_h

        self._n_features = n_feat
        self._fitted_with_matured_ts = mat_i is not None
        return PurgedGBDTExternalOOFOutput(
            point_fp32=point_out,
            quantiles_19_fp32=q19_out,
            oof_valid_mask=valid_out,
            leaf_embeddings_fp32=leaf_out,
            backend_used=self.backend_used,
            fold_receipts_by_horizon=tuple(receipts_all),
            partition_keys=part_keys_ref,
        )

    def predict(
        self,
        features: np.ndarray | Tensor,
        *,
        market_ids: np.ndarray,
        instrument_types: np.ndarray,
        decision_ts_ns: np.ndarray,
        public_avail_ts_ns: np.ndarray | None = None,
        presence_i8: np.ndarray | None = None,
        allow_historical_fold_routing: bool = False,
        strict_finite_inputs: bool = True,
    ) -> PurgedGBDTExternalPredictOutput:
        """Predict strictly per ``FM-8`` partition enforcing causal ``as_of_min_decision_ts_ns``."""
        assert_strict_ieee_fp32_runtime()
        _require_strict_bool(allow_historical_fold_routing, "allow_historical_fold_routing")
        _require_strict_bool(strict_finite_inputs, "strict_finite_inputs")
        if not self.is_fitted:
            raise RuntimeError("PurgedGBDTExternalAdapter must be fitted before predict()")
        if allow_historical_fold_routing and not self._fitted_with_matured_ts:
            raise ValueError(
                "MATURITY_CLOCK_REQUIRED_FOR_HISTORICAL_ROUTING: "
                "predict(allow_historical_fold_routing=True) requires explicit matured_at_ts_ns "
                "during fit_predict_oof() to prevent immature-label quantile calibration leakage."
            )

        feat_raw = _validate_ieee_float_ndarray(features, "features", ndim=2, require_finite=False)
        n_rows, n_feat = feat_raw.shape
        if n_feat != self._n_features:
            raise ValueError(f"Expected {self._n_features} features, got {n_feat}")
        pres_2d = self._normalize_presence_2d(presence_i8, n_rows, n_feat)

        mkt_i = as_checked_int64_1d(
            market_ids, "market_ids", expected_len=n_rows, expected_enum_cls=MarketId
        )
        inst_i = as_checked_int64_1d(
            instrument_types,
            "instrument_types",
            expected_len=n_rows,
            expected_enum_cls=InstrumentType,
        )
        dec_i = as_checked_int64_1d(decision_ts_ns, "decision_ts_ns", expected_len=n_rows)
        pub_i = (
            None
            if public_avail_ts_ns is None
            else as_checked_int64_1d(public_avail_ts_ns, "public_avail_ts_ns", expected_len=n_rows)
        )
        enforce_mode_a_timestamps(
            self.config.teacher_config.data_mode,
            decision_ts_ns=dec_i,
            public_avail_ts_ns=pub_i,
            forbid_zero_sentinel=False,
        )

        active_cell = (
            np.ones((n_rows, n_feat), dtype=np.bool_) if pres_2d is None else (pres_2d >= 0)
        )
        row_active = np.any(active_cell, axis=1)
        row_finite = np.all(np.isfinite(feat_raw) | (~active_cell), axis=1)
        if strict_finite_inputs and not bool(np.all(row_finite)):
            raise ValueError("features contains non-finite value in active cell")

        n_h = self.config.num_horizons
        leaf_dim = self.config.teacher_config.leaf_embedding_dim
        point_out = np.zeros((n_rows, n_h), dtype=np.float32)
        q19_out = np.zeros((n_rows, n_h, NUM_CANONICAL_QUANTILES), dtype=np.float32)
        leaf_out = np.zeros((n_rows, n_h, leaf_dim), dtype=np.float32)

        # Evaluate partition-by-partition so an active NaN in one market NEVER affects another!
        fm8_codes = compute_fm8_partition_codes(mkt_i, inst_i)
        for code in sorted({int(c) for c in np.unique(fm8_codes)}):
            p_rows = np.nonzero(fm8_codes == code)[0]
            clean_active = p_rows[row_active[p_rows] & row_finite[p_rows]]
            bad_active = p_rows[row_active[p_rows] & (~row_finite[p_rows])]
            mkt_e = coerce_market_id(int(code // FM8_INSTRUMENT_STRIDE))
            inst_e = coerce_instrument_type(int(code % FM8_INSTRUMENT_STRIDE))
            key = (mkt_e, inst_e)
            if bad_active.size > 0:
                # Verify partition is fitted & as-of timestamps are lawful even for all-NaN rows!
                zero_probe = np.zeros((bad_active.size, n_feat), dtype=np.float64)
                bad_pres = None if pres_2d is None else pres_2d[bad_active]
                bad_pub = None if pub_i is None else pub_i[bad_active]
                for h in range(n_h):
                    self._teachers[h].predict(
                        zero_probe,
                        market_ids=mkt_i[bad_active],
                        instrument_types=inst_i[bad_active],
                        decision_ts_ns=dec_i[bad_active],
                        public_avail_ts_ns=bad_pub,
                        presence_i8=bad_pres,
                        allow_historical_fold_routing=allow_historical_fold_routing,
                    )
                point_out[bad_active, :] = np.float32(np.nan)
                q19_out[bad_active, :, :] = np.float32(np.nan)
                leaf_out[bad_active, :, :] = np.float32(np.nan)
            if clean_active.size == 0:
                continue

            sub_x = np.where(active_cell[clean_active], feat_raw[clean_active], 0.0)
            sub_pres = None if pres_2d is None else pres_2d[clean_active]
            sub_pub = None if pub_i is None else pub_i[clean_active]

            for h in range(n_h):
                teacher = self._teachers[h]
                preds_h, embs_h = teacher.predict(
                    sub_x,
                    market_ids=mkt_i[clean_active],
                    instrument_types=inst_i[clean_active],
                    decision_ts_ns=dec_i[clean_active],
                    public_avail_ts_ns=sub_pub,
                    presence_i8=sub_pres,
                    allow_historical_fold_routing=allow_historical_fold_routing,
                )
                point_out[clean_active, h] = preds_h.astype(np.float32)
                leaf_out[clean_active, h, :] = embs_h.astype(np.float32)
                arch = self._residual_archives[h].get(key)
                if not allow_historical_fold_routing:
                    cutoff_ts = teacher.get_as_of_min_decision_ts_ns(mkt_e, inst_e)
                    if arch is None:
                        elig_res = np.empty(0, dtype=np.float64)
                    else:
                        elig_res = arch.residuals[arch.release_ts_ns <= cutoff_ts]
                    for loc_i, r_idx in enumerate(clean_active):
                        q19_out[r_idx, h, :] = _calibrate_quantiles_from_residuals_fp64(
                            float(preds_h[loc_i]),
                            elig_res,
                            min_cal_residuals=self.config.min_cal_residuals,
                            default_scale=self.config.default_residual_scale,
                            min_scale=self.config.min_residual_scale,
                        ).astype(np.float32)
                else:
                    if arch is not None and not arch.has_verified_maturity:
                        raise ValueError(
                            "MATURITY_CLOCK_REQUIRED_FOR_HISTORICAL_ROUTING: missing verified "
                            f"matured_at_ts_ns archive for partition {key}."
                        )
                    for loc_i, r_idx in enumerate(clean_active):
                        d_cur = int(dec_i[r_idx])
                        if arch is None:
                            elig_res = np.empty(0, dtype=np.float64)
                        else:
                            # Strictly enforces decision < d_cur, matured < d_cur, public_avail <
                            # d_cur, AND full (purge_gap + embargo) exchange sessions!
                            elig_res = arch.residuals[arch.release_ts_ns <= d_cur]
                        q19_out[r_idx, h, :] = _calibrate_quantiles_from_residuals_fp64(
                            float(preds_h[loc_i]),
                            elig_res,
                            min_cal_residuals=self.config.min_cal_residuals,
                            default_scale=self.config.default_residual_scale,
                            min_scale=self.config.min_residual_scale,
                        ).astype(np.float32)

        return PurgedGBDTExternalPredictOutput(
            point_fp32=point_out,
            quantiles_19_fp32=q19_out,
            leaf_embeddings_fp32=leaf_out,
        )

    def predict_tensor(
        self,
        x: Tensor,
        *,
        market_ids: np.ndarray | Tensor,
        instrument_types: np.ndarray | Tensor,
        decision_ts_ns: np.ndarray | Tensor,
        decision_ts_axis: Literal["auto", "time", "asset"] = "auto",
        presence_i8: Tensor | None = None,
        decision_step: int | None = None,
        output_mode: OutputMode | None = None,
        allow_historical_fold_routing: bool = False,
        strict_finite_inputs: bool = False,
    ) -> Tensor:
        """Predict directly on a ``(B, N, T, F)`` ``torch.float32`` panel at ``decision_step``."""
        _assert_strict_fp32_tensor(x, "x")
        assert_strict_ieee_fp32_runtime(x.device)
        if type(decision_ts_axis) is not str or decision_ts_axis not in ("auto", "time", "asset"):
            raise ValueError(
                f"decision_ts_axis must be 'auto', 'time', or 'asset', got {decision_ts_axis!r}"
            )
        if x.ndim != 4:
            raise ValueError(f"Expected 4D (B, N, T, F) tensor, got {tuple(x.shape)}")
        bsz, n_assets, t_len, n_feat = x.shape
        if bsz < 1 or n_assets < 1 or t_len < 1 or n_feat < 1:
            raise ValueError(
                f"EXT-1 predict_tensor received empty dimension in shape {tuple(x.shape)}"
            )
        step = _normalize_decision_step(decision_step, t_len)
        x_step = x[:, :, step, :].detach().cpu().numpy().reshape(bsz * n_assets, n_feat)

        pres_np: np.ndarray | None = None
        if presence_i8 is not None:
            active_4d = _resolve_presence_mask_bntf(
                presence_i8, shape_bntf=(bsz, n_assets, t_len, n_feat), device=x.device
            )
            step_act = (
                active_4d[:, :, step, :].detach().cpu().numpy().reshape(bsz * n_assets, n_feat)
            )
            pres_np = np.where(step_act, np.int8(1), np.int8(ERA_ABSENT))

        mkt_raw = _as_checked_signed_int64_tensor_or_array(market_ids, "market_ids")
        inst_raw = _as_checked_signed_int64_tensor_or_array(instrument_types, "instrument_types")
        if mkt_raw.shape == (n_assets,):
            mkt_flat = np.broadcast_to(mkt_raw[None, :], (bsz, n_assets)).reshape(-1)
        elif mkt_raw.shape == (bsz, n_assets):
            mkt_flat = mkt_raw.reshape(-1)
        else:
            raise ValueError(
                f"market_ids shape {mkt_raw.shape} incompatible with ({bsz}, {n_assets})"
            )
        if inst_raw.shape == (n_assets,):
            inst_flat = np.broadcast_to(inst_raw[None, :], (bsz, n_assets)).reshape(-1)
        elif inst_raw.shape == (bsz, n_assets):
            inst_flat = inst_raw.reshape(-1)
        else:
            raise ValueError(
                f"instrument_types shape {inst_raw.shape} incompatible with ({bsz}, {n_assets})"
            )

        dec_raw = _as_checked_signed_int64_tensor_or_array(decision_ts_ns, "decision_ts_ns")
        if dec_raw.shape == (t_len,) and decision_ts_axis in ("auto", "time"):
            _validate_timestamps_ns(
                dec_raw,
                batch_size=bsz,
                time_len=t_len,
                data_mode=self.config.teacher_config.data_mode,
            )
            dec_flat = np.full(bsz * n_assets, int(dec_raw[step]), dtype=np.int64)
        elif (
            dec_raw.ndim == 2 and dec_raw.shape == (bsz, t_len) and dec_raw.shape == (bsz, n_assets)
        ):
            if decision_ts_axis == "auto":
                raise ValueError(
                    f"AMBIGUOUS_DECISION_TS_SHAPE: decision_ts_ns shape {dec_raw.shape} matches "
                    f"both (B, T) and (B, N) because N == T == {n_assets}; pass explicit "
                    "decision_ts_axis='time' or decision_ts_axis='asset'."
                )
            if decision_ts_axis == "time":
                _validate_timestamps_ns(
                    dec_raw,
                    batch_size=bsz,
                    time_len=t_len,
                    data_mode=self.config.teacher_config.data_mode,
                )
                dec_flat = np.repeat(dec_raw[:, step], n_assets)
            else:
                dec_flat = dec_raw.reshape(-1)
        elif dec_raw.shape == (bsz, t_len) and decision_ts_axis in ("auto", "time"):
            _validate_timestamps_ns(
                dec_raw,
                batch_size=bsz,
                time_len=t_len,
                data_mode=self.config.teacher_config.data_mode,
            )
            dec_flat = np.repeat(dec_raw[:, step], n_assets)
        elif dec_raw.shape == (bsz, n_assets) and decision_ts_axis in ("auto", "asset"):
            dec_flat = dec_raw.reshape(-1)
        else:
            raise ValueError(
                f"decision_ts_ns shape {dec_raw.shape} incompatible with "
                f"({bsz}, {n_assets}, {t_len}) for decision_ts_axis={decision_ts_axis!r}"
            )

        res = self.predict(
            x_step,
            market_ids=mkt_flat,
            instrument_types=inst_flat,
            decision_ts_ns=dec_flat,
            presence_i8=pres_np,
            allow_historical_fold_routing=allow_historical_fold_routing,
            strict_finite_inputs=strict_finite_inputs,
        )
        req_mode = (
            self.config.output_mode if output_mode is None else _validate_output_mode(output_mode)
        )
        if req_mode == "quantiles_19":
            arr = res.quantiles_19_fp32.reshape(
                bsz, n_assets, self.config.num_horizons, NUM_CANONICAL_QUANTILES
            )
        else:
            arr = res.point_fp32.reshape(bsz, n_assets, self.config.num_horizons)
        return torch.from_numpy(arr.copy()).to(device=x.device, dtype=torch.float32)

    __call__ = predict_tensor


# ---------------------------------------------------------------------------
# EXT-2: TabMRealMLPExternalRival (TabM ICLR 2025 + RealMLP NeurIPS 2024)
# ---------------------------------------------------------------------------


class PeriodicNumericalEmbedding(_StrictIEEEFP32ModuleMixin):
    """``RealMLP`` / ``PLR`` periodic numerical embedding with learned per-feature scaling.

    References:
    - Gorishniy et al., *On Embeddings for Numerical Features in Tabular Deep Learning*
      (NeurIPS 2022, ``arXiv:2203.05556``)
    - Holzmüller et al., *Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular
      Data* (``RealMLP``, NeurIPS 2024, ``arXiv:2407.04491``)
    """

    def __init__(
        self,
        num_features: int,
        num_frequencies: int = 4,
        embed_dim_per_feature: int = 8,
        *,
        freq_sigma: float = 0.25,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_features = _require_strict_int(num_features, "num_features", min_value=1)
        self.num_frequencies = _require_strict_int(num_frequencies, "num_frequencies", min_value=1)
        self.embed_dim_per_feature = _require_strict_int(
            embed_dim_per_feature, "embed_dim_per_feature", min_value=2
        )
        self.freq_sigma = _require_finite_float(freq_sigma, "freq_sigma", strictly_positive=True)
        seed_i = _require_strict_int(init_seed, "init_seed")
        with torch.random.fork_rng(devices=()):
            torch.default_generator.manual_seed(seed_i & 0x7FFFFFFF)
            self.feat_scale = nn.Parameter(torch.ones(self.num_features, dtype=torch.float32))
            self.frequencies = nn.Parameter(
                torch.randn(self.num_features, self.num_frequencies, dtype=torch.float32)
                * self.freq_sigma
            )
            self.phase = nn.Parameter(
                torch.zeros(self.num_features, self.num_frequencies, dtype=torch.float32)
            )
            in_per_feat = 1 + 2 * self.num_frequencies
            bound = 1.0 / math.sqrt(float(in_per_feat))
            self.proj_w = nn.Parameter(
                torch.empty(
                    self.num_features, in_per_feat, self.embed_dim_per_feature, dtype=torch.float32
                ).uniform_(-bound, bound)
            )
            self.proj_b = nn.Parameter(
                torch.zeros(self.num_features, self.embed_dim_per_feature, dtype=torch.float32)
            )

    @property
    def out_dim(self) -> int:
        return self.num_features * self.embed_dim_per_feature

    def forward(self, x: Tensor, active_mask: Tensor) -> Tensor:
        """Map ``(..., F)`` -> ``(..., F * embed_dim_per_feature)`` with exact ``FP64`` phases."""
        _assert_strict_fp32_tensor(x, "x")
        assert_strict_ieee_fp32_runtime(x.device)
        _assert_module_params_strict_fp32(self)
        if x.ndim < 1 or x.shape[-1] != self.num_features:
            raise ValueError(
                f"Expected >=1D input with trailing dim {self.num_features}, got {tuple(x.shape)}"
            )
        if not isinstance(active_mask, torch.Tensor) or active_mask.dtype != torch.bool:
            raise TypeError("active_mask must be a boolean torch.Tensor")
        if active_mask.device != x.device or active_mask.shape != x.shape:
            raise ValueError(
                f"active_mask shape/device ({tuple(active_mask.shape)}, {active_mask.device}) "
                f"must match x ({tuple(x.shape)}, {x.device})"
            )
        x_clean = torch.where(active_mask, x, torch.zeros_like(x))
        scaled = x_clean * self.feat_scale
        # Compute 2*pi*c*x + phi in upward IEEE FP64 for trigonometric phase stability.
        phase64 = (2.0 * math.pi) * scaled.to(dtype=torch.float64).unsqueeze(
            -1
        ) * self.frequencies.to(dtype=torch.float64) + self.phase.to(dtype=torch.float64)
        sin_p = torch.sin(phase64).to(dtype=torch.float32)
        cos_p = torch.cos(phase64).to(dtype=torch.float32)
        feat_basis = torch.cat([scaled.unsqueeze(-1), sin_p, cos_p], dim=-1)  # (..., F, 1+2M)
        emb = torch.einsum("...fi,fid->...fd", feat_basis, self.proj_w) + self.proj_b
        emb = F.silu(emb)
        emb = torch.where(active_mask.unsqueeze(-1), emb, torch.zeros_like(emb))
        return _guard_backward_fp32(emb.reshape(*x.shape[:-1], self.out_dim), self)


class TabMBatchEnsembleLinear(_StrictIEEEFP32ModuleMixin):
    """Parameter-efficient ``K``-member ``BatchEnsemble`` linear layer (``TabM``, ICLR 2025).

    Computes ``y_k = ((x_k * r_k) @ W^T) * s_k + b_k`` in pure IEEE ``torch.float32`` with shared
    weight matrix ``W`` and rank-1 diverse member adapters ``(r_k, s_k, b_k)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        ensemble_size: int,
        *,
        adapter_std: float = 0.2,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        self.in_features = _require_strict_int(in_features, "in_features", min_value=1)
        self.out_features = _require_strict_int(out_features, "out_features", min_value=1)
        self.ensemble_size = _require_strict_int(ensemble_size, "ensemble_size", min_value=1)
        self.adapter_std = _require_finite_float(adapter_std, "adapter_std", strictly_positive=True)
        seed_i = _require_strict_int(init_seed, "init_seed")
        with torch.random.fork_rng(devices=()):
            torch.default_generator.manual_seed(seed_i & 0x7FFFFFFF)
            self.weight = nn.Parameter(
                torch.empty(self.out_features, self.in_features, dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
            self.r = nn.Parameter(
                1.0
                + torch.randn(self.ensemble_size, self.in_features, dtype=torch.float32)
                * self.adapter_std
            )
            self.s = nn.Parameter(
                1.0
                + torch.randn(self.ensemble_size, self.out_features, dtype=torch.float32)
                * self.adapter_std
            )
            self.bias = nn.Parameter(
                torch.zeros(self.ensemble_size, self.out_features, dtype=torch.float32)
            )

    def forward(self, x: Tensor) -> Tensor:
        """Map ``(..., K, in_features)`` -> ``(..., K, out_features)`` strictly per member ``k``."""
        _assert_strict_fp32_tensor(x, "x")
        assert_strict_ieee_fp32_runtime(x.device)
        _assert_module_params_strict_fp32(self)
        if x.ndim < 2 or x.shape[-2] != self.ensemble_size or x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected >=2D input with trailing shape ({self.ensemble_size}, "
                f"{self.in_features}), got {tuple(x.shape)}"
            )
        scaled_in = x * self.r
        proj = F.linear(scaled_in, self.weight, bias=None)
        return _guard_backward_fp32(proj * self.s + self.bias, self)


@dataclass(frozen=True)
class TabMRealMLPExternalConfig:
    """Configuration for ``EXT-2`` (``TabMRealMLPExternalRival``)."""

    input_dim: int
    num_horizons: int = 1
    d_model: int = 64
    num_layers: int = 2
    ensemble_size: int = 8
    num_frequencies: int = 4
    embed_dim_per_feature: int = 8
    smooth_clip_bound: float = 4.0
    dropout: float = 0.0
    output_mode: OutputMode = "quantiles_19"
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    init_seed: int = 202

    def __post_init__(self) -> None:
        _require_strict_int(self.input_dim, "input_dim", min_value=1)
        _require_strict_int(self.num_horizons, "num_horizons", min_value=1)
        _require_strict_int(self.d_model, "d_model", min_value=4)
        _require_strict_int(self.num_layers, "num_layers", min_value=1)
        _require_strict_int(self.ensemble_size, "ensemble_size", min_value=1)
        _require_strict_int(self.num_frequencies, "num_frequencies", min_value=1)
        _require_strict_int(self.embed_dim_per_feature, "embed_dim_per_feature", min_value=2)
        _require_finite_float(self.smooth_clip_bound, "smooth_clip_bound", strictly_positive=True)
        _require_finite_float(self.dropout, "dropout", min_value=0.0, max_value=0.9)
        _validate_output_mode(self.output_mode)
        object.__setattr__(self, "data_mode", coerce_data_mode(self.data_mode))
        _require_strict_int(self.init_seed, "init_seed")


class TabMRealMLPExternalRival(_BaseExternalNeuralRival):
    """``EXT-2``: Pure ``FP32`` ``TabM`` ``K``-member ``BatchEnsemble`` + ``RealMLP`` PBLD rival.

    Strictly point-wise per ``(b, n, t)`` token: guaranteed ``0.000e+00`` future lookahead and
    ``0.000e+00`` ``FM-8`` cross-market bleed.
    """

    rival_id: ClassVar[str] = "EXT-2"
    rival_name: ClassVar[str] = "TabM + RealMLP (BatchEnsemble + PBLD)"
    paradigm: ClassVar[str] = "Modern Tabular Deep Learning (Static T=1 Ensemble)"
    reference_citation: ClassVar[str] = (
        "Gorishniy et al. (ICLR 2025, arXiv:2410.24210) + "
        "Holzmüller et al. (NeurIPS 2024, arXiv:2407.04491)"
    )

    def __init__(self, config: TabMRealMLPExternalConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword arguments, not both")
        cfg = config if config is not None else TabMRealMLPExternalConfig(**kwargs)
        self.config = cfg
        self.input_dim = cfg.input_dim
        self.num_horizons = cfg.num_horizons
        self.output_mode = cfg.output_mode
        self.data_mode = cfg.data_mode
        self.ensemble_size = cfg.ensemble_size

        seed = int(cfg.init_seed)
        self.pbld = PeriodicNumericalEmbedding(
            cfg.input_dim,
            num_frequencies=cfg.num_frequencies,
            embed_dim_per_feature=cfg.embed_dim_per_feature,
            init_seed=seed + 1,
        )
        # Include active feature mask indicator alongside smooth-clipped features + periodic basis
        in_stem_dim = self.pbld.out_dim + cfg.input_dim
        self.in_layer = TabMBatchEnsembleLinear(
            in_stem_dim, cfg.d_model, cfg.ensemble_size, init_seed=seed + 2
        )
        self.in_norm_w = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
        self.block_layers = nn.ModuleList(
            [
                TabMBatchEnsembleLinear(
                    cfg.d_model, cfg.d_model, cfg.ensemble_size, init_seed=seed + 10 + i
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.block_norm_ws = nn.ParameterList(
            [
                nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
                for _ in range(cfg.num_layers)
            ]
        )
        # RealMLP parametric activation temperature per layer
        self.act_scales = nn.Parameter(torch.ones(cfg.num_layers, dtype=torch.float32))
        self.drop = nn.Dropout(p=cfg.dropout)
        self.head_norm_w = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
        self.head = MonotoneQuantile19Head(
            cfg.d_model,
            cfg.num_horizons,
            output_mode=cfg.output_mode,
            init_seed=seed + 99,
        )

    def _encode_tokens(
        self,
        x_safe: Tensor,
        active_mask: Tensor,
        *,
        req_mode: OutputMode,
        return_member_preds: bool,
    ) -> Tensor:
        clipped = realmlp_smooth_clip(x_safe, bound=self.config.smooth_clip_bound)
        clipped = torch.where(active_mask, clipped, torch.zeros_like(clipped))
        pbld_emb = self.pbld(clipped, active_mask)
        pres_feat = active_mask.to(dtype=torch.float32)
        stem_in = torch.cat([pbld_emb, pres_feat], dim=-1)  # (..., in_stem_dim)
        # Replicate across K ensemble members
        h = stem_in.unsqueeze(-2).expand(*stem_in.shape[:-1], self.ensemble_size, stem_in.shape[-1])
        h = F.silu(fp64_safe_rmsnorm(self.in_layer(h), self.in_norm_w))
        for idx, (layer, norm_w) in enumerate(
            zip(self.block_layers, self.block_norm_ws, strict=True)
        ):
            residual = h
            z = fp64_safe_rmsnorm(h, norm_w)
            z = layer(z)
            # Parametric smooth activation scaling (RealMLP §3.2)
            a_scale = 0.5 + F.softplus(self.act_scales[idx])
            z = F.silu(z * a_scale) / a_scale
            z = self.drop(z)
            h = residual + z
        h = fp64_safe_rmsnorm(h, self.head_norm_w)
        member_out = self.head(h, output_mode=req_mode)  # (..., K, H[, 19])
        if return_member_preds:
            return member_out
        k_axis = -3 if req_mode == "quantiles_19" else -2
        return member_out.to(dtype=torch.float64).mean(dim=k_axis).to(dtype=torch.float32)

    def forward(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None = None,
        fm8_partition_ids: Any | None = None,
        market_ids: Any | None = None,
        instrument_types: Any | None = None,
        timestamps_ns: Any | None = None,
        decision_step: int | None = None,
        output_mode: OutputMode | None = None,
        data_mode: DataMode | str | int | None = None,
        strict_finite_inputs: bool = False,
        return_member_preds: bool = False,
    ) -> Tensor:
        """Predict at ``decision_step`` from ``(B, N, T, F)`` or static ``(B, N, F)``."""
        _require_strict_bool(strict_finite_inputs, "strict_finite_inputs")
        _require_strict_bool(return_member_preds, "return_member_preds")
        req_mode = self.output_mode if output_mode is None else _validate_output_mode(output_mode)
        if isinstance(x, torch.Tensor) and x.ndim == 3:
            x_4d = x.unsqueeze(2)
            pres_4d = (
                presence_i8.unsqueeze(2)
                if (isinstance(presence_i8, torch.Tensor) and presence_i8.ndim == 3)
                else presence_i8
            )
            step_use: int | None = 0 if decision_step is None else decision_step
        else:
            x_4d = x
            pres_4d = presence_i8
            step_use = decision_step

        x_4d, active_4d, _, _ = self._validate_common_4d(
            x_4d,
            presence_i8=pres_4d,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            data_mode=data_mode,
        )
        step = _normalize_decision_step(step_use, x_4d.shape[2])
        x_t = x_4d[:, :, step : step + 1, :]
        act_t = active_4d[:, :, step : step + 1, :]
        x_safe, active_step, step_fin = _sanitize_inputs_and_prefix_finite(
            x_t, act_t, strict_finite_inputs=strict_finite_inputs
        )
        raw_out = self._encode_tokens(
            x_safe[:, :, 0, :],
            act_t[:, :, 0, :],
            req_mode=req_mode,
            return_member_preds=return_member_preds,
        )
        return self._finalize_masked_output(raw_out, active_step[:, :, 0], step_fin[:, :, 0])

    def forward_sequence(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None = None,
        fm8_partition_ids: Any | None = None,
        market_ids: Any | None = None,
        instrument_types: Any | None = None,
        timestamps_ns: Any | None = None,
        output_mode: OutputMode | None = None,
        data_mode: DataMode | str | int | None = None,
        strict_finite_inputs: bool = False,
        return_member_preds: bool = False,
    ) -> Tensor:
        """Predict point-wise for every step ``t = 0..T-1`` -> ``(B, N, T, H[, 19])``."""
        _require_strict_bool(strict_finite_inputs, "strict_finite_inputs")
        _require_strict_bool(return_member_preds, "return_member_preds")
        req_mode = self.output_mode if output_mode is None else _validate_output_mode(output_mode)
        x_4d, active_4d, _, _ = self._validate_common_4d(
            x,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            data_mode=data_mode,
        )
        x_safe, active_step, step_fin = _sanitize_inputs_and_prefix_finite(
            x_4d, active_4d, strict_finite_inputs=strict_finite_inputs
        )
        raw_out = self._encode_tokens(
            x_safe, active_4d, req_mode=req_mode, return_member_preds=return_member_preds
        )
        return self._finalize_masked_output(raw_out, active_step, step_fin)


# ---------------------------------------------------------------------------
# Shared Exact IEEE FP32 Multi-Head Attention Block with QK-Norm & FP64 Softmax
# ---------------------------------------------------------------------------


class _StrictFP32MHABlock(nn.Module):
    """Exact IEEE ``FP32`` multi-head self-attention with ``fp64_safe_rmsnorm`` ``QK-Norm``."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        max_rel_bias_buckets: int = 0,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        self.d_model = _require_strict_int(d_model, "d_model", min_value=2)
        self.n_heads = _require_strict_int(n_heads, "n_heads", min_value=1)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.max_rel_bias_buckets = _require_strict_int(
            max_rel_bias_buckets, "max_rel_bias_buckets", min_value=0
        )

        with torch.random.fork_rng(devices=()):
            torch.default_generator.manual_seed(int(init_seed) & 0x7FFFFFFF)
            self.norm_w = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
            self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False, dtype=torch.float32)
            self.q_norm_w = nn.Parameter(torch.ones(self.head_dim, dtype=torch.float32))
            self.k_norm_w = nn.Parameter(torch.ones(self.head_dim, dtype=torch.float32))
            self.out_proj = nn.Linear(self.d_model, self.d_model, dtype=torch.float32)
            nn.init.xavier_uniform_(self.qkv.weight)
            nn.init.xavier_uniform_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
            if self.max_rel_bias_buckets > 0:
                self.rel_bias: nn.Parameter | None = nn.Parameter(
                    torch.zeros(self.n_heads, self.max_rel_bias_buckets, dtype=torch.float32)
                )
            else:
                self.rel_bias = None
        self.attn_drop = nn.Dropout(p=dropout)
        self.out_drop = nn.Dropout(p=dropout)

    def forward(
        self,
        h: Tensor,
        valid_attn_mask: Tensor,
        *,
        rel_dist_idx: Tensor | None = None,
    ) -> Tensor:
        """Apply Pre-RMSNorm + QK-Norm exact manual attention on ``(M, L, D)``.

        ``valid_attn_mask`` has boolean shape ``(M, 1, L, L)`` or ``(1, 1, L, L)`` where ``True``
        permits query ``q`` to attend to key ``k``.
        """
        m_batch, seq_len, d_mod = h.shape
        x_n = fp64_safe_rmsnorm(h, self.norm_w)
        qkv = self.qkv(x_n).view(m_batch, seq_len, 3, self.n_heads, self.head_dim)
        q = fp64_safe_rmsnorm(qkv[:, :, 0].transpose(1, 2), self.q_norm_w)
        k = fp64_safe_rmsnorm(qkv[:, :, 1].transpose(1, 2), self.k_norm_w)
        v = qkv[:, :, 2].transpose(1, 2)  # (M, H, L, d_h)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (M, H, L, L)
        if self.rel_bias is not None and rel_dist_idx is not None:
            clamped = rel_dist_idx.clamp(min=0, max=self.max_rel_bias_buckets - 1)
            scores = scores + self.rel_bias[:, clamped].unsqueeze(0)
        weights = _masked_softmax_fp64(scores, valid_attn_mask)
        weights = self.attn_drop(weights)
        ctx = torch.matmul(weights, v).transpose(1, 2).contiguous().view(m_batch, seq_len, d_mod)
        return h + self.out_drop(self.out_proj(ctx))


class _StrictFP32FFNBlock(nn.Module):
    """Exact IEEE ``FP32`` Pre-RMSNorm ``GELU`` feed-forward residual block."""

    def __init__(
        self,
        d_model: int,
        ffn_mult: int = 2,
        *,
        dropout: float = 0.0,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        self.d_model = _require_strict_int(d_model, "d_model", min_value=2)
        inner = self.d_model * _require_strict_int(ffn_mult, "ffn_mult", min_value=1)
        with torch.random.fork_rng(devices=()):
            torch.default_generator.manual_seed(int(init_seed) & 0x7FFFFFFF)
            self.norm_w = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
            self.fc1 = nn.Linear(self.d_model, inner, dtype=torch.float32)
            self.fc2 = nn.Linear(inner, self.d_model, dtype=torch.float32)
            nn.init.xavier_uniform_(self.fc1.weight)
            nn.init.zeros_(self.fc1.bias)
            nn.init.xavier_uniform_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, h: Tensor) -> Tensor:
        z = fp64_safe_rmsnorm(h, self.norm_w)
        z = self.drop(F.gelu(self.fc1(z)))
        return h + self.drop(self.fc2(z))


# ---------------------------------------------------------------------------
# EXT-3: MasterAAAI24ExternalRival (Li et al., AAAI 2024, arXiv:2312.15235)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MasterAAAI24ExternalConfig:
    """Configuration for ``EXT-3`` (``MasterAAAI24ExternalRival``)."""

    input_dim: int
    num_horizons: int = 1
    d_model: int = 64
    t_nhead: int = 4
    s_nhead: int = 2
    num_layers: int = 1
    market_context_dim: int | None = None  # None -> auto causal per-FM-8 [mean, std] (2 * F)
    gate_beta: float = 2.0
    ffn_mult: int = 2
    dropout: float = 0.0
    smooth_clip_bound: float = 8.0
    output_mode: OutputMode = "quantiles_19"
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    init_seed: int = 303

    def __post_init__(self) -> None:
        _require_strict_int(self.input_dim, "input_dim", min_value=1)
        _require_strict_int(self.num_horizons, "num_horizons", min_value=1)
        _require_strict_int(self.d_model, "d_model", min_value=4)
        _require_strict_int(self.t_nhead, "t_nhead", min_value=1)
        _require_strict_int(self.s_nhead, "s_nhead", min_value=1)
        if self.d_model % self.t_nhead != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by t_nhead ({self.t_nhead})"
            )
        if self.d_model % self.s_nhead != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by s_nhead ({self.s_nhead})"
            )
        _require_strict_int(self.num_layers, "num_layers", min_value=1)
        if self.market_context_dim is not None:
            _require_strict_int(self.market_context_dim, "market_context_dim", min_value=1)
        _require_finite_float(self.gate_beta, "gate_beta", strictly_positive=True)
        _require_strict_int(self.ffn_mult, "ffn_mult", min_value=1)
        _require_finite_float(self.dropout, "dropout", min_value=0.0, max_value=0.9)
        _require_finite_float(self.smooth_clip_bound, "smooth_clip_bound", strictly_positive=True)
        _validate_output_mode(self.output_mode)
        object.__setattr__(self, "data_mode", coerce_data_mode(self.data_mode))
        _require_strict_int(self.init_seed, "init_seed")


class _MasterLayer(nn.Module):
    """Single ``MASTER`` layer: causal intra-stock ``TAttention`` -> ``FM-8`` ``SAttention``."""

    def __init__(self, cfg: MasterAAAI24ExternalConfig, *, init_seed: int) -> None:
        super().__init__()
        self.t_attn = _StrictFP32MHABlock(
            cfg.d_model, cfg.t_nhead, dropout=cfg.dropout, init_seed=init_seed + 1
        )
        self.t_ffn = _StrictFP32FFNBlock(
            cfg.d_model, cfg.ffn_mult, dropout=cfg.dropout, init_seed=init_seed + 2
        )
        self.s_attn = _StrictFP32MHABlock(
            cfg.d_model, cfg.s_nhead, dropout=cfg.dropout, init_seed=init_seed + 3
        )
        self.s_ffn = _StrictFP32FFNBlock(
            cfg.d_model, cfg.ffn_mult, dropout=cfg.dropout, init_seed=init_seed + 4
        )

    def forward_partition(self, h_p: Tensor, active_p: Tensor, causal_t_mask: Tensor) -> Tensor:
        """Process one isolated ``FM-8`` partition ``h_p: (N_p, T, D)``, ``active_p: (N_p, T)``."""
        n_p, t_len, d_mod = h_p.shape
        # Intra-stock strictly causal temporal attention (s <= t and key s is active)
        t_valid = causal_t_mask.unsqueeze(0) & active_p[:, None, None, :]  # (N_p, 1, T, T)
        h_p = self.t_attn(h_p, t_valid)
        h_p = self.t_ffn(h_p)
        h_p = torch.where(active_p.unsqueeze(-1), h_p, torch.zeros_like(h_p))

        # Inter-stock spatial attention strictly inside partition p at each timestamp t
        h_s = h_p.transpose(0, 1).contiguous()  # (T, N_p, D)
        act_s = active_p.transpose(0, 1)  # (T, N_p)
        s_valid = act_s[:, None, :, None] & act_s[:, None, None, :]  # (T, 1, N_p, N_p)
        h_s = self.s_attn(h_s, s_valid)
        h_s = self.s_ffn(h_s)
        h_p = h_s.transpose(0, 1).contiguous()  # (N_p, T, D)
        h_p = torch.where(active_p.unsqueeze(-1), h_p, torch.zeros_like(h_p))
        if h_p.shape != (n_p, t_len, d_mod):
            raise RuntimeError(f"Unexpected h_p shape {tuple(h_p.shape)}")
        return h_p


class MasterAAAI24ExternalRival(_BaseExternalNeuralRival):
    """``EXT-3``: ``MASTER`` (Li et al., AAAI 2024) market-guided spatiotemporal Transformer.

    Physically slices and evaluates every legal ``FM-8`` partition independently so there is
    literal ``0.000e+00`` cross-market bleed (even under ``1e6`` or ``NaN`` injection in another
    market!), and strictly enforces lower-triangular temporal masks ``s <= t`` (literal
    ``0.000e+00`` future lookahead, even under future ``NaN`` injection!).
    """

    rival_id: ClassVar[str] = "EXT-3"
    rival_name: ClassVar[str] = "MASTER (AAAI 2024 Spatiotemporal Transformer)"
    paradigm: ClassVar[str] = "Market-Guided Intra-Stock + Inter-Stock Cross-Asset Transformer"
    reference_citation: ClassVar[str] = (
        "Li et al., MASTER: Market-Guided Stock Transformer for Stock Price Forecasting "
        "(AAAI 2024, arXiv:2312.15235)"
    )
    requires_fm8_partitions: ClassVar[bool] = True

    def __init__(self, config: MasterAAAI24ExternalConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword arguments, not both")
        cfg = config if config is not None else MasterAAAI24ExternalConfig(**kwargs)
        self.config = cfg
        self.input_dim = cfg.input_dim
        self.num_horizons = cfg.num_horizons
        self.output_mode = cfg.output_mode
        self.data_mode = cfg.data_mode
        self.gate_ctx_dim = (
            2 * cfg.input_dim if cfg.market_context_dim is None else cfg.market_context_dim
        )

        seed = int(cfg.init_seed)
        with torch.random.fork_rng(devices=()):
            torch.default_generator.manual_seed(seed & 0x7FFFFFFF)
            self.gate_proj = nn.Linear(self.gate_ctx_dim, cfg.input_dim, dtype=torch.float32)
            nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.5)
            nn.init.zeros_(self.gate_proj.bias)

            self.in_proj = nn.Linear(cfg.input_dim, cfg.d_model, dtype=torch.float32)
            nn.init.xavier_uniform_(self.in_proj.weight)
            nn.init.zeros_(self.in_proj.bias)

            self.pool_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False, dtype=torch.float32)
            self.pool_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False, dtype=torch.float32)
            self.pool_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False, dtype=torch.float32)
            self.pool_q_norm_w = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
            self.pool_k_norm_w = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
            self.head_norm_w = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
            nn.init.xavier_uniform_(self.pool_q.weight)
            nn.init.xavier_uniform_(self.pool_k.weight)
            nn.init.xavier_uniform_(self.pool_v.weight)

        self.layers = nn.ModuleList(
            [_MasterLayer(cfg, init_seed=seed + 20 * (i + 1)) for i in range(cfg.num_layers)]
        )
        self.head = MonotoneQuantile19Head(
            cfg.d_model,
            cfg.num_horizons,
            output_mode=cfg.output_mode,
            init_seed=seed + 999,
        )

    def _partition_market_context(
        self,
        x_p: Tensor,
        act_cell_p: Tensor,
        ext_ctx_p: Tensor | None,
    ) -> Tensor:
        """Compute strictly per-``FM-8``-partition, per-timestamp market context ``(N_p, T, C)``."""
        if ext_ctx_p is not None:
            return realmlp_smooth_clip(ext_ctx_p, bound=self.config.smooth_clip_bound)
        # Strictly within partition p at each timestamp t, in upward IEEE FP64!
        x64 = x_p.to(dtype=torch.float64)
        m64 = act_cell_p.to(dtype=torch.float64)
        cnt = m64.sum(dim=0, keepdim=True)  # (1, T, F)
        has_any = cnt > 0.0
        safe_cnt = torch.where(has_any, cnt, 1.0)
        mean64 = torch.where(has_any, (x64 * m64).sum(dim=0, keepdim=True) / safe_cnt, 0.0)
        diff = torch.where(act_cell_p, x64 - mean64, 0.0)
        var64 = torch.where(has_any, (diff * diff).sum(dim=0, keepdim=True) / safe_cnt, 0.0)
        std64 = torch.sqrt(var64 + 1e-8)
        summary = torch.cat([mean64, std64], dim=-1).to(dtype=torch.float32)  # (1, T, 2F)
        return summary.expand(x_p.shape[0], x_p.shape[1], summary.shape[-1])

    def _run_partition(
        self,
        x_p: Tensor,
        act_cell_p: Tensor,
        act_step_p: Tensor,
        ext_ctx_p: Tensor | None,
        pos_enc: Tensor,
        causal_t_mask: Tensor,
        *,
        last_only: bool,
    ) -> Tensor:
        """Forward pass for one isolated ``(batch b, FM-8 partition p)`` slice ``(N_p, T, F)``."""
        x_clip = realmlp_smooth_clip(x_p, bound=self.config.smooth_clip_bound)
        x_clip = torch.where(act_cell_p, x_clip, torch.zeros_like(x_clip))
        m_ctx = self._partition_market_context(x_clip, act_cell_p, ext_ctx_p)
        gate_logits = self.gate_proj(m_ctx) / float(self.config.gate_beta)
        all_feat_valid = torch.ones_like(gate_logits, dtype=torch.bool)
        gate = float(self.input_dim) * _masked_softmax_fp64(gate_logits, all_feat_valid)
        gated_x = torch.where(act_cell_p, x_clip * gate, torch.zeros_like(x_clip))

        h = self.in_proj(gated_x) + pos_enc.unsqueeze(0)
        h = torch.where(act_step_p.unsqueeze(-1), h, torch.zeros_like(h))
        for layer in self.layers:
            h = layer.forward_partition(h, act_step_p, causal_t_mask)

        # MASTER TemporalAttention causal decoder
        scale = 1.0 / math.sqrt(float(self.config.d_model))
        k = fp64_safe_rmsnorm(self.pool_k(h), self.pool_k_norm_w)  # (N_p, T, D)
        v = self.pool_v(h)  # (N_p, T, D)
        if last_only:
            q_last = fp64_safe_rmsnorm(self.pool_q(h[:, -1:, :]), self.pool_q_norm_w)  # (N_p, 1, D)
            scores = torch.matmul(q_last, k.transpose(-2, -1)) * scale  # (N_p, 1, T)
            w = _masked_softmax_fp64(scores, act_step_p.unsqueeze(1))
            pooled = torch.matmul(w, v).squeeze(1) + h[:, -1, :]  # (N_p, D)
            return fp64_safe_rmsnorm(pooled, self.head_norm_w)

        q = fp64_safe_rmsnorm(self.pool_q(h), self.pool_q_norm_w)  # (N_p, T, D)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (N_p, T, T)
        t_valid = causal_t_mask.squeeze(0).unsqueeze(0) & act_step_p.unsqueeze(1)
        w = _masked_softmax_fp64(scores, t_valid)
        pooled = torch.matmul(w, v) + h  # (N_p, T, D)
        return fp64_safe_rmsnorm(pooled, self.head_norm_w)

    def _validate_market_context(
        self,
        market_context: Tensor | None,
        *,
        bsz: int,
        n_assets: int,
        t_len: int,
        device: torch.device,
    ) -> tuple[Tensor | None, Tensor | None]:
        if market_context is None:
            if self.config.market_context_dim is not None:
                raise ValueError(
                    f"market_context is required when market_context_dim="
                    f"{self.config.market_context_dim} is explicitly configured"
                )
            return None, None
        _assert_strict_fp32_tensor(market_context, "market_context")
        if market_context.device != device:
            raise ValueError(
                f"market_context device {market_context.device} != input device {device}"
            )
        if self.config.market_context_dim is None:
            raise ValueError(
                "market_context was passed, but config.market_context_dim is None "
                "(set market_context_dim explicitly to use external per-partition context)"
            )
        if market_context.shape != (bsz, n_assets, t_len, self.gate_ctx_dim):
            raise ValueError(
                f"market_context must have shape ({bsz}, {n_assets}, {t_len}, "
                f"{self.gate_ctx_dim}) so each FM-8 partition carries isolated context; "
                f"got {tuple(market_context.shape)}"
            )
        ctx_fin = torch.isfinite(market_context)
        return market_context, ctx_fin.all(dim=-1)  # (B, N, T)

    def _forward_impl(
        self,
        x: Tensor,
        *,
        market_context: Tensor | None,
        presence_i8: Tensor | None,
        fm8_partition_ids: Any | None,
        market_ids: Any | None,
        instrument_types: Any | None,
        timestamps_ns: Any | None,
        decision_step: int | None,
        output_mode: OutputMode | None,
        data_mode: DataMode | str | int | None,
        strict_finite_inputs: bool,
        last_only: bool,
    ) -> Tensor:
        _require_strict_bool(strict_finite_inputs, "strict_finite_inputs")
        req_mode = self.output_mode if output_mode is None else _validate_output_mode(output_mode)
        x_4d, active_4d, fm8_codes, _ = self._validate_common_4d(
            x,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            data_mode=data_mode,
        )
        bsz, n_assets, t_full, _ = x_4d.shape
        # Validate market_context dtype, device, and FULL (B, N, T, C) shape BEFORE slicing!
        ctx_full, ctx_fin_full = self._validate_market_context(
            market_context,
            bsz=bsz,
            n_assets=n_assets,
            t_len=t_full,
            device=x_4d.device,
        )
        if last_only:
            step = _normalize_decision_step(decision_step, t_full)
            x_sub = x_4d[:, :, : step + 1, :]
            act_sub = active_4d[:, :, : step + 1, :]
            ctx_sub = None if ctx_full is None else ctx_full[:, :, : step + 1, :]
            ctx_fin = None if ctx_fin_full is None else ctx_fin_full[:, :, : step + 1]
        else:
            x_sub = x_4d
            act_sub = active_4d
            ctx_sub = ctx_full
            ctx_fin = ctx_fin_full

        t_len = x_sub.shape[2]
        x_safe, act_step, step_fin = _sanitize_inputs_and_prefix_finite(
            x_sub, act_sub, strict_finite_inputs=strict_finite_inputs
        )
        ctx_safe: Tensor | None = None
        if ctx_sub is not None and ctx_fin is not None:
            active_ctx_nonfin = act_step & (~ctx_fin)
            if strict_finite_inputs and bool(active_ctx_nonfin.any().item()):
                raise ValueError("market_context contains non-finite values on active steps")
            ctx_ok = act_step.unsqueeze(-1) & torch.isfinite(ctx_sub)
            ctx_safe = torch.where(ctx_ok, ctx_sub, torch.zeros_like(ctx_sub))
            step_fin = step_fin & (ctx_fin | (~act_step))

        if fm8_codes is None:
            # Only reachable when n_assets == 1 (trivial single-asset partition).
            codes_bn = np.zeros((bsz, n_assets), dtype=np.int64)
        elif fm8_codes.ndim == 1:
            codes_bn = np.broadcast_to(fm8_codes[None, :], (bsz, n_assets))
        else:
            codes_bn = fm8_codes

        pos_enc = _sinusoidal_positions_fp32(
            torch.arange(t_len, dtype=torch.int64, device=x_4d.device), self.config.d_model
        )
        causal_t_mask = torch.tril(
            torch.ones((t_len, t_len), dtype=torch.bool, device=x_4d.device)
        ).unsqueeze(0)  # (1, T, T)

        # Evaluate EVERY (batch b, FM-8 partition code) completely independently (100% functional)!
        batch_pooled: list[Tensor] = []
        batch_fin: list[Tensor] = []
        for b in range(bsz):
            row_codes = codes_bn[b]
            part_h_list: list[Tensor] = []
            part_fin_list: list[Tensor] = []
            part_idx_list: list[np.ndarray] = []
            for code in sorted({int(c) for c in np.unique(row_codes)}):
                idx_np = np.nonzero(row_codes == code)[0]
                idx_t = torch.from_numpy(idx_np).to(device=x_4d.device, dtype=torch.int64)
                x_p = x_safe[b].index_select(0, idx_t)
                ac_p = act_sub[b].index_select(0, idx_t)
                as_p = act_step[b].index_select(0, idx_t)
                ec_p = None if ctx_safe is None else ctx_safe[b].index_select(0, idx_t)

                h_p = self._run_partition(
                    x_p,
                    ac_p,
                    as_p,
                    ec_p,
                    pos_enc,
                    causal_t_mask,
                    last_only=last_only,
                )
                part_h_list.append(h_p)
                part_idx_list.append(idx_np)

                # Inside partition p, cross-asset interaction at step s propagates non-finite
                # strictly forward to t >= s within partition p ONLY (never to partition q != p!).
                part_step_ok = step_fin[b].index_select(0, idx_t).all(dim=0)  # (T,)
                part_prefix_ok = _prefix_all_true(part_step_ok)  # (T,)
                if last_only:
                    part_fin_list.append(part_prefix_ok[-1].expand(idx_t.shape[0]))
                else:
                    part_fin_list.append(part_prefix_ok.unsqueeze(0).expand(idx_t.shape[0], t_len))

            concat_idx = np.concatenate(part_idx_list, axis=0)
            inv_perm = np.empty(n_assets, dtype=np.int64)
            inv_perm[concat_idx] = np.arange(n_assets, dtype=np.int64)
            inv_t = torch.from_numpy(inv_perm).to(device=x_4d.device, dtype=torch.int64)
            batch_pooled.append(torch.cat(part_h_list, dim=0).index_select(0, inv_t))
            batch_fin.append(torch.cat(part_fin_list, dim=0).index_select(0, inv_t))

        pooled_all = torch.stack(batch_pooled, dim=0)
        fin_out = torch.stack(batch_fin, dim=0)

        raw_out = self.head(pooled_all, output_mode=req_mode)
        act_final = act_step[:, :, -1] if last_only else act_step
        return self._finalize_masked_output(raw_out, act_final, fin_out)

    def forward(
        self,
        x: Tensor,
        *,
        market_context: Tensor | None = None,
        presence_i8: Tensor | None = None,
        fm8_partition_ids: Any | None = None,
        market_ids: Any | None = None,
        instrument_types: Any | None = None,
        timestamps_ns: Any | None = None,
        decision_step: int | None = None,
        output_mode: OutputMode | None = None,
        data_mode: DataMode | str | int | None = None,
        strict_finite_inputs: bool = False,
    ) -> Tensor:
        """Predict ``(B, N, H, 19)`` or ``(B, N, H)`` strictly causally at ``decision_step``."""
        return self._forward_impl(
            x,
            market_context=market_context,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            decision_step=decision_step,
            output_mode=output_mode,
            data_mode=data_mode,
            strict_finite_inputs=strict_finite_inputs,
            last_only=True,
        )

    def forward_sequence(
        self,
        x: Tensor,
        *,
        market_context: Tensor | None = None,
        presence_i8: Tensor | None = None,
        fm8_partition_ids: Any | None = None,
        market_ids: Any | None = None,
        instrument_types: Any | None = None,
        timestamps_ns: Any | None = None,
        output_mode: OutputMode | None = None,
        data_mode: DataMode | str | int | None = None,
        strict_finite_inputs: bool = False,
    ) -> Tensor:
        """Predict ``(B, N, T, H, 19)`` or ``(B, N, T, H)`` strictly causally across all steps."""
        return self._forward_impl(
            x,
            market_context=market_context,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            decision_step=None,
            output_mode=output_mode,
            data_mode=data_mode,
            strict_finite_inputs=strict_finite_inputs,
            last_only=False,
        )


# ---------------------------------------------------------------------------
# EXT-4: PatchTSTExternalRival (Nie et al., ICLR 2023, arXiv:2211.14730)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatchTSTExternalConfig:
    """Configuration for ``EXT-4`` (``PatchTSTExternalRival``)."""

    input_dim: int
    num_horizons: int = 1
    patch_len: int = 4
    stride: int = 2
    d_model: int = 64
    n_heads: int = 4
    num_layers: int = 2
    ffn_mult: int = 2
    norm_window: int | None = 32
    max_patches: int = 64
    dropout: float = 0.0
    use_spread_modulation: bool = True
    output_mode: OutputMode = "quantiles_19"
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    init_seed: int = 404

    def __post_init__(self) -> None:
        _require_strict_int(self.input_dim, "input_dim", min_value=1)
        _require_strict_int(self.num_horizons, "num_horizons", min_value=1)
        _require_strict_int(self.patch_len, "patch_len", min_value=1)
        _require_strict_int(self.stride, "stride", min_value=1)
        _require_strict_int(self.d_model, "d_model", min_value=4)
        _require_strict_int(self.n_heads, "n_heads", min_value=1)
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        _require_strict_int(self.num_layers, "num_layers", min_value=1)
        _require_strict_int(self.ffn_mult, "ffn_mult", min_value=1)
        if self.norm_window is not None:
            _require_strict_int(self.norm_window, "norm_window", min_value=1)
        _require_strict_int(self.max_patches, "max_patches", min_value=1)
        _require_finite_float(self.dropout, "dropout", min_value=0.0, max_value=0.9)
        _require_strict_bool(self.use_spread_modulation, "use_spread_modulation")
        _validate_output_mode(self.output_mode)
        object.__setattr__(self, "data_mode", coerce_data_mode(self.data_mode))
        _require_strict_int(self.init_seed, "init_seed")


class PatchTSTExternalRival(_BaseExternalNeuralRival):
    """``EXT-4``: Channel-independent strictly causal ``PatchTST`` (Nie et al., ICLR 2023).

    Uses left-aligned causal sub-series patching (zero future patch padding!) and strictly
    causal scale-only RMS normalization (zero mean re-addition per ``§2.2 [W1-RevIN-Trap]``).
    Strictly per-asset independent (``0.000e+00`` ``FM-8`` cross-market bleed).
    """

    rival_id: ClassVar[str] = "EXT-4"
    rival_name: ClassVar[str] = "PatchTST (ICLR 2023 Causal Patched Transformer)"
    paradigm: ClassVar[str] = "Channel-Independent Patched Time-Series Transformer"
    reference_citation: ClassVar[str] = (
        "Nie et al., A Time Series is Worth 64 Words: Long-term Forecasting with Transformers "
        "(ICLR 2023, arXiv:2211.14730)"
    )

    def __init__(self, config: PatchTSTExternalConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword arguments, not both")
        cfg = config if config is not None else PatchTSTExternalConfig(**kwargs)
        self.config = cfg
        self.input_dim = cfg.input_dim
        self.num_horizons = cfg.num_horizons
        self.output_mode = cfg.output_mode
        self.data_mode = cfg.data_mode

        seed = int(cfg.init_seed)
        with torch.random.fork_rng(devices=()):
            torch.default_generator.manual_seed(seed & 0x7FFFFFFF)
            # Concatenate [normalized patch values, binary active mask] per patch -> 2 * patch_len
            self.patch_proj = nn.Linear(2 * cfg.patch_len, cfg.d_model, dtype=torch.float32)
            nn.init.xavier_uniform_(self.patch_proj.weight)
            nn.init.zeros_(self.patch_proj.bias)

            # Channel-aggregation weights (evaluated strictly across active channels in FP64)
            self.channel_logits = nn.Parameter(torch.zeros(cfg.input_dim, dtype=torch.float32))
            self.channel_proj = nn.Linear(cfg.d_model, cfg.d_model, dtype=torch.float32)
            nn.init.xavier_uniform_(self.channel_proj.weight)
            nn.init.zeros_(self.channel_proj.bias)
            self.head_norm_w = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))

        self.attn_blocks = nn.ModuleList(
            [
                _StrictFP32MHABlock(
                    cfg.d_model,
                    cfg.n_heads,
                    dropout=cfg.dropout,
                    max_rel_bias_buckets=cfg.max_patches,
                    init_seed=seed + 10 * (i + 1),
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.ffn_blocks = nn.ModuleList(
            [
                _StrictFP32FFNBlock(
                    cfg.d_model,
                    cfg.ffn_mult,
                    dropout=cfg.dropout,
                    init_seed=seed + 10 * (i + 1) + 5,
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.head = MonotoneQuantile19Head(
            cfg.d_model,
            cfg.num_horizons,
            output_mode=cfg.output_mode,
            use_spread_modulation=cfg.use_spread_modulation,
            init_seed=seed + 777,
        )

    def _encode_causal_patches(
        self,
        x_norm: Tensor,
        act_4d: Tensor,
        scale_4d: Tensor,
        *,
        last_only: bool,
        req_mode: OutputMode,
    ) -> Tensor:
        bsz, n_assets, t_len, n_feat = x_norm.shape
        p_len = self.config.patch_len
        stride = self.config.stride
        max_p = self.config.max_patches

        # Left-pad ONLY with zeros (ZERO right/future padding!).
        x_cf = x_norm.permute(0, 1, 3, 2).contiguous()  # (B, N, F, T)
        m_cf = act_4d.permute(0, 1, 3, 2).contiguous()
        x_pad = F.pad(x_cf, (p_len - 1, 0), value=0.0)
        m_pad = F.pad(m_cf.to(dtype=torch.float32), (p_len - 1, 0), value=0.0)
        patches_x = x_pad.unfold(dimension=-1, size=p_len, step=1)  # (B, N, F, T, P)
        patches_m = m_pad.unfold(dimension=-1, size=p_len, step=1)  # (B, N, F, T, P)

        if last_only:
            # Anchor strictly at t = t_len - 1 stepping backward by stride. Retain the exact
            # multi-layer receptive field num_layers * (max_patches - 1) + 1 so forward() and
            # forward_sequence()[:, :, t] compute the identical causal graph for any depth L!
            first_end = (t_len - 1) % stride
            rf_patches = self.config.num_layers * (max_p - 1) + 1
            ends = list(range(first_end, t_len, stride))[-rf_patches:]
            ends_t = torch.tensor(ends, dtype=torch.int64, device=x_norm.device)
            px = patches_x.index_select(3, ends_t)  # (B, N, F, K, P)
            pm = patches_m.index_select(3, ends_t)
            k_len = px.shape[3]
            p_in = torch.cat([px, pm], dim=-1).reshape(bsz * n_assets * n_feat, k_len, 2 * p_len)
            p_has_obs = (pm.sum(dim=-1) > 0.0).reshape(bsz * n_assets * n_feat, k_len)

            idx = torch.arange(k_len, dtype=torch.int64, device=x_norm.device)
            diff_k = idx.unsqueeze(1) - idx.unsqueeze(0)  # (K, K)
            causal_k = (diff_k >= 0) & (diff_k < max_p)
            rel_idx = diff_k.clamp(min=0, max=max_p - 1)
            valid_attn = causal_k.view(1, 1, k_len, k_len) & p_has_obs[:, None, None, :]

            h = self.patch_proj(p_in)
            for attn_b, ffn_b in zip(self.attn_blocks, self.ffn_blocks, strict=True):
                h = attn_b(h, valid_attn, rel_dist_idx=rel_idx)
                h = ffn_b(h)
            h_last = h[:, -1, :].reshape(bsz, n_assets, n_feat, self.config.d_model)
            chan_act = act_4d[:, :, -1, :]  # (B, N, F)
            c_logits = self.channel_logits.view(1, 1, n_feat).expand(bsz, n_assets, n_feat)
            c_w = _masked_softmax_fp64(c_logits, chan_act).to(dtype=torch.float64)
            agg = (
                (self.channel_proj(h_last).to(dtype=torch.float64) * c_w.unsqueeze(-1))
                .sum(dim=2)
                .to(dtype=torch.float32)
            )
            agg = fp64_safe_rmsnorm(agg, self.head_norm_w)
            log_s = (
                (torch.log(scale_4d[:, :, -1, :].to(dtype=torch.float64).clamp(min=1e-12)) * c_w)
                .sum(dim=-1, keepdim=True)
                .to(dtype=torch.float32)
            )
            return self.head(agg, log_scale=log_s, output_mode=req_mode)

        # Sequence mode: every step t attends ONLY to residue-class ancestors s <= t with
        # (t - s) % stride == 0 and (t - s) // stride < max_patches!
        p_in = torch.cat([patches_x, patches_m], dim=-1).reshape(
            bsz * n_assets * n_feat, t_len, 2 * p_len
        )
        p_has_obs = (patches_m.sum(dim=-1) > 0.0).reshape(bsz * n_assets * n_feat, t_len)
        idx = torch.arange(t_len, dtype=torch.int64, device=x_norm.device)
        diff_t = idx.unsqueeze(1) - idx.unsqueeze(0)  # (T, T)
        causal_t = (diff_t >= 0) & ((diff_t % stride) == 0) & ((diff_t // stride) < max_p)
        rel_idx = (diff_t.clamp(min=0) // stride).clamp(max=max_p - 1)
        valid_attn = causal_t.view(1, 1, t_len, t_len) & p_has_obs[:, None, None, :]

        h = self.patch_proj(p_in)
        for attn_b, ffn_b in zip(self.attn_blocks, self.ffn_blocks, strict=True):
            h = attn_b(h, valid_attn, rel_dist_idx=rel_idx)
            h = ffn_b(h)
        h_bntfd = (
            h.reshape(bsz, n_assets, n_feat, t_len, self.config.d_model)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )
        c_logits = self.channel_logits.view(1, 1, 1, n_feat).expand(bsz, n_assets, t_len, n_feat)
        c_w = _masked_softmax_fp64(c_logits, act_4d).to(dtype=torch.float64)
        agg = (
            (self.channel_proj(h_bntfd).to(dtype=torch.float64) * c_w.unsqueeze(-1))
            .sum(dim=3)
            .to(dtype=torch.float32)
        )
        agg = fp64_safe_rmsnorm(agg, self.head_norm_w)
        log_s = (
            (torch.log(scale_4d.to(dtype=torch.float64).clamp(min=1e-12)) * c_w)
            .sum(dim=-1, keepdim=True)
            .to(dtype=torch.float32)
        )
        return self.head(agg, log_scale=log_s, output_mode=req_mode)

    def _forward_impl(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None,
        fm8_partition_ids: Any | None,
        market_ids: Any | None,
        instrument_types: Any | None,
        timestamps_ns: Any | None,
        decision_step: int | None,
        output_mode: OutputMode | None,
        data_mode: DataMode | str | int | None,
        strict_finite_inputs: bool,
        last_only: bool,
    ) -> Tensor:
        _require_strict_bool(strict_finite_inputs, "strict_finite_inputs")
        req_mode = self.output_mode if output_mode is None else _validate_output_mode(output_mode)
        x_4d, active_4d, _, _ = self._validate_common_4d(
            x,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            data_mode=data_mode,
        )
        if last_only:
            step = _normalize_decision_step(decision_step, x_4d.shape[2])
            x_sub = x_4d[:, :, : step + 1, :]
            act_sub = active_4d[:, :, : step + 1, :]
        else:
            x_sub = x_4d
            act_sub = active_4d

        x_safe, act_step, step_fin = _sanitize_inputs_and_prefix_finite(
            x_sub, act_sub, strict_finite_inputs=strict_finite_inputs
        )
        prefix_fin = _prefix_all_true(step_fin)
        x_norm, scale = causal_scale_only_rms_normalize(
            x_safe, act_sub, window=self.config.norm_window
        )
        raw_out = self._encode_causal_patches(
            x_norm, act_sub, scale, last_only=last_only, req_mode=req_mode
        )
        if last_only:
            return self._finalize_masked_output(raw_out, act_step[:, :, -1], prefix_fin[:, :, -1])
        return self._finalize_masked_output(raw_out, act_step, prefix_fin)

    def forward(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None = None,
        fm8_partition_ids: Any | None = None,
        market_ids: Any | None = None,
        instrument_types: Any | None = None,
        timestamps_ns: Any | None = None,
        decision_step: int | None = None,
        output_mode: OutputMode | None = None,
        data_mode: DataMode | str | int | None = None,
        strict_finite_inputs: bool = False,
    ) -> Tensor:
        return self._forward_impl(
            x,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            decision_step=decision_step,
            output_mode=output_mode,
            data_mode=data_mode,
            strict_finite_inputs=strict_finite_inputs,
            last_only=True,
        )

    def forward_sequence(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None = None,
        fm8_partition_ids: Any | None = None,
        market_ids: Any | None = None,
        instrument_types: Any | None = None,
        timestamps_ns: Any | None = None,
        output_mode: OutputMode | None = None,
        data_mode: DataMode | str | int | None = None,
        strict_finite_inputs: bool = False,
    ) -> Tensor:
        return self._forward_impl(
            x,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            decision_step=None,
            output_mode=output_mode,
            data_mode=data_mode,
            strict_finite_inputs=strict_finite_inputs,
            last_only=False,
        )


# ---------------------------------------------------------------------------
# EXT-5: ITransformerExternalRival (Liu et al., ICLR 2024, arXiv:2310.06625)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ITransformerExternalConfig:
    """Configuration for ``EXT-5`` (``ITransformerExternalRival``)."""

    input_dim: int
    lookback: int = 16
    num_horizons: int = 1
    d_model: int = 64
    n_heads: int = 4
    num_layers: int = 2
    ffn_mult: int = 2
    dropout: float = 0.0
    use_spread_modulation: bool = True
    output_mode: OutputMode = "quantiles_19"
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    init_seed: int = 505

    def __post_init__(self) -> None:
        _require_strict_int(self.input_dim, "input_dim", min_value=1)
        _require_strict_int(self.lookback, "lookback", min_value=1)
        _require_strict_int(self.num_horizons, "num_horizons", min_value=1)
        _require_strict_int(self.d_model, "d_model", min_value=4)
        _require_strict_int(self.n_heads, "n_heads", min_value=1)
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        _require_strict_int(self.num_layers, "num_layers", min_value=1)
        _require_strict_int(self.ffn_mult, "ffn_mult", min_value=1)
        _require_finite_float(self.dropout, "dropout", min_value=0.0, max_value=0.9)
        _require_strict_bool(self.use_spread_modulation, "use_spread_modulation")
        _validate_output_mode(self.output_mode)
        object.__setattr__(self, "data_mode", coerce_data_mode(self.data_mode))
        _require_strict_int(self.init_seed, "init_seed")


class ITransformerExternalRival(_BaseExternalNeuralRival):
    """``EXT-5``: Inverted variate-token Transformer (Liu et al., ICLR 2024).

    For each asset ``(b, n)`` independently (``0.000e+00`` ``FM-8`` cross-market bleed!), embeds
    each variate ``f``'s strictly causal left-aligned lookback trajectory ``[t - L + 1 .. t]``
    into a single token and applies multi-head self-attention strictly across the ``F`` variate
    tokens with causal scale-only normalization (zero future lookahead, zero mean re-addition).
    """

    rival_id: ClassVar[str] = "EXT-5"
    rival_name: ClassVar[str] = "iTransformer (ICLR 2024 Inverted Variate Transformer)"
    paradigm: ClassVar[str] = "Inverted Variate-Token Attention Time-Series Transformer"
    reference_citation: ClassVar[str] = (
        "Liu et al., iTransformer: Inverted Transformers Are Effective for Time Series "
        "Forecasting (ICLR 2024, arXiv:2310.06625)"
    )

    def __init__(self, config: ITransformerExternalConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword arguments, not both")
        cfg = config if config is not None else ITransformerExternalConfig(**kwargs)
        self.config = cfg
        self.input_dim = cfg.input_dim
        self.num_horizons = cfg.num_horizons
        self.output_mode = cfg.output_mode
        self.data_mode = cfg.data_mode

        seed = int(cfg.init_seed)
        with torch.random.fork_rng(devices=()):
            torch.default_generator.manual_seed(seed & 0x7FFFFFFF)
            self.var_embed = nn.Linear(2 * cfg.lookback, cfg.d_model, dtype=torch.float32)
            nn.init.xavier_uniform_(self.var_embed.weight)
            nn.init.zeros_(self.var_embed.bias)
            self.var_id_emb = nn.Parameter(
                torch.randn(cfg.input_dim, cfg.d_model, dtype=torch.float32) * 0.02
            )
            self.var_embed_norm_w = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))
            self.pool_logits = nn.Parameter(torch.zeros(cfg.input_dim, dtype=torch.float32))
            self.head_norm_w = nn.Parameter(torch.ones(cfg.d_model, dtype=torch.float32))

        self.attn_blocks = nn.ModuleList(
            [
                _StrictFP32MHABlock(
                    cfg.d_model,
                    cfg.n_heads,
                    dropout=cfg.dropout,
                    init_seed=seed + 15 * (i + 1),
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.ffn_blocks = nn.ModuleList(
            [
                _StrictFP32FFNBlock(
                    cfg.d_model,
                    cfg.ffn_mult,
                    dropout=cfg.dropout,
                    init_seed=seed + 15 * (i + 1) + 7,
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.head = MonotoneQuantile19Head(
            cfg.d_model,
            cfg.num_horizons,
            output_mode=cfg.output_mode,
            use_spread_modulation=cfg.use_spread_modulation,
            init_seed=seed + 888,
        )

    def _encode_windows(
        self,
        win_x: Tensor,
        win_m: Tensor,
        *,
        req_mode: OutputMode,
    ) -> Tensor:
        """Encode ``(M, F, L)`` causal windows into ``(M, H[, 19])`` strictly per window."""
        m_batch, n_feat, lookback = win_x.shape
        x64 = win_x.to(dtype=torch.float64)
        m64 = win_m.to(dtype=torch.float64)
        sq = torch.where(win_m, x64 * x64, 0.0)
        ms = (sq.sum(dim=-1, keepdim=True) + 1e-4) / (m64.sum(dim=-1, keepdim=True) + 1.0)
        scale64 = torch.sqrt(ms)
        x_norm = torch.where(win_m, x64 / scale64, 0.0).to(dtype=torch.float32)

        tokens_in = torch.cat([x_norm, win_m.to(dtype=torch.float32)], dim=-1)  # (M, F, 2L)
        var_active = win_m.any(dim=-1)  # (M, F)
        h = F.gelu(fp64_safe_rmsnorm(self.var_embed(tokens_in), self.var_embed_norm_w))
        h = h + self.var_id_emb.unsqueeze(0)
        h = torch.where(var_active.unsqueeze(-1), h, torch.zeros_like(h))

        valid_attn = var_active[:, None, :, None] & var_active[:, None, None, :]  # (M, 1, F, F)
        for attn_b, ffn_b in zip(self.attn_blocks, self.ffn_blocks, strict=True):
            h = attn_b(h, valid_attn)
            h = ffn_b(h)
            h = torch.where(var_active.unsqueeze(-1), h, torch.zeros_like(h))

        p_logits = self.pool_logits.unsqueeze(0).expand(m_batch, n_feat)
        p_w = _masked_softmax_fp64(p_logits, var_active).to(dtype=torch.float64)
        pooled = (h.to(dtype=torch.float64) * p_w.unsqueeze(-1)).sum(dim=1).to(dtype=torch.float32)
        pooled = fp64_safe_rmsnorm(pooled, self.head_norm_w)
        log_s = (
            (torch.log(scale64.squeeze(-1).clamp(min=1e-12)) * p_w)
            .sum(dim=-1, keepdim=True)
            .to(dtype=torch.float32)
        )
        if lookback != self.config.lookback:
            raise ValueError(f"lookback {lookback} != configured {self.config.lookback}")
        return self.head(pooled, log_scale=log_s, output_mode=req_mode)

    def _forward_impl(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None,
        fm8_partition_ids: Any | None,
        market_ids: Any | None,
        instrument_types: Any | None,
        timestamps_ns: Any | None,
        decision_step: int | None,
        output_mode: OutputMode | None,
        data_mode: DataMode | str | int | None,
        strict_finite_inputs: bool,
        last_only: bool,
    ) -> Tensor:
        _require_strict_bool(strict_finite_inputs, "strict_finite_inputs")
        req_mode = self.output_mode if output_mode is None else _validate_output_mode(output_mode)
        x_4d, active_4d, _, _ = self._validate_common_4d(
            x,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            data_mode=data_mode,
        )
        bsz, n_assets, t_full, n_feat = x_4d.shape
        lookback = self.config.lookback

        if last_only:
            step = _normalize_decision_step(decision_step, t_full)
            lo = max(0, step + 1 - lookback)
            x_sub = x_4d[:, :, lo : step + 1, :]
            act_sub = active_4d[:, :, lo : step + 1, :]
            x_safe, act_step, step_fin = _sanitize_inputs_and_prefix_finite(
                x_sub, act_sub, strict_finite_inputs=strict_finite_inputs
            )
            pad_l = lookback - x_safe.shape[2]
            wx = F.pad(x_safe.permute(0, 1, 3, 2), (pad_l, 0), value=0.0).reshape(
                bsz * n_assets, n_feat, lookback
            )
            wm = F.pad(act_sub.permute(0, 1, 3, 2), (pad_l, 0), value=False).reshape(
                bsz * n_assets, n_feat, lookback
            )
            out_flat = self._encode_windows(wx, wm, req_mode=req_mode)
            tail_shape = (
                (self.num_horizons, NUM_CANONICAL_QUANTILES)
                if req_mode == "quantiles_19"
                else (self.num_horizons,)
            )
            raw_out = out_flat.reshape(bsz, n_assets, *tail_shape)
            win_fin = step_fin.all(dim=-1)
            return self._finalize_masked_output(raw_out, act_step[:, :, -1], win_fin)

        x_safe, act_step, step_fin = _sanitize_inputs_and_prefix_finite(
            x_4d, active_4d, strict_finite_inputs=strict_finite_inputs
        )
        pad_l = lookback - 1
        wx = (
            F.pad(x_safe.permute(0, 1, 3, 2), (pad_l, 0), value=0.0)
            .unfold(dimension=-1, size=lookback, step=1)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .reshape(bsz * n_assets * t_full, n_feat, lookback)
        )
        wm = (
            F.pad(active_4d.permute(0, 1, 3, 2), (pad_l, 0), value=False)
            .unfold(dimension=-1, size=lookback, step=1)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .reshape(bsz * n_assets * t_full, n_feat, lookback)
        )
        fin_win = (
            F.pad(step_fin, (pad_l, 0), value=True)
            .unfold(dimension=-1, size=lookback, step=1)
            .all(dim=-1)
        )
        out_flat = self._encode_windows(wx, wm, req_mode=req_mode)
        tail_shape = (
            (self.num_horizons, NUM_CANONICAL_QUANTILES)
            if req_mode == "quantiles_19"
            else (self.num_horizons,)
        )
        raw_out = out_flat.reshape(bsz, n_assets, t_full, *tail_shape)
        return self._finalize_masked_output(raw_out, act_step, fin_win)

    def forward(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None = None,
        fm8_partition_ids: Any | None = None,
        market_ids: Any | None = None,
        instrument_types: Any | None = None,
        timestamps_ns: Any | None = None,
        decision_step: int | None = None,
        output_mode: OutputMode | None = None,
        data_mode: DataMode | str | int | None = None,
        strict_finite_inputs: bool = False,
    ) -> Tensor:
        return self._forward_impl(
            x,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            decision_step=decision_step,
            output_mode=output_mode,
            data_mode=data_mode,
            strict_finite_inputs=strict_finite_inputs,
            last_only=True,
        )

    def forward_sequence(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None = None,
        fm8_partition_ids: Any | None = None,
        market_ids: Any | None = None,
        instrument_types: Any | None = None,
        timestamps_ns: Any | None = None,
        output_mode: OutputMode | None = None,
        data_mode: DataMode | str | int | None = None,
        strict_finite_inputs: bool = False,
    ) -> Tensor:
        return self._forward_impl(
            x,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            decision_step=None,
            output_mode=output_mode,
            data_mode=data_mode,
            strict_finite_inputs=strict_finite_inputs,
            last_only=False,
        )


# ---------------------------------------------------------------------------
# EXT-6: DLinearExternalRival (Zeng et al., AAAI 2023 — Strictly Left-Aligned Causal MA!)
# ---------------------------------------------------------------------------


class CausalLeftMovingAverage(_StrictIEEEFP32ModuleMixin):
    """Strictly causal **left-aligned** moving average in upward IEEE ``FP64``.

    NEVER uses centered two-sided ``AvgPool1d`` padding! At step ``t``, averages strictly over
    active indices ``s in [max(0, t - kernel_size + 1), t]`` via exact unfolded ``FP64`` sums
    (avoiding ``cumsum`` catastrophic cancellation after outlier spikes).
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.kernel_size = _require_strict_int(kernel_size, "kernel_size", min_value=1)

    def forward(self, x_safe: Tensor, active_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(trend_fp32, seasonal_fp32)`` of shape ``(B, N, T, F)``."""
        _assert_strict_fp32_tensor(x_safe, "x_safe")
        assert_strict_ieee_fp32_runtime(x_safe.device)
        _assert_module_params_strict_fp32(self)
        if x_safe.ndim != 4:
            raise ValueError(f"x_safe must be 4D (B, N, T, F), got shape {tuple(x_safe.shape)}")
        if not isinstance(active_mask, torch.Tensor) or active_mask.dtype != torch.bool:
            raise TypeError("active_mask must be a boolean torch.Tensor")
        if active_mask.device != x_safe.device or active_mask.shape != x_safe.shape:
            raise ValueError(
                f"active_mask shape/device ({tuple(active_mask.shape)}, {active_mask.device}) "
                f"must match x_safe ({tuple(x_safe.shape)}, {x_safe.device})"
            )
        if 0 in x_safe.shape:
            z = x_safe * 0.0
            return _guard_backward_fp32(z, self), _guard_backward_fp32(z.clone(), self)
        k = self.kernel_size
        # Zero inactive cells FIRST (eliminates both inactive-value leak and 0*NaN bwd leak!).
        zero64 = torch.zeros((), dtype=torch.float64, device=x_safe.device)
        x64_clean = torch.where(active_mask, x_safe.to(dtype=torch.float64), zero64)
        x64 = x64_clean.permute(0, 1, 3, 2)  # (B, N, F, T)
        m64 = active_mask.to(dtype=torch.float64).permute(0, 1, 3, 2)
        pad_l = k - 1
        x_win = F.pad(x64, (pad_l, 0), value=0.0).unfold(dimension=-1, size=k, step=1)
        m_win = F.pad(m64, (pad_l, 0), value=0.0).unfold(dimension=-1, size=k, step=1)
        cnt = m_win.sum(dim=-1)
        has_any = cnt > 0.0
        safe_cnt = torch.where(has_any, cnt, 1.0)
        trend64 = torch.where(has_any, x_win.sum(dim=-1) / safe_cnt, 0.0).permute(0, 1, 3, 2)
        seasonal64 = torch.where(active_mask, x64_clean - trend64, zero64)
        trend64_masked = torch.where(active_mask, trend64, zero64)
        return (
            _guard_backward_fp32(trend64_masked.to(dtype=torch.float32), self),
            _guard_backward_fp32(seasonal64.to(dtype=torch.float32), self),
        )


@dataclass(frozen=True)
class DLinearExternalConfig:
    """Configuration for ``EXT-6`` (``DLinearExternalRival``)."""

    input_dim: int
    lookback: int = 16
    kernel_size: int = 7
    num_horizons: int = 1
    d_hidden: int = 32
    individual: bool = True
    use_causal_scale_norm: bool = True
    use_spread_modulation: bool = True
    output_mode: OutputMode = "quantiles_19"
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    init_seed: int = 606

    def __post_init__(self) -> None:
        _require_strict_int(self.input_dim, "input_dim", min_value=1)
        _require_strict_int(self.lookback, "lookback", min_value=1)
        _require_strict_int(self.kernel_size, "kernel_size", min_value=1)
        _require_strict_int(self.num_horizons, "num_horizons", min_value=1)
        _require_strict_int(self.d_hidden, "d_hidden", min_value=4)
        _require_strict_bool(self.individual, "individual")
        _require_strict_bool(self.use_causal_scale_norm, "use_causal_scale_norm")
        _require_strict_bool(self.use_spread_modulation, "use_spread_modulation")
        _validate_output_mode(self.output_mode)
        object.__setattr__(self, "data_mode", coerce_data_mode(self.data_mode))
        _require_strict_int(self.init_seed, "init_seed")


class DLinearExternalRival(_BaseExternalNeuralRival):
    """``EXT-6``: Strictly causal left-aligned moving-average ``DLinear`` (Zeng et al., AAAI 2023).

    Explicitly decomposes each feature series via a **left-aligned** causal moving average
    (``s in [max(0, t - kernel_size + 1), t]``, NEVER centered two-sided MA!) into
    ``trend + seasonal``, applies separate linear temporal layers (per-channel when
    ``individual=True``), aggregates active channels in ``FP64``, and projects through the
    canonical monotone 19Q / point head. Strictly per-asset independent (``0.000e+00`` ``FM-8``).
    """

    rival_id: ClassVar[str] = "EXT-6"
    rival_name: ClassVar[str] = "DLinear (AAAI 2023 Strictly Causal Left-MA)"
    paradigm: ClassVar[str] = "Linear Trend+Seasonal Decomposition Baseline"
    reference_citation: ClassVar[str] = (
        "Zeng et al., Are Transformers Effective for Time Series Forecasting? "
        "(AAAI 2023, arXiv:2205.13504; causal left-aligned MA)"
    )

    def __init__(self, config: DLinearExternalConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword arguments, not both")
        cfg = config if config is not None else DLinearExternalConfig(**kwargs)
        self.config = cfg
        self.input_dim = cfg.input_dim
        self.num_horizons = cfg.num_horizons
        self.output_mode = cfg.output_mode
        self.data_mode = cfg.data_mode

        self.decomp = CausalLeftMovingAverage(cfg.kernel_size)
        seed = int(cfg.init_seed)
        with torch.random.fork_rng(devices=()):
            torch.default_generator.manual_seed(seed & 0x7FFFFFFF)
            bound = 1.0 / math.sqrt(float(cfg.lookback))
            if cfg.individual:
                self.trend_w = nn.Parameter(
                    torch.empty(
                        cfg.input_dim, cfg.lookback, cfg.d_hidden, dtype=torch.float32
                    ).uniform_(-bound, bound)
                )
                self.seasonal_w = nn.Parameter(
                    torch.empty(
                        cfg.input_dim, cfg.lookback, cfg.d_hidden, dtype=torch.float32
                    ).uniform_(-bound, bound)
                )
                self.trend_b = nn.Parameter(
                    torch.zeros(cfg.input_dim, cfg.d_hidden, dtype=torch.float32)
                )
                self.seasonal_b = nn.Parameter(
                    torch.zeros(cfg.input_dim, cfg.d_hidden, dtype=torch.float32)
                )
            else:
                self.trend_w = nn.Parameter(
                    torch.empty(cfg.lookback, cfg.d_hidden, dtype=torch.float32).uniform_(
                        -bound, bound
                    )
                )
                self.seasonal_w = nn.Parameter(
                    torch.empty(cfg.lookback, cfg.d_hidden, dtype=torch.float32).uniform_(
                        -bound, bound
                    )
                )
                self.trend_b = nn.Parameter(torch.zeros(cfg.d_hidden, dtype=torch.float32))
                self.seasonal_b = nn.Parameter(torch.zeros(cfg.d_hidden, dtype=torch.float32))
            self.channel_logits = nn.Parameter(torch.zeros(cfg.input_dim, dtype=torch.float32))

        self.head = MonotoneQuantile19Head(
            cfg.d_hidden,
            cfg.num_horizons,
            output_mode=cfg.output_mode,
            use_spread_modulation=cfg.use_spread_modulation and cfg.use_causal_scale_norm,
            init_seed=seed + 616,
        )

    def decompose(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None = None,
        strict_finite_inputs: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return strictly causal left-aligned ``(trend, seasonal)`` decomposition of ``x``."""
        _require_strict_bool(strict_finite_inputs, "strict_finite_inputs")
        _assert_strict_fp32_tensor(x, "x")
        assert_strict_ieee_fp32_runtime(x.device)
        _assert_module_params_strict_fp32(self)
        if x.ndim != 4:
            raise ValueError(f"Expected 4D (B, N, T, F), got {tuple(x.shape)}")
        bsz, n_assets, t_len, n_feat = x.shape
        if bsz < 1 or n_assets < 1 or t_len < 1:
            raise ValueError(f"EXT-6 decompose received empty dimension in shape {tuple(x.shape)}")
        if n_feat != self.input_dim:
            raise ValueError(f"EXT-6 decompose expected input_dim={self.input_dim}, got {n_feat}")
        act = _resolve_presence_mask_bntf(
            presence_i8, shape_bntf=(bsz, n_assets, t_len, n_feat), device=x.device
        )
        x_safe, _, step_fin = _sanitize_inputs_and_prefix_finite(
            x, act, strict_finite_inputs=strict_finite_inputs
        )
        trend, seasonal = self.decomp(x_safe, act)
        pad_l = self.config.kernel_size - 1
        k_fin = (
            F.pad(step_fin, (pad_l, 0), value=True)
            .unfold(dimension=-1, size=self.config.kernel_size, step=1)
            .all(dim=-1)
            .unsqueeze(-1)
        )
        nan_t = torch.full_like(trend, float("nan"))
        tr_out = _guard_backward_fp32(torch.where(k_fin, trend, nan_t), self)
        se_out = _guard_backward_fp32(torch.where(k_fin, seasonal, nan_t), self)
        return tr_out, se_out

    def _project_windows(
        self,
        t_win: Tensor,
        s_win: Tensor,
        var_active: Tensor,
        scale_feat: Tensor | None,
        *,
        req_mode: OutputMode,
    ) -> Tensor:
        """Linear projection of ``(..., F, L)`` trend & seasonal windows -> ``(..., H[, 19])``."""
        if self.config.individual:
            ht = torch.einsum("...fl,fld->...fd", t_win, self.trend_w) + self.trend_b
            hs = torch.einsum("...fl,fld->...fd", s_win, self.seasonal_w) + self.seasonal_b
        else:
            ht = torch.einsum("...fl,ld->...fd", t_win, self.trend_w) + self.trend_b
            hs = torch.einsum("...fl,ld->...fd", s_win, self.seasonal_w) + self.seasonal_b
        h_sum = torch.where(var_active.unsqueeze(-1), ht + hs, torch.zeros_like(ht))
        c_logits = self.channel_logits.expand_as(var_active.to(dtype=torch.float32))
        c_w = _masked_softmax_fp64(c_logits, var_active).to(dtype=torch.float64)
        agg = (
            (h_sum.to(dtype=torch.float64) * c_w.unsqueeze(-1)).sum(dim=-2).to(dtype=torch.float32)
        )
        log_s: Tensor | None = None
        if scale_feat is not None:
            log_s = (
                (torch.log(scale_feat.to(dtype=torch.float64).clamp(min=1e-12)) * c_w)
                .sum(dim=-1, keepdim=True)
                .to(dtype=torch.float32)
            )
        return self.head(agg, log_scale=log_s, output_mode=req_mode)

    def _forward_impl(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None,
        fm8_partition_ids: Any | None,
        market_ids: Any | None,
        instrument_types: Any | None,
        timestamps_ns: Any | None,
        decision_step: int | None,
        output_mode: OutputMode | None,
        data_mode: DataMode | str | int | None,
        strict_finite_inputs: bool,
        last_only: bool,
    ) -> Tensor:
        _require_strict_bool(strict_finite_inputs, "strict_finite_inputs")
        req_mode = self.output_mode if output_mode is None else _validate_output_mode(output_mode)
        x_4d, active_4d, _, _ = self._validate_common_4d(
            x,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            data_mode=data_mode,
        )
        lookback = self.config.lookback
        k_sz = self.config.kernel_size

        if last_only:
            step = _normalize_decision_step(decision_step, x_4d.shape[2])
            # Need (lookback + k_sz - 1) prior bars strictly <= step for exact left-aligned MA!
            ctx_len = lookback + k_sz - 1
            if self.config.use_causal_scale_norm:
                ctx_len += lookback - 1
            lo = max(0, step + 1 - ctx_len)
            x_sub = x_4d[:, :, lo : step + 1, :]
            act_sub = active_4d[:, :, lo : step + 1, :]
        else:
            x_sub = x_4d
            act_sub = active_4d

        x_safe, act_step, step_fin = _sanitize_inputs_and_prefix_finite(
            x_sub, act_sub, strict_finite_inputs=strict_finite_inputs
        )
        if self.config.use_causal_scale_norm:
            x_in, scale = causal_scale_only_rms_normalize(x_safe, act_sub, window=lookback)
        else:
            x_in = x_safe
            scale = None
        trend, seasonal = self.decomp(x_in, act_sub)

        if last_only:
            t_cur = trend.shape[2]
            take_lo = max(0, t_cur - lookback)
            t_tail = trend[:, :, take_lo:, :].permute(0, 1, 3, 2)
            s_tail = seasonal[:, :, take_lo:, :].permute(0, 1, 3, 2)
            m_tail = act_sub[:, :, take_lo:, :].permute(0, 1, 3, 2)
            pad_l = lookback - t_tail.shape[-1]
            tw = F.pad(t_tail, (pad_l, 0), value=0.0)
            sw = F.pad(s_tail, (pad_l, 0), value=0.0)
            mw = F.pad(m_tail, (pad_l, 0), value=False)
            raw_out = self._project_windows(
                tw,
                sw,
                mw.any(dim=-1),
                None if scale is None else scale[:, :, -1, :],
                req_mode=req_mode,
            )
            fin_ok = step_fin.all(dim=-1)
            return self._finalize_masked_output(raw_out, act_step[:, :, -1], fin_ok)

        pad_l = lookback - 1
        tw = (
            F.pad(trend.permute(0, 1, 3, 2), (pad_l, 0), value=0.0)
            .unfold(dimension=-1, size=lookback, step=1)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )
        sw = (
            F.pad(seasonal.permute(0, 1, 3, 2), (pad_l, 0), value=0.0)
            .unfold(dimension=-1, size=lookback, step=1)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )
        mw = (
            F.pad(act_sub.permute(0, 1, 3, 2), (pad_l, 0), value=False)
            .unfold(dimension=-1, size=lookback, step=1)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )
        raw_out = self._project_windows(tw, sw, mw.any(dim=-1), scale, req_mode=req_mode)
        dep_span = lookback + k_sz - 1 + (lookback - 1 if self.config.use_causal_scale_norm else 0)
        fin_win = (
            F.pad(step_fin, (dep_span - 1, 0), value=True)
            .unfold(dimension=-1, size=dep_span, step=1)
            .all(dim=-1)
        )
        return self._finalize_masked_output(raw_out, act_step, fin_win)

    def forward(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None = None,
        fm8_partition_ids: Any | None = None,
        market_ids: Any | None = None,
        instrument_types: Any | None = None,
        timestamps_ns: Any | None = None,
        decision_step: int | None = None,
        output_mode: OutputMode | None = None,
        data_mode: DataMode | str | int | None = None,
        strict_finite_inputs: bool = False,
    ) -> Tensor:
        return self._forward_impl(
            x,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            decision_step=decision_step,
            output_mode=output_mode,
            data_mode=data_mode,
            strict_finite_inputs=strict_finite_inputs,
            last_only=True,
        )

    def forward_sequence(
        self,
        x: Tensor,
        *,
        presence_i8: Tensor | None = None,
        fm8_partition_ids: Any | None = None,
        market_ids: Any | None = None,
        instrument_types: Any | None = None,
        timestamps_ns: Any | None = None,
        output_mode: OutputMode | None = None,
        data_mode: DataMode | str | int | None = None,
        strict_finite_inputs: bool = False,
    ) -> Tensor:
        return self._forward_impl(
            x,
            presence_i8=presence_i8,
            fm8_partition_ids=fm8_partition_ids,
            market_ids=market_ids,
            instrument_types=instrument_types,
            timestamps_ns=timestamps_ns,
            decision_step=None,
            output_mode=output_mode,
            data_mode=data_mode,
            strict_finite_inputs=strict_finite_inputs,
            last_only=False,
        )


# ---------------------------------------------------------------------------
# EXT-KRONOS Quarantine Guard (Hard Cutoff: 2024-06-30 -> Clean >= 2024-07-01Z)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KronosQuarantineReceipt:
    """Immutable cryptographic receipt authorizing a strictly clean ``EXT-KRONOS`` evaluation."""

    rival_id: str
    role: Literal["EXTERNAL_SOTA_BENCHMARK"]
    permitted: bool
    data_mode: DataMode
    pretrain_cutoff_date: str
    earliest_clean_ts_ns: int
    min_decision_ts_ns: int
    max_decision_ts_ns: int
    n_timestamps: int
    context_window_start_ts_ns: int | None
    context_window_clean: bool | None
    context_overlaps_pretrain: bool
    sha256_digest: str


_ISO_DATE_ONLY_RE = re.compile(
    r"^(?:(?P<y1>\d{4})-(?P<m1>\d{2})-(?P<d1>\d{2})|(?P<y2>\d{4})(?P<m2>\d{2})(?P<d2>\d{2}))\Z",
    flags=re.ASCII,
)
# Strict ASCII ISO-8601 / RFC 3339 datetime (extended or compact) with integer-second tz ONLY.
# Fractional-second timezone offsets (e.g. +00:00:00.5) are rejected fail-closed so CPython 3.12's
# fromisoformat truncation can NEVER authorize a pre-2024-07-01T00:00:00Z UTC instant!
_ISO_DATETIME_STRICT_RE = re.compile(
    r"^(?:(?P<y1>\d{4})-(?P<m1>\d{2})-(?P<d1>\d{2})|(?P<y2>\d{4})(?P<m2>\d{2})(?P<d2>\d{2}))"
    r"[Tt ]"
    r"(?:(?P<H1>\d{2}):(?P<M1>\d{2})(?::(?P<S1>\d{2})(?:[.,](?P<frac1>\d+))?)?"
    r"|(?P<H2>\d{2})(?P<M2>\d{2})(?:(?P<S2>\d{2})(?:[.,](?P<frac2>\d+))?)?)"
    r"(?P<tz>[Zz]|(?P<tz_sign>[+-])"
    r"(?:(?P<tzH1>\d{2})(?::(?P<tzM1>\d{2})(?::(?P<tzS1>\d{2}))?)?"
    r"|(?P<tzH2>\d{2})(?P<tzM2>\d{2})(?P<tzS2>\d{2})?))\Z",
    flags=re.ASCII,
)
_HARD_KRONOS_EARLIEST_CLEAN_TS_NS: Final[int] = 1_719_792_000_000_000_000


@dataclass(frozen=True, slots=True)
class KronosQuarantineGuard:
    """Fail-closed pretrain-cutoff guard blocking ``Kronos`` (``EXT-KRONOS``) ``< 2024-07-01Z``.

    Official ``NeoQuasar/Kronos`` weights (Shi et al., AAAI 2026, ``arXiv:2508.02739``) were
    pretrained on NASDAQ and Shanghai candles through **June 2024** (``2024-06-30``). Running
    ``EXT-KRONOS`` on Mode A (``< 2024-01-01T00:00:00Z``) or early Mode B (``2024-01..2024-06``)
    contaminates evaluation with direct in-sample memorization. Any timestamp
    ``< 2024-07-01T00:00:00Z`` raises ``PretrainContaminationError(ValueError)``.
    """

    rival_id: str = QUARANTINED_KRONOS_RIVAL_ID
    role: Literal["EXTERNAL_SOTA_BENCHMARK"] = EXTERNAL_RIVAL_ROLE
    pretrain_cutoff_date: str = KRONOS_PRETRAIN_DATA_END_DATE
    earliest_clean_ts_ns: int = KRONOS_EARLIEST_CLEAN_TS_NS
    official_commit: str = KRONOS_OFFICIAL_COMMIT
    require_clean_context_window: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        raise TypeError("KronosQuarantineGuard cannot be subclassed")

    def _validate_self_invariants(self) -> int:
        assert_strict_ieee_fp32_runtime()
        if type(self.rival_id) is not str or self.rival_id != QUARANTINED_KRONOS_RIVAL_ID:
            raise ValueError(
                f"KronosQuarantineGuard.rival_id must be {QUARANTINED_KRONOS_RIVAL_ID!r}, "
                f"got {self.rival_id!r}"
            )
        if type(self.role) is not str or self.role != EXTERNAL_RIVAL_ROLE:
            raise ValueError(f"role must be {EXTERNAL_RIVAL_ROLE!r}, got {self.role!r}")
        if (
            type(self.pretrain_cutoff_date) is not str
            or self.pretrain_cutoff_date != KRONOS_PRETRAIN_DATA_END_DATE
        ):
            raise ValueError(
                f"pretrain_cutoff_date must be {KRONOS_PRETRAIN_DATA_END_DATE!r}, "
                f"got {self.pretrain_cutoff_date!r}"
            )
        if type(self.official_commit) is not str or self.official_commit != KRONOS_OFFICIAL_COMMIT:
            raise ValueError(
                f"official_commit must be {KRONOS_OFFICIAL_COMMIT!r}, got {self.official_commit!r}"
            )
        _require_strict_bool(self.require_clean_context_window, "require_clean_context_window")
        ts = _require_strict_int(self.earliest_clean_ts_ns, "earliest_clean_ts_ns")
        hard_floor = max(KRONOS_EARLIEST_CLEAN_TS_NS, _HARD_KRONOS_EARLIEST_CLEAN_TS_NS)
        if ts < hard_floor:
            raise PretrainContaminationError(
                f"KRONOS_CUTOFF_RELAXATION_FORBIDDEN: earliest_clean_ts_ns={ts} "
                f"({_utc_ns_to_iso(ts)}) precedes mandatory hard floor "
                f"{hard_floor} (2024-07-01T00:00:00Z)."
            )
        if ts > INT64_MAX:
            raise ValueError(
                f"earliest_clean_ts_ns={ts} exceeds signed int64 maximum ({INT64_MAX})"
            )
        return max(ts, hard_floor)

    def __post_init__(self) -> None:
        self._validate_self_invariants()

    @staticmethod
    def _parse_ts_ns_1d(values: np.ndarray | Tensor | Sequence[int] | int, name: str) -> np.ndarray:
        if isinstance(values, (int, np.signedinteger)) and not isinstance(
            values, (bool, np.bool_, Enum)
        ):
            iv = int(values)
            if iv < INT64_MIN or iv > INT64_MAX:
                raise ValueError(f"{name}={iv} overflows signed int64")
            arr = np.array([iv], dtype=np.int64)
        elif isinstance(values, (np.ndarray, torch.Tensor)):
            arr = _as_checked_signed_int64_tensor_or_array(values, name).reshape(-1)
        elif isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            vals = [
                _require_strict_int(v, f"{name}[i]", min_value=INT64_MIN, max_value=INT64_MAX)
                for v in values
            ]
            arr = np.array(vals, dtype=np.int64)
        else:
            raise TypeError(
                f"{name} must be int, signed int array/Tensor, or Sequence[int], "
                f"got {type(values).__name__}"
            )
        if arr.size == 0:
            raise ValueError(f"{name} must be non-empty for KronosQuarantineGuard")
        if bool(np.any(arr == INT64_MIN)):
            raise ValueError(f"{name} contains forbidden INT64_MIN sentinel")
        min_v = int(np.min(arr))
        max_v = int(np.max(arr))
        if min_v < EARLIEST_VALID_TS_NS:
            raise ValueError(f"{name} min={min_v} < EARLIEST_VALID_TS_NS ({EARLIEST_VALID_TS_NS})")
        if max_v >= _MAX_VALID_TS_NS_EXCLUSIVE or max_v > INT64_MAX:
            raise ValueError(f"{name} max={max_v} >= exclusive upper bound 2**62")
        return arr

    def describe(self) -> ExternalRivalMetadata:
        eff_cutoff = self._validate_self_invariants()
        return ExternalRivalMetadata(
            rival_id=QUARANTINED_KRONOS_RIVAL_ID,
            name="Kronos (AAAI 2026 Financial K-Line FM — QUARANTINED < 2024-07-01Z)",
            paradigm="Pretrained Financial K-Line Foundation Model (Auxiliary Post-2024-07 Only)",
            citation="Shi et al., Kronos (AAAI 2026, arXiv:2508.02739)",
            param_count=0,
            role=EXTERNAL_RIVAL_ROLE,
            is_canonical_family=False,
            canonical_families=CANONICAL_FIVE_FAMILIES,
            precision_policy=STRICT_FP32_PRECISION_POLICY,
            mode_a_eligible=False,
            pretrain_cutoff_date=self.pretrain_cutoff_date,
            earliest_clean_ts_ns=eff_cutoff,
        )

    def check_timestamps(
        self,
        decision_ts_ns: np.ndarray | Tensor | Sequence[int] | int,
        *,
        data_mode: DataMode | str | int = DataMode.MODE_B_LIVE_T0,
        context_window_start_ts_ns: int | None = None,
        public_avail_ts_ns: np.ndarray | Tensor | Sequence[int] | int | None = None,
        label_matured_ts_ns: np.ndarray | Tensor | Sequence[int] | int | None = None,
    ) -> KronosQuarantineReceipt:
        """Verify ALL ``decision_ts_ns >= 2024-07-01T00:00:00Z`` and NOT ``MODE_A_PRE2024``."""
        eff_cutoff = self._validate_self_invariants()
        mode = coerce_data_mode(data_mode)
        if mode == DataMode.MODE_A_PRE2024:
            raise PretrainContaminationError(
                "KRONOS_MODE_A_FORBIDDEN: EXT-KRONOS (pretrained through 2024-06-30, "
                "arXiv:2508.02739) is strictly banned in MODE_A_PRE2024 (< 2024-01-01T00:00:00Z)."
            )

        arr = self._parse_ts_ns_1d(decision_ts_ns, "decision_ts_ns")
        min_ts = int(np.min(arr))
        max_ts = int(np.max(arr))

        if min_ts < eff_cutoff:
            n_bad = int(np.sum(arr < eff_cutoff))
            raise PretrainContaminationError(
                f"KRONOS_PRETRAIN_CONTAMINATION: {n_bad}/{int(arr.size)} timestamps precede "
                f"earliest clean evaluation boundary 2024-07-01T00:00:00Z "
                f"({eff_cutoff}); min_decision_ts_ns={min_ts} "
                f"({_utc_ns_to_iso(min_ts)}) overlaps Kronos pretrain corpus "
                f"(cutoff {self.pretrain_cutoff_date}, arXiv:2508.02739)."
            )

        pub_bounds: tuple[int, int] | None = None
        if public_avail_ts_ns is not None:
            pub_arr = self._parse_ts_ns_1d(public_avail_ts_ns, "public_avail_ts_ns")
            if pub_arr.shape != arr.shape:
                raise ValueError(
                    f"public_avail_ts_ns length {pub_arr.size} != decision_ts_ns length {arr.size}"
                )
            if bool(np.any(pub_arr > arr)):
                raise ValueError(
                    "PUBLIC_AVAIL_LOOKAHEAD: public_avail_ts_ns exceeds decision_ts_ns"
                )
            pub_bounds = (int(np.min(pub_arr)), int(np.max(pub_arr)))

        mat_bounds: tuple[int, int] | None = None
        if label_matured_ts_ns is not None:
            mat_arr = self._parse_ts_ns_1d(label_matured_ts_ns, "label_matured_ts_ns")
            if mat_arr.shape != arr.shape:
                raise ValueError(
                    f"label_matured_ts_ns length {mat_arr.size} != decision_ts_ns length {arr.size}"
                )
            if bool(np.any(mat_arr < arr)):
                raise ValueError(
                    "LABEL_MATURED_BEFORE_DECISION: label_matured_ts_ns precedes decision_ts_ns"
                )
            min_mat = int(np.min(mat_arr))
            if min_mat < eff_cutoff:
                raise PretrainContaminationError(
                    f"KRONOS_LABEL_MATURITY_CONTAMINATION: min(label_matured_ts_ns)={min_mat} "
                    f"({_utc_ns_to_iso(min_mat)}) < earliest_clean_ts_ns={eff_cutoff}."
                )
            mat_bounds = (min_mat, int(np.max(mat_arr)))

        ctx_clean: bool | None = None
        ctx_ts: int | None = None
        if context_window_start_ts_ns is None:
            if self.require_clean_context_window:
                raise PretrainContaminationError(
                    "KRONOS_CONTEXT_WINDOW_REQUIRED: require_clean_context_window=True demands "
                    "explicit context_window_start_ts_ns >= 2024-07-01T00:00:00Z."
                )
        else:
            ctx_ts = _require_strict_int(
                context_window_start_ts_ns,
                "context_window_start_ts_ns",
                min_value=EARLIEST_VALID_TS_NS,
                max_value=_MAX_VALID_TS_NS_EXCLUSIVE - 1,
            )
            if ctx_ts == INT64_MIN:
                raise ValueError("context_window_start_ts_ns cannot be INT64_MIN sentinel")
            if ctx_ts > min_ts:
                raise ValueError(
                    f"context_window_start_ts_ns ({ctx_ts}) > min_decision_ts_ns ({min_ts})"
                )
            ctx_clean = ctx_ts >= eff_cutoff
            if self.require_clean_context_window and not ctx_clean:
                raise PretrainContaminationError(
                    f"KRONOS_CONTEXT_WINDOW_CONTAMINATION: context_window_start_ts_ns={ctx_ts} "
                    f"({_utc_ns_to_iso(ctx_ts)}) < "
                    f"earliest_clean_ts_ns={eff_cutoff} "
                    f"(2024-07-01T00:00:00Z)."
                )
        # CARBON-XSEAM-P1-2: Explicit conservative taint flag whenever lookback context start is
        # omitted or overlaps Kronos's pretraining corpus (<= 2024-06-30T23:59:59.999999999Z).
        ctx_overlaps = (ctx_ts is None) or (ctx_ts <= KRONOS_PRETRAIN_CUTOFF_INCLUSIVE_TS_NS)

        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "rival_id": self.rival_id,
            "role": self.role,
            "data_mode": int(mode),
            "pretrain_cutoff_date": self.pretrain_cutoff_date,
            "earliest_clean_ts_ns": eff_cutoff,
            "min_decision_ts_ns": min_ts,
            "max_decision_ts_ns": max_ts,
            "n_timestamps": int(arr.size),
            "context_window_start_ts_ns": ctx_ts,
            "context_window_clean": ctx_clean,
            "context_overlaps_pretrain": ctx_overlaps,
            "official_commit": self.official_commit,
        }
        if pub_bounds is not None:
            payload["min_public_avail_ts_ns"] = pub_bounds[0]
            payload["max_public_avail_ts_ns"] = pub_bounds[1]
        if mat_bounds is not None:
            payload["min_label_matured_ts_ns"] = mat_bounds[0]
            payload["max_label_matured_ts_ns"] = mat_bounds[1]
        return KronosQuarantineReceipt(
            rival_id=self.rival_id,
            role=self.role,
            permitted=True,
            data_mode=mode,
            pretrain_cutoff_date=self.pretrain_cutoff_date,
            earliest_clean_ts_ns=eff_cutoff,
            min_decision_ts_ns=min_ts,
            max_decision_ts_ns=max_ts,
            n_timestamps=int(arr.size),
            context_window_start_ts_ns=ctx_ts,
            context_window_clean=ctx_clean,
            context_overlaps_pretrain=ctx_overlaps,
            sha256_digest=_canonical_json_sha256(payload),
        )

    def check_date(
        self,
        value: str | dt.date | dt.datetime,
        *,
        data_mode: DataMode | str | int = DataMode.MODE_B_LIVE_T0,
        context_window_start_ts_ns: int | None = None,
    ) -> KronosQuarantineReceipt:
        """Check an ISO-8601 UTC date/datetime string (exact ns, integer-sec tz) or date object."""
        self._validate_self_invariants()
        if isinstance(value, dt.datetime):
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError("datetime must be timezone-aware UTC (naive datetime rejected)")
            utc_dt = value.astimezone(dt.UTC)
            delta = utc_dt - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
            ts_ns = (
                delta.days * 86_400 + delta.seconds
            ) * 1_000_000_000 + delta.microseconds * 1_000
        elif isinstance(value, dt.date):
            days = (value - _EPOCH_DATE).days
            ts_ns = int(days) * NS_PER_DAY
        elif type(value) is str:
            raw = _require_exact_stripped_str(value, "value")
            md = _ISO_DATE_ONLY_RE.match(raw)
            if md is not None:
                y = int(md.group("y1") or md.group("y2"))
                mo = int(md.group("m1") or md.group("m2"))
                da = int(md.group("d1") or md.group("d2"))
                parsed_d = dt.date(y, mo, da)
                ts_ns = int((parsed_d - _EPOCH_DATE).days) * NS_PER_DAY
            else:
                m = _ISO_DATETIME_STRICT_RE.match(raw)
                if m is None:
                    raise ValueError(
                        f"Invalid or unsupported ISO-8601 UTC datetime {value!r}: "
                        "must include explicit 'Z' or integer-second +/-HH[:MM[:SS]] offset "
                        "(naive timestamps and fractional-second timezone offsets are rejected)."
                    )
                y = int(m.group("y1") or m.group("y2"))
                mo = int(m.group("m1") or m.group("m2"))
                da = int(m.group("d1") or m.group("d2"))
                parsed_d = dt.date(y, mo, da)
                hh = int(m.group("H1") if m.group("H1") is not None else m.group("H2"))
                mm = int(m.group("M1") if m.group("M1") is not None else m.group("M2"))
                s_str = m.group("S1") if m.group("S1") is not None else m.group("S2")
                ss = int(s_str) if s_str is not None else 0
                if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
                    raise ValueError(
                        f"ISO datetime {value!r} has out-of-range time component "
                        f"({hh:02d}:{mm:02d}:{ss:02d})"
                    )
                frac = (
                    m.group("frac1") if m.group("frac1") is not None else (m.group("frac2") or "")
                )
                if len(frac) > 9:
                    raise ValueError(
                        f"ISO datetime {value!r} exceeds nanosecond precision "
                        f"({len(frac)} fractional digits > 9)"
                    )
                subsec_ns = int(frac.ljust(9, "0")) if frac else 0
                tz_raw = m.group("tz")
                if tz_raw in ("Z", "z"):
                    tz_offset_sec = 0
                else:
                    sign = 1 if m.group("tz_sign") == "+" else -1
                    tzh = int(m.group("tzH1") if m.group("tzH1") is not None else m.group("tzH2"))
                    tzm_s = m.group("tzM1") if m.group("tzM1") is not None else m.group("tzM2")
                    tzs_s = m.group("tzS1") if m.group("tzS1") is not None else m.group("tzS2")
                    tzm = int(tzm_s) if tzm_s is not None else 0
                    tzs = int(tzs_s) if tzs_s is not None else 0
                    if not (0 <= tzh <= 23 and 0 <= tzm <= 59 and 0 <= tzs <= 59):
                        raise ValueError(f"ISO datetime {value!r} has out-of-range timezone offset")
                    tz_offset_sec = sign * (tzh * 3_600 + tzm * 60 + tzs)
                days = (parsed_d - _EPOCH_DATE).days
                utc_sec = days * 86_400 + hh * 3_600 + mm * 60 + ss - tz_offset_sec
                ts_ns = utc_sec * 1_000_000_000 + subsec_ns
        else:
            raise TypeError(f"Unsupported date type {type(value).__name__}")
        return self.check_timestamps(
            ts_ns,
            data_mode=data_mode,
            context_window_start_ts_ns=context_window_start_ts_ns,
        )

    def check_epoch_days(
        self,
        epoch_days: np.ndarray | Sequence[int] | int,
        *,
        data_mode: DataMode | str | int = DataMode.MODE_B_LIVE_T0,
        context_window_start_ts_ns: int | None = None,
    ) -> KronosQuarantineReceipt:
        """Check UTC epoch days since ``1970-01-01`` against ``2024-07-01``."""
        self._validate_self_invariants()
        if isinstance(epoch_days, (int, np.signedinteger)) and not isinstance(
            epoch_days, (bool, np.bool_, Enum)
        ):
            iv = int(epoch_days)
            if iv < INT64_MIN or iv > INT64_MAX:
                raise ValueError(f"epoch_days={iv} overflows signed int64")
            days_arr = np.array([iv], dtype=np.int64)
        elif isinstance(epoch_days, np.ndarray):
            days_arr = _as_checked_signed_int64_tensor_or_array(epoch_days, "epoch_days").reshape(
                -1
            )
        elif isinstance(epoch_days, Sequence) and not isinstance(epoch_days, (str, bytes)):
            vals = [
                _require_strict_int(d, "epoch_days[i]", min_value=INT64_MIN, max_value=INT64_MAX)
                for d in epoch_days
            ]
            days_arr = np.array(vals, dtype=np.int64)
        else:
            raise TypeError(f"Unsupported epoch_days type {type(epoch_days).__name__}")
        if days_arr.size == 0:
            raise ValueError("epoch_days must be non-empty")
        if bool(np.any((days_arr < -50_000) | (days_arr > 50_000))):
            raise ValueError("epoch_days contains out-of-range sentinel day")
        return self.check_timestamps(
            days_arr * np.int64(NS_PER_DAY),
            data_mode=data_mode,
            context_window_start_ts_ns=context_window_start_ts_ns,
        )

    def guard_call(
        self,
        fn: Callable[..., Any],
        *,
        decision_ts_ns: np.ndarray | Tensor | Sequence[int] | int,
        data_mode: DataMode | str | int = DataMode.MODE_B_LIVE_T0,
        context_window_start_ts_ns: int | None = None,
        public_avail_ts_ns: np.ndarray | Tensor | Sequence[int] | int | None = None,
        label_matured_ts_ns: np.ndarray | Tensor | Sequence[int] | int | None = None,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> tuple[Any, KronosQuarantineReceipt]:
        """Enforce quarantine BEFORE invoking ``fn(*args, **kwargs)``."""
        receipt = self.check_timestamps(
            decision_ts_ns,
            data_mode=data_mode,
            context_window_start_ts_ns=context_window_start_ts_ns,
            public_avail_ts_ns=public_avail_ts_ns,
            label_matured_ts_ns=label_matured_ts_ns,
        )
        result = fn(*args, **({} if kwargs is None else dict(kwargs)))
        return result, receipt


# ---------------------------------------------------------------------------
# External SOTA Rival Registry (Strictly 6 Clean Mode-A + 1 Quarantined Kronos)
# ---------------------------------------------------------------------------


class ExternalSotaRivalRegistry:
    """Canonical immutable registry of external SOTA benchmark rivals (never a 6th family!)."""

    def __init__(self) -> None:
        self._specs: dict[str, ExternalRivalMetadata] = {
            "EXT-1": ExternalRivalMetadata(
                rival_id="EXT-1",
                name="Qlib-LightGBM / PurgedGBDT",
                paradigm=PurgedGBDTExternalAdapter.paradigm,
                citation=PurgedGBDTExternalAdapter.reference_citation,
                param_count=0,
                mode_a_eligible=True,
            ),
            "EXT-2": ExternalRivalMetadata(
                rival_id="EXT-2",
                name=TabMRealMLPExternalRival.rival_name,
                paradigm=TabMRealMLPExternalRival.paradigm,
                citation=TabMRealMLPExternalRival.reference_citation,
                param_count=0,
                mode_a_eligible=True,
            ),
            "EXT-3": ExternalRivalMetadata(
                rival_id="EXT-3",
                name=MasterAAAI24ExternalRival.rival_name,
                paradigm=MasterAAAI24ExternalRival.paradigm,
                citation=MasterAAAI24ExternalRival.reference_citation,
                param_count=0,
                mode_a_eligible=True,
            ),
            "EXT-4": ExternalRivalMetadata(
                rival_id="EXT-4",
                name=PatchTSTExternalRival.rival_name,
                paradigm=PatchTSTExternalRival.paradigm,
                citation=PatchTSTExternalRival.reference_citation,
                param_count=0,
                mode_a_eligible=True,
            ),
            "EXT-5": ExternalRivalMetadata(
                rival_id="EXT-5",
                name=ITransformerExternalRival.rival_name,
                paradigm=ITransformerExternalRival.paradigm,
                citation=ITransformerExternalRival.reference_citation,
                param_count=0,
                mode_a_eligible=True,
            ),
            "EXT-6": ExternalRivalMetadata(
                rival_id="EXT-6",
                name=DLinearExternalRival.rival_name,
                paradigm=DLinearExternalRival.paradigm,
                citation=DLinearExternalRival.reference_citation,
                param_count=0,
                mode_a_eligible=True,
            ),
            QUARANTINED_KRONOS_RIVAL_ID: KronosQuarantineGuard().describe(),
        }
        self._view: Mapping[str, ExternalRivalMetadata] = MappingProxyType(self._specs)

    @property
    def canonical_families(self) -> tuple[str, ...]:
        return CANONICAL_FIVE_FAMILIES

    @property
    def k_total(self) -> int:
        return CANONICAL_K_TOTAL

    @property
    def specs(self) -> Mapping[str, ExternalRivalMetadata]:
        return self._view

    def mode_a_rival_ids(self) -> tuple[str, ...]:
        return CANONICAL_EXTERNAL_RIVAL_IDS

    def get(self, rival_id: str) -> ExternalRivalMetadata:
        if type(rival_id) is not str:
            raise TypeError(f"rival_id must be str, got {type(rival_id).__name__}")
        if rival_id not in self._specs:
            raise KeyError(
                f"Unknown external rival_id {rival_id!r}; allowed: {sorted(self._specs)}"
            )
        return self._specs[rival_id]

    def digest_sha256(self) -> str:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "canonical_families": list(CANONICAL_FIVE_FAMILIES),
            "k_internal": CANONICAL_INTERNAL_TRIALS_K,
            "k_external": CANONICAL_EXTERNAL_TRIALS_K,
            "k_total": CANONICAL_K_TOTAL,
            "rivals": {
                k: {
                    "name": v.name,
                    "role": v.role,
                    "is_canonical_family": v.is_canonical_family,
                    "mode_a_eligible": v.mode_a_eligible,
                    "pretrain_cutoff_date": v.pretrain_cutoff_date,
                    "earliest_clean_ts_ns": v.earliest_clean_ts_ns,
                }
                for k, v in sorted(self._specs.items())
            },
        }
        return _canonical_json_sha256(payload)


# ---------------------------------------------------------------------------
# Embargoed CSCV PBO, Scale-Relative MCS, and ExternalSotaVictoryGate (K=51)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EmbargoedCSCVPBOResult:
    """Result of exact embargoed CSCV Probability of Backtest Overfitting (``PBO``)."""

    pbo: float
    n_splits: int
    n_blocks: int
    embargo_sessions: int
    n_models: int
    n_sessions: int
    median_logit: float
    n_overfit_splits: int
    candidate_is_win_rate: float
    candidate_oos_median_rank_norm: float


_MAX_CSCV_BLOCKS: Final[int] = 20
_EXTREME_SCALE_HI: Final[float] = 1e100
_EXTREME_SCALE_LO: Final[float] = 1e-100
_FP64_MAX: Final[float] = float(np.finfo(np.float64).max)


def _dyadic_prescale_fp64(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Scale finite IEEE ``FP64`` array by exact power of 2 into ``(-1, 1)`` (0-ULP for normals)."""
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return a.copy(), 0
    max_abs = float(np.max(np.abs(a)))
    if max_abs == 0.0 or not math.isfinite(max_abs):
        return a.copy(), 0
    _, exp = math.frexp(max_abs)
    shift = -exp
    with np.errstate(under="ignore"):
        if abs(shift) > 512:
            s1 = shift // 2
            s2 = shift - s1
            scaled = (a * math.ldexp(1.0, s1)) * math.ldexp(1.0, s2)
        else:
            scaled = a * math.ldexp(1.0, shift)
    return scaled, shift


def _prescale_if_extreme_fp64(arr: np.ndarray) -> np.ndarray:
    """Apply exact dyadic prescaling only when magnitude risks ``x*x`` overflow/underflow."""
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return a
    max_abs = float(np.max(np.abs(a)))
    if max_abs > _EXTREME_SCALE_HI or (0.0 < max_abs < _EXTREME_SCALE_LO):
        scaled, _ = _dyadic_prescale_fp64(a)
        return scaled
    return a


def _safe_mean_fp64(arr: np.ndarray) -> float:
    """Overflow- and underflow-safe exact compensated mean in IEEE ``FP64``."""
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return 0.0
    scaled, shift = _dyadic_prescale_fp64(a)
    m_scaled = math.fsum(scaled.tolist()) / float(a.size)
    if m_scaled == 0.0:
        return 0.0
    try:
        return math.ldexp(m_scaled, -shift)
    except OverflowError:
        return math.copysign(_FP64_MAX, m_scaled)


def _safe_diff_fp64(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, bool]:
    """Compute ``a - b`` without IEEE ``FP64`` overflow; falls back to exact ``0.5*a - 0.5*b``."""
    with np.errstate(over="ignore", under="ignore"):
        diff = a - b
    if bool(np.all(np.isfinite(diff))):
        return diff, False
    with np.errstate(over="ignore", under="ignore"):
        return (0.5 * a) - (0.5 * b), True


def _safe_mean_diff_fp64(diff: np.ndarray, *, halved: bool) -> float:
    """Compute overflow-safe mean of ``diff`` accounting for exact 0.5 halving."""
    m = _safe_mean_fp64(diff)
    if not halved:
        return m
    with np.errstate(over="ignore"):
        doubled = 2.0 * m
    if math.isfinite(doubled):
        return float(doubled)
    return math.copysign(_FP64_MAX, m)


def _mcs_diff_is_constant(a: np.ndarray, b: np.ndarray) -> bool:
    """Return True iff ``a - b`` is constant within scale-relative tolerance (overflow-safe)."""
    d, _ = _safe_diff_fp64(a, b)
    ds, _ = _dyadic_prescale_fp64(d)
    ds_max = float(np.max(np.abs(ds)))
    if ds_max == 0.0:
        return True
    return float(np.ptp(ds)) <= _MCS_CONSTANT_REL_TOL * ds_max


def _sharpe_columns_fp64(mat: np.ndarray) -> np.ndarray:
    """Scale-invariant per-period column Sharpe ratios in IEEE ``FP64``."""
    n_obs, n_cols = int(mat.shape[0]), int(mat.shape[1])
    out = np.zeros(n_cols, dtype=np.float64)
    if n_obs < 2:
        return out
    denom = float(max(n_obs - 1, 1))
    for c in range(n_cols):
        col = mat[:, c]
        rs, _ = _dyadic_prescale_fp64(col)
        if float(np.max(np.abs(rs))) == 0.0:
            continue
        mu = float(np.mean(rs))
        centered = rs - mu
        sd = math.sqrt(float(np.sum(centered * centered)) / denom)
        if float(np.ptp(rs)) > _MCS_CONSTANT_REL_TOL * float(np.max(np.abs(rs))) and sd > 0.0:
            val = mu / sd
            out[c] = val if math.isfinite(val) else 0.0
    return out


def _annualized_sharpe_with_sign_fp64(
    returns: np.ndarray, periods_per_year: float
) -> tuple[float, bool, bool]:
    """Return ``(sharpe_ann, is_degenerate, is_const_positive)`` using dyadic-safe ``FP64`` math."""
    n_obs = int(returns.size)
    if n_obs < 2:
        return 0.0, True, False
    scale = float(np.max(np.abs(returns)))
    if scale == 0.0 or not math.isfinite(scale):
        return 0.0, True, False
    rs, _ = _dyadic_prescale_fp64(returns)
    rs_max = float(np.max(np.abs(rs)))
    mu = math.fsum(rs.tolist()) / float(n_obs)
    diff = rs - mu
    var = math.fsum((diff * diff).tolist()) / float(n_obs - 1)
    if float(np.ptp(rs)) <= _MCS_CONSTANT_REL_TOL * rs_max or var <= 0.0 or not math.isfinite(var):
        return 0.0, True, bool(mu > 0.0)
    sr_ann = (mu / math.sqrt(var)) * math.sqrt(float(periods_per_year))
    if not math.isfinite(sr_ann):
        return 0.0, True, bool(mu > 0.0)
    return sr_ann, False, False


def _annualized_sharpe_fp64(returns: np.ndarray, periods_per_year: float) -> tuple[float, bool]:
    """Return ``(sharpe_ann, is_degenerate)`` using scale-safe two-pass ``FP64`` math."""
    sr_ann, is_degen, _ = _annualized_sharpe_with_sign_fp64(returns, periods_per_year)
    return sr_ann, is_degen


def compute_embargoed_cscv_pbo_fp64(
    returns_matrix: np.ndarray,
    *,
    n_blocks: int = 10,
    embargo_sessions: int = 5,
    min_block_sessions: int = 10,
    candidate_col: int = 0,
) -> EmbargoedCSCVPBOResult:
    """Compute exact embargoed CSCV ``PBO`` (Bailey et al. 2017) in upward IEEE ``FP64``.

    Splits ``returns_matrix`` (``[T, M]``) into ``S = n_blocks`` chronological blocks
    (``4 <= S <= 20``, even) and evaluates all ``C(S, S/2)`` symmetric IS/OOS partitions,
    trimming ``embargo_sessions >= 5`` edge sessions on every OOS boundary adjacent to an
    IS block. Exact IS Sharpe ties are averaged symmetrically across all tied winners.
    """
    assert_strict_ieee_fp32_runtime()
    mat = _validate_ieee_float_ndarray(
        returns_matrix, "returns_matrix", ndim=2, require_finite=True
    )
    n_obs, n_models = int(mat.shape[0]), int(mat.shape[1])
    if n_models < 2:
        raise ValueError(f"CSCV PBO requires >= 2 models, got {n_models}")
    s_blocks = _require_strict_int(n_blocks, "n_blocks", min_value=4, max_value=_MAX_CSCV_BLOCKS)
    if s_blocks % 2 != 0:
        raise ValueError(f"n_blocks must be even for symmetric IS/OOS splits, got {s_blocks}")
    emb = _require_strict_int(embargo_sessions, "embargo_sessions", min_value=5)
    min_b = _require_strict_int(min_block_sessions, "min_block_sessions", min_value=2)
    cand_c = _require_strict_int(
        candidate_col, "candidate_col", min_value=0, max_value=n_models - 1
    )

    min_req = s_blocks * (min_b + 2 * emb)
    if n_obs < min_req:
        raise ValueError(
            f"CSCV_INSUFFICIENT_SESSIONS: T={n_obs} < required {min_req} for "
            f"n_blocks={s_blocks}, two-sided embargo=2*{emb}, min_block_sessions={min_b}"
        )

    block_indices = np.array_split(np.arange(n_obs, dtype=np.int64), s_blocks)
    half = s_blocks // 2
    all_blocks = set(range(s_blocks))
    logits: list[float] = []
    cand_oos_ranks: list[float] = []
    cand_is_wins = 0.0
    n_overfit = 0

    for is_combo in itertools.combinations(range(s_blocks), half):
        is_set = set(is_combo)
        oos_combo = tuple(sorted(all_blocks - is_set))
        is_rows = np.concatenate([block_indices[b] for b in is_combo])
        oos_parts: list[np.ndarray] = []
        for b in oos_combo:
            b_idx = block_indices[b]
            trim_l = emb if (b - 1) in is_set else 0
            trim_r = emb if (b + 1) in is_set else 0
            hi = int(b_idx.size) - trim_r
            if hi - trim_l < min_b:
                raise ValueError(
                    f"CSCV_OOS_BLOCK_EMBARGO_EXHAUSTION: block {b} retained "
                    f"{max(0, hi - trim_l)} < {min_b} rows"
                )
            oos_parts.append(b_idx[trim_l:hi])
        oos_rows = np.concatenate(oos_parts)

        sr_is = _sharpe_columns_fp64(mat[is_rows])
        sr_oos = _sharpe_columns_fp64(mat[oos_rows])
        max_sr = float(np.max(sr_is))
        tied = np.nonzero(sr_is == max_sr)[0]
        if int(cand_c) in tied.tolist():
            cand_is_wins += 1.0 / float(tied.size)
        ranks_oos = stats.rankdata(sr_oos, method="average")
        cand_oos_ranks.append(float(ranks_oos[cand_c]) / float(n_models + 1))
        omega_c = float(np.mean(ranks_oos[tied])) / float(n_models + 1)
        omega_c = min(max(omega_c, 1e-12), 1.0 - 1e-12)
        lam_c = math.log(omega_c / (1.0 - omega_c))
        logits.append(lam_c)
        if lam_c <= 0.0:
            n_overfit += 1

    n_splits = len(logits)
    return EmbargoedCSCVPBOResult(
        pbo=float(n_overfit) / float(n_splits),
        n_splits=n_splits,
        n_blocks=s_blocks,
        embargo_sessions=emb,
        n_models=n_models,
        n_sessions=n_obs,
        median_logit=float(np.median(np.asarray(logits, dtype=np.float64))),
        n_overfit_splits=n_overfit,
        candidate_is_win_rate=cand_is_wins / float(n_splits),
        candidate_oos_median_rank_norm=float(
            np.median(np.asarray(cand_oos_ranks, dtype=np.float64))
        ),
    )


def _run_scale_safe_mcs_fp64(
    losses_mat: np.ndarray,
    *,
    alpha: float,
    method: Literal["R", "max"] = "R",
    block_length: float,
    replicates: int,
    seed: int,
) -> tuple[set[int], dict[int, float]]:
    """Run Hansen-Lunde-Nason ``MCS`` with greedy mean-ascending scale-safe pruning.

    Processes models in ascending mean-loss order so an extreme outlier (e.g. ``1e14``)
    can NEVER inflate a pairwise tie tolerance or bridge two distinct finite-scale models,
    and dyadic-prescales surviving columns so ``1e-200``/``1e200`` scales never trigger
    ``FloatingPointError`` inside ``arch.bootstrap.MCS``.
    """
    n_obs, n_models = int(losses_mat.shape[0]), int(losses_mat.shape[1])
    if n_models < 1:
        return set(), {}
    if n_models == 1:
        return {0}, {0: 1.0}

    mean_losses = np.array(
        [_safe_mean_fp64(losses_mat[:, m]) for m in range(n_models)],
        dtype=np.float64,
    )
    order_asc = sorted(range(n_models), key=lambda m: (float(mean_losses[m]), m))
    rep_indices: list[int] = []
    rep_tied_members: dict[int, list[int]] = {}
    mcs_pvals: dict[int, float] = {}

    for m in order_asc:
        col_m = losses_mat[:, m]
        matched_rep: int | None = None
        for r in rep_indices:
            if _mcs_diff_is_constant(col_m, losses_mat[:, r]):
                matched_rep = r
                break
        if matched_rep is None:
            rep_indices.append(m)
            rep_tied_members[m] = [m]
        else:
            mu_r = float(mean_losses[matched_rep])
            mu_m = float(mean_losses[m])
            scale_rm = max(abs(mu_r), abs(mu_m))
            with np.errstate(over="ignore", under="ignore"):
                delta_mu = mu_m - mu_r
            if math.isfinite(delta_mu):
                is_tied = delta_mu <= _MCS_CONSTANT_REL_TOL * scale_rm
            else:
                is_tied = (0.5 * mu_m - 0.5 * mu_r) <= _MCS_CONSTANT_REL_TOL * (0.5 * scale_rm)
            if is_tied:
                rep_tied_members[matched_rep].append(m)
            else:
                mcs_pvals[m] = 0.0

    # Handle extreme multi-scale matrices where squaring pairwise loss differentials inside
    # arch.bootstrap.MCS would underflow (< 1e-120 -> d^2 < 1e-240) or overflow (> 1e120).
    _mcs_quad_lo = 1e-120
    _mcs_quad_hi = 1e120

    def _is_quad_safe(mat: np.ndarray) -> bool:
        k_cols = int(mat.shape[1])
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for a in range(k_cols):
                for b in range(a + 1, k_cols):
                    d_ab = mat[:, a] - mat[:, b]
                    if not bool(np.all(np.isfinite(d_ab))):
                        return False
                    m_ab = float(np.max(np.abs(d_ab)))
                    if not math.isfinite(m_ab) or m_ab > _mcs_quad_hi:
                        return False
                    ptp_ab = float(np.max(d_ab) - np.min(d_ab))
                    if not math.isfinite(ptp_ab) or ptp_ab < _mcs_quad_lo or ptp_ab > _mcs_quad_hi:
                        return False
                    if ptp_ab <= _MCS_CONSTANT_REL_TOL * m_ab:
                        return False
                    sd_ab = float(np.std(d_ab, ddof=1))
                    if not math.isfinite(sd_ab) or sd_ab < _mcs_quad_lo:
                        return False
        return True

    def _pairwise_prescaled_hln_mcs(
        mat: np.ndarray, *, rep_means: np.ndarray, blk_len: int
    ) -> tuple[set[int], dict[int, float]]:
        """Exact scale-invariant HLN (2011) stationary-bootstrap MCS with per-pair dyadic scaling.

        Used only when cross-column dynamic range exceeds ``1e120`` (e.g. oscillating ``1e200``
        alongside ``1e-200``) so quadratic variance calculation never underflows or overflows.
        """
        t_len, k_cols = int(mat.shape[0]), int(mat.shape[1])
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
        p_restart = 1.0 / float(max(blk_len, 1))
        starts = rng.integers(0, t_len, size=(replicates, t_len), dtype=np.int64)
        restarts = rng.random(size=(replicates, t_len)) < p_restart
        restarts[:, 0] = True
        boot_idx = np.empty((replicates, t_len), dtype=np.int64)
        boot_idx[:, 0] = starts[:, 0]
        for t in range(1, t_len):
            boot_idx[:, t] = np.where(
                restarts[:, t], starts[:, t], (boot_idx[:, t - 1] + 1) % t_len
            )

        t_obs_mat = np.zeros((k_cols, k_cols), dtype=np.float64)
        t_star_mat = np.zeros((k_cols, k_cols, replicates), dtype=np.float64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for i in range(k_cols):
                for j in range(i + 1, k_cols):
                    d_ij, _ = _safe_diff_fp64(mat[:, i], mat[:, j])
                    ds_ij, _ = _dyadic_prescale_fp64(d_ij)
                    bar_d = math.fsum(ds_ij.tolist()) / float(t_len)
                    c_ij = ds_ij - bar_d
                    cs_ij, c_shift = _dyadic_prescale_fp64(c_ij)
                    boot_c = cs_ij[boot_idx].mean(axis=1)
                    se_s = math.sqrt(float(np.mean(boot_c * boot_c)))
                    if not math.isfinite(se_s) or se_s <= 0.0:
                        emp_se = float(np.std(cs_ij, ddof=1)) / math.sqrt(float(t_len))
                        se_s = emp_se if (math.isfinite(emp_se) and emp_se > 0.0) else 0.0
                    if se_s > 0.0:
                        try:
                            bar_scaled = math.ldexp(bar_d, c_shift)
                        except OverflowError:
                            bar_scaled = math.copysign(1e300, bar_d)
                        tv = bar_scaled / se_s
                        if not math.isfinite(tv):
                            tv = math.copysign(1e300, bar_d)
                        ts_vec = boot_c / se_s
                    else:
                        tv = math.copysign(1e300, bar_d) if bar_d != 0.0 else 0.0
                        ts_vec = np.zeros(replicates, dtype=np.float64)
                    t_obs_mat[i, j] = tv
                    t_obs_mat[j, i] = -tv
                    t_star_mat[i, j, :] = ts_vec
                    t_star_mat[j, i, :] = -ts_vec

        active = list(range(k_cols))
        p_out: dict[int, float] = {}
        p_running = 0.0
        while len(active) > 1:
            if method == "R":
                sub_obs = t_obs_mat[np.ix_(active, active)]
                max_row = np.max(sub_obs, axis=1)
                t_stat = float(np.max(max_row))
                t_boot = np.zeros(replicates, dtype=np.float64)
                for ii in range(len(active)):
                    ai = active[ii]
                    for jj in range(ii + 1, len(active)):
                        aj = active[jj]
                        np.maximum(t_boot, np.abs(t_star_mat[ai, aj, :]), out=t_boot)
                p_step = float(np.mean(t_boot >= t_stat))
                p_running = max(p_running, min(max(p_step, 0.0), 1.0))
                worst_local = max(
                    range(len(active)),
                    key=lambda idx: (float(max_row[idx]), float(rep_means[active[idx]]), idx),
                )
            else:
                m_cnt = len(active)
                z_obs = np.empty(m_cnt, dtype=np.float64)
                z_star = np.empty((m_cnt, replicates), dtype=np.float64)
                denom = float(m_cnt - 1)
                for ii, ai in enumerate(active):
                    others = [aj for aj in active if aj != ai]
                    raw_o = float(np.sum(t_obs_mat[ai, others])) / denom
                    raw_s = np.sum(t_star_mat[ai, others, :], axis=0) / denom
                    se_z = math.sqrt(float(np.mean(raw_s * raw_s)))
                    if math.isfinite(se_z) and se_z > 0.0:
                        z_obs[ii] = raw_o / se_z
                        z_star[ii, :] = raw_s / se_z
                    else:
                        z_obs[ii] = math.copysign(1e300, raw_o) if raw_o != 0.0 else 0.0
                        z_star[ii, :] = 0.0
                t_stat = float(np.max(z_obs))
                t_boot = np.max(z_star, axis=0)
                p_step = float(np.mean(t_boot >= t_stat))
                p_running = max(p_running, min(max(p_step, 0.0), 1.0))
                worst_local = max(
                    range(m_cnt),
                    key=lambda idx: (float(z_obs[idx]), float(rep_means[active[idx]]), idx),
                )
            elim_pos = active.pop(worst_local)
            p_out[elim_pos] = p_running
        p_out[active[0]] = 1.0
        inc_pos = {pos for pos, pv in p_out.items() if pv >= alpha}
        return inc_pos, p_out

    while len(rep_indices) > 1:
        dedup_raw = np.ascontiguousarray(losses_mat[:, rep_indices], dtype=np.float64)
        dedup_scaled_chk, _ = _dyadic_prescale_fp64(dedup_raw)
        if _is_quad_safe(dedup_scaled_chk):
            break
        # Highest-mean surviving rep dominates dynamic range; peel if strictly dominated everywhere.
        worst_pos = len(rep_indices) - 1
        worst_rep = rep_indices[worst_pos]
        best_rep = rep_indices[0]
        diff_wb, _ = _safe_diff_fp64(losses_mat[:, worst_rep], losses_mat[:, best_rep])
        if float(np.min(diff_wb)) > 0.0:
            for member in rep_tied_members.pop(worst_rep):
                mcs_pvals[member] = 0.0
            rep_indices.pop(worst_pos)
            continue
        break

    if len(rep_indices) == 1:
        only_rep = rep_indices[0]
        included_set = set(rep_tied_members[only_rep])
        for m in included_set:
            mcs_pvals[m] = 1.0
        return included_set, mcs_pvals

    dedup_losses = np.ascontiguousarray(losses_mat[:, rep_indices], dtype=np.float64)
    dedup_scaled, _ = _dyadic_prescale_fp64(dedup_losses)
    blk = max(2, min(int(round(block_length)), n_obs - 1))

    raw_inc: set[int] | None = None
    raw_p: dict[int, float] | None = None
    candidates_for_arch: list[np.ndarray] = []
    if _is_quad_safe(dedup_losses):
        candidates_for_arch.append(dedup_losses)
    if _is_quad_safe(dedup_scaled):
        candidates_for_arch.append(dedup_scaled)

    for mcs_input in candidates_for_arch:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                mcs_raw = model_confidence_set(
                    mcs_input,
                    size=alpha,
                    method=method,
                    block_length=blk,
                    replicates=replicates,
                    seed=seed,
                )
        except (FloatingPointError, TypeError, RuntimeWarning):
            continue
        if "included" in mcs_raw:
            cand_p = {int(k): float(v) for k, v in mcs_raw["pvalues"].items()}
            if len(cand_p) == len(rep_indices) and all(math.isfinite(v) for v in cand_p.values()):
                raw_inc = {int(k) for k in mcs_raw["included"]}
                raw_p = cand_p
                break

    if raw_inc is None or raw_p is None:
        raw_inc, raw_p = _pairwise_prescaled_hln_mcs(
            dedup_losses, rep_means=mean_losses[rep_indices], blk_len=blk
        )

    included_out: set[int] = set()
    for pos, rep in enumerate(rep_indices):
        pv = min(max(raw_p.get(pos, 0.0), 0.0), 1.0)
        is_inc = pos in raw_inc
        for m in rep_tied_members[rep]:
            mcs_pvals[m] = pv
            if is_inc:
                included_out.add(m)
    return included_out, mcs_pvals


def _validate_optional_b7_metrics(
    b7_metrics: Mapping[str, MetricEvaluationRecord] | None, owner: str
) -> Mapping[str, MetricEvaluationRecord] | None:
    if b7_metrics is None:
        return None
    assert_strict_ieee_fp32_runtime()
    if not isinstance(b7_metrics, Mapping):
        raise TypeError(f"{owner}.b7_metrics must be a Mapping, got {type(b7_metrics).__name__}")
    from mars_titan.v15.tier_b.metrics_45_autosize_audit import MetricEvaluationRecord

    copied: dict[str, MetricEvaluationRecord] = {}
    for k, rec in b7_metrics.items():
        _require_exact_stripped_str(k, f"{owner}.b7_metrics key")
        if type(rec) is not MetricEvaluationRecord:
            raise TypeError(
                f"{owner}.b7_metrics[{k!r}] must be exact MetricEvaluationRecord, "
                f"got {type(rec).__name__}"
            )
        if rec.value is not None:
            _require_finite_float(rec.value, f"{owner}.b7_metrics[{k!r}].value")
        if rec.target_value is not None:
            _require_finite_float(rec.target_value, f"{owner}.b7_metrics[{k!r}].target_value")
        copied[k] = rec
    return MappingProxyType(copied)


def _validate_optional_market_returns(
    market_rets: Mapping[str, np.ndarray] | None, owner: str
) -> Mapping[str, np.ndarray] | None:
    if market_rets is None:
        return None
    if not isinstance(market_rets, Mapping) or len(market_rets) == 0:
        raise ValueError(f"{owner}.market_net_returns_2x must be a non-empty Mapping when supplied")
    copied: dict[str, np.ndarray] = {}
    for mk, arr in market_rets.items():
        _require_exact_stripped_str(mk, f"{owner}.market_net_returns_2x key")
        v = _validate_ieee_float_ndarray(
            arr, f"{owner}.market_net_returns_2x[{mk!r}]", ndim=1, require_finite=True
        )
        if v.size < 3:
            raise ValueError(
                f"{owner}.market_net_returns_2x[{mk!r}] requires >= 3 sessions, got {v.size}"
            )
        copied[mk] = v
    return MappingProxyType(copied)


@dataclass(frozen=True)
class CandidateSeriesInput:
    """Validated aligned session evaluation series for a canonical ``F1–F5`` winner."""

    candidate_id: str
    family_id: str
    net_returns_2x: np.ndarray
    crps_mix_by_session: np.ndarray
    net_returns_3x: np.ndarray | None = None
    neutralized_ic_by_session: np.ndarray | None = None
    var05_cc_p: float | None = None
    crash_max_drawdown: float | None = None  # Non-negative magnitude in [0.0, 1.0]
    market_net_returns_2x: Mapping[str, np.ndarray] | None = None
    b7_metrics: Mapping[str, MetricEvaluationRecord] | None = None

    def __post_init__(self) -> None:
        _require_exact_stripped_str(self.candidate_id, "candidate_id")
        if type(self.family_id) is not str or self.family_id not in CANONICAL_FIVE_FAMILIES:
            raise ValueError(
                f"NON_CANONICAL_FAMILY_REJECTED: family_id={self.family_id!r} not in "
                f"strictly 5 canonical families {CANONICAL_FIVE_FAMILIES}!"
            )
        r2 = _validate_ieee_float_ndarray(
            self.net_returns_2x, "candidate.net_returns_2x", ndim=1, require_finite=True
        )
        crps = _validate_ieee_float_ndarray(
            self.crps_mix_by_session,
            "candidate.crps_mix_by_session",
            ndim=1,
            require_finite=True,
            min_value=0.0,
        )
        if r2.shape != crps.shape or r2.size < 3:
            raise ValueError(
                f"candidate series length mismatch or < 3: "
                f"net_returns_2x={r2.shape}, crps_mix={crps.shape}"
            )
        object.__setattr__(self, "net_returns_2x", r2)
        object.__setattr__(self, "crps_mix_by_session", crps)

        if self.net_returns_3x is not None:
            r3 = _validate_ieee_float_ndarray(
                self.net_returns_3x, "candidate.net_returns_3x", ndim=1, require_finite=True
            )
            if r3.shape != r2.shape:
                raise ValueError(f"candidate.net_returns_3x shape {r3.shape} != {r2.shape}")
            object.__setattr__(self, "net_returns_3x", r3)
        if self.neutralized_ic_by_session is not None:
            ic = _validate_ieee_float_ndarray(
                self.neutralized_ic_by_session,
                "candidate.neutralized_ic_by_session",
                ndim=1,
                require_finite=True,
            )
            if ic.shape != r2.shape:
                raise ValueError(
                    f"candidate.neutralized_ic_by_session shape {ic.shape} != {r2.shape}"
                )
            if float(np.max(np.abs(ic))) > 1.0 + 1e-12:
                raise ValueError("candidate.neutralized_ic_by_session outside [-1, 1]")
            object.__setattr__(self, "neutralized_ic_by_session", ic)
        if self.var05_cc_p is not None:
            vp = _require_finite_float(
                self.var05_cc_p, "candidate.var05_cc_p", min_value=0.0, max_value=1.0
            )
            object.__setattr__(self, "var05_cc_p", vp)
        if self.crash_max_drawdown is not None:
            cmdd = _require_finite_float(
                self.crash_max_drawdown,
                "candidate.crash_max_drawdown",
                min_value=0.0,
                max_value=1.0,
            )
            object.__setattr__(self, "crash_max_drawdown", cmdd)
        object.__setattr__(
            self,
            "market_net_returns_2x",
            _validate_optional_market_returns(self.market_net_returns_2x, "candidate"),
        )
        object.__setattr__(
            self,
            "b7_metrics",
            _validate_optional_b7_metrics(self.b7_metrics, "candidate"),
        )


@dataclass(frozen=True)
class ExternalRivalSeriesInput:
    """Validated aligned session evaluation series for an external SOTA benchmark rival."""

    rival_id: str
    net_returns_2x: np.ndarray
    crps_mix_by_session: np.ndarray
    role: Literal["EXTERNAL_SOTA_BENCHMARK"] = EXTERNAL_RIVAL_ROLE
    neutralized_ic_by_session: np.ndarray | None = None
    crash_max_drawdown: float | None = None  # Non-negative magnitude in [0.0, 1.0]
    market_net_returns_2x: Mapping[str, np.ndarray] | None = None
    b7_metrics: Mapping[str, MetricEvaluationRecord] | None = None

    def __post_init__(self) -> None:
        if type(self.rival_id) is not str:
            raise TypeError(f"rival_id must be str, got {type(self.rival_id).__name__}")
        allowed = (*CANONICAL_EXTERNAL_RIVAL_IDS, QUARANTINED_KRONOS_RIVAL_ID)
        if self.rival_id not in allowed:
            raise ValueError(f"INVALID_EXTERNAL_RIVAL_ID: {self.rival_id!r} not in {allowed}")
        if type(self.role) is not str or self.role != EXTERNAL_RIVAL_ROLE:
            raise ValueError(
                f"INVALID_EXTERNAL_RIVAL_ROLE: expected {EXTERNAL_RIVAL_ROLE!r}, got {self.role!r}"
            )
        r2 = _validate_ieee_float_ndarray(
            self.net_returns_2x, f"{self.rival_id}.net_returns_2x", ndim=1, require_finite=True
        )
        crps = _validate_ieee_float_ndarray(
            self.crps_mix_by_session,
            f"{self.rival_id}.crps_mix_by_session",
            ndim=1,
            require_finite=True,
            min_value=0.0,
        )
        if r2.shape != crps.shape or r2.size < 3:
            raise ValueError(
                f"{self.rival_id} series length mismatch or < 3: "
                f"net_returns_2x={r2.shape}, crps_mix={crps.shape}"
            )
        object.__setattr__(self, "net_returns_2x", r2)
        object.__setattr__(self, "crps_mix_by_session", crps)

        if self.neutralized_ic_by_session is not None:
            ic = _validate_ieee_float_ndarray(
                self.neutralized_ic_by_session,
                f"{self.rival_id}.neutralized_ic_by_session",
                ndim=1,
                require_finite=True,
            )
            if ic.shape != r2.shape:
                raise ValueError(
                    f"{self.rival_id}.neutralized_ic_by_session shape {ic.shape} != {r2.shape}"
                )
            if float(np.max(np.abs(ic))) > 1.0 + 1e-12:
                raise ValueError(f"{self.rival_id}.neutralized_ic_by_session outside [-1, 1]")
            object.__setattr__(self, "neutralized_ic_by_session", ic)
        if self.crash_max_drawdown is not None:
            cmdd = _require_finite_float(
                self.crash_max_drawdown,
                f"{self.rival_id}.crash_max_drawdown",
                min_value=0.0,
                max_value=1.0,
            )
            object.__setattr__(self, "crash_max_drawdown", cmdd)
        object.__setattr__(
            self,
            "market_net_returns_2x",
            _validate_optional_market_returns(self.market_net_returns_2x, self.rival_id),
        )
        object.__setattr__(
            self,
            "b7_metrics",
            _validate_optional_b7_metrics(self.b7_metrics, self.rival_id),
        )


@dataclass(frozen=True, slots=True)
class ExternalSotaVictoryGateConfig:
    """Strict quantitative superiority thresholds (blueprint ``§3.2``, ``K_total = 51``)."""

    k_total: int = CANONICAL_K_TOTAL
    min_dsr: float = 0.95
    max_pbo: float = 0.20
    max_spa_pvalue: float = 0.05
    max_rw_pvalue: float = 0.05
    mcs_alpha: float = 0.05
    mcs_method: Literal["R", "max"] = "R"
    max_external_in_mcs: int = 0
    min_delta_sharpe_2x: float = 0.30
    min_crps_skill: float = 0.015
    min_delta_neutralized_ic: float = 0.0050
    min_sharpe_3x: float = 0.75
    min_var05_cc_p: float = 0.05
    min_crash_mdd_reduction: float = 0.20
    periods_per_year: float = 252.0
    bootstrap_block_length: float = 5.0
    n_bootstrap: int = 500
    mcs_replicates: int = 500
    cscv_n_blocks: int = 10
    cscv_embargo_sessions: int = 5
    cscv_min_block_sessions: int = 10
    seed: int = 42
    require_all_six_rivals: bool = True
    require_clean_kronos_context_window: bool = False

    def __post_init__(self) -> None:
        k = _require_strict_int(self.k_total, "k_total", min_value=CANONICAL_K_TOTAL)
        if k < CANONICAL_K_TOTAL:
            raise ValueError(f"Expected k >= {CANONICAL_K_TOTAL}, got {k}")
        _require_finite_float(self.min_dsr, "min_dsr", min_value=0.5, max_value=1.0)
        _require_finite_float(self.max_pbo, "max_pbo", strictly_positive=True, max_value=0.5)
        _require_finite_float(
            self.max_spa_pvalue, "max_spa_pvalue", strictly_positive=True, max_value=0.5
        )
        _require_finite_float(
            self.max_rw_pvalue, "max_rw_pvalue", strictly_positive=True, max_value=0.5
        )
        _require_finite_float(self.mcs_alpha, "mcs_alpha", strictly_positive=True, max_value=0.5)
        if type(self.mcs_method) is not str or self.mcs_method not in ("R", "max"):
            raise ValueError(f"mcs_method must be 'R' or 'max', got {self.mcs_method!r}")
        _require_strict_int(self.max_external_in_mcs, "max_external_in_mcs", min_value=0)
        _require_finite_float(self.min_delta_sharpe_2x, "min_delta_sharpe_2x", min_value=0.0)
        _require_finite_float(self.min_crps_skill, "min_crps_skill", min_value=0.0, max_value=1.0)
        _require_finite_float(
            self.min_delta_neutralized_ic, "min_delta_neutralized_ic", min_value=0.0
        )
        _require_finite_float(self.min_sharpe_3x, "min_sharpe_3x")
        _require_finite_float(self.min_var05_cc_p, "min_var05_cc_p", min_value=0.0, max_value=1.0)
        _require_finite_float(
            self.min_crash_mdd_reduction,
            "min_crash_mdd_reduction",
            min_value=0.0,
            max_value=1.0,
        )
        # Bound periods_per_year to [1.0, 525_960.0] (annual .. 1-min Julian-year bars) so
        # lo_2002_sharpe(q=round(ppy)) cannot fail with q=0 or suffer O(q) CPU/memory DoS.
        _require_finite_float(
            self.periods_per_year, "periods_per_year", min_value=1.0, max_value=525_960.0
        )
        _require_finite_float(self.bootstrap_block_length, "bootstrap_block_length", min_value=1.0)
        _require_strict_int(self.n_bootstrap, "n_bootstrap", min_value=100)
        _require_strict_int(self.mcs_replicates, "mcs_replicates", min_value=100)
        sb = _require_strict_int(
            self.cscv_n_blocks, "cscv_n_blocks", min_value=4, max_value=_MAX_CSCV_BLOCKS
        )
        if sb % 2 != 0:
            raise ValueError(f"cscv_n_blocks must be even, got {sb}")
        _require_strict_int(self.cscv_embargo_sessions, "cscv_embargo_sessions", min_value=5)
        _require_strict_int(self.cscv_min_block_sessions, "cscv_min_block_sessions", min_value=2)
        _require_strict_int(self.seed, "seed")
        _require_strict_bool(self.require_all_six_rivals, "require_all_six_rivals")
        _require_strict_bool(
            self.require_clean_kronos_context_window, "require_clean_kronos_context_window"
        )


@dataclass(frozen=True, slots=True)
class RivalPairwiseComparison:
    """Head-to-head diagnostic breakdown of candidate vs one external SOTA rival."""

    rival_id: str
    rival_sharpe_2x: float
    rival_crps_mean: float
    delta_sharpe_2x: float
    crps_skill: float
    mean_ret_diff: float
    mean_crps_reduction: float
    spa_ret_p_consistent: float
    spa_ret_p_upper: float
    spa_crps_p_consistent: float
    spa_crps_p_upper: float
    rw_ret_p_adj: float
    rw_crps_p_adj: float
    dm_crps_pvalue: float | None
    mcs_crps_pvalue: float
    mcs_crps_included: bool
    mcs_ret_pvalue: float
    mcs_ret_included: bool


@dataclass(frozen=True)
class ExternalSotaVictoryVerdict:
    """Immutable SHA-256-sealed head-to-head certification verdict (``K_total = 51``)."""

    schema_version: str
    candidate_id: str
    family_id: str
    data_mode: DataMode
    n_sessions: int
    k_total: int
    effective_trials: float
    rival_ids: tuple[str, ...]
    passed: bool
    gate_results: Mapping[str, bool]
    failure_reasons: tuple[str, ...]
    candidate_sharpe_2x: float
    candidate_sharpe_lo_2x: float | None
    best_external_sharpe_2x: float
    delta_sharpe_2x: float
    candidate_crps_mean: float
    best_external_crps_mean: float
    crps_skill: float
    dsr_ls_gumbel: float
    dsr_blp_classic: float
    dsr_boot: float
    dsr_boot_best_is_candidate: bool
    pbo_result: EmbargoedCSCVPBOResult
    max_spa_ret_p: float
    max_spa_crps_p: float
    max_rw_ret_p_adj: float
    max_rw_crps_p_adj: float
    candidate_in_mcs_crps: bool
    candidate_in_mcs_ret: bool
    external_survivors_mcs_crps: tuple[str, ...]
    external_survivors_mcs_ret: tuple[str, ...]
    pairwise: Mapping[str, RivalPairwiseComparison]
    candidate_sharpe_3x: float | None
    delta_neutralized_ic: float | None
    var05_cc_p: float | None
    crash_mdd_reduction_vs_ext1: float | None
    crash_mdd_reduction_vs_ext3: float | None
    per_market_delta_sharpe_2x: Mapping[str, float]
    inputs_sha256: str
    verdict_sha256: str
    kronos_quarantine_receipt: KronosQuarantineReceipt | None = None


class ExternalSotaVictoryGate:
    """Apples-to-apples superiority gate certifying ``F1–F5`` winner vs ALL 6 external SOTA rivals.

    Enforces blueprint ``§3.2`` using frozen ``certification_v15`` (``lo_2002_sharpe``, ``dsr_ls``,
    ``dsr_dependent_bootstrap``, ``hansen_spa_test``, ``romano_wolf_stepm``), frozen
    ``predictive_ability`` (``model_confidence_set``, ``diebold_mariano``), and exact embargoed
    ``FP64`` ``CSCV PBO`` with ``K_total >= 51``.

    Notes on ``§3.2`` diagnostics:
        Pairwise ``dm_crps_pvalue`` (Diebold-Mariano, Newey-West HAC variance) is reported as a
        secondary diagnostic inside ``RivalPairwiseComparison`` alongside primary FWER-controlling
        Hansen SPA, Romano-Wolf StepM, and Hansen-Lunde-Nason ``MCS_95%`` gates. Optional extended
        ``§3.2`` thresholds (``sharpe_3x``, ``delta_neutralized_ic``, ``var05_cc_p``,
        ``crash_mdd_reduction``, ``per_market_fm8_universality``) are enforced symmetrically and
        fail-closed whenever any party supplies the corresponding input series.
    """

    def __init__(self, config: ExternalSotaVictoryGateConfig | None = None, **kwargs: Any) -> None:
        assert_strict_ieee_fp32_runtime()
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword arguments, not both")
        self.config = config if config is not None else ExternalSotaVictoryGateConfig(**kwargs)
        self._kronos_guard = KronosQuarantineGuard(
            require_clean_context_window=self.config.require_clean_kronos_context_window
        )

    @staticmethod
    def _canon_f8_bytes(arr: np.ndarray) -> bytes:
        a = np.ascontiguousarray(arr, dtype=np.float64)
        a = np.where(a == 0.0, 0.0, a)
        return np.ascontiguousarray(a, dtype="<f8").tobytes()

    @staticmethod
    def _len_tok(s: str) -> bytes:
        b = s.encode("utf-8")
        return f"{len(b)}:".encode("ascii") + b

    @classmethod
    def _update_b7_metrics_hash(
        cls,
        h: Any,
        b7_metrics: Mapping[str, MetricEvaluationRecord] | None,
    ) -> None:
        if b7_metrics is None:
            h.update(b"|b7:0|")
            return
        h.update(f"|b7:1:{len(b7_metrics)}|".encode("ascii"))
        for k, rec in sorted(b7_metrics.items()):
            h.update(cls._len_tok(k))
            h.update(cls._len_tok(rec.name))
            h.update(
                b"|V:" + _format_fp64_exact(rec.value).encode("ascii")
                if rec.value is not None
                else b"|V:N"
            )
            h.update(f"|C:{int(rec.computable)}|O:{int(rec.n_obs)}|".encode("ascii"))
            h.update(b"R:" + cls._len_tok(rec.na_reason) if rec.na_reason is not None else b"R:N")
            h.update(cls._len_tok(rec.population))
            h.update(cls._len_tok(rec.unit))
            h.update(cls._len_tok(str(rec.direction)))
            h.update(cls._len_tok(rec.formula_ref))
            h.update(
                b"|T:" + _format_fp64_exact(rec.target_value).encode("ascii")
                if rec.target_value is not None
                else b"|T:N"
            )
            h.update(b";")

    @classmethod
    def _hash_inputs(
        cls,
        candidate: CandidateSeriesInput,
        ordered_rivals: Sequence[ExternalRivalSeriesInput],
        *,
        data_mode: DataMode,
        timestamps_ns: np.ndarray | None,
        trial_corr_matrix: np.ndarray | None,
        kronos_context_window_start_ts_ns: int | None = None,
    ) -> str:
        h = hashlib.sha256()
        h.update(cls._len_tok(SCHEMA_VERSION))
        h.update(f"|{int(data_mode)}|".encode("ascii"))
        h.update(cls._len_tok(candidate.candidate_id))
        h.update(b"|")
        h.update(cls._len_tok(candidate.family_id))
        h.update(f"|n={int(candidate.net_returns_2x.size)}|".encode("ascii"))
        h.update(cls._canon_f8_bytes(candidate.net_returns_2x))
        h.update(cls._canon_f8_bytes(candidate.crps_mix_by_session))
        if candidate.net_returns_3x is not None:
            h.update(b"|r3:1|")
            h.update(cls._canon_f8_bytes(candidate.net_returns_3x))
        else:
            h.update(b"|r3:0|")
        if candidate.neutralized_ic_by_session is not None:
            h.update(b"|ic:1|")
            h.update(cls._canon_f8_bytes(candidate.neutralized_ic_by_session))
        else:
            h.update(b"|ic:0|")
        if candidate.var05_cc_p is not None:
            h.update(f"|var05:1|{_format_fp64_exact(candidate.var05_cc_p)}".encode("ascii"))
        else:
            h.update(b"|var05:0|")
        if candidate.crash_max_drawdown is not None:
            h.update(f"|cmdd:1|{_format_fp64_exact(candidate.crash_max_drawdown)}".encode("ascii"))
        else:
            h.update(b"|cmdd:0|")
        if candidate.market_net_returns_2x is not None:
            h.update(f"|cmkt:1:{len(candidate.market_net_returns_2x)}|".encode("ascii"))
            for mk, marr in sorted(candidate.market_net_returns_2x.items()):
                h.update(cls._len_tok(mk))
                h.update(f":{int(marr.size)}|".encode("ascii"))
                h.update(cls._canon_f8_bytes(marr))
        else:
            h.update(b"|cmkt:0|")
        cls._update_b7_metrics_hash(h, candidate.b7_metrics)
        if timestamps_ns is not None:
            h.update(f"|ts:1:{int(timestamps_ns.size)}|".encode("ascii"))
            h.update(np.ascontiguousarray(timestamps_ns, dtype="<i8").tobytes())
        else:
            h.update(b"|ts:0|")
        if kronos_context_window_start_ts_ns is not None:
            h.update(f"|kctx:1:{int(kronos_context_window_start_ts_ns)}|".encode("ascii"))
        else:
            h.update(b"|kctx:0|")
        if trial_corr_matrix is not None:
            h.update(
                f"|tcorr:1:{int(trial_corr_matrix.shape[0])}x{int(trial_corr_matrix.shape[1])}|".encode(
                    "ascii"
                )
            )
            h.update(cls._canon_f8_bytes(trial_corr_matrix))
        else:
            h.update(b"|tcorr:0|")
        h.update(f"|nriv:{len(ordered_rivals)}|".encode("ascii"))
        for rv in ordered_rivals:
            h.update(cls._len_tok(rv.rival_id))
            h.update(b"|")
            h.update(cls._len_tok(rv.role))
            h.update(b"|")
            h.update(cls._canon_f8_bytes(rv.net_returns_2x))
            h.update(cls._canon_f8_bytes(rv.crps_mix_by_session))
            if rv.neutralized_ic_by_session is not None:
                h.update(b"|ric:1|")
                h.update(cls._canon_f8_bytes(rv.neutralized_ic_by_session))
            else:
                h.update(b"|ric:0|")
            if rv.crash_max_drawdown is not None:
                h.update(f"|rcmdd:1|{_format_fp64_exact(rv.crash_max_drawdown)}".encode("ascii"))
            else:
                h.update(b"|rcmdd:0|")
            if rv.market_net_returns_2x is not None:
                h.update(f"|rmkt:1:{len(rv.market_net_returns_2x)}|".encode("ascii"))
                for mk, marr in sorted(rv.market_net_returns_2x.items()):
                    h.update(cls._len_tok(mk))
                    h.update(f":{int(marr.size)}|".encode("ascii"))
                    h.update(cls._canon_f8_bytes(marr))
            else:
                h.update(b"|rmkt:0|")
            cls._update_b7_metrics_hash(h, rv.b7_metrics)
        return h.hexdigest()

    def evaluate(
        self,
        candidate: CandidateSeriesInput,
        rivals: Sequence[ExternalRivalSeriesInput] | Mapping[str, ExternalRivalSeriesInput],
        *,
        data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
        timestamps_ns: np.ndarray | Tensor | None = None,
        trial_corr_matrix: np.ndarray | None = None,
        kronos_context_window_start_ts_ns: int | None = None,
    ) -> ExternalSotaVictoryVerdict:
        """Compute full apples-to-apples head-to-head superiority verdict with SHA-256 seal."""
        if type(candidate) is not CandidateSeriesInput:
            raise TypeError(
                f"candidate must be exact CandidateSeriesInput, got {type(candidate).__name__}"
            )
        assert_strict_ieee_fp32_runtime()
        mode = coerce_data_mode(data_mode)
        cfg = self.config

        rival_map: dict[str, ExternalRivalSeriesInput] = {}
        if isinstance(rivals, Mapping):
            for k, v in rivals.items():
                if type(v) is not ExternalRivalSeriesInput:
                    raise TypeError(
                        f"rivals[{k!r}] must be exact ExternalRivalSeriesInput, "
                        f"got {type(v).__name__}"
                    )
                if type(k) is not str or k != v.rival_id:
                    raise ValueError(f"rivals map key {k!r} != rival.rival_id {v.rival_id!r}")
                rival_map[k] = v
        elif isinstance(rivals, Sequence) and not isinstance(rivals, (str, bytes)):
            for v in rivals:
                if type(v) is not ExternalRivalSeriesInput:
                    raise TypeError(
                        f"rivals element must be exact ExternalRivalSeriesInput, "
                        f"got {type(v).__name__}"
                    )
                if v.rival_id in rival_map:
                    raise ValueError(f"Duplicate rival_id {v.rival_id!r} in rivals")
                rival_map[v.rival_id] = v
        else:
            raise TypeError(f"rivals must be Sequence or Mapping, got {type(rivals).__name__}")

        if not rival_map:
            raise ValueError("rivals must be non-empty")

        n_obs = int(candidate.net_returns_2x.size)
        ts_arr: np.ndarray | None = None
        if timestamps_ns is not None:
            ts_arr = _validate_timestamps_ns(
                timestamps_ns, batch_size=1, time_len=n_obs, data_mode=mode
            ).reshape(-1)

        kctx_ts: int | None = None
        if kronos_context_window_start_ts_ns is not None:
            kctx_ts = _require_strict_int(
                kronos_context_window_start_ts_ns,
                "kronos_context_window_start_ts_ns",
                min_value=EARLIEST_VALID_TS_NS,
                max_value=_MAX_VALID_TS_NS_EXCLUSIVE - 1,
            )

        # Enforce Kronos quarantine fail-closed (exact guard class + hardcoded floor + strict ctx)!
        kronos_receipt: KronosQuarantineReceipt | None = None
        if QUARANTINED_KRONOS_RIVAL_ID in rival_map:
            if type(self._kronos_guard) is not KronosQuarantineGuard:
                raise TypeError(
                    "INVALID_KRONOS_GUARD: _kronos_guard must be exact KronosQuarantineGuard, "
                    f"got {type(self._kronos_guard).__name__}"
                )
            if (
                self._kronos_guard.require_clean_context_window
                != cfg.require_clean_kronos_context_window
            ):
                raise ValueError(
                    "KRONOS_GUARD_CONFIG_MISMATCH: _kronos_guard.require_clean_context_window "
                    "must match config.require_clean_kronos_context_window."
                )
            if mode == DataMode.MODE_A_PRE2024:
                raise PretrainContaminationError(
                    "KRONOS_MODE_A_FORBIDDEN: EXT-KRONOS cannot participate in Mode A victory gate."
                )
            if ts_arr is None:
                raise PretrainContaminationError(
                    "KRONOS_TIMESTAMPS_REQUIRED: evaluating EXT-KRONOS requires explicit "
                    "timestamps_ns proving min_decision_ts_ns >= 2024-07-01T00:00:00Z."
                )
            hard_floor = max(KRONOS_EARLIEST_CLEAN_TS_NS, _HARD_KRONOS_EARLIEST_CLEAN_TS_NS)
            if int(np.min(ts_arr)) < hard_floor:
                raise PretrainContaminationError(
                    f"KRONOS_PRETRAIN_CONTAMINATION: min(timestamps_ns)={int(np.min(ts_arr))} "
                    f"({_utc_ns_to_iso(int(np.min(ts_arr)))}) < {hard_floor} "
                    f"(2024-07-01T00:00:00Z)."
                )
            kronos_receipt = self._kronos_guard.check_timestamps(
                ts_arr,
                data_mode=mode,
                context_window_start_ts_ns=kctx_ts,
            )

        if cfg.require_all_six_rivals:
            missing = [rid for rid in CANONICAL_EXTERNAL_RIVAL_IDS if rid not in rival_map]
            if missing:
                raise ValueError(
                    f"MISSING_EXTERNAL_RIVALS: victory gate requires ALL 6 canonical Mode-A "
                    f"rivals {CANONICAL_EXTERNAL_RIVAL_IDS}; missing {missing}"
                )

        ordered_ids = tuple(
            [rid for rid in CANONICAL_EXTERNAL_RIVAL_IDS if rid in rival_map]
            + ([QUARANTINED_KRONOS_RIVAL_ID] if QUARANTINED_KRONOS_RIVAL_ID in rival_map else [])
        )
        ordered_rivals = [rival_map[rid] for rid in ordered_ids]
        for rv in ordered_rivals:
            if rv.net_returns_2x.shape != (n_obs,):
                raise ValueError(
                    f"{rv.rival_id}.net_returns_2x length {rv.net_returns_2x.size} != "
                    f"candidate length {n_obs}"
                )

        # Effective trials K_eff: strictly full unshrunk K_total=51 unless caller supplies a
        # valid full (K_total x K_total) symmetric PSD unit-diagonal correlation matrix!
        corr_a: np.ndarray | None = None
        if trial_corr_matrix is not None:
            corr_a = _validate_ieee_float_ndarray(
                trial_corr_matrix, "trial_corr_matrix", ndim=2, require_finite=True
            )
            if corr_a.shape != (cfg.k_total, cfg.k_total):
                raise ValueError(
                    f"trial_corr_matrix must have full shape ({cfg.k_total}, {cfg.k_total}) "
                    f"to prevent post-hoc K shrinkage; got {corr_a.shape}"
                )
            with np.errstate(over="ignore", invalid="ignore"):
                asym = float(np.max(np.abs(corr_a - corr_a.T)))
                diag_err = float(np.max(np.abs(np.diag(corr_a) - 1.0)))
                max_entry = float(np.max(np.abs(corr_a)))
            if not math.isfinite(asym) or asym > 1e-10:
                raise ValueError(
                    "INVALID_TRIAL_CORR_MATRIX: matrix must be symmetric "
                    f"(max |C - C.T|={asym:.3e})"
                )
            if not math.isfinite(diag_err) or diag_err > 1e-10:
                raise ValueError(
                    f"INVALID_TRIAL_CORR_MATRIX: diagonal entries must equal 1.0 "
                    f"(max |diag(C) - 1|={diag_err:.3e})"
                )
            if not math.isfinite(max_entry) or max_entry > 1.0 + 1e-12:
                raise ValueError(
                    f"INVALID_TRIAL_CORR_MATRIX: entries must lie in [-1, 1] "
                    f"(max |C|={max_entry:.3e})"
                )
            sym_corr = 0.5 * (corr_a + corr_a.T)
            min_eig = float(np.min(np.linalg.eigvalsh(sym_corr)))
            if not math.isfinite(min_eig) or min_eig < -1e-9:
                raise ValueError(
                    f"INVALID_TRIAL_CORR_MATRIX: matrix is not positive semidefinite "
                    f"(min_eig={min_eig:.3e})"
                )
            raw_k_eff = float(effective_trials_from_correlation(sym_corr))
            if not math.isfinite(raw_k_eff) or raw_k_eff < 1.0:
                raise ValueError(
                    f"INVALID_TRIAL_CORR_MATRIX: non-finite or <1 effective_trials={raw_k_eff!r}"
                )
            k_eff = min(raw_k_eff, float(cfg.k_total))
        else:
            k_eff = float(cfg.k_total)

        r_cand = candidate.net_returns_2x
        c_cand = candidate.crps_mix_by_session
        cand_sr_2x, cand_degen, _ = _annualized_sharpe_with_sign_fp64(r_cand, cfg.periods_per_year)
        cand_crps_mean = _safe_mean_fp64(c_cand)

        failure_reasons: list[str] = []
        if cand_degen:
            cand_sr_lo: float | None = None
            dsr_gumbel = 0.0
            dsr_blp = 0.0
            failure_reasons.append("CANDIDATE_DEGENERATE_ZERO_VARIANCE_RETURNS")
        else:
            r_cand_safe = _prescale_if_extreme_fp64(r_cand)
            lo_res = lo_2002_sharpe(r_cand_safe, q=int(round(cfg.periods_per_year)))
            # CARBON-XSEAM-P0-2: Use Bartlett-kernel Newey-West HAC sharpe_lo_hac as primary
            # autocorrelation-adjusted Sharpe (matching TournamentRung123Runner; prevents
            # 2.03x median / 3.54x realized small-sample inflation of untruncated sharpe_lo).
            cand_sr_lo = (
                float(lo_res.sharpe_lo_hac) if math.isfinite(float(lo_res.sharpe_lo_hac)) else None
            )
            sr_pp = float(lo_res.sr_per_period)
            r_unit, _ = _dyadic_prescale_fp64(r_cand)
            skew_v = float(stats.skew(r_unit, bias=False))
            kurt_v = float(stats.kurtosis(r_unit, fisher=False, bias=False))
            if not (math.isfinite(sr_pp) and math.isfinite(skew_v) and math.isfinite(kurt_v)):
                dsr_gumbel = 0.0
                dsr_blp = 0.0
                failure_reasons.append("CANDIDATE_NONFINITE_HIGHER_MOMENTS")
            else:
                try:
                    dsr_res = dsr_ls(
                        sr_pp,
                        cfg.k_total,
                        n_obs=n_obs,
                        skew=skew_v,
                        kurtosis=kurt_v,
                        effective_trials=k_eff,
                        family="gumbel",
                    )
                    dsr_gumbel = float(dsr_res.dsr_ls)
                    dsr_blp = float(dsr_res.dsr_blp_classic)
                except ValueError:
                    dsr_gumbel = 0.0
                    dsr_blp = 0.0
                    failure_reasons.append("CANDIDATE_INVALID_SHARPE_VARIANCE_NUMERATOR")

        ret_mat = np.column_stack([r_cand, *[rv.net_returns_2x for rv in ordered_rivals]])
        crps_mat = np.column_stack([c_cand, *[rv.crps_mix_by_session for rv in ordered_rivals]])
        ret_mat_boot = np.column_stack(
            [_prescale_if_extreme_fp64(ret_mat[:, c]) for c in range(ret_mat.shape[1])]
        )

        boot_dsr_res = dsr_dependent_bootstrap(
            ret_mat_boot,
            block_length=cfg.bootstrap_block_length,
            n_bootstrap=cfg.n_bootstrap,
            seed=cfg.seed,
            studentized=False,
        )
        dsr_boot = float(boot_dsr_res.dsr_boot)
        dsr_boot_best_cand = int(boot_dsr_res.best_model_idx) == 0 and not cand_degen

        # Exact embargoed CSCV PBO over [candidate, EXT-1..EXT-6]
        pbo_res = compute_embargoed_cscv_pbo_fp64(
            ret_mat,
            n_blocks=cfg.cscv_n_blocks,
            embargo_sessions=cfg.cscv_embargo_sessions,
            min_block_sessions=cfg.cscv_min_block_sessions,
            candidate_col=0,
        )

        # Overflow-safe differential matrices (positive = candidate strictly beats rival j!)
        d_ret_cols: list[np.ndarray] = []
        d_ret_halved: list[bool] = []
        d_crps_cols: list[np.ndarray] = []
        d_crps_halved: list[bool] = []
        for rv in ordered_rivals:
            dr_col, dr_h = _safe_diff_fp64(r_cand, rv.net_returns_2x)
            dc_col, dc_h = _safe_diff_fp64(rv.crps_mix_by_session, c_cand)
            d_ret_cols.append(dr_col)
            d_ret_halved.append(dr_h)
            d_crps_cols.append(dc_col)
            d_crps_halved.append(dc_h)

        d_ret_stat = np.column_stack([_prescale_if_extreme_fp64(col) for col in d_ret_cols])
        d_crps_stat = np.column_stack([_prescale_if_extreme_fp64(col) for col in d_crps_cols])

        # Individual Hansen SPA against EACH external rival j (uniform dominance over 6/6!)
        spa_ret_pc: list[float] = []
        spa_ret_pu: list[float] = []
        spa_crps_pc: list[float] = []
        spa_crps_pu: list[float] = []
        for j in range(len(ordered_rivals)):
            sr_spa = hansen_spa_test(
                d_ret_stat[:, [j]],
                block_length=cfg.bootstrap_block_length,
                n_bootstrap=cfg.n_bootstrap,
                seed=cfg.seed + 100 + j,
                studentized=True,
            )
            sc_spa = hansen_spa_test(
                d_crps_stat[:, [j]],
                block_length=cfg.bootstrap_block_length,
                n_bootstrap=cfg.n_bootstrap,
                seed=cfg.seed + 200 + j,
                studentized=True,
            )
            spa_ret_pc.append(float(sr_spa.p_consistent))
            spa_ret_pu.append(float(sr_spa.p_upper))
            spa_crps_pc.append(float(sc_spa.p_consistent))
            spa_crps_pu.append(float(sc_spa.p_upper))

        # Joint FWER-controlling Romano-Wolf StepM across ALL 6 rivals simultaneously!
        rw_ret = romano_wolf_stepm(
            d_ret_stat,
            alpha=cfg.max_rw_pvalue,
            block_length=cfg.bootstrap_block_length,
            n_bootstrap=cfg.n_bootstrap,
            seed=cfg.seed + 300,
            studentized=True,
        )
        rw_crps = romano_wolf_stepm(
            d_crps_stat,
            alpha=cfg.max_rw_pvalue,
            block_length=cfg.bootstrap_block_length,
            n_bootstrap=cfg.n_bootstrap,
            seed=cfg.seed + 400,
            studentized=True,
        )

        # Hansen-Lunde-Nason MCS_95% on BOTH CRPS_mix losses and negative 2x returns.
        # Default method="R" (pairwise range statistic T_R, HLN 2011 Eq. 6) avoids the 1/(K+1)
        # group-mean dilution of method="max" when 1 winner faces 6 similar-tier losers!
        mcs_crps_inc, mcs_crps_p = _run_scale_safe_mcs_fp64(
            crps_mat,
            alpha=cfg.mcs_alpha,
            method=cfg.mcs_method,
            block_length=cfg.bootstrap_block_length,
            replicates=cfg.mcs_replicates,
            seed=cfg.seed + 500,
        )
        mcs_ret_inc, mcs_ret_p = _run_scale_safe_mcs_fp64(
            -ret_mat,
            alpha=cfg.mcs_alpha,
            method=cfg.mcs_method,
            block_length=cfg.bootstrap_block_length,
            replicates=cfg.mcs_replicates,
            seed=cfg.seed + 600,
        )

        cand_in_mcs_crps = 0 in mcs_crps_inc
        cand_in_mcs_ret = 0 in mcs_ret_inc
        ext_surv_crps = tuple(
            ordered_ids[j] for j in range(len(ordered_rivals)) if (j + 1) in mcs_crps_inc
        )
        ext_surv_ret = tuple(
            ordered_ids[j] for j in range(len(ordered_rivals)) if (j + 1) in mcs_ret_inc
        )

        ext_sr_2x_list: list[float] = []
        ext_crps_list: list[float] = []
        has_const_pos_rival = False
        pairwise: dict[str, RivalPairwiseComparison] = {}
        for j, rv in enumerate(ordered_rivals):
            rv_sr, _, rv_const_pos = _annualized_sharpe_with_sign_fp64(
                rv.net_returns_2x, cfg.periods_per_year
            )
            if rv_const_pos:
                has_const_pos_rival = True
                failure_reasons.append(f"RIVAL_ZERO_VOL_POSITIVE_RETURN:{rv.rival_id}")
            rv_crps = _safe_mean_fp64(rv.crps_mix_by_session)
            ext_sr_2x_list.append(rv_sr)
            ext_crps_list.append(rv_crps)
            if rv_crps > 0.0 and math.isfinite(rv_crps):
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    ratio_j = cand_crps_mean / rv_crps
                    raw_skill_j = 1.0 - ratio_j
                skill_j = float(raw_skill_j) if math.isfinite(raw_skill_j) else -1e9
            else:
                skill_j = -1e9
            dm_pair = _prescale_if_extreme_fp64(np.column_stack([c_cand, rv.crps_mix_by_session]))
            dm_row = diebold_mariano(dm_pair[:, 0], dm_pair[:, 1], horizon=1)
            dm_p = float(dm_row["pvalue"]) if "pvalue" in dm_row else None
            with np.errstate(over="ignore", invalid="ignore"):
                dsr_j = cand_sr_2x - rv_sr
            pairwise[rv.rival_id] = RivalPairwiseComparison(
                rival_id=rv.rival_id,
                rival_sharpe_2x=rv_sr,
                rival_crps_mean=rv_crps,
                delta_sharpe_2x=float(dsr_j),
                crps_skill=skill_j,
                mean_ret_diff=_safe_mean_diff_fp64(d_ret_cols[j], halved=d_ret_halved[j]),
                mean_crps_reduction=_safe_mean_diff_fp64(d_crps_cols[j], halved=d_crps_halved[j]),
                spa_ret_p_consistent=spa_ret_pc[j],
                spa_ret_p_upper=spa_ret_pu[j],
                spa_crps_p_consistent=spa_crps_pc[j],
                spa_crps_p_upper=spa_crps_pu[j],
                rw_ret_p_adj=float(rw_ret.adjusted_p_values[j]),
                rw_crps_p_adj=float(rw_crps.adjusted_p_values[j]),
                dm_crps_pvalue=dm_p,
                mcs_crps_pvalue=float(mcs_crps_p[j + 1]),
                mcs_crps_included=(j + 1) in mcs_crps_inc,
                mcs_ret_pvalue=float(mcs_ret_p[j + 1]),
                mcs_ret_included=(j + 1) in mcs_ret_inc,
            )

        best_ext_sr_2x = float(np.max(np.asarray(ext_sr_2x_list, dtype=np.float64)))
        with np.errstate(over="ignore", invalid="ignore"):
            raw_delta_sr = cand_sr_2x - best_ext_sr_2x
        delta_sr_2x = float(raw_delta_sr) if math.isfinite(raw_delta_sr) else -_FP64_MAX
        best_ext_crps = float(np.min(np.asarray(ext_crps_list, dtype=np.float64)))
        if best_ext_crps > 0.0 and math.isfinite(best_ext_crps):
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                ratio = cand_crps_mean / best_ext_crps
                raw_skill = 1.0 - ratio
            if math.isfinite(ratio) and math.isfinite(raw_skill):
                crps_skill = float(raw_skill)
            else:
                crps_skill = -1.0
                failure_reasons.append("CRPS_SKILL_RATIO_OVERFLOW")
        else:
            crps_skill = -1.0
            failure_reasons.append("NONPOSITIVE_BEST_EXTERNAL_CRPS")

        max_spa_ret_p = float(np.max(np.asarray(spa_ret_pc, dtype=np.float64)))
        max_spa_crps_p = float(np.max(np.asarray(spa_crps_pc, dtype=np.float64)))
        max_rw_ret_p = float(np.max(np.asarray(rw_ret.adjusted_p_values, dtype=np.float64)))
        max_rw_crps_p = float(np.max(np.asarray(rw_crps.adjusted_p_values, dtype=np.float64)))
        all_mean_ret_pos = all(pairwise[rid].mean_ret_diff > 0.0 for rid in ordered_ids)
        all_mean_crps_pos = all(pairwise[rid].mean_crps_reduction > 0.0 for rid in ordered_ids)

        gate_results: dict[str, bool] = {
            "dsr_k51": (
                (not cand_degen)
                and math.isfinite(dsr_gumbel)
                and math.isfinite(dsr_blp)
                and dsr_gumbel >= cfg.min_dsr
                and dsr_blp >= cfg.min_dsr
                and dsr_boot_best_cand
                and dsr_boot >= cfg.min_dsr
            ),
            "cscv_pbo": (
                math.isfinite(pbo_res.pbo)
                and pbo_res.pbo < cfg.max_pbo
                and pbo_res.candidate_oos_median_rank_norm > 0.5
            ),
            "spa_ret_all_rivals": (
                all_mean_ret_pos
                and math.isfinite(max_spa_ret_p)
                and max_spa_ret_p < cfg.max_spa_pvalue
            ),
            "spa_crps_all_rivals": (
                all_mean_crps_pos
                and math.isfinite(max_spa_crps_p)
                and max_spa_crps_p < cfg.max_spa_pvalue
            ),
            "rw_stepm_ret_all_rivals": (
                all_mean_ret_pos
                and math.isfinite(max_rw_ret_p)
                and max_rw_ret_p < cfg.max_rw_pvalue
            ),
            "rw_stepm_crps_all_rivals": (
                all_mean_crps_pos
                and math.isfinite(max_rw_crps_p)
                and max_rw_crps_p < cfg.max_rw_pvalue
            ),
            "mcs_95_crps_zero_external": (
                cand_in_mcs_crps and len(ext_surv_crps) <= cfg.max_external_in_mcs
            ),
            "mcs_95_ret_zero_external": (
                cand_in_mcs_ret and len(ext_surv_ret) <= cfg.max_external_in_mcs
            ),
            "delta_sharpe_2x": (
                (not cand_degen)
                and (not has_const_pos_rival)
                and math.isfinite(raw_delta_sr)
                and delta_sr_2x >= cfg.min_delta_sharpe_2x
            ),
            "crps_skill": (
                best_ext_crps > 0.0
                and "CRPS_SKILL_RATIO_OVERFLOW" not in failure_reasons
                and math.isfinite(crps_skill)
                and crps_skill >= cfg.min_crps_skill
            ),
        }

        # Optional extended blueprint §3.2 gates (enforced symmetrically & fail-closed!)
        cand_sr_3x: float | None = None
        if candidate.net_returns_3x is not None:
            sr3, sr3_deg = _annualized_sharpe_fp64(candidate.net_returns_3x, cfg.periods_per_year)
            cand_sr_3x = sr3
            gate_results["sharpe_3x"] = (
                (not sr3_deg) and math.isfinite(sr3) and (sr3 > cfg.min_sharpe_3x)
            )

        delta_ic: float | None = None
        any_ic = candidate.neutralized_ic_by_session is not None or any(
            rv.neutralized_ic_by_session is not None for rv in ordered_rivals
        )
        if any_ic:
            if candidate.neutralized_ic_by_session is None or any(
                rv.neutralized_ic_by_session is None for rv in ordered_rivals
            ):
                gate_results["delta_neutralized_ic"] = False
                failure_reasons.append("INCOMPLETE_NEUTRALIZED_IC_SERIES")
            else:
                cand_ic_m = _safe_mean_fp64(candidate.neutralized_ic_by_session)
                best_ext_ic = float(
                    np.max(
                        np.asarray(
                            [
                                _safe_mean_fp64(rv.neutralized_ic_by_session)
                                for rv in ordered_rivals
                                if rv.neutralized_ic_by_session is not None
                            ],
                            dtype=np.float64,
                        )
                    )
                )
                delta_ic = cand_ic_m - best_ext_ic
                gate_results["delta_neutralized_ic"] = (
                    math.isfinite(delta_ic) and delta_ic >= cfg.min_delta_neutralized_ic
                )

        if candidate.var05_cc_p is not None:
            gate_results["var05_cc_p"] = candidate.var05_cc_p >= cfg.min_var05_cc_p

        red_ext1: float | None = None
        red_ext3: float | None = None
        any_cmdd = candidate.crash_max_drawdown is not None or any(
            rv.crash_max_drawdown is not None for rv in ordered_rivals
        )
        if any_cmdd:
            if candidate.crash_max_drawdown is None or any(
                rv.crash_max_drawdown is None for rv in ordered_rivals
            ):
                gate_results["crash_mdd_reduction"] = False
                failure_reasons.append("INCOMPLETE_CRASH_MAX_DRAWDOWN")
            else:
                rv1 = rival_map.get("EXT-1")
                rv3 = rival_map.get("EXT-3")
                if (
                    rv1 is None
                    or rv3 is None
                    or rv1.crash_max_drawdown is None
                    or rv3.crash_max_drawdown is None
                ):
                    gate_results["crash_mdd_reduction"] = False
                    failure_reasons.append("MISSING_EXT1_OR_EXT3_CRASH_MAX_DRAWDOWN")
                else:
                    mdd_overflow = False
                    if rv1.crash_max_drawdown > 0.0:
                        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                            raw_r1 = (
                                rv1.crash_max_drawdown - candidate.crash_max_drawdown
                            ) / rv1.crash_max_drawdown
                        if math.isfinite(raw_r1):
                            red_ext1 = float(raw_r1)
                        else:
                            red_ext1 = -1.0
                            mdd_overflow = True
                    else:
                        red_ext1 = -1.0 if candidate.crash_max_drawdown > 0.0 else 0.0
                    if rv3.crash_max_drawdown > 0.0:
                        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                            raw_r3 = (
                                rv3.crash_max_drawdown - candidate.crash_max_drawdown
                            ) / rv3.crash_max_drawdown
                        if math.isfinite(raw_r3):
                            red_ext3 = float(raw_r3)
                        else:
                            red_ext3 = -1.0
                            mdd_overflow = True
                    else:
                        red_ext3 = -1.0 if candidate.crash_max_drawdown > 0.0 else 0.0
                    if mdd_overflow:
                        failure_reasons.append("CRASH_MDD_RATIO_OVERFLOW")
                    gate_results["crash_mdd_reduction"] = (
                        (not mdd_overflow)
                        and math.isfinite(red_ext1)
                        and math.isfinite(red_ext3)
                        and red_ext1 >= cfg.min_crash_mdd_reduction
                        and red_ext3 >= cfg.min_crash_mdd_reduction
                    )

        per_mkt_delta: dict[str, float] = {}
        any_mkt = candidate.market_net_returns_2x is not None or any(
            rv.market_net_returns_2x is not None for rv in ordered_rivals
        )
        if any_mkt:
            mkt_key_set: set[str] = set()
            if candidate.market_net_returns_2x is not None:
                mkt_key_set.update(candidate.market_net_returns_2x.keys())
            for rv in ordered_rivals:
                if rv.market_net_returns_2x is not None:
                    mkt_key_set.update(rv.market_net_returns_2x.keys())
            mkt_ok = True
            for mk in sorted(mkt_key_set):
                if (
                    candidate.market_net_returns_2x is None
                    or mk not in candidate.market_net_returns_2x
                ):
                    mkt_ok = False
                    failure_reasons.append(f"MISSING_MARKET_RETURNS_CANDIDATE_{mk}")
                    continue
                cand_mr = candidate.market_net_returns_2x[mk]
                c_msr, c_mdeg, _ = _annualized_sharpe_with_sign_fp64(cand_mr, cfg.periods_per_year)
                ext_msrs: list[float] = []
                mk_const_pos = False
                mk_complete = True
                for rv in ordered_rivals:
                    if rv.market_net_returns_2x is None or mk not in rv.market_net_returns_2x:
                        mkt_ok = False
                        mk_complete = False
                        failure_reasons.append(f"MISSING_MARKET_RETURNS_{rv.rival_id}_{mk}")
                        continue
                    rv_mr = rv.market_net_returns_2x[mk]
                    if rv_mr.shape != cand_mr.shape:
                        mkt_ok = False
                        mk_complete = False
                        failure_reasons.append(f"MARKET_RETURNS_LENGTH_MISMATCH_{rv.rival_id}_{mk}")
                        continue
                    e_msr, _, e_const_pos = _annualized_sharpe_with_sign_fp64(
                        rv_mr, cfg.periods_per_year
                    )
                    if e_const_pos:
                        mkt_ok = False
                        mk_const_pos = True
                        failure_reasons.append(
                            f"RIVAL_ZERO_VOL_POSITIVE_MARKET_RETURN:{rv.rival_id}:{mk}"
                        )
                    ext_msrs.append(e_msr)
                if mk_complete and len(ext_msrs) == len(ordered_rivals):
                    best_e_msr = float(np.max(np.asarray(ext_msrs, dtype=np.float64)))
                    with np.errstate(over="ignore", invalid="ignore"):
                        raw_dm = c_msr - best_e_msr
                    dm = float(raw_dm) if math.isfinite(raw_dm) else -_FP64_MAX
                    per_mkt_delta[mk] = dm
                    if c_mdeg or mk_const_pos or not math.isfinite(raw_dm) or not (dm > 0.0):
                        mkt_ok = False
            gate_results["per_market_fm8_universality"] = mkt_ok

        for g_name, g_pass in gate_results.items():
            if not g_pass:
                reason = f"GATE_FAILED:{g_name.upper()}"
                if reason not in failure_reasons:
                    failure_reasons.append(reason)

        passed = all(gate_results.values()) and len(failure_reasons) == 0
        inputs_sha = self._hash_inputs(
            candidate,
            ordered_rivals,
            data_mode=mode,
            timestamps_ns=ts_arr,
            trial_corr_matrix=corr_a,
            kronos_context_window_start_ts_ns=kctx_ts,
        )
        verdict_payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "candidate_id": candidate.candidate_id,
            "family_id": candidate.family_id,
            "data_mode": int(mode),
            "n_sessions": n_obs,
            "k_total": cfg.k_total,
            "effective_trials": _format_fp64_exact(k_eff),
            "rival_ids": list(ordered_ids),
            "passed": passed,
            "gate_results": {k: bool(v) for k, v in sorted(gate_results.items())},
            "failure_reasons": list(failure_reasons),
            "candidate_sharpe_2x": _format_fp64_exact(cand_sr_2x),
            "candidate_sharpe_lo_2x": (
                None if cand_sr_lo is None else _format_fp64_exact(cand_sr_lo)
            ),
            "best_external_sharpe_2x": _format_fp64_exact(best_ext_sr_2x),
            "delta_sharpe_2x": _format_fp64_exact(delta_sr_2x),
            "candidate_crps_mean": _format_fp64_exact(cand_crps_mean),
            "best_external_crps_mean": _format_fp64_exact(best_ext_crps),
            "crps_skill": _format_fp64_exact(crps_skill),
            "dsr_ls_gumbel": _format_fp64_exact(dsr_gumbel),
            "dsr_blp_classic": _format_fp64_exact(dsr_blp),
            "dsr_boot": _format_fp64_exact(dsr_boot),
            "dsr_boot_best_is_candidate": dsr_boot_best_cand,
            "pbo": _format_fp64_exact(pbo_res.pbo),
            "pbo_n_splits": pbo_res.n_splits,
            "max_spa_ret_p": _format_fp64_exact(max_spa_ret_p),
            "max_spa_crps_p": _format_fp64_exact(max_spa_crps_p),
            "max_rw_ret_p_adj": _format_fp64_exact(max_rw_ret_p),
            "max_rw_crps_p_adj": _format_fp64_exact(max_rw_crps_p),
            "candidate_in_mcs_crps": cand_in_mcs_crps,
            "candidate_in_mcs_ret": cand_in_mcs_ret,
            "external_survivors_mcs_crps": list(ext_surv_crps),
            "external_survivors_mcs_ret": list(ext_surv_ret),
            "candidate_sharpe_3x": (None if cand_sr_3x is None else _format_fp64_exact(cand_sr_3x)),
            "delta_neutralized_ic": (None if delta_ic is None else _format_fp64_exact(delta_ic)),
            "var05_cc_p": (
                None if candidate.var05_cc_p is None else _format_fp64_exact(candidate.var05_cc_p)
            ),
            "crash_mdd_reduction_vs_ext1": (
                None if red_ext1 is None else _format_fp64_exact(red_ext1)
            ),
            "crash_mdd_reduction_vs_ext3": (
                None if red_ext3 is None else _format_fp64_exact(red_ext3)
            ),
            "per_market_delta_sharpe_2x": {
                mk: _format_fp64_exact(mv) for mk, mv in sorted(per_mkt_delta.items())
            },
            "inputs_sha256": inputs_sha,
            "config": {
                "k_total": cfg.k_total,
                "min_dsr": _format_fp64_exact(cfg.min_dsr),
                "max_pbo": _format_fp64_exact(cfg.max_pbo),
                "max_spa_pvalue": _format_fp64_exact(cfg.max_spa_pvalue),
                "max_rw_pvalue": _format_fp64_exact(cfg.max_rw_pvalue),
                "mcs_alpha": _format_fp64_exact(cfg.mcs_alpha),
                "mcs_method": cfg.mcs_method,
                "max_external_in_mcs": cfg.max_external_in_mcs,
                "min_delta_sharpe_2x": _format_fp64_exact(cfg.min_delta_sharpe_2x),
                "min_crps_skill": _format_fp64_exact(cfg.min_crps_skill),
                "min_delta_neutralized_ic": _format_fp64_exact(cfg.min_delta_neutralized_ic),
                "min_sharpe_3x": _format_fp64_exact(cfg.min_sharpe_3x),
                "min_var05_cc_p": _format_fp64_exact(cfg.min_var05_cc_p),
                "min_crash_mdd_reduction": _format_fp64_exact(cfg.min_crash_mdd_reduction),
                "periods_per_year": _format_fp64_exact(cfg.periods_per_year),
                "bootstrap_block_length": _format_fp64_exact(cfg.bootstrap_block_length),
                "n_bootstrap": cfg.n_bootstrap,
                "mcs_replicates": cfg.mcs_replicates,
                "cscv_n_blocks": cfg.cscv_n_blocks,
                "cscv_embargo_sessions": cfg.cscv_embargo_sessions,
                "cscv_min_block_sessions": cfg.cscv_min_block_sessions,
                "seed": cfg.seed,
                "require_all_six_rivals": cfg.require_all_six_rivals,
                "require_clean_kronos_context_window": cfg.require_clean_kronos_context_window,
            },
            "kronos_quarantine_receipt_sha256": (
                None if kronos_receipt is None else kronos_receipt.sha256_digest
            ),
            "kronos_context_overlaps_pretrain": (
                None if kronos_receipt is None else kronos_receipt.context_overlaps_pretrain
            ),
        }
        verdict_sha = _canonical_json_sha256(verdict_payload)

        return ExternalSotaVictoryVerdict(
            schema_version=SCHEMA_VERSION,
            candidate_id=candidate.candidate_id,
            family_id=candidate.family_id,
            data_mode=mode,
            n_sessions=n_obs,
            k_total=cfg.k_total,
            effective_trials=k_eff,
            rival_ids=ordered_ids,
            passed=passed,
            gate_results=MappingProxyType(gate_results),
            failure_reasons=tuple(failure_reasons),
            candidate_sharpe_2x=cand_sr_2x,
            candidate_sharpe_lo_2x=cand_sr_lo,
            best_external_sharpe_2x=best_ext_sr_2x,
            delta_sharpe_2x=delta_sr_2x,
            candidate_crps_mean=cand_crps_mean,
            best_external_crps_mean=best_ext_crps,
            crps_skill=crps_skill,
            dsr_ls_gumbel=dsr_gumbel,
            dsr_blp_classic=dsr_blp,
            dsr_boot=dsr_boot,
            dsr_boot_best_is_candidate=dsr_boot_best_cand,
            pbo_result=pbo_res,
            max_spa_ret_p=max_spa_ret_p,
            max_spa_crps_p=max_spa_crps_p,
            max_rw_ret_p_adj=max_rw_ret_p,
            max_rw_crps_p_adj=max_rw_crps_p,
            candidate_in_mcs_crps=cand_in_mcs_crps,
            candidate_in_mcs_ret=cand_in_mcs_ret,
            external_survivors_mcs_crps=ext_surv_crps,
            external_survivors_mcs_ret=ext_surv_ret,
            pairwise=MappingProxyType(pairwise),
            candidate_sharpe_3x=cand_sr_3x,
            delta_neutralized_ic=delta_ic,
            var05_cc_p=candidate.var05_cc_p,
            crash_mdd_reduction_vs_ext1=red_ext1,
            crash_mdd_reduction_vs_ext3=red_ext3,
            per_market_delta_sharpe_2x=MappingProxyType(per_mkt_delta),
            inputs_sha256=inputs_sha,
            verdict_sha256=verdict_sha,
            kronos_quarantine_receipt=kronos_receipt,
        )
