"""V15 Tier B Part 6: Deep Intra-Architecture Coupling Inside the 5 Canonical Families (`F1`–`F5`).

Provides the standalone Phase 1 opt-in internal coupling engine (``V15IntraFamilyCoupling``),
its six callable intra-block hook entry points, and the immutable 5-family hook registry
(``V15FamilyHookRegistry``) implementing every V15 Five-Walls innovation (Unified 2-Dataset
``e_law``/UTC/FM-8, Mejora A GBDT leaf/tabular residual, Mejora B ``MarketPhysicsJEPA`` latent
physics conditioning + 4-head auxiliary state, Mejora C direct intra-forward
``RegimeShiftKillSwitch`` TTT braking + MIRAS-Yaad clipping + ``OrthogonalRegimeMoERouter``,
Mejora D ``DynamicEconomicGraphV15`` + ``CausalNarrativeMicrostructureFuser`` intra-attention
coupling, and Mejoras E/F + rescued V12.7 DFL + SOTA 19Q Spectral-Kelly/Proximal-KKT decision
backpropagation) strictly scoped to our **5 canonical families ONLY** (``F1``, ``F2``, ``F3``,
``F4``, ``F5``) and their internal variations — with ZERO 6th family and ZERO replacement of
existing V14/V15 code. Surgical opt-in wiring of these entry points into the real
``src/mars_titan/models/*`` forward passes is Phase 2 (gated on ``[b6-models-unlock]``).

Architectural & Astra-Max Hard Invariants:
1. **Strictly 5 Canonical Families Only (``F1``–``F5``):** ``V15FamilyHookRegistry`` enforces an
   immutable closed set ``("F1", "F2", "F3", "F4", "F5")``. All rescued V12.x / 3MEM / OMNI
   mechanisms are absorbed directly inside ``F1``–``F5``; any attempt to register or resolve a
   6th family fails closed with ``ValueError`` / ``PermissionError``.
2. **Bit-Identical Pass-Through (``v15_coupling=None`` or ``enabled=False => 0.000e+00``):**
   Disabling the engine or any hook returns original inputs unmodified with literal
   ``0.000e+00`` forward/backward drift, zero global RNG mutation, and zero state mutation.
3. **Single-Zero ``W_out = 0`` Residual Bridges (Never Double-Zero FM-5):** Every learnable
   residual hook initializes ONLY its final bias-free output projection to exact ``0.0``
   (Bachlechner et al., ReZero, ``arXiv:2003.04887``), yielding exact ``0.000e+00`` step-0
   perturbation, live non-zero step-0 ``dL/dW_out``, and live finite step-1 upstream gradients.
4. **Hard ``FM-8`` Partition Isolation (``code = market_id * 16 + instrument_type``):**
   Every per-token hook, historical MoE load bias, load-balance loss, cross-asset mask,
   factor neutralization, and KKT portfolio projection is strictly isolated per partition,
   guaranteeing literal ``0.000e+00`` cross-market forward and gradient bleed.
5. **Strict Causality, ``[ERA_ABSENT]=-1`` Honesty, & ``MODE_A_PRE2024`` Seal:**
   Validates signed ``int64`` timestamps (rejecting ``bool``, foreign ``Enum``, ``INT64_MIN``,
   ``uint64`` wraparound, pre-1926, and Mode A ``>= 2024-01-01T00:00:00Z`` via
   ``SealViolationError``). Masked ``ERA_ABSENT=-1`` and blocked ``causal_mask=False`` inputs
   yield exact ``0.000e+00`` forward delta and ``0.000e+00`` gradient even under sentinel ``NaN``.
6. **Pure IEEE FP32/FP64 & ``C^inf`` FP64-Gradcheckable Math:** Zero AMP/BF16, zero
   ``torch.sort`` inside the autograd graph (discrete order-statistic and breakpoint index
   lookups run strictly inside ``torch.no_grad()`` with exact Envelope-Theorem / active-set
   implicit adjoints), overflow-safe FP64 RMSNorm with exact radial-epsilon backward,
   factored scale-invariant FP64 sphere retraction for ``F2`` (``preserve_phase_norm=True``),
   overflow/underflow-safe ``C^inf`` MIRAS-Yaad pseudo-Huber clipping, exact convex-stationarity
   Charbonnier L1 + 3/2-impact proximal operator around ``w_prev``, translated-coordinate
   locked-free separated KKT projection with full active-set implicit differentiation, and
   exact localized FP64 bisection + Envelope-Theorem smooth CVaR.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from enum import Enum
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mars_titan.data.market_physics_v4_gpu import gaussian_rank_features
from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_19Q_TAUS,
    CANONICAL_19Q_WEIGHTS,
    HORIZON_ID_TO_SLOT12,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    HorizonId,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.families.unified_horizon_head import UnifiedHorizonOutput
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    LEGAL_FM8_MARKET_INSTRUMENT_PAIRS,
    LEGAL_FM8_PARTITION_IDS,
    NUM_MACRO_VOL_REGIMES,
    KillSwitchDecision,
)


def _init_default_cudnn_ieee() -> None:
    """Clear PyTorch's default cuDNN TF32 flag strictly on a clean default FP32 process.

    Never crashes `import` under PyTorch 2.14+ mixed-API `fp32_precision` presets and never
    masks explicit pre-import `backends`/`cuda.matmul`/`cudnn`/`mkldnn` TF32 or BF16 mutations.
    Note: in PyTorch 2.14 a fresh untouched process boots with `cudnn.fp32_precision == 'none'`,
    `cudnn.{conv,rnn}.fp32_precision == 'tf32'`, and `cudnn.allow_tf32 == True`.
    """
    try:
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            return
        if torch.get_default_dtype() not in (torch.float32, torch.float64):
            return
        be = getattr(torch, "backends", None)
        if be is None:
            return
        if str(getattr(be, "fp32_precision", "none")).lower() not in ("ieee", "none"):
            return
        mkldnn_be = getattr(be, "mkldnn", None)
        if mkldnn_be is not None:
            for obj in (
                mkldnn_be,
                getattr(mkldnn_be, "matmul", None),
                getattr(mkldnn_be, "conv", None),
                getattr(mkldnn_be, "rnn", None),
            ):
                if obj is not None and str(getattr(obj, "fp32_precision", "none")).lower() not in (
                    "ieee",
                    "none",
                ):
                    return
            if bool(getattr(mkldnn_be, "allow_tf32", False)):
                return
        cuda_be = getattr(be, "cuda", None)
        matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
        if matmul_be is None:
            return
        if str(getattr(matmul_be, "fp32_precision", "none")).lower() not in ("ieee", "none"):
            return
        if bool(getattr(matmul_be, "allow_tf32", False)):
            return
        if torch.get_float32_matmul_precision() != "highest":
            return
        cudnn_be = getattr(be, "cudnn", None)
        if cudnn_be is None:
            return
        if str(getattr(cudnn_be, "fp32_precision", "none")).lower() not in ("ieee", "none"):
            return
        conv_be = getattr(cudnn_be, "conv", None)
        rnn_be = getattr(cudnn_be, "rnn", None)
        if conv_be is not None and rnn_be is not None:
            conv_p = str(getattr(conv_be, "fp32_precision", "none")).lower()
            rnn_p = str(getattr(rnn_be, "fp32_precision", "none")).lower()
            if conv_p != rnn_p:
                return
        if not bool(getattr(cudnn_be, "allow_tf32", False)):
            return
        cudnn_be.allow_tf32 = False
    except RuntimeError:
        return


def configure_v15_strict_fp32_runtime() -> None:
    """Explicitly configure all PyTorch IEEE FP32 precision knobs without mixed-API crashes.

    Avoids ``hasattr(obj, "fp32_precision")`` on PyTorch 2.14+ ``ContextProp`` descriptors
    (``F-07`` / ``P1-1``), clears any split sub-knob state to ``"none"`` first, and delegates
    to ``enforce_strict_ieee_fp32_knobs()``.
    """
    be = getattr(torch, "backends", None)
    if be is not None:
        cuda_be = getattr(be, "cuda", None)
        matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
        cudnn_be = getattr(be, "cudnn", None)
        mkldnn_be = getattr(be, "mkldnn", None)
        # Step 1: reset all 9 fp32_precision descriptors to "none" (direct try/except, no hasattr)
        for obj in (
            getattr(cudnn_be, "conv", None) if cudnn_be is not None else None,
            getattr(cudnn_be, "rnn", None) if cudnn_be is not None else None,
            cudnn_be,
            matmul_be,
            getattr(mkldnn_be, "matmul", None) if mkldnn_be is not None else None,
            getattr(mkldnn_be, "conv", None) if mkldnn_be is not None else None,
            getattr(mkldnn_be, "rnn", None) if mkldnn_be is not None else None,
            mkldnn_be,
            be,
        ):
            if obj is not None:
                try:
                    obj.fp32_precision = "none"
                except (AttributeError, RuntimeError):
                    pass
    from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs

    enforce_strict_ieee_fp32_knobs()
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        torch.set_default_dtype(torch.float32)


# NOTE (F-08 / P0-5): Never mutate global PyTorch precision knobs at import time!
# Callers configure strict IEEE FP32 explicitly via ``configure_v15_strict_fp32_runtime()``.

__all__ = [
    "CANONICAL_FIVE_FAMILIES",
    "DyadicRotarySO2PhaseBank",
    "FM8_INSTRUMENT_STRIDE",
    "FM8_MAX_PARTITION_CODE",
    "HOOK_NAMES",
    "LEGAL_FM8_MARKET_INSTRUMENT_PAIRS",
    "LEGAL_FM8_PARTITION_IDS",
    "V15_DEEP_COUPLING_SCHEMA_VERSION",
    "V15CouplingContext",
    "V15DeepCouplingConfig",
    "V15DecisionHeadOutput",
    "V15FamilyHookRegistry",
    "V15FamilyHookSpec",
    "V15IntraFamilyCoupling",
    "V15KillSwitchSignal",
    "V15MoECouplingOutput",
    "apply_v15_optional_factor_bridge",
    "assert_canonical_family_id",
    "assert_v15_strict_fp32_runtime",
    "attach_v15_strict_fp32_backward_guard",
    "coerce_killswitch_signal",
    "collect_v15_agc_excluded_param_ids",
    "collect_v15_readout_param_ids",
    "collect_v15_single_zero_param_ids",
    "collect_v15_sphere_manifold_param_ids",
    "compute_fm8_partition_codes_torch",
    "configure_v15_strict_fp32_runtime",
    "envelope_smooth_cvar_fp64",
    "extract_v15_fm8_partition_ids",
    "fm8_causal_log_dispersion",
    "fm8_partitioned_factor_decompose",
    "fm8_partitioned_gaussian_rank_features",
    "fm8_partitioned_median_and_mad",
    "fm8_partitioned_order_stats_1d",
    "fm8_partitioned_weighted_mean",
    "fm8_partitioned_zscore_clip",
    "fp64_safe_rmsnorm",
    "guard_v15_euclidean_soup_not_f2",
    "is_v15_coupling_active",
    "is_v15_factor_bridge_active",
    "miras_yaad_clip_tensor_fp64",
    "pairwise_phase_sphere_retract_fp64",
    "project_box_neutral_exact_fp64",
    "resolve_v15_gross_cap",
    "resolve_v15_ttt_scales",
    "scale_invariant_sphere_retract_fp64",
    "smooth_prox_l1_impact32_fp64",
    "tag_v15_sphere_manifold_params",
    "titans_mac_qknorm_attention",
    "titans_mac_qknorm_differential",
    "validate_v15_dr_grpo_oof_and_maturity",
    "with_v15_context_fm8",
]

V15_DEEP_COUPLING_SCHEMA_VERSION: str = "v15.tier_b.intra_family_deep_coupling.1"
CANONICAL_FIVE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
HOOK_NAMES: tuple[str, ...] = (
    "apply_trunk_fusion",
    "modulate_ttt_write",
    "apply_jepa_physics_conditioning",
    "apply_moe_regime_coupling",
    "apply_graph_narrative_attention_coupling",
    "compute_end_to_end_decision_head",
)

FM8_INSTRUMENT_STRIDE: int = 16
FM8_MAX_PARTITION_CODE: int = 127  # Max legal code is 53 (CRYPTO_24X7 * 16 + CRYPTO_PERP)
_MAX_VALID_TS_NS_EXCLUSIVE: int = 1 << 62
_MIN_MOE_ROUTER_TEMPERATURE: float = 1e-6
_MAX_MOE_ROUTER_SOFTCAP: float = 1e6
_MAX_MOE_ROUTER_SCALED_SOFTCAP: float = 1e8
_VALID_MARKET_IDS: frozenset[int] = frozenset(int(m) for m in MarketId)
_VALID_INSTRUMENT_TYPES: frozenset[int] = frozenset(int(i) for i in InstrumentType)
_SIGNED_INT_TORCH_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


# ---------------------------------------------------------------------------
# Strict Fail-Closed Validators (Astra-Max Pass-2 Hardened)
# ---------------------------------------------------------------------------


def _assert_ieee_float_tensor(tensor: Tensor, name: str, *, require_finite: bool = True) -> Tensor:
    """Enforce strict IEEE FP32/FP64 policy (zero AMP/BF16/FP16) and optional finiteness.

    Note: ``require_finite=True`` intentionally issues a host-visible ``.item()`` finiteness
    barrier for strict fail-closed validation on untrusted/boundary inputs; callers on zero-sync
    CUDA hot paths with already-sanitized tensors pass ``require_finite=False``.
    """
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} violates strict IEEE FP32/FP64 policy: got dtype={tensor.dtype}")
    if require_finite and tensor.numel() > 0 and not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"NON-FINITE values (NaN/Inf) detected in {name}")
    return tensor


_FORBIDDEN_COMPLEX_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt for dt in (getattr(torch, "complex32", None),) if isinstance(dt, torch.dtype)
)


def _check_v15_tensor_dtype_strict(t: Tensor, label: str) -> None:
    if t.dtype in _FORBIDDEN_COMPLEX_DTYPES:
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION: {label} has forbidden dtype={t.dtype} (#1934)"
        )
    if t.is_floating_point() and t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION: {label} has forbidden dtype={t.dtype} (#1934)"
        )


_GET_FP32_MATMUL_PREC_FN = getattr(torch, "get_float32_matmul_precision", None)
_TORCH_BACKENDS_ROOT = getattr(torch, "backends", None)
_FM8_LUT_SIZE: int = 128
_LEGAL_FM8_LUT_CACHE: dict[torch.device, Tensor] = {}
_ENUM_LUT_CACHE: dict[tuple[torch.device, frozenset[int]], Tensor] = {}


def _is_cuda_capturing(device: torch.device) -> bool:
    return bool(
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    )


def _get_legal_fm8_lut(device: torch.device) -> Tensor:
    hit = _LEGAL_FM8_LUT_CACHE.get(device)
    if hit is None:
        lut = torch.zeros(_FM8_LUT_SIZE, dtype=torch.bool, device=torch.device("cpu"))
        for code in LEGAL_FM8_PARTITION_IDS:
            if 0 <= int(code) < _FM8_LUT_SIZE:
                lut[int(code)] = True
        hit = lut.to(device=device)
        _LEGAL_FM8_LUT_CACHE[device] = hit
    return hit


def _get_enum_lut(device: torch.device, valid_values: frozenset[int]) -> Tensor | None:
    if not valid_values or min(valid_values) < 0 or max(valid_values) >= _FM8_LUT_SIZE:
        return None
    key = (device, valid_values)
    hit = _ENUM_LUT_CACHE.get(key)
    if hit is None:
        lut = torch.zeros(_FM8_LUT_SIZE, dtype=torch.bool, device=torch.device("cpu"))
        for v in valid_values:
            lut[int(v)] = True
        hit = lut.to(device=device)
        if len(_ENUM_LUT_CACHE) >= 256:
            _ENUM_LUT_CACHE.clear()
        _ENUM_LUT_CACHE[key] = hit
    return hit


def assert_v15_strict_fp32_runtime(
    *tensors: Tensor | None,
    module: nn.Module | None = None,
    batch: Mapping[str, Any] | None = None,
) -> None:
    """Fail-closed runtime enforcement of V15 pure IEEE FP32/FP64 policy (#1934).

    Rejects:
      - Active CPU/CUDA (or tensor-device) autocast contexts (`RuntimeError`);
      - `torch.backends.cuda.matmul.allow_tf32`, `cudnn.allow_tf32`, non-`'ieee'`
        `matmul.fp32_precision`, and `get_float32_matmul_precision() != 'highest'` (`RuntimeError`);
      - Sub-FP32 `torch.get_default_dtype()` (`RuntimeError`);
      - Any reduced-precision floating or `complex32` input tensor, batch value,
        module parameter, or module buffer (`TypeError`).
    """
    ac_fn = getattr(torch, "is_autocast_enabled", None)
    if callable(ac_fn):
        try:
            if bool(ac_fn("cuda")) or bool(ac_fn("cpu")):
                raise RuntimeError(
                    "STRICT_FP32_POLICY_VIOLATION: active autocast forbidden (#1934)"
                )
        except TypeError:
            if bool(ac_fn()):
                raise RuntimeError(
                    "STRICT_FP32_POLICY_VIOLATION: active autocast forbidden (#1934)"
                ) from None
    # Check PyTorch 2.14+ fp32_precision hierarchy BEFORE legacy get_float32_matmul_precision /
    # allow_tf32 so mixed-API RuntimeErrors or sub-knob overrides (mkldnn/cudnn/cuda) fail closed!
    _be_root = _TORCH_BACKENDS_ROOT
    _cuda_be = getattr(_be_root, "cuda", None) if _be_root is not None else None
    _matmul_be = getattr(_cuda_be, "matmul", None) if _cuda_be is not None else None
    _cudnn_be = getattr(_be_root, "cudnn", None) if _be_root is not None else None
    _mkldnn_be = getattr(_be_root, "mkldnn", None) if _be_root is not None else None
    _c_conv = getattr(_cudnn_be, "conv", None) if _cudnn_be is not None else None
    _c_rnn = getattr(_cudnn_be, "rnn", None) if _cudnn_be is not None else None
    _fp32_nodes = (
        ("backends", _be_root),
        ("cuda.matmul", _matmul_be),
        ("cudnn", _cudnn_be),
        ("cudnn.conv", _c_conv),
        ("cudnn.rnn", _c_rnn),
        ("mkldnn", _mkldnn_be),
        ("mkldnn.matmul", getattr(_mkldnn_be, "matmul", None) if _mkldnn_be is not None else None),
        ("mkldnn.conv", getattr(_mkldnn_be, "conv", None) if _mkldnn_be is not None else None),
        ("mkldnn.rnn", getattr(_mkldnn_be, "rnn", None) if _mkldnn_be is not None else None),
    )
    for _nlabel, _node in _fp32_nodes:
        if _node is None:
            continue
        try:
            _prec = getattr(_node, "fp32_precision", None)
        except RuntimeError as _exc:
            raise RuntimeError(
                f"STRICT_FP32_POLICY_VIOLATION: {_nlabel}.fp32_precision mixed-API error: "
                f"{_exc} (#1934)"
            ) from _exc
        if _prec is not None and str(_prec).lower() not in ("ieee", "none"):
            raise RuntimeError(
                f"STRICT_FP32_POLICY_VIOLATION: {_nlabel}.fp32_precision={_prec!r} "
                "forbidden (#1934)"
            )
    try:
        mp_fn = _GET_FP32_MATMUL_PREC_FN
        if callable(mp_fn) and mp_fn() != "highest":
            raise RuntimeError(
                f"STRICT_FP32_POLICY_VIOLATION: float32_matmul_precision={mp_fn()!r} "
                "must be 'highest' (#1934)"
            )
        if _matmul_be is not None and bool(getattr(_matmul_be, "allow_tf32", False)):
            raise RuntimeError(
                "STRICT_FP32_POLICY_VIOLATION: cuda.matmul.allow_tf32=True forbidden (#1934)"
            )
        _cudnn_new_ieee = (
            _c_conv is not None
            and _c_rnn is not None
            and str(getattr(_c_conv, "fp32_precision", "none")).lower() == "ieee"
            and str(getattr(_c_rnn, "fp32_precision", "none")).lower() == "ieee"
        )
        if (
            _cudnn_be is not None
            and not _cudnn_new_ieee
            and bool(getattr(_cudnn_be, "allow_tf32", False))
        ):
            raise RuntimeError(
                "STRICT_FP32_POLICY_VIOLATION: cudnn.allow_tf32=True forbidden (#1934)"
            )
        if _mkldnn_be is not None and bool(getattr(_mkldnn_be, "allow_tf32", False)):
            raise RuntimeError(
                "STRICT_FP32_POLICY_VIOLATION: mkldnn.allow_tf32=True forbidden (#1934)"
            )
    except RuntimeError as _exc:
        if "STRICT_FP32_POLICY_VIOLATION" in str(_exc):
            raise
        raise RuntimeError(
            f"STRICT_FP32_POLICY_VIOLATION: legacy/new precision API mismatch: {_exc} (#1934)"
        ) from _exc
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        raise RuntimeError(
            f"STRICT_FP32_POLICY_VIOLATION: default dtype={torch.get_default_dtype()} "
            "must be float32 or float64 (#1934)"
        )
    seen_devs: set[str] = {"cpu", "cuda"}
    for idx, t in enumerate(tensors):
        if isinstance(t, Tensor):
            _check_v15_tensor_dtype_strict(t, f"input[{idx}]")
            if callable(ac_fn) and t.device.type not in seen_devs:
                seen_devs.add(t.device.type)
                try:
                    if bool(ac_fn(t.device.type)):
                        raise RuntimeError(
                            f"STRICT_FP32_POLICY_VIOLATION: active autocast on "
                            f"{t.device.type!r} forbidden (#1934)"
                        )
                except TypeError:
                    pass
    if isinstance(batch, Mapping):
        for bkey, bval in batch.items():
            if isinstance(bval, Tensor):
                _check_v15_tensor_dtype_strict(bval, f"batch[{bkey!r}]")
    if module is not None:
        for pname, p in module.named_parameters():
            _check_v15_tensor_dtype_strict(p, f"param '{pname}'")
        for bname, buf in module.named_buffers():
            _check_v15_tensor_dtype_strict(buf, f"buffer '{bname}'")


class _V15StrictFP32AutogradGuardFn(torch.autograd.Function):
    """Identity in forward (`0.000e+00`); enforces `#1934` IEEE FP32/FP64 inside `.backward()`."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        return x

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> Tensor:
        assert_v15_strict_fp32_runtime(grad_out)
        return grad_out


def attach_v15_strict_fp32_backward_guard(x: Tensor) -> Tensor:
    """Attach `#1934` strict FP32/FP64 backward guard when `x` participates in autograd."""
    if (
        isinstance(x, Tensor)
        and x.is_floating_point()
        and x.requires_grad
        and torch.is_grad_enabled()
    ):
        out = _V15StrictFP32AutogradGuardFn.apply(x)
        if not isinstance(out, Tensor):
            raise RuntimeError(
                f"_V15StrictFP32AutogradGuardFn.apply returned unexpected type {type(out).__name__}"
            )
        return out
    return x


def is_v15_coupling_active(coupling: Any | None, context: Any | None = None) -> bool:
    """Shared canonical gate honoring BOTH `coupling.enabled` AND `context.enabled`."""
    if coupling is None or not bool(getattr(coupling, "enabled", False)):
        return False
    if context is not None and getattr(context, "enabled", True) is False:
        return False
    return True


def is_v15_factor_bridge_active(bridge: Any | None, factors: Any | None) -> bool:
    """Shared canonical gate honoring `bridge is not None`, `factors is not None`, and `enabled`."""
    return bridge is not None and factors is not None and bool(getattr(bridge, "enabled", True))


def with_v15_context_fm8(context: Any | None, fm8_partition_ids: Tensor | None) -> Any | None:
    """Return `context` with `fm8_partition_id` populated if missing (non-mutating)."""
    if fm8_partition_ids is None:
        return context
    if context is None:
        return V15CouplingContext(fm8_partition_id=fm8_partition_ids)
    if isinstance(context, V15CouplingContext) and context.fm8_partition_id is None:
        return dataclass_replace(context, fm8_partition_id=fm8_partition_ids)
    return context


def validate_v15_dr_grpo_oof_and_maturity(
    *,
    is_oof: bool,
    matured_at_ts_ns: int | None,
    decision_ts_ns: int | None,
    require_matured: bool = False,
    adv_std_floor: float | None = None,
    ema_decay: float | None = None,
    step_size: float | None = None,
) -> None:
    """Atomic fail-closed validator for `[ROI #2]` Dr. GRPO OOF, `< t` maturity, & hyperparams."""
    if type(is_oof) is not bool:
        raise TypeError(f"GRPO_LOTO_OOF_VIOLATION: is_oof must be strict bool, got {is_oof!r}")
    if not is_oof:
        raise ValueError(
            "GRPO_LOTO_OOF_VIOLATION: update_grpo_loto_prior requires strictly out-of-fold "
            "(is_oof=True) matured outcomes"
        )
    if (matured_at_ts_ns is None) != (decision_ts_ns is None):
        raise ValueError(
            "GRPO_LOTO_CAUSALITY_VIOLATION: matured_at_ts_ns and decision_ts_ns must both be "
            "provided or both omitted"
        )
    if matured_at_ts_ns is None:
        if require_matured:
            raise ValueError(
                "GRPO_LOTO_CAUSALITY_VIOLATION: require_matured=True requires explicit "
                "matured_at_ts_ns < decision_ts_ns"
            )
    else:
        if isinstance(matured_at_ts_ns, (bool, np.bool_)) or not isinstance(
            matured_at_ts_ns, (int, np.integer)
        ):
            raise TypeError(
                "GRPO_LOTO_CAUSALITY_VIOLATION: matured_at_ts_ns must be strict int (not bool), "
                f"got {type(matured_at_ts_ns).__name__}"
            )
        if isinstance(decision_ts_ns, (bool, np.bool_)) or not isinstance(
            decision_ts_ns, (int, np.integer)
        ):
            raise TypeError(
                "GRPO_LOTO_CAUSALITY_VIOLATION: decision_ts_ns must be strict int (not bool), "
                f"got {type(decision_ts_ns).__name__}"
            )
        if int(matured_at_ts_ns) >= int(decision_ts_ns):
            raise ValueError(
                f"GRPO_LOTO_CAUSALITY_VIOLATION: matured_at_ts_ns={int(matured_at_ts_ns)} "
                f"must be strictly < decision_ts_ns={int(decision_ts_ns)}"
            )
    if adv_std_floor is not None:
        if isinstance(adv_std_floor, (bool, np.bool_)) or not isinstance(
            adv_std_floor, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"adv_std_floor must be finite float > 0, got {adv_std_floor!r}")
        af = float(adv_std_floor)
        if not math.isfinite(af) or af <= 0.0:
            raise ValueError(f"adv_std_floor must be finite > 0, got {adv_std_floor!r}")
    if ema_decay is not None:
        if isinstance(ema_decay, (bool, np.bool_)) or not isinstance(
            ema_decay, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"ema_decay must be finite float in [0, 1], got {ema_decay!r}")
        ed = float(ema_decay)
        if not math.isfinite(ed) or not (0.0 <= ed <= 1.0):
            raise ValueError(f"ema_decay must be finite in [0, 1], got {ema_decay!r}")
    if step_size is not None:
        if isinstance(step_size, (bool, np.bool_)) or not isinstance(
            step_size, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"step_size must be finite float >= 0, got {step_size!r}")
        ss = float(step_size)
        if not math.isfinite(ss) or ss < 0.0:
            raise ValueError(f"step_size must be finite >= 0, got {step_size!r}")


_V15_AGC_ROUTER_SUBSTRINGS: tuple[str, ...] = (
    "f4_cognitive_router",
    "tool_router",
    "agentic_tools",
    "arsenal32",
    "massive_tool_arsenal_32",
    "quant_tool_adapter",
    "router_regime_",
    "router_logit_",
    "router_scale_",
    "router_gate",
    "moe_router",
    "domain_router",
)


_V15_AGC_READOUT_SEGMENTS: frozenset[str] = frozenset(
    {
        "alpha_head",
        "q_median",
        "q_deltas_lo",
        "q_deltas_hi",
        "tb_head",
        "turn_head",
        "vol_head",
        "epistemic_head",
        "q_median_head",
        "q_delta_lo_head",
        "q_delta_hi_head",
        "log_inc_head",
        "ruin_head",
        "recovery_head",
        "abstain_head",
    }
)


def collect_v15_readout_param_ids(module: nn.Module) -> frozenset[int]:
    """Collect exact `id(param)` set for terminal linear readout layers (Brock et al. 2021 §3).

    Protects small-init / `muP` readout layers (`alpha_head`, `q_median`, `q_deltas_*`,
    `tb_head`, `turn_head`, `vol_head`, `epistemic_head`, `UnifiedHorizonHead` linear heads,
    and any parameter tagged `_mup_role == "readout"`) from `~300x` AGC gradient crushing
    (`C4-LEARN-P0-1`).
    """
    out: set[int] = set()
    for sub in module.modules():
        hook = getattr(sub, "agc_readout_param_ids", None)
        if callable(hook):
            out.update(int(pid) for pid in hook())
        if type(sub).__name__ == "UnifiedHorizonHead":
            for child in sub.children():
                if isinstance(child, nn.Linear):
                    for p in child.parameters():
                        out.add(id(p))
    for name, param in module.named_parameters():
        if getattr(param, "_mup_role", None) == "readout":
            out.add(id(param))
            continue
        parts = set(name.lower().split("."))
        if parts & _V15_AGC_READOUT_SEGMENTS:
            out.add(id(param))
    return frozenset(out)


def collect_v15_agc_excluded_param_ids(
    module: nn.Module,
    *,
    agc_mode: str = "exclude_f4",
    exempt_final_readouts: bool = True,
) -> frozenset[int]:
    """Collect exact `id(param)` set for AGC exclusion (`exclude_f4`, routers, & final readouts)."""
    if agc_mode == "none":
        return frozenset(id(p) for p in module.parameters())
    if agc_mode == "all":
        return collect_v15_readout_param_ids(module) if exempt_final_readouts else frozenset()
    if agc_mode != "exclude_f4":
        raise ValueError(f"Unknown agc_mode={agc_mode!r}; expected 'all', 'exclude_f4', or 'none'")
    excluded: set[int] = set()
    if exempt_final_readouts:
        excluded.update(collect_v15_readout_param_ids(module))
    for sub in module.modules():
        fn = getattr(sub, "agc_excluded_param_ids", None)
        if callable(fn):
            excluded.update(int(pid) for pid in fn())
    for name, param in module.named_parameters():
        lname = name.lower()
        if any(tok in lname for tok in _V15_AGC_ROUTER_SUBSTRINGS):
            excluded.add(id(param))
    return frozenset(excluded)


def collect_v15_single_zero_param_ids(module: nn.Module) -> frozenset[int]:
    """Collect exact `id(param)` set for Single-Zero `W_out=0` terminal residual projections."""
    out: set[int] = set()
    for sub in module.modules():
        fn = getattr(sub, "single_zero_param_ids", None)
        if callable(fn):
            out.update(int(pid) for pid in fn())
    for name, param in module.named_parameters():
        if bool(getattr(param, "_v15_single_zero", False)):
            out.add(id(param))
            continue
        lname = name.lower()
        if (
            lname == "w_out"
            or lname.endswith("w_out.weight")
            or lname.endswith(".w_out")
            or (
                param.ndim >= 2
                and (
                    lname == "out_proj.weight"
                    or lname.endswith(".out_proj.weight")
                    or lname == "gate_proj.weight"
                    or lname.endswith(".gate_proj.weight")
                )
            )
        ):
            out.add(id(param))
    return frozenset(out)


def tag_v15_sphere_manifold_params(module: nn.Module) -> frozenset[int]:
    """Tag `F2` complex/unitary phase params to block destructive Euclidean ShrinkPerturb/soup."""
    tagged: set[int] = set()
    for param in module.parameters():
        if param.is_floating_point():
            param._v15_sphere_manifold = True
            tagged.add(id(param))
    return frozenset(tagged)


def collect_v15_sphere_manifold_param_ids(module: nn.Module) -> frozenset[int]:
    """Collect exact `id(param)` set of `F2` complex/unitary phase parameters on `SO(2)`."""
    ids: set[int] = set()
    for sub in module.modules():
        if (
            bool(getattr(sub, "preserve_phase_norm", False))
            or bool(getattr(sub, "use_unitary_fhrr", False))
            or type(sub).__name__ in ("HolographicBrain3L", "HRRModernHopfieldMemory")
        ):
            for p in sub.parameters():
                if p.is_floating_point():
                    ids.add(id(p))
        fn = getattr(sub, "sphere_manifold_param_ids", None)
        if callable(fn):
            ids.update(int(pid) for pid in fn())
    for p in module.parameters():
        if bool(getattr(p, "_v15_sphere_manifold", False)):
            ids.add(id(p))
    return frozenset(ids)


def guard_v15_euclidean_soup_not_f2(*models: nn.Module) -> None:
    """Fail-closed guard blocking Euclidean weight soup on `F2` complex/unitary phasor models."""
    for idx, mod in enumerate(models):
        if collect_v15_sphere_manifold_param_ids(mod):
            raise ValueError(
                f"F2_SPHERE_MANIFOLD_VIOLATION: Euclidean weight soup is forbidden on model[{idx}] "
                f"({type(mod).__name__}) carrying F2 SO(2) unitary complex phasor weights!"
            )


def pairwise_phase_sphere_retract_fp64(
    h: Tensor,
    delta: Tensor,
    *,
    use_fused_kernel: bool | None = None,
) -> Tensor:
    """Pairwise interleaved ``(re, im)`` ``SO(2)`` sphere retraction preserving every ``||z_k||_2``.

    For ``h, delta`` with last dim ``D``, reshapes the even prefix ``D_even = 2 * (D // 2)`` into
    ``(..., D_even // 2, 2)`` complex phasors and applies exact pairwise tangent-sphere retraction
    preserving every ``||z_k||_2`` AND total norm ``||h[..., :D_even]||_2``.
    Dispatches to the certified ``K6-F2-SO2`` kernel (``fused_f2_so2_retract_fp32`` with
    ``preserve_radius=True``) on strict FP32 CUDA tensors (or when ``use_fused_kernel=True``).
    """
    _assert_ieee_float_tensor(h, "h")
    _assert_ieee_float_tensor(delta, "delta")
    if use_fused_kernel is not None and type(use_fused_kernel) is not bool:
        raise TypeError(
            f"use_fused_kernel must be strict bool or None, got {type(use_fused_kernel).__name__}"
        )
    if h.ndim < 1 or tuple(h.shape) != tuple(delta.shape):
        raise ValueError(f"h shape {tuple(h.shape)} != delta shape {tuple(delta.shape)}")
    d_last = int(h.shape[-1])
    d_even = d_last - (d_last % 2)
    if d_even <= 0:
        return h + delta
    can_fuse_k6 = (
        use_fused_kernel is not False
        and (h.device.type == "cuda" or use_fused_kernel is True)
        and h.dtype == torch.float32
        and delta.dtype == torch.float32
        and h.device == delta.device
    )
    if can_fuse_k6:
        from mars_titan.v15.kernels.triton_v15_geometry_kernels import fused_f2_so2_retract_fp32

        capturing = _is_cuda_capturing(h.device)
        retracted = fused_f2_so2_retract_fp32(
            h[..., :d_even],
            delta[..., :d_even],
            preserve_radius=True,
            check_finite=not capturing,
        )
        if d_even == d_last:
            return retracted
        return torch.cat([retracted, h[..., d_even:] + delta[..., d_even:]], dim=-1)
    h_pairs = h[..., :d_even].reshape(*h.shape[:-1], d_even // 2, 2)
    d_pairs = delta[..., :d_even].reshape(*delta.shape[:-1], d_even // 2, 2)
    retracted = scale_invariant_sphere_retract_fp64(h_pairs, d_pairs).reshape(*h.shape[:-1], d_even)
    if d_even == d_last:
        return retracted.to(dtype=h.dtype)
    return torch.cat([retracted.to(dtype=h.dtype), h[..., d_even:] + delta[..., d_even:]], dim=-1)


class DyadicRotarySO2PhaseBank(nn.Module):
    """Opt-in ``U-14`` Nyquist-safe dyadic rotary ``SO(2)`` phase bank for ``F2`` towers.

    - Log-spaced base periods ``[tau_min, tau_max]`` (default ``[2.0, 252.0]`` trading sessions)
      strictly capped below Nyquist via ``omega = (pi / 2) * tanh(raw_omega)`` (``|omega| < pi/2``).
    - Exact real ``2x2`` ``SO(2)`` Givens rotations computed in upward ``FP64``
      (``det(R) = cos^2 + sin^2 == +1``) — zero ``complex*`` tensors (``#1934``).
    - Single-Zero additive residual projection ``w_out = 0`` retracted pairwise onto each
      phasor's exact circle via ``pairwise_phase_sphere_retract_fp64`` (exact norm preservation,
      ``0.000e+00`` init delta, non-zero step-0 gradient on ``w_out``).
    - Off-switch ``enabled=False => 0.000e+00`` exact bypass with ``#1934`` fwd+bwd guards.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        tau_min: float = 2.0,
        tau_max: float = 252.0,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        if type(enabled) is not bool:
            raise TypeError(f"enabled must be strict bool, got {type(enabled).__name__}")
        if type(hidden_dim) is not int or hidden_dim < 2:
            raise ValueError(f"hidden_dim must be int >= 2, got {hidden_dim!r}")
        t_min = _assert_positive_finite_float(tau_min, "tau_min")
        t_max = _assert_positive_finite_float(tau_max, "tau_max")
        if t_min < 2.0:
            raise ValueError(f"tau_min must be >= 2.0 (Nyquist), got {t_min!r}")
        if t_max < t_min:
            raise ValueError(f"tau_max ({t_max}) must be >= tau_min ({t_min})")
        self.hidden_dim = hidden_dim
        self.n_pairs = hidden_dim // 2
        self.d_even = 2 * self.n_pairs
        self.enabled = enabled
        nyquist_cap = 0.5 * math.pi
        if self.n_pairs == 1:
            taus = torch.tensor([t_min], dtype=torch.float64)
        else:
            taus = torch.exp(
                torch.linspace(math.log(t_min), math.log(t_max), self.n_pairs, dtype=torch.float64)
            )
        # Keep strictly inside (-pi/2, +pi/2) before atanh
        omega_init = (2.0 * math.pi / taus).clamp(max=0.95 * nyquist_cap)
        raw_init = torch.atanh(omega_init / nyquist_cap).to(dtype=torch.float32)
        self.raw_omega = nn.Parameter(raw_init)
        self.w_out = nn.Linear(self.d_even, self.d_even, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.w_out.weight)

    def effective_omegas_fp64(self) -> Tensor:
        """Return Nyquist-capped angular frequencies strictly inside ``(-pi/2, +pi/2)``."""
        return (0.5 * math.pi) * torch.tanh(self.raw_omega.to(dtype=torch.float64))

    def rotation_matrices_fp64(self, dt: float | Tensor = 1.0) -> Tensor:
        """Return exact ``(..., n_pairs, 2, 2)`` ``SO(2)`` rotation matrices (``det == +1``)."""
        omega = self.effective_omegas_fp64()
        if isinstance(dt, Tensor):
            _assert_ieee_float_tensor(dt, "dt")
            dt64 = dt.to(device=omega.device, dtype=torch.float64).unsqueeze(-1)
        else:
            dt64 = torch.tensor(
                _coerce_strict_ieee_float_scalar(dt, "dt"),
                device=omega.device,
                dtype=torch.float64,
            )
        theta = dt64 * omega
        c = torch.cos(theta)
        s = torch.sin(theta)
        row0 = torch.stack([c, -s], dim=-1)
        row1 = torch.stack([s, c], dim=-1)
        return torch.stack([row0, row1], dim=-2)

    def rotate_exact_so2(self, h: Tensor, dt: float | Tensor = 1.0) -> Tensor:
        """Apply pure pairwise ``SO(2)`` Givens rotation preserving every ``||z_k||_2``."""
        assert_v15_strict_fp32_runtime(h, module=self)
        if int(h.shape[-1]) != self.hidden_dim:
            raise ValueError(f"Expected trailing dim {self.hidden_dim}, got {h.shape[-1]}")
        orig_dtype = h.dtype
        omega = self.effective_omegas_fp64().to(device=h.device)
        if isinstance(dt, Tensor):
            _assert_ieee_float_tensor(dt, "dt")
            dt64 = dt.to(device=h.device, dtype=torch.float64).unsqueeze(-1)
        else:
            dt64 = torch.tensor(
                _coerce_strict_ieee_float_scalar(dt, "dt"), device=h.device, dtype=torch.float64
            )
        theta = dt64 * omega
        c = torch.cos(theta)
        s = torch.sin(theta)
        h_ev = h[..., : self.d_even].to(dtype=torch.float64)
        re = h_ev[..., 0::2]
        im = h_ev[..., 1::2]
        out_re = c * re - s * im
        out_im = s * re + c * im
        rot_ev = torch.stack([out_re, out_im], dim=-1).reshape(*h.shape[:-1], self.d_even)
        if self.d_even == self.hidden_dim:
            return attach_v15_strict_fp32_backward_guard(rot_ev.to(dtype=orig_dtype))
        out = torch.cat([rot_ev.to(dtype=orig_dtype), h[..., self.d_even :]], dim=-1)
        return attach_v15_strict_fp32_backward_guard(out)

    def forward(
        self,
        h: Tensor,
        *,
        dt: float | Tensor = 1.0,
        enabled: bool | None = None,
        use_fused_kernel: bool | None = None,
    ) -> Tensor:
        """Apply Single-Zero ``SO(2)`` phase-rotated tangent retraction (`enabled=False => h`)."""
        assert_v15_strict_fp32_runtime(h, module=self)
        if enabled is not None and type(enabled) is not bool:
            raise TypeError(f"enabled must be strict bool or None, got {type(enabled).__name__}")
        is_en = self.enabled if enabled is None else enabled
        if not is_en:
            return attach_v15_strict_fp32_backward_guard(h)
        rot = self.rotate_exact_so2(h, dt=dt)
        delta_ev = self.w_out(rot[..., : self.d_even].to(dtype=torch.float32)).to(dtype=h.dtype)
        if self.d_even == self.hidden_dim:
            out = pairwise_phase_sphere_retract_fp64(h, delta_ev, use_fused_kernel=use_fused_kernel)
        else:
            out_ev = pairwise_phase_sphere_retract_fp64(
                h[..., : self.d_even], delta_ev, use_fused_kernel=use_fused_kernel
            )
            out = torch.cat([out_ev, h[..., self.d_even :]], dim=-1)
        return attach_v15_strict_fp32_backward_guard(out)


def apply_v15_optional_factor_bridge(
    h: Tensor,
    factor_bridge: Any | None,
    factors: Tensor | None,
    *,
    factor_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    preserve_phase_norm: bool = False,
    strict_fp32: bool = True,
    require_finite: bool = True,
) -> Tensor:
    """Apply optional B8 `FactorConditionedProjectionBridge` (`None`/`enabled=False => 0.000e+00`).

    When ``preserve_phase_norm=True`` (``F2`` complex/holonic towers), retracts the bridge
    residual pairwise on ``(re, im)`` via ``pairwise_phase_sphere_retract_fp64`` so ``||z_k||_2``
    remains strictly preserved!
    """
    if factor_bridge is None or factors is None:
        return h
    if not bool(getattr(factor_bridge, "enabled", True)):
        return h
    if strict_fp32:
        assert_v15_strict_fp32_runtime(h, factors, module=factor_bridge)
    if factor_mask is None and fm8_partition_ids is None:
        bridged = factor_bridge(h, factors)
    else:
        call_kw: dict[str, Any] = {}
        if factor_mask is not None:
            if not isinstance(factor_mask, Tensor):
                raise TypeError(
                    f"INVALID_FACTOR_MASK: factor_mask must be a torch.Tensor, "
                    f"got {type(factor_mask).__name__}"
                )
            if factor_mask.dtype == torch.bool:
                fm_i8 = factor_mask.to(dtype=torch.int8).mul(2).sub(1)
            elif factor_mask.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
                if (
                    require_finite
                    and factor_mask.numel() > 0
                    and not _is_cuda_capturing(factor_mask.device)
                ):
                    bad_mask = (factor_mask < -1) | (factor_mask > 1)
                    if bool(bad_mask.any().item()):
                        raise ValueError(
                            "INVALID_FACTOR_MASK: signed integer factor_mask must contain "
                            "strictly tri-state EraTag values in {-1, 0, +1} "
                            "(ERA_ABSENT=-1, STALE_PIT=0, FRESH=+1)"
                        )
                fm_i8 = (
                    factor_mask
                    if factor_mask.dtype == torch.int8
                    else factor_mask.to(dtype=torch.int8)
                )
            else:
                raise TypeError(
                    "INVALID_FACTOR_MASK: factor_mask must be torch.bool or signed integer "
                    f"tri-state tensor in {{-1, 0, +1}}, got dtype={factor_mask.dtype}"
                )
            call_kw["factor_presence_i8"] = fm_i8
        if fm8_partition_ids is not None:
            call_kw["fm8_partition_ids"] = fm8_partition_ids
        bridged = factor_bridge(h, factors, **call_kw)
    if not preserve_phase_norm:
        out_b = bridged
    else:
        out_b = pairwise_phase_sphere_retract_fp64(h, bridged - h)
    return attach_v15_strict_fp32_backward_guard(out_b) if strict_fp32 else out_b


def extract_v15_fm8_partition_ids(
    v15_context: Any | None = None,
    batch: Mapping[str, Any] | None = None,
) -> Tensor | None:
    """Zero-sync extraction of FM-8 partition IDs from ``v15_context`` or ``batch``."""
    if v15_context is not None:
        p = getattr(v15_context, "fm8_partition_id", None)
        if isinstance(p, Tensor):
            return p
    if isinstance(batch, Mapping):
        for key in ("fm8_partition_ids", "fm8_partition_id"):
            p = batch.get(key)
            if isinstance(p, Tensor):
                return p
    return None


def _coerce_tristate_or_bool_mask_3d(
    mask: Tensor,
    *,
    t_len: int,
    n_assets: int,
    n_feat: int,
    squeeze_2d: bool,
    x_shape: tuple[int, ...],
    device: torch.device,
    include_stale_pit: bool = True,
    validate_mask: bool = True,
    event_col_mask: Tensor | None = None,
) -> Tensor:
    """Validate/convert bool/float/tri-state `EraTag` mask to bool `[T, N, 1|F]` (`C4-LEARN-P1-1`).

    Canonical V15 signed integer `EraTag` semantics (matching `3C` `t > ERA_ABSENT`):
      - `-1` (`EraTag.ERA_ABSENT`): absent -> `False`
      - `0` (`EraTag.STALE_PIT`, carried-forward valid PIT value): LIVE -> `True` when
        `include_stale_pit=True` (except columns marked in `event_col_mask`, which require `+1`)
      - `+1` (`EraTag.OBSERVED` / fresh release): LIVE -> `True`
      - Any integer outside `{-1, 0, +1}`: rejected fail-closed with `ValueError`!
    """
    if not isinstance(mask, Tensor):
        raise TypeError(f"mask must be a torch.Tensor or None, got {type(mask).__name__}")
    if squeeze_2d:
        if (
            mask.ndim != 2
            or int(mask.shape[0]) != n_assets
            or int(mask.shape[1]) not in (1, n_feat)
        ):
            raise ValueError(
                f"mask shape {tuple(mask.shape)} incompatible with 2D x shape "
                f"{x_shape}; expected (N, F) or (N, 1)"
            )
        m3 = mask.unsqueeze(0)
    else:
        if (
            mask.ndim != 3
            or int(mask.shape[0]) != t_len
            or int(mask.shape[1]) != n_assets
            or int(mask.shape[2]) not in (1, n_feat)
        ):
            raise ValueError(
                f"mask shape {tuple(mask.shape)} incompatible with 3D x shape "
                f"{x_shape}; expected (T, N, F) or (T, N, 1)"
            )
        m3 = mask
    m3 = m3.to(device=device)
    if m3.dtype == torch.bool:
        return m3
    if m3.is_floating_point():
        if m3.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION: float mask must be FP32/FP64, got {m3.dtype}"
            )
        return torch.isfinite(m3) & (m3 > 0.5)
    if m3.dtype == torch.uint8:
        if validate_mask and m3.numel() > 0 and not _is_cuda_capturing(device):
            if bool((m3 > 1).any().item()):
                raise ValueError(
                    "INVALID_ERA_TAG_MASK: uint8 binary mask must contain values in {0, 1}"
                )
        return m3 > 0
    if m3.dtype in _SIGNED_INT_TORCH_DTYPES:
        if validate_mask and m3.numel() > 0 and not _is_cuda_capturing(device):
            if bool(((m3 < -1) | (m3 > 1)).any().item()):
                raise ValueError(
                    "INVALID_ERA_TAG_MASK: signed integer mask must contain strictly tri-state "
                    "EraTag values in {-1, 0, +1} (ERA_ABSENT=-1, STALE_PIT=0, FRESH=+1)"
                )
        m_bool = (m3 >= 0) if include_stale_pit else (m3 > 0)
        if event_col_mask is not None and include_stale_pit:
            if not isinstance(event_col_mask, Tensor) or event_col_mask.dtype != torch.bool:
                raise TypeError("event_col_mask must be a 1D torch.bool Tensor")
            if event_col_mask.ndim != 1 or int(event_col_mask.shape[0]) != n_feat:
                raise ValueError(
                    f"event_col_mask shape {tuple(event_col_mask.shape)} != ({n_feat},)"
                )
            ev = event_col_mask.to(device=device).view(1, 1, n_feat)
            m_bool = torch.where(ev, m3 > 0, m_bool.expand(t_len, n_assets, n_feat))
        return m_bool
    raise TypeError(
        f"INVALID_ERA_TAG_MASK: unsupported mask dtype={m3.dtype}; expected bool, float, uint8, "
        "or signed integer tri-state EraTag"
    )


def fm8_partitioned_gaussian_rank_features(
    x: Tensor,
    *,
    fm8_partition_ids: Tensor | None,
    mask: Tensor | None = None,
    clip_val: float = 8.0,
    active_cols: Tensor | None = None,
    include_stale_pit: bool = True,
    validate_mask: bool = True,
    event_col_mask: Tensor | None = None,
    already_rank_gauss: bool = False,
    use_fused_kernel: bool | None = None,
) -> Tensor:
    """Zero-host-sync FM-8-partitioned cross-sectional Gaussian ranks (0.000e+00 bleed).

    Uses an exact 64-bit integer composite key ``part_idx * (N + 1) + global_tie_rank`` so:
      - Arbitrary int64 partition IDs (e.g. ``{17, 35, 52}`` or ``{0, 1, 2}``) are strictly isolated
        with literal ``0.000e+00`` cross-market bleed (even under ``±1e30``/``NaN``/exact ties);
      - Signed integer tri-state ``EraTag`` masks strictly enforce ``{-1, 0, +1}`` and treat
        ``EraTag.STALE_PIT == 0`` as LIVE active data (``m3 >= 0``, matching ``3C`` ``t > -1``)
        when ``include_stale_pit=True`` (``C4-LEARN-P1-1``);
      - Single-pass guard ``already_rank_gauss=True`` prevents double Rank-Gauss dispersion erasure
        (``C4-LEARN-P2-1``);
      - Single-partition inputs match ``gaussian_rank_features`` bit-for-bit.
    """
    if not isinstance(x, Tensor):
        raise TypeError(f"Expected torch.Tensor for x, got {type(x).__name__}")
    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D [N, F] or 3D [T, N, F] tensor; got ndim={x.ndim}")
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION: fm8_partitioned_gaussian_rank_features got {x.dtype}"
        )
    if not isinstance(include_stale_pit, bool):
        raise TypeError(f"include_stale_pit must be bool, got {type(include_stale_pit).__name__}")
    if not isinstance(validate_mask, bool):
        raise TypeError(f"validate_mask must be bool, got {type(validate_mask).__name__}")
    if type(already_rank_gauss) is not bool:
        raise TypeError(f"already_rank_gauss must be bool, got {type(already_rank_gauss).__name__}")
    if use_fused_kernel is not None and type(use_fused_kernel) is not bool:
        raise TypeError(
            f"use_fused_kernel must be strict bool or None, got {type(use_fused_kernel).__name__}"
        )
    _assert_positive_finite_float(clip_val, "clip_val")
    squeeze_2d = x.ndim == 2
    x3 = x.unsqueeze(0) if squeeze_2d else x
    t_len, n_assets, n_feat = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
    m_bool_3: Tensor | None = None
    if mask is not None:
        m_bool_3 = _coerce_tristate_or_bool_mask_3d(
            mask,
            t_len=t_len,
            n_assets=n_assets,
            n_feat=n_feat,
            squeeze_2d=squeeze_2d,
            x_shape=tuple(x.shape),
            device=x3.device,
            include_stale_pit=include_stale_pit,
            validate_mask=validate_mask,
            event_col_mask=event_col_mask,
        )

    if already_rank_gauss:
        if fm8_partition_ids is not None:
            if not isinstance(fm8_partition_ids, Tensor) or fm8_partition_ids.dtype not in (
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
            ):
                raise TypeError(
                    "fm8_partition_ids must be an integer torch.Tensor (not float/bool)"
                )
            if fm8_partition_ids.ndim == 1:
                if int(fm8_partition_ids.shape[0]) != n_assets:
                    raise ValueError(
                        f"fm8_partition_ids length {fm8_partition_ids.shape[0]} != N={n_assets}"
                    )
            elif not (
                fm8_partition_ids.ndim == 2 and tuple(fm8_partition_ids.shape) == (t_len, n_assets)
            ):
                raise ValueError(
                    f"fm8_partition_ids shape {tuple(fm8_partition_ids.shape)} incompatible with "
                    f"(T={t_len}, N={n_assets})"
                )
        pres = torch.isfinite(x3)
        if m_bool_3 is not None:
            pres = pres & m_bool_3
        clamped = torch.where(pres, x3.clamp(-float(clip_val), float(clip_val)), 0.0)
        if active_cols is not None:
            c_idx = active_cols.to(device=x3.device, dtype=torch.long).reshape(-1)
            out_skip = torch.zeros_like(x3)
            if c_idx.numel() > 0:
                out_skip.index_copy_(2, c_idx, clamped.index_select(2, c_idx))
        else:
            out_skip = clamped
        return out_skip.squeeze(0) if squeeze_2d else out_skip

    if fm8_partition_ids is None:
        norm_mask = (
            (m_bool_3.squeeze(0) if squeeze_2d else m_bool_3) if m_bool_3 is not None else None
        )
        return gaussian_rank_features(x, mask=norm_mask, clip_val=clip_val, active_cols=active_cols)
    if not isinstance(fm8_partition_ids, Tensor) or fm8_partition_ids.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise TypeError("fm8_partition_ids must be an integer torch.Tensor (not float/bool)")

    if n_assets == 0:
        out_empty = torch.zeros_like(x3)
        return out_empty.squeeze(0) if squeeze_2d else out_empty

    if fm8_partition_ids.ndim == 1:
        if int(fm8_partition_ids.shape[0]) != n_assets:
            raise ValueError(
                f"fm8_partition_ids length {fm8_partition_ids.shape[0]} != N={n_assets}"
            )
        p_t1n = fm8_partition_ids.to(device=x3.device, dtype=torch.int64).view(1, 1, n_assets)
        p_t1n = p_t1n.expand(t_len, 1, n_assets).contiguous()
    elif fm8_partition_ids.ndim == 2 and tuple(fm8_partition_ids.shape) == (t_len, n_assets):
        p_t1n = fm8_partition_ids.to(device=x3.device, dtype=torch.int64).unsqueeze(1).contiguous()
    else:
        raise ValueError(
            f"fm8_partition_ids shape {tuple(fm8_partition_ids.shape)} incompatible with "
            f"(T={t_len}, N={n_assets})"
        )

    calc_dtype = torch.float64 if x3.dtype == torch.float64 else torch.float32
    vals = x3.to(dtype=calc_dtype)
    present = torch.isfinite(vals)
    if m_bool_3 is not None:
        present = present & m_bool_3

    col_idx: Tensor | None = None
    if active_cols is not None:
        col_idx = active_cols.to(device=vals.device, dtype=torch.long).reshape(-1)
        if col_idx.numel() == 0:
            out_zero = torch.zeros_like(x3)
            return out_zero.squeeze(0) if squeeze_2d else out_zero
        vals_work = vals.index_select(2, col_idx)
        pres_work = present.index_select(2, col_idx)
    else:
        vals_work = vals
        pres_work = present

    # Certified FE-1 kernel wiring: Hazen plotting_alpha=0.5 + nonfinite_policy="quarantine"
    # (note: kernel's actual NonFinitePolicy enum is ("raise", "quarantine"), where "quarantine"
    # masks non-finite entries identically to eff_valid & is_fin). Remap arbitrary signed int64
    # IDs (including negative fuzz IDs) to non-negative dense starts so <= -1 never drops rows.
    can_fuse_fe1 = (
        use_fused_kernel is not False
        and (x3.device.type == "cuda" or use_fused_kernel is True)
        and x3.dtype == torch.float32
        and int(vals_work.shape[-1]) > 0
    )
    if can_fuse_fe1:
        from mars_titan.v15.kernels.triton_v15_fe_and_targets import fm8_isolated_rank_gauss_fp32

        p_sorted_fe1 = p_t1n.sort(dim=-1).values
        part_nonneg_tn = torch.searchsorted(p_sorted_fe1, p_t1n, right=False).squeeze(1)
        out_work = fm8_isolated_rank_gauss_fp32(
            vals_work.contiguous(),
            part_nonneg_tn.contiguous(),
            decision_ts_ns=None,
            valid_mask=pres_work.contiguous(),
            plotting_alpha=0.5,
            clip_val=float(clip_val),
            nonfinite_policy="quarantine",
        )
        if col_idx is not None:
            out = torch.zeros_like(x3)
            out.index_copy_(2, col_idx, out_work)
        else:
            out = out_work
        return out.squeeze(0) if squeeze_2d else out

    # Move asset axis N to last dim: [T, F_act, N]
    vals_tfn = vals_work.transpose(1, 2).contiguous()
    pres_tfn = pres_work.transpose(1, 2).contiguous()
    masked = torch.where(pres_tfn, vals_tfn, float("inf"))
    ordered = masked.sort(dim=-1).values
    g_rank = torch.searchsorted(ordered, masked, right=False)
    g_rank = torch.where(pres_tfn, g_rank, n_assets)

    p_sorted = p_t1n.sort(dim=-1).values
    part_idx = torch.searchsorted(p_sorted, p_t1n, right=False)  # [T, 1, N] exact partition start
    stride = n_assets + 1
    key = part_idx * stride + g_rank  # [T, F_act, N] exact int64 composite key
    key_ordered = key.sort(dim=-1).values
    p_start = part_idx.expand_as(key)
    absent_key = (part_idx * stride + n_assets).expand_as(key).contiguous()
    valid_end = torch.searchsorted(key_ordered, absent_key, right=False)
    count = (valid_end - p_start).to(calc_dtype).clamp_min(1.0)
    lower_in_p = torch.searchsorted(key_ordered, key, right=False) - p_start
    upper_in_p = torch.searchsorted(key_ordered, key, right=True) - p_start
    rank = (lower_in_p + upper_in_p + 1).to(calc_dtype) * 0.5
    prob = (rank - 0.5) / count
    safe_prob = torch.where(pres_tfn, prob, 0.5)
    gauss = torch.special.ndtri(safe_prob).clamp_(-float(clip_val), float(clip_val))
    gauss = torch.where(pres_tfn, gauss, 0.0)
    out_work = gauss.transpose(1, 2).to(dtype=x.dtype)
    if col_idx is not None:
        out = torch.zeros_like(x3)
        out.index_copy_(2, col_idx, out_work)
    else:
        out = out_work
    return out.squeeze(0) if squeeze_2d else out


def _validate_fm8_part_idx_1d(
    fm8_partition_ids: Tensor, n_assets: int, device: torch.device
) -> Tensor:
    """Zero-host-sync mapping of arbitrary int64 FM-8 partition IDs `[N]` -> start indices `[N]`."""
    if not isinstance(fm8_partition_ids, Tensor) or fm8_partition_ids.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise TypeError("fm8_partition_ids must be an integer torch.Tensor (not float/bool)")
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != n_assets:
        raise ValueError(
            f"fm8_partition_ids shape {tuple(fm8_partition_ids.shape)} != ({n_assets},)"
        )
    p = fm8_partition_ids.to(device=device, dtype=torch.int64).contiguous()
    p_sorted = p.sort(dim=0).values
    return torch.searchsorted(p_sorted, p, right=False)


def fm8_partitioned_weighted_mean(
    x: Tensor,
    weights: Tensor,
    *,
    fm8_partition_ids: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Zero-host-sync FM-8-partitioned weighted mean (`0.000e+00` cross-market bleed).

    Accepts `x` of shape `[N]` or `[N, C]` and non-negative `weights` of shape `[N]` or `[N, 1]`
    (or `[N, C]`). Returns per-row partition mean with exact same shape & dtype as `x`.
    """
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION: fm8_partitioned_weighted_mean got x.dtype={x.dtype}"
        )
    if weights.is_floating_point() and weights.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            "STRICT_FP32_POLICY_VIOLATION: fm8_partitioned_weighted_mean got "
            f"weights.dtype={weights.dtype}"
        )
    squeeze_1d = x.ndim == 1
    x2 = x.unsqueeze(-1) if squeeze_1d else x
    if x2.ndim != 2:
        raise ValueError(f"Expected 1D [N] or 2D [N, C] tensor, got ndim={x.ndim}")
    n_assets, n_cols = int(x2.shape[0]), int(x2.shape[1])
    if n_assets == 0:
        return torch.zeros_like(x)
    part_idx = _validate_fm8_part_idx_1d(fm8_partition_ids, n_assets, x2.device)
    w2 = weights.unsqueeze(-1) if weights.ndim == 1 else weights
    w2 = w2.to(device=x2.device, dtype=torch.float64).expand(n_assets, n_cols)
    x64 = torch.where(torch.isfinite(x2), x2.to(dtype=torch.float64), 0.0)
    w_safe = torch.where(torch.isfinite(x2) & torch.isfinite(w2) & (w2 > 0.0), w2, 0.0)
    idx2 = part_idx.unsqueeze(-1).expand(n_assets, n_cols)
    sum_w = torch.zeros((n_assets, n_cols), device=x2.device, dtype=torch.float64).scatter_add(
        0, idx2, w_safe
    )
    sum_xw = torch.zeros((n_assets, n_cols), device=x2.device, dtype=torch.float64).scatter_add(
        0, idx2, x64 * w_safe
    )
    mu_p = sum_xw / sum_w.clamp_min(float(eps))
    out = mu_p.gather(0, idx2).to(dtype=x.dtype)
    return out.squeeze(-1) if squeeze_1d else out


def fm8_partitioned_zscore_clip(
    x: Tensor,
    *,
    fm8_partition_ids: Tensor,
    mask: Tensor | None = None,
    clip_val: float = 8.0,
    eps: float = 1e-6,
) -> Tensor:
    """Zero-host-sync FM-8-partitioned cross-sectional z-score + clip (`0.000e+00` bleed)."""
    _assert_positive_finite_float(clip_val, "clip_val")
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION: fm8_partitioned_zscore_clip got dtype={x.dtype}"
        )
    squeeze_1d = x.ndim == 1
    x2 = x.unsqueeze(-1) if squeeze_1d else x
    if x2.ndim != 2:
        raise ValueError(f"Expected 1D [N] or 2D [N, F] tensor, got ndim={x.ndim}")
    n_assets, n_cols = int(x2.shape[0]), int(x2.shape[1])
    if n_assets == 0:
        return torch.zeros_like(x)
    part_idx = _validate_fm8_part_idx_1d(fm8_partition_ids, n_assets, x2.device)
    valid = torch.isfinite(x2)
    if mask is not None:
        if not isinstance(mask, Tensor):
            raise TypeError(f"mask must be a torch.Tensor or None, got {type(mask).__name__}")
        if squeeze_1d:
            if mask.ndim == 1 and int(mask.shape[0]) == n_assets:
                m2 = mask.unsqueeze(-1)
            elif mask.ndim == 2 and tuple(mask.shape) == (n_assets, 1):
                m2 = mask
            else:
                raise ValueError(
                    f"mask shape {tuple(mask.shape)} incompatible with 1D x shape ({n_assets},)"
                )
        else:
            if (
                mask.ndim != 2
                or int(mask.shape[0]) != n_assets
                or int(mask.shape[1]) not in (1, n_cols)
            ):
                raise ValueError(
                    f"mask shape {tuple(mask.shape)} incompatible with 2D x shape "
                    f"{tuple(x.shape)}; expected (N, F) or (N, 1)"
                )
            m2 = mask
        m2 = m2.to(device=x2.device)
        m_bool = (
            m2
            if m2.dtype == torch.bool
            else ((torch.isfinite(m2) & (m2 > 0.5)) if m2.is_floating_point() else (m2 > 0))
        )
        valid = valid & m_bool.expand(n_assets, n_cols)
    x64 = torch.where(valid, x2.to(dtype=torch.float64), 0.0)
    w = valid.to(dtype=torch.float64)
    idx2 = part_idx.unsqueeze(-1).expand(n_assets, n_cols)
    cnt = torch.zeros((n_assets, n_cols), device=x2.device, dtype=torch.float64).scatter_add(
        0, idx2, w
    )
    sum_x = torch.zeros((n_assets, n_cols), device=x2.device, dtype=torch.float64).scatter_add(
        0, idx2, x64
    )
    mu = (sum_x / cnt.clamp_min(1.0)).gather(0, idx2)
    diff = torch.where(valid, x64 - mu, 0.0)
    sum_d2 = torch.zeros((n_assets, n_cols), device=x2.device, dtype=torch.float64).scatter_add(
        0, idx2, diff * diff
    )
    cnt_i = cnt.gather(0, idx2)
    var = sum_d2.gather(0, idx2) / cnt_i.clamp_min(1.0)
    sd = torch.sqrt(var + float(eps) * float(eps))
    z = torch.where(
        valid & (cnt_i > 1.0), (diff / sd).clamp(-float(clip_val), float(clip_val)), 0.0
    )
    out = z.to(dtype=x.dtype)
    return out.squeeze(-1) if squeeze_1d else out


def fm8_partitioned_median_and_mad(
    x: Tensor,
    *,
    fm8_partition_ids: Tensor,
    mask: Tensor | None = None,
    mad_scale: float = 1.4826,
) -> tuple[Tensor, Tensor]:
    """Zero-host-sync FM-8-partitioned midpoint median & scaled MAD (`0.000e+00` bleed)."""
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION: fm8_partitioned_median_and_mad got dtype={x.dtype}"
        )
    squeeze_1d = x.ndim == 1
    x2 = x.unsqueeze(-1) if squeeze_1d else x
    if x2.ndim != 2:
        raise ValueError(f"Expected 1D [N] or 2D [N, F] tensor, got ndim={x.ndim}")
    n_assets, n_cols = int(x2.shape[0]), int(x2.shape[1])
    if n_assets == 0:
        z = torch.zeros_like(x)
        return z, z
    part_idx = _validate_fm8_part_idx_1d(fm8_partition_ids, n_assets, x2.device)
    valid = torch.isfinite(x2)
    if mask is not None:
        if not isinstance(mask, Tensor):
            raise TypeError(f"mask must be a torch.Tensor or None, got {type(mask).__name__}")
        if squeeze_1d:
            if mask.ndim == 1 and int(mask.shape[0]) == n_assets:
                m2 = mask.unsqueeze(-1)
            elif mask.ndim == 2 and tuple(mask.shape) == (n_assets, 1):
                m2 = mask
            else:
                raise ValueError(
                    f"mask shape {tuple(mask.shape)} incompatible with 1D x shape ({n_assets},)"
                )
        else:
            if (
                mask.ndim != 2
                or int(mask.shape[0]) != n_assets
                or int(mask.shape[1]) not in (1, n_cols)
            ):
                raise ValueError(
                    f"mask shape {tuple(mask.shape)} incompatible with 2D x shape "
                    f"{tuple(x.shape)}; expected (N, F) or (N, 1)"
                )
            m2 = mask
        m2 = m2.to(device=x2.device)
        m_bool = (
            m2
            if m2.dtype == torch.bool
            else ((torch.isfinite(m2) & (m2 > 0.5)) if m2.is_floating_point() else (m2 > 0))
        )
        valid = valid & m_bool.expand(n_assets, n_cols)

    # Hoist loop-invariant FM-8 bucket bounds `(p_nf, part_valid_key, lo, hi, has_v)` once across
    # `med` and `mad`. `part_valid_key = (p_nf << 1) - valid_i64` strictly orders valid rows
    # (`2p - 1`) before invalid rows (`2p`) within each partition `p` even when `dev_safe = +inf`.
    p_nf = part_idx.unsqueeze(-1).expand(n_assets, n_cols)
    valid_i64 = valid.to(torch.int64)
    part_valid_key = (p_nf << 1) - valid_i64
    cnt_nf = torch.zeros((n_assets, n_cols), dtype=torch.int64, device=x2.device).scatter_add(
        0, p_nf, valid_i64
    )
    n_v_raw = cnt_nf.gather(0, p_nf)
    has_v = n_v_raw > 0
    n_v = n_v_raw.clamp_min(1)
    lo = p_nf + ((n_v - 1) >> 1)
    hi = p_nf + (n_v >> 1)
    zero_s = torch.zeros((), dtype=x2.dtype, device=x2.device)
    inf_s = torch.full((), float("inf"), dtype=x2.dtype, device=x2.device)

    def _seg_median(vals_safe: Tensor) -> Tensor:
        masked = torch.where(valid, vals_safe.detach(), inf_s)
        val_order = torch.argsort(masked, dim=0, stable=True)
        part_order = torch.argsort(part_valid_key.gather(0, val_order), dim=0, stable=True)
        order = val_order.gather(0, part_order)
        vals_sorted = vals_safe.gather(0, order)
        med_raw = 0.5 * (vals_sorted.gather(0, lo) + vals_sorted.gather(0, hi))
        return torch.where(has_v, med_raw, zero_s)

    x_safe = torch.where(valid, x2, zero_s)
    med = _seg_median(x_safe)
    dev_safe = torch.where(valid, (x_safe - med).abs(), zero_s)
    mad = _seg_median(dev_safe) * float(mad_scale)
    if squeeze_1d:
        return med.squeeze(-1), mad.squeeze(-1)
    return med, mad


def fm8_causal_log_dispersion(
    x: Tensor,
    *,
    fm8_partition_ids: Tensor,
    mask: Tensor | None = None,
    prev_ema_state: Mapping[str, Tensor] | None = None,
    ema_beta: float = 1.0 / 63.0,
    eps: float = 1e-8,
    clip_val: float = 4.0,
    include_stale_pit: bool = True,
    validate_mask: bool = True,
    return_state: bool = False,
) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
    """Causal per-FM-8-partition cross-sectional log-dispersion companion (`C4-LEARN-P2-1`).

    Preserves the calm-vs-crisis cross-sectional dispersion erased by Rank-Gauss:
      ``D_{p,t,f} = median_{i in p} |x_{i,t,f} - median_{j in p} x_{j,t,f}|``
      ``s_{p,t,f} = clip(ln((D_{p,t,f} + eps) / (ema_{p,t-1,f} + eps)), -clip_val, +clip_val)``
    with strictly lagged per-partition EMA
    ``ema_{p,t,f} = (1 - beta)*ema_{p,t-1,f} + beta*D_{p,t,f}``
    (``s_{p,0,f} = 0.0`` on warmup). Guarantees literal ``0.000e+00`` future peek and
    ``0.000e+00`` cross-market FM-8 bleed across 2D ``[N, F]`` and 3D ``[T, N, F]`` inputs.
    """
    if not isinstance(x, Tensor):
        raise TypeError(f"Expected torch.Tensor for x, got {type(x).__name__}")
    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D [N, F] or 3D [T, N, F] tensor; got ndim={x.ndim}")
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION: fm8_causal_log_dispersion got dtype={x.dtype}"
        )
    if not isinstance(include_stale_pit, bool):
        raise TypeError(f"include_stale_pit must be bool, got {type(include_stale_pit).__name__}")
    if not isinstance(validate_mask, bool):
        raise TypeError(f"validate_mask must be bool, got {type(validate_mask).__name__}")
    if not isinstance(return_state, bool):
        raise TypeError(f"return_state must be bool, got {type(return_state).__name__}")
    if (
        isinstance(ema_beta, (bool, np.bool_))
        or not isinstance(ema_beta, (int, float, np.integer, np.floating))
        or not math.isfinite(float(ema_beta))
        or not (0.0 < float(ema_beta) <= 1.0)
    ):
        raise ValueError(f"ema_beta must be finite in (0, 1], got {ema_beta!r}")
    eps_f = _assert_positive_finite_float(eps, "eps")
    clip_f = _assert_positive_finite_float(clip_val, "clip_val")
    beta_f = float(ema_beta)

    squeeze_2d = x.ndim == 2
    x3 = x.unsqueeze(0) if squeeze_2d else x
    t_len, n_assets, n_feat = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
    dev = x3.device

    if not isinstance(fm8_partition_ids, Tensor) or fm8_partition_ids.dtype not in (
        _SIGNED_INT_TORCH_DTYPES
    ):
        raise TypeError(
            "fm8_partition_ids must be a signed integer torch.Tensor (no uint8/float/bool)"
        )
    if fm8_partition_ids.ndim == 1:
        if int(fm8_partition_ids.shape[0]) != n_assets:
            raise ValueError(
                f"fm8_partition_ids length {fm8_partition_ids.shape[0]} != N={n_assets}"
            )
        p_tn = (
            fm8_partition_ids.to(device=dev, dtype=torch.long).unsqueeze(0).expand(t_len, n_assets)
        )
    elif fm8_partition_ids.ndim == 2 and tuple(fm8_partition_ids.shape) == (t_len, n_assets):
        p_tn = fm8_partition_ids.to(device=dev, dtype=torch.long)
    else:
        raise ValueError(
            f"fm8_partition_ids shape {tuple(fm8_partition_ids.shape)} incompatible with "
            f"(T={t_len}, N={n_assets})"
        )

    legal_lut = _get_legal_fm8_lut(dev)
    if validate_mask and p_tn.numel() > 0 and not _is_cuda_capturing(dev):
        in_rng_all = (p_tn >= 0) & (p_tn < _FM8_LUT_SIZE)
        p_idx_all = torch.where(in_rng_all, p_tn, torch.zeros_like(p_tn))
        is_legal_all = in_rng_all & legal_lut[p_idx_all]
        if bool(((~is_legal_all) & (p_tn != -1)).any().item()):
            raise ValueError(
                "ILLEGAL_FM8_PARTITION_ID: fm8_partition_ids must contain canonical FM-8 "
                f"codes {sorted(LEGAL_FM8_PARTITION_IDS)} or -1 padding"
            )

    m_bool_3: Tensor | None = None
    if mask is not None:
        m_bool_3 = _coerce_tristate_or_bool_mask_3d(
            mask,
            t_len=t_len,
            n_assets=n_assets,
            n_feat=n_feat,
            squeeze_2d=squeeze_2d,
            x_shape=tuple(x.shape),
            device=dev,
            include_stale_pit=include_stale_pit,
            validate_mask=validate_mask,
        )

    if prev_ema_state is not None:
        if not isinstance(prev_ema_state, Mapping):
            raise TypeError(
                f"prev_ema_state must be a Mapping or None, got {type(prev_ema_state).__name__}"
            )
        ema_prev_raw = prev_ema_state.get("ema")
        init_prev_raw = prev_ema_state.get("initialized")
        if (
            not isinstance(ema_prev_raw, Tensor)
            or not isinstance(init_prev_raw, Tensor)
            or tuple(ema_prev_raw.shape) != (_FM8_LUT_SIZE, n_feat)
            or tuple(init_prev_raw.shape) != (_FM8_LUT_SIZE, n_feat)
        ):
            raise ValueError(
                "prev_ema_state must contain 'ema' and 'initialized' tensors of shape "
                f"({_FM8_LUT_SIZE}, {n_feat})"
            )
        if ema_prev_raw.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION: prev_ema_state['ema'] got {ema_prev_raw.dtype}"
            )
        if init_prev_raw.dtype != torch.bool:
            raise TypeError(
                f"prev_ema_state['initialized'] must be torch.bool, got {init_prev_raw.dtype}"
            )
        ema_buf = ema_prev_raw.to(device=dev, dtype=torch.float64).clone()
        init_buf = init_prev_raw.to(device=dev, dtype=torch.bool).clone()
        ema_ok = torch.isfinite(ema_buf) & (ema_buf >= 0.0)
        if validate_mask and ema_buf.numel() > 0 and not _is_cuda_capturing(dev):
            if bool((~ema_ok).any().item()):
                raise ValueError(
                    "INVALID_EMA_STATE: prev_ema_state['ema'] must be finite and >= 0.0"
                )
        ema_buf = torch.where(ema_ok, ema_buf, torch.zeros_like(ema_buf))
        init_buf = init_buf & ema_ok
    else:
        ema_buf = torch.zeros((_FM8_LUT_SIZE, n_feat), device=dev, dtype=torch.float64)
        init_buf = torch.zeros((_FM8_LUT_SIZE, n_feat), device=dev, dtype=torch.bool)

    if t_len == 0 or n_assets == 0 or n_feat == 0:
        out_empty = torch.zeros_like(x)
        if return_state:
            return out_empty, {"ema": ema_buf, "initialized": init_buf}
        return out_empty

    out_steps: list[Tensor] = []
    for t_idx in range(t_len):
        xt = x3[t_idx].to(dtype=torch.float64)  # [N, F]
        pt = p_tn[t_idx]  # [N]
        in_rng_t = (pt >= 0) & (pt < _FM8_LUT_SIZE)
        p_idx_t = torch.where(in_rng_t, pt, torch.zeros_like(pt))
        valid_p = in_rng_t & legal_lut[p_idx_t]
        p_safe = torch.where(valid_p, pt, torch.zeros_like(pt))
        vt = torch.isfinite(xt) & valid_p.unsqueeze(-1)
        if m_bool_3 is not None:
            vt = vt & m_bool_3[t_idx].expand(n_assets, n_feat)
        _, mad_nf = fm8_partitioned_median_and_mad(xt, fm8_partition_ids=pt, mask=vt, mad_scale=1.0)
        idx_nf = p_safe.unsqueeze(-1).expand(n_assets, n_feat)
        cnt_b = torch.zeros((_FM8_LUT_SIZE, n_feat), device=dev, dtype=torch.float64)
        mad_sum_b = torch.zeros((_FM8_LUT_SIZE, n_feat), device=dev, dtype=torch.float64)
        v_f64 = vt.to(dtype=torch.float64)
        cnt_b.scatter_add_(0, idx_nf, v_f64)
        mad_sum_b.scatter_add_(0, idx_nf, torch.where(vt, mad_nf, 0.0))
        has_b = cnt_b > 0.0
        disp_b = torch.where(has_b, mad_sum_b / cnt_b.clamp_min(1.0), 0.0)

        ratio_b = (disp_b + eps_f) / (ema_buf.clamp_min(0.0) + eps_f)
        log_d_b = torch.where(
            has_b & init_buf,
            torch.log(ratio_b.clamp_min(1e-300)).clamp(-clip_f, clip_f),
            0.0,
        )
        step_out = torch.where(vt, log_d_b[p_safe], 0.0).to(dtype=x.dtype)
        out_steps.append(step_out)

        with torch.no_grad():
            d_det = disp_b.detach()
            new_ema = torch.where(init_buf, (1.0 - beta_f) * ema_buf + beta_f * d_det, d_det)
            ema_buf = torch.where(has_b, new_ema, ema_buf)
            init_buf = init_buf | has_b

    out_3d = torch.stack(out_steps, dim=0)
    out = out_3d.squeeze(0) if squeeze_2d else out_3d
    if return_state:
        return out, {"ema": ema_buf, "initialized": init_buf}
    return out


def fm8_partitioned_order_stats_1d(
    x: Tensor,
    *,
    fm8_partition_ids: Tensor,
    mask: Tensor | None = None,
    n_landmarks: int = 16,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Zero-host-sync per-partition `(q25, q50, q75, mad_raw, landmarks, count)` for 1D `[N]`."""
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION: fm8_partitioned_order_stats_1d got dtype={x.dtype}"
        )
    if x.ndim != 1:
        raise ValueError(f"Expected 1D [N] tensor, got shape {tuple(x.shape)}")
    n_assets = int(x.shape[0])
    dev, dt = x.device, x.dtype
    if n_assets == 0:
        z = torch.zeros(0, device=dev, dtype=dt)
        return z, z, z, z, torch.zeros((0, n_landmarks), device=dev, dtype=dt), z
    part_idx = _validate_fm8_part_idx_1d(fm8_partition_ids, n_assets, dev)
    valid = torch.isfinite(x)
    if mask is not None:
        m = mask.to(device=dev).reshape(n_assets)
        valid = valid & (m if m.dtype == torch.bool else (m > 0))
    x_det = x.detach()
    masked = torch.where(valid, x_det, float("inf"))
    ordered = masked.sort(dim=0).values
    g_rank = torch.searchsorted(ordered, masked, right=False)
    g_rank = torch.where(valid, g_rank, n_assets)
    stride = n_assets + 1
    key = part_idx * stride + g_rank
    order = torch.argsort(key, dim=0, stable=True)
    key_sorted = key.index_select(0, order)
    vals_sorted = torch.where(valid, x_det, 0.0).index_select(0, order)
    absent_key = (part_idx * stride + n_assets).contiguous()
    valid_end = torch.searchsorted(key_sorted, absent_key, right=False)
    cnt_raw = valid_end - part_idx
    has_v = cnt_raw > 0
    n_m1 = (cnt_raw - 1).clamp_min(0)
    i25 = (part_idx + n_m1 // 4).clamp(0, n_assets - 1)
    i50 = (part_idx + n_m1 // 2).clamp(0, n_assets - 1)
    i75 = (part_idx + (n_m1 * 3) // 4).clamp(0, n_assets - 1)
    q25 = torch.where(has_v, vals_sorted.index_select(0, i25), 0.0)
    q50 = torch.where(has_v, vals_sorted.index_select(0, i50), 0.0)
    q75 = torch.where(has_v, vals_sorted.index_select(0, i75), 0.0)
    _, mad_raw = fm8_partitioned_median_and_mad(
        torch.where(valid, x_det, 0.0),
        fm8_partition_ids=fm8_partition_ids,
        mask=valid,
        mad_scale=1.4826,
    )
    steps = torch.linspace(0.0, 1.0, int(n_landmarks), device=dev, dtype=torch.float64)
    lm_off = (n_m1.to(dtype=torch.float64).unsqueeze(-1) * steps.unsqueeze(0)).round().long()
    lm_idx = (part_idx.unsqueeze(-1) + lm_off).clamp(0, n_assets - 1)
    landmarks = vals_sorted.index_select(0, lm_idx.reshape(-1)).reshape(n_assets, int(n_landmarks))
    landmarks = torch.where(has_v.unsqueeze(-1), landmarks, 0.0)
    return q25, q50, q75, mad_raw, landmarks, cnt_raw.to(dtype=dt)


def _coerce_ks_for_runtime_engine(
    coupling: Any,
    context: Any | None,
    *,
    require_caller_clock: bool = True,
    n_assets: int | None = None,
) -> V15KillSwitchSignal | None:
    """Coerce `context.killswitch_signal` fail-closed (supports `Mapping`, 1D `(N,)` clocks)."""
    if context is None:
        return None
    ks_raw = getattr(context, "killswitch_signal", None)
    if ks_raw is None:
        return None
    as_of = getattr(context, "as_of_ts_ns", None)
    expected_prefix: tuple[int, ...] | None = None
    if isinstance(as_of, Tensor) and as_of.ndim == 1 and n_assets is not None:
        expected_prefix = (int(n_assets),)
    sig = coerce_killswitch_signal(
        ks_raw,
        data_mode=getattr(coupling, "data_mode", DataMode.MODE_A_PRE2024),
        caller_as_of_ts_ns=as_of,
        require_caller_clock=require_caller_clock,
        expected_prefix=expected_prefix,
        allow_empty_caller_clock=(n_assets == 0),
    )
    if not sig.enabled or sig.is_timeless_default:
        return None
    return sig


def resolve_v15_ttt_scales(
    coupling: Any | None,
    context: Any | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
    n_assets: int | None = None,
    require_caller_clock: bool = True,
) -> tuple[bool, Tensor, Tensor, Tensor, V15KillSwitchSignal | None]:
    """Unified KillSwitch TTT-scale resolver (`(active, lr_s, mom_s, frozen, sig)`).

    Honors `coupling.enabled`, `context.enabled`, `modulate_ttt_write` per-hook flag,
    `sig.enabled`, `sig.is_timeless_default`, `Mapping`/`dict` signals, scalar & 1D `(N,)`
    tensors/clocks, returning device tensors without `float(tensor)` casts in caller loops.
    Note: fail-closed finiteness/clock bounds validation inside `coerce_killswitch_signal`
    performs an intentional `.item()` sync on CUDA tensors when a KillSwitch signal is active.
    """
    one = torch.ones((), device=device, dtype=dtype)
    false_t = torch.zeros((), device=device, dtype=torch.bool)
    if not is_v15_coupling_active(coupling, context):
        return False, one, one, false_t, None
    ctx_en = getattr(context, "enabled", None) if context is not None else None
    hook_fn = getattr(coupling, "_hook_active", None)
    if callable(hook_fn) and not bool(hook_fn("modulate_ttt_write", context_enabled=ctx_en)):
        return False, one, one, false_t, None
    sig = _coerce_ks_for_runtime_engine(
        coupling, context, require_caller_clock=require_caller_clock, n_assets=n_assets
    )
    if sig is None:
        return False, one, one, false_t, None

    def _to_dev_tensor(val: float | Tensor, name: str) -> Tensor:
        if isinstance(val, Tensor):
            t = val.to(device=device, dtype=dtype)
            if t.ndim > 1:
                raise ValueError(f"{name} expected scalar or 1D (N,) tensor, got {tuple(t.shape)}")
            if t.ndim == 1 and n_assets is not None and int(t.shape[0]) not in (1, int(n_assets)):
                raise ValueError(
                    f"{name} shape {tuple(t.shape)} incompatible with n_assets={n_assets}"
                )
            return t
        return torch.full((), float(val), device=device, dtype=dtype)

    lr_t = _to_dev_tensor(sig.ttt_lr_scale, "ttt_lr_scale")
    mom_t = _to_dev_tensor(sig.ttt_momentum_scale, "ttt_momentum_scale")
    frozen_t = lr_t == 0.0
    return True, lr_t, mom_t, frozen_t, sig


def resolve_v15_gross_cap(
    coupling: Any | None,
    context: Any | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
    n_assets: int | None = None,
    require_caller_clock: bool = True,
) -> Tensor | None:
    """Resolve active KillSwitch `gross_exposure_cap` as a scalar device tensor (or `None`)."""
    if not is_v15_coupling_active(coupling, context):
        return None
    sig = _coerce_ks_for_runtime_engine(
        coupling, context, require_caller_clock=require_caller_clock, n_assets=n_assets
    )
    if sig is None:
        return None
    cap = sig.gross_exposure_cap
    if isinstance(cap, Tensor):
        cap_t = cap.to(device=device, dtype=dtype)
        if cap_t.numel() == 0:
            return None
        return cap_t.amin().clamp(0.0, 1.0)
    return torch.full((), max(0.0, min(1.0, float(cap))), device=device, dtype=dtype)


def titans_mac_qknorm_attention(
    packed: Tensor,
    attention: nn.MultiheadAttention,
    *,
    heads: int,
    attn_mask: Tensor | None,
    eps: float = 1e-6,
) -> Tensor:
    """Pure IEEE FP32/FP64 ``fp64_safe_rmsnorm`` QK-Norm attention for ``TitansMAC`` (#2243).

    Bounds attention logits to ``<= sqrt(head_dim)`` even under ``18σ`` tail shocks without
    adding extra parameters to ``TitansMAC`` (preserving 100% V14 state-dict compatibility).
    ``attn_mask`` follows ``nn.MultiheadAttention`` convention (``True`` = masked out, or `None`).
    Note: raw `float32` value-projection backward can overflow near `FLT_MAX` (`~1e38`); tested
    finite through `1e35`.
    """
    assert_v15_strict_fp32_runtime(packed, module=attention)
    if isinstance(heads, bool) or not isinstance(heads, int) or heads <= 0:
        raise ValueError(f"heads must be a positive int, got {heads!r}")
    batch, seq_len, dim = int(packed.shape[0]), int(packed.shape[1]), int(packed.shape[2])
    if dim % heads != 0:
        raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
    head_dim = dim // heads
    if attention.in_proj_weight is not None:
        qkv = F.linear(packed, attention.in_proj_weight, attention.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
    else:
        q_b = attention.in_proj_bias[:dim] if attention.in_proj_bias is not None else None
        k_b = attention.in_proj_bias[dim : 2 * dim] if attention.in_proj_bias is not None else None
        v_b = attention.in_proj_bias[2 * dim :] if attention.in_proj_bias is not None else None
        q = F.linear(packed, attention.q_proj_weight, q_b)
        k = F.linear(packed, attention.k_proj_weight, k_b)
        v = F.linear(packed, attention.v_proj_weight, v_b)
    q = q.reshape(batch, seq_len, heads, head_dim).transpose(1, 2)
    k = k.reshape(batch, seq_len, heads, head_dim).transpose(1, 2)
    v = v.reshape(batch, seq_len, heads, head_dim).transpose(1, 2)
    unit_w = torch.ones(head_dim, device=packed.device, dtype=packed.dtype)
    q_n = fp64_safe_rmsnorm(q, unit_w, eps=eps).to(dtype=v.dtype)
    k_n = fp64_safe_rmsnorm(k, unit_w, eps=eps).to(dtype=v.dtype)
    sdpa_mask = (
        None if attn_mask is None else (~attn_mask if attn_mask.dtype == torch.bool else attn_mask)
    )
    attended = F.scaled_dot_product_attention(q_n, k_n, v, attn_mask=sdpa_mask, dropout_p=0.0)
    attended = attended.transpose(1, 2).reshape(batch, seq_len, dim)
    return attach_v15_strict_fp32_backward_guard(attention.out_proj(attended))


def fm8_partitioned_factor_decompose(
    h: Tensor,
    *,
    fm8_partition_ids: Tensor,
    exposures: Tensor | None = None,
    rmt_loadings: Tensor | None = None,
    ridge: float = 1e-3,
    use_128_bucket_fm8: bool = True,
) -> tuple[Tensor, Tensor]:
    """Zero-host-sync FM-8-partitioned ridge OLS factor decomposition (`0.000e+00` bleed).

    When ``use_128_bucket_fm8=True`` (``U-14`` default), accumulates into compact ``M <= 128``
    partition buckets with a ``k = 0..K-1`` column loop so no ``[N, K, D]`` temporary tensor is
    allocated (~33x VRAM cut at ``N=4096, K=32, D=4096``).
    """
    if type(use_128_bucket_fm8) is not bool:
        raise TypeError(
            f"use_128_bucket_fm8 must be strict bool, got {type(use_128_bucket_fm8).__name__}"
        )
    if h.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION: fm8_partitioned_factor_decompose got h.dtype={h.dtype}"
        )
    if exposures is not None and exposures.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            "STRICT_FP32_POLICY_VIOLATION: fm8_partitioned_factor_decompose got "
            f"exposures.dtype={exposures.dtype}"
        )
    if rmt_loadings is not None and rmt_loadings.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            "STRICT_FP32_POLICY_VIOLATION: fm8_partitioned_factor_decompose got "
            f"rmt_loadings.dtype={rmt_loadings.dtype}"
        )
    ridge_f = _assert_nonneg_finite_float(ridge, "ridge")
    n_assets, d_dim = int(h.shape[0]), int(h.shape[1])
    if n_assets == 0:
        z = torch.zeros_like(h)
        return z, z
    part_idx = _validate_fm8_part_idx_1d(fm8_partition_ids, n_assets, h.device)
    parts: list[Tensor] = []
    if (
        exposures is not None
        and int(exposures.shape[0]) == n_assets
        and int(exposures.shape[-1]) > 0
    ):
        parts.append(exposures.detach().to(device=h.device, dtype=torch.float64))
    if (
        rmt_loadings is not None
        and int(rmt_loadings.shape[0]) == n_assets
        and int(rmt_loadings.shape[-1]) > 0
    ):
        parts.append(rmt_loadings.detach().to(device=h.device, dtype=torch.float64))
    if not parts:
        ones_w = torch.ones(n_assets, device=h.device, dtype=torch.float64)
        h_sys = fm8_partitioned_weighted_mean(h, ones_w, fm8_partition_ids=fm8_partition_ids)
        return h_sys, h - h_sys
    b_raw = torch.cat(parts, dim=-1)
    b_raw = torch.where(torch.isfinite(b_raw), b_raw, 0.0)
    k_dim = int(b_raw.shape[-1])
    h64 = torch.where(torch.isfinite(h), h.to(dtype=torch.float64), 0.0)

    if use_128_bucket_fm8:
        # Zero-host-sync dense partition ranking (#2695 P2-3): 0 .item() & 0 torch.unique calls!
        # Maps arbitrary signed int64 IDs (incl. negative / 64-bit fuzz IDs) into 0..P-1.
        dev = h.device
        p64 = fm8_partition_ids.to(device=dev, dtype=torch.int64).reshape(n_assets)
        perm = torch.argsort(p64, stable=True)
        p_s = p64.index_select(0, perm)
        is_new = torch.zeros_like(p_s, dtype=torch.int64)
        if n_assets > 1:
            is_new[1:] = (p_s[1:] != p_s[:-1]).to(torch.int64)
        s_ids = torch.cumsum(is_new, dim=0)
        inv = torch.empty_like(s_ids)
        inv.scatter_(0, perm, s_ids)

        def _solve_bucketed(
            b_idx_in: Tensor, n_b: int, row_mask: Tensor | None = None
        ) -> tuple[Tensor, Tensor]:
            if row_mask is None:
                ones_1 = torch.ones((n_assets, 1), device=dev, dtype=torch.float64)
                b_in = b_raw
                h_in = h64
            else:
                rf = row_mask.to(dtype=torch.float64).unsqueeze(-1)
                ones_1 = rf
                b_in = b_raw * rf
                h_in = h64 * rf
            cnt = torch.zeros((n_b, 1), device=dev, dtype=torch.float64).index_add(
                0, b_idx_in, ones_1
            )
            b_mean_p = torch.zeros((n_b, k_dim), device=dev, dtype=torch.float64).index_add(
                0, b_idx_in, b_in
            ) / cnt.clamp_min(1.0)
            h_mean_p = torch.zeros((n_b, d_dim), device=dev, dtype=torch.float64).index_add(
                0, b_idx_in, h_in
            ) / cnt.clamp_min(1.0)
            b_mean_r = b_mean_p.index_select(0, b_idx_in)
            h_mean_r = h_mean_p.index_select(0, b_idx_in)
            b_c_r = b_in - b_mean_r if row_mask is None else (b_raw - b_mean_r) * ones_1
            h_c_r = h_in - h_mean_r if row_mask is None else (h64 - h_mean_r) * ones_1
            bb_flat = (b_c_r.unsqueeze(-1) * b_c_r.unsqueeze(-2)).reshape(n_assets, k_dim * k_dim)
            gram_p = (
                torch.zeros((n_b, k_dim * k_dim), device=dev, dtype=torch.float64)
                .index_add(0, b_idx_in, bb_flat)
                .reshape(n_b, k_dim, k_dim)
            )
            # Column loop k = 0..K-1 avoids allocating [N, K, D] temp VRAM!
            rhs_cols: list[Tensor] = []
            for k_i in range(k_dim):
                rhs_k = torch.zeros((n_b, d_dim), device=dev, dtype=torch.float64).index_add(
                    0, b_idx_in, b_c_r[:, k_i : k_i + 1] * h_c_r
                )
                rhs_cols.append(rhs_k)
            rhs_p = torch.stack(rhs_cols, dim=1)  # [n_b, K, D]
            eye_k = torch.eye(k_dim, device=dev, dtype=torch.float64).unsqueeze(0)
            coef_p, _ = torch.linalg.solve_ex(gram_p + ridge_f * eye_k, rhs_p, check_errors=False)
            h_proj = torch.zeros((n_assets, d_dim), device=dev, dtype=torch.float64)
            for k_i in range(k_dim):
                h_proj = h_proj + b_c_r[:, k_i : k_i + 1] * coef_p[:, k_i, :].index_select(
                    0, b_idx_in
                )
            h_sys64_r = h_mean_r + h_proj
            if row_mask is not None:
                h_sys64_r = torch.where(row_mask.unsqueeze(-1), h_sys64_r, h64)
            h_sys64_r = torch.where(torch.isfinite(h_sys64_r), h_sys64_r, h_mean_r)
            h_sys_r = h_sys64_r.to(dtype=h.dtype)
            return h_sys_r, h - h_sys_r

        if n_assets <= _FM8_LUT_SIZE:
            return _solve_bucketed(inv, n_assets)
        if dev.type == "cpu":
            # Synchronous CPU fast path (0 .item() syncs); falls back cleanly only if P > 128
            try:
                return _solve_bucketed(inv, _FM8_LUT_SIZE)
            except (IndexError, RuntimeError) as exc:
                if isinstance(exc, RuntimeError) and "out of bounds" not in str(exc):
                    raise
                return _solve_bucketed(inv, n_assets)
        # CUDA zero-host-sync 128-bucket path (overflow rows >= 128 masked out -> 0 bleed, 0 OOB)
        in_cap = inv < _FM8_LUT_SIZE
        return _solve_bucketed(inv.clamp(0, _FM8_LUT_SIZE - 1), _FM8_LUT_SIZE, row_mask=in_cap)

    # Legacy [N, K, D] path retained strictly for differential parity testing
    ones_1 = torch.ones((n_assets, 1), device=h.device, dtype=torch.float64)
    idx_1 = part_idx.unsqueeze(-1)
    cnt = torch.zeros((n_assets, 1), device=h.device, dtype=torch.float64).scatter_add(
        0, idx_1, ones_1
    )
    cnt_row = cnt.gather(0, idx_1).clamp_min(1.0)
    idx_k = idx_1.expand(n_assets, k_dim)
    idx_d = idx_1.expand(n_assets, d_dim)
    b_mean = (
        torch.zeros((n_assets, k_dim), device=h.device, dtype=torch.float64)
        .scatter_add(0, idx_k, b_raw)
        .gather(0, idx_k)
        / cnt_row
    )
    h_mean = (
        torch.zeros((n_assets, d_dim), device=h.device, dtype=torch.float64)
        .scatter_add(0, idx_d, h64)
        .gather(0, idx_d)
        / cnt_row
    )
    b_c = b_raw - b_mean
    h_c = h64 - h_mean
    bb_flat = (b_c.unsqueeze(-1) * b_c.unsqueeze(-2)).reshape(n_assets, k_dim * k_dim)
    bh_flat = (b_c.unsqueeze(-1) * h_c.unsqueeze(-2)).reshape(n_assets, k_dim * d_dim)
    idx_kk = idx_1.expand(n_assets, k_dim * k_dim)
    idx_kd = idx_1.expand(n_assets, k_dim * d_dim)
    gram_p = (
        torch.zeros((n_assets, k_dim * k_dim), device=h.device, dtype=torch.float64)
        .scatter_add(0, idx_kk, bb_flat)
        .reshape(n_assets, k_dim, k_dim)
    )
    rhs_p = (
        torch.zeros((n_assets, k_dim * d_dim), device=h.device, dtype=torch.float64)
        .scatter_add(0, idx_kd, bh_flat)
        .reshape(n_assets, k_dim, d_dim)
    )
    eye_k = torch.eye(k_dim, device=h.device, dtype=torch.float64).unsqueeze(0)
    coef_p, _ = torch.linalg.solve_ex(gram_p + ridge_f * eye_k, rhs_p, check_errors=False)
    coef_row = coef_p.index_select(0, part_idx)  # [N, K, D]
    h_sys64 = h_mean + torch.bmm(b_c.unsqueeze(1), coef_row).squeeze(1)
    h_sys64 = torch.where(torch.isfinite(h_sys64), h_sys64, h_mean)
    h_sys = h_sys64.to(dtype=h.dtype)
    return h_sys, h - h_sys


def titans_mac_qknorm_differential(
    packed: Tensor,
    differential: nn.Module,
    values_weight: Tensor,
    out_proj: nn.Linear,
    attn_mask: Tensor | None,
    length: int,
    *,
    eps: float = 1e-6,
) -> Tensor:
    """`fp64_safe_rmsnorm` QK-Norm companion for `TitansMAC` `U1` `DifferentialMap` (#2243)."""
    assert_v15_strict_fp32_runtime(packed, values_weight, module=differential)
    batch, seq_len, dim = int(packed.shape[0]), int(packed.shape[1]), int(packed.shape[2])
    q_w = getattr(differential, "query", None)
    k_w = getattr(differential, "key", None)
    lam = getattr(differential, "weight", None)
    if not (isinstance(q_w, Tensor) and isinstance(k_w, Tensor) and isinstance(lam, Tensor)):
        return differential(packed, values_weight, out_proj, attn_mask, length)
    heads = int(lam.shape[0])
    head_dim = dim // heads
    q = F.linear(packed[:, -length:], q_w).reshape(batch, length, heads, head_dim).transpose(1, 2)
    k = F.linear(packed, k_w).reshape(batch, seq_len, heads, head_dim).transpose(1, 2)
    v = F.linear(packed, values_weight).reshape(batch, seq_len, heads, head_dim).transpose(1, 2)
    unit_w = torch.ones(head_dim, device=packed.device, dtype=packed.dtype)
    q_n = fp64_safe_rmsnorm(q, unit_w, eps=eps).to(dtype=v.dtype)
    k_n = fp64_safe_rmsnorm(k, unit_w, eps=eps).to(dtype=v.dtype)
    if attn_mask is None:
        sdpa_mask = None
    else:
        sub = attn_mask[-length:]
        sdpa_mask = ~sub if sub.dtype == torch.bool else sub
    out = F.scaled_dot_product_attention(q_n, k_n, v, attn_mask=sdpa_mask, dropout_p=0.0)
    # Honor U-13 DifferentialMap v2 GroupRMSNorm + exponential lambda (#2695 P1-2, #2756 P1-1)
    h_rms_w = getattr(differential, "head_rms_weight", None)
    lq1 = getattr(differential, "lambda_q1", None)
    lk1 = getattr(differential, "lambda_k1", None)
    lq2 = getattr(differential, "lambda_q2", None)
    lk2 = getattr(differential, "lambda_k2", None)
    v2_gate = getattr(differential, "v2_blend_gate", None)
    if (
        bool(getattr(differential, "use_group_rmsnorm", False))
        and isinstance(h_rms_w, Tensor)
        and isinstance(lq1, Tensor)
        and isinstance(lk1, Tensor)
        and isinstance(lq2, Tensor)
        and isinstance(lk2, Tensor)
    ):
        lam_init = float(getattr(differential, "lambda_init", 0.0))
        dot1 = (
            (
                lq1.to(device=out.device, dtype=torch.float64)
                * lk1.to(device=out.device, dtype=torch.float64)
            )
            .sum(dim=-1)
            .clamp(-4.0, 4.0)
        )
        dot2 = (
            (
                lq2.to(device=out.device, dtype=torch.float64)
                * lk2.to(device=out.device, dtype=torch.float64)
            )
            .sum(dim=-1)
            .clamp(-4.0, 4.0)
        )
        lam_h = (
            torch.exp(dot1)
            - torch.exp(dot2)
            + lam_init
            + lam.to(device=out.device, dtype=torch.float64)
        )
        out_u = fp64_safe_rmsnorm(out, unit_w, eps=eps)
        normed = out_u * h_rms_w.to(device=out.device, dtype=torch.float64).view(
            1, heads, 1, head_dim
        )
        if isinstance(v2_gate, Tensor):
            _assert_ieee_float_tensor(
                v2_gate, "v2_blend_gate", require_finite=not _is_cuda_capturing(out.device)
            )
            gate_val: Tensor | float = v2_gate.to(device=out.device, dtype=torch.float64)
        else:
            gate_val = 1.0
        scale_h = (1.0 - lam_init) * lam_h * gate_val
        out = (normed * scale_h.view(1, heads, 1, 1)).to(dtype=out.dtype)
    else:
        lam_v = lam.to(device=out.device, dtype=out.dtype).reshape(1, heads, 1, 1)
        out = out * lam_v
    out = out.transpose(1, 2).reshape(batch, length, dim)
    return attach_v15_strict_fp32_backward_guard(out_proj(out))


def _safe_scalar_repr(val: Any) -> str:
    """Format scalar safely without tripping CPython's 4300-digit ``int_max_str_digits``."""
    if isinstance(val, int) and not isinstance(val, bool) and val.bit_length() > 128:
        return f"<int bit_length={val.bit_length()}>"
    return repr(val)


def _coerce_strict_ieee_float_scalar(val: Any, name: str) -> float:
    """Validate strict IEEE FP32/FP64 or signed-int scalar (``P1-3/P1-4/P1-6/P1-9``)."""
    if isinstance(val, (bool, np.bool_, Enum, np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be strict IEEE real scalar, got {type(val).__name__}")
    if isinstance(val, np.unsignedinteger):
        raise TypeError(
            f"{name} rejects unsigned integer scalar {type(val).__name__} (use signed int/float)"
        )
    if isinstance(val, np.floating):
        if val.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION: {name} rejects non-IEEE-32/64 float dtype "
                f"{val.dtype}"
            )
    elif isinstance(val, np.signedinteger):
        pass
    elif type(val) not in (int, float):
        raise TypeError(f"{name} must be strict IEEE real scalar, got {type(val).__name__}")
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ValueError(
            f"{name} overflows IEEE FP64 finite range: {_safe_scalar_repr(val)}"
        ) from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {_safe_scalar_repr(val)}")
    return fv


def _assert_positive_finite_float(val: Any, name: str) -> float:
    fv = _coerce_strict_ieee_float_scalar(val, name)
    if fv <= 0.0:
        raise ValueError(f"{name} must be finite > 0, got {_safe_scalar_repr(val)}")
    return fv


def _assert_nonneg_finite_float(val: Any, name: str) -> float:
    fv = _coerce_strict_ieee_float_scalar(val, name)
    if fv < 0.0:
        raise ValueError(f"{name} must be finite >= 0, got {_safe_scalar_repr(val)}")
    return fv


def _is_strict_signed_int_np_dtype(dtype: np.dtype[Any]) -> bool:
    return bool(dtype.kind == "i" and dtype.itemsize in (1, 2, 4, 8))


def _coerce_data_mode(value: DataMode | Enum | str | int) -> DataMode:
    """Coerce ``DataMode`` fail-closed, rejecting foreign ``Enum`` subclasses & booleans."""
    if type(value) is DataMode:
        return value
    if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64, np.unsignedinteger)):
        raise TypeError(f"data_mode rejects {type(value).__name__}: {_safe_scalar_repr(value)}")
    if isinstance(value, Enum):
        raise TypeError(
            f"Foreign Enum {type(value).__name__}.{value.name} rejected for data_mode; "
            "pass mars_titan.v15.contracts.types.DataMode"
        )
    if type(value) is int or isinstance(value, np.signedinteger):
        iv = int(value)
        if iv == int(DataMode.MODE_A_PRE2024):
            return DataMode.MODE_A_PRE2024
        if iv == int(DataMode.MODE_B_LIVE_T0):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Invalid integer data_mode={_safe_scalar_repr(iv)}; expected 0 or 1")
    if type(value) is str:
        norm = value.strip().upper()
        if norm in ("MODE_A_PRE2024", "MODE_A", "RESEARCH_HISTORICAL"):
            return DataMode.MODE_A_PRE2024
        if norm in ("MODE_B_LIVE_T0", "MODE_B", "LIVE_PRODUCTION"):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Unsupported data_mode string {value!r}")
    raise TypeError(f"Unsupported data_mode type {type(value).__name__}")


def _validate_signed_ts_scalar(
    ts_ns: Any,
    name: str,
    *,
    data_mode: DataMode | str | int,
) -> int:
    """Validate scalar signed int64 UTC ns timestamp in ``[1926, 2**62)`` + Mode A seal."""
    mode = _coerce_data_mode(data_mode)
    if isinstance(ts_ns, (bool, np.bool_, Enum, np.unsignedinteger)):
        raise TypeError(f"{name} must be signed int64 UTC ns, got {type(ts_ns).__name__}")
    if isinstance(ts_ns, (int, np.signedinteger)):
        iv = int(ts_ns)
    else:
        raise TypeError(f"{name} must be exact signed int, got {type(ts_ns).__name__}")
    if iv == INT64_MIN:
        raise ValueError(f"Sentinel INT64_MIN/NaT detected in {name}")
    if iv < INT64_MIN or iv > INT64_MAX:
        raise ValueError(f"{name}={iv} overflows signed int64 range")
    if iv < EARLIEST_VALID_TS_NS:
        raise ValueError(f"{name}={iv} precedes EARLIEST_VALID_TS_NS ({EARLIEST_VALID_TS_NS})")
    if iv >= _MAX_VALID_TS_NS_EXCLUSIVE:
        raise ValueError(
            f"{name}={iv} exceeds exclusive upper clock bound 2**62 ({_MAX_VALID_TS_NS_EXCLUSIVE})"
        )
    if mode == DataMode.MODE_A_PRE2024 and iv >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"{name}={iv} violates MODE_A_PRE2024 hard seal (< {SEAL_CUTOFF_TS_NS})"
        )
    return iv


def _validate_signed_ts_tensor_or_scalar(
    ts_ns: int | np.signedinteger | np.ndarray | Tensor,
    name: str,
    *,
    data_mode: DataMode | str | int,
    device: torch.device,
    require_sync_check: bool = True,
) -> Tensor:
    """Validate signed int64 clock scalar/array/tensor in ``[1926, 2**62)`` + Mode A seal."""
    mode = _coerce_data_mode(data_mode)
    if isinstance(ts_ns, (bool, np.bool_, Enum, np.unsignedinteger)):
        raise TypeError(f"{name} must be signed int64 UTC ns, got {type(ts_ns).__name__}")
    if isinstance(ts_ns, (int, np.signedinteger)):
        iv = _validate_signed_ts_scalar(ts_ns, name, data_mode=mode)
        return torch.tensor(iv, dtype=torch.int64, device=device)
    if isinstance(ts_ns, np.ndarray):
        if not _is_strict_signed_int_np_dtype(ts_ns.dtype):
            raise TypeError(
                f"{name} numpy array must have strict signed integer dtype (int8/16/32/64), "
                f"got {ts_ns.dtype}"
            )
        ts_t = torch.as_tensor(np.ascontiguousarray(ts_ns, dtype=np.int64), dtype=torch.int64)
        ts_t = ts_t.to(device=device)
    elif isinstance(ts_ns, Tensor):
        if ts_ns.dtype not in _SIGNED_INT_TORCH_DTYPES:
            raise TypeError(
                f"{name} must have signed integer dtype in {_SIGNED_INT_TORCH_DTYPES}, "
                f"got {ts_ns.dtype}"
            )
        ts_t = ts_ns.to(device=device, dtype=torch.int64)
    else:
        raise TypeError(f"{name} must be signed int or Tensor, got {type(ts_ns).__name__}")

    if require_sync_check and ts_t.numel() > 0 and not _is_cuda_capturing(ts_t.device):
        # Coalesce 4 separate host `.item()` barriers into 1 single 1-bit check on the happy path!
        bad_ts = (
            (ts_t == INT64_MIN)
            | (ts_t < EARLIEST_VALID_TS_NS)
            | (ts_t >= _MAX_VALID_TS_NS_EXCLUSIVE)
        )
        if mode == DataMode.MODE_A_PRE2024:
            bad_ts = bad_ts | (ts_t >= SEAL_CUTOFF_TS_NS)
        if bool(bad_ts.any().item()):
            if bool((ts_t == INT64_MIN).any().item()):
                raise ValueError(f"Sentinel INT64_MIN/NaT detected in {name}")
            if bool((ts_t < EARLIEST_VALID_TS_NS).any().item()):
                raise ValueError(
                    f"{name} contains timestamp preceding EARLIEST_VALID_TS_NS "
                    f"({EARLIEST_VALID_TS_NS})"
                )
            if bool((ts_t >= _MAX_VALID_TS_NS_EXCLUSIVE).any().item()):
                raise ValueError(
                    f"{name} contains timestamp >= exclusive upper clock bound 2**62 "
                    f"({_MAX_VALID_TS_NS_EXCLUSIVE})"
                )
            if mode == DataMode.MODE_A_PRE2024 and bool((ts_t >= SEAL_CUTOFF_TS_NS).any().item()):
                raise SealViolationError(
                    f"{name} violates MODE_A_PRE2024 hard seal (< {SEAL_CUTOFF_TS_NS})"
                )
    return ts_t


def _broadcast_clock_tensor(
    ts_t: Tensor,
    *,
    prefix: tuple[int, ...],
    name: str,
) -> Tensor:
    """Broadcast a validated signed int64 clock tensor ONLY across unambiguous per-token shapes.

    Rejects lower-rank multi-element shorthand (e.g. 1D ``(2,)`` for 2D prefix ``(2, 2)``) so
    callers MUST specify explicit axes ``(B, 1)`` or ``(1, L)`` matching PyTorch/upstream
    ``torch.broadcast_to`` semantics with zero silent row-vs-column leakage (``P0-B6-4``).
    """
    expected_elems = int(math.prod(prefix)) if prefix else 1
    if ts_t.numel() == 0:
        if expected_elems == 0 and tuple(ts_t.shape) == prefix:
            return ts_t
        raise ValueError(
            f"{name} empty shape {tuple(ts_t.shape)} incompatible with prefix {prefix}"
        )
    if ts_t.ndim == 0:
        return ts_t.expand(prefix).contiguous()
    if tuple(ts_t.shape) == prefix:
        return ts_t.contiguous()
    if ts_t.ndim == len(prefix) and all(
        int(s) in (1, int(p)) for s, p in zip(ts_t.shape, prefix, strict=True)
    ):
        return ts_t.expand(prefix).contiguous()
    if 1 <= ts_t.ndim < len(prefix):
        if ts_t.numel() == 1:
            return ts_t.reshape(()).expand(prefix).contiguous()
        row_sh = (prefix[0],) + (1,) * (len(prefix) - 1)
        col_sh = (1,) * (len(prefix) - 1) + (prefix[-1],)
        raise ValueError(
            f"AMBIGUOUS_CLOCK_SHAPE: {name} shape {tuple(ts_t.shape)} is ambiguous for "
            f"multi-axis prefix {prefix}; pass explicit full-rank shape such as "
            f"{row_sh} or {col_sh}"
        )
    raise ValueError(f"{name} shape {tuple(ts_t.shape)} incompatible with token prefix {prefix}")


def _parse_strict_int_sequence(
    seq: Sequence[Any],
    *,
    name: str,
    allowed_enum: type[Enum] | None,
) -> np.ndarray:
    """Recursively validate a Python sequence preserving exact element provenance."""

    def _convert_elem(elem: Any) -> Any:
        if isinstance(elem, (bool, np.bool_)):
            raise TypeError(f"{name} sequence cannot contain boolean value {elem!r}")
        if isinstance(elem, Enum):
            if allowed_enum is not None and isinstance(elem, allowed_enum):
                return int(elem.value)
            raise TypeError(
                f"Foreign Enum {type(elem).__name__}.{elem.name} rejected inside {name}"
            )
        if isinstance(elem, (np.unsignedinteger, float, np.floating, complex, np.complexfloating)):
            raise TypeError(
                f"{name} sequence requires exact signed integer elements, got {type(elem).__name__}"
            )
        if isinstance(elem, (int, np.signedinteger)):
            iv = int(elem)
            if iv < INT64_MIN or iv > INT64_MAX:
                raise ValueError(f"{name} element {iv} overflows signed int64")
            return iv
        if isinstance(elem, (list, tuple)):
            return [_convert_elem(sub) for sub in elem]
        raise TypeError(f"{name} sequence contains unsupported element type {type(elem).__name__}")

    converted = [_convert_elem(item) for item in seq]
    try:
        arr = np.asarray(converted, dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} sequence is ragged or non-rectangular") from exc
    return arr


def _coerce_strict_int_tensor(
    val: Any,
    *,
    name: str,
    allowed_enum: type[Enum] | None,
    expected_prefix: tuple[int, ...],
    device: torch.device,
) -> Tensor:
    """Strictly convert scalar/sequence/ndarray/Tensor into signed int64 matching prefix."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} cannot be bool")
    if isinstance(val, Enum):
        if allowed_enum is None or not isinstance(val, allowed_enum):
            raise TypeError(f"Foreign Enum {type(val).__name__}.{val.name} rejected for {name}")
        return torch.full(expected_prefix, int(val.value), dtype=torch.int64, device=device)
    if isinstance(val, (np.unsignedinteger, float, np.floating, complex, np.complexfloating)):
        raise TypeError(f"{name} must be exact signed integer, got {type(val).__name__}")
    if isinstance(val, (int, np.signedinteger)):
        iv = int(val)
        if iv < INT64_MIN or iv > INT64_MAX:
            raise ValueError(f"{name}={iv} overflows signed int64")
        return torch.full(expected_prefix, iv, dtype=torch.int64, device=device)
    if isinstance(val, Tensor):
        if val.dtype not in _SIGNED_INT_TORCH_DTYPES:
            raise TypeError(
                f"{name} must have strict signed integer dtype in {_SIGNED_INT_TORCH_DTYPES}, "
                f"got {val.dtype}"
            )
        t = val.to(device=device, dtype=torch.int64)
    elif isinstance(val, np.ndarray):
        if not _is_strict_signed_int_np_dtype(val.dtype):
            raise TypeError(
                f"{name} numpy array must have strict signed integer dtype, got {val.dtype}"
            )
        t = torch.as_tensor(np.ascontiguousarray(val, dtype=np.int64), dtype=torch.int64)
        t = t.to(device=device)
    elif isinstance(val, (list, tuple)):
        arr = _parse_strict_int_sequence(val, name=name, allowed_enum=allowed_enum)
        t = torch.as_tensor(arr, dtype=torch.int64, device=device)
    else:
        raise TypeError(f"{name} has unsupported type {type(val).__name__}")

    if t.ndim == 0:
        return t.expand(expected_prefix).contiguous()
    if tuple(t.shape) == expected_prefix:
        return t.contiguous()
    if t.ndim == 1 and len(expected_prefix) >= 1 and int(t.shape[0]) == expected_prefix[-1]:
        view_shape = (1,) * (len(expected_prefix) - 1) + (expected_prefix[-1],)
        return t.view(view_shape).expand(expected_prefix).contiguous()
    if t.ndim == len(expected_prefix) and all(
        int(s) in (1, int(p)) for s, p in zip(t.shape, expected_prefix, strict=True)
    ):
        return t.expand(expected_prefix).contiguous()
    raise ValueError(f"{name} shape {tuple(t.shape)} incompatible with prefix {expected_prefix}")


def _coerce_enum_int_tensor(
    val: Tensor | Sequence[int] | int | Enum,
    *,
    name: str,
    allowed_enum: type[Enum],
    valid_values: frozenset[int],
    expected_prefix: tuple[int, ...],
    device: torch.device,
    require_sync_check: bool = True,
) -> Tensor:
    """Validate and convert closed-enum integer scalar/tensor matching ``expected_prefix``."""
    t = _coerce_strict_int_tensor(
        val,
        name=name,
        allowed_enum=allowed_enum,
        expected_prefix=expected_prefix,
        device=device,
    )
    if require_sync_check and t.numel() > 0 and not _is_cuda_capturing(t.device):
        lut = _get_enum_lut(t.device, valid_values)
        if lut is not None:
            ok = (t >= 0) & (t < _FM8_LUT_SIZE) & lut[t.clamp(0, _FM8_LUT_SIZE - 1)]
            if not bool(ok.all().item()):
                bad = sorted({int(x) for x in torch.unique(t[~ok]).tolist()})
                raise ValueError(
                    f"{name} contains invalid codes {bad}; expected subset of "
                    f"{sorted(valid_values)}"
                )
        else:
            uniq = {int(x) for x in torch.unique(t).tolist()}
            bad_s = uniq - valid_values
            if bad_s:
                raise ValueError(
                    f"{name} contains invalid codes {sorted(bad_s)}; expected subset of "
                    f"{sorted(valid_values)}"
                )
    return t


def _validate_legal_fm8_code_scalar(value: Any, name: str = "fm8_partition_id") -> int:
    if isinstance(value, (bool, np.bool_, Enum, np.unsignedinteger)):
        raise TypeError(f"{name} must be exact signed integer, got {type(value).__name__}")
    if not isinstance(value, (int, np.signedinteger)):
        raise TypeError(f"{name} must be exact signed integer, got {type(value).__name__}")
    iv = int(value)
    if iv not in LEGAL_FM8_PARTITION_IDS:
        raise ValueError(
            f"ILLEGAL_FM8_PARTITION_ID: {name}={iv} not in canonical 9-code legal allowlist "
            f"{sorted(LEGAL_FM8_PARTITION_IDS)}"
        )
    return iv


def compute_fm8_partition_codes_torch(
    market_ids: Tensor | Sequence[int] | int | MarketId,
    instrument_types: Tensor | Sequence[int] | int | InstrumentType,
    *,
    expected_prefix: tuple[int, ...],
    device: torch.device,
    require_sync_check: bool = True,
) -> Tensor:
    """Compute canonical FM-8 codes validated strictly against ``LEGAL_FM8_PARTITION_IDS``."""
    mkt = _coerce_enum_int_tensor(
        market_ids,
        name="market_ids",
        allowed_enum=MarketId,
        valid_values=_VALID_MARKET_IDS,
        expected_prefix=expected_prefix,
        device=device,
        require_sync_check=require_sync_check,
    )
    inst = _coerce_enum_int_tensor(
        instrument_types,
        name="instrument_types",
        allowed_enum=InstrumentType,
        valid_values=_VALID_INSTRUMENT_TYPES,
        expected_prefix=expected_prefix,
        device=device,
        require_sync_check=require_sync_check,
    )
    codes = mkt * FM8_INSTRUMENT_STRIDE + inst
    if require_sync_check and codes.numel() > 0 and not _is_cuda_capturing(codes.device):
        lut = _get_legal_fm8_lut(codes.device)
        ok = (codes >= 0) & (codes < _FM8_LUT_SIZE) & lut[codes.clamp(0, _FM8_LUT_SIZE - 1)]
        if not bool(ok.all().item()):
            illegal = sorted({int(x) for x in torch.unique(codes[~ok]).tolist()})
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: computed codes {illegal} not in canonical "
                f"9-code legal allowlist {sorted(LEGAL_FM8_PARTITION_IDS)}"
            )
    return codes


def _coerce_legal_fm8_partition_tensor(
    fm8_partition_id: Tensor | Sequence[int] | np.ndarray | int,
    *,
    expected_prefix: tuple[int, ...],
    device: torch.device,
    name: str = "fm8_partition_id",
    require_sync_check: bool = True,
) -> Tensor:
    codes = _coerce_strict_int_tensor(
        fm8_partition_id,
        name=name,
        allowed_enum=None,
        expected_prefix=expected_prefix,
        device=device,
    )
    if require_sync_check and codes.numel() > 0 and not _is_cuda_capturing(codes.device):
        lut = _get_legal_fm8_lut(codes.device)
        ok = (codes >= 0) & (codes < _FM8_LUT_SIZE) & lut[codes.clamp(0, _FM8_LUT_SIZE - 1)]
        if not bool(ok.all().item()):
            illegal = sorted({int(x) for x in torch.unique(codes[~ok]).tolist()})
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID: {name} contains codes {illegal} not in "
                f"canonical 9-code legal allowlist {sorted(LEGAL_FM8_PARTITION_IDS)}"
            )
    return codes


def _resolve_canonical_fm8_partitions(
    *,
    prefix: tuple[int, ...],
    device: torch.device,
    market_ids: Tensor | Sequence[int] | int | MarketId | None = None,
    instrument_types: Tensor | Sequence[int] | int | InstrumentType | None = None,
    fm8_partition_id: Tensor | Sequence[int] | np.ndarray | int | None = None,
    require_explicit: bool = False,
    require_sync_check: bool = True,
) -> Tensor | None:
    """Derive ONE canonical legal FM-8 partition tensor and reject missing/conflicting IDs."""
    codes_pair: Tensor | None = None
    if market_ids is not None or instrument_types is not None:
        if market_ids is None or instrument_types is None:
            raise ValueError(
                "FM-8 isolation requires BOTH market_ids and instrument_types when either is given"
            )
        codes_pair = compute_fm8_partition_codes_torch(
            market_ids,
            instrument_types,
            expected_prefix=prefix,
            device=device,
            require_sync_check=require_sync_check,
        )

    codes_raw: Tensor | None = None
    if fm8_partition_id is not None:
        codes_raw = _coerce_legal_fm8_partition_tensor(
            fm8_partition_id,
            expected_prefix=prefix,
            device=device,
            name="fm8_partition_id",
            require_sync_check=require_sync_check,
        )

    if codes_pair is not None and codes_raw is not None:
        if require_sync_check and not _is_cuda_capturing(codes_pair.device):
            if not bool(torch.equal(codes_pair, codes_raw)):
                raise ValueError(
                    "CONFLICTING_FM8_PARTITION_ID: (market_ids, instrument_types) disagrees with "
                    "fm8_partition_id"
                )
        return codes_pair

    resolved = codes_pair if codes_pair is not None else codes_raw
    if resolved is None and require_explicit:
        raise ValueError(
            "FM8_PARTITION_ID_REQUIRED: explicit canonical legal FM-8 partition identity "
            "((market_ids, instrument_types) or fm8_partition_id) is required for cross-token "
            "or history-dependent operations"
        )
    return resolved


# ---------------------------------------------------------------------------
# Immutable 5-Family Hook Registry (Strictly F1–F5 ONLY, Zero 6th Family!)
# ---------------------------------------------------------------------------


def assert_canonical_family_id(family_id: Any) -> str:
    """Validate strictly that ``type(family_id) is str`` and exact member of ``F1``–``F5``.

    Fails closed on any ``str`` subclass, whitespace/lowercase variant, 6th family
    (e.g., ``'F6'``, ``'V12.5'``, ``'3MEM'``, ``'OMNI'``), or foreign type.
    """
    if type(family_id) is not str:
        raise TypeError(
            f"family_id must be exact str in {CANONICAL_FIVE_FAMILIES}, "
            f"got {type(family_id).__name__}"
        )
    if family_id not in CANONICAL_FIVE_FAMILIES:
        raise ValueError(
            f"STRICT_5_FAMILY_BOUNDARY: {family_id!r} is NOT a canonical family ID. "
            f"ONLY exact {CANONICAL_FIVE_FAMILIES} are permitted (NO 6th family, NO whitespace/"
            "case aliasing, NO separate V12.x/3MEM/OMNI silos — all variations live inside F1..F5)."
        )
    return family_id


def _freeze_str_tuple(values: Any, field_name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(
            f"{field_name} must be a sequence of exact str, got {type(values).__name__}"
        )
    out: list[str] = []
    for item in values:
        if type(item) is not str:
            raise TypeError(f"{field_name} elements must be exact str, got {type(item).__name__}")
        out.append(item)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class V15FamilyHookSpec:
    """Immutable intra-architecture coupling specification for one of the 5 canonical families."""

    family_id: str
    display_name: str
    incorporated_mechanisms: tuple[str, ...]
    canonical_model_classes: tuple[str, ...]
    internal_variations: tuple[str, ...]
    enabled_hooks: tuple[str, ...]
    preserve_phase_norm: bool
    agc_mode: str
    supports_ttt_brake: bool

    def __post_init__(self) -> None:
        fid = assert_canonical_family_id(self.family_id)
        object.__setattr__(self, "family_id", fid)
        if type(self.display_name) is not str or not self.display_name.strip():
            raise TypeError("display_name must be a non-empty exact str")
        object.__setattr__(
            self,
            "incorporated_mechanisms",
            _freeze_str_tuple(self.incorporated_mechanisms, "incorporated_mechanisms"),
        )
        object.__setattr__(
            self,
            "canonical_model_classes",
            _freeze_str_tuple(self.canonical_model_classes, "canonical_model_classes"),
        )
        object.__setattr__(
            self,
            "internal_variations",
            _freeze_str_tuple(self.internal_variations, "internal_variations"),
        )
        frozen_hooks = _freeze_str_tuple(self.enabled_hooks, "enabled_hooks")
        for hname in frozen_hooks:
            if hname not in HOOK_NAMES:
                raise ValueError(f"Unknown hook name {hname!r}; expected subset of {HOOK_NAMES}")
        object.__setattr__(self, "enabled_hooks", frozen_hooks)
        if type(self.preserve_phase_norm) is not bool:
            raise TypeError("preserve_phase_norm must be exact bool")
        if type(self.supports_ttt_brake) is not bool:
            raise TypeError("supports_ttt_brake must be exact bool")
        if type(self.agc_mode) is not str or self.agc_mode not in ("all", "exclude_f4"):
            raise ValueError(f"Invalid agc_mode={self.agc_mode!r}")


def _build_immutable_registry_tables() -> tuple[Mapping[str, V15FamilyHookSpec], Mapping[str, str]]:
    """Build sealed immutable spec & owner mappings with zero module-level mutable alias."""
    specs_dict: dict[str, V15FamilyHookSpec] = {
        "F1": V15FamilyHookSpec(
            family_id="F1",
            display_name="F1 Titans / Fast-Weight Memory (incl. 3-Timescale Continuum)",
            incorporated_mechanisms=(
                "titans_mac_neural_memory",
                "3mem_proximal_continuum_memory",
                "miras_yaad_ttt_brake",
                "unified_2ds_elaw_trunk_fusion",
                "market_physics_jepa_conditioning",
                "end_to_end_dfl_decision_backprop",
            ),
            canonical_model_classes=(
                "TitansMAC",
                "NeuralMemory",
                "MarsTitanThreeMemoryV3",
                "CausalThreeMemoryBank",
            ),
            internal_variations=(
                "F1_titans_mac",
                "F1_neural_memory",
                "F1_3mem_continuum",
                "F1_apex_synthesis",
            ),
            enabled_hooks=(
                "apply_trunk_fusion",
                "modulate_ttt_write",
                "apply_jepa_physics_conditioning",
                "apply_graph_narrative_attention_coupling",
                "compute_end_to_end_decision_head",
            ),
            preserve_phase_norm=False,
            agc_mode="all",
            supports_ttt_brake=True,
        ),
        "F2": V15FamilyHookSpec(
            family_id="F2",
            display_name="F2 Holonic Phase Tower / Holographic Brain (Pairwise SO(2) Manifold)",
            incorporated_mechanisms=(
                "holonic_multiscale_phase_tower",
                "three_factor_dopamine_plasticity_brake",
                "phase_norm_preserving_sphere_retraction",
                "unified_2ds_elaw_trunk_fusion",
                "market_physics_jepa_conditioning",
                "orthogonal_regime_moe_coupling",
                "graph_narrative_phase_coupling",
                "end_to_end_dfl_decision_backprop",
            ),
            canonical_model_classes=(
                "StandaloneHolographicBrainModel",
                "ThreeFactorDopaminePlasticity",
                "ActiveInferencePrecisionGate",
                "MultiScaleHolonicPhaseTower",
                "CrossScaleResonanceGate",
            ),
            internal_variations=(
                "F2_holographic_brain",
                "F2_holonic_phase_tower",
                "F2_holonic_apex",
            ),
            enabled_hooks=HOOK_NAMES,
            preserve_phase_norm=True,
            agc_mode="all",
            supports_ttt_brake=True,
        ),
        "F3": V15FamilyHookSpec(
            family_id="F3",
            display_name="F3 MoE / Temporal-Spatial Cross-Asset Loops (incl. Symplectic MoE-JEPA)",
            incorporated_mechanisms=(
                "mmarrs_titan_looped_cross_asset",
                "orthogonal_regime_moe_router",
                "scalable_symplectic_moe_mcjepa",
                "induced_factor_cross_asset_graph_narrative",
                "unified_2ds_elaw_trunk_fusion",
                "market_physics_jepa_conditioning",
                "end_to_end_dfl_decision_backprop",
            ),
            canonical_model_classes=(
                "MMARRSTitan",
                "LoopedCrossAssetTransformer",
                "HighSNRMoELayer",
                "InducedFactorCrossAttention",
                "MarsTitanScalableMoELoopNet",
                "DeepSeekAuxFreeSparseMoELayer",
                "OrthogonalDualPathSymplecticNet",
                "DualPathOrthogonalSymplecticNet",
                "CausalMultiScaleAssetMemoryBank",
            ),
            internal_variations=(
                "F3_mmarrs_titan",
                "F3_mor_loom",
                "F3_scalable_moe_jepa",
                "F3_dual_path_symplectic",
                "F3_apex_synthesis",
            ),
            enabled_hooks=(
                "apply_trunk_fusion",
                "apply_jepa_physics_conditioning",
                "apply_moe_regime_coupling",
                "apply_graph_narrative_attention_coupling",
                "compute_end_to_end_decision_head",
            ),
            preserve_phase_norm=False,
            agc_mode="all",
            supports_ttt_brake=False,
        ),
        "F4": V15FamilyHookSpec(
            family_id="F4",
            display_name="F4 Cognitive Tool Router / GNN & Causal Narrative Core",
            incorporated_mechanisms=(
                "titans_cognitive_core",
                "agc_exempt_tool_router",
                "dynamic_economic_graph_tool",
                "causal_narrative_surprise_tool",
                "orthogonal_regime_moe_router",
                "unified_2ds_elaw_trunk_fusion",
                "market_physics_jepa_conditioning",
                "end_to_end_dfl_decision_backprop",
            ),
            canonical_model_classes=(
                "TitansCognitiveCore",
                "ContextEngineerGPU",
                "DifferentiableQuantToolbox",
                "ToolRouter",
            ),
            internal_variations=(
                "F4_cognitive_core",
                "F4_arsenal32",
                "F4_apex_synthesis",
            ),
            enabled_hooks=(
                "apply_trunk_fusion",
                "apply_jepa_physics_conditioning",
                "apply_moe_regime_coupling",
                "apply_graph_narrative_attention_coupling",
                "compute_end_to_end_decision_head",
            ),
            preserve_phase_norm=False,
            agc_mode="exclude_f4",
            supports_ttt_brake=False,
        ),
        "F5": V15FamilyHookSpec(
            family_id="F5",
            display_name=(
                "F5 Agentic Apex / World-Model / Grand Synthesis & End-to-End Decision Core"
            ),
            incorporated_mechanisms=(
                "f5_apex_agentic_ttc",
                "omni_5family_grand_synthesis_variation",
                "omni_continuum_memory_ttt_brake",
                "orthogonal_regime_moe_router",
                "dynamic_economic_graph_narrative_xasset",
                "rescued_v12_7_dfl_factor_neutral_prox_kkt",
                "sota_19q_spectral_kelly_cvar_decision",
                "unified_2ds_elaw_trunk_fusion",
                "market_physics_jepa_conditioning",
            ),
            canonical_model_classes=(
                "MarsTitanF5ApexAgentic",
                "_F5MoETrunkWrapper",
                "CausalBestOfSTTCVerifier",
                "MarsTitanOmni5FamilyApex",
                "_OmniContinuumMemoryBank",
                "_OmniCognitiveSpecialistRouter",
            ),
            internal_variations=(
                "F5_apex_agentic",
                "F5_omni_grand_synthesis",
                "F5_apex_synthesis",
            ),
            enabled_hooks=HOOK_NAMES,
            preserve_phase_norm=False,
            agc_mode="exclude_f4",
            supports_ttt_brake=True,
        ),
    }
    owners_dict: dict[str, str] = {}
    for fid, spec in specs_dict.items():
        for cls_name in spec.canonical_model_classes:
            owners_dict[cls_name.lower()] = fid
        for var_name in spec.internal_variations:
            owners_dict[var_name.lower()] = fid
    return MappingProxyType(specs_dict), MappingProxyType(owners_dict)


class _ImmutableRegistryMeta(type):
    """Metaclass preventing attribute reassignment or deletion on ``V15FamilyHookRegistry``."""

    def __setattr__(cls, name: str, value: Any) -> None:
        raise PermissionError(
            f"STRICT_5_FAMILY_BOUNDARY: V15FamilyHookRegistry is permanently immutable; "
            f"cannot assign {name!r}"
        )

    def __delattr__(cls, name: str) -> None:
        raise PermissionError(
            f"STRICT_5_FAMILY_BOUNDARY: V15FamilyHookRegistry is permanently immutable; "
            f"cannot delete {name!r}"
        )


_SEALED_SPECS, _SEALED_OWNERS = _build_immutable_registry_tables()


class V15FamilyHookRegistry(metaclass=_ImmutableRegistryMeta):
    """Immutable closed registry enforcing the strict 5-family boundary (``F1``–``F5`` ONLY).

    Every V15 capability and every rescued legacy variation is mapped strictly inside one of
    the 5 canonical families. Attempting to add a 6th family or mutate the registry fails closed.
    """

    _SPECS: Mapping[str, V15FamilyHookSpec] = _SEALED_SPECS
    _OWNERS: Mapping[str, str] = _SEALED_OWNERS

    __slots__ = ()

    @classmethod
    def canonical_families(cls) -> tuple[str, ...]:
        """Return the immutable 5 canonical family IDs ``('F1', 'F2', 'F3', 'F4', 'F5')``."""
        return CANONICAL_FIVE_FAMILIES

    @classmethod
    def specs(cls) -> Mapping[str, V15FamilyHookSpec]:
        """Return an immutable read-only view of all 5 canonical family hook specs."""
        return cls._SPECS

    @classmethod
    def get_spec(cls, family_id: str) -> V15FamilyHookSpec:
        """Return the immutable ``V15FamilyHookSpec`` for canonical ``F1``–``F5`` (fail-closed)."""
        fid = assert_canonical_family_id(family_id)
        return cls._SPECS[fid]

    @classmethod
    def resolve_variation_owner(cls, variation_or_class: str) -> str:
        """Map any registered model class or internal variation name to its owning ``F1``–``F5``."""
        if type(variation_or_class) is not str or not variation_or_class.strip():
            raise TypeError(
                f"variation_or_class must be non-empty exact str, "
                f"got {type(variation_or_class).__name__}"
            )
        if variation_or_class in CANONICAL_FIVE_FAMILIES:
            return variation_or_class
        key = variation_or_class.strip().lower()
        owner = cls._OWNERS.get(key)
        if owner is None:
            raise ValueError(
                f"STRICT_5_FAMILY_BOUNDARY: unregistered model/variation {variation_or_class!r}. "
                f"Every architecture must belong strictly to {CANONICAL_FIVE_FAMILIES}."
            )
        return owner

    @classmethod
    def assert_hook_permitted(cls, family_id: str, hook_name: str) -> V15FamilyHookSpec:
        """Verify ``family_id`` is in ``F1``–``F5`` AND ``hook_name`` is permitted for it."""
        spec = cls.get_spec(family_id)
        if type(hook_name) is not str or hook_name not in HOOK_NAMES:
            raise ValueError(f"Unknown hook {hook_name!r}; expected one of {HOOK_NAMES}")
        if hook_name not in spec.enabled_hooks:
            raise PermissionError(
                f"HOOK_NOT_PERMITTED_FOR_FAMILY: hook {hook_name!r} is NOT enabled in canonical "
                f"policy for family {spec.family_id!r} (permitted={spec.enabled_hooks})"
            )
        return spec

    @classmethod
    def register_family(cls, family_id: str, *_args: Any, **_kwargs: Any) -> None:
        """Explicitly forbidden: the 5-family set ``('F1'..'F5')`` is permanently closed."""
        raise PermissionError(
            f"STRICT_5_FAMILY_BOUNDARY: cannot register {family_id!r}. "
            f"V15FamilyHookRegistry is permanently closed to {CANONICAL_FIVE_FAMILIES} ONLY "
            "(NO 6th family permitted!)."
        )


del _SEALED_SPECS, _SEALED_OWNERS


# ---------------------------------------------------------------------------
# Pure IEEE FP64 Numerical Primitives (C^inf, Overflow-Safe, Gradcheck-Clean)
# ---------------------------------------------------------------------------

_DD_VELTKAMP_SPLIT: float = 134217729.0  # 2^27 + 1 exact binary64 Veltkamp splitter


def _dd_two_sum(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Error-free Knuth TwoSum ``(s, e)`` with ``s + e == a + b`` exactly in binary64."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _dd_two_prod(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Error-free Dekker/Veltkamp TwoProd ``(p, e)`` for scaled inputs ``|a|, |b| <= 1e100``."""
    p = a * b
    ca = _DD_VELTKAMP_SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _DD_VELTKAMP_SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    err = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, err


def _dd_add(ah: Tensor, al: Tensor, bh: Tensor, bl: Tensor) -> tuple[Tensor, Tensor]:
    """106-bit double-double addition ``(ah, al) + (bh, bl)``."""
    sh, sl = _dd_two_sum(ah, bh)
    th, tl = _dd_two_sum(al, bl)
    sh, sl = _dd_two_sum(sh, sl + th)
    return _dd_two_sum(sh, sl + tl)


def _dd_mul(ah: Tensor, al: Tensor, bh: Tensor, bl: Tensor) -> tuple[Tensor, Tensor]:
    """106-bit double-double multiplication ``(ah, al) * (bh, bl)``."""
    ph, pl = _dd_two_prod(ah, bh)
    pl = pl + (ah * bl + al * bh)
    return _dd_two_sum(ph, pl)


def _dd_div(ah: Tensor, al: Tensor, bh: Tensor, bl: Tensor) -> tuple[Tensor, Tensor]:
    """106-bit double-double division ``(ah, al) / (bh, bl)`` for non-zero ``bh``."""
    q1 = ah / bh
    ph, pl = _dd_mul(q1, torch.zeros_like(q1), bh, bl)
    rh, rl = _dd_add(ah, al, -ph, -pl)
    q2 = (rh + rl) / bh
    return _dd_two_sum(q1, q2)


def _dd_sqrt(ah: Tensor, al: Tensor) -> tuple[Tensor, Tensor]:
    """106-bit double-double square root for positive ``ah``."""
    x = torch.sqrt(ah)
    ph, pl = _dd_two_prod(x, x)
    rh, rl = _dd_add(ah, al, -ph, -pl)
    dx = (rh + rl) / (2.0 * x)
    return _dd_two_sum(x, dx)


def _dd_sum_axis(vh: Tensor, vl: Tensor, dim: int = -1) -> tuple[Tensor, Tensor]:
    """Log-depth vectorized 106-bit double-double pairwise tree sum along ``dim``."""
    d = dim if dim >= 0 else vh.ndim + dim
    n = int(vh.shape[d])
    if n == 0:
        z = torch.zeros_like(vh.sum(dim=d))
        return z, z
    ch, cl = vh, vl
    while int(ch.shape[d]) > 1:
        m = int(ch.shape[d])
        half = m // 2
        a_h = ch.narrow(d, 0, half)
        a_l = cl.narrow(d, 0, half)
        b_h = ch.narrow(d, half, half)
        b_l = cl.narrow(d, half, half)
        sh, sl = _dd_add(a_h, a_l, b_h, b_l)
        if m % 2 == 1:
            sh = torch.cat([sh, ch.narrow(d, m - 1, 1)], dim=d)
            sl = torch.cat([sl, cl.narrow(d, m - 1, 1)], dim=d)
        ch, cl = sh, sl
    return ch.squeeze(d), cl.squeeze(d)


class _FP64SafeRMSNormFn(torch.autograd.Function):
    """Overflow/underflow-safe FP64 RMSNorm with exponent-scaled radial-epsilon backward."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, eps: float) -> Tensor:
        x64 = x.to(dtype=torch.float64)
        w64 = weight.to(device=x.device, dtype=torch.float64)
        sqrt_eps = math.sqrt(eps)
        scale = torch.maximum(
            x64.abs().amax(dim=-1, keepdim=True),
            torch.full((*x64.shape[:-1], 1), sqrt_eps, device=x.device, dtype=torch.float64),
        )
        x_s = x64 / scale
        eps_s = sqrt_eps / scale
        mean_sq_s = (x_s * x_s).mean(dim=-1, keepdim=True)
        rms_s = torch.sqrt(mean_sq_s + eps_s * eps_s)
        normed = x_s / rms_s
        out = normed * w64
        ctx.save_for_backward(x_s, w64, scale, eps_s, rms_s, normed)
        ctx.eps = eps
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.w_device = weight.device
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        x_s, w64, scale, eps_s, rms_s, normed = ctx.saved_tensors
        g64 = grad_out.to(dtype=torch.float64)
        grad_x: Tensor | None = None
        grad_w: Tensor | None = None

        if ctx.needs_input_grad[0]:
            d_dim = float(x_s.shape[-1])
            eps = float(ctx.eps)
            # Factor g64 and w64 elementwise via exact power-of-2 exponents BEFORE multiplying
            # so mixed-scale pairs (e.g. w=[1e300,1e-300], g=[1e-300,1e300]) NEVER erase each
            # other AND huge pairs (x=1e200, w=1e300, g=1e10) NEVER overflow (P1-B6-9)!
            m_g, e_g = torch.frexp(g64)
            m_w, e_w = torch.frexp(w64)
            gw_nz = (m_g != 0.0) & (m_w != 0.0)
            e_prod = e_g.to(dtype=torch.int64) + e_w.to(dtype=torch.int64)
            e_prod_masked = torch.where(gw_nz, e_prod, torch.full_like(e_prod, -100000))
            has_gw = gw_nz.any(dim=-1, keepdim=True)
            e_gw = torch.where(
                has_gw,
                e_prod_masked.amax(dim=-1, keepdim=True),
                torch.zeros((*g64.shape[:-1], 1), device=g64.device, dtype=torch.int64),
            )
            u_s = torch.where(
                gw_nz,
                torch.ldexp(
                    m_g * m_w, (e_prod - e_gw).clamp(min=-2000, max=0).to(dtype=torch.int32)
                ),
                torch.zeros_like(g64),
            )  # strictly bounded in [-1, 1] with row max in [0.25, 1) when nonzero!
            x_norm_sq_s = (x_s * x_s).sum(dim=-1, keepdim=True)
            has_x = x_norm_sq_s > 0.0
            safe_norm_sq = torch.where(has_x, x_norm_sq_s, torch.ones_like(x_norm_sq_s))
            dot_ux = (u_s * x_s).sum(dim=-1, keepdim=True)
            u_par_s = torch.where(has_x, (dot_ux / safe_norm_sq) * x_s, torch.zeros_like(u_s))
            u_perp_s = u_s - u_par_s

            m_s, e_s = torch.frexp(scale)
            m_r, e_r = torch.frexp(rms_s)
            e_s64 = e_s.to(dtype=torch.int64)
            e_r64 = e_r.to(dtype=torch.int64)

            # Exponent-scaled perpendicular term: u_perp / (rms_s * scale)
            m_p, e_p = torch.frexp(u_perp_s)
            mant_perp = m_p / (m_r * m_s)
            exp_perp = (e_p.to(dtype=torch.int64) + e_gw - e_r64 - e_s64).clamp(min=-2000, max=2000)
            perp_grad = torch.where(
                m_p != 0.0,
                torch.ldexp(mant_perp, exp_perp.to(dtype=torch.int32)),
                torch.zeros_like(u_perp_s),
            )

            # Exponent-scaled radial term: (d_dim * eps / (scale^3 * denom_radial)) * u_par
            # Factor d_dim & eps separately so d_dim*eps never overflows at eps=1e308 (P1-B6-9)!
            denom_radial = (x_norm_sq_s + d_dim * eps_s * eps_s) * rms_s
            m_u, e_u = torch.frexp(u_par_s)
            m_d, e_d = torch.frexp(denom_radial)
            m_ddim, e_ddim = math.frexp(d_dim)
            m_eps, e_eps = math.frexp(eps)
            m_e = m_ddim * m_eps
            e_e = int(e_ddim) + int(e_eps)
            mant_rad = (m_u * m_e) / (m_s * m_s * m_s * m_d)
            exp_rad = (
                e_u.to(dtype=torch.int64) + e_gw + e_e - 3 * e_s64 - e_d.to(dtype=torch.int64)
            ).clamp(min=-2000, max=2000)
            radial_grad = torch.where(
                m_u != 0.0,
                torch.ldexp(mant_rad, exp_rad.to(dtype=torch.int32)),
                torch.zeros_like(u_par_s),
            )
            gx64 = perp_grad + radial_grad
            grad_x = gx64.to(dtype=ctx.x_dtype)

        if ctx.needs_input_grad[1]:
            gw64 = g64 * normed
            if gw64.ndim > 1:
                gw64 = gw64.sum(dim=tuple(range(gw64.ndim - 1)))
            grad_w = gw64.to(device=ctx.w_device, dtype=ctx.w_dtype)

        return grad_x, grad_w, None


def _cpu_tail_free_unary(fn: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """Apply elementwise `fn` with 0-ULP CPU AVX-512 tail invariance (0 CUDA cost)."""
    if x.device.type != "cpu":
        return fn(x)
    n = int(x.numel())
    if n == 0:
        return fn(x)
    flat = x.reshape(-1)
    rem = n & 31
    if rem != 0:
        flat = F.pad(flat, (0, 32 - rem))
    return fn(flat)[:n].reshape_as(x)


def _cpu_tail_free_linear(layer: nn.Linear, x: Tensor) -> Tensor:
    """Apply `nn.Linear` with 0-ULP CPU BLAS M-tail invariance (0 CUDA cost)."""
    if x.device.type != "cpu" or x.ndim < 2:
        return layer(x)
    in_dim = int(x.shape[-1])
    if in_dim <= 0 or x.numel() == 0:
        return layer(x)
    lead = int(x.numel()) // in_dim
    rem = lead & 15
    if rem == 0:
        return layer(x)
    x_2d = x.reshape(lead, in_dim)
    y_pad = layer(F.pad(x_2d, (0, 0, 0, 16 - rem)))
    return y_pad[:lead].reshape(*x.shape[:-1], int(y_pad.shape[-1]))


def fp64_safe_rmsnorm(
    x: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
    *,
    require_finite: bool = True,
) -> Tensor:
    """Overflow-safe per-token RMSNorm accumulated strictly in IEEE FP64.

    Enforces strict IEEE FP32/FP64 policy, finite ``eps > 0``, and exact radial-epsilon
    orthogonal/parallel backward splitting so ``d/dx [w * x / sqrt(x^2 + eps)]`` never
    suffers catastrophic subtraction cancellation even at ``x = 1e8, w = 1e30, eps = 1e-6``.
    """
    eff_fin = bool(require_finite) and not _is_cuda_capturing(x.device)
    _assert_ieee_float_tensor(x, "x", require_finite=eff_fin)
    _assert_ieee_float_tensor(weight, "weight", require_finite=eff_fin)
    eps_f = _assert_positive_finite_float(eps, "eps")
    if x.ndim < 1:
        raise ValueError(f"fp64_safe_rmsnorm requires x.ndim >= 1, got shape {tuple(x.shape)}")
    if weight.ndim != 1 or int(weight.shape[0]) != int(x.shape[-1]):
        raise ValueError(f"weight shape {tuple(weight.shape)} must equal ({int(x.shape[-1])},)")
    if x.numel() == 0:
        return (x.to(dtype=torch.float64) * 0.0) + (
            weight.to(device=x.device, dtype=torch.float64).sum() * 0.0
        )
    return _FP64SafeRMSNormFn.apply(x, weight, eps_f)


class _ScaleInvariantSphereRetractFn(torch.autograd.Function):
    """Exact factored FP64 tangent-sphere retraction preserving transverse scales & live VJPs."""

    @staticmethod
    def forward(ctx: Any, h: Tensor, delta: Tensor) -> Tensor:
        orig_dtype = h.dtype
        h64 = h.to(dtype=torch.float64)
        d64 = delta.to(device=h.device, dtype=torch.float64)
        with torch.no_grad():
            h_max = h64.abs().amax(dim=-1, keepdim=True)
            has_h = h_max > 0.0
            _, h_exp = torch.frexp(torch.where(has_h, h_max, torch.ones_like(h_max)))
            h_sh = (h_exp - 1).to(dtype=torch.int64)
            h_s = torch.where(has_h, torch.ldexp(h64, (-h_sh).to(dtype=torch.int32)), 0.0)
            h_sq_safe = torch.where(
                has_h, (h_s * h_s).sum(dim=-1, keepdim=True), torch.ones_like(h_max)
            )
            r_h_s = torch.sqrt(h_sq_safe)
            h_unit = torch.where(has_h, h_s / r_h_s, torch.zeros_like(h_s))

            d_max = d64.abs().amax(dim=-1, keepdim=True)
            has_d = d_max > 0.0

            # Compute radial projection q = (delta . h_s) / ||h_s||^2 strictly on h_s != 0 support
            # in exponent-scaled 106-bit DD so tiny transverse components (e.g. h=(2^-200,0),
            # delta=(2^1000, 2^-200)) are NEVER erased by scaling delta by 2^1000 (P1-B6-7)!
            h_nz = h_s != 0.0
            d_on_h = torch.where(h_nz, d64, torch.zeros_like(d64))
            dh_max = d_on_h.abs().amax(dim=-1, keepdim=True)
            has_dh = has_h & (dh_max > 0.0)
            _, dh_exp = torch.frexp(torch.where(has_dh, dh_max, torch.ones_like(dh_max)))
            dh_sh = (dh_exp - 1).to(dtype=torch.int64)
            d_on_h_s = torch.where(has_dh, torch.ldexp(d_on_h, (-dh_sh).to(dtype=torch.int32)), 0.0)

            z_like = torch.zeros_like(d_on_h_s)
            num_h, num_l = _dd_sum_axis(*_dd_two_prod(d_on_h_s, h_s), dim=-1)
            den_h, den_l = _dd_sum_axis(*_dd_two_prod(h_s, h_s), dim=-1)
            safe_den_h = torch.where(has_h.squeeze(-1), den_h, torch.ones_like(den_h))
            safe_den_l = torch.where(has_h.squeeze(-1), den_l, torch.zeros_like(den_l))
            q_s_h, q_s_l = _dd_div(num_h, num_l, safe_den_h, safe_den_l)  # (*lead)
            pr_s_h, pr_s_l = _dd_mul(q_s_h.unsqueeze(-1), q_s_l.unsqueeze(-1), h_s, z_like)
            t_on_h_h, t_on_h_l = _dd_add(d_on_h_s, z_like, -pr_s_h, -pr_s_l)
            t_on_h_s = t_on_h_h + t_on_h_l
            dd_floor = 1e-28 * (d_on_h_s.abs() + pr_s_h.abs())
            dd_dust = has_dh & (pr_s_h.abs() > 0.0) & (t_on_h_s.abs() <= dd_floor)
            t_on_h_clean = torch.where(
                has_dh,
                torch.where(
                    dd_dust,
                    torch.zeros_like(t_on_h_s),
                    torch.ldexp(t_on_h_s, dh_sh.to(dtype=torch.int32)),
                ),
                torch.zeros_like(d64),
            )
            # Coordinates with h_s == 0 keep exact original delta_k untouched across ALL exponents!
            t_orig = torch.where(h_nz, t_on_h_clean, d64)
            t_orig = torch.where(has_h, t_orig, torch.zeros_like(t_orig))

            # Combine h and t_orig in factored power-of-2 common scale c_scale = 2^c_sh!
            t_max = t_orig.abs().amax(dim=-1, keepdim=True)
            has_tan = has_h & (t_max > 0.0)
            _, t_exp = torch.frexp(torch.where(has_tan, t_max, torch.ones_like(t_max)))
            t_sh = (t_exp - 1).to(dtype=torch.int64)
            c_sh = torch.where(has_tan, torch.maximum(h_sh, t_sh), h_sh)
            alpha_h = torch.ldexp(r_h_s, (h_sh - c_sh).clamp(min=-2000, max=2000).to(torch.int32))
            t_scaled = torch.where(
                has_tan,
                torch.ldexp(t_orig, (-c_sh).clamp(min=-2000, max=2000).to(torch.int32)),
                torch.zeros_like(t_orig),
            )
            rt_sq = (t_scaled * t_scaled).sum(dim=-1, keepdim=True)
            rc_sq_safe = torch.where(has_h, alpha_h * alpha_h + rt_sq, torch.ones_like(alpha_h))
            rc = torch.sqrt(rc_sq_safe)
            ratio_h = alpha_h / rc  # r_h / ||h + t|| in [0, 1]
            t_unit = t_scaled / rc  # t / ||h + t|| with ||t_unit|| <= 1 (ZERO r_h underflow!)
            r_h_over_rc = r_h_s / rc  # strictly O(1), combined with 2^(h_sh - c_sh) in backward!
            y_unit = h_unit * ratio_h + t_unit
            # Direct exponent-factored transverse term t_orig * (r_h_s / rc) * 2^(h_sh - c_sh)
            # avoids t_orig * 2^(-c_sh) underflow on h=(1e200,0), d=(0,1e-200) (P1-B6-7)!
            m_to, e_to = torch.frexp(t_orig)
            m_rhc_f, e_rhc_f = torch.frexp(r_h_over_rc)
            tan_term = torch.where(
                has_tan & (m_to != 0.0),
                torch.ldexp(
                    m_to * m_rhc_f,
                    (e_to.to(dtype=torch.int64) + e_rhc_f.to(dtype=torch.int64) + h_sh - c_sh)
                    .clamp(min=-2000, max=2000)
                    .to(dtype=torch.int32),
                ),
                torch.zeros_like(t_orig),
            )
            retracted = h64 * ratio_h + tan_term
            out64 = torch.where(has_h, retracted, torch.zeros_like(h64))

            # Save radial projection scalar q_s = (delta . h_unit) / (2^dh_sh) for exact h-VJP!
            q_dot_s = torch.where(has_dh, (q_s_h * r_h_s.squeeze(-1)).unsqueeze(-1), 0.0)

        ctx.save_for_backward(
            h_unit, y_unit, t_unit, q_dot_s, r_h_over_rc, rc, h_sh, c_sh, dh_sh, has_h, has_d
        )
        ctx.h_dtype = orig_dtype
        ctx.d_dtype = delta.dtype
        ctx.d_device = delta.device
        return out64.to(dtype=orig_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
        (
            h_unit,
            y_unit,
            t_unit,
            q_dot_s,
            r_h_over_rc,
            rc,
            h_sh,
            c_sh,
            dh_sh,
            has_h,
            has_d,
        ) = ctx.saved_tensors
        g64 = grad_out.to(dtype=torch.float64)
        # Unscaled tangent-projection u_g = (I - y_unit y_unit^T) g so r_h cancels analytically
        # in BOTH term_t and term_pw (fixes h=(1e-200,0), d=(0,1e200) -> gh[0,1] == -1.0, P1-B6-7)!
        g_dot_y = (g64 * y_unit).sum(dim=-1, keepdim=True)
        u_g = g64 - g_dot_y * y_unit
        u_dot_h = (u_g * h_unit).sum(dim=-1, keepdim=True)
        p_perp_u = u_g - u_dot_h * h_unit

        h_minus_c = h_sh - c_sh
        m_ug, e_ug = torch.frexp(u_g)
        m_rhc, e_rhc = torch.frexp(r_h_over_rc)
        w = torch.where(
            has_h & (m_ug != 0.0) & (m_rhc != 0.0),
            torch.ldexp(
                m_ug * m_rhc,
                (e_ug.to(dtype=torch.int64) + e_rhc.to(dtype=torch.int64) + h_minus_c)
                .clamp(min=-2000, max=2000)
                .to(dtype=torch.int32),
            ),
            torch.zeros_like(g64),
        )

        grad_h: Tensor | None = None
        grad_d: Tensor | None = None
        if ctx.needs_input_grad[1]:
            m_pu, e_pu = torch.frexp(p_perp_u)
            p_perp_w = torch.where(
                has_h & (m_pu != 0.0) & (m_rhc != 0.0),
                torch.ldexp(
                    m_pu * m_rhc,
                    (e_pu.to(dtype=torch.int64) + e_rhc.to(dtype=torch.int64) + h_minus_c)
                    .clamp(min=-2000, max=2000)
                    .to(dtype=torch.int32),
                ),
                torch.zeros_like(g64),
            )
            grad_d = p_perp_w.to(device=ctx.d_device, dtype=ctx.d_dtype)
        if ctx.needs_input_grad[0]:
            # Exact d/dh [r_h * (h + P_perp delta) / ||h + P_perp delta||]:
            # g_h = (g.y_u) h_u + w - (u_g.h_u) t_u - ((delta.h_u)/||h+t||) P_perp u_g
            # Notice r_h cancels IDENTICALLY in BOTH term_t and term_pw (ZERO ratio_h underflow)!
            term_t = u_dot_h * t_unit
            m_q, e_q = torch.frexp(q_dot_s / rc)
            m_pu2, e_pu2 = torch.frexp(p_perp_u)
            term_pw = torch.where(
                has_h & (m_q != 0.0) & (m_pu2 != 0.0),
                torch.ldexp(
                    m_q * m_pu2,
                    (e_q.to(dtype=torch.int64) + dh_sh + e_pu2.to(dtype=torch.int64) - c_sh)
                    .clamp(min=-2000, max=2000)
                    .to(dtype=torch.int32),
                ),
                torch.zeros_like(g64),
            )
            gh_nz = g_dot_y * h_unit + w - term_t - term_pw
            # At origin h == 0: identity adjoint I when delta == 0, zero when delta != 0!
            gh64 = torch.where(has_h, gh_nz, torch.where(has_d, torch.zeros_like(g64), g64))
            grad_h = gh64.to(dtype=ctx.h_dtype)
        return grad_h, grad_d


def scale_invariant_sphere_retract_fp64(h: Tensor, delta: Tensor) -> Tensor:
    """Factored scale-invariant FP64 tangent-sphere retraction preserving ``||out||_2 == ||h||_2``.

    - Preserves transverse components across arbitrary exponent ranges (e.g. ``h=(2^-200,0),
      delta=(2^1000, 2^-200) -> 45°`` rotation) using support-aware 106-bit DD radial subtraction.
    - Keeps exact analytic tangent-projector Jacobian live at nonzero radial steps (e.g.
      ``h=(1,0), delta=(1,0) -> d(out_2)/d(delta_2) == 1.0``) AND identity ``d/dh = I`` at ``0``.
    """
    _assert_ieee_float_tensor(h, "h")
    _assert_ieee_float_tensor(delta, "delta")
    if h.ndim < 1 or tuple(h.shape) != tuple(delta.shape):
        raise ValueError(
            f"h {tuple(h.shape)} and delta {tuple(delta.shape)} must share shape with ndim >= 1"
        )
    if h.numel() == 0:
        return h
    return _ScaleInvariantSphereRetractFn.apply(h, delta)


def _align_ttt_control_tensor(
    ctrl: Tensor,
    *,
    target_shape: tuple[int, ...],
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    trailing_feature_axis: bool,
) -> Tensor:
    """Strictly align scalar or token-prefix control tensor (never broadcasts onto features)."""
    t = ctrl.to(device=device, dtype=dtype)
    if t.ndim == 0:
        return t
    if trailing_feature_axis and len(target_shape) >= 1:
        prefix = target_shape[:-1]
        if tuple(t.shape) == prefix:
            return t.unsqueeze(-1)
        if (
            t.ndim == len(target_shape)
            and int(t.shape[-1]) == 1
            and all(int(s) in (1, int(p)) for s, p in zip(t.shape[:-1], prefix, strict=True))
        ):
            return t
        if 1 <= t.ndim < len(prefix) and tuple(t.shape) == prefix[: t.ndim]:
            return t.view(tuple(t.shape) + (1,) * (len(target_shape) - t.ndim))
    else:
        if tuple(t.shape) == target_shape:
            return t
        if 1 <= t.ndim < len(target_shape) and tuple(t.shape) == target_shape[: t.ndim]:
            return t.view(tuple(t.shape) + (1,) * (len(target_shape) - t.ndim))
        if t.ndim == len(target_shape) and all(
            int(s) in (1, int(p)) for s, p in zip(t.shape, target_shape, strict=True)
        ):
            return t
    raise ValueError(
        f"{name} shape {tuple(ctrl.shape)} incompatible with target shape {target_shape} "
        "(cross-token or per-feature broadcasting onto feature axes is forbidden)"
    )


class _MirasYaadClipFn(torch.autograd.Function):
    """Exponent-factored FP64 MIRAS-Yaad clip ``g*d/hypot(||g||, d)`` on ``[2^-1074, 1e308]``."""

    @staticmethod
    def forward(ctx: Any, g_work: Tensor, d_work: Tensor) -> Tensor:
        with torch.no_grad():
            g_max = g_work.abs().amax(dim=-1, keepdim=True)
            has_g = g_max > 0.0
            _, g_exp = torch.frexp(torch.where(has_g, g_max, torch.ones_like(g_max)))
            g_sh = (g_exp - 1).to(dtype=torch.int64)
            g_s = torch.where(has_g, torch.ldexp(g_work, (-g_sh).to(dtype=torch.int32)), 0.0)
            r_s = torch.sqrt(
                torch.where(has_g, (g_s * g_s).sum(dim=-1, keepdim=True), torch.ones_like(g_max))
            )
            g_unit = torch.where(has_g, g_s / r_s, torch.zeros_like(g_s))

            m_r, e_r_raw = torch.frexp(r_s)
            e_r = e_r_raw.to(dtype=torch.int64) + g_sh  # ||g|| = m_r * 2^e_r (when has_g)

            d_b = torch.broadcast_to(d_work, g_max.shape)
            m_d, e_d_raw = torch.frexp(d_b)
            e_d = e_d_raw.to(dtype=torch.int64)  # d = m_d * 2^e_d

            e_hi = torch.where(has_g, torch.maximum(e_r, e_d), e_d)
            r_hi = torch.where(
                has_g,
                torch.ldexp(m_r, (e_r - e_hi).clamp(min=-2000, max=0).to(dtype=torch.int32)),
                torch.zeros_like(m_r),
            )
            d_hi = torch.ldexp(m_d, (e_d - e_hi).clamp(min=-2000, max=0).to(dtype=torch.int32))
            h_hi = torch.hypot(r_hi, d_hi)  # strictly in [0.5, sqrt(2))
            m_h, e_h_raw = torch.frexp(h_hi)
            e_h = e_h_raw.to(dtype=torch.int64) + e_hi  # hypot(||g||, d) = m_h * 2^e_h

            # Exact factored cos_t = (m_c) * 2^(e_c) and sin_t = (m_s) * 2^(e_s)
            m_c = torch.where(has_g, m_d / m_h, torch.ones_like(m_h))
            e_c = torch.where(has_g, e_d - e_h, torch.zeros_like(e_h))
            m_s = torch.where(has_g, m_r / m_h, torch.zeros_like(m_h))
            e_s = torch.where(has_g, e_r - e_h, torch.zeros_like(e_h))

            # Preserve sub-coordinate precision when ||g|| <= d (e_r <= e_d), and exponent-factored
            # product when ||g|| > d (subnormal-safe to 2^-1074!)
            cos_small = torch.ldexp(m_c, e_c.clamp(min=-2000, max=0).to(dtype=torch.int32))
            out_small = g_work * cos_small
            out_large = g_unit * torch.ldexp(
                m_d * (r_hi / h_hi), e_d.clamp(min=-2000, max=2000).to(dtype=torch.int32)
            )
            out = torch.where(has_g, torch.where(e_r <= e_d, out_small, out_large), 0.0)

        ctx.save_for_backward(g_unit, m_c, e_c, m_s, e_s, has_g)
        ctx.d_shape = tuple(d_work.shape)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None]:
        g_unit, m_c, e_c, m_s, e_s, has_g = ctx.saved_tensors
        g64 = grad_out.to(dtype=torch.float64)
        g_dot_u = (g64 * g_unit).sum(dim=-1, keepdim=True)

        grad_g: Tensor | None = None
        grad_d: Tensor | None = None
        if ctx.needs_input_grad[0]:
            # Exact analytic dy/dg = cos_t * P_perp + cos_t^3 * P_par (ZERO 1/d overflow, P1-B6-8!)
            g_par = g_dot_u * g_unit
            g_perp = g64 - g_par
            m_perp, e_perp = torch.frexp(g_perp)
            term_perp = torch.where(
                m_perp != 0.0,
                torch.ldexp(
                    m_perp * m_c,
                    (e_perp.to(dtype=torch.int64) + e_c)
                    .clamp(min=-2000, max=2000)
                    .to(dtype=torch.int32),
                ),
                torch.zeros_like(g64),
            )
            m_par, e_par = torch.frexp(g_par)
            term_par = torch.where(
                m_par != 0.0,
                torch.ldexp(
                    m_par * (m_c * m_c * m_c),
                    (e_par.to(dtype=torch.int64) + 3 * e_c)
                    .clamp(min=-2000, max=2000)
                    .to(dtype=torch.int32),
                ),
                torch.zeros_like(g64),
            )
            grad_g = torch.where(has_g, term_perp + term_par, g64)
        if ctx.needs_input_grad[1]:
            # Exact analytic dy/dd = g_unit * sin_t^3 (ZERO 1/d division on subnormals!)
            m_du, e_du = torch.frexp(g_dot_u)
            gd_full = torch.where(
                has_g & (m_du != 0.0) & (m_s != 0.0),
                torch.ldexp(
                    m_du * (m_s * m_s * m_s),
                    (e_du.to(dtype=torch.int64) + 3 * e_s)
                    .clamp(min=-2000, max=2000)
                    .to(dtype=torch.int32),
                ),
                torch.zeros_like(g_dot_u),
            )
            grad_d = _reduce_broadcast_grad(gd_full, ctx.d_shape)
        return grad_g, grad_d


def miras_yaad_clip_tensor_fp64(
    grad_or_delta: Tensor,
    *,
    delta: float | Tensor = 1.0,
    require_finite: bool = True,
) -> Tensor:
    """Overflow/underflow-safe ``C^inf`` MIRAS-Yaad clipping ``g * (1 + ||g||^2/delta^2)^(-1/2)``.

    Operates row-wise along ``dim=-1`` for ``ndim >= 1`` (and routes 0D scalars through the
    exact same differentiable vector formulation so scalar ``g=2, delta=1`` has exact analytic
    derivative ``1/(5*sqrt(5)) = 0.089443``!), matches ``miras_yaad_pseudo_huber_scale`` to
    ``<= 1e-14`` in FP64, preserves exact clipped values AND adjoints across ``[2^-1074, 1e308]``,
    and strictly requires singleton feature axis on token-prefix ``delta`` shapes.
    """
    eff_fin = bool(require_finite) and not _is_cuda_capturing(grad_or_delta.device)
    _assert_ieee_float_tensor(grad_or_delta, "grad_or_delta", require_finite=eff_fin)
    orig_dtype = grad_or_delta.dtype
    g64 = grad_or_delta.to(dtype=torch.float64)
    if isinstance(delta, Tensor):
        _assert_ieee_float_tensor(delta, "yaad_delta", require_finite=eff_fin)
        if eff_fin and delta.numel() > 0 and bool((delta <= 0.0).any().item()):
            raise ValueError("yaad_delta must be strictly positive")
        d64 = _align_ttt_control_tensor(
            delta,
            target_shape=tuple(g64.shape),
            name="yaad_delta",
            device=g64.device,
            dtype=torch.float64,
            trailing_feature_axis=g64.ndim >= 1,
        )
    else:
        df = _assert_positive_finite_float(delta, "yaad_delta")
        d64 = torch.full((), df, dtype=torch.float64, device=g64.device)

    if g64.numel() == 0:
        return grad_or_delta

    is_scalar = g64.ndim == 0
    g_work = g64.unsqueeze(0) if is_scalar else g64
    d_work = d64.unsqueeze(0) if (is_scalar and d64.ndim == 0) else d64
    res = _MirasYaadClipFn.apply(g_work, d_work)
    if is_scalar:
        res = res.squeeze(0)
    return res.to(dtype=orig_dtype)


def _safe_masked_softmax_fp64(logits_64: Tensor, valid_mask: Tensor, dim: int = -1) -> Tensor:
    """Overflow-safe FP64 masked softmax over true valid maximum (exact 0.0 on all-False rows)."""
    vm = valid_mask.to(device=logits_64.device, dtype=torch.bool)
    any_valid = vm.any(dim=dim, keepdim=True)
    neg_inf = torch.full_like(logits_64, -math.inf)
    masked = torch.where(vm, logits_64, neg_inf)
    row_max = torch.where(any_valid, masked.amax(dim=dim, keepdim=True), torch.zeros_like(masked))
    shifted = torch.where(vm, logits_64 - row_max, torch.zeros_like(logits_64))
    exp_v = torch.where(vm, torch.exp(shifted), torch.zeros_like(logits_64))
    denom = torch.where(any_valid, exp_v.sum(dim=dim, keepdim=True), torch.ones_like(row_max))
    return torch.where(any_valid, exp_v / denom, torch.zeros_like(logits_64))


def _reduce_broadcast_grad(grad: Tensor, target_shape: tuple[int, ...]) -> Tensor:
    """Sum gradient axes that were broadcast to match ``target_shape``."""
    g = grad
    while g.ndim > len(target_shape):
        g = g.sum(dim=0)
    for ax, dim_sz in enumerate(target_shape):
        if dim_sz == 1 and g.shape[ax] != 1:
            g = g.sum(dim=ax, keepdim=True)
    return g


def _factored_prox_derivative_fp64(
    h_s: Tensor,
    s_over_h: Tensor,
    e_over_h: Tensor,
    c_eff: Tensor,
    e_eff: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return ``(m_gp, e_gp)`` such that ``F'(u) = m_gp * 2^e_gp >= 1.0`` without overflow."""
    zeros_i = torch.zeros(h_s.shape, device=h_s.device, dtype=torch.int64)
    neg_inf_i = torch.full_like(zeros_i, -100000)

    mc, ec = torch.frexp(c_eff)
    meh, eeh = torch.frexp(e_over_h)
    mh, eh = torch.frexp(h_s)
    t1_nz = (mc > 0.0) & (meh > 0.0) & (mh > 0.0)
    m1 = torch.where(t1_nz, (mc * meh * meh) / torch.where(t1_nz, mh, torch.ones_like(mh)), 0.0)
    e1 = torch.where(
        t1_nz,
        ec.to(dtype=torch.int64) + 2 * eeh.to(dtype=torch.int64) - eh.to(dtype=torch.int64),
        neg_inf_i,
    )

    me, ee = torch.frexp(e_eff)
    w2 = 0.5 * s_over_h * s_over_h + e_over_h * e_over_h
    mw2, ew2 = torch.frexp(w2)
    msh, esh = torch.frexp(torch.sqrt(h_s))
    t2_nz = (me > 0.0) & (mw2 > 0.0) & (msh > 0.0)
    m2 = torch.where(t2_nz, (1.5 * me * mw2) / torch.where(t2_nz, msh, torch.ones_like(msh)), 0.0)
    e2 = torch.where(
        t2_nz,
        ee.to(dtype=torch.int64) + ew2.to(dtype=torch.int64) - esh.to(dtype=torch.int64),
        neg_inf_i,
    )

    e_gp = torch.maximum(torch.maximum(zeros_i, e1), e2)
    m_gp = (
        torch.ldexp(torch.ones_like(h_s), (-e_gp).clamp(min=-2000, max=0).to(dtype=torch.int32))
        + torch.where(
            t1_nz,
            torch.ldexp(m1, (e1 - e_gp).clamp(min=-2000, max=0).to(dtype=torch.int32)),
            torch.zeros_like(h_s),
        )
        + torch.where(
            t2_nz,
            torch.ldexp(m2, (e2 - e_gp).clamp(min=-2000, max=0).to(dtype=torch.int32)),
            torch.zeros_like(h_s),
        )
    )
    return m_gp, e_gp


def _eval_prox_cost_deriv_fp64(
    s_s: Tensor,
    h_s: Tensor,
    c_eff: Tensor,
    e_eff: Tensor,
) -> Tensor:
    """Overflow/underflow-safe ``c * s / h + 1.5 * e * s / sqrt(h)`` for ``s >= 0, h >= 0``."""
    ms, es = torch.frexp(s_s)
    mh, eh = torch.frexp(h_s)
    mc, ec = torch.frexp(c_eff)
    me, ee = torch.frexp(e_eff)
    es64 = es.to(dtype=torch.int64)
    eh64 = eh.to(dtype=torch.int64)
    ec64 = ec.to(dtype=torch.int64)
    ee64 = ee.to(dtype=torch.int64)

    t1_nz = (ms > 0.0) & (mc > 0.0) & (mh > 0.0)
    mh_safe = torch.where(mh > 0.0, mh, torch.ones_like(mh))
    t1 = torch.where(
        t1_nz,
        torch.ldexp(
            (mc * ms) / mh_safe,
            (ec64 + es64 - eh64).clamp(min=-2000, max=2000).to(dtype=torch.int32),
        ),
        torch.zeros_like(s_s),
    )

    msh, esh = torch.frexp(torch.sqrt(h_s))
    esh64 = esh.to(dtype=torch.int64)
    t2_nz = (ms > 0.0) & (me > 0.0) & (msh > 0.0)
    msh_safe = torch.where(msh > 0.0, msh, torch.ones_like(msh))
    t2 = torch.where(
        t2_nz,
        torch.ldexp(
            (1.5 * me * ms) / msh_safe,
            (ee64 + es64 - esh64).clamp(min=-2000, max=2000).to(dtype=torch.int32),
        ),
        torch.zeros_like(s_s),
    )
    return t1 + t2


class _SmoothProxL1Impact32Fn(torch.autograd.Function):
    """Exact strictly-convex smoothed L1 + 3/2-impact proximal operator with implicit diff.

    Solves the globally strictly convex stationarity equation for ``u = w - w_prev``:
        ``F(u) = u + c * u / hypot(u, eps) + 1.5 * eta * u / hypot(u, eps)^(1/2) - d = 0``
    where ``d = z - w_prev``, ``c >= 0``, ``eta >= 0``, ``eps > 0``.
    - Exact zero-cost optimality: when ``c == 0`` and ``eta == 0``, ``w == z`` and ``dw/dz == 1``!
    - Overflow-free across ``z, w_prev in [-1e308, +1e308]`` (incl. ``z - w_prev = ±2e308``)
      and extreme cost-to-epsilon ratios (e.g. ``c = 1e308, eps = 1e-4``) via factored ``frexp``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        z: Tensor,
        w_prev: Tensor,
        c_l1: Tensor,
        eta_impact: Tensor,
        eps_abs: float,
        zero_sync: bool = False,
    ) -> Tensor:
        z64 = z.to(dtype=torch.float64)
        wp64 = w_prev.to(device=z.device, dtype=torch.float64)
        c64 = c_l1.to(device=z.device, dtype=torch.float64)
        e64 = eta_impact.to(device=z.device, dtype=torch.float64)
        z_b, wp_b, c_b, e_b = torch.broadcast_tensors(z64, wp64, c64, e64)

        with torch.no_grad():
            # Handle |z - w_prev| > DBL_MAX (e.g. z=1e308, w_prev=-1e308) via exact d_scale=2
            # coordinate scaling: s_s = s / d_scale solves the exact same convex equation (P1-B6-6)!
            d_raw = z_b - wp_b
            d_ovf = ~torch.isfinite(d_raw)
            d_half = 0.5 * z_b - 0.5 * wp_b
            sign_d = torch.where(d_ovf, torch.sign(d_half), torch.sign(d_raw))
            abs_d_s = torch.where(d_ovf, d_half.abs(), d_raw.abs())
            d_scale = torch.where(d_ovf, torch.full_like(abs_d_s, 2.0), torch.ones_like(abs_d_s))
            sqrt_d_scale = torch.sqrt(d_scale)

            eps_t = torch.full_like(abs_d_s, eps_abs)
            c_eff = c_b / d_scale
            e_eff = e_b / sqrt_d_scale
            eps_eff = eps_t / d_scale

            s_lo = torch.zeros_like(abs_d_s)
            s_hi = abs_d_s.clone()
            zero_cost = (c_b == 0.0) & (e_b == 0.0)

            # Exponent-factored concave lower-bound init s_0 = abs_d_s / g'(0) (NEVER overflows
            # even at c=1e308, eps=1e-4 where g'(0)=1e312 -> lands directly on s*=1e-12, P1-B6-6!)
            eps_nz = eps_eff > 0.0
            m_g0, e_g0 = _factored_prox_derivative_fp64(
                torch.where(eps_nz, eps_eff, torch.ones_like(eps_eff)),
                torch.zeros_like(abs_d_s),
                torch.where(eps_nz, torch.ones_like(abs_d_s), torch.zeros_like(abs_d_s)),
                c_eff,
                e_eff,
            )
            m_d, e_d = torch.frexp(abs_d_s)
            s_init_small = torch.where(
                abs_d_s > 0.0,
                torch.ldexp(
                    m_d / m_g0,
                    (e_d.to(dtype=torch.int64) - e_g0)
                    .clamp(min=-2000, max=2000)
                    .to(dtype=torch.int32),
                ),
                torch.zeros_like(abs_d_s),
            )
            use_hi_init = zero_cost | (
                (c_eff < 1e-16 * abs_d_s)
                & (e_eff < 1e-16 * torch.sqrt(abs_d_s))
                & (eps_eff < 1e-16 * abs_d_s)
            )
            s_s = torch.where(use_hi_init, abs_d_s, s_init_small)
            # When concave lower bound d / F'(0) underflows below 2^-1074, test s_min = 2^-1074:
            # lock s=0 if F(s_min) >= d (exact nearest FP64), else seed s_lo=s_min for geometric
            # bisection (fixes 100-308 order-of-magnitude stall, P1-B6-6)!
            underflow_init = (abs_d_s > 0.0) & (~use_hi_init) & (s_init_small == 0.0)
            no_sync = bool(zero_sync) or _is_cuda_capturing(abs_d_s.device)
            if no_sync or bool(underflow_init.any().item()):
                s_min_t = torch.full_like(abs_d_s, math.ldexp(1.0, -1074))
                h_min = torch.hypot(s_min_t, eps_eff)
                g_min = s_min_t + _eval_prox_cost_deriv_fp64(s_min_t, h_min, c_eff, e_eff)
                lock_zero = underflow_init & (g_min >= abs_d_s)
                s_hi = torch.where(lock_zero, torch.zeros_like(s_hi), s_hi)
                s_lo = torch.where(underflow_init & (~lock_zero), s_min_t, s_lo)
                s_s = torch.where(
                    lock_zero,
                    torch.zeros_like(s_s),
                    torch.where(underflow_init, s_min_t, s_s),
                )

            for _it in range(64):
                h_s = torch.hypot(s_s, eps_eff)
                h_pos = h_s > 0.0
                h_safe = torch.where(h_pos, h_s, torch.ones_like(h_s))
                s_over_h = torch.where(h_pos, s_s / h_safe, torch.zeros_like(s_s))
                e_over_h = torch.where(h_pos, eps_eff / h_safe, torch.zeros_like(s_s))
                g_val = s_s + _eval_prox_cost_deriv_fp64(s_s, h_s, c_eff, e_eff)
                resid = g_val - abs_d_s
                s_lo = torch.where(resid < 0.0, s_s, s_lo)
                s_hi = torch.where(resid > 0.0, s_s, s_hi)

                done = (
                    zero_cost
                    | (abs_d_s == 0.0)
                    | (resid.abs() <= 1e-15 * abs_d_s)
                    | ((s_hi - s_lo) <= 2e-15 * s_hi)
                )
                if (not no_sync) and ((_it & 7) == 7) and bool(done.all().item()):
                    break

                m_gp, e_gp = _factored_prox_derivative_fp64(
                    h_safe, s_over_h, e_over_h, c_eff, e_eff
                )
                m_res, e_res = torch.frexp(resid)
                newton_step = torch.where(
                    m_res != 0.0,
                    torch.ldexp(
                        m_res / m_gp,
                        (e_res.to(dtype=torch.int64) - e_gp)
                        .clamp(min=-2000, max=2000)
                        .to(dtype=torch.int32),
                    ),
                    torch.zeros_like(resid),
                )
                s_new = s_s - newton_step
                in_bracket = (s_new > s_lo) & (s_new < s_hi) & (s_new != s_s)
                use_geo = (s_lo > 0.0) & (s_hi > 16.0 * s_lo)
                s_geo = torch.sqrt(s_lo) * torch.sqrt(s_hi)
                s_arith = 0.5 * s_lo + 0.5 * s_hi
                s_mid = torch.where(use_geo, s_geo, s_arith)
                s_cand = torch.where(in_bracket, s_new, s_mid)
                s_s = torch.where(done, s_s, s_cand)

            s_s = torch.where(abs_d_s == 0.0, torch.zeros_like(s_s), s_s)
            h_f = torch.hypot(s_s, eps_eff)
            cost_deriv_f = d_scale * _eval_prox_cost_deriv_fp64(s_s, h_f, c_eff, e_eff)
            u_raw = d_scale * s_s
            u_fin = torch.isfinite(u_raw)
            use_z_recon = (
                zero_cost
                | (~u_fin)
                | ((u_raw > 0.0) & (cost_deriv_f <= 0.5 * u_raw) & torch.isfinite(cost_deriv_f))
            )
            u_star_safe = torch.where(use_z_recon, torch.zeros_like(u_raw), sign_d * u_raw)
            cost_safe = torch.where(
                use_z_recon, sign_d * cost_deriv_f, torch.zeros_like(cost_deriv_f)
            )
            w_star = torch.where(use_z_recon, z_b - cost_safe, wp_b + u_star_safe)

        ctx.save_for_backward(s_s, d_scale, sign_d, c_b, e_b)
        ctx.eps_abs = eps_abs
        ctx.z_shape = tuple(z.shape)
        ctx.wp_shape = tuple(w_prev.shape)
        ctx.c_shape = tuple(c_l1.shape)
        ctx.e_shape = tuple(eta_impact.shape)
        ctx.z_dtype = z.dtype
        ctx.wp_dtype = w_prev.dtype
        ctx.c_dtype = c_l1.dtype
        ctx.e_dtype = eta_impact.dtype
        ctx.wp_device = w_prev.device
        ctx.c_device = c_l1.device
        ctx.e_device = eta_impact.device
        return w_star.to(dtype=z.dtype)

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, None]:
        s_s, d_scale, sign_d, c_b, e_b = ctx.saved_tensors
        eps_abs = float(ctx.eps_abs)
        g64 = grad_out.to(dtype=torch.float64)
        sqrt_d_scale = torch.sqrt(d_scale)
        eps_eff = torch.full_like(s_s, eps_abs) / d_scale
        c_eff = c_b / d_scale
        e_eff = e_b / sqrt_d_scale

        h_s = torch.hypot(s_s, eps_eff)
        h_pos = h_s > 0.0
        h_safe = torch.where(h_pos, h_s, torch.ones_like(h_s))
        s_over_h = torch.where(h_pos, s_s / h_safe, torch.zeros_like(s_s))
        e_over_h = torch.where(h_pos, eps_eff / h_safe, torch.zeros_like(s_s))
        m_df, e_df = _factored_prox_derivative_fp64(h_safe, s_over_h, e_over_h, c_eff, e_eff)

        m_g, e_g = torch.frexp(g64)
        du_dd = torch.ldexp(1.0 / m_df, (-e_df).clamp(min=-2000, max=2000).to(dtype=torch.int32))

        grad_z: Tensor | None = None
        grad_wp: Tensor | None = None
        grad_c: Tensor | None = None
        grad_e: Tensor | None = None

        if ctx.needs_input_grad[0]:
            gz_elem = torch.where(
                m_g != 0.0,
                torch.ldexp(
                    m_g / m_df,
                    (e_g.to(dtype=torch.int64) - e_df)
                    .clamp(min=-2000, max=2000)
                    .to(dtype=torch.int32),
                ),
                torch.zeros_like(g64),
            )
            gz = _reduce_broadcast_grad(gz_elem, ctx.z_shape)
            grad_z = gz.to(dtype=ctx.z_dtype)
        if ctx.needs_input_grad[1]:
            gwp = _reduce_broadcast_grad(g64 * (1.0 - du_dd), ctx.wp_shape)
            grad_wp = gwp.to(device=ctx.wp_device, dtype=ctx.wp_dtype)
        if ctx.needs_input_grad[2]:
            u_over_h = sign_d * s_over_h
            m_uh, e_uh = torch.frexp(u_over_h)
            gc_elem = -torch.where(
                (m_g != 0.0) & (m_uh != 0.0),
                torch.ldexp(
                    (m_g * m_uh) / m_df,
                    (e_g.to(dtype=torch.int64) + e_uh.to(dtype=torch.int64) - e_df)
                    .clamp(min=-2000, max=2000)
                    .to(dtype=torch.int32),
                ),
                torch.zeros_like(g64),
            )
            gc = _reduce_broadcast_grad(gc_elem, ctx.c_shape)
            grad_c = gc.to(device=ctx.c_device, dtype=ctx.c_dtype)
        if ctx.needs_input_grad[3]:
            psi_prime_signed = sign_d * sqrt_d_scale * torch.sqrt(s_over_h) * torch.sqrt(s_s)
            m_ps, e_ps = torch.frexp(psi_prime_signed)
            ge_elem = -torch.where(
                (m_g != 0.0) & (m_ps != 0.0),
                torch.ldexp(
                    (1.5 * m_g * m_ps) / m_df,
                    (e_g.to(dtype=torch.int64) + e_ps.to(dtype=torch.int64) - e_df)
                    .clamp(min=-2000, max=2000)
                    .to(dtype=torch.int32),
                ),
                torch.zeros_like(g64),
            )
            ge = _reduce_broadcast_grad(ge_elem, ctx.e_shape)
            grad_e = ge.to(device=ctx.e_device, dtype=ctx.e_dtype)

        return grad_z, grad_wp, grad_c, grad_e, None, None


def smooth_prox_l1_impact32_fp64(
    z: Tensor,
    w_prev: Tensor,
    *,
    c_l1: float | Tensor,
    eta_impact: float | Tensor,
    eps_abs: float = 1e-4,
    tau_softplus: float = 1e-3,
    eps_root: float = 1e-6,
    require_finite: bool = True,
    zero_sync: bool = False,
) -> Tensor:
    """Exact ``C^inf`` smoothed convex proximal operator for ``c_l1 * |u| + eta * |u|^{3/2}``.

    Solves the strictly convex first-order stationarity equation
    ``u + c_l1 * u / hypot(u, eps_abs) + 1.5 * eta * u / hypot(u, eps_abs)^(1/2) = z - w_prev``
    in IEEE FP64 with exact implicit differentiation:
    - Exact zero-cost optimality (``c_l1 == 0, eta_impact == 0 => w == z, dw/dz == 1`` everywhere).
    - Exact odd symmetry & zero trade at ``z == w_prev`` with strictly positive slope ``1 / F'(0)``.
    - Overflow-free across ``[-1e308, +1e308]`` and exact FP64 ``torch.autograd.gradcheck``.
    """
    eff_fin = bool(require_finite) and not _is_cuda_capturing(z.device)
    _assert_ieee_float_tensor(z, "z", require_finite=eff_fin)
    _assert_ieee_float_tensor(w_prev, "w_prev", require_finite=eff_fin)
    eps_a = _assert_positive_finite_float(eps_abs, "eps_abs")
    _assert_positive_finite_float(tau_softplus, "tau_softplus")
    _assert_positive_finite_float(eps_root, "eps_root")

    if isinstance(c_l1, Tensor):
        _assert_ieee_float_tensor(c_l1, "c_l1", require_finite=eff_fin)
        if eff_fin and c_l1.numel() > 0 and bool((c_l1 < 0.0).any().item()):
            raise ValueError("c_l1 must be >= 0")
        c_t = c_l1
    else:
        c_f = _assert_nonneg_finite_float(c_l1, "c_l1")
        c_t = torch.full((), c_f, device=z.device, dtype=torch.float64)

    if isinstance(eta_impact, Tensor):
        _assert_ieee_float_tensor(eta_impact, "eta_impact", require_finite=eff_fin)
        if eff_fin and eta_impact.numel() > 0 and bool((eta_impact < 0.0).any().item()):
            raise ValueError("eta_impact must be >= 0")
        e_t = eta_impact
    else:
        e_f = _assert_nonneg_finite_float(eta_impact, "eta_impact")
        e_t = torch.full((), e_f, device=z.device, dtype=torch.float64)

    try:
        torch.broadcast_shapes(z.shape, w_prev.shape, c_t.shape, e_t.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"Incompatible shapes for smooth_prox_l1_impact32_fp64: "
            f"z={tuple(z.shape)}, w_prev={tuple(w_prev.shape)}, "
            f"c_l1={tuple(c_t.shape)}, eta_impact={tuple(e_t.shape)}"
        ) from exc

    if z.numel() == 0:
        return z
    return _SmoothProxL1Impact32Fn.apply(z, w_prev, c_t, e_t, eps_a, bool(zero_sync))


def _dd_backsolve_upper(
    r_h: Tensor, r_l: Tensor, rhs_h: Tensor, rhs_l: Tensor
) -> tuple[Tensor, Tensor]:
    """106-bit double-double upper-triangular back-substitution ``R @ x = rhs``."""
    k_dim = int(rhs_h.shape[-1])
    x_h_cols: list[Tensor] = [torch.zeros_like(rhs_h[..., 0]) for _ in range(k_dim)]
    x_l_cols: list[Tensor] = [torch.zeros_like(rhs_l[..., 0]) for _ in range(k_dim)]
    for i in range(k_dim - 1, -1, -1):
        acc_h = rhs_h[..., i]
        acc_l = rhs_l[..., i]
        for j in range(i + 1, k_dim):
            ph, pl = _dd_mul(r_h[..., i, j], r_l[..., i, j], x_h_cols[j], x_l_cols[j])
            acc_h, acc_l = _dd_add(acc_h, acc_l, -ph, -pl)
        diag_h = r_h[..., i, i]
        diag_l = r_l[..., i, i]
        safe = diag_h.abs() > 0.0
        sd_h = torch.where(safe, diag_h, torch.ones_like(diag_h))
        sd_l = torch.where(safe, diag_l, torch.zeros_like(diag_l))
        xh, xl = _dd_div(acc_h, acc_l, sd_h, sd_l)
        x_h_cols[i] = torch.where(safe, xh, torch.zeros_like(xh))
        x_l_cols[i] = torch.where(safe, xl, torch.zeros_like(xl))
    return torch.stack(x_h_cols, dim=-1), torch.stack(x_l_cols, dim=-1)


def _dd_forward_solve_lower_t(
    r_h: Tensor, r_l: Tensor, rhs_h: Tensor, rhs_l: Tensor
) -> tuple[Tensor, Tensor]:
    """Exact 106-bit DD forward substitution for ``R^T y = rhs`` with upper-triangular ``R``."""
    k_dim = int(rhs_h.shape[-1])
    y_h_cols: list[Tensor] = [torch.zeros_like(rhs_h[..., 0]) for _ in range(k_dim)]
    y_l_cols: list[Tensor] = [torch.zeros_like(rhs_l[..., 0]) for _ in range(k_dim)]
    for i in range(k_dim):
        acc_h = rhs_h[..., i]
        acc_l = rhs_l[..., i]
        for j in range(i):
            ph, pl = _dd_mul(r_h[..., j, i], r_l[..., j, i], y_h_cols[j], y_l_cols[j])
            acc_h, acc_l = _dd_add(acc_h, acc_l, -ph, -pl)
        diag_h = r_h[..., i, i]
        diag_l = r_l[..., i, i]
        safe = diag_h.abs() > 0.0
        sd_h = torch.where(safe, diag_h, torch.ones_like(diag_h))
        sd_l = torch.where(safe, diag_l, torch.zeros_like(diag_l))
        yh, yl = _dd_div(acc_h, acc_l, sd_h, sd_l)
        y_h_cols[i] = torch.where(safe, yh, torch.zeros_like(yh))
        y_l_cols[i] = torch.where(safe, yl, torch.zeros_like(yl))
    return torch.stack(y_h_cols, dim=-1), torch.stack(y_l_cols, dim=-1)


def _dd_eval_ridge_subspace_exact(
    vec: Tensor,
    u_h: Tensor,
    u_l: Tensor,
    active_u: Tensor,
    l_s_h: Tensor,
    l_s_l: Tensor,
    row_sh: Tensor,
    rw_h: Tensor,
    rw_l: Tensor,
    ridge_lambda: float,
) -> tuple[Tensor, Tensor]:
    """Evaluate exact cancellation-free ridge residual ``r = v_perp + U (lam D_W^-1 t)`` & ``beta``.

    Eliminates subtraction of nearly equal projections at original score scale (e.g.
    ``B = 2^53 v, s = 2*2^106 v, lam = 1 -> exact v``) AND keeps row exponents separate across
    triangular solves (e.g. ``B = [2^1000 v, u], s = u -> finite primal & VJP``, ``P1-B6-4``)!
    """
    v_max = vec.abs().amax(dim=-1, keepdim=True)
    has_v = v_max > 0.0
    _, v_exp = torch.frexp(torch.where(has_v, v_max, torch.ones_like(v_max)))
    v_sh = (v_exp - 1).to(dtype=torch.int64)
    v_u = torch.where(has_v, torch.ldexp(vec, (-v_sh).to(dtype=torch.int32)), 0.0)
    z_u = torch.zeros_like(v_u)
    k_fac = int(u_h.shape[-1])

    # 1) 2-pass 106-bit DD projection onto orthonormal basis U of col(B): v_u = v_perp_u + U alpha_u
    alpha_h_list = [torch.zeros_like(v_u[..., 0]) for _ in range(k_fac)]
    alpha_l_list = [torch.zeros_like(v_u[..., 0]) for _ in range(k_fac)]
    rem_h = v_u.clone()
    rem_l = z_u.clone()
    for _ in range(2):
        for j in range(k_fac):
            act_j = active_u[..., j]
            uj_h = u_h[..., j]
            uj_l = u_l[..., j]
            ph, pl = _dd_mul(uj_h, uj_l, rem_h, rem_l)
            dj_h, dj_l = _dd_sum_axis(ph, pl, dim=-1)
            dj_h = torch.where(act_j, dj_h, torch.zeros_like(dj_h))
            dj_l = torch.where(act_j, dj_l, torch.zeros_like(dj_l))
            alpha_h_list[j], alpha_l_list[j] = _dd_add(alpha_h_list[j], alpha_l_list[j], dj_h, dj_l)
            sh, sl = _dd_mul(dj_h.unsqueeze(-1), dj_l.unsqueeze(-1), uj_h, uj_l)
            rem_h, rem_l = _dd_add(rem_h, rem_l, -sh, -sl)

    v_perp = torch.where(
        has_v,
        torch.ldexp(rem_h + rem_l, v_sh.clamp(min=-2000, max=2000).to(dtype=torch.int32)),
        torch.zeros_like(vec),
    )

    # 2) Exponent-separated solve of (D_W R_W^T R_W D_W) z = alpha (alpha = alpha_u * 2^v_sh):
    #    Scale rhs_i = alpha_u_i * 2^(v_sh - row_sh_i) by common shift rhs_sh into [-2, 2]!
    alpha_h = torch.stack(alpha_h_list, dim=-1)  # (*lead, K)
    alpha_l = torch.stack(alpha_l_list, dim=-1)
    a_nz = active_u & (alpha_h != 0.0)
    _, a_exp = torch.frexp(torch.where(a_nz, alpha_h.abs(), torch.ones_like(alpha_h)))
    rhs_exp_i = torch.where(
        a_nz,
        a_exp.to(dtype=torch.int64) - 1 + v_sh - row_sh,
        torch.full_like(row_sh, -100000),
    )
    has_rhs = a_nz.any(dim=-1, keepdim=True)
    rhs_sh = torch.where(has_rhs, rhs_exp_i.amax(dim=-1, keepdim=True), torch.zeros_like(v_sh))
    shift_in = (v_sh - row_sh - rhs_sh).clamp(min=-2000, max=2000).to(dtype=torch.int32)
    rhs_h = torch.where(a_nz, torch.ldexp(alpha_h, shift_in), torch.zeros_like(alpha_h))
    rhs_l = torch.where(a_nz, torch.ldexp(alpha_l, shift_in), torch.zeros_like(alpha_l))

    y_h, y_l = _dd_forward_solve_lower_t(rw_h, rw_l, rhs_h, rhs_l)
    t_h, t_l = _dd_backsolve_upper(rw_h, rw_l, y_h, y_l)

    # 3) Exact cancellation-free in-subspace residual r_par = U (lam * D_W^-1 * t * 2^rhs_sh)
    m_lam, e_lam = math.frexp(ridge_lambda)
    t_val = t_h + t_l
    m_t, e_t = torch.frexp(t_val)
    z_lam_exp = (e_t.to(dtype=torch.int64) + int(e_lam) + rhs_sh - row_sh).clamp(
        min=-2000, max=2000
    )
    z_lam = torch.where(
        active_u & (m_t != 0.0),
        torch.ldexp(m_t * m_lam, z_lam_exp.to(dtype=torch.int32)),
        torch.zeros_like(t_val),
    )
    # Recombine U @ z_lam in FP64 (sum of <= K terms) and add to exact v_perp!
    r_par = (u_h * z_lam.unsqueeze(-2)).sum(dim=-1)
    resid = v_perp + r_par

    # 4) Exact beta = L^T z = L_s^T (t * 2^rhs_sh) (row_sh cancels identically!)
    beta_cols: list[Tensor] = []
    for c_j in range(k_fac):
        ph, pl = _dd_mul(l_s_h[..., c_j], l_s_l[..., c_j], t_h, t_l)
        bj_h, bj_l = _dd_sum_axis(ph, pl, dim=-1)
        bj = bj_h + bj_l
        m_b, e_b = torch.frexp(bj)
        b_exp_tot = (e_b.to(dtype=torch.int64) + rhs_sh.squeeze(-1)).clamp(min=-2000, max=2000)
        beta_cols.append(
            torch.where(
                has_rhs.squeeze(-1) & (m_b != 0.0),
                torch.ldexp(m_b, b_exp_tot.to(dtype=torch.int32)),
                torch.zeros_like(bj),
            )
        )
    beta = torch.stack(beta_cols, dim=-1)
    return resid, beta


def _overflow_safe_mean_fp64(x: Tensor, dim: int) -> Tensor:
    """Overflow/underflow-safe FP64 mean along ``dim`` with ``keepdim=True`` (P1-B6-4)."""
    n_f = float(x.shape[dim])
    if n_f <= 1.0:
        return x
    max_a = x.abs().amax(dim=dim, keepdim=True)
    use_div_first = max_a > (1e300 / n_f)
    x_small = torch.where(use_div_first, torch.zeros_like(x), x)
    return torch.where(
        use_div_first,
        (x / n_f).sum(dim=dim, keepdim=True),
        x_small.mean(dim=dim, keepdim=True),
    )


class _ScaledRidgeNeutralizeFn(torch.autograd.Function):
    """Exact 106-bit DD subspace ridge neutralization (`B = U L`, zero subtraction cancellation)."""

    @staticmethod
    def forward(ctx: Any, scores: Tensor, factor_loadings: Tensor, ridge_lambda: float) -> Tensor:
        s64 = scores.to(dtype=torch.float64)
        b64 = factor_loadings.to(device=scores.device, dtype=torch.float64)
        n_assets = int(s64.shape[-1])
        k_fac = int(b64.shape[-1])

        # Exact unpenalized intercept elimination FIRST (overflow-safe up to 1e308, P1-B6-4!)
        s_tilde = s64 - _overflow_safe_mean_fp64(s64, dim=-1)
        if k_fac == 0 or n_assets <= 1:
            ctx.k_fac = 0
            ctx.s_dtype = scores.dtype
            ctx.b_dtype = factor_loadings.dtype
            ctx.b_device = factor_loadings.device
            ctx.b_shape = tuple(factor_loadings.shape)
            ctx.n_assets = n_assets
            return s_tilde.to(dtype=scores.dtype)

        with torch.no_grad():
            b_tilde = b64 - _overflow_safe_mean_fp64(b64, dim=-2)  # (*lead, N, K)
            sqrt_lam = math.sqrt(ridge_lambda)
            _, sq_lam_exp = math.frexp(sqrt_lam)
            lead = b_tilde.shape[:-2]

            # Per-column exact power-of-2 prescaling so orthogonal columns of wildly different
            # scales (e.g. [2^1000 v, u]) NEVER underflow one another!
            b_col_max = b_tilde.abs().amax(dim=-2)  # (*lead, K)
            b_col_nz = b_col_max > 0.0
            _, b_col_exp = torch.frexp(torch.where(b_col_nz, b_col_max, torch.ones_like(b_col_max)))
            b_col_sh = (b_col_exp - 1).to(dtype=torch.int64)  # (*lead, K)

            # 1) 2-pass 106-bit DD-MGS on B_tilde -> orthonormal basis U (*lead, N, K) + exact R_B
            u_h_cols: list[Tensor] = []
            u_l_cols: list[Tensor] = []
            act_cols: list[Tensor] = []
            rb_h = torch.zeros((*lead, k_fac, k_fac), device=b64.device, dtype=torch.float64)
            rb_l = torch.zeros_like(rb_h)
            for j in range(k_fac):
                col_j = b_tilde[..., j]
                nz_j = b_col_nz[..., j]
                sh_j = b_col_sh[..., j]
                vh = torch.where(
                    nz_j.unsqueeze(-1),
                    torch.ldexp(col_j, (-sh_j).unsqueeze(-1).to(dtype=torch.int32)),
                    torch.zeros_like(col_j),
                )
                vl = torch.zeros_like(vh)
                orig_abs = vh.abs()
                proj_abs = torch.zeros_like(vh)
                for _ in range(2):
                    for i in range(j):
                        act_i = act_cols[i]
                        ph, pl = _dd_mul(u_h_cols[i], u_l_cols[i], vh, vl)
                        dh, dl = _dd_sum_axis(ph, pl, dim=-1)
                        dh = torch.where(act_i, dh, torch.zeros_like(dh))
                        dl = torch.where(act_i, dl, torch.zeros_like(dl))
                        rb_h[..., i, j], rb_l[..., i, j] = _dd_add(
                            rb_h[..., i, j], rb_l[..., i, j], dh, dl
                        )
                        sh, sl = _dd_mul(
                            dh.unsqueeze(-1), dl.unsqueeze(-1), u_h_cols[i], u_l_cols[i]
                        )
                        proj_abs = proj_abs + sh.abs()
                        vh, vl = _dd_add(vh, vl, -sh, -sl)
                # Zero ONLY coordinates with 106-bit DD subtraction dust (proj_abs > 0 and
                # |vh| <= 1e-28 * (|orig| + |proj|)), preserving disjoint-support coordinates
                # across arbitrary exponent gaps (e.g. [2^100 v, 2^100 v + u], P1-B6-4)!
                dd_dust = (proj_abs > 0.0) & (vh.abs() <= 1e-28 * (orig_abs + proj_abs))
                vh = torch.where(dd_dust, torch.zeros_like(vh), vh)
                vl = torch.where(dd_dust, torch.zeros_like(vl), vl)
                vmax = vh.abs().amax(dim=-1, keepdim=True)
                has_rem = nz_j.unsqueeze(-1) & (vmax > 0.0)
                _, v_exp = torch.frexp(torch.where(has_rem, vmax, torch.ones_like(vmax)))
                v_shift = (v_exp - 1).clamp(min=-1074, max=1022).to(dtype=torch.int32)
                vh_s = torch.where(has_rem, torch.ldexp(vh, -v_shift), torch.zeros_like(vh))
                vl_s = torch.where(has_rem, torch.ldexp(vl, -v_shift), torch.zeros_like(vl))
                n2h, n2l = _dd_sum_axis(*_dd_mul(vh_s, vl_s, vh_s, vl_s), dim=-1)
                safe_n2h = torch.where(has_rem.squeeze(-1), n2h, torch.ones_like(n2h))
                safe_n2l = torch.where(has_rem.squeeze(-1), n2l, torch.zeros_like(n2l))
                nh, nl = _dd_sqrt(safe_n2h, safe_n2l)
                norm_j_h = torch.where(
                    has_rem.squeeze(-1), torch.ldexp(nh, v_shift.squeeze(-1)), torch.zeros_like(nh)
                )
                norm_j_l = torch.where(
                    has_rem.squeeze(-1), torch.ldexp(nl, v_shift.squeeze(-1)), torch.zeros_like(nl)
                )
                act_j = has_rem.squeeze(-1) & (norm_j_h > 0.0)
                rb_h[..., j, j] = torch.where(act_j, norm_j_h, torch.zeros_like(norm_j_h))
                rb_l[..., j, j] = torch.where(act_j, norm_j_l, torch.zeros_like(norm_j_l))
                qh, ql = _dd_div(vh_s, vl_s, nh.unsqueeze(-1), nl.unsqueeze(-1))
                u_h_cols.append(torch.where(act_j.unsqueeze(-1), qh, torch.zeros_like(qh)))
                u_l_cols.append(torch.where(act_j.unsqueeze(-1), ql, torch.zeros_like(ql)))
                act_cols.append(act_j)

            u_h = torch.stack(u_h_cols, dim=-1)  # (*lead, N, K)
            u_l = torch.stack(u_l_cols, dim=-1)
            active_u = torch.stack(act_cols, dim=-1)  # (*lead, K)

            # 2) Row-scaled L = U^T B_tilde = D_W L_s so W = [L_s^T; diag(sqrt_lam * D_W^-1)]
            #    has O(1) column norms and NEVER overflows or underflows!
            rb_nz = rb_h != 0.0
            _, rb_exp = torch.frexp(torch.where(rb_nz, rb_h.abs(), torch.ones_like(rb_h)))
            entry_exp = torch.where(
                rb_nz,
                rb_exp.to(dtype=torch.int64) - 1 + b_col_sh.unsqueeze(-2),
                torch.full_like(rb_exp, -100000, dtype=torch.int64),
            )
            row_max_exp = entry_exp.amax(dim=-1)  # (*lead, K)
            row_sh = torch.maximum(
                row_max_exp, torch.full_like(row_max_exp, int(sq_lam_exp) - 1)
            )  # (*lead, K)
            l_shift = (b_col_sh.unsqueeze(-2) - row_sh.unsqueeze(-1)).clamp(min=-2000, max=2000)
            l_s_h = torch.where(rb_nz, torch.ldexp(rb_h, l_shift.to(dtype=torch.int32)), 0.0)
            l_s_l = torch.where(rb_nz, torch.ldexp(rb_l, l_shift.to(dtype=torch.int32)), 0.0)

            reg_shift = (-row_sh).clamp(min=-2000, max=2000).to(dtype=torch.int32)
            reg_diag = torch.ldexp(torch.full_like(rb_h[..., 0], sqrt_lam), reg_shift)  # (*lead, K)

            # 3) 2-pass 106-bit DD-MGS on W = [L_s^T; diag(reg_diag)] -> exact upper-tri R_W!
            eye_k = torch.eye(k_fac, device=b64.device, dtype=torch.float64).expand(
                (*lead, k_fac, k_fac)
            )
            wh = torch.cat([l_s_h.transpose(-2, -1), eye_k * reg_diag.unsqueeze(-2)], dim=-2)
            wl = torch.cat([l_s_l.transpose(-2, -1), torch.zeros_like(eye_k)], dim=-2)
            qw_h_cols: list[Tensor] = []
            qw_l_cols: list[Tensor] = []
            rw_h = torch.zeros((*lead, k_fac, k_fac), device=b64.device, dtype=torch.float64)
            rw_l = torch.zeros_like(rw_h)
            for j in range(k_fac):
                vh = wh[..., j].clone()
                vl = wl[..., j].clone()
                for _ in range(2):
                    for i in range(j):
                        ph, pl = _dd_mul(qw_h_cols[i], qw_l_cols[i], vh, vl)
                        dh, dl = _dd_sum_axis(ph, pl, dim=-1)
                        rw_h[..., i, j], rw_l[..., i, j] = _dd_add(
                            rw_h[..., i, j], rw_l[..., i, j], dh, dl
                        )
                        sh, sl = _dd_mul(
                            dh.unsqueeze(-1), dl.unsqueeze(-1), qw_h_cols[i], qw_l_cols[i]
                        )
                        vh, vl = _dd_add(vh, vl, -sh, -sl)
                vmax = vh.abs().amax(dim=-1, keepdim=True).clamp(min=2.0**-1000)
                _, v_exp = torch.frexp(vmax)
                v_shift = (v_exp - 1).clamp(min=-1000, max=1022).to(dtype=torch.int32)
                vh_s = torch.ldexp(vh, -v_shift)
                vl_s = torch.ldexp(vl, -v_shift)
                n2h, n2l = _dd_sum_axis(*_dd_mul(vh_s, vl_s, vh_s, vl_s), dim=-1)
                nh, nl = _dd_sqrt(n2h, n2l)
                rw_h[..., j, j] = torch.ldexp(nh, v_shift.squeeze(-1))
                rw_l[..., j, j] = torch.ldexp(nl, v_shift.squeeze(-1))
                qh, ql = _dd_div(vh_s, vl_s, nh.unsqueeze(-1), nl.unsqueeze(-1))
                qw_h_cols.append(qh)
                qw_l_cols.append(ql)

            resid, beta_eff = _dd_eval_ridge_subspace_exact(
                s_tilde, u_h, u_l, active_u, l_s_h, l_s_l, row_sh, rw_h, rw_l, ridge_lambda
            )

        ctx.save_for_backward(u_h, u_l, active_u, l_s_h, l_s_l, row_sh, rw_h, rw_l, beta_eff, resid)
        ctx.k_fac = k_fac
        ctx.n_assets = n_assets
        ctx.ridge_lambda = ridge_lambda
        ctx.s_dtype = scores.dtype
        ctx.b_dtype = factor_loadings.dtype
        ctx.b_device = factor_loadings.device
        ctx.b_shape = tuple(factor_loadings.shape)
        return resid.to(dtype=scores.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        g64 = grad_out.to(dtype=torch.float64)
        # Detect non-finite cotangents per row so NaN/Inf is NEVER silently zeroed (P1-B6-24)!
        row_nonfin = (~torch.isfinite(g64)).any(dim=-1, keepdim=True)
        g64_safe = torch.where(row_nonfin, torch.zeros_like(g64), g64)
        g_tilde = g64_safe - _overflow_safe_mean_fp64(g64_safe, dim=-1)
        if ctx.k_fac == 0:
            gs64 = torch.where(row_nonfin, torch.full_like(g_tilde, math.nan), g_tilde)
            gs = gs64.to(dtype=ctx.s_dtype) if ctx.needs_input_grad[0] else None
            gb = (
                torch.zeros(ctx.b_shape, device=ctx.b_device, dtype=ctx.b_dtype)
                if ctx.needs_input_grad[1]
                else None
            )
            return gs, gb, None

        u_h, u_l, active_u, l_s_h, l_s_l, row_sh, rw_h, rw_l, beta_eff, resid = ctx.saved_tensors
        q_dual, gamma_eff = _dd_eval_ridge_subspace_exact(
            g_tilde, u_h, u_l, active_u, l_s_h, l_s_l, row_sh, rw_h, rw_l, float(ctx.ridge_lambda)
        )

        grad_s: Tensor | None = None
        grad_b: Tensor | None = None
        if ctx.needs_input_grad[0]:
            qs64 = torch.where(row_nonfin, torch.full_like(q_dual, math.nan), q_dual)
            grad_s = qs64.to(dtype=ctx.s_dtype)
        if ctx.needs_input_grad[1]:
            gb64 = -(
                q_dual.unsqueeze(-1) * beta_eff.unsqueeze(-2)
                + resid.unsqueeze(-1) * gamma_eff.unsqueeze(-2)
            )
            gb64 = torch.where(row_nonfin.unsqueeze(-1), torch.full_like(gb64, math.nan), gb64)
            grad_b = gb64.to(device=ctx.b_device, dtype=ctx.b_dtype)
        return grad_s, grad_b, None


def _differentiable_factor_neutralize_fp64(
    scores: Tensor,
    factor_loadings: Tensor,
    *,
    ridge_lambda: float = 1e-4,
) -> Tensor:
    """Rank-aware, scale-safe FP64 ridge factor neutralization with separate exact intercept."""
    _assert_ieee_float_tensor(scores, "scores")
    _assert_ieee_float_tensor(factor_loadings, "factor_loadings")
    lam = _assert_positive_finite_float(ridge_lambda, "ridge_lambda")
    if factor_loadings.shape[:-1] != scores.shape:
        raise ValueError(
            f"factor_loadings prefix {tuple(factor_loadings.shape[:-1])} != "
            f"scores shape {tuple(scores.shape)}"
        )
    if int(scores.shape[-1]) == 0:
        return scores
    return _ScaledRidgeNeutralizeFn.apply(scores, factor_loadings, lam)


def _solve_translated_kkt_1d_rows(
    z_2d: Tensor,
    lo_2d: Tensor,
    hi_2d: Tensor,
    fm_2d: Tensor,
    tgt_2d: Tensor,
    n_bisect: int,
    *,
    zero_sync: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """2-pass translated-coordinate exact KKT dual solver (safe across ``[-1e308, +1e308]``).

    Returns ``(w_free_star, active_mask, is_lo_mask, is_hi_mask)`` all of shape ``(M, N)``.
    All discrete breakpoint sorting runs strictly inside ``torch.no_grad()``.
    """
    n_rows, n_assets = z_2d.shape
    ff_2d = fm_2d.to(dtype=torch.float64)
    has_free = fm_2d.any(dim=-1, keepdim=True)
    if n_assets == 0:
        empty_b = torch.zeros_like(fm_2d)
        return torch.zeros_like(z_2d), empty_b, empty_b, empty_b

    def _eval_s(vals: Tensor, mu_v: Tensor, mask_v: Tensor) -> Tensor:
        clipped = torch.clamp(vals - mu_v, min=lo_2d, max=hi_2d)
        return torch.where(mask_v, clipped, torch.zeros_like(clipped)).sum(dim=-1, keepdim=True)

    # Pass 1: Coarse breakpoint search in original coordinates to find the active cluster anchor
    bp_lo_1 = torch.where(
        fm_2d, (z_2d - hi_2d).clamp(min=-1.7e308, max=1.7e308), torch.full_like(z_2d, float("inf"))
    )
    bp_hi_1 = torch.where(
        fm_2d, (z_2d - lo_2d).clamp(min=-1.7e308, max=1.7e308), torch.full_like(z_2d, float("inf"))
    )
    bps_1 = torch.sort(torch.cat([bp_lo_1, bp_hi_1], dim=-1), dim=-1).values
    n_bp_1 = (2 * fm_2d.sum(dim=-1, keepdim=True)).clamp(min=1)

    idx_lo = torch.zeros((n_rows, 1), device=z_2d.device, dtype=torch.long)
    idx_hi = (n_bp_1 - 1).clamp(min=0)
    n_steps = int(math.ceil(math.log2(max(2 * n_assets, 2)))) + 2
    for _ in range(n_steps):
        idx_mid = (idx_lo + idx_hi) // 2
        mu_c = torch.gather(bps_1, -1, idx_mid)
        s_c = _eval_s(z_2d, mu_c, fm_2d)
        go_right = s_c > tgt_2d
        idx_lo = torch.where(go_right, idx_mid, idx_lo)
        idx_hi = torch.where(go_right, idx_hi, idx_mid)

    idx_r = torch.minimum(idx_lo + 1, (n_bp_1 - 1).clamp(min=0))
    p_l = torch.gather(bps_1, -1, idx_lo)
    p_r = torch.gather(bps_1, -1, idx_r)
    p_l = torch.where(torch.isfinite(p_l), p_l, torch.zeros_like(p_l))
    p_r = torch.where(torch.isfinite(p_r), p_r, p_l)

    # Select exact active cluster center c_active in {p_l, c_mid, p_r} so re-centering r = z - c
    # restores full 53-bit precision even for z = (1e200, 1e200) or (1e200, 1e200, -1e200, -1e200)!
    c_mid = 0.5 * p_l + 0.5 * p_r
    s_mid = _eval_s(z_2d, c_mid, fm_2d)
    c_active = torch.where(s_mid < tgt_2d, p_l, torch.where(s_mid > tgt_2d, p_r, c_mid))
    c_active = torch.where(has_free, c_active, torch.zeros_like(c_active))

    # Pass 2: Translate coordinates r = z - c_active; handle +-inf non-active coords analytically!
    r_raw = z_2d - c_active
    pos_inf_m = fm_2d & torch.isposinf(r_raw)
    neg_inf_m = fm_2d & torch.isneginf(r_raw)
    fin_m = fm_2d & torch.isfinite(r_raw)
    sat_sum = torch.where(pos_inf_m, hi_2d, torch.zeros_like(hi_2d)).sum(
        dim=-1, keepdim=True
    ) + torch.where(neg_inf_m, lo_2d, torch.zeros_like(lo_2d)).sum(dim=-1, keepdim=True)
    tgt_fin = tgt_2d - sat_sum
    r_fin = torch.where(fin_m, r_raw, torch.zeros_like(r_raw))

    bp_lo_2 = torch.where(
        fin_m,
        (r_fin - hi_2d).clamp(min=-1.7e308, max=1.7e308),
        torch.full_like(r_fin, float("inf")),
    )
    bp_hi_2 = torch.where(
        fin_m,
        (r_fin - lo_2d).clamp(min=-1.7e308, max=1.7e308),
        torch.full_like(r_fin, float("inf")),
    )
    bps_2 = torch.sort(torch.cat([bp_lo_2, bp_hi_2], dim=-1), dim=-1).values
    n_bp_2 = (2 * fin_m.sum(dim=-1, keepdim=True)).clamp(min=1)

    j_lo = torch.zeros((n_rows, 1), device=z_2d.device, dtype=torch.long)
    j_hi = (n_bp_2 - 1).clamp(min=0)
    for _ in range(n_steps):
        j_mid = (j_lo + j_hi) // 2
        nu_c = torch.gather(bps_2, -1, j_mid)
        s_c = _eval_s(r_fin, nu_c, fin_m)
        go_right = s_c > tgt_fin
        j_lo = torch.where(go_right, j_mid, j_lo)
        j_hi = torch.where(go_right, j_hi, j_mid)

    j_r = torch.minimum(j_lo + 1, (n_bp_2 - 1).clamp(min=0))
    q_l = torch.gather(bps_2, -1, j_lo)
    q_r = torch.gather(bps_2, -1, j_r)
    q_l = torch.where(torch.isfinite(q_l), q_l, torch.zeros_like(q_l))
    q_r = torch.where(torch.isfinite(q_r), q_r, q_l)

    s_ql = _eval_s(r_fin, q_l, fin_m)
    s_qr = _eval_s(r_fin, q_r, fin_m)

    # Exact closed-form linear solve on interior of (q_l, q_r), anchored at smaller-magnitude
    # endpoint nu_anchor so tiny targets on [0, 1] (v=1e-25, 1e-317) AND huge asymmetric boxes
    # (lo=-1e25..-1e300, tgt=0.2) NEVER lose bits through nu_mid (P0-B6-8)!
    nu_mid = 0.5 * q_l + 0.5 * q_r
    diff_mid = r_fin - nu_mid
    in_int = fin_m & (diff_mid > lo_2d) & (diff_mid < hi_2d)
    cnt_int = in_int.to(dtype=torch.float64).sum(dim=-1, keepdim=True)
    clamped_vec = torch.where(
        fin_m & ~in_int,
        torch.clamp(diff_mid, min=lo_2d, max=hi_2d),
        torch.zeros_like(r_fin),
    )
    clamped_val = clamped_vec.sum(dim=-1, keepdim=True)

    # Anchor at minimum-magnitude point in [q_l, q_r] (exact 0.0 whenever q_l <= 0 <= q_r!)
    # so symmetric [-0.3, 0.3], unit [0, 1], AND asymmetric [-1e300, 1] boxes all keep 53-bit!
    nu_anchor = torch.zeros_like(q_l).clamp(min=q_l, max=q_r)
    diff_anc = torch.where(
        in_int,
        torch.clamp(r_fin - nu_anchor, min=lo_2d, max=hi_2d),
        torch.zeros_like(r_fin),
    )
    cnt_int_safe = cnt_int.clamp(min=1.0)
    delta_nu_raw = torch.where(
        cnt_int > 0.5,
        (diff_anc / cnt_int_safe).sum(dim=-1, keepdim=True)
        + (clamped_val - tgt_fin) / cnt_int_safe,
        torch.zeros_like(cnt_int),
    )
    delta_nu = delta_nu_raw.clamp(min=q_l - nu_anchor, max=q_r - nu_anchor)
    nu_lin = nu_anchor + delta_nu
    # Direct primal reconstruction w_lin_primal = diff_anc - delta_nu on in_int (zero dual offset
    # loss even when |nu_anchor| >> |delta_nu|!)
    raw_primal = torch.where(in_int, diff_anc - delta_nu, diff_mid)
    w_lin_primal = torch.where(
        in_int,
        torch.clamp(raw_primal, min=lo_2d, max=hi_2d),
        clamped_vec,
    )
    s_primal = w_lin_primal.sum(dim=-1, keepdim=True)

    s_lin = _eval_s(r_fin, nu_lin, fin_m)
    err_l = (s_ql - tgt_fin).abs()
    err_r = (s_qr - tgt_fin).abs()
    err_lin = (s_lin - tgt_fin).abs()
    err_primal = torch.where(
        cnt_int > 0.5, (s_primal - tgt_fin).abs(), torch.full_like(err_lin, math.inf)
    )

    # Pick dual candidate with strictly smallest sum residual
    nu_star = nu_lin
    best_err = err_lin
    use_l = err_l < best_err
    nu_star = torch.where(use_l, q_l, nu_star)
    best_err = torch.where(use_l, err_l, best_err)
    use_r = err_r < best_err
    nu_star = torch.where(use_r, q_r, nu_star)
    best_err = torch.where(use_r, err_r, best_err)

    # Local bisection safeguard ONLY when neither direct primal nor dual solve hit exact cert tol!
    use_direct_primal = (cnt_int > 0.5) & (err_primal <= best_err)
    eff_best_err = torch.where(use_direct_primal, err_primal, best_err)
    w_cand_0 = torch.where(
        use_direct_primal,
        w_lin_primal,
        torch.where(
            fin_m, torch.clamp(r_fin - nu_star, min=lo_2d, max=hi_2d), torch.zeros_like(r_fin)
        ),
    )
    primal_mag = w_cand_0.abs().sum(dim=-1, keepdim=True) + tgt_fin.abs()
    sub_floor = 4.0 * math.ldexp(1.0, -1074)
    need_bisect = zero_sync or bool(
        (eff_best_err > 16.0 * (2.0**-52) * primal_mag + sub_floor).any().item()
    )
    if need_bisect:
        b_lo = q_l.clone()
        b_hi = q_r.clone()
        eff_bisect = min(int(n_bisect), 32) if zero_sync else int(n_bisect)
        for _ in range(eff_bisect):
            bm = 0.5 * b_lo + 0.5 * b_hi
            sm = _eval_s(r_fin, bm, fin_m)
            too_hi = sm > tgt_fin
            b_lo = torch.where(too_hi, bm, b_lo)
            b_hi = torch.where(too_hi, b_hi, bm)
        nu_ref = 0.5 * b_lo + 0.5 * b_hi
        s_ref = _eval_s(r_fin, nu_ref, fin_m)
        err_ref = (s_ref - tgt_fin).abs()
        use_ref = err_ref < best_err
        nu_star = torch.where(use_ref, nu_ref, nu_star)
        best_err = torch.where(use_ref, err_ref, best_err)

    # Exact primal residual Newton polish in dual coordinates (4 fixed unrolled steps, 0 syncs!)
    for _ in range(4):
        raw_cur = r_fin - nu_star
        w_cur = torch.where(fin_m, torch.clamp(raw_cur, min=lo_2d, max=hi_2d), 0.0)
        res_cur = w_cur.sum(dim=-1, keepdim=True) - tgt_fin
        int_cur = fin_m & (raw_cur > lo_2d) & (raw_cur < hi_2d)
        cnt_cur = int_cur.to(dtype=torch.float64).sum(dim=-1, keepdim=True)
        step_p = torch.where(
            cnt_cur > 0.5, res_cur / cnt_cur.clamp(min=1.0), torch.zeros_like(res_cur)
        )
        nu_next = (nu_star + step_p).clamp(min=q_l, max=q_r)
        s_next = _eval_s(r_fin, nu_next, fin_m)
        improved = (s_next - tgt_fin).abs() < res_cur.abs()
        nu_star = torch.where(improved, nu_next, nu_star)

    raw_dual = r_fin - nu_star
    w_dual = torch.clamp(raw_dual, min=lo_2d, max=hi_2d)
    err_dual = (
        torch.where(fin_m, w_dual, torch.zeros_like(w_dual)).sum(dim=-1, keepdim=True) - tgt_fin
    ).abs()
    pick_primal = (cnt_int > 0.5) & (err_primal <= err_dual)
    raw_fin = torch.where(pick_primal, raw_primal, raw_dual)
    w_fin = torch.where(pick_primal, w_lin_primal, w_dual)

    # Final direct primal adjustment on strictly interior coordinates (falling back to in_int if
    # endpoint collapse left int_fin empty while in_int is non-empty, P0-B6-8!)
    res_fin = torch.where(fin_m, w_fin, torch.zeros_like(w_fin)).sum(dim=-1, keepdim=True) - tgt_fin
    int_fin = fin_m & (raw_fin > lo_2d) & (raw_fin < hi_2d)
    cnt_fin_raw = int_fin.to(dtype=torch.float64).sum(dim=-1, keepdim=True)
    adj_mask = torch.where(cnt_fin_raw > 0.5, int_fin, in_int)
    cnt_fin = adj_mask.to(dtype=torch.float64).sum(dim=-1, keepdim=True)
    need_p_adj = (cnt_fin > 0.5) & (res_fin.abs() > 0.0)
    adj_p = torch.where(need_p_adj, res_fin / cnt_fin.clamp(min=1.0), torch.zeros_like(res_fin))
    w_fin_adj = torch.where(adj_mask, torch.clamp(w_fin - adj_p, min=lo_2d, max=hi_2d), w_fin)
    err_before = res_fin.abs()
    err_after = (
        torch.where(fin_m, w_fin_adj, torch.zeros_like(w_fin_adj)).sum(dim=-1, keepdim=True)
        - tgt_fin
    ).abs()
    use_adj = err_after < err_before
    w_fin = torch.where(use_adj, w_fin_adj, w_fin)
    raw_fin_eff = torch.where(use_adj & adj_mask, w_fin_adj, raw_fin)

    w_free_star = torch.where(
        pos_inf_m,
        hi_2d,
        torch.where(neg_inf_m, lo_2d, torch.where(fin_m, w_fin, torch.zeros_like(w_fin))),
    )

    # Exact local 4-nextafter-spacing active-set classification (P1-B6-3):
    # Strictly interior points outside 4 local ULPs of lo/hi (e.g. 1-6*2^-52 in +-1) stay active!
    lo_thr = lo_2d.clone()
    hi_thr = hi_2d.clone()
    for _ in range(4):
        lo_thr = torch.nextafter(lo_thr, hi_2d)
        hi_thr = torch.nextafter(hi_thr, lo_2d)
    is_lo = (fm_2d & neg_inf_m) | (fin_m & (raw_fin_eff <= lo_thr))
    is_hi = ((fm_2d & pos_inf_m) | (fin_m & (raw_fin_eff >= hi_thr))) & (~is_lo)
    active = fm_2d & (~is_lo) & (~is_hi)
    return w_free_star * ff_2d, active, is_lo, is_hi


class _ExactBoxNeutralKKTFn(torch.autograd.Function):
    """Decoupled translated-coordinate exact KKT projection with full active-set adjoint."""

    @staticmethod
    def forward(
        ctx: Any,
        z: Tensor,
        lo: Tensor,
        hi: Tensor,
        target_sum: Tensor,
        locked_values: Tensor,
        locked_mask: Tensor,
        n_bisect: int,
        allow_infeasible: bool,
        check_finite: bool,
        out_err_flag: Tensor | None,
    ) -> Tensor:
        orig_dtype = z.dtype
        z64 = z.to(dtype=torch.float64)
        lo64 = lo.to(device=z.device, dtype=torch.float64)
        hi64 = hi.to(device=z.device, dtype=torch.float64)
        tgt64 = target_sum.to(device=z.device, dtype=torch.float64)
        lvals64 = locked_values.to(device=z.device, dtype=torch.float64)
        lmask = locked_mask.to(device=z.device, dtype=torch.bool)

        tgt_col = tgt64.unsqueeze(-1) if tgt64.ndim == z64.ndim - 1 else tgt64
        free_mask = ~lmask

        bad_box = (free_mask & (lo64 > hi64)).any()
        # Validate locked values in BOTH FP64 and returned dtype against declared [lo, hi]
        # directly at public primitive (P0-B6-8, P1-B6-21)!
        lvals_ret_64 = lvals64.to(dtype=orig_dtype).to(dtype=torch.float64)
        false_flag = torch.zeros((), device=z.device, dtype=torch.bool)
        bad_locked = (
            false_flag
            if allow_infeasible
            else (
                lmask
                & (
                    (lvals64 < lo64)
                    | (lvals64 > hi64)
                    | (lvals_ret_64 < lo64)
                    | (lvals_ret_64 > hi64)
                )
            ).any()
        )

        locked_sum = torch.where(lmask, lvals64, 0.0).sum(dim=-1, keepdim=True)
        free_target = tgt_col - locked_sum
        lo64_safe = torch.minimum(lo64, hi64)
        lo_free_sum = torch.where(free_mask, lo64_safe, 0.0).sum(dim=-1, keepdim=True)
        hi_free_sum = torch.where(free_mask, hi64, 0.0).sum(dim=-1, keepdim=True)

        feas_tol = 1e-12 * (1.0 + free_target.abs() + lo_free_sum.abs() + hi_free_sum.abs())
        infeasible = (free_target < (lo_free_sum - feas_tol)) | (
            free_target > (hi_free_sum + feas_tol)
        )
        bad_infeas = false_flag if allow_infeasible else infeasible.any()
        eff_target = torch.clamp(free_target, min=lo_free_sum, max=hi_free_sum)

        n_assets = int(z64.shape[-1])
        lead_shape = z64.shape[:-1]
        n_rows = int(math.prod(lead_shape)) if lead_shape else 1
        zero_sync = not bool(check_finite)
        with torch.no_grad():
            w_free_2d, act_2d, is_lo_2d, is_hi_2d = _solve_translated_kkt_1d_rows(
                z64.reshape(n_rows, n_assets),
                lo64_safe.reshape(n_rows, n_assets),
                hi64.reshape(n_rows, n_assets),
                free_mask.reshape(n_rows, n_assets),
                eff_target.reshape(n_rows, 1),
                n_bisect,
                zero_sync=zero_sync,
            )
            w_free_star = w_free_2d.reshape(z64.shape)
            active = act_2d.reshape(z64.shape)
            is_lo = is_lo_2d.reshape(z64.shape)
            is_hi = is_hi_2d.reshape(z64.shape)
            w_final = torch.where(free_mask, w_free_star, lvals64)
            w_out = w_final.to(dtype=orig_dtype)
            # Step free coordinates inward in returned dtype (e.g. FP32) whenever nearest-even
            # cast crosses declared FP64 [lo64, hi64] (P1-B6-21)!
            if orig_dtype != torch.float64 and w_out.numel() > 0:
                w_pre64 = w_out.to(dtype=torch.float64)
                w_out = torch.where(
                    free_mask & (w_pre64 > hi64),
                    torch.nextafter(w_out, torch.full_like(w_out, -math.inf)),
                    w_out,
                )
                w_pre64 = w_out.to(dtype=torch.float64)
                w_out = torch.where(
                    free_mask & (w_pre64 < lo64),
                    torch.nextafter(w_out, torch.full_like(w_out, math.inf)),
                    w_out,
                )
            # Certify BOTH box bounds AND sum error in returned dtype against exact attainable
            # rounding tolerance (no 1e-300 floor that masks subnormal failures, P0-B6-8/P1-B6-21)!
            if not allow_infeasible and w_out.numel() > 0:
                w_out_64 = w_out.to(dtype=torch.float64)
                bad_fin = ~torch.isfinite(w_out_64).all()
                bad_ret_box = ((w_out_64 < lo64) | (w_out_64 > hi64)).any()
                sum_err = (w_out_64.sum(dim=-1, keepdim=True) - tgt_col).abs()
                eps_out = float(torch.finfo(orig_dtype).eps)
                tiny_sub = math.ldexp(1.0, -1074 if orig_dtype == torch.float64 else -149)
                ret_mag = w_out_64.abs().sum(dim=-1, keepdim=True) + tgt_col.abs()
                sum_cert_tol = (
                    max(16, 4 * n_assets) * eps_out * ret_mag + max(8, 2 * n_assets) * tiny_sub
                )
                bad_ret_sum = (sum_err > sum_cert_tol).any()
            else:
                bad_fin = false_flag
                bad_ret_box = false_flag
                bad_ret_sum = false_flag
                sum_err = None
                sum_cert_tol = None

            # Coalesce ALL 6 feasibility & cert checks into 1 sync standalone (0 syncs deferred!)
            any_err = bad_box | bad_locked | bad_infeas | bad_fin | bad_ret_box | bad_ret_sum
            if zero_sync:
                if out_err_flag is not None:
                    out_err_flag.bitwise_or_(
                        any_err.to(device=out_err_flag.device, dtype=out_err_flag.dtype).reshape_as(
                            out_err_flag
                        )
                    )
            elif bool(any_err.item()):
                flags = torch.stack(
                    (bad_box, bad_locked, bad_infeas, bad_fin, bad_ret_box, bad_ret_sum)
                ).tolist()
                if flags[0]:
                    raise ValueError(
                        "INFEASIBLE_BOX_BOUNDS: lo > hi on at least one free coordinate"
                    )
                if flags[1]:
                    raise ValueError(
                        "INFEASIBLE_LOCKED_BOX_BOUNDS: locked_values (in returned dtype) violate "
                        "declared [lo, hi] bounds"
                    )
                if flags[2]:
                    raise ValueError(
                        "INFEASIBLE_KKT_TARGET: target_sum - sum(locked_values) lies outside "
                        "feasible free-coordinate box sum interval [sum(lo_free), sum(hi_free)]"
                    )
                if flags[3]:
                    raise ValueError("KKT_SUM_CERT_FAILED: non-finite returned weights after cast")
                if flags[4]:
                    raise ValueError(
                        f"KKT_BOX_CERT_FAILED: returned ({orig_dtype}) weights violate declared "
                        "[lo, hi] bounds"
                    )
                if sum_err is not None and sum_cert_tol is not None:
                    raise ValueError(
                        f"KKT_SUM_CERT_FAILED: returned ({orig_dtype}) sum error "
                        f"{float(sum_err.max().item()):.6g} exceeds attainable rounding tolerance "
                        f"{float(sum_cert_tol.max().item()):.6g}"
                    )

        ctx.save_for_backward(active, is_lo, is_hi, lmask)
        ctx.z_dtype = orig_dtype
        ctx.lo_dtype = lo.dtype
        ctx.hi_dtype = hi.dtype
        ctx.tgt_dtype = target_sum.dtype
        ctx.lv_dtype = locked_values.dtype
        ctx.lo_device = lo.device
        ctx.hi_device = hi.device
        ctx.tgt_device = target_sum.device
        ctx.lv_device = locked_values.device
        ctx.tgt_squeezed = tgt64.ndim == z64.ndim - 1
        return w_out

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        Tensor | None,
        None,
        None,
        None,
        None,
        None,
    ]:
        active, is_lo, is_hi, lmask = ctx.saved_tensors
        g64 = grad_out.to(dtype=torch.float64)
        act_f = active.to(dtype=torch.float64)
        act_cnt = act_f.sum(dim=-1, keepdim=True)
        has_act = act_cnt > 0.5
        # Mask inactive coordinates via torch.where BEFORE summing (zero inf/nan * 0.0 poison!)
        # and divide-first on huge active cotangents (zero 1e308 + 1e308 overflow, P1-B6-23)!
        g_act = torch.where(active, g64, torch.zeros_like(g64))
        cnt_safe = act_cnt.clamp(min=1.0)
        use_div_first = (g_act.abs().amax(dim=-1, keepdim=True) > (1e300 / cnt_safe)) | (
            ~torch.isfinite(g_act).all(dim=-1, keepdim=True)
        )
        g_act_small = torch.where(use_div_first, torch.zeros_like(g_act), g_act)
        mean_g_act = torch.where(
            has_act,
            torch.where(
                use_div_first,
                (g_act / cnt_safe).sum(dim=-1, keepdim=True),
                g_act_small.sum(dim=-1, keepdim=True) / cnt_safe,
            ),
            torch.zeros_like(act_cnt),
        )
        g_centered = g64 - mean_g_act

        grad_z = (
            torch.where(active, g_centered, torch.zeros_like(g64)).to(dtype=ctx.z_dtype)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_lo = (
            torch.where(is_lo, g_centered, torch.zeros_like(g64)).to(
                device=ctx.lo_device, dtype=ctx.lo_dtype
            )
            if ctx.needs_input_grad[1]
            else None
        )
        grad_hi = (
            torch.where(is_hi, g_centered, torch.zeros_like(g64)).to(
                device=ctx.hi_device, dtype=ctx.hi_dtype
            )
            if ctx.needs_input_grad[2]
            else None
        )
        if ctx.needs_input_grad[3]:
            gt = mean_g_act.squeeze(-1) if ctx.tgt_squeezed else mean_g_act
            grad_tgt: Tensor | None = gt.to(device=ctx.tgt_device, dtype=ctx.tgt_dtype)
        else:
            grad_tgt = None
        grad_lv = (
            torch.where(lmask, g_centered, torch.zeros_like(g64)).to(
                device=ctx.lv_device, dtype=ctx.lv_dtype
            )
            if ctx.needs_input_grad[4]
            else None
        )
        return grad_z, grad_lo, grad_hi, grad_tgt, grad_lv, None, None, None, None, None


def project_box_neutral_exact_fp64(
    z: Tensor,
    lo: Tensor,
    hi: Tensor,
    target_sum: Tensor,
    *,
    locked_mask: Tensor | None = None,
    locked_values: Tensor | None = None,
    n_bisect: int = 80,
    allow_infeasible: bool = False,
    use_fused_kernel: bool | None = None,
    out_err_flag: Tensor | None = None,
    check_finite: bool | None = None,
) -> Tensor:
    """Exact FP64 box + neutrality KKT projection with translated-coordinate solve & full adjoint.

    - Solves in translated cluster coordinates (immune to ``z = ±1e308`` overflow and ``1e200``
      breakpoint ULP collapse).
    - Decouples forward primal values completely from adjoint arithmetic (ZERO ``inf - inf``).
    - Differentiates accurately w.r.t. ``z``, binding ``lo``/``hi`` bounds, ``target_sum``, AND
      ``locked_values`` using exact local 4-``nextafter`` active-set spacing, and certifies BOTH
      returned-dtype box bounds ``[lo, hi]`` and sum accuracy against attainable rounding tolerance.
    - Fails closed on infeasible targets/bounds unless ``allow_infeasible=True``.
    """
    _assert_ieee_float_tensor(z, "z", require_finite=False)
    _assert_ieee_float_tensor(lo, "lo", require_finite=False)
    _assert_ieee_float_tensor(hi, "hi", require_finite=False)
    _assert_ieee_float_tensor(target_sum, "target_sum", require_finite=False)
    if isinstance(n_bisect, bool) or not isinstance(n_bisect, int) or n_bisect < 1:
        raise ValueError(f"n_bisect must be int >= 1, got {n_bisect!r}")
    if z.ndim < 1:
        raise ValueError(f"z must have ndim >= 1, got shape {tuple(z.shape)}")
    if tuple(lo.shape) != tuple(z.shape) or tuple(hi.shape) != tuple(z.shape):
        raise ValueError(
            f"lo {tuple(lo.shape)} and hi {tuple(hi.shape)} must match z shape {tuple(z.shape)}"
        )
    if tuple(target_sum.shape) not in (tuple(z.shape[:-1]), (*z.shape[:-1], 1)):
        raise ValueError(
            f"target_sum shape {tuple(target_sum.shape)} incompatible with z prefix {z.shape[:-1]}"
        )
    if use_fused_kernel is not None and type(use_fused_kernel) is not bool:
        raise TypeError(
            f"use_fused_kernel must be strict bool or None, got {type(use_fused_kernel).__name__}"
        )
    if check_finite is not None and type(check_finite) is not bool:
        raise TypeError(
            f"check_finite must be strict bool or None, got {type(check_finite).__name__}"
        )
    chk_pairs: list[tuple[str, Tensor]] = [
        ("z", z),
        ("lo", lo),
        ("hi", hi),
        ("target_sum", target_sum),
    ]
    if locked_mask is not None:
        if not isinstance(locked_mask, Tensor) or locked_mask.dtype != torch.bool:
            raise TypeError("locked_mask must be a torch.bool Tensor")
        if tuple(locked_mask.shape) != tuple(z.shape):
            raise ValueError(
                f"locked_mask shape {tuple(locked_mask.shape)} != z shape {tuple(z.shape)}"
            )
        lmask = locked_mask
        if locked_values is not None:
            _assert_ieee_float_tensor(locked_values, "locked_values", require_finite=False)
            if tuple(locked_values.shape) != tuple(z.shape):
                raise ValueError(
                    f"locked_values shape {tuple(locked_values.shape)} != z shape {tuple(z.shape)}"
                )
            lvals = locked_values
            chk_pairs.append(("locked_values", locked_values))
        else:
            lvals = torch.zeros_like(z)
    else:
        lmask = torch.zeros_like(z, dtype=torch.bool)
        lvals = torch.zeros_like(z)

    # Batched L_inf finiteness check across all 4-5 inputs (1 sync standalone, 0 when deferred!)
    eff_check_finite = True if check_finite is None else bool(check_finite)
    if eff_check_finite or out_err_flag is not None:
        grouped_chk: dict[tuple[torch.device, torch.dtype], list[Tensor]] = {}
        for _, t_in in chk_pairs:
            if t_in.numel() > 0:
                grouped_chk.setdefault((t_in.device, t_in.dtype), []).append(t_in.detach())
        in_bad_flags: list[Tensor] = []
        for _, g_ts in grouped_chk.items():
            norms = torch._foreach_norm(g_ts, float("inf"))
            in_bad_flags.append((~torch.isfinite(torch.stack(norms)).all()).to(device=z.device))
        if in_bad_flags:
            any_in_bad = torch.stack(in_bad_flags).any()
            if not eff_check_finite:
                if out_err_flag is not None:
                    out_err_flag.bitwise_or_(
                        any_in_bad.to(
                            device=out_err_flag.device, dtype=out_err_flag.dtype
                        ).reshape_as(out_err_flag)
                    )
            elif bool(any_in_bad.item()):
                for cname, t_in in chk_pairs:
                    if t_in.numel() > 0 and not bool(torch.isfinite(t_in).all().item()):
                        raise ValueError(f"NON-FINITE values (NaN/Inf) detected in {cname}")
    # Certified K4-KKT-VAL kernel wiring (0.0 ULP parity when FP32, non-binding finite gross_cap,
    # locked_values=None, strict_feasibility=True; supports deferred out_err_flag on CUDA Graph!).
    can_fuse_k4 = (
        use_fused_kernel is not False
        and (z.device.type == "cuda" or use_fused_kernel is True)
        and z.dtype == torch.float32
        and lo.dtype == torch.float32
        and hi.dtype == torch.float32
        and target_sum.dtype == torch.float32
        and z.device == lo.device == hi.device == target_sum.device
        and locked_values is None
        and not allow_infeasible
        and int(z.shape[-1]) >= 1
    )
    if can_fuse_k4:
        capturing = _is_cuda_capturing(z.device)
        gc_64 = (lo.detach().to(torch.float64).abs() + hi.detach().to(torch.float64).abs()).sum(
            dim=-1
        ) + 1.0
        gc_ok = capturing or (
            bool(torch.isfinite(gc_64).all().item()) and float(gc_64.amax().item()) < 1e35
        )
        if gc_ok:
            from mars_titan.v15.kernels.triton_v15_decision_kernels import (
                fused_box_neutral_kkt_proj_fp32,
            )

            eff_cf = (not capturing) if check_finite is None else check_finite
            tgt_s = target_sum.squeeze(-1) if target_sum.ndim == z.ndim else target_sum
            trad_m = (~locked_mask) if locked_mask is not None else None
            return fused_box_neutral_kkt_proj_fp32(
                z,
                lo,
                hi,
                market_neutral=True,
                target_sum=tgt_s,
                gross_cap=gc_64.to(dtype=torch.float32),
                tradable_mask=trad_m,
                strict_feasibility=True,
                check_finite=eff_cf,
                out_err_flag=out_err_flag,
            )

    return _ExactBoxNeutralKKTFn.apply(
        z,
        lo,
        hi,
        target_sum,
        lvals,
        lmask,
        int(n_bisect),
        bool(allow_infeasible),
        eff_check_finite,
        out_err_flag,
    )


def _exact_sigmoid_fp64(z: Tensor) -> Tensor:
    """Exact representable-tail IEEE FP64 sigmoid preserving subnormals down to ``z = -745``."""
    neg = z < 0.0
    z_neg = torch.where(neg, z, torch.zeros_like(z))
    z_pos = torch.where(neg, torch.zeros_like(z), z)
    e_neg = torch.exp(z_neg)
    s_neg = e_neg / (1.0 + e_neg)
    s_pos = 1.0 / (1.0 + torch.exp(-z_pos))
    return torch.where(neg, s_neg, s_pos)


class _OverflowSafeSoftplusTauFn(torch.autograd.Function):
    """Exact representable-tail ``tau * log(1 + exp(x / tau))`` evaluated in log-space on tail."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, tau: float) -> Tensor:
        z = x / tau
        hi_mask = z > 40.0
        lo_mask = z < -40.0
        z_mid = torch.where(hi_mask | lo_mask, torch.zeros_like(z), z)
        mid_val = tau * torch.log1p(torch.exp(z_mid))
        # Evaluate log(tau) + z BEFORE exp so tau=1e100, z=-750 -> exact 1.901685e-226!
        log_tau = math.log(tau)
        z_lo = torch.where(lo_mask, z, torch.full_like(z, -1e4))
        lo_val = torch.exp((log_tau + z_lo).clamp(max=709.0))
        out = torch.where(hi_mask, x, torch.where(lo_mask, lo_val, mid_val))
        ctx.save_for_backward(z)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, None]:
        (z,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        g64 = grad_out.to(dtype=torch.float64)
        # Log-space tail product so z=-750, grad_out=1e100 -> exact 1.901685e-226 (P1-B6-5)!
        deep_neg = z < -40.0
        g_nz = g64 != 0.0
        use_log_tail = deep_neg & g_nz
        g_nonfin = torch.isinf(g64) | torch.isnan(g64)
        g_fin_tail = use_log_tail & (~g_nonfin)
        g_abs_safe = torch.where(g_fin_tail, g64.abs(), torch.ones_like(g64))
        m_g, e_g = torch.frexp(g_abs_safe)
        log_abs_g = torch.log(m_g.clamp(min=0.5)) + e_g.to(dtype=torch.float64) * math.log(2.0)
        z_tail = torch.where(g_fin_tail, z, torch.zeros_like(z))
        tail_mag = torch.exp((log_abs_g + z_tail).clamp(max=709.0))
        # Propagate +-inf/NaN cotangents on deep tail instead of clamping to 8.2e307 (P2-B6-19)!
        tail_val = torch.where(g_nonfin, g64, torch.sign(g64) * tail_mag)
        std_val = g64 * _exact_sigmoid_fp64(torch.where(deep_neg, torch.zeros_like(z), z))
        return torch.where(use_log_tail, tail_val, torch.where(deep_neg, 0.0, std_val)), None


def _overflow_safe_softplus_tau_fp64(x: Tensor, tau: float) -> Tensor:
    """Overflow-safe ``C^inf`` ``tau * log(1 + exp(x / tau))`` across the representable tail."""
    return _OverflowSafeSoftplusTauFn.apply(x, float(tau))


def _exact_log_sigmoid_fp64(z: Tensor) -> Tensor:
    """Exact overflow/underflow-free ``log(sigmoid(z))`` across the full FP64 range."""
    pos = z >= 0.0
    z_pos = torch.where(pos, z, torch.zeros_like(z))
    z_neg = torch.where(pos, torch.zeros_like(z), z)
    return torch.where(pos, -torch.log1p(torch.exp(-z_pos)), z_neg - torch.log1p(torch.exp(z_neg)))


class _EnvelopeSmoothCVaRFn(torch.autograd.Function):
    """Exact Envelope-Theorem smooth CVaR with prescaled forward & normalized softmax adjoint."""

    @staticmethod
    def forward(
        ctx: Any,
        losses_64: Tensor,
        p: float,
        t: float,
        n_bisect: int,
        zero_sync: bool = False,
    ) -> Tensor:
        m = int(losses_64.shape[-1])
        lead_shape = losses_64.shape[:-1]
        n_rows = int(math.prod(lead_shape)) if lead_shape else 1
        logit_p = math.log(p / (1.0 - p))
        log_p = math.log(p)
        mp = float(m) * p
        log_mp = math.log(float(m)) + log_p

        with torch.no_grad():
            # Exact analytical closed form for singleton m == 1:
            # CVaR(l_0) = l_0 + (tau / p) * (-p * log(p) - (1 - p) * log(1 - p))
            # (exact for p=0.5, tau=1e307 -> 2*tau*log(2) AND p=1e-310 -> tau*(1 - log(p))!)
            if m == 1:
                if p < 1e-8:
                    # -((1-p)/p) * log1p(-p) = (1-p) * (1 + p/2 + p^2/3 + p^3/4) to full 53-bit!
                    one_m_p_term = (1.0 - p) * (1.0 + p * (0.5 + p * (1.0 / 3.0 + 0.25 * p)))
                else:
                    one_m_p_term = -((1.0 - p) / p) * math.log1p(-p)
                ent_over_p = (-log_p) + one_m_p_term
                l0 = losses_64.squeeze(-1)
                # Per-row power-of-2 prescaling avoids cross-row precision loss AND t*ent overflow
                # (fixes [-1.5e308, 1e-320] batch contamination & [-1.5e308] tau=1e308, P2-B6-18)!
                _, e_t = math.frexp(t)
                _, e_ent = math.frexp(ent_over_p)
                e_t_ent = int(e_t) + int(e_ent)
                if l0.numel() > 0:
                    _, e_l = torch.frexp(l0.abs().clamp(min=1.0))
                    e_top = torch.maximum(
                        e_l.to(dtype=torch.int64),
                        torch.full_like(e_l, e_t_ent, dtype=torch.int64),
                    )
                    needs_sc = e_top > 1000
                    sc_exp = torch.where(needs_sc, e_top - 990, torch.zeros_like(e_top)).to(
                        dtype=torch.int32
                    )
                    out_sc = torch.ldexp(
                        torch.ldexp(l0, -sc_exp)
                        + torch.ldexp(torch.full_like(l0, t), -sc_exp) * ent_over_p,
                        sc_exp,
                    )
                    t_ent_unscaled = 0.0 if e_t_ent > 1000 else t * ent_over_p
                    out_plain = torch.where(needs_sc, torch.zeros_like(l0), l0) + t_ent_unscaled
                    out = torch.where(needs_sc, out_sc, out_plain)
                else:
                    out = l0
                weights = torch.ones_like(losses_64)
                ctx.save_for_backward(weights)
                return out

            l_orig_2d = losses_64.reshape(n_rows, m)
            pad_mult = max(abs(logit_p), 55.0) + math.log(float(max(m, 2))) + 25.0
            row_max_abs = l_orig_2d.abs().amax(dim=-1, keepdim=True)
            # Choose exact power-of-2 prescale so BOTH l_orig/scale_pow AND pad_col stay finite
            # even when max|l|=1e308 OR tau=1e307 (P1-B6-5)!
            if t > 1e200:
                _, t_exp = math.frexp(t)
                t_scale_val = math.ldexp(1.0, max(t_exp - 11, 2))
                scale_pow = torch.full_like(row_max_abs, t_scale_val)
            else:
                needs_scale = row_max_abs > 1e200
                scale_pow = torch.where(
                    needs_scale,
                    torch.full_like(row_max_abs, 4.0),
                    torch.ones_like(row_max_abs),
                )
            l_2d = l_orig_2d / scale_pow
            t_col_raw = torch.full_like(row_max_abs, t) / scale_pow  # (R, 1)
            # When subnormal tau (e.g. 2^-1074) underflows t/4 to 0.0 on rows with max|l|>1e200,
            # evaluate the exact discrete order-statistic CVaR limit cleanly (P1-B6-5)!
            t_underflow = t_col_raw == 0.0
            t_col = torch.where(t_underflow, torch.ones_like(t_col_raw), t_col_raw)
            pad_col = t_col * pad_mult
            l_sorted = torch.sort(l_2d, dim=-1).values  # (R, M)

            def _g_centered(anchor_v: Tensor, offset_v: Tensor) -> Tensor:
                return _exact_sigmoid_fp64(((l_2d - anchor_v) - offset_v) / t_col).mean(
                    dim=-1, keepdim=True
                )

            zeros_col = torch.zeros((n_rows, 1), device=losses_64.device, dtype=torch.float64)
            g_first = _g_centered(l_sorted[:, :1], zeros_col)
            g_last = _g_centered(l_sorted[:, -1:], zeros_col)
            case_below = g_first < p
            case_above = g_last >= p

            j_lo = torch.zeros((n_rows, 1), device=losses_64.device, dtype=torch.long)
            j_hi = torch.full((n_rows, 1), max(m - 1, 0), device=losses_64.device, dtype=torch.long)
            n_idx_steps = int(math.ceil(math.log2(max(m, 2)))) + 2
            for _ in range(n_idx_steps):
                j_mid = (j_lo + j_hi) // 2
                a_mid_atom = torch.gather(l_sorted, -1, j_mid)
                g_atom = _g_centered(a_mid_atom, zeros_col)
                go_right = g_atom >= p
                j_lo = torch.where(go_right, j_mid, j_lo)
                j_hi = torch.where(go_right, j_hi, j_mid)

            j_r = torch.minimum(j_lo + 1, torch.full_like(j_lo, m - 1))
            atom_l = torch.gather(l_sorted, -1, j_lo)
            atom_r = torch.gather(l_sorted, -1, j_r)
            gap = atom_r - atom_l
            wide_gap = (~case_below) & (~case_above) & (gap > (2.0 * pad_col))

            # Strict (< p, > p) 3-way routing: exact equal-mass plateaus route to on_plateau
            g_edge_l = _g_centered(atom_l, pad_col)
            g_edge_r = _g_centered(atom_r, -pad_col)
            near_left = wide_gap & (g_edge_l < p)
            near_right = wide_gap & (~near_left) & (g_edge_r > p)
            on_plateau = wide_gap & (~near_left) & (~near_right)

            prefer_l = atom_l.abs() <= atom_r.abs()
            anchor_narrow = torch.where(prefer_l, atom_l, atom_r)
            lo_narrow = torch.where(prefer_l, zeros_col, atom_l - atom_r)
            hi_narrow = torch.where(prefer_l, atom_r - atom_l, zeros_col)
            anchor_plat = torch.where(prefer_l, atom_l, atom_r)
            off_plat = torch.where(prefer_l, pad_col, -pad_col)

            anchor_2d = torch.where(
                case_below,
                l_sorted[:, :1],
                torch.where(
                    case_above,
                    l_sorted[:, -1:],
                    torch.where(
                        near_left,
                        atom_l,
                        torch.where(
                            near_right,
                            atom_r,
                            torch.where(on_plateau, anchor_plat, anchor_narrow),
                        ),
                    ),
                ),
            )
            a_lo = torch.where(
                case_below,
                -pad_col,
                torch.where(
                    case_above,
                    zeros_col,
                    torch.where(
                        near_left,
                        zeros_col,
                        torch.where(
                            near_right,
                            -pad_col,
                            torch.where(on_plateau, off_plat, lo_narrow),
                        ),
                    ),
                ),
            )
            a_hi = torch.where(
                case_below,
                zeros_col,
                torch.where(
                    case_above,
                    pad_col,
                    torch.where(
                        near_left,
                        pad_col,
                        torch.where(
                            near_right,
                            zeros_col,
                            torch.where(on_plateau, off_plat, hi_narrow),
                        ),
                    ),
                ),
            )

            l_c_2d = l_2d - anchor_2d
            for _ in range(int(n_bisect)):
                a_mid = 0.5 * a_lo + 0.5 * a_hi
                g_mid = _exact_sigmoid_fp64((l_c_2d - a_mid) / t_col).mean(dim=-1, keepdim=True)
                eq_p = g_mid == p
                gt_p = g_mid > p
                a_lo = torch.where(eq_p | gt_p, a_mid, a_lo)
                a_hi = torch.where(eq_p | (~gt_p), a_mid, a_hi)

            alpha_c_2d = 0.5 * a_lo + 0.5 * a_hi
            diff_2d = l_c_2d - alpha_c_2d
            z_2d = diff_2d / t_col

            # Combine sample count m & tail mass p (mp = m * p) BEFORE summing so 7x -1e308 +
            # 1x +1e308 at p=1/8 NEVER overflows diff/p before averaging (P1-B6-5)!
            hi_z = z_2d > 40.0
            lo_z = z_2d < -40.0
            z_mid = torch.where(hi_z | lo_z, torch.zeros_like(z_2d), z_2d)
            mid_ex_over_mp = torch.exp(
                torch.log(t_col)
                + torch.log(torch.log1p(torch.exp(z_mid)).clamp(min=1e-300))
                - log_mp
            )
            z_lo = torch.where(lo_z, z_2d, torch.full_like(z_2d, -1e4))
            lo_ex_over_mp = torch.exp((torch.log(t_col) + z_lo - log_mp).clamp(max=709.0))
            if mp < 1e-100:
                diff_pos = torch.where(hi_z, diff_2d.clamp(min=1e-300), torch.ones_like(diff_2d))
                hi_ex_over_mp = torch.exp((torch.log(diff_pos) - log_mp).clamp(max=709.0))
            else:
                hi_ex_over_mp = diff_2d / mp
            ex_over_mp = torch.where(
                hi_z, hi_ex_over_mp, torch.where(lo_z, lo_ex_over_mp, mid_ex_over_mp)
            )
            cvar_scaled = alpha_c_2d.squeeze(-1) + ex_over_mp.sum(dim=-1) + anchor_2d.squeeze(-1)
            cvar_2d = cvar_scaled * scale_pow.squeeze(-1)

            # Normalized exact Envelope-Theorem adjoint weights: softmax(log_sigmoid(z)) ==
            # sigmoid(z_i) / (m * p) with exact sum == 1.0 and ZERO 1/p overflow!
            log_sig_2d = _exact_log_sigmoid_fp64(z_2d)
            weights_2d = torch.softmax(log_sig_2d, dim=-1)

            if zero_sync or bool(t_underflow.any().item()):
                q_idx = max(0, min(m - 1, int(math.floor(float(m) - mp))))
                q_star = l_sorted[:, q_idx : q_idx + 1]
                is_gt = l_2d > q_star
                is_eq = l_2d == q_star
                n_gt = is_gt.sum(dim=-1, keepdim=True).to(dtype=torch.float64)
                n_eq = is_eq.sum(dim=-1, keepdim=True).to(dtype=torch.float64).clamp(min=1.0)
                rem_frac = ((mp - n_gt) / mp).clamp(min=0.0, max=1.0)
                w_gt_val = 1.0 / max(mp, 1.0)
                w_disc = torch.where(
                    is_gt,
                    torch.full_like(l_2d, w_gt_val),
                    torch.where(is_eq, rem_frac / n_eq, torch.zeros_like(l_2d)),
                )
                cvar_disc = (w_disc * l_2d).sum(dim=-1) * scale_pow.squeeze(-1)
                cvar_2d = torch.where(t_underflow.squeeze(-1), cvar_disc, cvar_2d)
                weights_2d = torch.where(t_underflow, w_disc, weights_2d)

            out = cvar_2d.reshape(lead_shape)
            weights = weights_2d.reshape(losses_64.shape)

        ctx.save_for_backward(weights)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, None, None, None, None]:
        (weights,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        g64 = grad_out.to(dtype=torch.float64).unsqueeze(-1)
        return g64 * weights, None, None, None, None


_FM8_STATIC_CACHE_MAX: int = 256
_FM8_PID_TENSOR_CACHE: dict[tuple[torch.device, tuple[int, ...]], Tensor] = {}
_FM8_SHARES_TENSOR_CACHE: dict[tuple[torch.device, tuple[float, ...]], Tensor] = {}


def _get_cached_fm8_pid_tensor(decl_pids: tuple[int, ...], dev: torch.device) -> Tensor:
    """Return cached `(1, P, 1)` int64 partition-ID tensor (avoids H2D copies in CUDA graphs)."""
    key = (dev, decl_pids)
    cached = _FM8_PID_TENSOR_CACHE.get(key)
    if cached is not None and not cached.is_inference():
        return cached
    with torch.inference_mode(False), torch.no_grad():
        t = torch.tensor(decl_pids, device=dev, dtype=torch.int64).view(1, len(decl_pids), 1)
    if not _is_cuda_capturing(dev):
        if len(_FM8_PID_TENSOR_CACHE) >= _FM8_STATIC_CACHE_MAX:
            _FM8_PID_TENSOR_CACHE.clear()
        _FM8_PID_TENSOR_CACHE[key] = t
    return t


def _get_cached_fm8_shares_tensor(shares_key: tuple[float, ...], dev: torch.device) -> Tensor:
    """Return cached `(1, P, 1)` float64 partition-budget tensor (avoids H2D in CUDA graphs)."""
    key = (dev, shares_key)
    cached = _FM8_SHARES_TENSOR_CACHE.get(key)
    if cached is not None and not cached.is_inference():
        return cached
    with torch.inference_mode(False), torch.no_grad():
        t = torch.tensor(shares_key, device=dev, dtype=torch.float64).view(1, len(shares_key), 1)
    if not _is_cuda_capturing(dev):
        if len(_FM8_SHARES_TENSOR_CACHE) >= _FM8_STATIC_CACHE_MAX:
            _FM8_SHARES_TENSOR_CACHE.clear()
        _FM8_SHARES_TENSOR_CACHE[key] = t
    return t


class _MaskedEnvelopeSmoothCVaRFn(torch.autograd.Function):
    """Fixed-shape zero-sync masked FP64 smooth CVaR matching ``_EnvelopeSmoothCVaRFn``."""

    @staticmethod
    def forward(
        ctx: Any, losses_64: Tensor, valid_mask: Tensor, p: float, t: float, n_bisect: int
    ) -> Tensor:
        with torch.no_grad():
            lead_shape = losses_64.shape[:-1]
            m = int(losses_64.shape[-1])
            n_rows = int(math.prod(lead_shape)) if lead_shape else 1
            dev = losses_64.device
            if n_rows == 0 or m == 0:
                out_empty = torch.zeros(lead_shape, device=dev, dtype=torch.float64)
                ctx.save_for_backward(torch.zeros_like(losses_64))
                return out_empty

            vm_2d = valid_mask.to(device=dev, dtype=torch.bool).reshape(n_rows, m)
            l_in_2d = losses_64.reshape(n_rows, m)
            l_safe = torch.where(vm_2d, l_in_2d, torch.zeros_like(l_in_2d))
            cnt_i = vm_2d.sum(dim=-1, keepdim=True).to(dtype=torch.long)  # (R, 1)
            cnt = cnt_i.to(dtype=torch.float64)
            cnt_safe = cnt.clamp_min(1.0)
            has_2 = cnt_i >= 2
            has_1 = cnt_i == 1
            has_any = cnt_i >= 1
            last_idx = (cnt_i - 1).clamp(min=0, max=m - 1)

            log_p = math.log(p)
            logit_p = log_p - math.log1p(-p)
            log_mp = torch.log(cnt_safe) + log_p
            mp_raw = cnt_safe * p
            pad_mult = max(abs(logit_p), 55.0) + math.log(float(max(m, 2))) + 25.0

            row_max_abs = l_safe.abs().amax(dim=-1, keepdim=True)
            if t > 1e200:
                _, t_exp = math.frexp(t)
                t_scale_val = math.ldexp(1.0, max(t_exp - 11, 2))
                scale_pow = torch.full_like(row_max_abs, t_scale_val)
            else:
                needs_scale = row_max_abs > 1e200
                scale_pow = torch.where(
                    needs_scale,
                    torch.full_like(row_max_abs, 4.0),
                    torch.ones_like(row_max_abs),
                )
            l_2d = l_safe / scale_pow
            t_col_raw = torch.full_like(row_max_abs, t) / scale_pow
            t_underflow = t_col_raw == 0.0
            t_col = torch.where(t_underflow, torch.ones_like(t_col_raw), t_col_raw)
            pad_col = t_col * pad_mult

            l_sorted_raw = torch.sort(torch.where(vm_2d, l_2d, float("inf")), dim=-1).values
            l_first = torch.where(
                has_any & torch.isfinite(l_sorted_raw[:, :1]), l_sorted_raw[:, :1], 0.0
            )
            l_last_raw = torch.gather(l_sorted_raw, -1, last_idx)
            l_last = torch.where(has_any & torch.isfinite(l_last_raw), l_last_raw, 0.0)

            def _g_centered(anchor_v: Tensor, offset_v: Tensor) -> Tensor:
                z_v = torch.where(vm_2d, ((l_2d - anchor_v) - offset_v) / t_col, 0.0)
                return (
                    torch.where(vm_2d, _exact_sigmoid_fp64(z_v), 0.0).sum(dim=-1, keepdim=True)
                    / cnt_safe
                )

            zeros_col = torch.zeros((n_rows, 1), device=dev, dtype=torch.float64)
            g_first = _g_centered(l_first, zeros_col)
            g_last = _g_centered(l_last, zeros_col)
            case_below = g_first < p
            case_above = g_last >= p

            j_lo = torch.zeros((n_rows, 1), device=dev, dtype=torch.long)
            j_hi = last_idx.clone()
            n_idx_steps = int(math.ceil(math.log2(max(m, 2)))) + 2
            for _ in range(n_idx_steps):
                j_mid = (j_lo + j_hi) // 2
                a_mid_raw = torch.gather(l_sorted_raw, -1, j_mid)
                a_mid_atom = torch.where(has_any & torch.isfinite(a_mid_raw), a_mid_raw, 0.0)
                g_atom = _g_centered(a_mid_atom, zeros_col)
                go_right = g_atom >= p
                j_lo = torch.where(go_right, j_mid, j_lo)
                j_hi = torch.where(go_right, j_hi, j_mid)

            j_r = torch.minimum(j_lo + 1, last_idx)
            atom_l_raw = torch.gather(l_sorted_raw, -1, j_lo)
            atom_r_raw = torch.gather(l_sorted_raw, -1, j_r)
            atom_l = torch.where(has_any & torch.isfinite(atom_l_raw), atom_l_raw, 0.0)
            atom_r = torch.where(has_any & torch.isfinite(atom_r_raw), atom_r_raw, 0.0)
            gap = atom_r - atom_l
            wide_gap = (~case_below) & (~case_above) & (gap > (2.0 * pad_col))

            g_edge_l = _g_centered(atom_l, pad_col)
            g_edge_r = _g_centered(atom_r, -pad_col)
            near_left = wide_gap & (g_edge_l < p)
            near_right = wide_gap & (~near_left) & (g_edge_r > p)
            on_plateau = wide_gap & (~near_left) & (~near_right)

            prefer_l = atom_l.abs() <= atom_r.abs()
            anchor_narrow = torch.where(prefer_l, atom_l, atom_r)
            lo_narrow = torch.where(prefer_l, zeros_col, atom_l - atom_r)
            hi_narrow = torch.where(prefer_l, atom_r - atom_l, zeros_col)
            anchor_plat = torch.where(prefer_l, atom_l, atom_r)
            off_plat = torch.where(prefer_l, pad_col, -pad_col)

            anchor_2d = torch.where(
                case_below,
                l_first,
                torch.where(
                    case_above,
                    l_last,
                    torch.where(
                        near_left,
                        atom_l,
                        torch.where(
                            near_right,
                            atom_r,
                            torch.where(on_plateau, anchor_plat, anchor_narrow),
                        ),
                    ),
                ),
            )
            a_lo = torch.where(
                case_below,
                -pad_col,
                torch.where(
                    case_above,
                    zeros_col,
                    torch.where(
                        near_left,
                        zeros_col,
                        torch.where(
                            near_right,
                            -pad_col,
                            torch.where(on_plateau, off_plat, lo_narrow),
                        ),
                    ),
                ),
            )
            a_hi = torch.where(
                case_below,
                zeros_col,
                torch.where(
                    case_above,
                    pad_col,
                    torch.where(
                        near_left,
                        pad_col,
                        torch.where(
                            near_right,
                            zeros_col,
                            torch.where(on_plateau, off_plat, hi_narrow),
                        ),
                    ),
                ),
            )

            l_c_2d = torch.where(vm_2d, l_2d - anchor_2d, 0.0)
            for _ in range(int(n_bisect)):
                a_mid = 0.5 * a_lo + 0.5 * a_hi
                z_m = torch.where(vm_2d, (l_c_2d - a_mid) / t_col, 0.0)
                g_mid = (
                    torch.where(vm_2d, _exact_sigmoid_fp64(z_m), 0.0).sum(dim=-1, keepdim=True)
                    / cnt_safe
                )
                eq_p = g_mid == p
                gt_p = g_mid > p
                a_lo = torch.where(eq_p | gt_p, a_mid, a_lo)
                a_hi = torch.where(eq_p | (~gt_p), a_mid, a_hi)

            alpha_c_2d = 0.5 * a_lo + 0.5 * a_hi
            diff_2d = torch.where(vm_2d, l_c_2d - alpha_c_2d, 0.0)
            z_2d = torch.where(vm_2d, diff_2d / t_col, 0.0)

            hi_z = vm_2d & (z_2d > 40.0)
            lo_z = vm_2d & (z_2d < -40.0)
            z_mid = torch.where(hi_z | lo_z | (~vm_2d), torch.zeros_like(z_2d), z_2d)
            log_t = torch.log(t_col)
            mid_ex_over_mp = torch.exp(
                (log_t + torch.log(torch.log1p(torch.exp(z_mid)).clamp(min=1e-300)) - log_mp).clamp(
                    max=709.0
                )
            )
            z_lo = torch.where(lo_z, z_2d, torch.full_like(z_2d, -1e4))
            lo_ex_over_mp = torch.exp((log_t + z_lo - log_mp).clamp(max=709.0))
            diff_pos = torch.where(hi_z, diff_2d.clamp(min=1e-300), torch.ones_like(diff_2d))
            hi_log = torch.exp((torch.log(diff_pos) - log_mp).clamp(max=709.0))
            hi_lin = diff_2d / mp_raw.clamp_min(1e-300)
            hi_ex_over_mp = torch.where(mp_raw < 1e-100, hi_log, hi_lin)
            ex_over_mp = torch.where(
                vm_2d,
                torch.where(hi_z, hi_ex_over_mp, torch.where(lo_z, lo_ex_over_mp, mid_ex_over_mp)),
                0.0,
            )
            cvar_scaled = alpha_c_2d.squeeze(-1) + ex_over_mp.sum(dim=-1) + anchor_2d.squeeze(-1)
            cvar_2 = cvar_scaled * scale_pow.squeeze(-1)

            log_sig_2d = torch.where(vm_2d, _exact_log_sigmoid_fp64(z_2d), float("-inf"))
            m_ls = log_sig_2d.amax(dim=-1, keepdim=True)
            m_ls_safe = torch.where(has_any & torch.isfinite(m_ls), m_ls, 0.0)
            w_raw = torch.where(vm_2d, torch.exp(log_sig_2d - m_ls_safe), 0.0)
            w_2 = w_raw / w_raw.sum(dim=-1, keepdim=True).clamp_min(1e-300)

            # Unconditional zero-sync masked discrete order-statistic fallback for t_underflow
            q_idx = torch.minimum(
                torch.floor(cnt_safe - mp_raw).clamp(min=0.0).to(dtype=torch.long),
                last_idx,
            )
            q_star_raw = torch.gather(l_sorted_raw, -1, q_idx)
            q_star = torch.where(has_any & torch.isfinite(q_star_raw), q_star_raw, 0.0)
            is_gt = vm_2d & (l_2d > q_star)
            is_eq = vm_2d & (l_2d == q_star)
            n_gt = is_gt.sum(dim=-1, keepdim=True).to(dtype=torch.float64)
            n_eq = is_eq.sum(dim=-1, keepdim=True).to(dtype=torch.float64).clamp(min=1.0)
            min_sub = math.ldexp(1.0, -1074)
            rem_frac = torch.where(
                mp_raw > 0.0,
                ((mp_raw - n_gt) / mp_raw.clamp_min(min_sub)).clamp(min=0.0, max=1.0),
                torch.ones_like(n_gt),
            )
            w_gt_val = 1.0 / mp_raw.clamp_min(1.0)
            w_disc = torch.where(
                is_gt, w_gt_val, torch.where(is_eq, rem_frac / n_eq, torch.zeros_like(l_2d))
            )
            cvar_disc = torch.where(vm_2d, w_disc * l_2d, 0.0).sum(dim=-1) * scale_pow.squeeze(-1)
            cvar_2 = torch.where(t_underflow.squeeze(-1), cvar_disc, cvar_2)
            w_2 = torch.where(t_underflow, w_disc, w_2)

            cvar_1 = l_safe.sum(dim=-1)
            cvar_out = torch.where(
                has_2.squeeze(-1),
                cvar_2,
                torch.where(has_1.squeeze(-1), cvar_1, torch.zeros_like(cvar_1)),
            )
            w_1 = vm_2d.to(dtype=torch.float64)
            weights_2d = torch.where(has_2, w_2, torch.where(has_1, w_1, torch.zeros_like(w_2)))
            out = cvar_out.reshape(lead_shape)
            weights = weights_2d.reshape(losses_64.shape)
        ctx.save_for_backward(weights)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, None, None, None, None]:
        assert_v15_strict_fp32_runtime(grad_out)
        (weights,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        return grad_out.to(dtype=torch.float64).unsqueeze(-1) * weights, None, None, None, None


class _MaskedScaleSafeSharpeFn(torch.autograd.Function):
    """Zero-sync masked overflow/underflow-safe FP64 Sharpe matching ``_ScaleSafeSharpeFn``."""

    @staticmethod
    def forward(ctx: Any, net_ret: Tensor, valid_mask: Tensor, eps_f: float) -> Tensor:
        r64 = net_ret.to(dtype=torch.float64)
        dev = r64.device
        vm = valid_mask.to(device=dev, dtype=torch.bool)
        m_len = int(r64.shape[-1])
        if m_len == 0:
            out_e = torch.zeros(r64.shape[:-1], device=dev, dtype=torch.float64)
            ctx.save_for_backward(
                vm,
                torch.ones((*r64.shape[:-1], 1), device=dev, dtype=torch.bool),
                torch.zeros_like(r64),
                torch.ones(r64.shape[:-1], device=dev, dtype=torch.float64),
                torch.ones(r64.shape[:-1], device=dev, dtype=torch.float64),
                torch.zeros(r64.shape[:-1], device=dev, dtype=torch.int64),
                out_e,
                torch.ones(r64.shape[:-1], device=dev, dtype=torch.float64),
            )
            ctx.eps_f = float(eps_f)
            ctx.in_dtype = net_ret.dtype
            return out_e

        with torch.no_grad():
            cnt = vm.to(dtype=torch.float64).sum(dim=-1, keepdim=True)
            cnt_safe = cnt.clamp_min(1.0)
            has_any = cnt >= 1.0
            has_2 = cnt >= 2.0

            r_min_raw = torch.where(vm, r64, float("inf")).amin(dim=-1, keepdim=True)
            r_max_raw = torch.where(vm, r64, float("-inf")).amax(dim=-1, keepdim=True)
            r_min = torch.where(has_any & torch.isfinite(r_min_raw), r_min_raw, 0.0)
            r_max = torch.where(has_any & torch.isfinite(r_max_raw), r_max_raw, 0.0)
            is_const = (~has_2) | (r_min == r_max)

            first_idx = vm.to(dtype=torch.int8).argmax(dim=-1, keepdim=True)
            anchor_raw = torch.gather(r64, -1, first_idx)
            anchor = torch.where(has_any, anchor_raw, 0.0)
            const_val = torch.where(has_any.squeeze(-1), anchor.squeeze(-1) / float(eps_f), 0.0)

            row_abs_max = torch.maximum(r_min.abs(), r_max.abs())
            s_a = torch.where(
                row_abs_max > 1e300,
                torch.full_like(row_abs_max, 4.0),
                torch.ones_like(row_abs_max),
            )
            a_s = anchor / s_a
            r_s = torch.where(vm, r64 / s_a, a_s)
            diff_s = torch.where(vm, r_s - a_s, 0.0)
            mu_off_s = diff_s.sum(dim=-1, keepdim=True) / cnt_safe
            c_s_a = torch.where(vm, diff_s - mu_off_s, 0.0)
            mu_s_a = (a_s + mu_off_s).squeeze(-1)

            e_sa = torch.where(s_a.squeeze(-1) > 2.0, 2, 0).to(dtype=torch.int64)
            m_mu, e_mu_raw = torch.frexp(mu_s_a)
            e_mu = e_mu_raw.to(dtype=torch.int64) + e_sa

            eps_s_a = float(eps_f) / s_a
            min_sub = math.ldexp(1.0, -1074)
            d_max = torch.maximum(c_s_a.abs().amax(dim=-1, keepdim=True), eps_s_a).clamp_min(
                min_sub
            )
            _, d_exp = torch.frexp(d_max)
            d_sh = (d_exp - 1).to(dtype=torch.int64)
            c_d = torch.where(vm, torch.ldexp(c_s_a, (-d_sh).to(dtype=torch.int32)), 0.0)
            e_d = torch.ldexp(eps_s_a, (-d_sh).to(dtype=torch.int32))
            den_u = torch.sqrt(
                (c_d * c_d).sum(dim=-1) / cnt_safe.squeeze(-1) + (e_d * e_d).squeeze(-1)
            )
            den_u_safe = torch.where(den_u > 0.0, den_u, torch.ones_like(den_u))
            m_du, e_du = torch.frexp(den_u_safe)
            e_den = e_du.to(dtype=torch.int64) + d_sh.squeeze(-1) + e_sa

            var_val = torch.where(
                (m_mu != 0.0) & (den_u > 0.0),
                torch.ldexp(
                    m_mu / m_du,
                    (e_mu - e_den).clamp(min=-2000, max=2000).to(dtype=torch.int32),
                ),
                torch.zeros_like(mu_s_a),
            )
            out = torch.where(is_const.squeeze(-1), const_val, var_val)

        ctx.save_for_backward(vm, is_const, c_d, den_u_safe, m_du, e_den, out, cnt_safe.squeeze(-1))
        ctx.eps_f = float(eps_f)
        ctx.in_dtype = net_ret.dtype
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, None, None]:
        assert_v15_strict_fp32_runtime(grad_out)
        if not ctx.needs_input_grad[0]:
            return None, None, None
        vm, is_const, c_d, den_u, m_du, e_den, out, cnt_s = ctx.saved_tensors
        if int(c_d.shape[-1]) == 0:
            return torch.zeros_like(c_d, dtype=ctx.in_dtype), None, None
        g64 = grad_out.to(dtype=torch.float64)
        eps_f = float(ctx.eps_f)

        m_g, e_g = torch.frexp(g64)
        m_m, e_m = torch.frexp(cnt_s)
        m_eps, e_eps = math.frexp(eps_f)
        g_const_1d = torch.where(
            m_g != 0.0,
            torch.ldexp(
                m_g / (m_m * m_eps),
                (e_g.to(dtype=torch.int64) - e_m.to(dtype=torch.int64) - int(e_eps))
                .clamp(min=-2000, max=2000)
                .to(dtype=torch.int32),
            ),
            torch.zeros_like(g64),
        )
        g_const = g_const_1d.unsqueeze(-1).expand_as(c_d)

        u_vec = c_d / den_u.unsqueeze(-1)
        huge_s = out.abs() > 1e150
        out_safe = torch.where(huge_s, torch.zeros_like(out), out)
        factor_std = 1.0 - out_safe.unsqueeze(-1) * u_vec
        m_f, e_f = torch.frexp(factor_std)
        e_base = e_g.to(dtype=torch.int64) - e_m.to(dtype=torch.int64) - e_den
        m_m_u = m_m.unsqueeze(-1)
        m_du_u = m_du.unsqueeze(-1)
        m_g_u = m_g.unsqueeze(-1)
        g_var_std = torch.where(
            (m_g_u != 0.0) & (m_f != 0.0),
            torch.ldexp(
                (m_g_u * m_f) / (m_m_u * m_du_u),
                (e_base.unsqueeze(-1) + e_f.to(dtype=torch.int64))
                .clamp(min=-2000, max=2000)
                .to(dtype=torch.int32),
            ),
            torch.zeros_like(c_d),
        )
        g_term1 = torch.where(
            m_g_u != 0.0,
            torch.ldexp(
                m_g_u / (m_m_u * m_du_u),
                e_base.unsqueeze(-1).clamp(min=-2000, max=2000).to(dtype=torch.int32),
            ),
            torch.zeros_like(c_d),
        )
        m_o, e_o = torch.frexp(out)
        m_uv, e_uv = torch.frexp(u_vec)
        g_term2 = torch.where(
            (m_g_u != 0.0) & (m_o.unsqueeze(-1) != 0.0) & (m_uv != 0.0),
            torch.ldexp(
                (m_g_u * m_o.unsqueeze(-1) * m_uv) / (m_m_u * m_du_u),
                (
                    e_base.unsqueeze(-1)
                    + e_o.unsqueeze(-1).to(dtype=torch.int64)
                    + e_uv.to(dtype=torch.int64)
                )
                .clamp(min=-2000, max=2000)
                .to(dtype=torch.int32),
            ),
            torch.zeros_like(c_d),
        )
        g_var = torch.where(huge_s.unsqueeze(-1), g_term1 - g_term2, g_var_std)
        grad_r = torch.where(vm, torch.where(is_const, g_const, g_var), 0.0)
        return grad_r.to(dtype=ctx.in_dtype), None, None


def _masked_scale_safe_sharpe_fp64(net_ret: Tensor, valid_mask: Tensor, eps_f: float) -> Tensor:
    """Zero-sync masked population-variance FP64 Sharpe matching ``_ScaleSafeSharpeFn``."""
    return _MaskedScaleSafeSharpeFn.apply(net_ret, valid_mask, float(eps_f))


def envelope_smooth_cvar_fp64(
    losses: Tensor,
    *,
    p_tail: float = 0.05,
    tau: float = 1e-3,
    n_bisect: int = 80,
    require_finite: bool = True,
    zero_sync: bool = False,
) -> Tensor:
    """Exact Envelope-Theorem ``C^inf`` Rockafellar–Uryasev smooth CVaR in IEEE FP64.

    - Exact power-of-2 prescaling for ``max |l| > 1e300`` (handles ``(-1e308, +1e308)`` cleanly).
    - Exact discrete binary search + strict ``< p`` / ``> p`` wide-gap plateau routing.
    - Log-space ``excess / p`` and normalized ``softmax(log_sigmoid(z))`` Envelope-Theorem adjoint
      that NEVER materializes ``1 / p`` (handles singleton ``p = 1e-310`` with exact grad ``1.0``!).
    """
    if not isinstance(require_finite, bool):
        raise TypeError(f"require_finite must be bool, got {type(require_finite).__name__}")
    if not isinstance(zero_sync, bool):
        raise TypeError(f"zero_sync must be bool, got {type(zero_sync).__name__}")
    _assert_ieee_float_tensor(
        losses, "losses", require_finite=(require_finite and not _is_cuda_capturing(losses.device))
    )
    if losses.ndim < 1:
        raise ValueError(f"losses must have ndim >= 1, got shape {tuple(losses.shape)}")
    if isinstance(p_tail, (bool, Enum)) or not isinstance(p_tail, (int, float, np.floating)):
        raise TypeError(f"p_tail must be float in (0, 1), got {type(p_tail).__name__}")
    p = float(p_tail)
    if not math.isfinite(p) or not (0.0 < p < 1.0):
        raise ValueError(f"p_tail must lie in (0, 1), got {p_tail!r}")
    t = _assert_positive_finite_float(tau, "tau")
    if isinstance(n_bisect, bool) or not isinstance(n_bisect, int) or n_bisect < 1:
        raise ValueError(f"n_bisect must be int >= 1, got {n_bisect!r}")

    l64 = losses.to(dtype=torch.float64)
    if int(l64.shape[-1]) == 0:
        raise ValueError("losses last dimension must be >= 1")
    eff_zs = zero_sync or _is_cuda_capturing(l64.device)
    return _EnvelopeSmoothCVaRFn.apply(l64, p, t, int(n_bisect), eff_zs)


class _CertifiedSTEIdentityFn(torch.autograd.Function):
    """Straight-through certified return passing ``w_cert`` verbatim (ZERO ``inf - inf`` NaN!)."""

    @staticmethod
    def forward(ctx: Any, w_live: Tensor, w_cert: Tensor) -> Tensor:
        return w_cert

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, None]:
        return grad_out, None


class _ScaleSafeSharpeFn(torch.autograd.Function):
    """Overflow/underflow-safe FP64 Sharpe with exact constant & anchor-centered varying paths."""

    @staticmethod
    def forward(ctx: Any, net_ret: Tensor, eps_f: float) -> Tensor:
        r64 = net_ret.to(dtype=torch.float64)
        m_cnt = float(r64.shape[-1])
        with torch.no_grad():
            r_min = r64.amin(dim=-1, keepdim=True)
            r_max = r64.amax(dim=-1, keepdim=True)
            is_const = r_min == r_max  # (*lead, 1)

            # Exact constant-series value in original units (fixes [DBL_MAX, DBL_MAX], eps=1!)
            const_val = r64[..., 0] / eps_f

            # Varying-series value centered around representable anchor r[..., :1]
            # (fixes (2^60, 2^60 - 128), eps=1e-4 -> exact 1.8014398509481984e16, P0-B6-6!)
            anchor = r64[..., :1]
            row_abs_max = torch.maximum(r_min.abs(), r_max.abs())
            s_a = torch.where(
                row_abs_max > 1e300,
                torch.full_like(row_abs_max, 4.0),
                torch.ones_like(row_abs_max),
            )
            a_s = anchor / s_a
            diff_s = r64 / s_a - a_s
            mu_off_s = diff_s.mean(dim=-1, keepdim=True)
            c_s_a = diff_s - mu_off_s
            mu_s_a = (a_s + mu_off_s).squeeze(-1)

            e_sa = torch.where(s_a.squeeze(-1) > 2.0, 2, 0).to(dtype=torch.int64)
            m_mu, e_mu_raw = torch.frexp(mu_s_a)
            e_mu = e_mu_raw.to(dtype=torch.int64) + e_sa

            eps_s_a = eps_f / s_a
            d_max = torch.maximum(c_s_a.abs().amax(dim=-1, keepdim=True), eps_s_a)
            _, d_exp = torch.frexp(d_max)
            d_sh = (d_exp - 1).to(dtype=torch.int64)
            c_d = torch.ldexp(c_s_a, (-d_sh).to(dtype=torch.int32))
            e_d = torch.ldexp(eps_s_a, (-d_sh).to(dtype=torch.int32))
            den_u = torch.sqrt((c_d * c_d).mean(dim=-1) + (e_d * e_d).squeeze(-1))
            m_du, e_du = torch.frexp(den_u)
            e_den = e_du.to(dtype=torch.int64) + d_sh.squeeze(-1) + e_sa

            var_val = torch.where(
                m_mu != 0.0,
                torch.ldexp(
                    m_mu / m_du,
                    (e_mu - e_den).clamp(min=-2000, max=2000).to(dtype=torch.int32),
                ),
                torch.zeros_like(mu_s_a),
            )
            out = torch.where(is_const.squeeze(-1), const_val, var_val)

        ctx.save_for_backward(is_const, c_d, den_u, m_du, e_den, out)
        ctx.eps_f = eps_f
        ctx.m_cnt = m_cnt
        ctx.in_dtype = net_ret.dtype
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None
        is_const, c_d, den_u, m_du, e_den, out = ctx.saved_tensors
        g64 = grad_out.to(dtype=torch.float64)
        eps_f = float(ctx.eps_f)
        m_cnt = float(ctx.m_cnt)

        # Constant-series analytic VJP: g / (M * eps) factoring M and eps separately (P2-B6-11)!
        m_g, e_g = torch.frexp(g64)
        m_m, e_m = math.frexp(m_cnt)
        m_eps, e_eps = math.frexp(eps_f)
        g_const_1d = torch.where(
            m_g != 0.0,
            torch.ldexp(
                m_g / (m_m * m_eps),
                (e_g.to(dtype=torch.int64) - int(e_m) - int(e_eps))
                .clamp(min=-2000, max=2000)
                .to(dtype=torch.int32),
            ),
            torch.zeros_like(g64),
        )
        g_const = g_const_1d.unsqueeze(-1).expand_as(c_d)

        # Varying-series analytic VJP: (g / (M * D)) * (1 - S * (c_d / den_u))
        u_vec = c_d / den_u.unsqueeze(-1)
        huge_s = out.abs() > 1e150
        out_safe = torch.where(huge_s, torch.zeros_like(out), out)
        factor_std = 1.0 - out_safe.unsqueeze(-1) * u_vec
        m_f, e_f = torch.frexp(factor_std)
        e_base = e_g.to(dtype=torch.int64) - int(e_m) - e_den
        g_var_std = torch.where(
            (m_g.unsqueeze(-1) != 0.0) & (m_f != 0.0),
            torch.ldexp(
                (m_g.unsqueeze(-1) * m_f) / (m_m * m_du.unsqueeze(-1)),
                (e_base.unsqueeze(-1) + e_f.to(dtype=torch.int64))
                .clamp(min=-2000, max=2000)
                .to(dtype=torch.int32),
            ),
            torch.zeros_like(c_d),
        )
        # Split-term fallback when |S| > 1e150 so S * u_vec never overflows
        g_term1 = torch.where(
            m_g.unsqueeze(-1) != 0.0,
            torch.ldexp(
                m_g.unsqueeze(-1) / (m_m * m_du.unsqueeze(-1)),
                e_base.unsqueeze(-1).clamp(min=-2000, max=2000).to(dtype=torch.int32),
            ),
            torch.zeros_like(c_d),
        )
        m_o, e_o = torch.frexp(out)
        m_uv, e_uv = torch.frexp(u_vec)
        g_term2 = torch.where(
            (m_g.unsqueeze(-1) != 0.0) & (m_o.unsqueeze(-1) != 0.0) & (m_uv != 0.0),
            torch.ldexp(
                (m_g.unsqueeze(-1) * m_o.unsqueeze(-1) * m_uv) / (m_m * m_du.unsqueeze(-1)),
                (
                    e_base.unsqueeze(-1)
                    + e_o.unsqueeze(-1).to(dtype=torch.int64)
                    + e_uv.to(dtype=torch.int64)
                )
                .clamp(min=-2000, max=2000)
                .to(dtype=torch.int32),
            ),
            torch.zeros_like(c_d),
        )
        g_var = torch.where(huge_s.unsqueeze(-1), g_term1 - g_term2, g_var_std)
        grad_r = torch.where(is_const, g_const, g_var)
        return grad_r.to(dtype=ctx.in_dtype), None


class _ScaleSafeSimbalLossFn(torch.autograd.Function):
    """Zero-sync overflow-safe FP64 Charbonnier-SIMBAL loss with exact backward (P1-B6-11)."""

    @staticmethod
    def forward(ctx: Any, r_w: Tensor, simbal_eps: float) -> Tensor:
        k_exp = int(r_w.shape[0])
        dev = r_w.device
        eye = torch.eye(k_exp, dtype=torch.float64, device=dev)
        with torch.no_grad():
            r_max = r_w.abs().amax()
            _, r_exp = torch.frexp(r_max)
            use_scale = r_max > 1e100
            zero_i32 = torch.zeros((), device=dev, dtype=torch.int32)
            e_r_t = torch.where(use_scale, r_exp.to(dtype=torch.int32) - 1, zero_i32)
            r_s = torch.ldexp(r_w, -e_r_t)
            gram_s = r_s @ r_s.T
            shift_2 = -2 * e_r_t
            diff_s = gram_s - torch.ldexp(eye, shift_2)
            eps_s = torch.ldexp(torch.full_like(diff_s, simbal_eps), shift_2)
            h_s = torch.hypot(diff_s, eps_s)
            abs_ds = diff_s.abs()
            term_s = torch.where(
                abs_ds <= eps_s,
                (diff_s / (h_s + eps_s).clamp(min=1e-300)) * diff_s,
                h_s - eps_s,
            )
            mean_s = term_s.sum() / float(k_exp)
            loss = torch.ldexp(mean_s, 2 * e_r_t)
            ratio_d = torch.where(
                h_s > 0.0,
                diff_s / torch.where(h_s > 0.0, h_s, torch.ones_like(h_s)),
                torch.zeros_like(diff_s),
            )
        ctx.save_for_backward(r_s, ratio_d, e_r_t)
        ctx.k_exp = k_exp
        return loss

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None
        r_s, ratio_d, e_r_t = ctx.saved_tensors
        g64 = grad_out.to(dtype=torch.float64)
        k_exp = float(ctx.k_exp)
        base_grad_s = (2.0 / k_exp) * (ratio_d @ r_s)
        g_std = g64 * base_grad_s
        m_g, e_g = torch.frexp(g64)
        m_b, e_b = torch.frexp(base_grad_s)
        nz = (m_g != 0.0) & (m_b != 0.0)
        exp_tot = (
            e_g.to(dtype=torch.int64) + e_b.to(dtype=torch.int64) + e_r_t.to(dtype=torch.int64)
        ).clamp(min=-2000, max=2000)
        grad_scaled = torch.where(
            nz,
            torch.ldexp(m_g * m_b, exp_tot.to(dtype=torch.int32)),
            torch.zeros_like(base_grad_s),
        )
        grad_r = torch.where(e_r_t == 0, g_std, grad_scaled)
        return grad_r, None


class _BatchedBoxNeutralZeroSyncFn(torch.autograd.Function):
    """Zero-sync batched FP64 box+neutral QP projection with exact implicit differentiation."""

    @staticmethod
    def forward(
        ctx: Any,
        z: Tensor,
        lo: Tensor,
        hi: Tensor,
        locked_mask: Tensor,
        locked_val: Tensor,
    ) -> Tensor:
        free = ~locked_mask
        n_a = int(z.shape[-1])
        if n_a == 0:
            ctx.save_for_backward(locked_val, lo, hi, locked_mask)
            return locked_val.clone()
        with torch.no_grad():
            s_req = -torch.where(locked_mask, locked_val, 0.0).sum(dim=-1, keepdim=True)
            n_free = free.sum(dim=-1, keepdim=True).to(dtype=torch.long)
            has_free = n_free > 0
            # Exact breakpoint binary search isolates the active affine segment even for
            # extreme dynamic ranges like z = [1e20, -1e20, 0.0] (C4-P2-AUDIT-P2-2).
            bp_all = torch.cat(
                [
                    torch.where(free, z - hi, float("inf")),
                    torch.where(free, z - lo, float("inf")),
                ],
                dim=-1,
            )
            bp_s = torch.sort(bp_all, dim=-1).values
            last_bp = (2 * n_free - 1).clamp(min=0, max=2 * n_a - 1)
            j_lo = torch.zeros_like(last_bp)
            j_hi = last_bp.clone()
            n_bp_steps = int(math.ceil(math.log2(max(2 * n_a, 2)))) + 2
            for _ in range(n_bp_steps):
                j_mid = (j_lo + j_hi) // 2
                mu_m_raw = torch.gather(bp_s, -1, j_mid)
                mu_m = torch.where(has_free & torch.isfinite(mu_m_raw), mu_m_raw, 0.0)
                s_m = torch.where(free, torch.clamp(z - mu_m, min=lo, max=hi), 0.0).sum(
                    dim=-1, keepdim=True
                )
                eq_m = s_m == s_req
                gt_m = s_m > s_req
                j_lo = torch.where(eq_m | gt_m, j_mid, j_lo)
                j_hi = torch.where(eq_m | (~gt_m), j_mid, j_hi)
            mu_last_raw = torch.gather(bp_s, -1, last_bp)
            mu_last = torch.where(has_free & torch.isfinite(mu_last_raw), mu_last_raw, 0.0)
            s_last = torch.where(free, torch.clamp(z - mu_last, min=lo, max=hi), 0.0).sum(
                dim=-1, keepdim=True
            )
            j_lo = torch.where(s_last >= s_req, last_bp, j_lo)
            j_hi = torch.where(s_last >= s_req, last_bp, j_hi)
            mu_lo_raw = torch.gather(bp_s, -1, j_lo)
            mu_hi_raw = torch.gather(bp_s, -1, j_hi)
            mu_lo = torch.where(has_free & torch.isfinite(mu_lo_raw), mu_lo_raw, 0.0)
            mu_hi = torch.where(has_free & torch.isfinite(mu_hi_raw), mu_hi_raw, 0.0)
            # Anchor-translate z so tied/clustered large scores (|z| >= 2^52 * (hi - lo),
            # e.g. [1e16, 1e16, 0.0] or [-1e20, -1e20, 0.0]) keep full FP64 offset precision
            # around the active cluster atom (`C4-P3-AUDIT-P2-1`).
            max_abs_b = torch.where(free, torch.maximum(lo.abs(), hi.abs()), 0.0).amax(
                dim=-1, keepdim=True
            )
            span = 2.0 * max_abs_b + 1.0
            z_lo = torch.where(free, z - mu_lo, 0.0)
            s_lo_neg = torch.where(free, torch.clamp(z_lo + span, min=lo, max=hi), 0.0).sum(
                dim=-1, keepdim=True
            )
            s_lo_pos = torch.where(free, torch.clamp(z_lo - span, min=lo, max=hi), 0.0).sum(
                dim=-1, keepdim=True
            )
            in_lo = (s_lo_neg >= s_req) & (s_lo_pos <= s_req)
            z_hi = torch.where(free, z - mu_hi, 0.0)
            s_hi_neg = torch.where(free, torch.clamp(z_hi + span, min=lo, max=hi), 0.0).sum(
                dim=-1, keepdim=True
            )
            s_hi_pos = torch.where(free, torch.clamp(z_hi - span, min=lo, max=hi), 0.0).sum(
                dim=-1, keepdim=True
            )
            in_hi = (~in_lo) & (s_hi_neg >= s_req) & (s_hi_pos <= s_req)
            in_neither = (~in_lo) & (~in_hi)
            anchor = torch.where(
                in_lo,
                mu_lo,
                torch.where(in_hi, mu_hi, torch.where(s_lo_neg < s_req, mu_lo, mu_hi)),
            )
            z_c = torch.where(free, z - anchor, 0.0)
            gap_ok = in_neither & (s_lo_pos > s_req) & (s_hi_neg < s_req)
            anchor = torch.where(gap_ok, mu_lo, anchor)
            z_c = torch.where(gap_ok, z_lo, z_c)
            d_lo = -span
            d_hi = torch.where(gap_ok, (mu_hi - mu_lo) + span, span)
            for _ in range(60):
                d_mid = 0.5 * d_lo + 0.5 * d_hi
                w_mid = torch.where(free, torch.clamp(z_c - d_mid, min=lo, max=hi), 0.0)
                s_mid = w_mid.sum(dim=-1, keepdim=True)
                eq_s = s_mid == s_req
                gt_s = s_mid > s_req
                d_lo = torch.where(eq_s | gt_s, d_mid, d_lo)
                d_hi = torch.where(eq_s | (~gt_s), d_mid, d_hi)
            d_star = 0.5 * d_lo + 0.5 * d_hi
            w_out = torch.where(free, torch.clamp(z_c - d_star, min=lo, max=hi), locked_val)
        ctx.save_for_backward(w_out, lo, hi, locked_mask)
        return w_out

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[Tensor | None, None, None, None, Tensor | None]:
        assert_v15_strict_fp32_runtime(grad_out)
        w_out, lo, hi, locked_mask = ctx.saved_tensors
        g64 = grad_out.to(dtype=torch.float64)
        free = ~locked_mask
        interior = free & (w_out > lo) & (w_out < hi)
        has_int = interior.any(dim=-1, keepdim=True).to(dtype=torch.float64)
        cnt_int = interior.to(dtype=torch.float64).sum(dim=-1, keepdim=True).clamp_min(1.0)
        g_int = torch.where(interior, g64, 0.0)
        mean_int = g_int.sum(dim=-1, keepdim=True) / cnt_int
        grad_z = torch.where(interior, g_int - mean_int, 0.0) if ctx.needs_input_grad[0] else None
        grad_lv = (
            torch.where(locked_mask, g64 - mean_int * has_int, 0.0)
            if ctx.needs_input_grad[4]
            else None
        )
        return grad_z, None, None, None, grad_lv


class _SmoothTurnoverImpactCostsFn(torch.autograd.Function):
    """Cancellation-free & subnormal-safe FP64 smooth L1 + 3/2-impact trade costs (P1-B6-20)."""

    @staticmethod
    def forward(ctx: Any, u: Tensor, eps: float) -> tuple[Tensor, Tensor]:
        with torch.no_grad():
            eps_t = torch.full_like(u, eps)
            u_abs = u.abs()
            u_nz = u_abs > 0.0
            m_ue = torch.maximum(u_abs, eps_t)
            u_m = torch.where(u_nz, u_abs / m_ue, torch.zeros_like(u_abs))
            e_m = eps_t / m_ue
            h_m = torch.hypot(u_m, e_m)  # strictly in [1, sqrt(2)]
            smooth_abs = torch.where(
                u_nz,
                u_abs * (u_m / (h_m + e_m)),
                torch.zeros_like(u_abs),
            )
            sqrt_h_m = torch.sqrt(h_m)
            sqrt_e_m = torch.sqrt(e_m)
            pow32_factor = (
                torch.sqrt(m_ue) * (h_m + sqrt_h_m * sqrt_e_m + e_m) / (sqrt_h_m + sqrt_e_m)
            )
            smooth_pow32 = torch.where(
                u_nz,
                smooth_abs * pow32_factor,
                torch.zeros_like(u_abs),
            )
            sign_u = torch.sign(u)
        ctx.save_for_backward(sign_u, u_m, h_m, m_ue)
        return smooth_abs, smooth_pow32

    @staticmethod
    def backward(
        ctx: Any, grad_abs: Tensor | None, grad_pow32: Tensor | None
    ) -> tuple[Tensor | None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None
        sign_u, u_m, h_m, m_ue = ctx.saved_tensors
        grad_u = torch.zeros_like(u_m)
        if grad_abs is not None:
            grad_u = grad_u + grad_abs.to(dtype=torch.float64) * (sign_u * (u_m / h_m))
        if grad_pow32 is not None:
            grad_u = grad_u + grad_pow32.to(dtype=torch.float64) * (
                1.5 * sign_u * (u_m / torch.sqrt(h_m)) * torch.sqrt(m_ue)
            )
        return grad_u, None


# ---------------------------------------------------------------------------
# Typed Configurations, Signals, Context, & Structured Outputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class V15KillSwitchSignal:
    """Normalized causal kill-switch signal consumed by intra-architecture TTT & decision hooks.

    Distinguishes clipping radius ``miras_yaad_delta`` (> 0) from dimensionless damping factor
    ``miras_yaad_damping_scale`` in (0, 1], and requires explicit ``decision_ts_ns`` for every
    active control unless explicitly constructed via ``V15KillSwitchSignal.timeless_identity()``.
    """

    ttt_lr_scale: float | Tensor = 1.0
    ttt_momentum_scale: float | Tensor = 1.0
    gross_exposure_cap: float | Tensor = 1.0
    miras_yaad_delta: float | Tensor | None = None
    miras_yaad_damping_scale: float | Tensor | None = None
    decision_ts_ns: int | None = None
    request_fast_weight_reset: bool = False
    enabled: bool = True
    is_timeless_default: bool = False

    def __post_init__(self) -> None:
        for bname in ("request_fast_weight_reset", "enabled", "is_timeless_default"):
            bval = getattr(self, bname)
            if type(bval) is not bool:
                raise TypeError(f"{bname} must be strict bool, got {type(bval).__name__}: {bval!r}")

    @classmethod
    def timeless_identity(cls) -> V15KillSwitchSignal:
        """Return the ONLY valid timeless neutral identity kill-switch default."""
        return cls(
            ttt_lr_scale=1.0,
            ttt_momentum_scale=1.0,
            gross_exposure_cap=1.0,
            miras_yaad_delta=None,
            miras_yaad_damping_scale=None,
            decision_ts_ns=None,
            request_fast_weight_reset=False,
            enabled=True,
            is_timeless_default=True,
        )


def _validate_unit_scale(val: float | Tensor, name: str) -> float | Tensor:
    if isinstance(val, Tensor):
        _assert_ieee_float_tensor(val, name)
        if val.numel() > 0 and bool(((val < 0.0) | (val > 1.0)).any().item()):
            raise ValueError(f"{name} tensor values must lie in [0, 1]")
        return val
    fv = _coerce_strict_ieee_float_scalar(val, name)
    if not (0.0 <= fv <= 1.0):
        raise ValueError(f"{name} must lie in [0, 1], got {_safe_scalar_repr(val)}")
    return fv


def _validate_pos_unit_scale(val: float | Tensor, name: str) -> float | Tensor:
    if isinstance(val, Tensor):
        _assert_ieee_float_tensor(val, name)
        if val.numel() > 0 and bool(((val <= 0.0) | (val > 1.0)).any().item()):
            raise ValueError(f"{name} tensor values must lie in (0, 1]")
        return val
    fv = _assert_positive_finite_float(val, name)
    if fv > 1.0:
        raise ValueError(f"{name} must lie in (0, 1], got {val!r}")
    return fv


def _validate_positive_radius(val: float | Tensor, name: str) -> float | Tensor:
    if isinstance(val, Tensor):
        _assert_ieee_float_tensor(val, name)
        if val.numel() > 0 and bool((val <= 0.0).any().item()):
            raise ValueError(f"{name} must be strictly > 0")
        return val
    return _assert_positive_finite_float(val, name)


def _is_neutral_scale_one(val: float | Tensor) -> bool:
    if isinstance(val, Tensor):
        return bool(val.numel() > 0 and (val == 1.0).all().item())
    return float(val) == 1.0


def _validate_caller_clock(
    caller_as_of_ts_ns: int | np.signedinteger | np.ndarray | Tensor | None,
    *,
    data_mode: DataMode,
    expected_prefix: tuple[int, ...] | None = None,
    allow_empty_caller_clock: bool = False,
) -> Tensor | None:
    """Validate caller clock unconditionally (signed int64, Mode A seal, non-empty, & prefix)."""
    if caller_as_of_ts_ns is None:
        return None
    caller_ts = _validate_signed_ts_tensor_or_scalar(
        caller_as_of_ts_ns,
        "as_of_ts_ns",
        data_mode=data_mode,
        device=torch.device("cpu"),
    )
    if caller_ts.numel() == 0:
        if not allow_empty_caller_clock:
            raise ValueError(
                "EMPTY_CALLER_CLOCK: non-empty aligned as_of_ts_ns is required for non-empty work"
            )
        return caller_ts
    if expected_prefix is not None:
        _broadcast_clock_tensor(caller_ts, prefix=expected_prefix, name="as_of_ts_ns")
    return caller_ts


def _assert_killswitch_causal_clock(
    sig: V15KillSwitchSignal,
    *,
    data_mode: DataMode,
    caller_as_of_ts_ns: int | np.signedinteger | np.ndarray | Tensor | None,
    require_caller_clock: bool,
    expected_prefix: tuple[int, ...] | None = None,
    allow_empty_caller_clock: bool = False,
) -> None:
    """Enforce ``sig.decision_ts_ns <= caller_as_of_ts_ns`` and Mode A seal fail-closed."""
    # ALWAYS validate caller_as_of_ts_ns FIRST (Mode A seal, empty check, AND prefix alignment),
    # even when sig.enabled=False or sig.is_timeless_default=True (P0-B6-3)!
    caller_ts = _validate_caller_clock(
        caller_as_of_ts_ns,
        data_mode=data_mode,
        expected_prefix=expected_prefix,
        allow_empty_caller_clock=allow_empty_caller_clock,
    )
    if not sig.enabled:
        return
    is_neutral_payload = (
        _is_neutral_scale_one(sig.ttt_lr_scale)
        and _is_neutral_scale_one(sig.ttt_momentum_scale)
        and _is_neutral_scale_one(sig.gross_exposure_cap)
        and sig.miras_yaad_delta is None
        and sig.miras_yaad_damping_scale is None
        and not sig.request_fast_weight_reset
    )
    # Reject is_timeless_default=True unless decision_ts_ns is None & neutral payload (P0-B6-3)!
    if sig.is_timeless_default and (sig.decision_ts_ns is not None or not is_neutral_payload):
        raise ValueError(
            "INVALID_TIMELESS_DEFAULT: is_timeless_default=True is permitted ONLY with "
            "decision_ts_ns=None and exact neutral identity payload (all scales=1, no clip/reset)"
        )
    if sig.decision_ts_ns is None:
        if not (sig.is_timeless_default and is_neutral_payload):
            raise ValueError(
                "KILLSWITCH_CLOCK_REQUIRED: active kill-switch signal requires an explicit "
                "signed int64 decision_ts_ns (or V15KillSwitchSignal.timeless_identity())"
            )
        return

    sig_ts = _validate_signed_ts_scalar(
        sig.decision_ts_ns, "killswitch.decision_ts_ns", data_mode=data_mode
    )
    if caller_ts is None:
        if require_caller_clock:
            raise ValueError(
                "CALLER_CLOCK_REQUIRED: as_of_ts_ns must be provided when applying a timed "
                "kill-switch signal so killswitch.decision_ts_ns <= as_of_ts_ns is enforced"
            )
        return
    if caller_ts.numel() == 0:
        return
    # Check causality on the ORIGINAL non-empty caller clock BEFORE any prefix broadcast!
    if bool((sig_ts > caller_ts).any().item()):
        raise ValueError(
            f"FUTURE_KILLSWITCH_LEAK: killswitch decision_ts_ns={sig_ts} > "
            f"caller as_of_ts_ns={int(caller_ts.min().item())}"
        )


def coerce_killswitch_signal(
    signal: KillSwitchDecision | V15KillSwitchSignal | Mapping[str, Any] | None,
    *,
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    caller_as_of_ts_ns: int | np.signedinteger | np.ndarray | Tensor | None = None,
    require_caller_clock: bool = False,
    expected_prefix: tuple[int, ...] | None = None,
    allow_empty_caller_clock: bool = False,
) -> V15KillSwitchSignal | None:
    """Validate and coerce ``KillSwitchDecision``, ``V15KillSwitchSignal``, or ``Mapping``.

    Canonicalizes ``data_mode`` at the public boundary, rejects active signals omitting
    ``decision_ts_ns`` (unless explicit ``timeless_identity()``), distinguishes clipping radius
    ``miras_yaad_delta`` from dimensionless ``miras_yaad_damping_scale``, and enforces
    ``signal.decision_ts_ns <= caller_as_of_ts_ns`` + Mode A ``< 2024-01-01Z`` seal.
    """
    mode = _coerce_data_mode(data_mode)
    if signal is None:
        _validate_caller_clock(
            caller_as_of_ts_ns,
            data_mode=mode,
            expected_prefix=expected_prefix,
            allow_empty_caller_clock=allow_empty_caller_clock,
        )
        return None
    if isinstance(signal, KillSwitchDecision):
        ts = _validate_signed_ts_scalar(
            signal.decision_ts_ns, "killswitch.decision_ts_ns", data_mode=mode
        )
        out = V15KillSwitchSignal(
            ttt_lr_scale=_validate_unit_scale(signal.ttt_lr_scale, "ttt_lr_scale"),
            ttt_momentum_scale=_validate_unit_scale(
                signal.ttt_momentum_scale, "ttt_momentum_scale"
            ),
            gross_exposure_cap=_validate_unit_scale(
                signal.gross_exposure_cap, "gross_exposure_cap"
            ),
            miras_yaad_delta=None,
            miras_yaad_damping_scale=None,
            decision_ts_ns=ts,
            request_fast_weight_reset=bool(signal.request_fast_weight_reset),
            enabled=True,
            is_timeless_default=False,
        )
        _assert_killswitch_causal_clock(
            out,
            data_mode=mode,
            caller_as_of_ts_ns=caller_as_of_ts_ns,
            require_caller_clock=require_caller_clock,
            expected_prefix=expected_prefix,
            allow_empty_caller_clock=allow_empty_caller_clock,
        )
        return out

    if isinstance(signal, V15KillSwitchSignal):
        ts_opt = (
            _validate_signed_ts_scalar(
                signal.decision_ts_ns, "killswitch.decision_ts_ns", data_mode=mode
            )
            if signal.decision_ts_ns is not None
            else None
        )
        yaad_delta = (
            _validate_positive_radius(signal.miras_yaad_delta, "miras_yaad_delta")
            if signal.miras_yaad_delta is not None
            else None
        )
        yaad_damp = (
            _validate_pos_unit_scale(signal.miras_yaad_damping_scale, "miras_yaad_damping_scale")
            if signal.miras_yaad_damping_scale is not None
            else None
        )
        if yaad_delta is not None and yaad_damp is not None:
            raise ValueError(
                "Specify either miras_yaad_delta (clipping radius) or "
                "miras_yaad_damping_scale (dimensionless scale in (0, 1]), not both"
            )
        out = V15KillSwitchSignal(
            ttt_lr_scale=_validate_unit_scale(signal.ttt_lr_scale, "ttt_lr_scale"),
            ttt_momentum_scale=_validate_unit_scale(
                signal.ttt_momentum_scale, "ttt_momentum_scale"
            ),
            gross_exposure_cap=_validate_unit_scale(
                signal.gross_exposure_cap, "gross_exposure_cap"
            ),
            miras_yaad_delta=yaad_delta,
            miras_yaad_damping_scale=yaad_damp,
            decision_ts_ns=ts_opt,
            request_fast_weight_reset=bool(signal.request_fast_weight_reset),
            enabled=bool(signal.enabled),
            is_timeless_default=bool(signal.is_timeless_default),
        )
        _assert_killswitch_causal_clock(
            out,
            data_mode=mode,
            caller_as_of_ts_ns=caller_as_of_ts_ns,
            require_caller_clock=require_caller_clock,
            expected_prefix=expected_prefix,
            allow_empty_caller_clock=allow_empty_caller_clock,
        )
        return out

    if isinstance(signal, Mapping):
        ts_raw = signal.get("decision_ts_ns")
        ts_opt = (
            _validate_signed_ts_scalar(ts_raw, "killswitch.decision_ts_ns", data_mode=mode)
            if ts_raw is not None
            else None
        )
        yaad_delta_raw = signal.get("miras_yaad_delta")
        if (
            "miras_yaad_damping_scale" in signal
            and "miras_yaad_pseudo_huber_scale" in signal
            and signal["miras_yaad_damping_scale"] is not None
            and signal["miras_yaad_pseudo_huber_scale"] is not None
        ):
            raise ValueError(
                "Specify either miras_yaad_damping_scale or miras_yaad_pseudo_huber_scale, not both"
            )
        yaad_damp_raw = (
            signal.get("miras_yaad_damping_scale")
            if signal.get("miras_yaad_damping_scale") is not None
            else signal.get("miras_yaad_pseudo_huber_scale")
        )
        yaad_delta = (
            _validate_positive_radius(yaad_delta_raw, "miras_yaad_delta")
            if yaad_delta_raw is not None
            else None
        )
        yaad_damp = (
            _validate_pos_unit_scale(yaad_damp_raw, "miras_yaad_damping_scale")
            if yaad_damp_raw is not None
            else None
        )
        if yaad_delta is not None and yaad_damp is not None:
            raise ValueError(
                "Specify either miras_yaad_delta (clipping radius) or "
                "miras_yaad_damping_scale / miras_yaad_pseudo_huber_scale (damping scale), not both"
            )
        out = V15KillSwitchSignal(
            ttt_lr_scale=_validate_unit_scale(signal.get("ttt_lr_scale", 1.0), "ttt_lr_scale"),
            ttt_momentum_scale=_validate_unit_scale(
                signal.get("ttt_momentum_scale", 1.0), "ttt_momentum_scale"
            ),
            gross_exposure_cap=_validate_unit_scale(
                signal.get("gross_exposure_cap", 1.0), "gross_exposure_cap"
            ),
            miras_yaad_delta=yaad_delta,
            miras_yaad_damping_scale=yaad_damp,
            decision_ts_ns=ts_opt,
            request_fast_weight_reset=bool(signal.get("request_fast_weight_reset", False)),
            enabled=bool(signal.get("enabled", True)),
            is_timeless_default=bool(signal.get("is_timeless_default", False)),
        )
        _assert_killswitch_causal_clock(
            out,
            data_mode=mode,
            caller_as_of_ts_ns=caller_as_of_ts_ns,
            require_caller_clock=require_caller_clock,
            expected_prefix=expected_prefix,
            allow_empty_caller_clock=allow_empty_caller_clock,
        )
        return out

    raise TypeError(
        f"Unsupported killswitch_signal type {type(signal).__name__}; expected "
        "KillSwitchDecision, V15KillSwitchSignal, Mapping, or None"
    )


@dataclass(frozen=True, slots=True)
class V15CouplingContext:
    """Optional runtime V15 context carrier passed into real ``F1``–``F5`` forward passes."""

    e_law: Tensor | None = None
    utc_ctx: Tensor | None = None
    gbdt_leaf_emb: Tensor | None = None
    market_ids: Tensor | Sequence[int] | int | MarketId | None = None
    instrument_types: Tensor | Sequence[int] | int | InstrumentType | None = None
    physics_latent: Tensor | None = None
    era_mask: Tensor | None = None
    macro_state: Tensor | None = None
    fm8_partition_id: Tensor | Sequence[int] | int | None = None
    as_of_ts_ns: int | Tensor | None = None
    graph_messages: Tensor | None = None
    narrative_surprise: Tensor | None = None
    causal_mask: Tensor | None = None
    token_valid_mask: Tensor | None = None
    pair_attention_mask: Tensor | None = None
    killswitch_signal: KillSwitchDecision | V15KillSwitchSignal | Mapping[str, Any] | None = None
    quantiles_19: Tensor | None = None
    p_ruin: Tensor | None = None
    ruin_recovery_factor: Tensor | None = None
    p_abstain: Tensor | None = None
    confidence: Tensor | None = None
    horizon_output: UnifiedHorizonOutput | None = None
    horizon_idx: int | None = None
    expm1_log_clamp: float | None = None
    eps_ruin: float | None = None
    w_prev: Tensor | None = None
    adv_ctx: Tensor | None = None
    realized_returns: Tensor | None = None
    factor_loadings: Tensor | None = None
    tradable_mask: Tensor | None = None
    partition_gross_budgets: Mapping[int, float] | None = None
    enabled: bool | None = None

    def __post_init__(self) -> None:
        if self.enabled is not None and type(self.enabled) is not bool:
            raise TypeError(
                f"enabled must be strict bool or None, got {type(self.enabled).__name__}"
            )


@dataclass(frozen=True, slots=True)
class V15DeepCouplingConfig:
    """Immutable configuration for ``V15IntraFamilyCoupling`` strictly scoped to ``F1``–``F5``."""

    family_id: str = "F1"
    hidden_dim: int = 64
    e_law_dim: int = 8
    utc_ctx_dim: int = 8
    gbdt_leaf_dim: int = 16
    physics_latent_dim: int = 32
    macro_state_dim: int = 8
    n_moe_experts: int = NUM_MACRO_VOL_REGIMES
    moe_top_k: int | None = 2
    moe_ffn_dim: int = 64
    graph_msg_dim: int | None = None
    narrative_surprise_dim: int | None = None
    n_attn_heads: int = 4
    attn_softcap: float = 30.0
    n_quantiles: int = 19
    adv_ctx_dim: int = 4
    yaad_huber_delta: float = 1.0
    preserve_phase_norm: bool | None = None
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    enabled: bool = True
    # Decision head / DFL parameters
    dfl_market_neutral: bool = True
    dfl_max_weight: float = 0.20
    dfl_gross_cap: float = 1.0
    dfl_l1_deadband: float = 0.005
    dfl_impact_eta: float = 0.05
    dfl_smooth_eps: float = 1e-4
    dfl_cvar_p_tail: float = 0.05
    dfl_cvar_tau: float = 1e-3
    dfl_sharpe_eps: float = 1e-4
    dfl_sharpe_weight: float = 1.0
    dfl_cvar_weight: float = 0.5
    dfl_turnover_weight: float = 0.1
    dfl_risk_aversion: float = 1.0
    dfl_spectral_gamma: float = 3.0
    dfl_linear_cost_rate: float = 5e-4
    dfl_impact_kappa: float = 5e-3
    partition_gross_budgets: Mapping[int, float] | None = None
    # MoE auxiliary loss weights
    lambda_moe_load_balance: float = 0.01
    lambda_moe_orthogonality: float = 0.10
    lambda_moe_simbal: float = 0.05
    moe_simbal_eps: float = 1e-8
    moe_router_temperature: float = 1.0
    moe_router_softcap: float = 30.0
    moe_bias_clip: float = 2.0
    # Isolated deterministic init seed
    init_seed: int = 150601
    isolate_init_rng: bool = True
    # U-14 opt-in dyadic rotary SO(2) phase bank for F2 towers (False => 0.000e+00)
    use_dyadic_phase_bank: bool = False

    def __post_init__(self) -> None:
        for bname in ("enabled", "dfl_market_neutral", "isolate_init_rng", "use_dyadic_phase_bank"):
            bval = getattr(self, bname)
            if type(bval) is not bool:
                raise TypeError(f"{bname} must be strict bool, got {type(bval).__name__}: {bval!r}")
        fid = assert_canonical_family_id(self.family_id)
        object.__setattr__(self, "family_id", fid)
        mode = _coerce_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)

        for name, val, lo in (
            ("hidden_dim", self.hidden_dim, 1),
            ("e_law_dim", self.e_law_dim, 1),
            ("utc_ctx_dim", self.utc_ctx_dim, 1),
            ("gbdt_leaf_dim", self.gbdt_leaf_dim, 1),
            ("physics_latent_dim", self.physics_latent_dim, 1),
            ("macro_state_dim", self.macro_state_dim, 1),
            ("moe_ffn_dim", self.moe_ffn_dim, 4),
            ("n_attn_heads", self.n_attn_heads, 1),
            ("adv_ctx_dim", self.adv_ctx_dim, 1),
        ):
            if isinstance(val, bool):
                raise ValueError(f"{name} must be int >= {lo}, got {val!r}")
            if type(val) is not int:
                raise TypeError(f"{name} must be exact int (no subclass), got {type(val).__name__}")
            if val < lo:
                raise ValueError(f"{name} must be int >= {lo}, got {val!r}")

        if self.hidden_dim % self.n_attn_heads != 0:
            eff_heads = min(self.n_attn_heads, self.hidden_dim)
            while eff_heads > 1 and (self.hidden_dim % eff_heads != 0):
                eff_heads -= 1
            object.__setattr__(self, "n_attn_heads", eff_heads)
        if type(self.n_moe_experts) is not int:
            raise TypeError(
                "n_moe_experts must be exact int (no subclass), "
                f"got {type(self.n_moe_experts).__name__}"
            )
        if self.n_moe_experts != NUM_MACRO_VOL_REGIMES:
            raise ValueError(
                f"n_moe_experts must equal {NUM_MACRO_VOL_REGIMES} canonical macro-vol regimes, "
                f"got {self.n_moe_experts}"
            )
        if self.moe_top_k is not None:
            if type(self.moe_top_k) is not int:
                raise TypeError(
                    f"moe_top_k must be exact int or None, got {type(self.moe_top_k).__name__}"
                )
            if not (1 <= self.moe_top_k <= self.n_moe_experts):
                raise ValueError(
                    f"moe_top_k must lie in [1, {self.n_moe_experts}], got {self.moe_top_k}"
                )
        if type(self.n_quantiles) is not int:
            raise TypeError(
                "n_quantiles must be exact int (no subclass), "
                f"got {type(self.n_quantiles).__name__}"
            )
        if self.n_quantiles != len(CANONICAL_19Q_TAUS):
            raise ValueError(
                f"n_quantiles must equal {len(CANONICAL_19Q_TAUS)} canonical V15 quantiles, "
                f"got {self.n_quantiles}"
            )
        for opt_name, opt_val in (
            ("graph_msg_dim", self.graph_msg_dim),
            ("narrative_surprise_dim", self.narrative_surprise_dim),
        ):
            if opt_val is not None:
                if isinstance(opt_val, bool):
                    raise ValueError(f"{opt_name} must be int >= 1 or None, got {opt_val!r}")
                if type(opt_val) is not int:
                    raise TypeError(
                        f"{opt_name} must be exact int or None, got {type(opt_val).__name__}"
                    )
                if opt_val < 1:
                    raise ValueError(f"{opt_name} must be int >= 1 or None, got {opt_val!r}")

        for fname, fval in (
            ("attn_softcap", self.attn_softcap),
            ("yaad_huber_delta", self.yaad_huber_delta),
            ("dfl_max_weight", self.dfl_max_weight),
            ("dfl_gross_cap", self.dfl_gross_cap),
            ("dfl_smooth_eps", self.dfl_smooth_eps),
            ("dfl_cvar_tau", self.dfl_cvar_tau),
            ("dfl_sharpe_eps", self.dfl_sharpe_eps),
            ("dfl_risk_aversion", self.dfl_risk_aversion),
            ("dfl_spectral_gamma", self.dfl_spectral_gamma),
            ("moe_router_temperature", self.moe_router_temperature),
            ("moe_router_softcap", self.moe_router_softcap),
            ("moe_bias_clip", self.moe_bias_clip),
            ("moe_simbal_eps", self.moe_simbal_eps),
        ):
            _assert_positive_finite_float(fval, fname)

        if float(self.dfl_spectral_gamma) > 1e38:
            raise ValueError(
                f"dfl_spectral_gamma must be <= 1e38 for pure IEEE FP32 parameter representation, "
                f"got {self.dfl_spectral_gamma!r}"
            )
        if self.partition_gross_budgets is not None:
            if not isinstance(self.partition_gross_budgets, Mapping):
                raise TypeError("partition_gross_budgets must be Mapping[int, float] or None")
            frozen_b: dict[int, float] = {}
            for k_pid, v_frac in self.partition_gross_budgets.items():
                pid_k = _validate_legal_fm8_code_scalar(k_pid, "partition_gross_budgets.key")
                frozen_b[pid_k] = _assert_nonneg_finite_float(
                    v_frac, f"partition_gross_budgets[{pid_k}]"
                )
            budget_sum_q = sum((Fraction(v) for v in frozen_b.values()), Fraction(0))
            if budget_sum_q > Fraction(1):
                raise ValueError(
                    f"partition_gross_budgets declared sum {float(budget_sum_q):.17g} "
                    "(exact Fraction > 1) exceeds 1.0"
                )
            object.__setattr__(self, "partition_gross_budgets", MappingProxyType(frozen_b))

        if float(self.moe_router_temperature) < _MIN_MOE_ROUTER_TEMPERATURE:
            raise ValueError(
                f"moe_router_temperature must be >= {_MIN_MOE_ROUTER_TEMPERATURE}, "
                f"got {self.moe_router_temperature}"
            )
        if float(self.moe_router_softcap) > _MAX_MOE_ROUTER_SOFTCAP:
            raise ValueError(
                f"moe_router_softcap must be <= {_MAX_MOE_ROUTER_SOFTCAP}, "
                f"got {self.moe_router_softcap}"
            )
        scaled_cap = float(self.moe_router_softcap) / float(self.moe_router_temperature)
        if not math.isfinite(scaled_cap) or scaled_cap > _MAX_MOE_ROUTER_SCALED_SOFTCAP:
            raise ValueError(
                f"moe_router_softcap / moe_router_temperature ({scaled_cap}) must be "
                f"finite <= {_MAX_MOE_ROUTER_SCALED_SOFTCAP}"
            )

        for fname, fval in (
            ("dfl_l1_deadband", self.dfl_l1_deadband),
            ("dfl_impact_eta", self.dfl_impact_eta),
            ("dfl_sharpe_weight", self.dfl_sharpe_weight),
            ("dfl_cvar_weight", self.dfl_cvar_weight),
            ("dfl_turnover_weight", self.dfl_turnover_weight),
            ("dfl_linear_cost_rate", self.dfl_linear_cost_rate),
            ("dfl_impact_kappa", self.dfl_impact_kappa),
            ("lambda_moe_load_balance", self.lambda_moe_load_balance),
            ("lambda_moe_orthogonality", self.lambda_moe_orthogonality),
            ("lambda_moe_simbal", self.lambda_moe_simbal),
        ):
            _assert_nonneg_finite_float(fval, fname)

        p_tail_f = _coerce_strict_ieee_float_scalar(self.dfl_cvar_p_tail, "dfl_cvar_p_tail")
        if not (0.0 < p_tail_f < 1.0):
            raise ValueError(
                f"dfl_cvar_p_tail must lie in (0, 1), got {_safe_scalar_repr(self.dfl_cvar_p_tail)}"
            )
        if type(self.init_seed) is not int:
            raise TypeError(f"init_seed must be exact int, got {type(self.init_seed).__name__}")
        if self.preserve_phase_norm is not None and type(self.preserve_phase_norm) is not bool:
            raise TypeError(
                "preserve_phase_norm must be bool or None, got "
                f"{type(self.preserve_phase_norm).__name__}"
            )
        if fid == "F2" and self.preserve_phase_norm is False:
            raise ValueError(
                "F2_SPHERE_MANIFOLD_VIOLATION: family_id='F2' requires preserve_phase_norm=True "
                "(Euclidean residual updates are forbidden on F2 unitary complex phasor towers)"
            )


@dataclass(frozen=True, slots=True)
class V15MoECouplingOutput:
    """Structured output of ``apply_moe_regime_coupling``."""

    hidden: Tensor
    router_logits: Tensor | None
    regime_probs: Tensor
    router_entropy_norm: Tensor
    load_balance_loss: Tensor
    orthogonality_loss: Tensor
    simbal_router_loss: Tensor
    total_aux_loss: Tensor
    enabled: bool
    full_regime_probs: Tensor | None = None
    router_diagnostics_available: bool = True


@dataclass(frozen=True, slots=True)
class V15DecisionHeadOutput:
    """Structured end-to-end decision output from ``compute_end_to_end_decision_head``."""

    scores: Tensor
    weights: Tensor
    trades: Tensor
    spectral_risk: Tensor | None
    kelly_fraction: Tensor | None
    effective_gross_cap: Tensor
    net_returns: Tensor | None
    net_sharpe: Tensor | None
    smooth_cvar: Tensor | None
    mean_turnover: Tensor | None
    total_loss: Tensor
    max_neutrality_residual: float
    max_box_residual: float
    max_gross_residual: float
    enabled: bool
    per_partition_losses: Mapping[int, Tensor] | None = None


# ---------------------------------------------------------------------------
# Internal Expert & Physics Submodules
# ---------------------------------------------------------------------------


class _OrthogonalSpecialistFFN(nn.Module):
    """Macro-vol regime specialist FFN (``D -> D_ff -> D``) with FP64 Gram signature."""

    def __init__(self, hidden_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.w_up = nn.Linear(hidden_dim, ffn_dim, bias=False, dtype=torch.float32)
        self.w_down = nn.Linear(ffn_dim, hidden_dim, bias=False, dtype=torch.float32)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.w_up.weight, a=math.sqrt(5.0))
            nn.init.xavier_uniform_(self.w_down.weight)

    def flat_signature_fp64(self) -> Tensor:
        return torch.cat(
            [
                self.w_up.weight.reshape(-1).to(dtype=torch.float64),
                self.w_down.weight.reshape(-1).to(dtype=torch.float64),
            ],
            dim=0,
        )

    def forward(self, x_norm: Tensor) -> Tensor:
        return _cpu_tail_free_linear(
            self.w_down,
            _cpu_tail_free_unary(F.silu, _cpu_tail_free_linear(self.w_up, x_norm)),
        )


# ---------------------------------------------------------------------------
# Main Engine: V15IntraFamilyCoupling (Strictly Scoped to F1..F5)
# ---------------------------------------------------------------------------


class V15IntraFamilyCoupling(nn.Module):
    """Deep intra-architecture coupling engine wired opt-in inside ``F1``–``F5`` forward passes.

    Exposes 6 clean, composable, Astra-hardened, FP64-gradcheckable intra-block hook methods:
    1. ``apply_trunk_fusion`` (Unified 2-Dataset ``e_law`` + UTC + Mejora A GBDT/tabular + FM-8)
    2. ``modulate_ttt_write`` (Mejora C direct intra-forward TTT braking + MIRAS-Yaad clipping)
    3. ``apply_jepa_physics_conditioning`` (Mejora B latent physics + ``[ERA_ABSENT]=-1`` honesty)
    4. ``apply_moe_regime_coupling`` (Mejora C orthogonal 4-regime MoE + FM-8 isolated aux loss)
    5. ``apply_graph_narrative_attention_coupling`` (Mejora D causal graph + narrative injection)
    6. ``compute_end_to_end_decision_head`` (Mejoras E/F + rescued V12.7 DFL + 20-atom Kelly)
    """

    def __init__(self, config: V15DeepCouplingConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword arguments, not both")
        cfg = config if config is not None else V15DeepCouplingConfig(**kwargs)
        self.config = cfg
        self.family_spec: V15FamilyHookSpec = V15FamilyHookRegistry.get_spec(cfg.family_id)
        self.family_id: str = self.family_spec.family_id
        self.hidden_dim: int = int(cfg.hidden_dim)
        self.graph_msg_dim: int = int(
            cfg.hidden_dim if cfg.graph_msg_dim is None else cfg.graph_msg_dim
        )
        self.narrative_surprise_dim: int = int(
            cfg.hidden_dim if cfg.narrative_surprise_dim is None else cfg.narrative_surprise_dim
        )
        self.preserve_phase_norm: bool = (
            self.family_spec.preserve_phase_norm
            if cfg.preserve_phase_norm is None
            else bool(cfg.preserve_phase_norm)
        )
        self.data_mode: DataMode = cfg.data_mode
        self.enabled: bool = bool(cfg.enabled)
        # Per-hook permission flags (preserved across master set_enabled toggles!)
        self._hook_enabled: dict[str, bool] = {
            hname: (hname in self.family_spec.enabled_hooks) for hname in HOOK_NAMES
        }

        # Causal FM-8 partitioned historical MoE load bias store (always CPU FP64):
        # partition_code -> [(as_of_ts_ns, load_bias_fp64[K], load_frac_fp64[K], bias_step), ...]
        self._moe_partition_history: dict[int, list[tuple[int, Tensor, Tensor, float]]] = {}

        # Register canonical 19Q taus & weights as non-persistent FP64 buffers
        self.register_buffer(
            "_q19_taus",
            torch.tensor(CANONICAL_19Q_TAUS, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_q19_weights",
            torch.tensor(CANONICAL_19Q_WEIGHTS, dtype=torch.float64),
            persistent=False,
        )

        # Unconditionally isolate RNG when disabled OR isolate_init_rng=True; seed CPU & CUDA!
        should_isolate = bool(cfg.isolate_init_rng) or (not bool(cfg.enabled))
        if should_isolate:
            fork_devices = (
                list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            )
            with torch.random.fork_rng(devices=fork_devices):
                torch.default_generator.manual_seed(int(cfg.init_seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(cfg.init_seed))
                self._build_submodules()
        else:
            self._build_submodules()

    def _build_submodules(self) -> None:
        cfg = self.config
        d = self.hidden_dim

        # --- Hook 1: Intra-trunk fusion (e_law + UTC + GBDT leaf + FM-8 partition embedding) ---
        self.trunk_h_norm_w = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.trunk_elaw_norm_w = nn.Parameter(torch.ones(cfg.e_law_dim, dtype=torch.float32))
        self.trunk_utc_norm_w = nn.Parameter(torch.ones(cfg.utc_ctx_dim, dtype=torch.float32))
        self.trunk_gbdt_norm_w = nn.Parameter(torch.ones(cfg.gbdt_leaf_dim, dtype=torch.float32))
        trunk_in_dim = d + cfg.e_law_dim + cfg.utc_ctx_dim + cfg.gbdt_leaf_dim
        self.trunk_val_proj = nn.Linear(trunk_in_dim, d, bias=True, dtype=torch.float32)
        self.trunk_gate_proj = nn.Linear(trunk_in_dim, d, bias=True, dtype=torch.float32)
        # Point-wise partition embedding keyed by canonical FM-8 code in [0..127]
        self.trunk_partition_embed = nn.Embedding(
            FM8_MAX_PARTITION_CODE + 1, d, dtype=torch.float32
        )
        self.trunk_out_norm_w = nn.Parameter(torch.ones(d, dtype=torch.float32))
        # Single-Zero W_out = 0 (bias=False!)
        self.trunk_w_out = nn.Linear(d, d, bias=False, dtype=torch.float32)

        # --- Hook 3: JEPA physics conditioning + 4-invariant auxiliary physics heads ---
        self.jepa_h_norm_w = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.jepa_p_norm_w = nn.Parameter(torch.ones(cfg.physics_latent_dim, dtype=torch.float32))
        self.jepa_fuse_proj = nn.Linear(
            d + cfg.physics_latent_dim, d, bias=True, dtype=torch.float32
        )
        self.jepa_film_gate = nn.Linear(cfg.physics_latent_dim, d, bias=True, dtype=torch.float32)
        self.jepa_out_norm_w = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.jepa_w_out = nn.Linear(d, d, bias=False, dtype=torch.float32)
        # Auxiliary 4-head physics predictors from internal hidden state h (4 invariants)
        self.jepa_aux_rmt_head = nn.Linear(d, 4, bias=True, dtype=torch.float32)
        self.jepa_aux_vol_head = nn.Linear(d, 4, bias=True, dtype=torch.float32)
        self.jepa_aux_ofi_head = nn.Linear(d, 4, bias=True, dtype=torch.float32)
        self.jepa_aux_tail_head = nn.Linear(d, 4, bias=True, dtype=torch.float32)

        # --- Hook 4: Orthogonal 4-regime MoE coupling (`router_*` naming for F4/F5 AGC exclude) ---
        k_exp = int(cfg.n_moe_experts)
        self.moe_in_norm_w = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.moe_macro_norm_w = nn.Parameter(torch.ones(cfg.macro_state_dim, dtype=torch.float32))
        self.router_regime_hidden = nn.Linear(d, k_exp, bias=True, dtype=torch.float32)
        self.router_regime_macro = nn.Linear(
            cfg.macro_state_dim, k_exp, bias=False, dtype=torch.float32
        )
        self.moe_experts = nn.ModuleList(
            [_OrthogonalSpecialistFFN(d, cfg.moe_ffn_dim) for _ in range(k_exp)]
        )
        self.moe_out_norm_w = nn.Parameter(torch.ones(d, dtype=torch.float32))
        # Single-Zero W_out = 0 for both hidden residual and router logit coupling!
        self.moe_w_out = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.router_logit_w_out = nn.Linear(k_exp, k_exp, bias=False, dtype=torch.float32)
        self.router_scale_w_out = nn.Linear(k_exp, 1, bias=False, dtype=torch.float32)

        # --- Hook 5: Causal Graph + Narrative Surprise intra-attention injection ---
        self.gn_h_norm_w = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.gn_graph_norm_w = nn.Parameter(torch.ones(self.graph_msg_dim, dtype=torch.float32))
        self.gn_narr_norm_w = nn.Parameter(
            torch.ones(self.narrative_surprise_dim, dtype=torch.float32)
        )
        self.gn_graph_proj = nn.Linear(self.graph_msg_dim, d, bias=True, dtype=torch.float32)
        self.gn_narr_proj = nn.Linear(
            self.narrative_surprise_dim, d, bias=True, dtype=torch.float32
        )
        self.gn_w_q = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.gn_w_k = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.gn_w_v = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.gn_gate_proj = nn.Linear(2 * d, d, bias=True, dtype=torch.float32)
        self.gn_out_norm_w = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.gn_w_out = nn.Linear(d, d, bias=False, dtype=torch.float32)

        # --- Hook 6: End-to-End Decision Head (20-atom Spectral-Kelly + Proximal-KKT DFL) ---
        self.decision_h_norm_w = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.decision_score_mlp = nn.Linear(d, d, bias=True, dtype=torch.float32)
        # Single-Zero W_out = 0 for hidden->score residual (step-0 exact base_scores identity!)
        self.decision_score_w_out = nn.Linear(d, 1, bias=False, dtype=torch.float32)
        self.decision_log_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))
        g_init = float(cfg.dfl_spectral_gamma)
        inv_sp_gamma = (
            g_init + math.log(-math.expm1(-g_init))
            if g_init > 20.0
            else math.log(math.expm1(g_init))
        )
        self.decision_log_gamma = nn.Parameter(torch.tensor(inv_sp_gamma, dtype=torch.float32))
        self.decision_q19_mlp = nn.Linear(6, 8, bias=True, dtype=torch.float32)
        # Single-Zero W_out = 0 for 20-atom Spectral-Kelly refinement & ADV modulation
        self.decision_q19_w_out = nn.Linear(8, 1, bias=False, dtype=torch.float32)
        self.decision_adv_norm_w = nn.Parameter(torch.ones(cfg.adv_ctx_dim, dtype=torch.float32))
        self.decision_adv_mlp = nn.Linear(cfg.adv_ctx_dim, 4, bias=True, dtype=torch.float32)
        self.decision_adv_w_out = nn.Linear(4, 1, bias=False, dtype=torch.float32)

        self._reset_parameters()
        if self.preserve_phase_norm:
            tag_v15_sphere_manifold_params(self)

    def agc_excluded_param_ids(self) -> frozenset[int]:
        """Exact `id(param)` set for MoE/regime router parameters exempt from AGC (`exclude_f4`)."""
        ids: set[int] = set()
        for mod in (
            self.router_regime_hidden,
            self.router_regime_macro,
            self.router_logit_w_out,
            self.router_scale_w_out,
        ):
            for p in mod.parameters():
                ids.add(id(p))
        return frozenset(ids)

    def single_zero_param_ids(self) -> frozenset[int]:
        """Exact `id(param)` set for all 9 Single-Zero `W_out=0` terminal residual projections."""
        return frozenset(id(lin.weight) for lin in self._single_zero_projections())

    def sphere_manifold_param_ids(self) -> frozenset[int]:
        """Exact `id(param)` set for `F2` complex phase-preserving coupling parameters."""
        if not self.preserve_phase_norm:
            return frozenset()
        return frozenset(id(p) for p in self.parameters() if p.is_floating_point())

    def _single_zero_projections(self) -> tuple[nn.Linear, ...]:
        """Return all 9 Single-Zero bias-free ``W_out = 0`` residual projections."""
        return (
            self.trunk_w_out,
            self.jepa_w_out,
            self.moe_w_out,
            self.router_logit_w_out,
            self.router_scale_w_out,
            self.gn_w_out,
            self.decision_score_w_out,
            self.decision_q19_w_out,
            self.decision_adv_w_out,
        )

    def _reset_parameters(self) -> None:
        with torch.no_grad():
            # Non-zero internal projections (prevent FM-5 double-zero deadlock!)
            for lin in (
                self.trunk_val_proj,
                self.trunk_gate_proj,
                self.jepa_fuse_proj,
                self.jepa_film_gate,
                self.jepa_aux_rmt_head,
                self.jepa_aux_vol_head,
                self.jepa_aux_ofi_head,
                self.jepa_aux_tail_head,
                self.router_regime_hidden,
                self.router_regime_macro,
                self.gn_graph_proj,
                self.gn_narr_proj,
                self.gn_w_q,
                self.gn_w_k,
                self.gn_w_v,
                self.gn_gate_proj,
                self.decision_score_mlp,
                self.decision_q19_mlp,
                self.decision_adv_mlp,
            ):
                nn.init.xavier_uniform_(lin.weight)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)

            nn.init.normal_(self.trunk_partition_embed.weight, mean=0.0, std=0.10)

            # Single-Zero W_out = 0 ONLY on all 9 final bias-free residual output projections!
            for zero_lin in self._single_zero_projections():
                nn.init.zeros_(zero_lin.weight)

    def set_enabled(self, enabled: bool) -> None:
        """Toggle master switch on/off without altering per-hook permission flags."""
        self.enabled = bool(enabled)

    def set_hook_enabled(self, hook_name: str, enabled: bool) -> None:
        """Enable or disable a single hook while enforcing immutable family policy."""
        if type(hook_name) is not str or hook_name not in HOOK_NAMES:
            raise ValueError(f"Unknown hook {hook_name!r}; expected one of {HOOK_NAMES}")
        if bool(enabled) and hook_name not in self.family_spec.enabled_hooks:
            raise PermissionError(
                f"HOOK_NOT_PERMITTED_FOR_FAMILY: cannot enable {hook_name!r} on family "
                f"{self.family_id!r} (permitted={self.family_spec.enabled_hooks})"
            )
        self._hook_enabled[hook_name] = bool(enabled)

    def is_hook_enabled(self, hook_name: str) -> bool:
        """Return whether a hook's preserved per-hook switch is enabled."""
        if type(hook_name) is not str or hook_name not in HOOK_NAMES:
            raise ValueError(f"Unknown hook {hook_name!r}; expected one of {HOOK_NAMES}")
        return bool(self._hook_enabled[hook_name])

    def reset_single_zero(self) -> None:
        """Reset ONLY the 9 Single-Zero ``W_out`` residual projections to exact ``0.0``."""
        with torch.no_grad():
            for zero_lin in self._single_zero_projections():
                nn.init.zeros_(zero_lin.weight)

    def _is_enabled(self, enabled: bool | None) -> bool:
        """Logical AND of master switch and optional call-level flag (master off wins!)."""
        return bool(self.enabled) and (True if enabled is None else bool(enabled))

    def _hook_active(
        self,
        hook_name: str,
        enabled: bool | None = None,
        *,
        context_enabled: bool | None = None,
    ) -> bool:
        """Logical AND of master, family policy, per-hook flag, context flag, and call flag."""
        return (
            bool(self.enabled)
            and (hook_name in self.family_spec.enabled_hooks)
            and bool(self._hook_enabled.get(hook_name, False))
            and (True if context_enabled is None else bool(context_enabled))
            and (True if enabled is None else bool(enabled))
        )

    def _apply_residual(self, h: Tensor, delta: Tensor) -> Tensor:
        if self.preserve_phase_norm:
            return pairwise_phase_sphere_retract_fp64(h, delta)
        return h + delta

    def apply_f2_phase_coupling(
        self,
        h: Tensor,
        *,
        context: V15CouplingContext | None = None,
        enabled: bool | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Run ``F2`` complex-phase-preserving coupling strictly enforcing pairwise ``SO(2)``."""
        if enabled is False or not is_v15_coupling_active(self, context):
            return h, {"enabled": False, "family_id": self.family_id}
        if not self.preserve_phase_norm:
            raise ValueError(
                "F2_PHASE_COUPLING_REQUIRES_PRESERVE_PHASE_NORM: "
                f"family_id={self.family_id!r} has preserve_phase_norm=False"
            )
        return self.forward(h, context=context, enabled=enabled)

    @staticmethod
    def _align_optional_stream_fp64(
        stream: Tensor | None,
        *,
        name: str,
        prefix_shape: tuple[int, ...],
        expected_dim: int,
        device: torch.device,
        require_finite: bool = True,
    ) -> Tensor:
        """Align an optional side stream strictly in IEEE FP64 BEFORE normalization/narrowing."""
        if stream is None:
            return torch.zeros((*prefix_shape, expected_dim), device=device, dtype=torch.float64)
        _assert_ieee_float_tensor(stream, name, require_finite=require_finite)
        t = stream.to(device=device, dtype=torch.float64)
        if tuple(t.shape) == (*prefix_shape, expected_dim):
            return t
        if t.ndim == 1 and int(t.shape[0]) == expected_dim:
            return t.view((1,) * len(prefix_shape) + (expected_dim,)).expand(
                (*prefix_shape, expected_dim)
            )
        if t.ndim == 2 and len(prefix_shape) >= 1 and int(t.shape[-1]) == expected_dim:
            if int(t.shape[0]) == 1:
                return t.view((1,) * len(prefix_shape) + (expected_dim,)).expand(
                    (*prefix_shape, expected_dim)
                )
            if int(t.shape[0]) == prefix_shape[-1]:
                view_s = (1,) * (len(prefix_shape) - 1) + (prefix_shape[-1], expected_dim)
                return t.view(view_s).expand((*prefix_shape, expected_dim))
        raise ValueError(
            f"{name} shape {tuple(stream.shape)} incompatible with expected "
            f"{(*prefix_shape, expected_dim)}"
        )

    # -----------------------------------------------------------------------
    # Hook 1: Intra-Trunk Fusion (Mejora A + Unified 2-Dataset e_law/UTC/FM-8)
    # -----------------------------------------------------------------------

    def apply_trunk_fusion(
        self,
        h: Tensor,
        *,
        e_law: Tensor | None = None,
        utc_ctx: Tensor | None = None,
        gbdt_leaf_emb: Tensor | None = None,
        market_ids: Tensor | Sequence[int] | int | MarketId | None = None,
        instrument_types: Tensor | Sequence[int] | int | InstrumentType | None = None,
        fm8_partition_id: Tensor | Sequence[int] | np.ndarray | int | None = None,
        enabled: bool | None = None,
    ) -> Tensor:
        """Apply strictly point-wise, FM-8 isolated, Single-Zero intra-trunk residual fusion."""
        if not self._hook_active("apply_trunk_fusion", enabled):
            return h
        _assert_ieee_float_tensor(h, "h")
        if h.ndim < 2 or int(h.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"h must have shape (..., {self.hidden_dim}) with ndim >= 2, got {tuple(h.shape)}"
            )
        if h.numel() == 0:
            return h

        orig_dtype = h.dtype
        param_dtype = self.trunk_w_out.weight.dtype
        dev = h.device
        prefix = tuple(h.shape[:-1])
        cfg = self.config

        p_codes = _resolve_canonical_fm8_partitions(
            prefix=prefix,
            device=dev,
            market_ids=market_ids,
            instrument_types=instrument_types,
            fm8_partition_id=fm8_partition_id,
            require_explicit=False,
        )

        # Normalize ALL finite streams strictly in FP64 BEFORE narrowing to param_dtype!
        h_norm = fp64_safe_rmsnorm(h, self.trunk_h_norm_w).to(dtype=param_dtype)
        e_64 = self._align_optional_stream_fp64(
            e_law,
            name="e_law",
            prefix_shape=prefix,
            expected_dim=cfg.e_law_dim,
            device=dev,
        )
        u_64 = self._align_optional_stream_fp64(
            utc_ctx,
            name="utc_ctx",
            prefix_shape=prefix,
            expected_dim=cfg.utc_ctx_dim,
            device=dev,
        )
        g_64 = self._align_optional_stream_fp64(
            gbdt_leaf_emb,
            name="gbdt_leaf_emb",
            prefix_shape=prefix,
            expected_dim=cfg.gbdt_leaf_dim,
            device=dev,
        )

        e_norm = fp64_safe_rmsnorm(e_64, self.trunk_elaw_norm_w).to(dtype=param_dtype)
        u_norm = fp64_safe_rmsnorm(u_64, self.trunk_utc_norm_w).to(dtype=param_dtype)
        g_norm = fp64_safe_rmsnorm(g_64, self.trunk_gbdt_norm_w).to(dtype=param_dtype)

        fused_in = torch.cat([h_norm, e_norm, u_norm, g_norm], dim=-1)
        val = _cpu_tail_free_unary(F.silu, _cpu_tail_free_linear(self.trunk_val_proj, fused_in))
        gate = _cpu_tail_free_unary(
            torch.sigmoid, _cpu_tail_free_linear(self.trunk_gate_proj, fused_in)
        )
        feat = val * gate

        # Point-wise FM-8 partition conditioning (0.000e+00 cross-market bleed!)
        if p_codes is not None:
            p_emb = self.trunk_partition_embed(p_codes).to(dtype=param_dtype)
            feat = feat * (1.0 + 0.25 * _cpu_tail_free_unary(torch.tanh, p_emb))

        feat_norm = fp64_safe_rmsnorm(feat, self.trunk_out_norm_w).to(dtype=param_dtype)
        delta = _cpu_tail_free_linear(self.trunk_w_out, feat_norm).to(dtype=orig_dtype)
        return self._apply_residual(h, delta)

    # -----------------------------------------------------------------------
    # Hook 2: Direct Intra-Forward TTT Braking & MIRAS-Yaad Clipping (Mejora C)
    # -----------------------------------------------------------------------

    def _coerce_runtime_killswitch(
        self,
        killswitch_signal: KillSwitchDecision | V15KillSwitchSignal | Mapping[str, Any] | None,
        *,
        as_of_ts_ns: int | np.signedinteger | np.ndarray | Tensor | None,
        expected_prefix: tuple[int, ...] | None = None,
        allow_empty_caller_clock: bool = False,
    ) -> V15KillSwitchSignal | None:
        if killswitch_signal is None:
            _validate_caller_clock(
                as_of_ts_ns,
                data_mode=self.data_mode,
                expected_prefix=expected_prefix,
                allow_empty_caller_clock=allow_empty_caller_clock,
            )
            return None
        return coerce_killswitch_signal(
            killswitch_signal,
            data_mode=self.data_mode,
            caller_as_of_ts_ns=as_of_ts_ns,
            require_caller_clock=True,
            expected_prefix=expected_prefix,
            allow_empty_caller_clock=allow_empty_caller_clock,
        )

    def is_ttt_frozen(
        self,
        killswitch_signal: KillSwitchDecision | V15KillSwitchSignal | Mapping[str, Any] | None,
        *,
        as_of_ts_ns: int | np.signedinteger | np.ndarray | Tensor | None = None,
        enabled: bool | None = None,
    ) -> bool:
        """Return True iff TTT hook is active and ``ttt_lr_scale == 0.0`` (hard freeze)."""
        if not self._hook_active("modulate_ttt_write", enabled):
            return False
        sig = self._coerce_runtime_killswitch(
            killswitch_signal, as_of_ts_ns=as_of_ts_ns, allow_empty_caller_clock=False
        )
        if sig is None or not sig.enabled:
            return False
        lr_s = sig.ttt_lr_scale
        if isinstance(lr_s, Tensor):
            return bool(lr_s.numel() > 0 and (lr_s == 0.0).all().item())
        return float(lr_s) == 0.0

    def scale_forget_rate(
        self,
        forget_rate: Tensor | float | None,
        *,
        killswitch_signal: KillSwitchDecision
        | V15KillSwitchSignal
        | Mapping[str, Any]
        | None = None,
        as_of_ts_ns: int | np.signedinteger | np.ndarray | Tensor | None = None,
        enabled: bool | None = None,
    ) -> Tensor | float | None:
        """Scale fast-weight forget rate ``alpha`` by ``ttt_lr_scale`` (freeze at ``0.0``)."""
        if forget_rate is None or not self._hook_active("modulate_ttt_write", enabled):
            return forget_rate
        allow_empty = isinstance(forget_rate, Tensor) and forget_rate.numel() == 0
        if isinstance(forget_rate, Tensor):
            fr_prefix: tuple[int, ...] | None = (
                tuple(int(d) for d in forget_rate.shape) if forget_rate.numel() > 0 else None
            )
        else:
            fr_prefix = ()
        sig = self._coerce_runtime_killswitch(
            killswitch_signal,
            as_of_ts_ns=as_of_ts_ns,
            expected_prefix=fr_prefix,
            allow_empty_caller_clock=allow_empty,
        )
        if sig is None or not sig.enabled or sig.is_timeless_default:
            return forget_rate
        s = sig.ttt_lr_scale
        if isinstance(forget_rate, Tensor):
            _assert_ieee_float_tensor(forget_rate, "forget_rate")
            if isinstance(s, Tensor):
                s_t = _align_ttt_control_tensor(
                    s,
                    target_shape=tuple(forget_rate.shape),
                    name="ttt_lr_scale",
                    device=forget_rate.device,
                    dtype=forget_rate.dtype,
                    trailing_feature_axis=False,
                )
                return forget_rate * s_t
            return forget_rate * float(s)
        if isinstance(forget_rate, bool) or not math.isfinite(float(forget_rate)):
            raise ValueError(f"forget_rate must be finite float or Tensor, got {forget_rate!r}")
        if isinstance(s, Tensor):
            if s.numel() != 1:
                raise ValueError("Scalar forget_rate requires scalar ttt_lr_scale")
            return float(forget_rate) * float(s.item())
        return float(forget_rate) * float(s)

    def scale_retention_decay(
        self,
        decay: Tensor | float,
        *,
        killswitch_signal: KillSwitchDecision
        | V15KillSwitchSignal
        | Mapping[str, Any]
        | None = None,
        as_of_ts_ns: int | np.signedinteger | np.ndarray | Tensor | None = None,
        enabled: bool | None = None,
    ) -> Tensor | float:
        """Interpolate retention decay via ``(1 - s) + s * decay`` (exact at endpoints)."""
        if not self._hook_active("modulate_ttt_write", enabled):
            return decay
        allow_empty = isinstance(decay, Tensor) and decay.numel() == 0
        if isinstance(decay, Tensor):
            dec_prefix: tuple[int, ...] | None = (
                tuple(int(d) for d in decay.shape) if decay.numel() > 0 else None
            )
        else:
            dec_prefix = ()
        sig = self._coerce_runtime_killswitch(
            killswitch_signal,
            as_of_ts_ns=as_of_ts_ns,
            expected_prefix=dec_prefix,
            allow_empty_caller_clock=allow_empty,
        )
        if sig is None or not sig.enabled or sig.is_timeless_default:
            return decay
        s = sig.ttt_lr_scale
        if isinstance(decay, Tensor):
            _assert_ieee_float_tensor(decay, "decay")
            orig_dtype = decay.dtype
            d64 = decay.to(dtype=torch.float64)
            if isinstance(s, Tensor):
                s64 = _align_ttt_control_tensor(
                    s,
                    target_shape=tuple(d64.shape),
                    name="ttt_lr_scale",
                    device=d64.device,
                    dtype=torch.float64,
                    trailing_feature_axis=False,
                )
            else:
                s64 = torch.tensor(float(s), device=d64.device, dtype=torch.float64)
            out64 = (1.0 - s64) + s64 * d64
            return out64.to(dtype=orig_dtype)
        if isinstance(decay, bool) or not math.isfinite(float(decay)):
            raise ValueError(f"decay must be finite float or Tensor, got {decay!r}")
        if isinstance(s, Tensor):
            if s.numel() != 1:
                raise ValueError("Scalar decay requires scalar ttt_lr_scale")
            sf = float(s.item())
        else:
            sf = float(s)
        return float((1.0 - sf) + sf * float(decay))

    def modulate_ttt_write(
        self,
        lr: Tensor | float | None,
        momentum: Tensor | float | None,
        grad_or_delta: Tensor | tuple[Tensor, ...] | list[Tensor] | None,
        *,
        killswitch_signal: KillSwitchDecision
        | V15KillSwitchSignal
        | Mapping[str, Any]
        | None = None,
        as_of_ts_ns: int | np.signedinteger | np.ndarray | Tensor | None = None,
        enabled: bool | None = None,
    ) -> tuple[Any, Any, Any]:
        """Directly modulate intra-forward fast-weight write ``(lr, momentum, grad_or_delta)``.

        - Enforces master + family + per-hook AND gate (exact pass-through when disabled).
        - Enforces non-empty causal kill-switch clock ``signal.decision_ts_ns <= as_of_ts_ns``.
        - Validated ``V15KillSwitchSignal.timeless_identity()`` returns ALL three TTT inputs
          ``(lr, momentum, grad_or_delta)`` completely unchanged (incl. unclipped gradient!).
        - Aligns token-prefix control tensors strictly (never expands ``(B, 1)`` to ``(B, B)``).
        """
        if not self._hook_active("modulate_ttt_write", enabled):
            return lr, momentum, grad_or_delta

        # Determine whether any non-empty TTT work is actually present
        def _has_nonempty_work(val: Any) -> bool:
            if val is None:
                return False
            if isinstance(val, Tensor):
                return val.numel() > 0
            if isinstance(val, (tuple, list)):
                return any(_has_nonempty_work(x) for x in val)
            return True

        has_work = (
            _has_nonempty_work(lr)
            or _has_nonempty_work(momentum)
            or _has_nonempty_work(grad_or_delta)
        )
        # Collect ALL live non-empty input prefixes (single grad, tuple/list grads, rate tensors!)
        # so EVERY live input's axis contract is enforced against caller as_of_ts_ns (P0-B6-3/4)!
        live_prefixes: list[tuple[int, ...]] = []
        if isinstance(lr, Tensor) and lr.numel() > 0 and lr.ndim >= 1:
            live_prefixes.append(tuple(int(d) for d in lr.shape))
        if isinstance(momentum, Tensor) and momentum.numel() > 0 and momentum.ndim >= 1:
            live_prefixes.append(tuple(int(d) for d in momentum.shape))
        if isinstance(grad_or_delta, Tensor):
            if grad_or_delta.numel() > 0 and grad_or_delta.ndim >= 2:
                live_prefixes.append(tuple(int(d) for d in grad_or_delta.shape[:-1]))
        elif isinstance(grad_or_delta, (tuple, list)):
            for g_item in grad_or_delta:
                if isinstance(g_item, Tensor) and g_item.numel() > 0 and g_item.ndim >= 2:
                    live_prefixes.append(tuple(int(d) for d in g_item.shape[:-1]))
        # Enforce scalar prefix () for live scalar rates / 1D (D,) gradients when no higher-rank
        # token prefix is present so multi-element clocks cannot authorize single-token writes!
        if not live_prefixes and has_work:
            live_prefixes.append(())

        sig = self._coerce_runtime_killswitch(
            killswitch_signal,
            as_of_ts_ns=as_of_ts_ns,
            expected_prefix=live_prefixes[0] if live_prefixes else None,
            allow_empty_caller_clock=not has_work,
        )
        if as_of_ts_ns is not None and len(live_prefixes) > 1:
            ts_all = _validate_signed_ts_tensor_or_scalar(
                as_of_ts_ns,
                "as_of_ts_ns",
                data_mode=self.data_mode,
                device=torch.device("cpu"),
            )
            if ts_all.numel() > 0:
                for pfx in live_prefixes[1:]:
                    _broadcast_clock_tensor(ts_all, prefix=pfx, name="as_of_ts_ns")
        if sig is None or not sig.enabled or sig.is_timeless_default:
            return lr, momentum, grad_or_delta

        # 1) Modulate learning rate (strict token-prefix alignment!)
        if lr is None:
            lr_mod: Any = None
        elif isinstance(lr, Tensor):
            _assert_ieee_float_tensor(lr, "lr")
            if isinstance(sig.ttt_lr_scale, Tensor):
                lr_s = _align_ttt_control_tensor(
                    sig.ttt_lr_scale,
                    target_shape=tuple(lr.shape),
                    name="ttt_lr_scale",
                    device=lr.device,
                    dtype=lr.dtype,
                    trailing_feature_axis=False,
                )
                lr_mod = lr * lr_s
            else:
                lr_mod = lr * float(sig.ttt_lr_scale)
        else:
            if isinstance(lr, bool) or not math.isfinite(float(lr)):
                raise ValueError(f"lr must be finite float or Tensor, got {lr!r}")
            lr_mod = float(lr) * (
                sig.ttt_lr_scale
                if isinstance(sig.ttt_lr_scale, Tensor)
                else float(sig.ttt_lr_scale)
            )

        # 2) Modulate momentum (strict token-prefix alignment!)
        if momentum is None:
            mom_mod: Any = None
        elif isinstance(momentum, Tensor):
            _assert_ieee_float_tensor(momentum, "momentum")
            if isinstance(sig.ttt_momentum_scale, Tensor):
                m_s = _align_ttt_control_tensor(
                    sig.ttt_momentum_scale,
                    target_shape=tuple(momentum.shape),
                    name="ttt_momentum_scale",
                    device=momentum.device,
                    dtype=momentum.dtype,
                    trailing_feature_axis=False,
                )
                mom_mod = momentum * m_s
            else:
                mom_mod = momentum * float(sig.ttt_momentum_scale)
        else:
            if isinstance(momentum, bool) or not math.isfinite(float(momentum)):
                raise ValueError(f"momentum must be finite float or Tensor, got {momentum!r}")
            mom_mod = float(momentum) * (
                sig.ttt_momentum_scale
                if isinstance(sig.ttt_momentum_scale, Tensor)
                else float(sig.ttt_momentum_scale)
            )

        # 3) Apply dimensionless damping scale OR C^inf MIRAS-Yaad clipping radius
        def _modulate_single_grad(g: Tensor) -> Tensor:
            _assert_ieee_float_tensor(g, "grad_or_delta")
            if sig.miras_yaad_damping_scale is not None:
                ds = sig.miras_yaad_damping_scale
                if isinstance(ds, Tensor):
                    ds_t = _align_ttt_control_tensor(
                        ds,
                        target_shape=tuple(g.shape),
                        name="miras_yaad_damping_scale",
                        device=g.device,
                        dtype=torch.float64,
                        trailing_feature_axis=g.ndim >= 2,
                    )
                    return (g.to(dtype=torch.float64) * ds_t).to(dtype=g.dtype)
                return (g.to(dtype=torch.float64) * float(ds)).to(dtype=g.dtype)
            eff_delta = (
                self.config.yaad_huber_delta
                if sig.miras_yaad_delta is None
                else sig.miras_yaad_delta
            )
            return miras_yaad_clip_tensor_fp64(g, delta=eff_delta)

        if grad_or_delta is None:
            grad_mod: Any = None
        elif isinstance(grad_or_delta, Tensor):
            grad_mod = _modulate_single_grad(grad_or_delta)
        elif isinstance(grad_or_delta, tuple):
            grad_mod = tuple(_modulate_single_grad(g) for g in grad_or_delta)
        elif isinstance(grad_or_delta, list):
            grad_mod = [_modulate_single_grad(g) for g in grad_or_delta]
        else:
            raise TypeError(
                f"grad_or_delta must be Tensor, tuple/list of Tensors, or None, "
                f"got {type(grad_or_delta).__name__}"
            )

        return lr_mod, mom_mod, grad_mod

    # -----------------------------------------------------------------------
    # Hook 3: Intra-Representation JEPA Physics Conditioning (Mejora B)
    # -----------------------------------------------------------------------

    def apply_jepa_physics_conditioning(
        self,
        h: Tensor,
        *,
        physics_latent: Tensor | None = None,
        era_mask: Tensor | None = None,
        enabled: bool | None = None,
    ) -> Tensor:
        """Condition internal representation ``h`` on ``MarketPhysicsJEPA`` latent state.

        Honors canonical ``[ERA_ABSENT] = -1`` (tri-state ``{-1, 0, +1}`` or bool mask):
        - Masked ``ERA_ABSENT`` rows NEVER inspect ``physics_latent`` values (even ``NaN``),
          emit exact ``0.000e+00`` residual delta, and receive exact ``0.000e+00`` gradient!
        - Normalizes ``physics_latent`` in FP64 BEFORE narrowing to ``param_dtype``.
        - Single-Zero ``jepa_w_out = 0`` guarantees exact ``0.000e+00`` step-0 perturbation.
        """
        if not self._hook_active("apply_jepa_physics_conditioning", enabled) or (
            physics_latent is None
        ):
            return h
        _assert_ieee_float_tensor(h, "h")
        _assert_ieee_float_tensor(physics_latent, "physics_latent", require_finite=False)
        if h.ndim < 2 or int(h.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"h must have shape (..., {self.hidden_dim}) with ndim >= 2, got {tuple(h.shape)}"
            )
        if h.numel() == 0:
            return h

        orig_dtype = h.dtype
        param_dtype = self.jepa_w_out.weight.dtype
        dev = h.device
        prefix = tuple(h.shape[:-1])
        p_dim = int(self.config.physics_latent_dim)

        p_raw64 = physics_latent.to(device=dev, dtype=torch.float64)
        if tuple(p_raw64.shape) != (*prefix, p_dim):
            raise ValueError(
                f"physics_latent shape {tuple(physics_latent.shape)} != expected {(*prefix, p_dim)}"
            )

        # Parse era_mask: bool OR tri-state signed int in {-1 (ABSENT), 0 (STALE), +1 (FRESH)}
        if era_mask is None:
            active_mask = torch.ones(prefix, dtype=torch.bool, device=dev)
            fresh_scale = torch.ones((*prefix, 1), dtype=param_dtype, device=dev)
        else:
            if not isinstance(era_mask, Tensor):
                raise TypeError(f"era_mask must be Tensor or None, got {type(era_mask).__name__}")
            em = era_mask.to(device=dev)
            if tuple(em.shape) != prefix:
                raise ValueError(f"era_mask shape {tuple(era_mask.shape)} != h prefix {prefix}")
            if em.dtype == torch.bool:
                active_mask = em
                fresh_scale = em.to(dtype=param_dtype).unsqueeze(-1)
            elif em.dtype in _SIGNED_INT_TORCH_DTYPES:
                em64 = em.to(dtype=torch.int64)
                if bool(((em64 < ERA_ABSENT) | (em64 > int(EraTag.FRESH))).any().item()):
                    raise ValueError(
                        "era_mask signed int values must lie in "
                        "{-1 (ERA_ABSENT), 0 (STALE_PIT), +1 (FRESH)}"
                    )
                active_mask = em64 != ERA_ABSENT
                # FRESH (+1) -> 1.0, STALE_PIT (0) -> 0.5, ERA_ABSENT (-1) -> 0.0
                fresh_scale = torch.where(
                    em64 == int(EraTag.FRESH),
                    torch.ones(prefix, dtype=param_dtype, device=dev),
                    torch.where(
                        em64 == int(EraTag.STALE_PIT),
                        torch.full(prefix, 0.5, dtype=param_dtype, device=dev),
                        torch.zeros(prefix, dtype=param_dtype, device=dev),
                    ),
                ).unsqueeze(-1)
            else:
                raise TypeError(
                    f"era_mask must be bool or signed int tensor in {{-1, 0, +1}}, got {em.dtype}"
                )

        # Mask physics_latent in FP64 BEFORE finiteness & projection (0.000e+00 grad on ERA_ABSENT!)
        active_exp_p = active_mask.unsqueeze(-1).expand_as(p_raw64)
        p_safe64 = torch.where(active_exp_p, p_raw64, torch.zeros_like(p_raw64))
        if bool((active_exp_p & ~torch.isfinite(p_safe64)).any().item()):
            raise ValueError("NON-FINITE values in active (non-ERA_ABSENT) physics_latent entries")

        h_norm = fp64_safe_rmsnorm(h, self.jepa_h_norm_w).to(dtype=param_dtype)
        p_norm = fp64_safe_rmsnorm(p_safe64, self.jepa_p_norm_w).to(dtype=param_dtype)
        fused = _cpu_tail_free_unary(
            F.silu, _cpu_tail_free_linear(self.jepa_fuse_proj, torch.cat([h_norm, p_norm], dim=-1))
        )
        film = _cpu_tail_free_unary(
            torch.sigmoid, _cpu_tail_free_linear(self.jepa_film_gate, p_norm)
        )
        # F-10 fix: apply fresh_scale AFTER fp64_safe_rmsnorm so RMSNorm invariance never erases
        # STALE_PIT (0.5) attenuation back to ~1.0!
        feat = fused * film
        feat_norm = (
            fp64_safe_rmsnorm(feat, self.jepa_out_norm_w).to(dtype=param_dtype) * fresh_scale
        )
        delta = _cpu_tail_free_linear(self.jepa_w_out, feat_norm).to(dtype=orig_dtype)

        # Exact zero delta on ERA_ABSENT entries
        delta = torch.where(active_mask.unsqueeze(-1), delta, torch.zeros_like(delta))
        return self._apply_residual(h, delta)

    def compute_jepa_aux_physics_heads(
        self,
        h: Tensor,
        *,
        targets: Mapping[str, Tensor] | None = None,
        era_mask: Tensor | None = None,
        market_ids: Tensor | Sequence[int] | int | MarketId | None = None,
        instrument_types: Tensor | Sequence[int] | int | InstrumentType | None = None,
        fm8_partition_id: Tensor | Sequence[int] | np.ndarray | int | None = None,
        huber_beta: float = 0.5,
        enabled: bool | None = None,
    ) -> dict[str, Tensor]:
        """Compute 4 auxiliary physics invariant heads & optional partition-isolated Huber loss."""
        dev = h.device
        orig_dtype = h.dtype
        prefix = tuple(h.shape[:-1])
        if not self._hook_active("apply_jepa_physics_conditioning", enabled):
            zero_head = torch.zeros((*prefix, 4), device=dev, dtype=orig_dtype)
            return {
                "delta_rmt_top_k": zero_head,
                "rv_jv_vrp_state": zero_head,
                "ofi_vpin_amihud_state": zero_head,
                "tail_shape_state": zero_head,
                "aux_loss": torch.zeros((), device=dev, dtype=torch.float64),
            }

        _assert_ieee_float_tensor(h, "h", require_finite=False)
        if h.ndim < 2 or int(h.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"h must have shape (..., {self.hidden_dim}) with ndim >= 2, got {tuple(h.shape)}"
            )
        beta = _assert_positive_finite_float(huber_beta, "huber_beta")

        # Validate exact era_mask shape BEFORE computing predictions or loss!
        if era_mask is None:
            pred_valid = torch.ones(prefix, dtype=torch.bool, device=dev)
            loss_valid = pred_valid
        else:
            if not isinstance(era_mask, Tensor):
                raise TypeError(f"era_mask must be Tensor or None, got {type(era_mask).__name__}")
            em = era_mask.to(device=dev)
            if tuple(em.shape) != prefix:
                raise ValueError(f"era_mask shape {tuple(era_mask.shape)} != h prefix {prefix}")
            if em.dtype == torch.bool:
                pred_valid = em
                loss_valid = em
            elif em.dtype in _SIGNED_INT_TORCH_DTYPES:
                em64 = em.to(dtype=torch.int64)
                if bool(((em64 < ERA_ABSENT) | (em64 > int(EraTag.FRESH))).any().item()):
                    raise ValueError("era_mask signed int values must lie in {-1, 0, +1}")
                pred_valid = em64 != ERA_ABSENT
                loss_valid = em64 == int(EraTag.FRESH)
            else:
                raise TypeError(f"era_mask must be bool or signed int, got {era_mask.dtype}")

        n_tokens = int(math.prod(prefix)) if prefix else 1
        require_part = (targets is not None) and (n_tokens > 1)
        p_codes = _resolve_canonical_fm8_partitions(
            prefix=prefix,
            device=dev,
            market_ids=market_ids,
            instrument_types=instrument_types,
            fm8_partition_id=fm8_partition_id,
            require_explicit=require_part,
        )

        # Mask inactive/ERA_ABSENT hidden inputs BEFORE finiteness check & projection!
        pv_h = pred_valid.unsqueeze(-1).expand_as(h)
        h_safe = torch.where(pv_h, h, torch.zeros_like(h))
        if bool((pv_h & ~torch.isfinite(h_safe)).any().item()):
            raise ValueError("NON-FINITE values in active (non-ERA_ABSENT) hidden states")

        param_dtype = self.jepa_aux_rmt_head.weight.dtype
        h_n = fp64_safe_rmsnorm(h_safe, self.jepa_h_norm_w).to(dtype=param_dtype)
        pv_4 = pred_valid.unsqueeze(-1)
        preds: dict[str, Tensor] = {
            "delta_rmt_top_k": torch.where(
                pv_4,
                self.jepa_aux_rmt_head(h_n).to(dtype=orig_dtype),
                torch.zeros((*prefix, 4), device=dev, dtype=orig_dtype),
            ),
            "rv_jv_vrp_state": torch.where(
                pv_4,
                self.jepa_aux_vol_head(h_n).to(dtype=orig_dtype),
                torch.zeros((*prefix, 4), device=dev, dtype=orig_dtype),
            ),
            "ofi_vpin_amihud_state": torch.where(
                pv_4,
                self.jepa_aux_ofi_head(h_n).to(dtype=orig_dtype),
                torch.zeros((*prefix, 4), device=dev, dtype=orig_dtype),
            ),
            "tail_shape_state": torch.where(
                pv_4,
                self.jepa_aux_tail_head(h_n).to(dtype=orig_dtype),
                torch.zeros((*prefix, 4), device=dev, dtype=orig_dtype),
            ),
        }

        aux_loss = (h_safe.to(dtype=torch.float64) * 0.0).sum()
        if targets is not None:
            beta_t = torch.tensor(beta, device=dev, dtype=torch.float64)
            for key in (
                "delta_rmt_top_k",
                "rv_jv_vrp_state",
                "ofi_vpin_amihud_state",
                "tail_shape_state",
            ):
                tgt = targets.get(key)
                if tgt is None:
                    continue
                _assert_ieee_float_tensor(tgt, f"jepa_target.{key}", require_finite=False)
                p64 = preds[key].to(dtype=torch.float64)
                t64 = tgt.to(device=dev, dtype=torch.float64)
                if tuple(t64.shape) != tuple(p64.shape):
                    raise ValueError(
                        f"jepa_target.{key} shape {tuple(t64.shape)} != {tuple(p64.shape)}"
                    )
                if not bool(loss_valid.any().item()):
                    continue
                m_exp = loss_valid.unsqueeze(-1).expand_as(t64)
                t_safe = torch.where(m_exp, t64, torch.zeros_like(t64))
                if bool((m_exp & ~torch.isfinite(t_safe)).any().item()):
                    raise ValueError(f"NON-FINITE active values in jepa_target.{key}")
                diff = torch.where(m_exp, p64 - t_safe, torch.zeros_like(p64))
                # Overflow-safe rationalized pseudo-Huber across ALL finite beta (incl. 1e308!):
                # Small-error branch uses bounded denominator hypot(1, d/beta) + 1 in [2, 1+sqrt(2)]
                # so beta=1e308, d=1 -> exact 0.5 AND beta=1e200, d=1e100 -> exact 5e199 (P1-B6-13)!
                abs_d = diff.abs()
                small_d = abs_d <= beta
                d_small = torch.where(small_d, diff, torch.zeros_like(diff))
                u_small = d_small / beta_t
                denom_small = torch.hypot(torch.ones_like(u_small), u_small) + 1.0
                elem_small = (d_small / denom_small) * d_small

                d_large = torch.where(small_d, torch.zeros_like(diff), diff)
                large_needs_scale = d_large.abs() > 1e300
                l_sc = torch.where(large_needs_scale, torch.full_like(diff, 2.0), 1.0)
                h_large_s = torch.hypot(d_large / l_sc, beta_t / l_sc)
                elem_large = beta_t * ((h_large_s - beta_t / l_sc) * l_sc)
                elem = torch.where(small_d, elem_small, elem_large)
                # Pre-divide by channel/token counts to prevent 0.5e308 overflow (P2-B6-12)!
                tok_loss = (elem / float(elem.shape[-1])).sum(dim=-1)  # (*prefix)
                if p_codes is not None and p_codes.numel() > 0:
                    flat_p = p_codes.reshape(-1)
                    flat_l = tok_loss.reshape(-1)
                    flat_m = loss_valid.reshape(-1)
                    for uniq_p in [int(x) for x in torch.unique(flat_p, sorted=True).tolist()]:
                        pm = (flat_p == uniq_p) & flat_m
                        cnt_p = int(pm.sum().item())
                        if cnt_p > 0:
                            aux_loss = aux_loss + (flat_l[pm] / float(cnt_p)).sum()
                else:
                    n_active = int(loss_valid.sum().item())
                    if n_active > 0:
                        aux_loss = (
                            aux_loss
                            + (
                                (tok_loss / float(n_active)) * loss_valid.to(dtype=torch.float64)
                            ).sum()
                        )

        preds["aux_loss"] = aux_loss
        return preds

    # -----------------------------------------------------------------------
    # Hook 4: Intra-MoE Regime Coupling (Mejora C OrthogonalRegimeMoERouter)
    # -----------------------------------------------------------------------

    def get_extra_state(self) -> dict[str, Any]:
        """Serialize validated FM-8 partitioned MoE causal history into ``state_dict()``."""
        return {
            "format_version": 1,
            "moe_partition_history": {
                int(pid): [
                    {
                        "as_of_ts_ns": int(ts_v),
                        "bias": [float(x) for x in bias_t.detach().cpu().tolist()],
                        "load_frac": [float(x) for x in frac_t.detach().cpu().tolist()],
                        "bias_step": float(step_v),
                    }
                    for ts_v, bias_t, frac_t, step_v in snaps
                ]
                for pid, snaps in sorted(self._moe_partition_history.items())
            },
        }

    def _validate_extra_state(
        self, state: Any
    ) -> dict[int, list[tuple[int, Tensor, Tensor, float]]]:
        """Validate FM-8 partitioned MoE causal history without mutating module state."""
        if not isinstance(state, Mapping):
            raise ValueError(
                f"Unsupported V15IntraFamilyCoupling extra_state format: {type(state).__name__}"
            )
        fmt_v = state.get("format_version")
        if type(fmt_v) is not int or fmt_v != 1:
            raise ValueError(
                f"Unsupported V15IntraFamilyCoupling extra_state format_version: {fmt_v!r}"
            )
        raw_hist = state.get("moe_partition_history")
        if not isinstance(raw_hist, Mapping):
            raise ValueError("Corrupted V15IntraFamilyCoupling extra_state: missing history")
        k_exp = int(self.config.n_moe_experts)
        clip_b = float(self.config.moe_bias_clip)
        target_u = 1.0 / float(k_exp)
        restored: dict[int, list[tuple[int, Tensor, Tensor, float]]] = {}

        def _parse_strict_vec(seq: Any, vec_name: str, pid_v: int) -> list[float]:
            if isinstance(seq, (str, bytes, bytearray)) or not isinstance(seq, Sequence):
                raise ValueError(f"Corrupted {vec_name} vector type for pid={pid_v}")
            if len(seq) != k_exp:
                raise ValueError(f"Corrupted {vec_name} vector length for pid={pid_v}")
            out_v: list[float] = []
            for elem in seq:
                if isinstance(elem, (bool, np.bool_, Enum, str, bytes)) or not isinstance(
                    elem, (int, float, np.integer, np.floating)
                ):
                    raise ValueError(
                        f"Corrupted {vec_name} element type {type(elem).__name__} for pid={pid_v}"
                    )
                fv = float(elem)
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite restored MoE {vec_name} for pid={pid_v}")
                out_v.append(fv)
            return out_v

        for raw_pid, raw_snaps in raw_hist.items():
            pid = _validate_legal_fm8_code_scalar(raw_pid, "extra_state.fm8_partition_id")
            if not isinstance(raw_snaps, Sequence) or isinstance(
                raw_snaps, (str, bytes, bytearray)
            ):
                raise ValueError(f"Corrupted history list for partition {pid}")
            snaps_out: list[tuple[int, Tensor, Tensor, float]] = []
            prev_ts: int | None = None
            expected_bias = torch.zeros(k_exp, dtype=torch.float64, device=torch.device("cpu"))
            for snap in raw_snaps:
                if not isinstance(snap, Mapping):
                    raise ValueError("Corrupted MoE history snapshot entry")
                ts_v = _validate_signed_ts_scalar(
                    snap.get("as_of_ts_ns"), "extra_state.as_of_ts_ns", data_mode=self.data_mode
                )
                if prev_ts is not None and ts_v <= prev_ts:
                    raise ValueError(
                        f"Non-monotonic MoE history timestamp {ts_v} <= {prev_ts} for pid={pid}"
                    )
                prev_ts = ts_v
                step_v = _assert_nonneg_finite_float(
                    snap.get("bias_step", 0.05), "extra_state.bias_step"
                )
                b_vals = _parse_strict_vec(snap.get("bias"), "bias", pid)
                f_vals = _parse_strict_vec(snap.get("load_frac"), "load_frac", pid)
                if any(fv < 0.0 for fv in f_vals) or abs(math.fsum(f_vals) - 1.0) > 1e-12:
                    raise ValueError(f"Restored MoE load_frac violates simplex for pid={pid}")
                b_t = torch.tensor(b_vals, dtype=torch.float64, device=torch.device("cpu"))
                f_t = torch.tensor(f_vals, dtype=torch.float64, device=torch.device("cpu"))
                if bool((b_t.abs() > (clip_b + 1e-12)).any().item()):
                    raise ValueError(f"Restored MoE bias exceeds moe_bias_clip={clip_b}")
                # Verify restored bias matches exact causal load-deficit recurrence (P1-B6-12)!
                deficit_r = target_u - f_t
                step_r = torch.where(
                    deficit_r.abs() > 1e-12,
                    torch.sign(deficit_r) * step_v,
                    torch.zeros_like(deficit_r),
                )
                expected_bias = (expected_bias + step_r).clamp(-clip_b, clip_b)
                if not bool(torch.equal(b_t, expected_bias)):
                    raise ValueError(
                        f"CORRUPTED_MOE_BIAS_RECURRENCE: restored bias {b_t.tolist()} for "
                        f"pid={pid} at ts={ts_v} is inconsistent with load recurrence "
                        f"expected {expected_bias.tolist()}"
                    )
                snaps_out.append((ts_v, expected_bias.clone(), f_t.clone(), step_v))
            if snaps_out:
                restored[pid] = snaps_out
        return restored

    def set_extra_state(self, state: Any) -> None:
        """Restore and validate FM-8 partitioned MoE causal history from ``load_state_dict``."""
        self._moe_partition_history = self._validate_extra_state(state)

    def clear_moe_partition_history(self) -> None:
        """Explicitly clear live MoE partition causal history (for intentional stateless loads)."""
        self._moe_partition_history = {}

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Fail closed pre-mutation on missing or corrupted ``_extra_state`` (P1-B6-22)."""
        if "_extra_state" not in state_dict:
            if strict:
                raise RuntimeError(
                    "Error(s) in loading state_dict for V15IntraFamilyCoupling:\n"
                    '\tMissing key(s) in state_dict: "_extra_state".'
                )
            sd_migrated = dict(state_dict)
            sd_migrated["_extra_state"] = {"format_version": 1, "moe_partition_history": {}}
            res = super().load_state_dict(sd_migrated, strict=False, assign=assign)
            if "_extra_state" not in res.missing_keys:
                res.missing_keys.append("_extra_state")
            return res
        # Preflight _extra_state BEFORE mutating ANY parameter or buffer (atomic 0-param mutation)!
        self._validate_extra_state(state_dict["_extra_state"])
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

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
        """Preflight nested loads for missing OR corrupted ``_extra_state`` BEFORE mutation."""
        extra_key = prefix + "_extra_state"
        if extra_key not in state_dict and self._moe_partition_history:
            raise RuntimeError(
                "Error(s) in loading state_dict for V15IntraFamilyCoupling:\n\t"
                f'Missing key "{extra_key}" while V15IntraFamilyCoupling holds live MoE '
                "partition history; call clear_moe_partition_history() or supply _extra_state "
                "for an intentional stateless restore"
            )
        if extra_key in state_dict:
            self._validate_extra_state(state_dict[extra_key])
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @torch.no_grad()
    def record_moe_partition_load(
        self,
        *,
        fm8_partition_id: int,
        as_of_ts_ns: int,
        observed_load_frac: Tensor | Sequence[float],
        bias_step: float = 0.05,
        enabled: bool | None = None,
    ) -> None:
        """Record strictly causal historical expert load for a legal FM-8 partition (idempotent)."""
        if not self._hook_active("apply_moe_regime_coupling", enabled):
            return
        pid = _validate_legal_fm8_code_scalar(fm8_partition_id, "fm8_partition_id")
        ts = _validate_signed_ts_scalar(as_of_ts_ns, "as_of_ts_ns", data_mode=self.data_mode)
        step_f = _assert_nonneg_finite_float(bias_step, "bias_step")
        k_exp = int(self.config.n_moe_experts)

        if isinstance(observed_load_frac, Tensor):
            _assert_ieee_float_tensor(observed_load_frac, "observed_load_frac")
            frac_t = observed_load_frac.detach().to(device=torch.device("cpu"), dtype=torch.float64)
        elif isinstance(observed_load_frac, np.ndarray):
            if (
                observed_load_frac.dtype == np.bool_
                or not np.issubdtype(observed_load_frac.dtype, np.number)
                or np.issubdtype(observed_load_frac.dtype, np.complexfloating)
            ):
                raise TypeError(
                    f"observed_load_frac requires real numeric dtype, "
                    f"got {observed_load_frac.dtype}"
                )
            frac_t = torch.as_tensor(
                np.ascontiguousarray(observed_load_frac, dtype=np.float64), dtype=torch.float64
            )
        elif isinstance(observed_load_frac, (list, tuple)):
            vals: list[float] = []
            for elem in observed_load_frac:
                if isinstance(elem, (bool, np.bool_, Enum)) or not isinstance(
                    elem, (int, float, np.integer, np.floating)
                ):
                    raise TypeError(
                        f"observed_load_frac elements must be real numbers, "
                        f"got {type(elem).__name__}"
                    )
                vals.append(float(elem))
            frac_t = torch.tensor(vals, dtype=torch.float64)
        else:
            raise TypeError(
                f"observed_load_frac must be Tensor or Sequence of floats, "
                f"got {type(observed_load_frac).__name__}"
            )

        if tuple(frac_t.shape) != (k_exp,) or not bool(torch.isfinite(frac_t).all().item()):
            raise ValueError(f"observed_load_frac must be finite shape ({k_exp},)")
        if bool((frac_t < 0.0).any().item()):
            raise ValueError("observed_load_frac must be non-negative")

        # Overflow-proof scaled simplex norm (handles (1e308, 1e308, 0, 0) -> (0.5, 0.5, 0, 0)!)
        f_max = float(frac_t.max().item())
        if not math.isfinite(f_max) or f_max <= 0.0:
            raise ValueError("observed_load_frac must have strictly positive total mass")
        frac_scaled = frac_t / f_max
        frac_norm = (frac_scaled / frac_scaled.sum()).detach().cpu().clone()
        if not bool(torch.isfinite(frac_norm).all().item()):
            raise ValueError("NON-FINITE normalized observed_load_frac")

        hist = self._moe_partition_history.get(pid, [])
        if hist:
            # Look up ANY existing timestamp FIRST so identical replay of T1 after T2 is idempotent!
            for ex_ts, _ex_bias, ex_frac, ex_step in hist:
                if ex_ts == ts:
                    same_loads = bool(torch.allclose(frac_norm, ex_frac, rtol=0.0, atol=1e-12))
                    same_step = math.isclose(step_f, ex_step, rel_tol=0.0, abs_tol=1e-12)
                    if same_loads and same_step:
                        return
                    raise ValueError(
                        f"CONFLICTING_MOE_HISTORY_REPLAY: fm8_partition_id={pid}, "
                        f"as_of_ts_ns={ts} was already recorded with different "
                        "observed_load_frac or bias_step"
                    )
            last_ts, last_bias, _last_frac, _last_step = hist[-1]
            if ts < last_ts:
                raise ValueError(
                    f"Non-monotonic as_of_ts_ns ({ts} < {last_ts}) for fm8_partition_id={pid}"
                )
            prev_bias = last_bias.to(device=torch.device("cpu"), dtype=torch.float64)
        else:
            prev_bias = torch.zeros(k_exp, dtype=torch.float64, device=torch.device("cpu"))

        # Upstream OrthogonalRegimeMoERouter 1e-12 deadband on load-deficit bias update (P1-B6-11)!
        target = 1.0 / float(k_exp)
        deficit = target - frac_norm
        step_vec = torch.where(
            deficit.abs() > 1e-12,
            torch.sign(deficit) * step_f,
            torch.zeros_like(deficit),
        )
        new_bias = (prev_bias + step_vec).clamp(
            -float(self.config.moe_bias_clip), float(self.config.moe_bias_clip)
        )
        if not bool(torch.isfinite(new_bias).all().item()):
            raise ValueError("NON-FINITE MoE historical load bias")
        # Atomic commit on CPU FP64
        new_hist = [*hist, (ts, new_bias.cpu().clone(), frac_norm.cpu().clone(), step_f)]
        self._moe_partition_history[pid] = new_hist

    def _lookup_causal_partition_state(
        self,
        partition_id: int,
        as_of_ts_ns: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(bias_fp64, target_load_fp64)`` strictly from history ``< as_of_ts_ns``."""
        pid = _validate_legal_fm8_code_scalar(partition_id, "fm8_partition_id")
        k_exp = int(self.config.n_moe_experts)
        zero_b = torch.zeros(k_exp, dtype=torch.float64, device=device)
        unif_l = torch.full((k_exp,), 1.0 / float(k_exp), dtype=torch.float64, device=device)
        hist = self._moe_partition_history.get(pid)
        if not hist:
            return zero_b, unif_l
        # Strictly < as_of_ts_ns (never contemporaneous or future!)
        for ts, b, l_f, _ in reversed(hist):
            if ts < as_of_ts_ns:
                return b.to(device=device), l_f.to(device=device)
        return zero_b, unif_l

    def compute_moe_orthogonality_losses_fp64(
        self,
        *,
        enabled: bool | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute overflow-safe FP64 expert weight orthogonality & Charbonnier-SIMBAL loss."""
        dev = self.router_regime_hidden.weight.device
        if not self._hook_active("apply_moe_regime_coupling", enabled):
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            return zero, zero

        k_exp = int(self.config.n_moe_experts)
        eye = torch.eye(k_exp, dtype=torch.float64, device=dev)

        # 1) Scaled expert signature orthogonality: ||E^T E - I||_F^2 / K (safe up to 1e308!)
        cols: list[Tensor] = []
        eps_o = 1e-8
        sqrt_eps_o = math.sqrt(eps_o)
        for ex in self.moe_experts:
            v = ex.flat_signature_fp64()
            v_scale = v.abs().amax().detach().clamp(min=1.0)
            v_s = v / v_scale
            e_s = sqrt_eps_o / v_scale
            norm_s = torch.sqrt((v_s * v_s).sum() + e_s * e_s)
            cols.append(v_s / norm_s)
        e_mat = torch.stack(cols, dim=1)  # (P, K)
        e_gram = e_mat.T @ e_mat
        ortho_loss = (e_gram - eye).pow(2).sum() / float(k_exp)

        # 2) Upstream raw-Gram Charbonnier-SIMBAL router orthogonality (P1-B6-11):
        #    sum_{i,j} (hypot((R R^T - I_K)_{ij}, simbal_eps) - simbal_eps) / K (arXiv:2506.14038)
        #    Custom autograd.Function avoids PyTorch ldexp backward overflow for r_max > 1e100!
        r_w = self.router_regime_hidden.weight.to(dtype=torch.float64)  # (K, D)
        simbal_eps = float(self.config.moe_simbal_eps)
        simbal_loss = _ScaleSafeSimbalLossFn.apply(r_w, simbal_eps)
        return ortho_loss, simbal_loss

    def apply_moe_regime_coupling(
        self,
        h: Tensor,
        router_logits: Tensor | None = None,
        *,
        macro_state: Tensor | None = None,
        market_ids: Tensor | Sequence[int] | int | MarketId | None = None,
        instrument_types: Tensor | Sequence[int] | int | InstrumentType | None = None,
        fm8_partition_id: Tensor | Sequence[int] | np.ndarray | int | None = None,
        as_of_ts_ns: int | np.signedinteger | np.ndarray | Tensor | None = None,
        enabled: bool | None = None,
        require_finite: bool = True,
    ) -> V15MoECouplingOutput:
        """Apply point-wise FM-8 isolated orthogonal 4-regime MoE coupling inside ``F2``–``F5``.

        Upstream ``OrthogonalRegimeMoERouter`` aligned:
        - Historical load bias is applied ONLY to Top-K sparse expert selection; full regime
          probabilities & epistemic entropy stay strictly unbiased!
        - Requires explicit legal FM-8 partition identity AND explicit per-token/scalar clock
          whenever history is present (never reads ``hist[-1]`` or global ``min``!).
        - Live unequal-width external router bridge via non-constant orthogonal cosine basis.
        """
        dev = h.device
        prefix = tuple(h.shape[:-1])
        k_exp = int(self.config.n_moe_experts)
        if not self._hook_active("apply_moe_regime_coupling", enabled):
            zero = torch.zeros((), dtype=torch.float64, device=dev)
            unif = torch.full((*prefix, k_exp), 1.0 / float(k_exp), dtype=h.dtype, device=dev)
            return V15MoECouplingOutput(
                hidden=h,
                router_logits=router_logits,
                regime_probs=unif,
                router_entropy_norm=torch.ones(prefix, dtype=torch.float64, device=dev),
                load_balance_loss=zero,
                orthogonality_loss=zero,
                simbal_router_loss=zero,
                total_aux_loss=zero,
                enabled=False,
                full_regime_probs=unif,
                router_diagnostics_available=False,
            )

        eff_fin = bool(require_finite) and not _is_cuda_capturing(dev)
        _assert_ieee_float_tensor(h, "h", require_finite=eff_fin)
        if h.ndim < 2 or int(h.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"h must have shape (..., {self.hidden_dim}) with ndim >= 2, got {tuple(h.shape)}"
            )
        if router_logits is not None:
            _assert_ieee_float_tensor(router_logits, "router_logits", require_finite=eff_fin)
            if router_logits.ndim < 2 or tuple(router_logits.shape[:-1]) != prefix:
                raise ValueError(
                    f"router_logits prefix {tuple(router_logits.shape[:-1])} != h prefix {prefix}"
                )
            if int(router_logits.shape[-1]) < 1:
                raise ValueError("router_logits last dimension must be >= 1")

        # Validate clock & Mode A seal FIRST so SealViolationError always takes precedence!
        has_history = bool(self._moe_partition_history)
        as_of_prefix_t: Tensor | None = None
        if as_of_ts_ns is not None:
            ts_t = _validate_signed_ts_tensor_or_scalar(
                as_of_ts_ns,
                "as_of_ts_ns",
                data_mode=self.data_mode,
                device=dev,
                require_sync_check=eff_fin,
            )
            as_of_prefix_t = _broadcast_clock_tensor(ts_t, prefix=prefix, name="as_of_ts_ns")
        elif has_history:
            raise ValueError(
                "MOE_CLOCK_REQUIRED: explicit as_of_ts_ns is required whenever MoE partition "
                "history is non-empty so routing enforces snapshot_ts < as_of_ts_ns"
            )

        # Resolve canonical legal FM-8 partition identity: mandatory on multi-token active MoE
        # reductions (prevents silently pooling unidentified markets into one load loss: P0-B6-2)!
        n_tokens = int(math.prod(prefix)) if prefix else 1
        needs_partition = has_history or (as_of_ts_ns is not None) or (n_tokens > 1)
        part_ids_t = _resolve_canonical_fm8_partitions(
            prefix=prefix,
            device=dev,
            market_ids=market_ids,
            instrument_types=instrument_types,
            fm8_partition_id=fm8_partition_id,
            require_explicit=needs_partition,
            require_sync_check=eff_fin,
        )

        orig_dtype = h.dtype
        param_dtype = self.moe_w_out.weight.dtype
        cfg = self.config

        # Handle empty batch cleanly (differentiable zero loss, zero NaN!)
        if h.numel() == 0:
            zero_diff = (h.to(dtype=torch.float64) * 0.0).sum()
            ortho_loss, simbal_loss = self.compute_moe_orthogonality_losses_fp64(enabled=True)
            total_aux = (
                float(cfg.lambda_moe_load_balance) * zero_diff
                + float(cfg.lambda_moe_orthogonality) * ortho_loss
                + float(cfg.lambda_moe_simbal) * simbal_loss
            )
            empty_p = torch.empty((*prefix, k_exp), dtype=orig_dtype, device=dev)
            empty_e = torch.empty(prefix, dtype=torch.float64, device=dev)
            return V15MoECouplingOutput(
                hidden=h,
                router_logits=router_logits,
                regime_probs=empty_p,
                router_entropy_norm=empty_e,
                load_balance_loss=zero_diff,
                orthogonality_loss=ortho_loss,
                simbal_router_loss=simbal_loss,
                total_aux_loss=total_aux,
                enabled=True,
                full_regime_probs=empty_p,
                router_diagnostics_available=True,
            )

        # 1) Point-wise regime logits in FP64 (normalize macro_state in FP64 BEFORE narrowing!)
        h_norm = fp64_safe_rmsnorm(h, self.moe_in_norm_w, require_finite=eff_fin).to(
            dtype=param_dtype
        )
        raw_logits_64 = _cpu_tail_free_linear(self.router_regime_hidden, h_norm).to(
            dtype=torch.float64
        )
        if macro_state is not None:
            m_64 = self._align_optional_stream_fp64(
                macro_state,
                name="macro_state",
                prefix_shape=prefix,
                expected_dim=cfg.macro_state_dim,
                device=dev,
                require_finite=eff_fin,
            )
            m_norm = fp64_safe_rmsnorm(m_64, self.moe_macro_norm_w, require_finite=eff_fin).to(
                dtype=param_dtype
            )
            raw_logits_64 = raw_logits_64 + _cpu_tail_free_linear(
                self.router_regime_macro, m_norm
            ).to(dtype=torch.float64)

        # 2) FM-8 partition historical causal bias & load target (strictly < token as_of_ts_ns)
        hist_load_targets = torch.full(
            (*prefix, k_exp), 1.0 / float(k_exp), dtype=torch.float64, device=dev
        )
        hist_bias = torch.zeros((*prefix, k_exp), dtype=torch.float64, device=dev)
        if part_ids_t is not None and as_of_prefix_t is not None and has_history:
            for uniq_p in [int(x) for x in torch.unique(part_ids_t).tolist()]:
                p_mask_base = part_ids_t == uniq_p
                ts_sub = torch.unique(as_of_prefix_t[p_mask_base]).tolist()
                for uniq_ts in [int(x) for x in ts_sub]:
                    b_p, l_p = self._lookup_causal_partition_state(uniq_p, uniq_ts, dev)
                    pmask = (p_mask_base & (as_of_prefix_t == uniq_ts)).unsqueeze(-1)
                    hist_bias = torch.where(pmask, b_p.expand_as(hist_bias), hist_bias)
                    hist_load_targets = torch.where(
                        pmask, l_p.expand_as(hist_load_targets), hist_load_targets
                    )

        # 3) Upstream OrthogonalRegimeMoERouter split:
        #    - Unbiased softcap & temperature-scaled logits -> full_probs_64 & entropy
        #    - Strictly prior hist_bias applied ONLY to Top-K selection!
        cap = float(cfg.moe_router_softcap)
        logits_cap = cap * _cpu_tail_free_unary(torch.tanh, raw_logits_64 / cap)
        scaled = logits_cap / float(cfg.moe_router_temperature)
        full_probs_64 = torch.softmax(scaled, dim=-1)

        if cfg.moe_top_k is not None and int(cfg.moe_top_k) < k_exp:
            k_sel = int(cfg.moe_top_k)
            with torch.no_grad():
                sel_scores_64 = scaled + hist_bias
                order_idx = torch.argsort(-sel_scores_64, dim=-1, stable=True)
                topk_idx = order_idx[..., :k_sel]
                sel_mask = torch.zeros_like(scaled, dtype=torch.bool)
                sel_mask.scatter_(-1, topk_idx, True)
            router_probs_64 = _safe_masked_softmax_fp64(scaled, sel_mask, dim=-1)
        else:
            router_probs_64 = full_probs_64

        # Exact normalized Shannon epistemic entropy over UNBIASED full_probs_64 in [0, 1]
        safe_p = torch.where(full_probs_64 > 0.0, full_probs_64, torch.ones_like(full_probs_64))
        ent_terms = torch.where(
            full_probs_64 > 0.0,
            -full_probs_64 * torch.log(safe_p),
            torch.zeros_like(full_probs_64),
        )
        ent_norm = (ent_terms.sum(dim=-1) / math.log(float(k_exp))).clamp(0.0, 1.0)

        # 4) Evaluate 4 orthogonal regime specialist experts point-wise
        exp_outs = torch.stack(
            [ex(h_norm).to(dtype=torch.float64) for ex in self.moe_experts], dim=-2
        )
        mix_64 = (router_probs_64.unsqueeze(-1) * exp_outs).sum(dim=-2)
        mix_norm = fp64_safe_rmsnorm(mix_64, self.moe_out_norm_w, require_finite=eff_fin).to(
            dtype=param_dtype
        )
        h_delta = _cpu_tail_free_linear(self.moe_w_out, mix_norm).to(dtype=orig_dtype)
        h_out = self._apply_residual(h, h_delta)

        # 5) Couple external model router_logits via live Single-Zero W_out=0 bridge!
        coupled_logits: Tensor | None = None
        if router_logits is not None:
            p_param = router_probs_64.to(dtype=param_dtype)
            ext_k = int(router_logits.shape[-1])
            if ext_k == k_exp:
                l_delta = self.router_logit_w_out(p_param).to(dtype=router_logits.dtype)
                coupled_logits = router_logits + l_delta
            else:
                # Non-constant cosine basis ensures live grad even at router_logits == 0!
                s_delta = self.router_scale_w_out(p_param).to(dtype=router_logits.dtype)
                if ext_k == 1:
                    basis = torch.ones((1,), device=dev, dtype=router_logits.dtype)
                else:
                    idx_e = torch.arange(ext_k, device=dev, dtype=torch.float64)
                    basis = torch.cos(math.pi * (idx_e + 0.5) / float(ext_k)).to(
                        dtype=router_logits.dtype
                    )
                coupled_logits = router_logits + s_delta * basis

        # 6) Zero-sync per-FM8-partition isolated load-balance loss via [128] scatter_add_!
        lb_tok = float(k_exp) * (hist_load_targets.detach() * full_probs_64).sum(dim=-1)
        if part_ids_t is not None and part_ids_t.numel() > 0:
            flat_p = part_ids_t.reshape(-1).to(dtype=torch.long)
            flat_lb = lb_tok.reshape(-1)
            valid_p = (flat_p >= 0) & (flat_p < _FM8_LUT_SIZE)
            p_safe = torch.where(valid_p, flat_p, torch.zeros_like(flat_p))
            tot_b = torch.zeros((_FM8_LUT_SIZE,), dtype=torch.float64, device=dev)
            cnt_b = torch.zeros((_FM8_LUT_SIZE,), dtype=torch.float64, device=dev)
            tot_b.scatter_add_(0, p_safe, torch.where(valid_p, flat_lb, 0.0))
            cnt_b.scatter_add_(0, p_safe, valid_p.to(dtype=torch.float64))
            lb_loss = torch.where(cnt_b > 0.0, tot_b / cnt_b.clamp_min(1.0), 0.0).sum()
        else:
            lb_loss = lb_tok.mean()

        ortho_loss, simbal_loss = self.compute_moe_orthogonality_losses_fp64(enabled=True)
        total_aux = (
            float(cfg.lambda_moe_load_balance) * lb_loss
            + float(cfg.lambda_moe_orthogonality) * ortho_loss
            + float(cfg.lambda_moe_simbal) * simbal_loss
        )
        return V15MoECouplingOutput(
            hidden=h_out,
            router_logits=coupled_logits,
            regime_probs=router_probs_64.to(dtype=orig_dtype),
            router_entropy_norm=ent_norm,
            load_balance_loss=lb_loss,
            orthogonality_loss=ortho_loss,
            simbal_router_loss=simbal_loss,
            total_aux_loss=total_aux,
            enabled=True,
            full_regime_probs=full_probs_64.to(dtype=orig_dtype),
            router_diagnostics_available=True,
        )

    # -----------------------------------------------------------------------
    # Hook 5: Intra-Attention Economic Graph & Narrative Surprise (Mejora D)
    # -----------------------------------------------------------------------

    def apply_graph_narrative_attention_coupling(
        self,
        h: Tensor,
        *,
        graph_messages: Tensor | None = None,
        narrative_surprise: Tensor | None = None,
        causal_mask: Tensor | None = None,
        token_valid_mask: Tensor | None = None,
        pair_attention_mask: Tensor | None = None,
        causal_mask_mode: Literal["auto", "token", "pair"] = "auto",
        market_ids: Tensor | Sequence[int] | int | MarketId | None = None,
        instrument_types: Tensor | Sequence[int] | int | InstrumentType | None = None,
        fm8_partition_id: Tensor | Sequence[int] | np.ndarray | int | None = None,
        enabled: bool | None = None,
    ) -> Tensor:
        """Inject causal Economic Graph + Narrative Surprise inside cross-asset/temporal blocks.

        Explicitly distinguishes ``token_valid_mask`` (shape ``prefix``) from
        ``pair_attention_mask`` (shape ``(*prefix, L)`` or shared ``(L, L)``), rejecting ambiguous
        square ``(L, L) == (B, L)`` masks under ``causal_mask_mode="auto"``. Intersects pairwise
        adjacency with canonical legal FM-8 partition equality BEFORE deriving query/key validity!
        """
        if not self._hook_active("apply_graph_narrative_attention_coupling", enabled) or (
            graph_messages is None and narrative_surprise is None
        ):
            return h
        _assert_ieee_float_tensor(h, "h")
        if h.ndim < 2 or int(h.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"h must have shape (..., {self.hidden_dim}) with ndim >= 2, got {tuple(h.shape)}"
            )
        if h.numel() == 0:
            return h
        if causal_mask_mode not in ("auto", "token", "pair"):
            raise ValueError(
                f"causal_mask_mode must be 'auto', 'token', or 'pair', got {causal_mask_mode!r}"
            )

        orig_dtype = h.dtype
        param_dtype = self.gn_w_out.weight.dtype
        dev = h.device
        prefix = tuple(h.shape[:-1])
        seq_len = int(prefix[-1])

        def _check_bool_mask(m: Tensor, nm: str) -> Tensor:
            if not isinstance(m, Tensor) or m.dtype != torch.bool:
                raise TypeError(f"{nm} must be a torch.bool Tensor")
            return m.to(device=dev)

        tok_mask_explicit: Tensor | None = None
        if token_valid_mask is not None:
            tm = _check_bool_mask(token_valid_mask, "token_valid_mask")
            if tuple(tm.shape) != prefix:
                raise ValueError(f"token_valid_mask shape {tuple(tm.shape)} != h prefix {prefix}")
            tok_mask_explicit = tm

        pair_mask: Tensor | None = None
        if pair_attention_mask is not None:
            pm = _check_bool_mask(pair_attention_mask, "pair_attention_mask")
            if tuple(pm.shape) == (*prefix, seq_len):
                pair_mask = pm
            elif pm.ndim == 2 and tuple(pm.shape) == (seq_len, seq_len):
                pair_mask = pm.view((1,) * (len(prefix) - 1) + (seq_len, seq_len)).expand(
                    (*prefix, seq_len)
                )
            else:
                raise ValueError(
                    f"pair_attention_mask shape {tuple(pm.shape)} incompatible with "
                    f"expected {(*prefix, seq_len)} or {(seq_len, seq_len)}"
                )

        if causal_mask is not None:
            cm = _check_bool_mask(causal_mask, "causal_mask")
            if causal_mask_mode == "token":
                if tuple(cm.shape) != prefix:
                    raise ValueError(
                        f"causal_mask (mode='token') shape {tuple(cm.shape)} != prefix {prefix}"
                    )
                tok_mask_explicit = cm if tok_mask_explicit is None else (tok_mask_explicit & cm)
            elif causal_mask_mode == "pair":
                if tuple(cm.shape) == (*prefix, seq_len):
                    cm_p = cm
                elif cm.ndim == 2 and tuple(cm.shape) == (seq_len, seq_len):
                    cm_p = cm.view((1,) * (len(prefix) - 1) + (seq_len, seq_len)).expand(
                        (*prefix, seq_len)
                    )
                else:
                    raise ValueError(
                        f"causal_mask (mode='pair') shape {tuple(cm.shape)} incompatible with "
                        f"{(*prefix, seq_len)} or {(seq_len, seq_len)}"
                    )
                pair_mask = cm_p if pair_mask is None else (pair_mask & cm_p)
            else:
                # Auto mode: reject ambiguous square 2D (B == L) matching BOTH prefix & (L, L)!
                matches_tok = tuple(cm.shape) == prefix
                matches_full_pair = tuple(cm.shape) == (*prefix, seq_len)
                matches_shared_pair = cm.ndim == 2 and tuple(cm.shape) == (seq_len, seq_len)
                if matches_full_pair:
                    pair_mask = cm if pair_mask is None else (pair_mask & cm)
                elif matches_tok and matches_shared_pair:
                    raise ValueError(
                        f"AMBIGUOUS_SQUARE_CAUSAL_MASK: 2D causal_mask shape {tuple(cm.shape)} "
                        f"matches BOTH token prefix {prefix} and shared pair mask "
                        f"{(seq_len, seq_len)}; pass token_valid_mask or pair_attention_mask "
                        "(or causal_mask_mode='token'|'pair') explicitly!"
                    )
                elif matches_tok:
                    tok_mask_explicit = (
                        cm if tok_mask_explicit is None else (tok_mask_explicit & cm)
                    )
                elif matches_shared_pair:
                    cm_p = cm.view((1,) * (len(prefix) - 1) + (seq_len, seq_len)).expand(
                        (*prefix, seq_len)
                    )
                    pair_mask = cm_p if pair_mask is None else (pair_mask & cm_p)
                else:
                    raise ValueError(
                        f"causal_mask shape {tuple(cm.shape)} incompatible with h prefix {prefix}"
                    )

        # Require explicit legal FM-8 partition identity on cross-token pairwise attention!
        p_codes = _resolve_canonical_fm8_partitions(
            prefix=prefix,
            device=dev,
            market_ids=market_ids,
            instrument_types=instrument_types,
            fm8_partition_id=fm8_partition_id,
            require_explicit=(pair_mask is not None and seq_len > 1),
        )

        # Intersect pairwise adjacency with FM-8 same-partition & token validity BEFORE deriving
        # query_valid and kv_valid!
        if pair_mask is not None:
            if p_codes is not None:
                same_part = p_codes.unsqueeze(-1) == p_codes.unsqueeze(-2)
                pair_mask = pair_mask & same_part
            if tok_mask_explicit is not None:
                pair_mask = (
                    pair_mask & tok_mask_explicit.unsqueeze(-1) & tok_mask_explicit.unsqueeze(-2)
                )
            query_valid = pair_mask.any(dim=-1)
            kv_valid = pair_mask.any(dim=-2)
        else:
            query_valid = (
                tok_mask_explicit
                if tok_mask_explicit is not None
                else torch.ones(prefix, dtype=torch.bool, device=dev)
            )
            kv_valid = query_valid

        # Mask out blocked keys/tokens in FP64 BEFORE finiteness check & BEFORE RMSNorm/projection!
        comb_signal = torch.zeros((*prefix, self.hidden_dim), device=dev, dtype=param_dtype)

        if graph_messages is not None:
            _assert_ieee_float_tensor(graph_messages, "graph_messages", require_finite=False)
            gm64 = graph_messages.to(device=dev, dtype=torch.float64)
            if tuple(gm64.shape) != (*prefix, self.graph_msg_dim):
                raise ValueError(
                    f"graph_messages shape {tuple(gm64.shape)} != expected "
                    f"{(*prefix, self.graph_msg_dim)}"
                )
            gm_mask = kv_valid.unsqueeze(-1).expand_as(gm64)
            gm_safe64 = torch.where(gm_mask, gm64, torch.zeros_like(gm64))
            if bool((gm_mask & ~torch.isfinite(gm_safe64)).any().item()):
                raise ValueError("NON-FINITE values in active graph_messages entries")
            gm_norm = fp64_safe_rmsnorm(gm_safe64, self.gn_graph_norm_w).to(dtype=param_dtype)
            comb_signal = comb_signal + _cpu_tail_free_unary(
                F.silu, _cpu_tail_free_linear(self.gn_graph_proj, gm_norm)
            )

        if narrative_surprise is not None:
            _assert_ieee_float_tensor(
                narrative_surprise, "narrative_surprise", require_finite=False
            )
            ns64 = narrative_surprise.to(device=dev, dtype=torch.float64)
            if tuple(ns64.shape) != (*prefix, self.narrative_surprise_dim):
                raise ValueError(
                    f"narrative_surprise shape {tuple(ns64.shape)} != expected "
                    f"{(*prefix, self.narrative_surprise_dim)}"
                )
            ns_mask = kv_valid.unsqueeze(-1).expand_as(ns64)
            ns_safe64 = torch.where(ns_mask, ns64, torch.zeros_like(ns64))
            if bool((ns_mask & ~torch.isfinite(ns_safe64)).any().item()):
                raise ValueError("NON-FINITE values in active narrative_surprise entries")
            ns_norm = fp64_safe_rmsnorm(ns_safe64, self.gn_narr_norm_w).to(dtype=param_dtype)
            comb_signal = comb_signal + _cpu_tail_free_unary(
                F.silu, _cpu_tail_free_linear(self.gn_narr_proj, ns_norm)
            )

        h_norm = fp64_safe_rmsnorm(h, self.gn_h_norm_w).to(dtype=param_dtype)

        if pair_mask is not None:
            n_heads = int(self.config.n_attn_heads)
            head_dim = self.hidden_dim // n_heads
            q = (
                self.gn_w_q(h_norm).view(*prefix, n_heads, head_dim).transpose(-3, -2)
            )  # (..., H, L, dh)
            k = self.gn_w_k(comb_signal).view(*prefix, n_heads, head_dim).transpose(-3, -2)
            v = self.gn_w_v(comb_signal).view(*prefix, n_heads, head_dim).transpose(-3, -2)

            scale = 1.0 / math.sqrt(float(head_dim))
            scores_64 = (
                torch.matmul(q.to(dtype=torch.float64), k.to(dtype=torch.float64).transpose(-1, -2))
                * scale
            )
            cap = float(self.config.attn_softcap)
            scores_64 = cap * _cpu_tail_free_unary(torch.tanh, scores_64 / cap)
            pm_h = pair_mask.unsqueeze(-3).expand(*prefix[:-1], n_heads, seq_len, seq_len)
            attn_w = _safe_masked_softmax_fp64(scores_64, pm_h, dim=-1)
            ctx_64 = torch.matmul(attn_w, v.to(dtype=torch.float64))
            ctx = (
                ctx_64.transpose(-3, -2)
                .contiguous()
                .view(*prefix, self.hidden_dim)
                .to(dtype=param_dtype)
            )
        else:
            q = self.gn_w_q(h_norm)
            v = self.gn_w_v(comb_signal)
            ctx = v * _cpu_tail_free_unary(torch.sigmoid, q)

        gate = _cpu_tail_free_unary(
            torch.sigmoid,
            _cpu_tail_free_linear(self.gn_gate_proj, torch.cat([h_norm, ctx], dim=-1)),
        )
        gated_norm = fp64_safe_rmsnorm(gate * ctx, self.gn_out_norm_w).to(dtype=param_dtype)
        delta = _cpu_tail_free_linear(self.gn_w_out, gated_norm).to(dtype=orig_dtype)
        delta = torch.where(query_valid.unsqueeze(-1), delta, torch.zeros_like(delta))
        return self._apply_residual(h, delta)

    # -----------------------------------------------------------------------
    # Hook 6: End-to-End Decision Head (20-atom Spectral-Kelly + Prox-KKT DFL)
    # -----------------------------------------------------------------------

    def _compute_20atom_spectral_kelly_features_fp64(
        self,
        quantiles_19: Tensor,
        *,
        p_ruin: Tensor,
        ruin_recovery_factor: Tensor,
        confidence: Tensor,
        active_mask: Tensor,
        expm1_log_clamp: float = 10.0,
        require_finite: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute full Tier A 20-atom Spectral-Kelly ``(features_6d, srm_fp64, kelly_fp64)``.

        - Consumes ALL 20 atoms: ruin atom ``x_0 = rec - 1`` (mass ``p_ruin``) + 19 survival atoms
          ``x_j = expm1(clamp(q_j, +-expm1_log_clamp))`` (mass ``(1 - p_ruin) * omega_j``),
          honoring Tier A ``UnifiedHorizonOutput.expm1_log_clamp`` so Kelly NEVER produces
          negative wealth on any positive-mass Tier A atom (``P0-B6-9``)!
        - Computes exact log-sum-exp normalized exponential spectral weights (``sum W_k == 1.0``
          even at ``gamma = 6000``!).
        - Constrains Kelly fraction strictly inside positive-wealth domain ``1 + f * x_k > 0`` on
          EVERY positive-mass atom and gates by ``confidence = 1 - p_abstain``!
        - Masks inactive/locked rows to safe neutral quantiles BEFORE finiteness/monotonicity.
        """
        _assert_ieee_float_tensor(quantiles_19, "quantiles_19", require_finite=False)
        clamp_val = _assert_positive_finite_float(expm1_log_clamp, "expm1_log_clamp")
        if clamp_val > 700.0:
            raise ValueError(f"expm1_log_clamp must be <= 700.0, got {clamp_val}")
        if quantiles_19.ndim < 2 or int(quantiles_19.shape[-1]) != 19:
            raise ValueError(
                f"quantiles_19 must have last dim 19, got shape {tuple(quantiles_19.shape)}"
            )
        dev = active_mask.device
        q_raw = quantiles_19.to(device=dev, dtype=torch.float64)
        # Safe monotonic neutral quantiles for locked rows so NaN/Inf on locked rows NEVER aborts!
        neutral_q = torch.linspace(-0.09, 0.09, 19, device=dev, dtype=torch.float64).expand_as(
            q_raw
        )
        act_q = active_mask.unsqueeze(-1).expand_as(q_raw)
        q64 = torch.where(act_q, q_raw, neutral_q)
        if require_finite and not _is_cuda_capturing(dev):
            if bool((act_q & ~torch.isfinite(q64)).any().item()):
                raise ValueError("NON-FINITE active values in quantiles_19")
            if bool((q64[..., 1:] < q64[..., :-1] - 1e-7).any().item()):
                raise ValueError("quantiles_19 violates monotonic non-decreasing invariant")

        w_q = self._q19_weights.to(device=dev, dtype=torch.float64)
        gamma = (
            _overflow_safe_softplus_tau_fp64(
                self.decision_log_gamma.to(device=dev, dtype=torch.float64), 1.0
            )
            + 1e-4
        )

        # Full 20-atom simple-return mixture matching Tier A UnifiedHorizonHead!
        x_ruin = (ruin_recovery_factor - 1.0).unsqueeze(-1)  # (..., 1)
        x_surv = torch.expm1(q64.clamp(min=-clamp_val, max=clamp_val))  # (..., 19)
        atoms = torch.cat([x_ruin, x_surv], dim=-1)  # (..., 20)
        m_ruin = p_ruin.unsqueeze(-1)  # (..., 1)
        m_surv = (1.0 - p_ruin).unsqueeze(-1) * w_q  # (..., 19)
        masses = torch.cat([m_ruin, m_surv], dim=-1)  # (..., 20), exact sum == 1.0!

        # Mask unsupported (zero-mass) atoms BEFORE moment/skew computation so zero-mass extreme
        # atoms (e.g. clamp=250, p_ruin=1, p_abstain=1) NEVER emit 0 * inf = NaN (P0-B6-9)!
        pos_mass = masses > 0.0
        safe_atoms = torch.where(pos_mass, atoms, torch.zeros_like(atoms))
        mu = (masses * safe_atoms).sum(dim=-1)
        centered = torch.where(pos_mass, safe_atoms - mu.unsqueeze(-1), torch.zeros_like(atoms))
        c_max = centered.abs().amax(dim=-1, keepdim=True)
        # Detach c_scale and clamp min=1.0 (scales ONLY large >1 atoms, NEVER differentiates
        # 1e-3 / tiny_c_scale -> -inf -> NaN on 0 < c_max <= 1e-155, P0-B6-9)!
        c_scale = c_max.detach().clamp(min=1.0)
        c_s = centered / c_scale  # strictly in [-1, 1]!
        var_s = (masses * c_s * c_s).sum(dim=-1)  # in [0, 1]
        c_sc_1d = c_scale.squeeze(-1)
        # Zero-derivative-safe scaled sqrt for std_s (radicand >= 1.0 everywhere so var_s == 0
        # NEVER differentiates sqrt(0) -> inf/NaN at q=0 or p_ruin=1, P0-B6-9!)
        eps_std_s = 1e-3 / c_sc_1d
        m_std = torch.maximum(torch.sqrt(var_s.detach().clamp(min=0.0)), eps_std_s).clamp(
            min=2.0**-1022
        )
        std_s = m_std * torch.sqrt((var_s / m_std) / m_std + (eps_std_s / m_std).pow(2))
        # Pre-mask/clamp z_norm strictly to [-1e8, 1e8] BEFORE .pow(3) so extreme clamps (e.g.
        # clamp=300, tiny-mass survivor/ruin) NEVER overflow z_norm^3 to inf/NaN (P0-B6-9)!
        std_col = std_s.unsqueeze(-1)
        in_z_range = pos_mass & (c_s.abs() <= 1e8 * std_col)
        safe_c_z = torch.where(in_z_range, c_s, torch.zeros_like(c_s))
        safe_std_z = torch.where(in_z_range, std_col, torch.ones_like(std_col))
        z_norm = torch.where(
            pos_mass,
            torch.where(in_z_range, safe_c_z / safe_std_z, torch.sign(c_s) * 1e8),
            torch.zeros_like(c_s),
        )
        skew = (masses * z_norm.pow(3)).sum(dim=-1).clamp(-10.0, 10.0)

        # Exact log-sum-exp normalized exponential Spectral Risk Measure over positive-mass atoms
        # (no torch.sort in autograd graph; exact sum_k W_k == 1.0 even at gamma = 6000!)
        with torch.no_grad():
            sort_idx = torch.argsort(safe_atoms.detach(), dim=-1, stable=True)
        a_s = torch.gather(safe_atoms, -1, sort_idx)
        m_s = torch.gather(masses, -1, sort_idx)
        pos_m = m_s > 0.0
        cum_hi = torch.cumsum(m_s, dim=-1)
        cum_lo = cum_hi - m_s
        u_gm = gamma * m_s
        # Exact log(1 - exp(-u)) without cancellation or underflow for all u > 0
        ln2 = math.log(2.0)
        small_u = pos_m & (u_gm <= ln2)
        large_u = pos_m & (u_gm > ln2)
        u_small = torch.where(small_u, u_gm, torch.ones_like(u_gm))
        u_large = torch.where(large_u, u_gm, torch.ones_like(u_gm))
        log_1m_exp = torch.where(
            small_u,
            torch.log((-torch.expm1(-u_small)).clamp(min=1e-300)),
            torch.where(large_u, torch.log1p(-torch.exp(-u_large)), torch.zeros_like(u_gm)),
        )
        log_w_raw = -gamma * cum_lo + log_1m_exp
        w_spec = _safe_masked_softmax_fp64(log_w_raw, pos_m, dim=-1)
        srm = (w_spec * (-a_s)).sum(dim=-1)

        iqr = q64[..., 12] - q64[..., 6]  # Q75 - Q25
        tail_spread = q64[..., 18] - q64[..., 0]  # Q99 - Q01

        # Wasserstein-DRO uncertainty-shrunk Fractional Kelly in positive-wealth domain!
        eps_k = 1e-4
        tau_k = 1e-3
        r_dro = 0.25
        mag = torch.hypot(mu, torch.full_like(mu, eps_k))
        shrunk = _cpu_tail_free_unary(torch.tanh, mu / 1e-2) * _overflow_safe_softplus_tau_fp64(
            mag - r_dro * iqr, tau_k
        )
        srm_pos = _overflow_safe_softplus_tau_fp64(srm, tau_k)
        # Overflow-free, untaken-branch-free Fractional Kelly in positive-wealth domain (P0-B6-9):
        # 1) Select ONE active f_cap BEFORE dividing (zero untaken f_raw/f_cap_neg^2 DivBackward0!)
        # 2) Factor denom = (m_tot * 2^e_tot) * denom_unit with denom_unit in [0.5, 1.0) via
        #    detached power-of-2 splits (ZERO 1/denom^2 overflow even at clamp=700, p_ruin=1e-300!)
        # 3) Mask saturated |f_raw / f_cap| > 2^10 directly to sign(shrunk) * f_cap (exact tanh=±1)!
        d_sc = torch.maximum(torch.maximum(c_sc_1d, srm_pos.detach()), torch.ones_like(c_sc_1d))
        var_term_s = var_s * (c_sc_1d / d_sc).pow(2)
        srm_term_s = 0.5 * (srm_pos / d_sc).pow(2)
        base_term_s = ((p_ruin + 1e-4 + 1e-6) / d_sc) / d_sc
        denom_s = var_term_s + srm_term_s + base_term_s

        # Positive-wealth domain over ALL positive-mass atoms: 1 + f * x_k > 0 for every k!
        x_min_supp = torch.where(pos_mass, safe_atoms, torch.full_like(atoms, math.inf)).amin(
            dim=-1
        )
        x_max_supp = torch.where(pos_mass, safe_atoms, torch.full_like(atoms, -math.inf)).amax(
            dim=-1
        )
        downside_loss = torch.clamp(-x_min_supp, min=1e-6)
        upside_gain = torch.clamp(x_max_supp, min=1e-6)
        f_cap_pos = (1.0 - 1e-6) / downside_loss
        f_cap_neg = (1.0 - 1e-6) / upside_gain
        f_cap = torch.where(shrunk.detach() >= 0.0, f_cap_pos, f_cap_neg)

        with torch.no_grad():
            m_dsc, e_dsc_raw = torch.frexp(d_sc)
            e_dsc = e_dsc_raw.to(dtype=torch.int64)
            _, e_sd_raw = torch.frexp(denom_s.detach().clamp(min=2.0**-1074))
            e_sd = e_sd_raw.to(dtype=torch.int64)
            e_sd_a = -(e_sd // 2)
            e_sd_b = -(e_sd - e_sd // 2)
            p_sd_a = torch.ldexp(torch.ones_like(denom_s), e_sd_a.to(dtype=torch.int32))
            p_sd_b = torch.ldexp(torch.ones_like(denom_s), e_sd_b.to(dtype=torch.int32))

            _, e_fc_raw = torch.frexp(f_cap.detach().clamp(min=2.0**-1074))
            e_fc = e_fc_raw.to(dtype=torch.int64)
            e_fc_a = -(e_fc // 2)
            e_fc_b = -(e_fc - e_fc // 2)
            p_fc_a = torch.ldexp(torch.ones_like(f_cap), e_fc_a.to(dtype=torch.int32))
            p_fc_b = torch.ldexp(torch.ones_like(f_cap), e_fc_b.to(dtype=torch.int32))

            # Total denominator exponent: denom * f_cap = m_dsc^2 * denom_unit * f_cap_unit * 2^tot
            tot_shift = 2 * e_dsc + e_sd + e_fc
            sh_abs = shrunk.detach().abs()
            _, e_sh_raw = torch.frexp(torch.where(sh_abs > 0.0, sh_abs, torch.ones_like(sh_abs)))
            e_sh = e_sh_raw.to(dtype=torch.int64)
            is_sat = (sh_abs > 0.0) & ((e_sh - tot_shift) > 10)
            # Split (-tot_shift) into 3 strictly normal power-of-2 multipliers for non-sat rows!
            neg_tot = torch.where(is_sat, torch.zeros_like(tot_shift), -tot_shift)
            s_e1 = (neg_tot // 3).clamp(min=-700, max=700)
            s_rem = neg_tot - s_e1
            s_e2 = (s_rem // 2).clamp(min=-700, max=700)
            s_e3 = (s_rem - s_e2).clamp(min=-700, max=700)
            sc1 = torch.ldexp(torch.ones_like(shrunk), s_e1.to(dtype=torch.int32))
            sc2 = torch.ldexp(torch.ones_like(shrunk), s_e2.to(dtype=torch.int32))
            sc3 = torch.ldexp(torch.ones_like(shrunk), s_e3.to(dtype=torch.int32))
            m_dsc_sq = m_dsc * m_dsc  # in [0.25, 1.0)
            sat_sign = torch.sign(shrunk.detach())

        denom_unit = (denom_s * p_sd_a) * p_sd_b  # strictly in [0.5, 1.0)!
        f_cap_unit = (f_cap * p_fc_a) * p_fc_b  # strictly in [0.5, 1.0)!
        shrunk_unsat = torch.where(is_sat, torch.zeros_like(shrunk), shrunk)
        ratio_unsat = (((shrunk_unsat * sc1) * sc2) * sc3) / (m_dsc_sq * denom_unit * f_cap_unit)
        f_bound = torch.where(
            is_sat,
            sat_sign * f_cap,
            f_cap * _cpu_tail_free_unary(torch.tanh, ratio_unsat.clamp(-40.0, 40.0)),
        )
        kelly = f_bound * confidence

        ruin_logit = torch.log((p_ruin + 1e-6) / (1.0 - p_ruin + 1e-6))
        feats = torch.stack(
            [
                _cpu_tail_free_unary(torch.tanh, kelly),
                _cpu_tail_free_unary(torch.tanh, srm),
                _cpu_tail_free_unary(torch.tanh, mu),
                skew * 0.1,
                _cpu_tail_free_unary(torch.tanh, tail_spread),
                _cpu_tail_free_unary(torch.tanh, ruin_logit * 0.25),
            ],
            dim=-1,
        )
        # Zero out locked entries cleanly
        feats = torch.where(active_mask.unsqueeze(-1), feats, torch.zeros_like(feats))
        srm = torch.where(active_mask, srm, torch.zeros_like(srm))
        kelly = torch.where(active_mask, kelly, torch.zeros_like(kelly))
        return feats, srm, kelly

    def _project_single_partition_weights_fp64(
        self,
        scores_64: Tensor,
        w_prev_64: Tensor,
        lo_box: Tensor,
        hi_box: Tensor,
        part_gross_cap: Tensor,
        tradable: Tensor,
        *,
        eta_eff: Tensor,
        factor_loadings: Tensor | None,
        w_prev_ret64: Tensor | None = None,
    ) -> Tensor:
        """Project one FM-8 partition's scores ``(N_p,)`` into feasible KKT weights."""
        cfg = self.config
        locked_mask = ~tradable
        n_p = int(scores_64.shape[-1])
        if n_p == 0:
            return w_prev_64

        # 1) Explicit locked-holdings box, gross, & neutrality feasibility check in ACTUAL
        #    return dtype with ZERO tolerance (catches FP32 0.3000000119 & FP64 +-5e-14 vs cap=0!)
        cap_val = part_gross_cap.reshape(())
        cap_f = float(cap_val.item())
        w_locked_ref = w_prev_ret64 if w_prev_ret64 is not None else w_prev_64
        if bool(locked_mask.any().item()):
            if bool(
                (locked_mask & ((w_locked_ref < lo_box) | (w_locked_ref > hi_box))).any().item()
            ):
                raise ValueError(
                    "INFEASIBLE_LOCKED_BOX_BOUNDS: locked holding(s) violate declared box "
                    f"[{float(lo_box.min().item()):.6g}, {float(hi_box.max().item()):.6g}] "
                    "in actual return dtype"
                )
            # Exact dyadic Fraction gross check (catches 8*1/8 + +-2^-55 == 1 + 2^-54 > 1, P0-B6-7!)
            locked_abs_list = torch.where(
                locked_mask, w_locked_ref.abs(), torch.zeros_like(w_locked_ref)
            ).tolist()
            locked_gross_q = sum((Fraction(x) for x in locked_abs_list), Fraction(0))
            cap_q = Fraction(cap_f)
            if locked_gross_q > cap_q:
                raise ValueError(
                    f"INFEASIBLE_LOCKED_GROSS_CAP: locked gross {float(locked_gross_q):.17g} "
                    f"(return dtype exact excess {float(locked_gross_q - cap_q):.6g}) "
                    f"exceeds partition gross cap {cap_f:.17g}"
                )
            locked_signed_list = torch.where(
                locked_mask, w_locked_ref, torch.zeros_like(w_locked_ref)
            ).tolist()
            locked_sum_q = sum((Fraction(x) for x in locked_signed_list), Fraction(0))
            rem_cap_q = cap_q - locked_gross_q
            if cfg.dfl_market_neutral and abs(locked_sum_q) > rem_cap_q:
                raise ValueError(
                    f"INFEASIBLE_LOCKED_NEUTRAL_GROSS: required offsetting free sum "
                    f"|{float(abs(locked_sum_q)):.17g}| exceeds remaining gross budget "
                    f"{float(rem_cap_q):.17g}"
                )
        locked_gross = torch.where(locked_mask, w_prev_64.abs(), torch.zeros_like(w_prev_64)).sum()
        rem_cap = (cap_val - locked_gross).clamp(min=0.0)
        locked_sum = torch.where(locked_mask, w_prev_64, torch.zeros_like(w_prev_64)).sum()
        s_req = -locked_sum

        # 2) Factor neutralization STRICTLY on tradable rows only (locked signals NEVER enter!)
        sc = scores_64
        if factor_loadings is not None and bool(tradable.any().item()):
            trad_idx = torch.nonzero(tradable, as_tuple=False).squeeze(-1)
            sc_trad = sc.index_select(0, trad_idx)
            fl_trad = factor_loadings.index_select(0, trad_idx)
            sc_neut = _differentiable_factor_neutralize_fp64(sc_trad, fl_trad)
            sc_out = torch.zeros_like(sc)
            sc = sc_out.scatter(0, trad_idx, sc_neut)
        else:
            sc = torch.where(tradable, sc, torch.zeros_like(sc))

        scale = torch.exp(
            self.decision_log_scale.to(device=sc.device, dtype=torch.float64).clamp(-6.0, 6.0)
        )
        raw_z = sc * (scale / float(cfg.dfl_risk_aversion))

        # 3) C^inf exact convex L1 + 3/2-impact proximal no-trade inertia around w_prev
        z_prox = smooth_prox_l1_impact32_fp64(
            raw_z,
            w_prev_64,
            c_l1=float(cfg.dfl_l1_deadband),
            eta_impact=eta_eff,
            eps_abs=float(cfg.dfl_smooth_eps),
        )

        # 4) Exact translated-coordinate KKT projection (fails closed on infeasible target!)
        target_sum = torch.zeros((), device=sc.device, dtype=torch.float64)
        if cfg.dfl_market_neutral:
            w_t = project_box_neutral_exact_fp64(
                z_prox,
                lo_box,
                hi_box,
                target_sum,
                locked_mask=locked_mask,
                locked_values=w_prev_64,
                allow_infeasible=False,
            )
        else:
            w_t = torch.where(
                tradable,
                torch.clamp(z_prox, min=lo_box, max=hi_box),
                w_prev_64,
            )

        # 5) Differentiable partition gross-L1 cap preserving neutrality & box feasibility
        if float(cap_val.item()) <= 0.0:
            return torch.where(tradable, torch.zeros_like(w_t), w_prev_64)

        if bool(tradable.all().item()):
            gross_smooth = torch.hypot(w_t, torch.full_like(w_t, 1e-12)).sum()
            g_scale = torch.clamp(cap_val / gross_smooth.clamp(min=1e-18), max=1.0)
            return w_t * g_scale

        w_trad = torch.where(tradable, w_t, torch.zeros_like(w_t))
        if cfg.dfl_market_neutral:
            w_pos = w_trad.clamp(min=0.0)
            w_neg = (-w_trad).clamp(min=0.0)
            p_sum = w_pos.sum()
            n_sum = w_neg.sum()
            over = (p_sum + n_sum) > rem_cap
            p_tgt = (0.5 * (rem_cap + s_req)).clamp(min=0.0)
            n_tgt = (0.5 * (rem_cap - s_req)).clamp(min=0.0)
            p_sc = torch.where(
                over, (p_tgt / p_sum.clamp(min=1e-18)).clamp(max=1.0), torch.ones_like(p_sum)
            )
            n_sc = torch.where(
                over, (n_tgt / n_sum.clamp(min=1e-18)).clamp(max=1.0), torch.ones_like(n_sum)
            )
            return torch.where(tradable, w_pos * p_sc - w_neg * n_sc, w_prev_64)

        trad_gross = torch.where(
            tradable, torch.hypot(w_trad, torch.full_like(w_trad, 1e-12)), torch.zeros_like(w_t)
        ).sum()
        t_sc = torch.clamp(rem_cap / trad_gross.clamp(min=1e-18), max=1.0)
        return torch.where(tradable, w_trad * t_sc, w_prev_64)

    @staticmethod
    def _exact_fraction_gross(vals: Sequence[float]) -> Fraction:
        """Exact dyadic rational L1 sum of finite IEEE-754 floats (ZERO rounding error)."""
        return sum((Fraction(abs(float(x))) for x in vals), Fraction(0))

    @staticmethod
    def _certify_single_slice_gross_fp32(
        w_slice: Tensor,
        tr_slice: Tensor,
        cap_val: float,
        *,
        market_neutral: bool,
    ) -> Tensor:
        """Step tradable weights inward toward 0 so exact Fraction gross <= ``cap_val``."""
        w_r = w_slice.clone()
        orig_dtype = w_r.dtype
        n_el = int(w_r.numel())
        if n_el == 0:
            return w_r
        cap_q = Fraction(float(cap_val))
        gross_q = V15IntraFamilyCoupling._exact_fraction_gross(w_r.to(dtype=torch.float64).tolist())
        if gross_q <= cap_q or not bool(tr_slice.any().item()):
            return w_r
        zeros_r = torch.zeros_like(w_r)
        for _ in range(64):
            if gross_q <= cap_q:
                break
            pos_m = tr_slice & (w_r > 0)
            neg_m = tr_slice & (w_r < 0)
            if market_neutral and bool(pos_m.any().item()) and bool(neg_m.any().item()):
                pos_idx = int(
                    torch.where(pos_m, w_r, torch.full_like(w_r, -math.inf)).argmax().item()
                )
                neg_idx = int(
                    torch.where(neg_m, -w_r, torch.full_like(w_r, -math.inf)).argmax().item()
                )
                w_r[pos_idx] = torch.nextafter(w_r[pos_idx], zeros_r[pos_idx])
                w_r[neg_idx] = torch.nextafter(w_r[neg_idx], zeros_r[neg_idx])
            else:
                nz_m = tr_slice & (w_r != 0)
                if not bool(nz_m.any().item()):
                    break
                max_idx = int(
                    torch.where(nz_m, w_r.abs(), torch.full_like(w_r, -1.0)).argmax().item()
                )
                w_r[max_idx] = torch.nextafter(w_r[max_idx], zeros_r[max_idx])
            gross_q = V15IntraFamilyCoupling._exact_fraction_gross(
                w_r.to(dtype=torch.float64).tolist()
            )
        if gross_q > cap_q:
            locked_vals = torch.where(
                ~tr_slice,
                w_r.to(dtype=torch.float64).abs(),
                torch.zeros(n_el, device=w_r.device, dtype=torch.float64),
            ).tolist()
            locked_q = V15IntraFamilyCoupling._exact_fraction_gross(locked_vals)
            rem_q = max(cap_q - locked_q, Fraction(0))
            trad_q = gross_q - locked_q
            if rem_q <= 0:
                w_r = torch.where(tr_slice, zeros_r, w_r)
            elif trad_q > 0:
                shrink = float(rem_q / trad_q) * (1.0 - 1e-6)
                w_r = torch.where(
                    tr_slice, (w_r.to(dtype=torch.float64) * shrink).to(dtype=orig_dtype), w_r
                )
                # Final exact ULP trim if FP32 rounding still leaves a sub-ULP excess
                for _ in range(32):
                    if (
                        V15IntraFamilyCoupling._exact_fraction_gross(
                            w_r.to(dtype=torch.float64).tolist()
                        )
                        <= cap_q
                    ):
                        break
                    nz_m = tr_slice & (w_r != 0)
                    if not bool(nz_m.any().item()):
                        break
                    max_idx = int(
                        torch.where(nz_m, w_r.abs(), torch.full_like(w_r, -1.0)).argmax().item()
                    )
                    w_r[max_idx] = torch.nextafter(w_r[max_idx], zeros_r[max_idx])
        return w_r

    @classmethod
    def _certify_returned_dtype_gross_cap(
        cls,
        w_64: Tensor,
        tradable: Tensor,
        pc_2d: Tensor,
        row_part_caps: list[list[tuple[Tensor, float]]],
        cap_1d: Tensor,
        *,
        orig_dtype: torch.dtype,
        market_neutral: bool,
        lo_box: Tensor | None = None,
        hi_box: Tensor | None = None,
    ) -> Tensor:
        """Certify box bounds AND exact dyadic ``Fraction`` gross cap on the ACTUAL returned tensor.

        Uses ``_CertifiedSTEIdentityFn`` (returning ``w_cert`` directly without ``w_cast - w_cast``
        arithmetic so ``+inf`` casts NEVER become ``NaN`` through ``inf + (finite - inf)``!) and
        re-certifies finiteness, declared box bounds, and exact ``Fraction`` gross AFTER STE
        (``P0-B6-7``)!
        """
        w_cast = w_64.to(dtype=orig_dtype)
        if w_cast.numel() == 0:
            return w_cast

        n_assets = int(w_cast.shape[-1])
        flat_lead = int(cap_1d.shape[0])
        w_2d = w_cast.reshape(flat_lead, n_assets)
        tr_2d = tradable.reshape(flat_lead, n_assets)
        lo_2d = lo_box.reshape(flat_lead, n_assets) if lo_box is not None else None
        hi_2d = hi_box.reshape(flat_lead, n_assets) if hi_box is not None else None
        dtype_max = float(torch.finfo(orig_dtype).max)
        with torch.no_grad():
            w_cert = w_2d.clone()
            # 0) Clamp non-finite tradable cast overflows (e.g. FP64 1e40 -> FP32 +inf) to finite
            #    representable max; fail closed immediately on non-finite locked holdings!
            nonfin = ~torch.isfinite(w_cert)
            if bool((nonfin & (~tr_2d)).any().item()):
                raise ValueError(
                    f"POST_CERT_NONFINITE_LOCKED: locked holding(s) overflow {orig_dtype}"
                )
            if bool((nonfin & tr_2d).any().item()):
                w_64_2d = w_64.detach().reshape(flat_lead, n_assets)
                clamped_tr = torch.clamp(w_64_2d, min=-dtype_max, max=dtype_max).to(
                    dtype=orig_dtype
                )
                w_cert = torch.where(nonfin & tr_2d, clamped_tr, w_cert)

            # 1) Step tradable coordinates strictly inside declared [lo_box, hi_box] in FP64!
            if lo_2d is not None and hi_2d is not None:
                zeros_2d = torch.zeros_like(w_cert)
                for _ in range(8):
                    w_f64 = w_cert.to(dtype=torch.float64)
                    over_hi = tr_2d & (w_f64 > hi_2d)
                    under_lo = tr_2d & (w_f64 < lo_2d)
                    if not (bool(over_hi.any().item()) or bool(under_lo.any().item())):
                        break
                    w_cert = torch.where(
                        over_hi,
                        torch.nextafter(w_cert, zeros_2d),
                        torch.where(under_lo, torch.nextafter(w_cert, zeros_2d), w_cert),
                    )
            for row_i in range(flat_lead):
                # 2) Certify EACH FM-8 partition independently against exact Fraction(cap_p_f)!
                for idx_p, cap_p_f in row_part_caps[row_i]:
                    w_sub_c = cls._certify_single_slice_gross_fp32(
                        w_cert[row_i].index_select(0, idx_p),
                        tr_2d[row_i].index_select(0, idx_p),
                        cap_p_f,
                        market_neutral=market_neutral,
                    )
                    sub_gross_q = cls._exact_fraction_gross(
                        w_sub_c.to(dtype=torch.float64).tolist()
                    )
                    if sub_gross_q > Fraction(cap_p_f):
                        raise ValueError(
                            f"POST_CERT_GROSS_CAP_EXCEEDED: partition returned gross "
                            f"{float(sub_gross_q):.17g} > cap {cap_p_f:.17g}"
                        )
                    w_cert[row_i].index_copy_(0, idx_p, w_sub_c)
                # 3) Final exact Fraction safety check against row portfolio cap
                cap_row = float(cap_1d[row_i].item())
                row_gross_q = cls._exact_fraction_gross(
                    w_cert[row_i].to(dtype=torch.float64).tolist()
                )
                if row_gross_q > Fraction(cap_row):
                    w_cert[row_i] = cls._certify_single_slice_gross_fp32(
                        w_cert[row_i],
                        tr_2d[row_i],
                        cap_row,
                        market_neutral=market_neutral,
                    )
                    row_gross_q = cls._exact_fraction_gross(
                        w_cert[row_i].to(dtype=torch.float64).tolist()
                    )
                    if row_gross_q > Fraction(cap_row):
                        raise ValueError(
                            f"POST_CERT_GROSS_CAP_EXCEEDED: row returned gross "
                            f"{float(row_gross_q):.17g} > cap {cap_row:.17g}"
                        )
            w_cert_full = w_cert.reshape(w_cast.shape)

        # Safe STE identity: returns w_cert_full directly (ZERO inf-inf NaN) with live w_cast grad
        w_out = _CertifiedSTEIdentityFn.apply(w_cast, w_cert_full)
        # Post-STE verification on the ACTUAL returned tensor w_out!
        with torch.no_grad():
            if not bool(torch.isfinite(w_out).all().item()):
                raise ValueError(
                    "POST_CERT_NONFINITE_RETURN: certified portfolio weights contain NaN/Inf"
                )
            w_out_2d = w_out.detach().reshape(flat_lead, n_assets)
            if lo_2d is not None and hi_2d is not None:
                w_f64_end = w_out_2d.to(dtype=torch.float64)
                if bool(((w_f64_end < lo_2d) | (w_f64_end > hi_2d)).any().item()):
                    raise ValueError(
                        "POST_CERT_BOX_EXCEEDED: returned portfolio weights violate declared "
                        "box bounds in actual return dtype"
                    )
            for row_i in range(flat_lead):
                cap_row = float(cap_1d[row_i].item())
                if cls._exact_fraction_gross(w_out_2d[row_i].to(dtype=torch.float64).tolist()) > (
                    Fraction(cap_row)
                ):
                    raise ValueError(
                        f"POST_CERT_GROSS_CAP_EXCEEDED: post-STE row gross exceeds {cap_row:.17g}"
                    )
        return w_out

    @staticmethod
    def _scale_safe_sharpe_fp64(net_ret: Tensor, sharpe_eps: float) -> Tensor:
        """Overflow/underflow-safe exact FP64 Sharpe (constant & anchor-centered varying series)."""
        eps_f = float(sharpe_eps)
        if net_ret.ndim == 0 or int(net_ret.shape[-1]) <= 1:
            val = net_ret.squeeze(-1) if net_ret.ndim >= 1 else net_ret
            return val / eps_f
        return _ScaleSafeSharpeFn.apply(net_ret.to(dtype=torch.float64), eps_f)

    @staticmethod
    def _resolve_horizon_output_index(
        horizon_output: UnifiedHorizonOutput,
        horizon_idx: int | None,
    ) -> int:
        """Resolve the horizon slot index on ``UnifiedHorizonOutput``.

        When ``horizon_idx is None``, auto-resolves canonical executable ``"H_O2O"``
        (``slot 7`` on 12-horizon outputs, ``slot 5`` on 10-horizon outputs) via
        ``horizon_output.horizon_names``, failing closed if ``"H_O2O"`` is absent.
        On 12-horizon outputs (`OPEN-MINOR-P2-A`), maps `HorizonId` via `HORIZON_ID_TO_SLOT12`
        and unambiguous 12H candidates so `HorizonId.H_1MTH` (`name == 'H_1M'`) maps to slot `9`
        (`'H_1MTH'`), NEVER slot `0` (`'H_1M'` = 1-min)!
        """
        n_h = int(horizon_output.quantiles_log.shape[-2])

        if isinstance(horizon_idx, HorizonId):
            raw_names = getattr(horizon_output, "horizon_names", ())
            names = tuple(raw_names) if raw_names is not None else ()
            h_name = horizon_idx.name
            has_ambiguous_h1m = (
                n_h != 12
                and "H_1M" in names
                and "H_1MTH" not in names
                and ("H_30M" in names or "H_1MIN" in names)
            )
            if has_ambiguous_h1m and horizon_idx in (HorizonId.H_1MIN, HorizonId.H_1MTH):
                raise ValueError(
                    "AMBIGUOUS_HORIZON_VOCAB: non-12H horizon_names mixes intraday markers "
                    "('H_30M'/'H_1MIN') with 'H_1M' without 'H_1MTH'; cannot resolve "
                    f"HorizonId.{h_name} in {names!r}"
                )
            is_12_vocab = n_h == 12 or "H_1MTH" in names or "H_1MIN" in names
            cands_12: dict[HorizonId, tuple[str, ...]] = {
                HorizonId.H_1MIN: ("H_1MIN", "H_1M"),
                HorizonId.H_1W: ("H_1W", "H_7D"),
                HorizonId.H_1MTH: ("H_1MTH",),
                HorizonId.H_3MTH: ("H_3MTH",),
            }
            cands_10: dict[HorizonId, tuple[str, ...]] = {
                HorizonId.H_1MIN: ("H_1MIN",),
                HorizonId.H_30M: ("H_30M",),
                HorizonId.H_1W: ("H_1W", "H_7D"),
                HorizonId.H_1MTH: ("H_1MTH", "H_1M"),
                HorizonId.H_3MTH: ("H_3MTH", "H_3M"),
            }
            cands = (
                cands_12.get(horizon_idx, (h_name,))
                if is_12_vocab
                else cands_10.get(horizon_idx, (h_name,))
            )
            idx = -1
            if n_h == 12 and horizon_idx in HORIZON_ID_TO_SLOT12:
                slot12 = int(HORIZON_ID_TO_SLOT12[horizon_idx])
                if 0 <= slot12 < len(names) and names[slot12] in cands:
                    idx = slot12
            if idx < 0:
                for cand in cands:
                    if cand in names:
                        idx = names.index(cand)
                        break
            if idx < 0:
                raise ValueError(
                    f"HorizonId.{h_name} (candidates={cands!r}) not present in "
                    f"horizon_output.horizon_names={names!r}"
                )
            if not (0 <= idx < n_h):
                raise ValueError(
                    f"Resolved HorizonId.{h_name} index {idx} out of quantiles_log horizon range "
                    f"[0, {n_h - 1}]"
                )
            return idx
        if horizon_idx is None:
            raw_names = getattr(horizon_output, "horizon_names", ())
            names = tuple(raw_names) if raw_names is not None else ()
            if "H_O2O" not in names:
                raise ValueError(
                    "horizon_idx=None requires 'H_O2O' in horizon_output.horizon_names, "
                    f"got {names!r}; pass an explicit integer horizon_idx"
                )
            idx = names.index("H_O2O")
            if not (0 <= idx < n_h):
                raise ValueError(
                    f"Resolved 'H_O2O' index {idx} out of quantiles_log horizon range "
                    f"[0, {n_h - 1}]"
                )
            return idx
        if isinstance(horizon_idx, (bool, Enum)) or not isinstance(horizon_idx, int):
            raise TypeError(
                f"horizon_idx must be int or None (or HorizonId), got {type(horizon_idx).__name__}"
            )
        if not (0 <= horizon_idx < n_h):
            raise ValueError(f"horizon_idx={horizon_idx} out of [0, {n_h - 1}]")
        return horizon_idx

    def compute_end_to_end_decision_head(
        self,
        h: Tensor,
        *,
        quantiles_19: Tensor | None = None,
        p_ruin: Tensor | None = None,
        ruin_recovery_factor: Tensor | None = None,
        p_abstain: Tensor | None = None,
        confidence: Tensor | None = None,
        horizon_output: UnifiedHorizonOutput | None = None,
        horizon_idx: int | None = None,
        expm1_log_clamp: float | None = None,
        eps_ruin: float | None = None,
        w_prev: Tensor | None = None,
        adv_ctx: Tensor | None = None,
        killswitch_signal: KillSwitchDecision
        | V15KillSwitchSignal
        | Mapping[str, Any]
        | None = None,
        as_of_ts_ns: int | np.signedinteger | np.ndarray | Tensor | None = None,
        realized_returns: Tensor | None = None,
        factor_loadings: Tensor | None = None,
        tradable_mask: Tensor | None = None,
        market_ids: Tensor | Sequence[int] | int | MarketId | None = None,
        instrument_types: Tensor | Sequence[int] | int | InstrumentType | None = None,
        fm8_partition_id: Tensor | Sequence[int] | np.ndarray | int | None = None,
        partition_gross_budgets: Mapping[int, float] | None = None,
        base_scores: Tensor | None = None,
        enabled: bool | None = None,
        fast_train_mode: bool = False,
        require_finite: bool | None = None,
    ) -> V15DecisionHeadOutput:
        """Compute end-to-end differentiable portfolio weights & FM-8-isolated DFL risk loss."""
        dev = h.device
        orig_dtype = h.dtype
        prefix = tuple(h.shape[:-1])  # (..., N)

        # Disabled bypass FIRST (before unused validation); preserves w_prev & w_prev+trades!
        if not self._hook_active("compute_end_to_end_decision_head", enabled):
            zeros_p = torch.zeros(prefix, device=dev, dtype=orig_dtype)
            pass_scores = base_scores if base_scores is not None else zeros_p
            pass_weights = w_prev if w_prev is not None else zeros_p
            pass_trades = torch.zeros_like(pass_weights)
            return V15DecisionHeadOutput(
                scores=pass_scores,
                weights=pass_weights,
                trades=pass_trades,
                spectral_risk=None,
                kelly_fraction=None,
                effective_gross_cap=torch.tensor(
                    float(self.config.dfl_gross_cap), device=dev, dtype=torch.float64
                ),
                net_returns=None,
                net_sharpe=None,
                smooth_cvar=None,
                mean_turnover=None,
                total_loss=torch.zeros((), device=dev, dtype=torch.float64),
                max_neutrality_residual=0.0,
                max_box_residual=0.0,
                max_gross_residual=0.0,
                enabled=False,
                per_partition_losses={},
            )

        assert_v15_strict_fp32_runtime(h, module=self)
        _assert_ieee_float_tensor(h, "h", require_finite=False)
        if h.ndim < 2 or int(h.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"h must have shape (..., {self.hidden_dim}) with ndim >= 2, got {tuple(h.shape)}"
            )

        if not isinstance(fast_train_mode, bool):
            raise TypeError(f"fast_train_mode must be bool, got {type(fast_train_mode).__name__}")
        if require_finite is not None and not isinstance(require_finite, bool):
            raise TypeError(
                f"require_finite must be bool or None, got {type(require_finite).__name__}"
            )
        cfg = self.config
        is_capturing = _is_cuda_capturing(dev)
        use_fast = fast_train_mode or is_capturing
        eff_fin = (not use_fast) if require_finite is None else require_finite
        # Strict contract check (budgets & residual sync) runs unless explicit zero-sync
        # (`require_finite=False`) or active CUDA Graph capture (`CARBON-C4B-P0-1`).
        strict_zero_sync = is_capturing or (require_finite is False)
        if is_capturing:
            eff_fin = False
        param_dtype = self.decision_score_w_out.weight.dtype
        lead_shape = prefix[:-1]
        n_assets = int(prefix[-1])
        flat_lead = int(math.prod(lead_shape)) if lead_shape else 1
        # Accumulate in FP64; validate base_scores BEFORE reading its dtype (P1-B6-2, P2-B6-13)!
        if base_scores is not None:
            _assert_ieee_float_tensor(base_scores, "base_scores", require_finite=False)
            if tuple(base_scores.shape) != prefix:
                raise ValueError(
                    f"base_scores shape {tuple(base_scores.shape)} != h prefix {prefix}"
                )
        score_out_dtype = base_scores.dtype if base_scores is not None else orig_dtype

        # 0a) Validate EVERY supplied decision clock FIRST under ONE explicit clock-axis rule!
        if as_of_ts_ns is not None:
            ts_check = _validate_signed_ts_tensor_or_scalar(
                as_of_ts_ns,
                "as_of_ts_ns",
                data_mode=self.data_mode,
                device=dev,
                require_sync_check=eff_fin,
            )
            if h.numel() > 0 and ts_check.numel() == 0:
                raise ValueError(
                    "EMPTY_CALLER_CLOCK: non-empty as_of_ts_ns required for non-empty batch"
                )
            if ts_check.ndim > 0 and ts_check.numel() > 0:
                _broadcast_clock_tensor(ts_check, prefix=prefix, name="as_of_ts_ns")

        # 0b) Require explicit canonical legal FM-8 partition identity!
        p_codes = _resolve_canonical_fm8_partitions(
            prefix=prefix,
            device=dev,
            market_ids=market_ids,
            instrument_types=instrument_types,
            fm8_partition_id=fm8_partition_id,
            require_explicit=True,
            require_sync_check=eff_fin,
        )
        if p_codes is None:
            raise RuntimeError("FM-8 partition resolution unexpectedly returned None")

        # 0c) Handle empty leading batch (e.g. (0, 2, D)) or 0-asset batch cleanly AFTER validating
        #     ALL optional tensor dtypes, shapes, and budget contracts (P2-B6-6, P2-B6-13)!
        if flat_lead == 0 or n_assets == 0:
            if tradable_mask is not None:
                if not isinstance(tradable_mask, Tensor) or tradable_mask.dtype != torch.bool:
                    raise TypeError("tradable_mask must be a torch.bool Tensor")
                if tuple(tradable_mask.shape) != prefix:
                    raise ValueError(
                        f"tradable_mask shape {tuple(tradable_mask.shape)} != prefix {prefix}"
                    )
            if w_prev is not None:
                _assert_ieee_float_tensor(w_prev, "w_prev")
                if tuple(w_prev.shape) != prefix:
                    raise ValueError(f"w_prev shape {tuple(w_prev.shape)} != h prefix {prefix}")
            if realized_returns is not None:
                _assert_ieee_float_tensor(
                    realized_returns, "realized_returns", require_finite=False
                )
                if tuple(realized_returns.shape) != prefix:
                    raise ValueError(
                        f"realized_returns shape {tuple(realized_returns.shape)} != "
                        f"h prefix {prefix}"
                    )
            if factor_loadings is not None:
                _assert_ieee_float_tensor(factor_loadings, "factor_loadings", require_finite=False)
                if factor_loadings.ndim < 1 or tuple(factor_loadings.shape[:-1]) != prefix:
                    raise ValueError(
                        f"factor_loadings prefix {tuple(factor_loadings.shape[:-1])} != "
                        f"prefix {prefix}"
                    )
            if adv_ctx is not None:
                self._align_optional_stream_fp64(
                    adv_ctx,
                    name="adv_ctx",
                    prefix_shape=prefix,
                    expected_dim=cfg.adv_ctx_dim,
                    device=dev,
                    require_finite=False,
                )
            if expm1_log_clamp is not None:
                _assert_positive_finite_float(expm1_log_clamp, "expm1_log_clamp")
            if eps_ruin is not None:
                er_v = _assert_nonneg_finite_float(eps_ruin, "eps_ruin")
                if er_v > 1.0:
                    raise ValueError(f"eps_ruin must lie in [0, 1], got {er_v}")
            if horizon_output is not None:
                if not isinstance(horizon_output, UnifiedHorizonOutput):
                    raise TypeError(
                        f"horizon_output must be UnifiedHorizonOutput, "
                        f"got {type(horizon_output).__name__}"
                    )
                resolved_h_idx = self._resolve_horizon_output_index(horizon_output, horizon_idx)
                if any(
                    x is not None
                    for x in (
                        quantiles_19,
                        p_ruin,
                        ruin_recovery_factor,
                        p_abstain,
                        confidence,
                        expm1_log_clamp,
                        eps_ruin,
                    )
                ):
                    raise ValueError(
                        "Pass either horizon_output or explicit quantiles_19/p_ruin/"
                        "ruin_recovery_factor/p_abstain/confidence/expm1_log_clamp/"
                        "eps_ruin, not both"
                    )
                q19_chk = horizon_output.quantiles_log[..., resolved_h_idx, :]
                _assert_ieee_float_tensor(q19_chk, "quantiles_19", require_finite=False)
                if tuple(q19_chk.shape) != (*prefix, 19):
                    raise ValueError(
                        f"horizon_output.quantiles_log prefix {tuple(q19_chk.shape[:-1])} != "
                        f"{prefix}"
                    )
            else:
                if quantiles_19 is not None:
                    _assert_ieee_float_tensor(quantiles_19, "quantiles_19", require_finite=False)
                    if tuple(quantiles_19.shape) != (*prefix, 19):
                        raise ValueError(
                            f"quantiles_19 shape {tuple(quantiles_19.shape)} != {(*prefix, 19)}"
                        )
                for p_nm, p_t in (
                    ("p_ruin", p_ruin),
                    ("ruin_recovery_factor", ruin_recovery_factor),
                    ("p_abstain", p_abstain),
                    ("confidence", confidence),
                ):
                    if p_t is not None:
                        _assert_ieee_float_tensor(p_t, p_nm, require_finite=False)
                        if tuple(p_t.shape) != prefix:
                            raise ValueError(f"{p_nm} shape {tuple(p_t.shape)} != prefix {prefix}")
            if partition_gross_budgets is not None:
                if not isinstance(partition_gross_budgets, Mapping):
                    raise TypeError("partition_gross_budgets must be a Mapping[int, float] or None")
                b_q = Fraction(0)
                for k_pid, v_frac in partition_gross_budgets.items():
                    pid_k = _validate_legal_fm8_code_scalar(k_pid, "partition_gross_budgets.key")
                    b_q += Fraction(
                        _assert_nonneg_finite_float(v_frac, f"partition_gross_budgets[{pid_k}]")
                    )
                if b_q > Fraction(1):
                    raise ValueError(
                        f"partition_gross_budgets declared sum {float(b_q):.17g} exceeds 1.0"
                    )
            ks_empty = self._coerce_runtime_killswitch(
                killswitch_signal, as_of_ts_ns=as_of_ts_ns, allow_empty_caller_clock=True
            )
            eff_cap_empty = torch.full(
                lead_shape, float(cfg.dfl_gross_cap), device=dev, dtype=torch.float64
            )
            if ks_empty is not None and ks_empty.enabled and not ks_empty.is_timeless_default:
                if isinstance(ks_empty.gross_exposure_cap, Tensor):
                    ks_r = ks_empty.gross_exposure_cap.to(device=dev, dtype=torch.float64)
                    if ks_r.ndim == 0:
                        eff_cap_empty = torch.minimum(eff_cap_empty, ks_r.expand(lead_shape))
                    elif tuple(ks_r.shape) == lead_shape:
                        eff_cap_empty = torch.minimum(eff_cap_empty, ks_r)
                else:
                    eff_cap_empty = torch.minimum(
                        eff_cap_empty,
                        torch.full(
                            lead_shape,
                            float(ks_empty.gross_exposure_cap),
                            device=dev,
                            dtype=torch.float64,
                        ),
                    )
            # Always connect zero loss to a live model parameter (even on detached empty h!)
            zero_diff = (h.to(dtype=torch.float64) * 0.0).sum() + (
                self.decision_score_w_out.weight.to(device=dev, dtype=torch.float64) * 0.0
            ).sum()
            empty_w = torch.empty(prefix, device=dev, dtype=orig_dtype)
            empty_sc = torch.empty(prefix, device=dev, dtype=score_out_dtype)
            # Zero-asset portfolios have exact 0.0 P&L (NEVER uninitialized torch.empty!)
            empty_nr = (
                torch.zeros(lead_shape, device=dev, dtype=torch.float64)
                if realized_returns is not None
                else None
            )
            return V15DecisionHeadOutput(
                scores=empty_sc,
                weights=empty_w,
                trades=torch.empty(prefix, device=dev, dtype=orig_dtype),
                spectral_risk=(
                    torch.empty(prefix, device=dev, dtype=orig_dtype)
                    if (quantiles_19 is not None or horizon_output is not None)
                    else None
                ),
                kelly_fraction=(
                    torch.empty(prefix, device=dev, dtype=orig_dtype)
                    if (quantiles_19 is not None or horizon_output is not None)
                    else None
                ),
                effective_gross_cap=attach_v15_strict_fp32_backward_guard(eff_cap_empty),
                net_returns=(
                    None if empty_nr is None else attach_v15_strict_fp32_backward_guard(empty_nr)
                ),
                net_sharpe=None,
                smooth_cvar=None,
                mean_turnover=None,
                total_loss=attach_v15_strict_fp32_backward_guard(zero_diff),
                max_neutrality_residual=0.0,
                max_box_residual=0.0,
                max_gross_residual=0.0,
                enabled=True,
                per_partition_losses=MappingProxyType({}),
            )

        # 1) Establish masks & w_prev FIRST (before validating/transforming tradable-only payloads!)
        if tradable_mask is None:
            tradable = torch.ones(prefix, device=dev, dtype=torch.bool)
        else:
            if not isinstance(tradable_mask, Tensor) or tradable_mask.dtype != torch.bool:
                raise TypeError("tradable_mask must be a torch.bool Tensor")
            tradable = tradable_mask.to(device=dev)
            if tuple(tradable.shape) != prefix:
                raise ValueError(f"tradable_mask shape {tuple(tradable.shape)} != prefix {prefix}")

        if w_prev is None:
            w_prev_64 = torch.zeros(prefix, device=dev, dtype=torch.float64)
            w_prev_out = torch.zeros(prefix, device=dev, dtype=orig_dtype)
        else:
            _assert_ieee_float_tensor(w_prev, "w_prev", require_finite=eff_fin)
            if tuple(w_prev.shape) != prefix:
                raise ValueError(f"w_prev shape {tuple(w_prev.shape)} != h prefix {prefix}")
            w_prev_64 = w_prev.to(device=dev, dtype=torch.float64)
            w_prev_out = w_prev.to(device=dev, dtype=orig_dtype)

        # Mask hidden state h on locked assets BEFORE finiteness check & RMSNorm!
        trad_h = tradable.unsqueeze(-1).expand_as(h)
        h_safe64 = torch.where(
            trad_h,
            h.to(dtype=torch.float64),
            torch.zeros((*prefix, self.hidden_dim), device=dev, dtype=torch.float64),
        )
        if eff_fin and bool((trad_h & ~torch.isfinite(h_safe64)).any().item()):
            raise ValueError("NON-FINITE active values in h for tradable assets")

        # 2) Extract optional Tier A UnifiedHorizonOutput (propagating atom-conversion metadata!)
        eff_expm1_clamp = (
            10.0
            if expm1_log_clamp is None
            else _assert_positive_finite_float(expm1_log_clamp, "expm1_log_clamp")
        )
        eff_eps_ruin: float | None = (
            None if eps_ruin is None else _assert_nonneg_finite_float(eps_ruin, "eps_ruin")
        )
        if eff_eps_ruin is not None and eff_eps_ruin > 1.0:
            raise ValueError(f"eps_ruin must lie in [0, 1], got {eff_eps_ruin}")
        if horizon_output is not None:
            if not isinstance(horizon_output, UnifiedHorizonOutput):
                raise TypeError(
                    f"horizon_output must be UnifiedHorizonOutput, "
                    f"got {type(horizon_output).__name__}"
                )
            resolved_h_idx = self._resolve_horizon_output_index(horizon_output, horizon_idx)
            if any(
                x is not None
                for x in (
                    quantiles_19,
                    p_ruin,
                    ruin_recovery_factor,
                    p_abstain,
                    confidence,
                    expm1_log_clamp,
                    eps_ruin,
                )
            ):
                raise ValueError(
                    "Pass either horizon_output or explicit quantiles_19/p_ruin/"
                    "ruin_recovery_factor/p_abstain/confidence/expm1_log_clamp/eps_ruin, not both"
                )
            quantiles_19 = horizon_output.quantiles_log[..., resolved_h_idx, :]
            p_ruin = horizon_output.p_ruin[..., resolved_h_idx]
            ruin_recovery_factor = horizon_output.ruin_recovery_factor[..., resolved_h_idx]
            p_abstain = horizon_output.p_abstain[..., resolved_h_idx]
            confidence = horizon_output.confidence[..., resolved_h_idx]
            eff_expm1_clamp = _assert_positive_finite_float(
                horizon_output.expm1_log_clamp, "horizon_output.expm1_log_clamp"
            )
            eff_eps_ruin = _assert_nonneg_finite_float(
                horizon_output.eps_ruin, "horizon_output.eps_ruin"
            )
            if eff_eps_ruin > 1.0:
                raise ValueError(f"horizon_output.eps_ruin must lie in [0, 1], got {eff_eps_ruin}")

        # Validate unit-interval probabilities strictly on tradable rows (locked rows masked!)
        def _prep_tradable_unit_prob(val: Tensor | None, nm: str, default_v: float) -> Tensor:
            if val is None:
                return torch.full(prefix, default_v, device=dev, dtype=torch.float64)
            _assert_ieee_float_tensor(val, nm, require_finite=False)
            if tuple(val.shape) != prefix:
                raise ValueError(f"{nm} shape {tuple(val.shape)} != prefix {prefix}")
            v64 = torch.where(
                tradable,
                val.to(device=dev, dtype=torch.float64),
                torch.full(prefix, default_v, device=dev, dtype=torch.float64),
            )
            if eff_fin:
                if bool((tradable & ~torch.isfinite(v64)).any().item()):
                    raise ValueError(f"NON-FINITE active values in {nm}")
                if bool((tradable & ((v64 < 0.0) | (v64 > 1.0))).any().item()):
                    raise ValueError(f"{nm} active values must lie in [0, 1]")
            return v64

        pr_64 = _prep_tradable_unit_prob(p_ruin, "p_ruin", 0.0)
        rec_64 = _prep_tradable_unit_prob(ruin_recovery_factor, "ruin_recovery_factor", 0.0)
        if (
            eff_fin
            and eff_eps_ruin is not None
            and bool((tradable & (rec_64 > (eff_eps_ruin + 1e-7))).any().item())
        ):
            raise ValueError(
                f"RUIN_RECOVERY_EXCEEDS_EPS_RUIN: recovery exceeds eps_ruin={eff_eps_ruin}"
            )
        # Derive ONE effective confidence honoring exact abstention endpoints (P0-B6-9)!
        if p_abstain is not None and confidence is not None:
            pab_64 = _prep_tradable_unit_prob(p_abstain, "p_abstain", 0.0)
            conf_in = _prep_tradable_unit_prob(confidence, "confidence", 1.0)
            endpoint_bad = tradable & (
                ((pab_64 == 1.0) & (conf_in != 0.0))
                | ((pab_64 == 0.0) & (conf_in != 1.0))
                | ((conf_in == 0.0) & (pab_64 != 1.0))
                | ((conf_in == 1.0) & (pab_64 != 0.0))
            )
            if eff_fin and (
                bool(endpoint_bad.any().item())
                or bool((tradable & ((pab_64 + conf_in - 1.0).abs() > 1e-6)).any().item())
            ):
                raise ValueError(
                    "Conflicting p_abstain & confidence (must satisfy exact endpoints and "
                    "p_abstain + confidence == 1)"
                )
            conf_64 = torch.where(
                pab_64 == 1.0,
                torch.zeros_like(conf_in),
                torch.where(pab_64 == 0.0, torch.ones_like(conf_in), 1.0 - pab_64),
            )
        elif p_abstain is not None:
            pab_64 = _prep_tradable_unit_prob(p_abstain, "p_abstain", 0.0)
            conf_64 = torch.where(
                pab_64 == 1.0,
                torch.zeros_like(pab_64),
                torch.where(pab_64 == 0.0, torch.ones_like(pab_64), 1.0 - pab_64),
            )
        elif confidence is not None:
            conf_64 = _prep_tradable_unit_prob(confidence, "confidence", 1.0)
        else:
            conf_64 = torch.ones(prefix, device=dev, dtype=torch.float64)

        # 3) Caller base_scores + confidence-gated Single-Zero hidden->score residual!
        if base_scores is not None:
            _assert_ieee_float_tensor(base_scores, "base_scores", require_finite=False)
            if tuple(base_scores.shape) != prefix:
                raise ValueError(
                    f"base_scores shape {tuple(base_scores.shape)} != h prefix {prefix}"
                )
            scores_64 = torch.where(
                tradable,
                base_scores.to(device=dev, dtype=torch.float64),
                torch.zeros(prefix, device=dev, dtype=torch.float64),
            )
            if eff_fin and bool((tradable & ~torch.isfinite(scores_64)).any().item()):
                raise ValueError("NON-FINITE active values in base_scores")
        else:
            scores_64 = torch.zeros(prefix, device=dev, dtype=torch.float64)

        h_norm = fp64_safe_rmsnorm(h_safe64, self.decision_h_norm_w, require_finite=eff_fin).to(
            dtype=param_dtype
        )
        h_hid = _cpu_tail_free_unary(F.silu, _cpu_tail_free_linear(self.decision_score_mlp, h_norm))
        h_score_delta = (
            _cpu_tail_free_linear(self.decision_score_w_out, h_hid)
            .squeeze(-1)
            .to(dtype=torch.float64)
            * conf_64
        )
        scores_64 = scores_64 + torch.where(
            tradable, h_score_delta, torch.zeros_like(h_score_delta)
        )

        # 4) Confidence-gated Single-Zero 20-atom Coherent Spectral-Kelly refinement
        srm_out: Tensor | None = None
        kelly_out: Tensor | None = None
        if quantiles_19 is not None:
            if tuple(quantiles_19.shape[:-1]) != prefix:
                raise ValueError(
                    f"quantiles_19 prefix {tuple(quantiles_19.shape[:-1])} != h prefix {prefix}"
                )
            q_feats_64, srm_64, kelly_64 = self._compute_20atom_spectral_kelly_features_fp64(
                quantiles_19,
                p_ruin=pr_64,
                ruin_recovery_factor=rec_64,
                confidence=conf_64,
                active_mask=tradable,
                expm1_log_clamp=eff_expm1_clamp,
                require_finite=eff_fin,
            )
            q_hid = _cpu_tail_free_unary(
                F.silu,
                _cpu_tail_free_linear(self.decision_q19_mlp, q_feats_64.to(dtype=param_dtype)),
            )
            q_delta = (
                _cpu_tail_free_linear(self.decision_q19_w_out, q_hid)
                .squeeze(-1)
                .to(dtype=torch.float64)
                * conf_64
            )
            scores_64 = scores_64 + torch.where(tradable, q_delta, torch.zeros_like(q_delta))
            srm_out = srm_64.to(dtype=orig_dtype)
            kelly_out = kelly_64.to(dtype=orig_dtype)

        # 5) Confidence-gated Single-Zero capacity/ADV modulation (masked on locked rows FIRST!)
        eta_eff = torch.full(prefix, float(cfg.dfl_impact_eta), device=dev, dtype=torch.float64)
        if adv_ctx is not None:
            adv_64_raw = self._align_optional_stream_fp64(
                adv_ctx,
                name="adv_ctx",
                prefix_shape=prefix,
                expected_dim=cfg.adv_ctx_dim,
                device=dev,
                require_finite=False,
            )
            trad_adv = tradable.unsqueeze(-1).expand_as(adv_64_raw)
            adv_safe64 = torch.where(trad_adv, adv_64_raw, torch.zeros_like(adv_64_raw))
            if eff_fin and bool((trad_adv & ~torch.isfinite(adv_safe64)).any().item()):
                raise ValueError("NON-FINITE active values in adv_ctx for tradable assets")
            adv_norm = fp64_safe_rmsnorm(
                adv_safe64, self.decision_adv_norm_w, require_finite=eff_fin
            ).to(dtype=param_dtype)
            adv_hid = _cpu_tail_free_unary(
                F.silu, _cpu_tail_free_linear(self.decision_adv_mlp, adv_norm)
            )
            adv_delta = (
                _cpu_tail_free_linear(self.decision_adv_w_out, adv_hid)
                .squeeze(-1)
                .to(dtype=torch.float64)
                * conf_64
            )
            adv_delta = torch.where(tradable, adv_delta, torch.zeros_like(adv_delta))
            eta_eff = eta_eff * torch.exp(adv_delta.clamp(-2.0, 2.0))
            scores_64 = scores_64 + 0.1 * adv_delta

        # 6) KillSwitch causal clock validation + strict leading-axis gross cap alignment!
        ks_sig = self._coerce_runtime_killswitch(
            killswitch_signal, as_of_ts_ns=as_of_ts_ns, expected_prefix=prefix
        )
        base_cap = torch.full(lead_shape, float(cfg.dfl_gross_cap), device=dev, dtype=torch.float64)
        # Skip gross-cap clamp for timeless_identity() so leveraged dfl_gross_cap > 1 is preserved!
        if ks_sig is not None and ks_sig.enabled and not ks_sig.is_timeless_default:
            if isinstance(ks_sig.gross_exposure_cap, Tensor):
                ks_raw = ks_sig.gross_exposure_cap.to(device=dev, dtype=torch.float64)
                if ks_raw.ndim == 0:
                    ks_aligned = ks_raw.expand(lead_shape)
                elif tuple(ks_raw.shape) == lead_shape:
                    ks_aligned = ks_raw
                elif lead_shape and tuple(ks_raw.shape) == (*lead_shape, 1):
                    ks_aligned = ks_raw.squeeze(-1)
                elif not lead_shape and tuple(ks_raw.shape) == (1,):
                    ks_aligned = ks_raw.squeeze(0)
                else:
                    raise ValueError(
                        f"killswitch.gross_exposure_cap shape {tuple(ks_raw.shape)} incompatible "
                        f"with portfolio leading axes {lead_shape}"
                    )
            else:
                ks_aligned = torch.full(
                    lead_shape, float(ks_sig.gross_exposure_cap), device=dev, dtype=torch.float64
                )
            eff_gross_cap = torch.minimum(base_cap, ks_aligned)
        else:
            eff_gross_cap = base_cap

        # Validate optional factor_loadings strictly on tradable rows!
        if factor_loadings is not None:
            _assert_ieee_float_tensor(factor_loadings, "factor_loadings", require_finite=False)
            if tuple(factor_loadings.shape[:-1]) != prefix:
                raise ValueError(
                    f"factor_loadings prefix {tuple(factor_loadings.shape[:-1])} != prefix {prefix}"
                )
            fl_raw64 = factor_loadings.to(device=dev, dtype=torch.float64)
            trad_fl = tradable.unsqueeze(-1).expand_as(fl_raw64)
            fl_64: Tensor | None = torch.where(trad_fl, fl_raw64, torch.zeros_like(fl_raw64))
            if eff_fin and bool((trad_fl & ~torch.isfinite(fl_64)).any().item()):
                raise ValueError("NON-FINITE active values in factor_loadings for tradable assets")
        else:
            fl_64 = None

        # Validate static partition_gross_budgets (kwarg overrides config declared universe!)
        raw_budgets = (
            partition_gross_budgets
            if partition_gross_budgets is not None
            else cfg.partition_gross_budgets
        )
        parsed_budgets: dict[int, float] | None = None
        if raw_budgets is not None:
            if not isinstance(raw_budgets, Mapping):
                raise TypeError("partition_gross_budgets must be a Mapping[int, float] or None")
            parsed_budgets = {}
            for k_pid, v_frac in raw_budgets.items():
                pid_k = _validate_legal_fm8_code_scalar(k_pid, "partition_gross_budgets.key")
                frac_v = _assert_nonneg_finite_float(v_frac, f"partition_gross_budgets[{pid_k}]")
                parsed_budgets[pid_k] = frac_v
            budget_sum_q = sum((Fraction(v) for v in parsed_budgets.values()), Fraction(0))
            if budget_sum_q > Fraction(1):
                raise ValueError(
                    f"partition_gross_budgets declared sum {float(budget_sum_q):.17g} "
                    "(exact Fraction > 1) exceeds 1.0"
                )

        lo_val = -float(cfg.dfl_max_weight) if cfg.dfl_market_neutral else 0.0
        lo_box = torch.full(prefix, lo_val, device=dev, dtype=torch.float64)
        hi_box = torch.full(prefix, float(cfg.dfl_max_weight), device=dev, dtype=torch.float64)

        # 7) FM-8 Partitioned KKT Projection with Declared-Universe Budgets & Live Cap Grad!
        sc_2d = scores_64.reshape(flat_lead, n_assets)
        wp_2d = w_prev_64.reshape(flat_lead, n_assets)
        wp_ret_2d = w_prev_out.to(dtype=torch.float64).reshape(flat_lead, n_assets)
        lo_2d = lo_box.reshape(flat_lead, n_assets)
        hi_2d = hi_box.reshape(flat_lead, n_assets)
        tr_2d = tradable.reshape(flat_lead, n_assets)
        et_2d = eta_eff.reshape(flat_lead, n_assets)
        pc_2d = p_codes.reshape(flat_lead, n_assets)
        cap_1d = eff_gross_cap.reshape(flat_lead)
        fl_3d = fl_64.reshape(flat_lead, n_assets, -1) if fl_64 is not None else None

        if use_fast and fl_3d is None:
            # Zero-sync vectorized batched FP64 FM-8 KKT path (`#2475` Item #1 S1):
            # drops 5,900+ host syncs on B=64x3 mkts down to 0 syncs (require_finite=False)
            # while preserving fail-closed budget & locked-gross invariants (`CARBON-C4B-P0-1`).
            if (
                parsed_budgets is None
                and not strict_zero_sync
                and flat_lead > 0
                and n_assets > 0
                and bool((pc_2d != pc_2d[:, :1]).any().item())
            ):
                active_codes = sorted({int(v) for v in torch.unique(pc_2d).tolist()})
                raise ValueError(
                    "PARTITION_GROSS_BUDGETS_REQUIRED: multi-partition portfolio rows "
                    f"(active={active_codes}) require explicit partition_gross_budgets"
                )
            decl_pids = (
                tuple(sorted(parsed_budgets.keys()))
                if parsed_budgets is not None
                else tuple(sorted(LEGAL_FM8_PARTITION_IDS))
            )
            n_parts = len(decl_pids)
            if n_parts == 0:
                if not strict_zero_sync and flat_lead > 0 and n_assets > 0:
                    active_codes = sorted({int(v) for v in torch.unique(pc_2d).tolist()})
                    raise ValueError(
                        f"partition_gross_budgets missing active FM-8 partition(s) {active_codes}"
                    )
                w_64 = torch.zeros(prefix, device=dev, dtype=torch.float64)
                w_out = w_64.to(dtype=orig_dtype)
                max_neut_res = float("nan") if strict_zero_sync else 0.0
                max_box_res = float("nan") if strict_zero_sync else 0.0
                max_gross_res = float("nan") if strict_zero_sync else 0.0
            else:
                scale_d = torch.exp(
                    self.decision_log_scale.to(device=dev, dtype=torch.float64).clamp(-6.0, 6.0)
                )
                raw_z_2d = torch.where(tr_2d, sc_2d, 0.0) * (scale_d / float(cfg.dfl_risk_aversion))
                z_prox_2d = smooth_prox_l1_impact32_fp64(
                    raw_z_2d,
                    wp_2d,
                    c_l1=float(cfg.dfl_l1_deadband),
                    eta_impact=et_2d,
                    eps_abs=float(cfg.dfl_smooth_eps),
                    require_finite=False,
                    zero_sync=True,
                )
                pid_t = _get_cached_fm8_pid_tensor(decl_pids, dev)
                in_part = pc_2d.unsqueeze(1) == pid_t  # (B, P, N)
                if (
                    parsed_budgets is not None
                    and not strict_zero_sync
                    and flat_lead > 0
                    and n_assets > 0
                    and bool((~in_part.any(dim=1)).any().item())
                ):
                    present = {int(v) for v in torch.unique(pc_2d).tolist()}
                    missing_p = sorted(present - set(parsed_budgets.keys()))
                    raise ValueError(
                        f"partition_gross_budgets missing active FM-8 partition(s) {missing_p}"
                    )
                if parsed_budgets is not None:
                    shares_t = _get_cached_fm8_shares_tensor(
                        tuple(float(parsed_budgets[p]) for p in decl_pids), dev
                    )
                else:
                    # Equal zero-sync share across active row partitions so sum(|w|) <= gross_cap
                    # ALWAYS holds (1.0 when single-partition; 1/P_active under CUDA capture).
                    n_act_row = (
                        in_part.any(dim=-1, keepdim=True)
                        .sum(dim=1, keepdim=True)
                        .to(dtype=torch.float64)
                        .clamp_min(1.0)
                    )
                    shares_t = 1.0 / n_act_row
                tr_p = in_part & tr_2d.unsqueeze(1)
                locked_real_p = in_part & (~tr_2d.unsqueeze(1))
                locked_mask_p = ~tr_p
                wp_p = torch.where(locked_real_p, wp_2d.unsqueeze(1), 0.0)
                lo_p = lo_2d.unsqueeze(1).expand(flat_lead, n_parts, n_assets)
                hi_p = hi_2d.unsqueeze(1).expand(flat_lead, n_parts, n_assets)
                zp_p = torch.where(tr_p, z_prox_2d.unsqueeze(1), 0.0)
                if cfg.dfl_market_neutral:
                    w_t_p = _BatchedBoxNeutralZeroSyncFn.apply(
                        zp_p, lo_p, hi_p, locked_mask_p, wp_p
                    )
                else:
                    w_t_p = torch.where(tr_p, torch.clamp(zp_p, min=lo_p, max=hi_p), wp_p)

                cap_p = cap_1d.view(flat_lead, 1, 1) * shares_t
                cap_pos = cap_p > 0.0
                locked_gross_p = wp_p.abs().sum(dim=-1, keepdim=True)
                rem_cap_p = (cap_p - locked_gross_p).clamp(min=0.0)
                s_req_p = -wp_p.sum(dim=-1, keepdim=True)
                has_locked_p = locked_real_p.any(dim=-1, keepdim=True)
                w_trad_p = torch.where(tr_p, w_t_p, 0.0)

                gross_smooth_p = torch.where(
                    in_part, torch.hypot(w_t_p, torch.full_like(w_t_p, 1e-12)), 0.0
                ).sum(dim=-1, keepdim=True)
                g_scale_all = (cap_p / gross_smooth_p.clamp(min=1e-18)).clamp(max=1.0)
                w_all_trad = w_t_p * g_scale_all

                if cfg.dfl_market_neutral:
                    w_pos = w_trad_p.clamp(min=0.0)
                    w_neg = (-w_trad_p).clamp(min=0.0)
                    p_sum = w_pos.sum(dim=-1, keepdim=True)
                    n_sum = w_neg.sum(dim=-1, keepdim=True)
                    over = (p_sum + n_sum) > rem_cap_p
                    # Clamp targets strictly inside [0, rem_cap_p] with p_tgt + n_tgt <= rem_cap_p
                    # so infeasible locked `w_prev > cap_p` holds tradable rows flat (`P1-4`)!
                    p_tgt = torch.minimum((0.5 * (rem_cap_p + s_req_p)).clamp(min=0.0), rem_cap_p)
                    n_tgt = torch.minimum((0.5 * (rem_cap_p - s_req_p)).clamp(min=0.0), rem_cap_p)
                    tgt_sum = p_tgt + n_tgt
                    tgt_sc = torch.where(
                        tgt_sum > rem_cap_p,
                        rem_cap_p / tgt_sum.clamp(min=1e-18),
                        torch.ones_like(tgt_sum),
                    )
                    p_tgt = p_tgt * tgt_sc
                    n_tgt = n_tgt * tgt_sc
                    p_sc = torch.where(over, (p_tgt / p_sum.clamp(min=1e-18)).clamp(max=1.0), 1.0)
                    n_sc = torch.where(over, (n_tgt / n_sum.clamp(min=1e-18)).clamp(max=1.0), 1.0)
                    w_part_locked = torch.where(tr_p, w_pos * p_sc - w_neg * n_sc, wp_p)
                else:
                    trad_gross = torch.where(
                        tr_p, torch.hypot(w_trad_p, torch.full_like(w_trad_p, 1e-12)), 0.0
                    ).sum(dim=-1, keepdim=True)
                    t_sc = (rem_cap_p / trad_gross.clamp(min=1e-18)).clamp(max=1.0)
                    w_part_locked = torch.where(tr_p, w_trad_p * t_sc, wp_p)

                w_scaled_p = torch.where(has_locked_p, w_part_locked, w_all_trad)
                w_final_p = torch.where(cap_pos, w_scaled_p, wp_p)
                w_64 = torch.where(in_part, w_final_p, 0.0).sum(dim=1).reshape(prefix)

                with torch.no_grad():
                    # Exact rational Fraction(cap)-safe zero-sync backoff for BOTH FP32 & FP64:
                    # accounts for Higham FP64 summation slack AND final rounding to `orig_dtype`
                    # on both per-partition `cap_p` and total row `cap_1d` (`C4-P2-AUDIT-P2-3`).
                    eps_dt = float(torch.finfo(orig_dtype).eps)
                    eps64 = float(torch.finfo(torch.float64).eps)
                    sum_slack_p = float(max(8, n_assets * 4 + n_parts * 4)) * eps64
                    trig_p = max(0.5, 1.0 - sum_slack_p)
                    margin_p = max(0.5, 1.0 - 4.0 * eps_dt - sum_slack_p)

                    w_cast = w_64.detach().to(dtype=orig_dtype)
                    w_c3 = w_cast.reshape(flat_lead, 1, n_assets).to(dtype=torch.float64)
                    g_p = torch.where(in_part, w_c3.abs(), 0.0).sum(dim=-1, keepdim=True)
                    over_free = cap_pos & (~has_locked_p) & (g_p > cap_p * trig_p)
                    sc_free = torch.where(
                        over_free,
                        (cap_p * margin_p / g_p.clamp_min(1e-300)).clamp(0.0, 1.0),
                        1.0,
                    )
                    w_pd = w_final_p.detach()
                    trad_g_pd = torch.where(tr_p, w_pd.abs(), 0.0).sum(dim=-1, keepdim=True)
                    trad_g = torch.maximum(
                        torch.where(tr_p, w_c3.abs(), 0.0).sum(dim=-1, keepdim=True),
                        trad_g_pd,
                    )
                    # Gate on `locked_gross_p <= cap_p` (no blind window in `(cap_p*trig_p, cap_p]`)
                    # and deduct full-cap Higham slack (`cap_p * margin_p - locked_gross_p`).
                    over_lk = (
                        cap_pos & has_locked_p & (locked_gross_p <= cap_p) & (g_p > cap_p * trig_p)
                    )
                    rem_safe_p = (cap_p * margin_p - locked_gross_p).clamp(min=0.0)
                    sc_lk = torch.where(
                        over_lk,
                        (rem_safe_p / trad_g.clamp_min(1e-300)).clamp(0.0, 1.0),
                        1.0,
                    )
                    w_adj = torch.where(
                        over_free,
                        w_pd * sc_free,
                        torch.where(over_lk & tr_p, w_pd * sc_lk, w_pd),
                    )
                    w_cast = (
                        torch.where(in_part, w_adj, 0.0)
                        .sum(dim=1)
                        .reshape(prefix)
                        .to(dtype=orig_dtype)
                    )
                    # Total row gross backoff (handles float(1/5) > 1/5 & multi-part budget sums)
                    w_r2 = w_cast.reshape(flat_lead, n_assets).to(dtype=torch.float64)
                    g_row = w_r2.abs().sum(dim=-1, keepdim=True)
                    cap_row_2d = cap_1d.view(flat_lead, 1)
                    has_lk_row = (~tr_2d).any(dim=-1, keepdim=True)
                    lk_g_row = torch.where(~tr_2d, wp_2d.abs(), 0.0).sum(dim=-1, keepdim=True)
                    tr_g_row = torch.where(tr_2d, w_r2.abs(), 0.0).sum(dim=-1, keepdim=True)
                    over_r_free = (cap_row_2d > 0.0) & (~has_lk_row) & (g_row > cap_row_2d * trig_p)
                    over_r_lk = (
                        (cap_row_2d > 0.0)
                        & has_lk_row
                        & (lk_g_row <= cap_row_2d)
                        & (g_row > cap_row_2d * trig_p)
                    )
                    sc_r_free = torch.where(
                        over_r_free,
                        (cap_row_2d * margin_p / g_row.clamp_min(1e-300)).clamp(0.0, 1.0),
                        1.0,
                    )
                    rem_safe_row = (cap_row_2d * margin_p - lk_g_row).clamp(min=0.0)
                    sc_r_lk = torch.where(
                        over_r_lk,
                        (rem_safe_row / tr_g_row.clamp_min(1e-300)).clamp(0.0, 1.0),
                        1.0,
                    )
                    w_r_adj = torch.where(
                        over_r_free,
                        w_r2 * sc_r_free,
                        torch.where(over_r_lk & tr_2d, w_r2 * sc_r_lk, w_r2),
                    )
                    w_cast = w_r_adj.reshape(prefix).to(dtype=orig_dtype)
                w_out = _CertifiedSTEIdentityFn.apply(w_64.to(dtype=orig_dtype), w_cast)
                if strict_zero_sync:
                    max_neut_res = float("nan")
                    max_box_res = float("nan")
                    max_gross_res = float("nan")
                else:
                    with torch.no_grad():
                        wf3 = w_cast.reshape(flat_lead, 1, n_assets).to(dtype=torch.float64)
                        has_any_p = in_part.any(dim=-1)
                        nr_t = (
                            torch.where(
                                has_any_p,
                                torch.where(in_part, wf3, 0.0).sum(dim=-1).abs(),
                                0.0,
                            ).amax()
                            if cfg.dfl_market_neutral
                            else torch.zeros((), device=dev, dtype=torch.float64)
                        )
                        wf2 = wf3.squeeze(1)
                        br_t = torch.where(
                            tr_2d,
                            torch.maximum(
                                (lo_2d - wf2).clamp(min=0.0), (wf2 - hi_2d).clamp(min=0.0)
                            ),
                            0.0,
                        ).amax()
                        gr_p = (
                            torch.where(in_part, wf3.abs(), 0.0).sum(dim=-1) - cap_p.squeeze(-1)
                        ).clamp(min=0.0)
                        gr_row = (wf2.abs().sum(dim=-1) - cap_1d).clamp(min=0.0)
                        gr_t = torch.maximum(
                            torch.where(has_any_p, gr_p, 0.0).amax(), gr_row.amax()
                        )
                        nr_f, br_f, gr_f = torch.stack([nr_t, br_t, gr_t]).tolist()
                        max_neut_res = float(nr_f)
                        max_box_res = float(br_f)
                        max_gross_res = float(gr_f)

            trades_out = w_out - w_prev_out
            w_eval_64 = w_out.to(dtype=torch.float64)
            trades_eval_64 = trades_out.to(dtype=torch.float64)
        else:
            # Exact certified path: coalesce pc_2d & cap_1d host reads ONCE before the row loop!
            pc_rows_host: list[list[int]] = pc_2d.tolist()
            cap_rows_host: list[float] = cap_1d.tolist()
            decl_pids_sorted = sorted(parsed_budgets.keys()) if parsed_budgets is not None else []
            decl_caps_cache: dict[float, dict[int, float]] = {}

            w_rows: list[Tensor] = []
            row_part_caps: list[list[tuple[Tensor, float]]] = []
            row_parts_all: list[list[int]] = []
            for row_i in range(flat_lead):
                row_pc_list = pc_rows_host[row_i]
                row_parts = sorted(set(row_pc_list))
                row_parts_all.append(row_parts)
                cap_row = cap_1d[row_i]
                cap_row_f = float(cap_rows_host[row_i])
                if parsed_budgets is not None:
                    missing_p = [p for p in row_parts if p not in parsed_budgets]
                    if missing_p:
                        raise ValueError(
                            f"partition_gross_budgets missing active FM-8 partition(s) {missing_p}"
                        )
                    decl_caps = decl_caps_cache.get(cap_row_f)
                    if decl_caps is None:
                        # Round & certify caps across the ENTIRE declared universe BEFORE selecting
                        # active partitions so unrelated partitions cause 0.0 drift (P0-B6-7)!
                        decl_caps = {p: cap_row_f * parsed_budgets[p] for p in decl_pids_sorted}
                        cap_row_q = Fraction(cap_row_f)
                        while (
                            decl_pids_sorted
                            and sum((Fraction(decl_caps[p]) for p in decl_pids_sorted), Fraction(0))
                            > cap_row_q
                        ):
                            max_p = max(decl_pids_sorted, key=lambda p: (decl_caps[p], p))
                            if decl_caps[max_p] <= 0.0:
                                break
                            decl_caps[max_p] = math.nextafter(decl_caps[max_p], 0.0)
                        decl_caps_cache[cap_row_f] = decl_caps
                    shares = [parsed_budgets[p] for p in row_parts]
                    raw_caps = [decl_caps[p] for p in row_parts]
                elif len(row_parts) == 1:
                    shares = [1.0]
                    raw_caps = [cap_row_f]
                else:
                    raise ValueError(
                        "PARTITION_GROSS_BUDGETS_REQUIRED: multi-partition portfolio rows "
                        f"(active={row_parts}) require explicit static partition_gross_budgets "
                        "(kwarg or config) summing <= 1.0 against the declared universe so an "
                        "unrelated partition never alters local budgets"
                    )
                row_w = torch.zeros(n_assets, device=dev, dtype=torch.float64)
                part_caps_i: list[tuple[Tensor, float]] = []
                for p_idx, p_id in enumerate(row_parts):
                    idx_list = [j for j, c_val in enumerate(row_pc_list) if c_val == p_id]
                    idx = torch.tensor(idx_list, device=dev, dtype=torch.long)
                    cap_p_f = raw_caps[p_idx]
                    share_f = float(shares[p_idx])
                    # Preserve LIVE cap_row gradient; detach ONLY rounding shave (P1-B6-17)!
                    cap_p_live = cap_row * share_f
                    cap_p = cap_p_live + (cap_p_f - (cap_row_f * share_f))
                    part_caps_i.append((idx, cap_p_f))
                    fl_sub = fl_3d[row_i].index_select(0, idx) if fl_3d is not None else None
                    w_sub = self._project_single_partition_weights_fp64(
                        sc_2d[row_i].index_select(0, idx),
                        wp_2d[row_i].index_select(0, idx),
                        lo_2d[row_i].index_select(0, idx),
                        hi_2d[row_i].index_select(0, idx),
                        cap_p,
                        tr_2d[row_i].index_select(0, idx),
                        eta_eff=et_2d[row_i].index_select(0, idx),
                        factor_loadings=fl_sub,
                        w_prev_ret64=wp_ret_2d[row_i].index_select(0, idx),
                    )
                    row_w = row_w.scatter(0, idx, w_sub)
                w_rows.append(row_w)
                row_part_caps.append(part_caps_i)
            w_64 = torch.stack(w_rows, dim=0).reshape(prefix)

            # 8) Certify box & gross cap on RETURNED dtype (FP32/FP64 nextafter) + diagnostics!
            w_out = self._certify_returned_dtype_gross_cap(
                w_64,
                tradable,
                pc_2d,
                row_part_caps,
                cap_1d,
                orig_dtype=orig_dtype,
                market_neutral=cfg.dfl_market_neutral,
                lo_box=lo_box,
                hi_box=hi_box,
            )
            trades_out = w_out - w_prev_out
            # Evaluate P&L, turnover costs, & risk from CERTIFIED RETURNED holdings promoted to FP64
            # (P1-B6-18: STE keeps full w_64 grads while matching returned weights bit-exact!)
            w_eval_64 = w_out.to(dtype=torch.float64)
            trades_eval_64 = trades_out.to(dtype=torch.float64)

            with torch.no_grad():
                w_ret64 = w_eval_64.detach()
                w_ret_rows_host: list[list[float]] = (
                    w_ret64.reshape(flat_lead, n_assets).tolist() if w_ret64.numel() > 0 else []
                )
                max_neut_res = 0.0
                if cfg.dfl_market_neutral and w_ret_rows_host:
                    for row_i in range(flat_lead):
                        row_pc_list = pc_rows_host[row_i]
                        w_row_l = w_ret_rows_host[row_i]
                        for p_id in row_parts_all[row_i]:
                            nr = abs(
                                math.fsum(
                                    w_row_l[j] for j, cv in enumerate(row_pc_list) if cv == p_id
                                )
                            )
                            max_neut_res = max(max_neut_res, nr)
                # Measure max_box_residual STRICTLY against declared [lo_box, hi_box] (P0-B6-8)!
                box_viol = (w_ret64 - hi_box).clamp(min=0.0) + (lo_box - w_ret64).clamp(min=0.0)
                max_box_res = float(box_viol.max().item()) if w_ret64.numel() > 0 else 0.0
                max_gross_res = 0.0
                if w_ret_rows_host:
                    for row_i in range(flat_lead):
                        rg_q = self._exact_fraction_gross(w_ret_rows_host[row_i])
                        cap_q = Fraction(float(cap_rows_host[row_i]))
                        if rg_q > cap_q:
                            max_gross_res = max(max_gross_res, float(rg_q - cap_q))

        # 9) FM-8 Partitioned Scale-Safe Risk & Decision Loss (Additive Across Partitions!)
        net_ret_out: Tensor | None = None
        net_sharpe_out: Tensor | None = None
        smooth_cvar_out: Tensor | None = None
        mean_turn_out: Tensor | None = None
        total_loss_64 = torch.zeros((), device=dev, dtype=torch.float64)
        per_part_losses: dict[int, Tensor] = {}

        if realized_returns is not None:
            _assert_ieee_float_tensor(realized_returns, "realized_returns", require_finite=False)
            if tuple(realized_returns.shape) != prefix:
                raise ValueError(
                    f"realized_returns shape {tuple(realized_returns.shape)} != h prefix {prefix}"
                )
            # Explicit held-position valuation: tradable or locked held positions MUST be finite;
            # locked flat positions (~tradable & w_prev == 0) are safely masked to 0.0!
            pnl_active = tradable | (w_prev_out.to(dtype=torch.float64) != 0.0)
            r64_raw = realized_returns.to(device=dev, dtype=torch.float64)
            r64_safe = torch.where(pnl_active, r64_raw, torch.zeros_like(r64_raw))
            if eff_fin and bool((pnl_active & ~torch.isfinite(r64_safe)).any().item()):
                raise ValueError("NON-FINITE realized_returns on tradable or held locked position")

            # Cancellation-free & subnormal-safe smooth L1 + 3/2 impact costs via custom
            # autograd.Function (ZERO sqrt(e_m) NaN at dfl_smooth_eps=2^-1074, P1-B6-20)!
            eps = float(cfg.dfl_smooth_eps)
            smooth_abs_u, smooth_pow32_u = _SmoothTurnoverImpactCostsFn.apply(trades_eval_64, eps)
            asset_pnl = w_eval_64 * r64_safe
            asset_cost = (
                float(cfg.dfl_linear_cost_rate) * smooth_abs_u
                + float(cfg.dfl_impact_kappa) * smooth_pow32_u
            )

            # Aggregate diagnostics across portfolio (for reporting) while computing risk/loss
            # STRICTLY per FM-8 partition and combining additively (0.000e+00 cross-partition grad!)
            gross_ret_all = asset_pnl.sum(dim=-1)
            cost_all = asset_cost.sum(dim=-1)
            net_ret_all = gross_ret_all - cost_all

            if use_fast:
                # Fixed-shape zero-sync masked loss & diagnostics (`CARBON-C4B-P0-1`, `P2-1/P2-2`)
                fast_pids = (
                    sorted(parsed_budgets.keys())
                    if parsed_budgets is not None
                    else sorted(LEGAL_FM8_PARTITION_IDS)
                )
                part_sharpes_f: list[Tensor] = []
                part_cvars_f: list[Tensor] = []
                part_turns_f: list[Tensor] = []
                part_act_w: list[Tensor] = []
                active_flags_host: list[bool] | None = None
                if not strict_zero_sync and fast_pids:
                    pid_chk = torch.tensor(fast_pids, device=dev, dtype=torch.int64)
                    active_flags_host = [
                        bool(v)
                        for v in (p_codes.reshape(-1, 1) == pid_chk.view(1, -1)).any(dim=0).tolist()
                    ]
                for p_idx_i, p_id in enumerate(fast_pids):
                    if active_flags_host is not None and not active_flags_host[p_idx_i]:
                        continue
                    pmask = p_codes == p_id
                    has_p = pmask.any(dim=-1)  # lead_shape
                    net_p = torch.where(
                        pmask, asset_pnl - asset_cost, torch.zeros_like(asset_pnl)
                    ).sum(dim=-1)
                    turn_p = torch.where(pmask, smooth_abs_u, torch.zeros_like(smooth_abs_u)).sum(
                        dim=-1
                    )
                    if len(lead_shape) == 0:
                        act_p = has_p
                        sh_p = torch.where(
                            act_p,
                            self._scale_safe_sharpe_fp64(net_p, cfg.dfl_sharpe_eps),
                            torch.zeros_like(net_p),
                        )
                        cv_p = torch.where(act_p, -net_p, torch.zeros_like(net_p))
                        tu_p = torch.where(act_p, turn_p, torch.zeros_like(turn_p))
                        loss_p = torch.where(
                            act_p,
                            -float(cfg.dfl_sharpe_weight) * sh_p
                            + float(cfg.dfl_cvar_weight) * cv_p
                            + float(cfg.dfl_turnover_weight) * tu_p,
                            torch.zeros_like(net_p),
                        )
                    elif len(lead_shape) == 1:
                        act_p = has_p.any()
                        sh_p = _masked_scale_safe_sharpe_fp64(
                            net_p.unsqueeze(0), has_p.unsqueeze(0), float(cfg.dfl_sharpe_eps)
                        ).squeeze(0)
                        cv_p = _MaskedEnvelopeSmoothCVaRFn.apply(
                            (-net_p).unsqueeze(0),
                            has_p.unsqueeze(0),
                            float(cfg.dfl_cvar_p_tail),
                            float(cfg.dfl_cvar_tau),
                            80,
                        ).squeeze(0)
                        hf = has_p.to(dtype=torch.float64)
                        tu_p = torch.where(
                            act_p,
                            torch.where(has_p, turn_p, 0.0).sum() / hf.sum().clamp_min(1.0),
                            torch.zeros((), device=dev, dtype=torch.float64),
                        )
                        loss_p = torch.where(
                            act_p,
                            -float(cfg.dfl_sharpe_weight) * sh_p
                            + float(cfg.dfl_cvar_weight) * cv_p
                            + float(cfg.dfl_turnover_weight) * tu_p,
                            torch.zeros((), device=dev, dtype=torch.float64),
                        )
                    else:
                        seq_t = int(lead_shape[-1])
                        n_batch = int(math.prod(lead_shape[:-1]))
                        net_bt = net_p.reshape(n_batch, seq_t)
                        turn_bt = turn_p.reshape(n_batch, seq_t)
                        has_bt = has_p.reshape(n_batch, seq_t)
                        b_has = has_bt.any(dim=-1)
                        act_p = b_has.any()
                        b_hf = b_has.to(dtype=torch.float64)
                        b_cnt = b_hf.sum().clamp_min(1.0)
                        sb = _masked_scale_safe_sharpe_fp64(
                            net_bt, has_bt, float(cfg.dfl_sharpe_eps)
                        )
                        cb = _MaskedEnvelopeSmoothCVaRFn.apply(
                            -net_bt,
                            has_bt,
                            float(cfg.dfl_cvar_p_tail),
                            float(cfg.dfl_cvar_tau),
                            80,
                        )
                        t_hf = has_bt.to(dtype=torch.float64)
                        mt = torch.where(
                            b_has,
                            torch.where(has_bt, turn_bt, 0.0).sum(dim=-1)
                            / t_hf.sum(dim=-1).clamp_min(1.0),
                            0.0,
                        )
                        lb = torch.where(
                            b_has,
                            -float(cfg.dfl_sharpe_weight) * sb
                            + float(cfg.dfl_cvar_weight) * cb
                            + float(cfg.dfl_turnover_weight) * mt,
                            0.0,
                        )
                        sh_p = torch.where(b_has, sb, 0.0).sum() / b_cnt
                        cv_p = torch.where(b_has, cb, 0.0).sum() / b_cnt
                        tu_p = torch.where(b_has, mt, 0.0).sum() / b_cnt
                        loss_p = lb.sum() / b_cnt

                    per_part_losses[p_id] = loss_p
                    total_loss_64 = total_loss_64 + loss_p
                    aw = act_p.to(dtype=torch.float64)
                    part_act_w.append(aw)
                    part_sharpes_f.append(sh_p * aw)
                    part_cvars_f.append(cv_p * aw)
                    part_turns_f.append(tu_p * aw)

                net_ret_out = net_ret_all
                if part_sharpes_f:
                    w_tot = torch.stack(part_act_w).sum().clamp_min(1.0)
                    net_sharpe_out = torch.stack(part_sharpes_f).sum() / w_tot
                    smooth_cvar_out = torch.stack(part_cvars_f).sum() / w_tot
                    mean_turn_out = torch.stack(part_turns_f).sum() / w_tot
            else:
                unique_parts = sorted({p for rp in row_parts_all for p in rp})
                part_sharpes: list[Tensor] = []
                part_cvars: list[Tensor] = []
                part_turns: list[Tensor] = []

                for p_id in unique_parts:
                    pmask = p_codes == p_id
                    has_p = pmask.any(dim=-1)  # lead_shape
                    net_p = torch.where(
                        pmask, asset_pnl - asset_cost, torch.zeros_like(asset_pnl)
                    ).sum(dim=-1)
                    turn_p = torch.where(pmask, smooth_abs_u, torch.zeros_like(smooth_abs_u)).sum(
                        dim=-1
                    )
                    if len(lead_shape) == 0:
                        sh_p = self._scale_safe_sharpe_fp64(net_p, cfg.dfl_sharpe_eps)
                        cv_p = -net_p
                        tu_p = turn_p
                        loss_p = (
                            -float(cfg.dfl_sharpe_weight) * sh_p
                            + float(cfg.dfl_cvar_weight) * cv_p
                            + float(cfg.dfl_turnover_weight) * tu_p
                        )
                    elif len(lead_shape) == 1:
                        net_act = net_p[has_p]
                        turn_act = turn_p[has_p]
                        if net_act.numel() == 0:
                            continue
                        sh_p = self._scale_safe_sharpe_fp64(net_act, cfg.dfl_sharpe_eps)
                        cv_p = (
                            envelope_smooth_cvar_fp64(
                                -net_act, p_tail=cfg.dfl_cvar_p_tail, tau=cfg.dfl_cvar_tau
                            )
                            if int(net_act.shape[-1]) >= 2
                            else -net_act.squeeze(-1)
                        )
                        tu_p = turn_act.mean()
                        loss_p = (
                            -float(cfg.dfl_sharpe_weight) * sh_p
                            + float(cfg.dfl_cvar_weight) * cv_p
                            + float(cfg.dfl_turnover_weight) * tu_p
                        )
                    else:
                        # Batched sequences (*batch, T): evaluate per batch row on active sessions
                        seq_t = int(lead_shape[-1])
                        n_batch = int(math.prod(lead_shape[:-1]))
                        net_bt = net_p.reshape(n_batch, seq_t)
                        turn_bt = turn_p.reshape(n_batch, seq_t)
                        has_bt = has_p.reshape(n_batch, seq_t)
                        b_losses: list[Tensor] = []
                        b_sh: list[Tensor] = []
                        b_cv: list[Tensor] = []
                        b_tu: list[Tensor] = []
                        for b_i in range(n_batch):
                            hb = has_bt[b_i]
                            if not bool(hb.any().item()):
                                continue
                            nb = net_bt[b_i][hb]
                            tb = turn_bt[b_i][hb]
                            sb = self._scale_safe_sharpe_fp64(nb, cfg.dfl_sharpe_eps)
                            cb = (
                                envelope_smooth_cvar_fp64(
                                    -nb, p_tail=cfg.dfl_cvar_p_tail, tau=cfg.dfl_cvar_tau
                                )
                                if int(nb.shape[-1]) >= 2
                                else -nb.squeeze(-1)
                            )
                            mt = tb.mean()
                            b_sh.append(sb)
                            b_cv.append(cb)
                            b_tu.append(mt)
                            b_losses.append(
                                -float(cfg.dfl_sharpe_weight) * sb
                                + float(cfg.dfl_cvar_weight) * cb
                                + float(cfg.dfl_turnover_weight) * mt
                            )
                        if not b_losses:
                            continue
                        sh_p = torch.stack(b_sh).mean()
                        cv_p = torch.stack(b_cv).mean()
                        tu_p = torch.stack(b_tu).mean()
                        loss_p = torch.stack(b_losses).mean()

                    per_part_losses[p_id] = loss_p
                    total_loss_64 = total_loss_64 + loss_p
                    part_sharpes.append(sh_p)
                    part_cvars.append(cv_p)
                    part_turns.append(tu_p)

                net_ret_out = net_ret_all
                if part_sharpes:
                    net_sharpe_out = (
                        part_sharpes[0]
                        if len(part_sharpes) == 1
                        else torch.stack(part_sharpes).mean()
                    )
                    smooth_cvar_out = (
                        part_cvars[0] if len(part_cvars) == 1 else torch.stack(part_cvars).mean()
                    )
                    mean_turn_out = (
                        part_turns[0] if len(part_turns) == 1 else torch.stack(part_turns).mean()
                    )

        guarded_part_losses = {
            k: attach_v15_strict_fp32_backward_guard(v) for k, v in per_part_losses.items()
        }
        return V15DecisionHeadOutput(
            scores=attach_v15_strict_fp32_backward_guard(scores_64.to(dtype=score_out_dtype)),
            weights=attach_v15_strict_fp32_backward_guard(w_out),
            trades=attach_v15_strict_fp32_backward_guard(trades_out),
            spectral_risk=(
                None if srm_out is None else attach_v15_strict_fp32_backward_guard(srm_out)
            ),
            kelly_fraction=(
                None if kelly_out is None else attach_v15_strict_fp32_backward_guard(kelly_out)
            ),
            effective_gross_cap=attach_v15_strict_fp32_backward_guard(eff_gross_cap),
            net_returns=(
                None if net_ret_out is None else attach_v15_strict_fp32_backward_guard(net_ret_out)
            ),
            net_sharpe=(
                None
                if net_sharpe_out is None
                else attach_v15_strict_fp32_backward_guard(net_sharpe_out)
            ),
            smooth_cvar=(
                None
                if smooth_cvar_out is None
                else attach_v15_strict_fp32_backward_guard(smooth_cvar_out)
            ),
            mean_turnover=(
                None
                if mean_turn_out is None
                else attach_v15_strict_fp32_backward_guard(mean_turn_out)
            ),
            total_loss=attach_v15_strict_fp32_backward_guard(total_loss_64),
            max_neutrality_residual=max_neut_res,
            max_box_residual=max_box_res,
            max_gross_residual=max_gross_res,
            enabled=True,
            per_partition_losses=MappingProxyType(guarded_part_losses),
        )

    def forward(
        self,
        h: Tensor,
        *,
        context: V15CouplingContext | None = None,
        enabled: bool | None = None,
        skip_moe: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Run composed intra-block coupling pipeline honoring master, context, & family policy."""
        ctx_en = context.enabled if context is not None else None
        eff_en = (
            bool(self.enabled)
            and (True if ctx_en is None else bool(ctx_en))
            and (True if enabled is None else bool(enabled))
        )
        if not eff_en:
            return h, {"enabled": False, "family_id": self.family_id}

        trunk_on = self._hook_active("apply_trunk_fusion", enabled=eff_en, context_enabled=ctx_en)
        jepa_on = self._hook_active(
            "apply_jepa_physics_conditioning", enabled=eff_en, context_enabled=ctx_en
        )
        moe_on = (not bool(skip_moe)) and self._hook_active(
            "apply_moe_regime_coupling", enabled=eff_en, context_enabled=ctx_en
        )
        gn_on = self._hook_active(
            "apply_graph_narrative_attention_coupling", enabled=eff_en, context_enabled=ctx_en
        )
        dec_on = self._hook_active(
            "compute_end_to_end_decision_head", enabled=eff_en, context_enabled=ctx_en
        )
        # Immediate zero-overhead pass-through when every composed hook is off (P0-B6-1 [P1])!
        if not (trunk_on or jepa_on or moe_on or gn_on or dec_on):
            return h, {"enabled": False, "family_id": self.family_id}

        assert_v15_strict_fp32_runtime(h, module=self)
        ctx = context if context is not None else V15CouplingContext()
        prefix = tuple(h.shape[:-1])
        dev = h.device
        # Unconditionally validate supplied context clock whenever active forward executes
        # (enforces Mode A < 2024-01-01Z seal on F1.forward() even without MoE/decision, P0-B6-3)!
        if ctx.as_of_ts_ns is not None:
            _validate_caller_clock(
                ctx.as_of_ts_ns,
                data_mode=self.data_mode,
                expected_prefix=prefix if (h.ndim >= 2 and h.numel() > 0) else None,
                allow_empty_caller_clock=(h.numel() == 0),
            )
        # Validate ctx.killswitch_signal Mode A seal & clock whenever supplied in active forward(),
        # even if will_run_decision=False (P2-B6-17)!
        if ctx.killswitch_signal is not None:
            coerce_killswitch_signal(
                ctx.killswitch_signal,
                data_mode=self.data_mode,
                caller_as_of_ts_ns=ctx.as_of_ts_ns,
                require_caller_clock=False,
                expected_prefix=prefix if (h.ndim >= 2 and h.numel() > 0) else None,
                allow_empty_caller_clock=(h.numel() == 0),
            )

        will_run_decision = dec_on and (
            ctx.quantiles_19 is not None
            or ctx.horizon_output is not None
            or ctx.w_prev is not None
            or ctx.realized_returns is not None
            or ctx.adv_ctx is not None
        )
        needs_fm8_resolution = (
            trunk_on
            or moe_on
            or (gn_on and (ctx.graph_messages is not None or ctx.narrative_surprise is not None))
            or will_run_decision
        )

        # Resolve FM-8 partition tensor ONLY when an active consumer uses it!
        resolved_fm8 = (
            _resolve_canonical_fm8_partitions(
                prefix=prefix,
                device=dev,
                market_ids=ctx.market_ids,
                instrument_types=ctx.instrument_types,
                fm8_partition_id=ctx.fm8_partition_id,
                require_explicit=False,
            )
            if needs_fm8_resolution
            else None
        )

        out_h = (
            self.apply_trunk_fusion(
                h,
                e_law=ctx.e_law,
                utc_ctx=ctx.utc_ctx,
                gbdt_leaf_emb=ctx.gbdt_leaf_emb,
                fm8_partition_id=resolved_fm8,
                enabled=eff_en,
            )
            if trunk_on
            else h
        )
        out_h = (
            self.apply_jepa_physics_conditioning(
                out_h,
                physics_latent=ctx.physics_latent,
                era_mask=ctx.era_mask,
                enabled=eff_en,
            )
            if jepa_on
            else out_h
        )

        # Honor immutable family policy: F1 NEVER executes MoE; F2..F5 execute MoE when active!
        if moe_on:
            moe_out = self.apply_moe_regime_coupling(
                out_h,
                router_logits=None,
                macro_state=ctx.macro_state,
                fm8_partition_id=resolved_fm8,
                as_of_ts_ns=ctx.as_of_ts_ns,
                enabled=eff_en,
            )
            out_h = moe_out.hidden
            moe_aux = moe_out.total_aux_loss
            moe_probs = moe_out.regime_probs
            moe_ent = moe_out.router_entropy_norm
            moe_ran = True
        else:
            moe_aux = torch.zeros((), dtype=torch.float64, device=dev)
            moe_probs = None
            moe_ent = None
            moe_ran = False

        out_h = (
            self.apply_graph_narrative_attention_coupling(
                out_h,
                graph_messages=ctx.graph_messages,
                narrative_surprise=ctx.narrative_surprise,
                causal_mask=ctx.causal_mask,
                token_valid_mask=ctx.token_valid_mask,
                pair_attention_mask=ctx.pair_attention_mask,
                fm8_partition_id=resolved_fm8,
                enabled=eff_en,
            )
            if gn_on
            else out_h
        )
        diag: dict[str, Any] = {
            "enabled": True,
            "family_id": self.family_id,
            "moe_enabled": moe_ran,
            "moe_aux_loss": moe_aux,
            "moe_regime_probs": moe_probs,
            "moe_entropy_norm": moe_ent,
        }
        if will_run_decision:
            diag["decision"] = self.compute_end_to_end_decision_head(
                out_h,
                quantiles_19=ctx.quantiles_19,
                p_ruin=ctx.p_ruin,
                ruin_recovery_factor=ctx.ruin_recovery_factor,
                p_abstain=ctx.p_abstain,
                confidence=ctx.confidence,
                horizon_output=ctx.horizon_output,
                horizon_idx=ctx.horizon_idx,
                expm1_log_clamp=ctx.expm1_log_clamp,
                eps_ruin=ctx.eps_ruin,
                w_prev=ctx.w_prev,
                adv_ctx=ctx.adv_ctx,
                killswitch_signal=ctx.killswitch_signal,
                as_of_ts_ns=ctx.as_of_ts_ns,
                realized_returns=ctx.realized_returns,
                factor_loadings=ctx.factor_loadings,
                tradable_mask=ctx.tradable_mask,
                fm8_partition_id=resolved_fm8,
                partition_gross_budgets=ctx.partition_gross_budgets,
                enabled=eff_en,
            )
        return attach_v15_strict_fp32_backward_guard(out_h), diag
