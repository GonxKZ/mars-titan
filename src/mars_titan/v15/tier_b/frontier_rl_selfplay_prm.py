"""V15 Tier B Frontier Self-Play, PRM, Counterfactual Credit, PLR/ReST^EM & Minimax Lookahead.

Clean, falsifiable, opt-in Stage-4 (`F5` / `OMNI_5FAM` ONLY) post-training and verifiable-reward
RL engines built strictly over the frozen certified `326x` C++20 `WorldStepperV3SoA` multi-world
engine, frozen `B2` `RegimeShiftKillSwitch` (`KillSwitchDecision`), and frozen `B4`
`MultiAgentMarketEnv` / `SelfPlayLeagueManager` (`MaStepConfigPy`) crowding laws.

Four Frontier Engines Implemented (Zero Stubs, Executable End-to-End):
1. **`VerifiableFinancialPRM` (`PRM-Exec`):** Deterministic upward-`FP64` step-level financial
   process reward model decomposing each trajectory step into 5 un-hackable causal/realized
   signals: (a) implementation shortfall vs causal arrival price (`bps`), (b) `Obizhaeva-Wang`
   resilience-aware transient/permanent impact cost ratio, (c) `KillSwitch` safety margin with
   hard disqualifying cliff on breach, (d) per-`FM-8`-partition factor-neutrality residual
   (`0.000e+00` cross-market bleed), and (e) turnover efficiency + anti-cash-hiding + `CN_A`
   long-only/`T+1` compliance. Includes exact telescoping potential-based reward shaping
   (Ng, Harada & Russell, ICML 1999: `F_t = gamma * Phi(s_{t+1}) - Phi(s_t)`).
2. **`CounterfactualCreditAssigner` (`COMA` / Exact Leave-One-Asset-Out & Shapley-Antithetic):**
   Executes batched counterfactual worlds LIVE inside isolated per-`FM-8`-partition C++20
   `WorldStepperV3SoA` calls (replacing asset `i`'s trajectory with Stage-3 DFL `w_dfl`), yielding
   exact marginal net utility, marginal impact cost (`bps`), marginal `SmoothCVaR`, and step-level
   COMA credit with literal `0.000e+00` cross-market bleed. Supports antithetic paired Shapley
   coalition estimation satisfying exact efficiency (`sum_i phi_i == R(w) - R(w_dfl)`).
3. **`PrioritizedRegretCurriculum` (`PLR / PAIRED`) + `ReSTEMVerifiableDistiller`:**
   - Strictly Mode-A-sealed (`< 2024-01-01T00:00:00Z`) rank-prioritized causal regret + staleness
     curriculum (`P = (1 - rho) * P_S + rho * P_C`, Jiang et al. 2021) with isolated PCG64 RNG.
   - DeepMind `ReST^EM` (Singh et al. 2024) adapted to execution: `E-step` runs `K` candidate
     trajectories inside `WorldStepperV3SoA` and strictly filters to trajectories passing ALL
     verifiable guards (`zero_hack`, `killswitch_ok`, `fm8_ok`, `utility > V_dfl + margin`);
     `M-step` performs advantage-weighted supervised distillation onto pure-`FP32` `F5` policy
     with `Single-Zero W_out=0` and Stage-3 DFL anchor (zero catastrophic forgetting).
4. **`MinimaxCVaRVerifiedLookahead` (`MuZero`-Style Verified Stress Planning + B4 Crowding):**
   Evaluates a compact multi-step beam of execution schedules inside isolated C++20
   `WorldStepperV3SoA` worlds across causal `19Q` stress scenarios (normal, `3x` liquidity crunch,
   `-3sigma` crash, correlation spike) plus optional frozen `B4` `MaStepConfigPy` adversarial
   crowding perturbation (liquidity drain + opposite-flow squeeze), selecting the minimax
   worst-case CVaR-optimal schedule and providing pure-`FP32` / upward-`FP64` distillation loss
   so online inference remains single-pass fast.

Hard Contracts Enforced Fail-Closed:
- Pure IEEE-754 `FP32` `nn.Parameter`s + upward `FP64` reductions (`#1934`): rejects sub-FP32
  dtypes, active `autocast`, `allow_tf32=True`, non-`"highest"` matmul precision, sub-FP32 default
  dtype, AND non-FP32/sub-FP32 `grad_output` inside `backward()` via autograd guard.
- Strictly 5 canonical families `("F1", "F2", "F3", "F4", "F5")` ONLY; Stage-4 RL strictly
  `F5` / `OMNI_5FAM` ONLY (rejects `F6` and `F1..F4` fail-closed).
- `enabled=False => 0.000e+00` bit-identical passthrough / zero delta across every engine.
- Strict causality (`0.000e+00` future drift), `FM-8` isolation (`0.000e+00` cross-market bleed),
  and Mode A (`< 2024-01-01T00:00:00Z`) seal (`SealViolationError`).
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import struct
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.kernels.exact_numerics import neumaier_sum_fp64
from mars_titan.v15.rl_worlds.exact_math_py import (
    FEMTO_SCALE,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    RATE_PPB_SCALE,
    V15_EXEC_CN_T1_LOCKED,
    V15_EXEC_NOT_SHORTABLE,
    AssetStateV3Py,
)
from mars_titan.v15.rl_worlds.rollout_soa_bridge import (
    SoARolloutResult,
    WorldStepperV3SoA,
)
from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig
from mars_titan.v15.tier_b.multiagent_selfplay_env import (
    CausalMaObservation,
    MaStepConfigPy,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    LEGAL_FM8_PARTITION_IDS,
    KillSwitchDecision,
)

# P0-5: Do NOT mutate torch.backends.cudnn.allow_tf32 at module import time; callers invoke
# enforce_strict_ieee_fp32() explicitly at runtime entrypoints.

__all__ = [
    "CANONICAL_FIVE_FAMILIES",
    "FM8_INSTRUMENT_STRIDE",
    "FRONTIER_RL_SCHEMA_VERSION",
    "LEGAL_FM8_CODES",
    "STAGE4_RL_ALLOWED_VARIANTS",
    "AdversarialCrowdingConfig",
    "AdversarialCrowdingReport",
    "CounterfactualCreditAssigner",
    "CounterfactualCreditConfig",
    "CounterfactualCreditResult",
    "FrontierF5ExecutionPolicy",
    "FrontierF5PolicyConfig",
    "FrontierF5PolicyOutput",
    "FrontierRLArm",
    "FrontierRolloutTape",
    "MinimaxCVaRVerifiedLookahead",
    "MinimaxLookaheadConfig",
    "MinimaxLookaheadPlan",
    "PLRCurriculumConfig",
    "PRMConfig",
    "PRMEpisodeBreakdown",
    "PrioritizedRegretCurriculum",
    "ReSTEMConfig",
    "ReSTEMEStepResult",
    "ReSTEMMStepReceipt",
    "ReSTEMVerifiableDistiller",
    "RegimeWindowSpec",
    "StressScenarioSpec",
    "StrictIEEEFP32AutogradGuard",
    "VerifiableFinancialPRM",
    "VerifiedEliteTrajectory",
    "assert_stage4_rl_f5_only",
    "assert_strict_ieee_fp32_runtime",
    "build_causal_19q_stress_scenarios",
    "compute_telescoping_shaping_fp64",
    "default_mode_a_crisis_metadata",
    "default_stress_scenarios",
    "enforce_strict_ieee_fp32",
    "guarded_backward",
    "make_b4_league_policy_fn",
    "smooth_cvar_fp64",
    "smooth_cvar_np_fp64",
    "validate_canonical_family_id",
    "validate_fm8_partition_ids",
    "validate_mode_a_timestamps_i64",
]

CANONICAL_FIVE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FRONTIER_RL_SCHEMA_VERSION: str = "v15.tier_b.frontier_rl_selfplay_prm.1"
FM8_INSTRUMENT_STRIDE: int = 16
LEGAL_FM8_CODES: frozenset[int] = LEGAL_FM8_PARTITION_IDS
STAGE4_RL_ALLOWED_VARIANTS: frozenset[str] = frozenset({"F5_apex_ultimate_sota", "OMNI_5FAM"})

_ALLOWED_NP_FLOAT_DTYPES: frozenset[np.dtype[Any]] = frozenset(
    {np.dtype(np.float32), np.dtype(np.float64)}
)
_SIGNED_TORCH_INT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.int8, torch.int16, torch.int32, torch.int64}
)
_ALLOWED_TRAD_BITS_DTYPES: frozenset[np.dtype[Any]] = frozenset(
    {
        np.dtype(np.uint8),
        np.dtype(np.uint16),
        np.dtype(np.int16),
        np.dtype(np.int32),
        np.dtype(np.int64),
    }
)
_ALLOWED_SESSION_DAY_DTYPES: frozenset[np.dtype[Any]] = frozenset(
    {
        np.dtype(np.uint8),
        np.dtype(np.int8),
        np.dtype(np.int16),
        np.dtype(np.int32),
        np.dtype(np.int64),
    }
)
_ALLOWED_EXEC_REASON_DTYPES: frozenset[np.dtype[Any]] = frozenset(
    {
        np.dtype(np.uint8),
        np.dtype(np.uint16),
        np.dtype(np.uint32),
        np.dtype(np.int32),
        np.dtype(np.int64),
    }
)
_INT32_MIN: int = -(1 << 31)
_INT32_MAX: int = (1 << 31) - 1
_U32_MAX: int = 0xFFFF_FFFF
_U64_MAX: int = (1 << 64) - 1
_MAX_VALID_TS_NS: int = (1 << 62) - 1  # Strict < 2**62 upper bound (CX-FRL-1c; blocks INT64_MAX)
_MAX_SEED_I64: int = INT64_MAX
_MAX_SAFE_I64_F64: float = float(INT64_MAX - 1024)
_HEX_LOWER_CHARS: frozenset[str] = frozenset("0123456789abcdef")
# Process-scoped unforgeable 256-bit HMAC key binding ReST^EM elites to genuine e_step verification.
_ELITE_PROVENANCE_HMAC_KEY: bytes = os.urandom(32)

_EPS_NAV: float = 1e-9
_CAP_TOL: float = 1e-6
_CN_SHORT_TOL: float = 1e-9
_CN_T1_TOL: float = 1e-6
_MAX_I64_SAFE_PX: int = INT64_MAX // 4


class FrontierRLArm(StrEnum):
    """Canonical opt-in Stage-4 (`F5` / `OMNI_5FAM`) frontier rival tournament arms."""

    ZERO_RL_CONTROL = "ZERO_RL_CONTROL"
    PRM_EXEC_SHAPED = "PRM_EXEC_SHAPED"
    COMA_COUNTERFACTUAL_CREDIT = "COMA_COUNTERFACTUAL_CREDIT"
    PLR_REST_EM_DISTILL = "PLR_REST_EM_DISTILL"
    MINIMAX_CVAR_LOOKAHEAD = "MINIMAX_CVAR_LOOKAHEAD"


# ---------------------------------------------------------------------------
# Fail-Closed Validators: #1934 Pure IEEE FP32/FP64, 5-Family, Mode A, FM-8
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
        ival = val
    elif (
        isinstance(val, np.signedinteger)
        and not isinstance(val, (np.timedelta64, np.datetime64, np.bool_))
        and val.dtype.kind == "i"
    ):
        ival = int(val)
    else:
        raise TypeError(f"{name} must be exact integer (signed), got {type(val).__name__}")
    if ival.bit_length() > 2048:
        raise ValueError(
            f"INTEGER_MAGNITUDE_EXCEEDED: {name} exceeds 2048-bit limit ({_safe_int_repr(ival)})"
        )
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {_safe_int_repr(ival)}")
    if max_value is not None and ival > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {_safe_int_repr(ival)}")
    return ival


def _require_finite_float(
    val: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(val, Tensor):
        raise TypeError(
            f"{name} violates V15 #1934 scalar contract: expected real scalar, "
            f"got Tensor(dtype={val.dtype})"
        )
    if type(val) is float:
        fval = val
    elif type(val) is int:
        if val.bit_length() > 1024:
            raise ValueError(f"{name} overflows finite IEEE float64 ({_safe_int_repr(val)})")
        try:
            fval = float(val)
        except OverflowError as exc:
            raise ValueError(
                f"{name} overflows finite IEEE float64 ({_safe_int_repr(val)})"
            ) from exc
    elif (
        isinstance(val, np.signedinteger)
        and not isinstance(val, (np.timedelta64, np.datetime64, np.bool_))
        and val.dtype.kind == "i"
    ):
        fval = float(val)
    elif isinstance(val, np.floating):
        if val.dtype not in _ALLOWED_NP_FLOAT_DTYPES:
            raise TypeError(
                f"{name} violates V15 #1934 strict IEEE FP32/FP64 policy: got {val.dtype}"
            )
        fval = float(val)
    else:
        raise TypeError(f"{name} must be a real scalar, got {type(val).__name__}")
    try:
        fval = float(fval)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows finite IEEE float64") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_value is not None:
        if (strict_min and fval <= min_value) or (not strict_min and fval < min_value):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_value}, got {fval}")
    if max_value is not None:
        if (strict_max and fval >= max_value) or (not strict_max and fval > max_value):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must be {op} {max_value}, got {fval}")
    return 0.0 if fval == 0.0 else fval


def _iter_fp32_precision_backends() -> tuple[tuple[str, Any], ...]:
    """Return all 9 PyTorch backend objects exposing the ``fp32_precision`` knob (PyTorch 2.x)."""
    be = torch.backends
    items: list[tuple[str, Any]] = [("backends", be)]
    mkldnn_be = getattr(be, "mkldnn", None)
    if mkldnn_be is not None:
        items.append(("mkldnn", mkldnn_be))
        for sub in ("matmul", "conv", "rnn"):
            sub_obj = getattr(mkldnn_be, sub, None)
            if sub_obj is not None:
                items.append((f"mkldnn.{sub}", sub_obj))
    cudnn_be = getattr(be, "cudnn", None)
    if cudnn_be is not None:
        items.append(("cudnn", cudnn_be))
        for sub in ("conv", "rnn"):
            sub_obj = getattr(cudnn_be, sub, None)
            if sub_obj is not None:
                items.append((f"cudnn.{sub}", sub_obj))
    cuda_be = getattr(be, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        items.append(("cuda.matmul", matmul_be))
    return tuple(items)


def enforce_strict_ieee_fp32() -> None:
    """Explicitly configure PyTorch runtime for strict IEEE-754 FP32 (#1934)."""
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "V15 #1934 precision violation: cannot enforce IEEE FP32 inside active "
            "mixed-precision context."
        )
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        torch.set_default_dtype(torch.float32)
    # Reset all 9 new-API fp32_precision knobs FIRST via direct assignment (never hasattr!).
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
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None:
        # Only assign mkldnn.allow_tf32 when truthy: non-XPU builds emit UserWarning on write.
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
    """Fail closed on sub-FP32 dtypes, non-float continuous inputs, buffers, autocast, or TF32."""
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "V15 #1934 precision violation: active mixed-precision autocast is forbidden; "
            "pure IEEE FP32 is mandatory."
        )
    if device is not None and device.type not in ("cpu", "cuda"):
        if torch.is_autocast_enabled(device.type):
            raise RuntimeError(
                f"V15 #1934 precision violation: active autocast on device={device.type!r}."
            )
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        raise RuntimeError(
            "V15 #1934 precision violation: default dtype must be IEEE FP32/FP64, "
            f"got {torch.get_default_dtype()}."
        )
    # Inspect all 9 new-API fp32_precision knobs BEFORE legacy getters to avoid raw mixed-API
    # RuntimeErrors and catch mkldnn.{conv,rnn} mutations cleanly!
    knob_vals: dict[str, str] = {}
    for label, obj in _iter_fp32_precision_backends():
        try:
            fp32_prec = obj.fp32_precision
        except AttributeError:
            continue
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation reading {label}.fp32_precision: {exc}"
            ) from exc
        if fp32_prec is not None:
            prec_l = str(fp32_prec).lower()
            knob_vals[label] = prec_l
            if prec_l not in ("ieee", "none"):
                raise RuntimeError(
                    f"V15 #1934 precision violation: {label}.fp32_precision={fp32_prec!r} "
                    "is forbidden."
                )

    cuda_matmul_ieee = knob_vals.get("cuda.matmul") == "ieee"
    try:
        matmul_prec = torch.get_float32_matmul_precision()
    except RuntimeError as exc:
        if not cuda_matmul_ieee:
            raise RuntimeError(
                f"V15 #1934 precision violation: inconsistent float32 matmul precision API ({exc})."
            ) from exc
    else:
        if matmul_prec != "highest":
            raise RuntimeError(
                "V15 #1934 precision violation: float32_matmul_precision must be 'highest', "
                f"got {matmul_prec!r}."
            )

    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        try:
            if getattr(matmul_be, "allow_tf32", False) is True:
                raise RuntimeError(
                    "V15 #1934 precision violation: torch.backends.cuda.matmul.allow_tf32=True "
                    "is forbidden; pure IEEE FP32 is mandatory."
                )
        except RuntimeError as exc:
            if "V15 #1934 precision violation" in str(exc):
                raise
            if not cuda_matmul_ieee:
                raise RuntimeError(
                    "V15 #1934 precision violation reading torch.backends.cuda.matmul.allow_tf32: "
                    f"{exc}"
                ) from exc

    cudnn_be = getattr(torch.backends, "cudnn", None)
    cudnn_all_ieee = (
        knob_vals.get("cudnn") == "ieee"
        and knob_vals.get("cudnn.conv") == "ieee"
        and knob_vals.get("cudnn.rnn") == "ieee"
    )
    if cudnn_be is not None and not cudnn_all_ieee:
        try:
            if getattr(cudnn_be, "allow_tf32", False) is True:
                raise RuntimeError(
                    "V15 #1934 precision violation: torch.backends.cudnn.allow_tf32=True "
                    "is forbidden; pure IEEE FP32 is mandatory."
                )
        except RuntimeError as exc:
            if "V15 #1934 precision violation" in str(exc):
                raise
            raise RuntimeError(
                f"V15 #1934 precision violation reading torch.backends.cudnn.allow_tf32: {exc}"
            ) from exc

    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    mkldnn_all_ieee = (
        knob_vals.get("mkldnn") == "ieee"
        and knob_vals.get("mkldnn.matmul") == "ieee"
        and knob_vals.get("mkldnn.conv") == "ieee"
        and knob_vals.get("mkldnn.rnn") == "ieee"
    )
    if mkldnn_be is not None and not mkldnn_all_ieee:
        try:
            if getattr(mkldnn_be, "allow_tf32", None) is True:
                raise RuntimeError(
                    "V15 #1934 precision violation: torch.backends.mkldnn.allow_tf32=True "
                    "is forbidden; pure IEEE FP32 is mandatory."
                )
        except RuntimeError as exc:
            if "V15 #1934 precision violation" in str(exc):
                raise
            raise RuntimeError(
                f"V15 #1934 precision violation reading torch.backends.mkldnn.allow_tf32: {exc}"
            ) from exc

    allowed_t_dtypes = (torch.float32, torch.float64) if allow_fp64_tensors else (torch.float32,)
    for idx, obj in enumerate(objs):
        if obj is None:
            continue
        if isinstance(obj, Tensor):
            if obj.is_complex():
                raise TypeError(
                    f"V15 #1934 precision violation: complex tensor[{idx}] dtype={obj.dtype}."
                )
            if obj.is_floating_point():
                if obj.dtype not in allowed_t_dtypes:
                    raise TypeError(
                        f"V15 #1934 precision violation: tensor[{idx}] has forbidden dtype "
                        f"{obj.dtype} (allowed={allowed_t_dtypes})."
                    )
                if (
                    require_finite
                    and obj.numel() > 0
                    and not bool(torch.isfinite(obj).all().item())
                ):
                    raise ValueError(f"Non-finite values (NaN/Inf) detected in tensor[{idx}].")
            elif require_float:
                raise TypeError(
                    f"V15 #1934 precision violation: continuous tensor[{idx}] requires IEEE "
                    f"float dtype {allowed_t_dtypes}, got {obj.dtype}."
                )
        elif isinstance(obj, np.ndarray):
            if np.issubdtype(obj.dtype, np.complexfloating):
                raise TypeError(
                    f"V15 #1934 precision violation: complex ndarray[{idx}] dtype={obj.dtype}."
                )
            if np.issubdtype(obj.dtype, np.floating):
                if obj.dtype not in _ALLOWED_NP_FLOAT_DTYPES:
                    raise TypeError(
                        f"V15 #1934 precision violation: ndarray[{idx}] has forbidden dtype "
                        f"{obj.dtype}."
                    )
                if require_finite and obj.size > 0 and not bool(np.isfinite(obj).all()):
                    raise ValueError(f"Non-finite values (NaN/Inf) detected in ndarray[{idx}].")
            elif require_float:
                raise TypeError(
                    f"V15 #1934 precision violation: continuous ndarray[{idx}] requires IEEE "
                    f"float32/float64, got {obj.dtype}."
                )
        elif isinstance(obj, np.floating):
            if obj.dtype not in _ALLOWED_NP_FLOAT_DTYPES:
                raise TypeError(
                    f"V15 #1934 precision violation: scalar[{idx}] has forbidden dtype {obj.dtype}."
                )
            if require_finite and not math.isfinite(float(obj)):
                raise ValueError(f"Non-finite scalar detected at input[{idx}].")
        elif isinstance(obj, (bool, np.bool_, complex, np.complexfloating)):
            raise TypeError(
                f"V15 #1934 precision violation: input[{idx}] has forbidden scalar type "
                f"{type(obj).__name__}."
            )
        elif isinstance(obj, float):
            if require_finite and not math.isfinite(obj):
                raise ValueError(f"Non-finite float scalar detected at input[{idx}].")
        elif require_float and isinstance(obj, (int, np.integer)):
            raise TypeError(
                f"V15 #1934 precision violation: continuous input[{idx}] requires IEEE float, "
                f"got {type(obj).__name__}."
            )

    if module is not None:
        for pname, param in module.named_parameters():
            if not param.is_floating_point() or param.dtype != torch.float32:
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
            if buf.is_complex():
                raise TypeError(
                    f"V15 #1934 precision violation: buffer '{bname}' has forbidden complex "
                    f"dtype {buf.dtype}."
                )
            if buf.is_floating_point():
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
                    raise ValueError(f"Non-finite floating buffer detected in '{bname}'.")


class StrictIEEEFP32AutogradGuard(torch.autograd.Function):
    """Identity autograd barrier enforcing `#1934` IEEE FP32/FP64 policy inside `.backward()`.

    Rejects non-FP32 `grad_output` (when `allow_fp64_grad=False`), sub-FP32 `grad_output`
    (always), non-finite `grad_output`, active `autocast`, `allow_tf32=True`, non-`"highest"`
    matmul precision, sub-FP32 default dtype, and any non-`float32` `nn.Parameter` in `module_ref`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        module_ref: nn.Module | None,
        allow_fp64_grad: bool,
    ) -> Tensor:
        assert_strict_ieee_fp32_runtime(
            x,
            module=module_ref,
            device=x.device,
            allow_fp64_tensors=allow_fp64_grad,
        )
        ctx.module_ref = module_ref
        ctx.allow_fp64_grad = bool(allow_fp64_grad)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None]:
        if not isinstance(grad_out, Tensor):
            raise TypeError(
                f"V15 #1934 backward violation: grad_output must be Tensor, "
                f"got {type(grad_out).__name__}."
            )
        allow_fp64 = bool(ctx.allow_fp64_grad)
        expected = (torch.float32, torch.float64) if allow_fp64 else (torch.float32,)
        if not grad_out.is_floating_point() or grad_out.dtype not in expected:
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
    """Attach `#1934` backward runtime/dtype/parameter guard whenever `tensor.requires_grad`."""
    if tensor.requires_grad:
        out: Tensor = StrictIEEEFP32AutogradGuard.apply(tensor, module, bool(allow_fp64_grad))
        return out
    return tensor


def guarded_backward(
    tensor: Tensor,
    grad_output: Tensor | None = None,
    *,
    module: nn.Module | None = None,
    allow_fp64_grad: bool | None = None,
    retain_graph: bool = False,
) -> None:
    """Validate raw caller `grad_output` BEFORE PyTorch's C++ autograd casts it, then backward."""
    allow64 = (tensor.dtype == torch.float64) if allow_fp64_grad is None else bool(allow_fp64_grad)
    assert_strict_ieee_fp32_runtime(
        tensor,
        module=module,
        device=tensor.device,
        allow_fp64_tensors=allow64,
    )
    if grad_output is not None:
        if not isinstance(grad_output, Tensor):
            raise TypeError(
                f"V15 #1934 backward violation: grad_output must be Tensor, "
                f"got {type(grad_output).__name__}."
            )
        expected = (torch.float32, torch.float64) if allow64 else (torch.float32,)
        if not grad_output.is_floating_point() or grad_output.dtype not in expected:
            raise TypeError(
                "V15 #1934 backward precision violation: raw grad_output dtype="
                f"{grad_output.dtype} is forbidden (allowed={expected})."
            )
        assert_strict_ieee_fp32_runtime(
            grad_output,
            device=grad_output.device,
            allow_fp64_tensors=allow64,
        )
    tensor.backward(gradient=grad_output, retain_graph=retain_graph)


def validate_canonical_family_id(family_id: Any) -> str:
    """Strictly enforce the closed 5-family boundary (`F1..F5` ONLY; zero 6th family)."""
    if type(family_id) is not str:
        raise TypeError(
            f"INVALID_FAMILY_ID: expected exact str in {CANONICAL_FIVE_FAMILIES}, "
            f"got {type(family_id).__name__}"
        )
    if family_id not in CANONICAL_FIVE_FAMILIES:
        raise ValueError(
            f"FORBIDDEN_FAMILY_ID: {family_id!r} rejected fail-closed; strictly 5 canonical "
            f"families {CANONICAL_FIVE_FAMILIES} ONLY (NO 6th family permitted)."
        )
    return family_id


def assert_stage4_rl_f5_only(
    family_id: Any,
    *,
    architecture_variant: str | None = None,
) -> tuple[str, str]:
    """Enforce that Stage-4 RL is strictly restricted to `F5` / `OMNI_5FAM` ONLY."""
    if type(family_id) is not str:
        raise TypeError(
            f"STAGE4_RL_F5_ONLY_VIOLATION: family_id must be exact str ('F5' or 'OMNI_5FAM'), "
            f"got {type(family_id).__name__}"
        )
    if family_id == "OMNI_5FAM":
        canonical_fam = "F5"
        resolved_var = "OMNI_5FAM" if architecture_variant is None else architecture_variant
    elif family_id == "F5":
        canonical_fam = "F5"
        resolved_var = (
            "F5_apex_ultimate_sota" if architecture_variant is None else architecture_variant
        )
    else:
        raise ValueError(
            f"STAGE4_RL_F5_ONLY_VIOLATION: Stage-4 RL is strictly restricted to F5 / OMNI_5FAM; "
            f"rejected family_id={family_id!r} (canonical families={CANONICAL_FIVE_FAMILIES}, "
            "NO F6 permitted)."
        )
    if type(resolved_var) is not str or resolved_var not in STAGE4_RL_ALLOWED_VARIANTS:
        raise ValueError(
            f"STAGE4_RL_F5_ONLY_VIOLATION: architecture_variant={resolved_var!r} must be in "
            f"{sorted(STAGE4_RL_ALLOWED_VARIANTS)}."
        )
    return canonical_fam, resolved_var


def _require_strict_data_mode(data_mode: Any, *, force_mode_a: bool = False) -> DataMode:
    if type(data_mode) is not DataMode:
        raise TypeError(
            f"data_mode must be exact mars_titan.v15.contracts.types.DataMode, "
            f"got {type(data_mode).__name__}"
        )
    if force_mode_a and data_mode != DataMode.MODE_A_PRE2024:
        raise SealViolationError(
            f"Mode A seal violation: expected DataMode.MODE_A_PRE2024 (< 2024-01-01Z), "
            f"got {data_mode!r}"
        )
    return data_mode


def _validate_single_mode_a_ts(
    ts_ns: Any,
    name: str,
    *,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
) -> int:
    iv = _require_strict_int(ts_ns, name, min_value=EARLIEST_VALID_TS_NS, max_value=INT64_MAX)
    if iv == INT64_MIN:
        raise ValueError(f"{name} cannot be INT64_MIN sentinel")
    if data_mode == DataMode.MODE_A_PRE2024 and iv >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"Mode A seal violation: {name}={iv} >= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, "
            "2024-01-01T00:00:00Z)"
        )
    if iv > _MAX_VALID_TS_NS:
        raise ValueError(
            f"TIMESTAMP_OUT_OF_RANGE: {name}={iv} exceeds strict < 2**62 bound ({_MAX_VALID_TS_NS})"
        )
    return iv


def _require_signed_int_ndarray(
    obj: Any,
    name: str,
    *,
    allow_torch: bool = True,
    allow_non_cpu_torch: bool = False,
) -> np.ndarray:
    """Strictly require a signed-integer ndarray/Tensor (rejects bool, uint*, float, complex)."""
    if isinstance(obj, Tensor):
        if not allow_torch:
            raise TypeError(f"{name} must be signed-integer numpy.ndarray, got torch.Tensor")
        if obj.dtype not in _SIGNED_TORCH_INT_DTYPES:
            raise TypeError(
                f"{name} must have strict signed-integer dtype "
                f"(int8/int16/int32/int64), got {obj.dtype}"
            )
        if not allow_non_cpu_torch and obj.device.type != "cpu":
            raise ValueError(f"{name} must be on CPU, got {obj.device}")
        return (
            obj.detach().to(device="cpu").numpy() if allow_non_cpu_torch else obj.detach().numpy()
        )
    if isinstance(obj, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy MaskedArray")
    if isinstance(obj, np.ndarray):
        if type(obj) is not np.ndarray:
            raise TypeError(
                f"{name} must be exact numpy.ndarray (subclasses rejected), "
                f"got {type(obj).__name__}"
            )
        if obj.dtype.kind != "i":
            raise TypeError(
                f"{name} must have strict signed-integer dtype "
                f"(int8/int16/int32/int64), got {obj.dtype}"
            )
        return obj
    kind = "ndarray/Tensor" if allow_torch else "numpy.ndarray"
    raise TypeError(f"{name} must be signed-integer {kind}, got {type(obj).__name__}")


def _validate_float_sequence_leaves(obj: Any, name: str, *, _seen: set[int] | None = None) -> None:
    """Recursively ensure every leaf of a Python sequence is strict finite IEEE float32/float64."""
    if isinstance(obj, (str, bytes, bytearray)):
        raise TypeError(f"V15 #1934 precision violation: {name} cannot be {type(obj).__name__}.")
    if isinstance(obj, np.ma.MaskedArray):
        raise TypeError(f"V15 #1934 precision violation: {name} cannot be numpy MaskedArray.")
    if isinstance(obj, Tensor):
        assert_strict_ieee_fp32_runtime(obj, require_float=True, require_finite=True)
        return
    if isinstance(obj, np.ndarray):
        if type(obj) is not np.ndarray:
            raise TypeError(
                f"V15 #1934 precision violation: {name} rejects ndarray subclass "
                f"{type(obj).__name__}."
            )
        assert_strict_ieee_fp32_runtime(obj, require_float=True, require_finite=True)
        return
    if type(obj) in (list, tuple):
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"CYCLIC_SEQUENCE: {name} contains a cyclic self-reference")
        seen.add(oid)
        try:
            for item in obj:
                _validate_float_sequence_leaves(item, name, _seen=seen)
        finally:
            seen.discard(oid)
        return
    if type(obj) is float:
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float detected in {name}: {obj!r}")
        return
    if isinstance(obj, np.floating):
        if obj.dtype not in _ALLOWED_NP_FLOAT_DTYPES:
            raise TypeError(
                f"V15 #1934 precision violation: {name} contains forbidden dtype {obj.dtype}."
            )
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite float detected in {name}: {obj!r}")
        return
    raise TypeError(
        f"V15 #1934 precision violation: {name} requires strict IEEE float32/float64 elements, "
        f"got {type(obj).__name__}."
    )


def _coerce_strict_ieee_float64_nd(
    obj: Any,
    name: str,
    *,
    allow_sequence: bool = True,
    allow_torch: bool = True,
) -> np.ndarray:
    """Validate `#1934` runtime and strict float-only Tensor/ndarray/sequence, returning FP64."""
    assert_strict_ieee_fp32_runtime()
    if isinstance(obj, Tensor):
        if not allow_torch:
            raise TypeError(f"{name} must be numpy.ndarray (not torch.Tensor)")
        assert_strict_ieee_fp32_runtime(obj, device=obj.device, require_float=True)
        return np.ascontiguousarray(obj.detach().to(device="cpu").numpy(), dtype=np.float64)
    if isinstance(obj, np.ma.MaskedArray):
        raise TypeError(f"V15 #1934 precision violation: {name} cannot be numpy MaskedArray.")
    if isinstance(obj, np.ndarray):
        if type(obj) is not np.ndarray:
            raise TypeError(
                f"V15 #1934 precision violation: {name} rejects ndarray subclass "
                f"{type(obj).__name__}."
            )
        assert_strict_ieee_fp32_runtime(obj, require_float=True)
        return np.ascontiguousarray(obj, dtype=np.float64)
    if allow_sequence and type(obj) in (list, tuple):
        _validate_float_sequence_leaves(obj, name)
        arr = np.asarray(obj, dtype=np.float64)
        if arr.size > 0 and not bool(np.isfinite(arr).all()):
            raise ValueError(f"Non-finite values (NaN/Inf) detected in {name}.")
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise TypeError(
        f"V15 #1934 precision violation: {name} must be IEEE float32/float64 array, "
        f"got {type(obj).__name__}."
    )


def validate_mode_a_timestamps_i64(
    ts: Any,
    name: str,
    *,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
    require_monotonic: bool = True,
    require_strictly_increasing: bool = False,
) -> np.ndarray:
    """Validate 1D signed int64 UTC ns timestamps with fail-closed Mode A seal enforcement."""
    mode = _require_strict_data_mode(data_mode)
    arr = _require_signed_int_ndarray(ts, name, allow_torch=True)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"{name} must be non-empty 1D array, got shape {arr.shape}")
    out = np.ascontiguousarray(arr, dtype=np.int64)
    if bool((out == INT64_MIN).any()) or bool((out < EARLIEST_VALID_TS_NS).any()):
        raise ValueError(f"{name} precedes EARLIEST_VALID_TS_NS ({EARLIEST_VALID_TS_NS})")
    if mode == DataMode.MODE_A_PRE2024 and bool((out >= SEAL_CUTOFF_TS_NS).any()):
        bad = int(out[out >= SEAL_CUTOFF_TS_NS][0])
        raise SealViolationError(
            f"Mode A seal violation in {name}: timestamp {bad} >= "
            f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
        )
    if bool((out > _MAX_VALID_TS_NS).any()):
        bad_hi = int(out[out > _MAX_VALID_TS_NS][0])
        raise ValueError(
            f"TIMESTAMP_OUT_OF_RANGE in {name}: timestamp {bad_hi} exceeds strict < 2**62 "
            f"bound ({_MAX_VALID_TS_NS})"
        )
    if out.size > 1:
        if require_strictly_increasing and bool((out[1:] <= out[:-1]).any()):
            raise ValueError(f"{name} must be strictly increasing")
        if require_monotonic and bool((out[1:] < out[:-1]).any()):
            raise ValueError(f"{name} must be monotonically non-decreasing")
    return out


def validate_fm8_partition_ids(
    fm8_partition_ids: Any,
    *,
    expected_n: int | None = None,
) -> np.ndarray:
    """Validate 1D signed canonical legal `FM-8` partition codes (`market_id * 16 + inst_type`)."""
    arr = _require_signed_int_ndarray(
        fm8_partition_ids, "fm8_partition_ids", allow_torch=True, allow_non_cpu_torch=True
    )
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"fm8_partition_ids must be non-empty 1D array, got shape {arr.shape}")
    if expected_n is not None and int(arr.shape[0]) != int(expected_n):
        raise ValueError(f"fm8_partition_ids length {arr.shape[0]} != expected_n {expected_n}")
    # Check full original integer values BEFORE narrowing to int32 (blocks 2**32 + 17 aliasing!).
    for idx, raw_pid in enumerate(arr.tolist()):
        pid = int(raw_pid)
        if pid < _INT32_MIN or pid > _INT32_MAX or pid not in LEGAL_FM8_CODES:
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_ID at index {idx}: {pid} not in {sorted(LEGAL_FM8_CODES)}"
            )
    return np.ascontiguousarray(arr, dtype=np.int32)


def _fp64_safe_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Overflow-safe per-row upward FP64 RMSNorm (immune to `scale = 1e308` squaring overflow)."""
    x64 = x.to(dtype=torch.float64)
    scale = x64.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    xs = x64 / scale
    eps_scaled = (math.sqrt(eps) / scale).pow(2)
    rms = torch.sqrt(xs.pow(2).mean(dim=-1, keepdim=True) + eps_scaled)
    return (xs / rms) * weight.to(device=x.device, dtype=torch.float64)


def _derive_partition_seed(base_seed: int, partition_id: int, salt: int = 0) -> int:
    """Deterministically hash `(base_seed, partition_id, salt)` so partitions never share RNG."""
    h = hashlib.sha256()
    h.update(int(base_seed).to_bytes(8, "little", signed=True))
    h.update(int(partition_id).to_bytes(4, "little", signed=True))
    h.update(int(salt).to_bytes(8, "little", signed=True))
    return int.from_bytes(h.digest()[:8], "little", signed=False)


def _resolve_ks_cap_scalar(
    max_gross: float,
    *,
    killswitch_gross_cap: float | None = None,
    killswitch_decision: KillSwitchDecision | None = None,
) -> float:
    eff = _require_finite_float(max_gross, "max_gross", min_value=0.0)
    if killswitch_gross_cap is not None:
        ks_c = _require_finite_float(
            killswitch_gross_cap, "killswitch_gross_cap", min_value=0.0, max_value=1.0
        )
        eff = min(eff, ks_c)
    if killswitch_decision is not None:
        if not isinstance(killswitch_decision, KillSwitchDecision):
            raise TypeError(
                f"killswitch_decision must be KillSwitchDecision, "
                f"got {type(killswitch_decision).__name__}"
            )
        ks_d = _require_finite_float(
            killswitch_decision.gross_exposure_cap,
            "killswitch_decision.gross_exposure_cap",
            min_value=0.0,
            max_value=1.0,
        )
        eff = min(eff, ks_d)
    return eff


def _project_weights_fm8_np_fp64(
    weights: np.ndarray,
    fm8_ids: np.ndarray,
    *,
    max_abs_weight: float,
    max_gross: float,
    killswitch_caps: np.ndarray | None = None,
    cn_t1_locked: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly per-`FM-8`-partition FP64 feasibility projection (`0.000e+00` cross-market bleed).

    Supports shapes `(N,)` or `(T, N)` (or `(..., N)`). Enforces box `[-max_abs_weight, +max_abs]`,
    `CN_A` long-only (`>= 0`) and `T+1` sellable lock floor (`>= cn_t1_locked`), and exact
    `math.fsum(|w_p|) <= eff_cap` inside each `FM-8` partition independently.
    """
    w_in = np.asarray(weights, dtype=np.float64)
    orig_shape = w_in.shape
    n_assets = int(fm8_ids.shape[0])
    if w_in.ndim < 1 or int(w_in.shape[-1]) != n_assets:
        raise ValueError(f"weights trailing dim {w_in.shape} != n_assets {n_assets}")
    w2d = np.array(w_in.reshape(-1, n_assets), dtype=np.float64, copy=True)
    n_rows = int(w2d.shape[0])

    if killswitch_caps is not None:
        ks_arr = np.broadcast_to(np.asarray(killswitch_caps, dtype=np.float64), orig_shape[:-1])
        ks_flat = ks_arr.reshape(n_rows)
    else:
        ks_flat = None

    if cn_t1_locked is not None:
        lock_arr = np.broadcast_to(np.asarray(cn_t1_locked, dtype=np.float64), orig_shape)
        lock_flat = lock_arr.reshape(n_rows, n_assets)
    else:
        lock_flat = None

    cn_mask = (fm8_ids // FM8_INSTRUMENT_STRIDE) == int(MarketId.CN_A)
    unique_parts = [int(p) for p in np.unique(fm8_ids)]
    part_indices = {p: np.flatnonzero(fm8_ids == p) for p in unique_parts}

    for r in range(n_rows):
        eff_cap = max_gross if ks_flat is None else min(max_gross, float(ks_flat[r]))
        eff_cap = max(0.0, eff_cap)
        for p in unique_parts:
            idx = part_indices[p]
            row_p = np.clip(w2d[r, idx], -max_abs_weight, max_abs_weight)
            is_cn = bool(cn_mask[idx[0]])
            if is_cn:
                lo_p = np.zeros(idx.size, dtype=np.float64)
                if lock_flat is not None:
                    raw_lo = lock_flat[r, idx]
                    if bool((raw_lo < 0.0).any()):
                        raise ValueError("cn_t1_locked_weights must be >= 0.0")
                    if bool((raw_lo > max_abs_weight + _CN_T1_TOL).any()):
                        raise ValueError(
                            "CN_T1_LOCK_EXCEEDS_MAX_ABS_WEIGHT: locked weight exceeds "
                            f"max_abs_weight={max_abs_weight}"
                        )
                    lo_p = np.clip(raw_lo, 0.0, max_abs_weight)
                row_p = np.maximum(row_p, lo_p)
                gross = float(math.fsum(abs(float(v)) for v in row_p))
                if gross > eff_cap:
                    lock_sum = float(math.fsum(float(v) for v in lo_p))
                    if lock_sum <= eff_cap:
                        excess = row_p - lo_p
                        ex_sum = float(math.fsum(float(v) for v in excess))
                        rem = max(0.0, eff_cap - lock_sum)
                        if ex_sum > 0.0:
                            row_p = lo_p + excess * (rem / ex_sum)
                        else:
                            row_p = lo_p.copy()
                    else:
                        row_p = lo_p * (eff_cap / lock_sum) if (lock_sum > 0.0) else lo_p * 0.0
                    # Guard 1-ULP overshoot after FP64 scaling (exact math.fsum <= eff_cap)
                    g2 = float(math.fsum(abs(float(v)) for v in row_p))
                    if g2 > eff_cap and g2 > 0.0:
                        if eff_cap == 0.0:
                            row_p = np.zeros(idx.size, dtype=np.float64)
                        else:
                            row_p = row_p * math.nextafter(eff_cap / g2, 0.0)
                            while float(math.fsum(abs(float(v)) for v in row_p)) > eff_cap:
                                row_p = np.nextafter(row_p, 0.0)
            else:
                if eff_cap == 0.0:
                    row_p = np.zeros(idx.size, dtype=np.float64)
                else:
                    gross = float(math.fsum(abs(float(v)) for v in row_p))
                    if gross > eff_cap:
                        row_p = row_p * (eff_cap / gross)
                        # Guard 1-ULP overshoot after scaling
                        g2 = float(math.fsum(abs(float(v)) for v in row_p))
                        if g2 > eff_cap and g2 > 0.0:
                            row_p = row_p * math.nextafter(eff_cap / g2, 0.0)
            w2d[r, idx] = row_p

    return w2d.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Exact Upward FP64 Smooth Rockafellar-Uryasev CVaR (Envelope Theorem)
# ---------------------------------------------------------------------------


def _safe_diff_div_tau(a: float, b: float, tau: float, *, bound: float = 2000.0) -> float:
    """Compute `(a - b) / tau` clamped to `[-bound, +bound]` with ZERO IEEE overflow/warnings."""
    if a == b:
        return 0.0
    diff = a - b
    extra_exp = 0
    if math.isinf(diff):
        diff = 0.5 * a - 0.5 * b
        extra_exp = 1
    sgn = 1.0 if diff > 0.0 else -1.0
    md, ed = math.frexp(abs(diff))
    mt, et = math.frexp(tau)
    exp_net = (ed + extra_exp) - et
    if exp_net > 60:
        return sgn * bound
    if exp_net < -1074:
        return 0.0
    q = math.ldexp(md / mt, exp_net)
    if q >= bound:
        return sgn * bound
    return sgn * q


def _safe_sigmoid_f64(z: float) -> float:
    """Exact overflow-free IEEE binary64 logistic sigmoid."""
    if z >= 38.0:
        return 1.0
    if z <= -745.0:
        return 0.0
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _safe_softplus_neg_tail_f64(abs_z: float) -> float:
    """Compute `log(1 + exp(-abs_z))` for `abs_z >= 0` without underflow/overflow warnings."""
    if abs_z >= 745.0:
        return 0.0
    return math.log1p(math.exp(-abs_z))


def _eval_g_at_point_f64(sorted_x: list[float], zeta: float, tau: float) -> float:
    """Evaluate `mean_i sigmoid((x_i - zeta) / tau)` overflow-safely via `math.fsum`."""
    terms = [_safe_sigmoid_f64(_safe_diff_div_tau(xi, zeta, tau, bound=800.0)) for xi in sorted_x]
    return math.fsum(terms) / float(len(sorted_x))


def _solve_smooth_cvar_1d_fp64(
    arr_1d: np.ndarray,
    p_tail: float,
    tau: float,
) -> tuple[float, np.ndarray]:
    """Exact anchor-shifted dimensionless Rockafellar-Uryasev smooth CVaR solver in IEEE FP64.

    Binary-searches the sorted order statistics to bracket `zeta*` within an `O(tau)` interval
    around the unique empirical quantile anchor `c`, solves for the dimensionless offset
    `v* = (zeta* - c) / tau` via safeguarded bisection + Newton, handles exact plateaus
    `r == n * p_tail` analytically when separated by `> 1400 * tau`, and emits exact
    normalized Envelope-Theorem weights summing to `1.0`.
    """
    n = int(arr_1d.size)
    if n < 1:
        raise ValueError("losses must be non-empty")
    xs = [float(v) for v in arr_1d.tolist()]
    if n == 1:
        h_bin = -p_tail * math.log(p_tail) - (1.0 - p_tail) * math.log1p(-p_tail)
        term = tau * (h_bin / p_tail)
        val = xs[0] + term
        if not math.isfinite(val):
            raise ValueError("smooth_cvar overflow: result exceeds finite IEEE FP64")
        return float(val), np.array([1.0], dtype=np.float64)

    order = sorted(range(n), key=xs.__getitem__)
    sx = [xs[i] for i in order]
    n_f = float(n)
    np_prod = n_f * p_tail
    logit_p = math.log(p_tail) - math.log1p(-p_tail)
    tail_pad = abs(logit_p) + 42.0

    g_first = _eval_g_at_point_f64(sx, sx[0], tau)
    g_last = _eval_g_at_point_f64(sx, sx[-1], tau)

    plateau_exact = False
    plateau_k = -1
    if g_first <= p_tail:
        anchor = sx[0]
        v_lo, v_hi = -tail_pad, 0.0
    elif g_last >= p_tail:
        anchor = sx[-1]
        v_lo, v_hi = 0.0, tail_pad
    else:
        lo_idx = 0
        hi_idx = n - 1
        while hi_idx - lo_idx > 1:
            mid_idx = (lo_idx + hi_idx) // 2
            if _eval_g_at_point_f64(sx, sx[mid_idx], tau) >= p_tail:
                lo_idx = mid_idx
            else:
                hi_idx = mid_idx
        r = n - 1 - lo_idx
        gap_z = _safe_diff_div_tau(sx[lo_idx + 1], sx[lo_idx], tau, bound=1e9)
        denom = np_prod - float(r)
        if denom == 0.0:
            if gap_z > 1400.0:
                plateau_exact = True
                plateau_k = lo_idx
                anchor = sx[lo_idx + 1]
                v_lo = v_hi = 0.0
            else:
                anchor = 0.5 * sx[lo_idx] + 0.5 * sx[lo_idx + 1]
                half_g = 0.5 * gap_z
                v_lo, v_hi = -half_g, half_g
        elif denom > 0.0:
            anchor = sx[lo_idx]
            dv = math.log(n_f / denom) + 42.0
            v_lo, v_hi = 0.0, min(gap_z, dv)
        else:
            anchor = sx[lo_idx + 1]
            dv = math.log(n_f / (-denom)) + 42.0
            v_lo, v_hi = -min(gap_z, dv), 0.0

    if plateau_exact:
        r = n - 1 - plateau_k
        tail_vals = sx[plateau_k + 1 :]
        # Overflow-safe mean via halving when direct fsum exceeds float64 max
        try:
            cvar_val = math.fsum(v / float(r) for v in tail_vals)
        except OverflowError as exc:
            raise ValueError("smooth_cvar overflow: result exceeds finite IEEE FP64") from exc
        if not math.isfinite(cvar_val):
            raise ValueError("smooth_cvar overflow: result exceeds finite IEEE FP64")
        weights = np.zeros(n, dtype=np.float64)
        w_val = 1.0 / float(r)
        for pos in range(plateau_k + 1, n):
            weights[order[pos]] = w_val
        return float(cvar_val), weights

    z_bound = max(2000.0, abs(v_lo), abs(v_hi)) + 800.0
    z_vec = [_safe_diff_div_tau(xi, anchor, tau, bound=z_bound) for xi in sx]

    def _g_and_dg(v_cur: float) -> tuple[float, float]:
        s_terms: list[float] = []
        d_terms: list[float] = []
        for zi in z_vec:
            si = _safe_sigmoid_f64(zi - v_cur)
            s_terms.append(si)
            d_terms.append(si * (1.0 - si))
        return math.fsum(s_terms) / n_f, -math.fsum(d_terms) / n_f

    lo_v = v_lo
    hi_v = v_hi
    for _ in range(96):
        mid_v = 0.5 * lo_v + 0.5 * hi_v
        if mid_v == lo_v or mid_v == hi_v:
            break
        gv, dgv = _g_and_dg(mid_v)
        if gv > p_tail:
            lo_v = mid_v
        else:
            hi_v = mid_v
        if dgv < -1e-300:
            cand = mid_v - (gv - p_tail) / dgv
            if lo_v < cand < hi_v:
                gc, _ = _g_and_dg(cand)
                if gc > p_tail:
                    lo_v = cand
                else:
                    hi_v = cand
    v_star = 0.5 * lo_v + 0.5 * hi_v

    # Compute exact Envelope-Theorem weights w_i = sigmoid(z_i - v*) / sum_j sigmoid(z_j - v*)
    sigs = [_safe_sigmoid_f64(zi - v_star) for zi in z_vec]
    sig_sum = math.fsum(sigs)
    weights = np.zeros(n, dtype=np.float64)
    if sig_sum > 0.0 and math.isfinite(sig_sum):
        for pos, si in enumerate(sigs):
            weights[order[pos]] = si / sig_sum
    else:
        # Extreme subnormal fallback: put uniform mass on tied maximums
        max_x = sx[-1]
        max_pos = [pos for pos, xv in enumerate(sx) if xv == max_x]
        wm = 1.0 / float(len(max_pos))
        for pos in max_pos:
            weights[order[pos]] = wm

    # Overflow-safe shifted Rockafellar-Uryasev evaluation:
    # cvar = anchor + tau * v* + (1 / (n * p)) * sum_i [ max(x_i - anchor - tau * v*, 0)
    #                                                    + tau * log1p(exp(-|z_i - v*|)) ]
    # When |x_i - anchor| / tau < z_bound - 10 for all i, factor tau cleanly (exact at tau=1e307!).
    all_dimensionless = all(abs(zi) < z_bound - 10.0 for zi in z_vec)
    if all_dimensionless:
        sp_terms: list[float] = []
        for zi in z_vec:
            u = zi - v_star
            sp_terms.append(max(u, 0.0) + _safe_softplus_neg_tail_f64(abs(u)))
        dim_coeff = v_star + math.fsum(sp_terms) / np_prod
        scaled_offset = tau * dim_coeff
        cvar_val = anchor + scaled_offset
    else:
        # Separate exact linear excess (x_i - anchor) / (n * p) from O(tau) softplus tail
        pos_lin_half: list[float] = []
        tau_coeff_terms: list[float] = [v_star]
        for xi, zi in zip(sx, z_vec, strict=True):
            u = zi - v_star
            if u > 0.0:
                pos_lin_half.append((0.5 * xi - 0.5 * anchor) / np_prod)
                tau_coeff_terms.append(-v_star / np_prod)
            tau_coeff_terms.append(_safe_softplus_neg_tail_f64(abs(u)) / np_prod)
        try:
            lin_half_sum = math.fsum(pos_lin_half)
            tau_part = tau * math.fsum(tau_coeff_terms)
            cvar_val = math.fsum([anchor, lin_half_sum, lin_half_sum, tau_part])
        except OverflowError as exc:
            raise ValueError("smooth_cvar overflow: result exceeds finite IEEE FP64") from exc

    if not math.isfinite(cvar_val):
        raise ValueError("smooth_cvar overflow: result exceeds finite IEEE FP64")
    return float(cvar_val), weights


class _SmoothCVaRFP64Fn(torch.autograd.Function):
    """Differentiable upward-FP64 smooth CVaR with Envelope-Theorem weights + `#1934` guard."""

    @staticmethod
    def forward(ctx: Any, losses: Tensor, p_tail: float, tau: float) -> Tensor:
        assert_strict_ieee_fp32_runtime(losses, device=losses.device, require_float=True)
        orig_dtype = losses.dtype
        dev = losses.device
        shape = tuple(losses.shape)
        last_dim = shape[-1]
        lead_shape = shape[:-1]
        arr_np = losses.detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1, last_dim)
        n_rows = int(arr_np.shape[0])
        vals = np.empty(n_rows, dtype=np.float64)
        w_mat = np.empty((n_rows, last_dim), dtype=np.float64)
        for r in range(n_rows):
            cv, wr = _solve_smooth_cvar_1d_fp64(arr_np[r], p_tail, tau)
            vals[r] = cv
            w_mat[r] = wr
        out = torch.from_numpy(vals.reshape(lead_shape)).to(device=dev, dtype=torch.float64)
        ctx.save_for_backward(torch.from_numpy(w_mat.reshape(shape)).to(device=dev))
        ctx.orig_dtype = orig_dtype
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None]:
        if not isinstance(grad_out, Tensor):
            raise TypeError(
                "V15 #1934 backward precision violation: grad_out in smooth_cvar_fp64 "
                f"must be Tensor, got {type(grad_out).__name__}."
            )
        assert_strict_ieee_fp32_runtime(
            grad_out, device=grad_out.device, allow_fp64_tensors=True, require_float=True
        )
        (weights,) = ctx.saved_tensors
        g64 = grad_out.to(dtype=torch.float64).unsqueeze(-1) * weights
        if g64.numel() > 0 and not bool(torch.isfinite(g64).all().item()):
            raise ValueError("Non-finite gradient detected in smooth_cvar_fp64 backward.")
        out_g = g64.to(dtype=ctx.orig_dtype)
        if out_g.numel() > 0 and not bool(torch.isfinite(out_g).all().item()):
            raise ValueError(
                "V15 #1934 backward overflow: non-finite gradient after FP64->FP32 cast "
                "in smooth_cvar_fp64."
            )
        return out_g, None, None


def smooth_cvar_np_fp64(
    losses: np.ndarray | Sequence[float],
    *,
    p_tail: float = 0.10,
    tau: float = 1e-3,
) -> float:
    """Overflow-free Rockafellar-Uryasev smooth CVaR in exact IEEE FP64 (1D array/sequence)."""
    assert_strict_ieee_fp32_runtime()
    p_f = _require_finite_float(
        p_tail, "p_tail", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True
    )
    tau_f = _require_finite_float(tau, "tau", min_value=0.0, strict_min=True)
    arr = _coerce_strict_ieee_float64_nd(
        losses, "losses", allow_sequence=True, allow_torch=False
    ).ravel()
    if arr.size < 1:
        raise ValueError("losses must be non-empty")
    val, _ = _solve_smooth_cvar_1d_fp64(arr, p_f, tau_f)
    return val


def smooth_cvar_fp64(
    losses: Tensor,
    *,
    p_tail: float = 0.10,
    tau: float = 1e-3,
) -> Tensor:
    """Overflow-free Rockafellar-Uryasev smooth CVaR in upward FP64 with Envelope-Theorem grad."""
    if not isinstance(losses, Tensor):
        raise TypeError(f"losses must be torch.Tensor, got {type(losses).__name__}")
    assert_strict_ieee_fp32_runtime(losses, device=losses.device, require_float=True)
    p_f = _require_finite_float(
        p_tail, "p_tail", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True
    )
    tau_f = _require_finite_float(tau, "tau", min_value=0.0, strict_min=True)
    if losses.ndim < 1 or int(losses.shape[-1]) < 1:
        raise ValueError(f"losses must have ndim >= 1 and last dim >= 1, got {tuple(losses.shape)}")
    out: Tensor = _SmoothCVaRFP64Fn.apply(losses, p_f, tau_f)
    return _guard_autograd_fp32(out, allow_fp64_grad=True)


def _compute_drawdowns_fp64(initial_nav: float, nav_series: np.ndarray) -> np.ndarray:
    """Compute exact causal running fractional drawdown `1 - nav_t / peak_t >= 0` in FP64."""
    t_len = int(nav_series.shape[0])
    dd = np.empty(t_len, dtype=np.float64)
    peak = max(float(initial_nav), _EPS_NAV)
    for t in range(t_len):
        cur = float(nav_series[t])
        if cur > peak:
            peak = cur
        if cur <= 0.0:
            dd[t] = 1.0
        else:
            dd[t] = max(0.0, (peak - cur) / peak)
    return dd


def _compute_initial_nav_usd(
    assets: Sequence[AssetStateV3Py],
    initial_cash_femto: int,
    opening_marks_i64: np.ndarray,
) -> float:
    mtm_femto = 0
    for idx, asset in enumerate(assets):
        if asset.qty_micro != 0:
            px = (
                int(opening_marks_i64[idx])
                if int(opening_marks_i64[idx]) > 0
                else int(asset.last_valid_mark_px_i64)
            )
            mtm_femto += int(asset.qty_micro) * px
    recv_femto = sum(
        int(slot.amount_femto)
        for a in assets
        for slot in a.div_receivables
        if slot.corp_event_id != 0 and slot.settled == 0
    )
    return float(int(initial_cash_femto) + recv_femto + mtm_femto) / float(FEMTO_SCALE)


# ---------------------------------------------------------------------------
# Strictly Validated Mode-A Rollout Tape (Zero-Copy C++20 WorldStepperV3SoA)
# ---------------------------------------------------------------------------


@dataclass
class FrontierRolloutTape:
    """Strictly validated Mode-A market tape executed LIVE inside C++20 `WorldStepperV3SoA`."""

    initial_assets: list[AssetStateV3Py]
    initial_cash_femto: int
    decision_ts_ns: np.ndarray  # int64[T]
    open_ts_ns: np.ndarray  # int64[T]
    close_ts_ns: np.ndarray  # int64[T]
    label_matured_ts_ns: np.ndarray  # int64[T]
    prev_close_px_i64: np.ndarray  # int64[T, N] causal arrival price (<= decision_ts_ns)
    open_px_i64: np.ndarray  # int64[T, N]
    close_px_i64: np.ndarray  # int64[T, N]
    fm8_partition_ids: np.ndarray  # int32[N]
    w_dfl: np.ndarray  # float32[T, N] frozen Stage-3 DFL baseline target weights
    context_features: np.ndarray  # float32[T, N, F_ctx] strictly causal < t features
    adv_micro: np.ndarray | None = None  # int64[T, N]
    sigma_q32: np.ndarray | None = None  # int64[T, N]
    commission_ppb: np.ndarray | None = None  # int64[T, N]
    buy_tax_ppb: np.ndarray | None = None  # int64[T, N]
    sell_tax_ppb: np.ndarray | None = None  # int64[T, N]
    borrow_rate_ppb: np.ndarray | None = None  # int64[T, N]
    funding_rate_ppb: np.ndarray | None = None  # int64[T, N]
    max_part_qty_micro: np.ndarray | None = None  # int64[T, N]
    bar_tradability_bits: np.ndarray | None = None  # uint16[T, N]
    new_session_day: np.ndarray | None = None  # uint8[T, N]
    killswitch_gross_caps: np.ndarray | None = None  # float32[T]
    cn_t1_locked_weights: np.ndarray | None = None  # float32[T, N]
    factor_loadings: np.ndarray | None = None  # float32[T, N, K] causal B_t
    stepper_config: WorldStepperConfig | None = None
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    enforce_fm8_single_market: bool = False
    window_id: str = ""
    era_tag: str = ""

    @property
    def n_steps(self) -> int:
        return int(self.decision_ts_ns.shape[0])

    @property
    def n_assets(self) -> int:
        return len(self.initial_assets)

    @property
    def context_dim(self) -> int:
        return int(self.context_features.shape[-1])

    @property
    def initial_nav_usd(self) -> float:
        return _compute_initial_nav_usd(
            self.initial_assets, self.initial_cash_femto, self.prev_close_px_i64[0]
        )

    def validate(
        self,
        *,
        cutoff_ts_ns: int | None = None,
        require_mode_a: bool = True,
    ) -> None:
        """Fail-closed validation of `#1934` dtypes, Mode A seal, OOF maturity, clocks, and FM-8."""
        assert_strict_ieee_fp32_runtime(
            self.w_dfl,
            self.context_features,
            self.killswitch_gross_caps,
            self.cn_t1_locked_weights,
            self.factor_loadings,
        )
        mode = _require_strict_data_mode(self.data_mode, force_mode_a=require_mode_a)
        _require_strict_bool(self.enforce_fm8_single_market, "enforce_fm8_single_market")
        _require_strict_int(self.initial_cash_femto, "initial_cash_femto", min_value=1)
        if len(self.initial_assets) < 1:
            raise ValueError("FrontierRolloutTape requires at least 1 asset")

        dec = validate_mode_a_timestamps_i64(
            self.decision_ts_ns,
            "decision_ts_ns",
            data_mode=mode,
            require_monotonic=True,
            require_strictly_increasing=True,
        )
        opn = validate_mode_a_timestamps_i64(
            self.open_ts_ns, "open_ts_ns", data_mode=mode, require_monotonic=True
        )
        cls = validate_mode_a_timestamps_i64(
            self.close_ts_ns, "close_ts_ns", data_mode=mode, require_monotonic=True
        )
        mat = validate_mode_a_timestamps_i64(
            self.label_matured_ts_ns,
            "label_matured_ts_ns",
            data_mode=mode,
            require_monotonic=True,
        )
        t_cnt = int(dec.shape[0])
        n_cnt = len(self.initial_assets)
        if opn.shape != (t_cnt,) or cls.shape != (t_cnt,) or mat.shape != (t_cnt,):
            raise ValueError(
                "open_ts_ns, close_ts_ns, and label_matured_ts_ns must match decision_ts_ns (T,)"
            )
        if bool((opn < dec).any()) or bool((cls < opn).any()) or bool((mat < cls).any()):
            raise ValueError(
                "Bar clocks must satisfy decision_ts_ns <= open_ts_ns <= close_ts_ns "
                "<= label_matured_ts_ns"
            )
        if t_cnt > 1 and bool((dec[1:] < cls[:-1]).any()):
            raise ValueError("Bar clocks must be non-overlapping (decision[t] >= close[t-1])")
        if cutoff_ts_ns is not None:
            cut = _validate_single_mode_a_ts(cutoff_ts_ns, "cutoff_ts_ns", data_mode=mode)
            if bool((mat >= cut).any()):
                raise ValueError(
                    f"IMMATURE_LABEL_VIOLATION: max label_matured_ts_ns={int(mat.max())} >= "
                    f"cutoff_ts_ns={cut} (strictly < cutoff_ts_ns required)"
                )

        for nm, arr in (
            ("prev_close_px_i64", self.prev_close_px_i64),
            ("open_px_i64", self.open_px_i64),
            ("close_px_i64", self.close_px_i64),
        ):
            _require_signed_int_ndarray(arr, nm, allow_torch=False)
            if arr.shape != (t_cnt, n_cnt):
                raise ValueError(f"{nm} shape {arr.shape} != ({t_cnt}, {n_cnt})")
            if bool((arr <= 0).any()):
                raise ValueError(f"{nm} must be strictly positive")

        for nm, arr, strictly_pos in (
            ("adv_micro", self.adv_micro, True),
            ("sigma_q32", self.sigma_q32, False),
            ("commission_ppb", self.commission_ppb, False),
            ("buy_tax_ppb", self.buy_tax_ppb, False),
            ("sell_tax_ppb", self.sell_tax_ppb, False),
            ("max_part_qty_micro", self.max_part_qty_micro, False),
        ):
            if arr is None:
                continue
            _require_signed_int_ndarray(arr, nm, allow_torch=False)
            if arr.shape != (t_cnt, n_cnt):
                raise ValueError(f"{nm} shape {arr.shape} != ({t_cnt}, {n_cnt})")
            if strictly_pos and bool((arr <= 0).any()):
                raise ValueError(f"{nm} must be strictly positive")
            if not strictly_pos and bool((arr < 0).any()):
                raise ValueError(f"{nm} must be >= 0")

        if self.borrow_rate_ppb is not None:
            _require_signed_int_ndarray(self.borrow_rate_ppb, "borrow_rate_ppb", allow_torch=False)
            if self.borrow_rate_ppb.shape != (t_cnt, n_cnt):
                raise ValueError(
                    f"borrow_rate_ppb shape {self.borrow_rate_ppb.shape} != ({t_cnt}, {n_cnt})"
                )
            if bool((self.borrow_rate_ppb < 0).any()):
                raise ValueError("borrow_rate_ppb must be >= 0")

        if self.funding_rate_ppb is not None:
            _require_signed_int_ndarray(
                self.funding_rate_ppb, "funding_rate_ppb", allow_torch=False
            )
            if self.funding_rate_ppb.shape != (t_cnt, n_cnt):
                raise ValueError(
                    f"funding_rate_ppb shape {self.funding_rate_ppb.shape} != ({t_cnt}, {n_cnt})"
                )

        if self.bar_tradability_bits is not None:
            bt = self.bar_tradability_bits
            if not isinstance(bt, np.ndarray) or bt.dtype not in _ALLOWED_TRAD_BITS_DTYPES:
                raise TypeError(
                    "bar_tradability_bits must be uint16/int numpy.ndarray, "
                    f"got {type(bt).__name__}"
                    + (f"(dtype={bt.dtype})" if isinstance(bt, np.ndarray) else "")
                )
            if bt.shape != (t_cnt, n_cnt):
                raise ValueError(f"bar_tradability_bits shape {bt.shape} != ({t_cnt}, {n_cnt})")
            if bool((bt < 0).any()) or bool((bt > 0xFFFF).any()):
                raise ValueError("bar_tradability_bits entries must lie in [0, 0xFFFF]")
            if bool(((bt.astype(np.int64) & 0xF000) != 0).any()):
                raise ValueError("bar_tradability_bits sets reserved bits 12..15 (must be 0)")

        if self.new_session_day is not None:
            nsd = self.new_session_day
            if not isinstance(nsd, np.ndarray) or nsd.dtype not in _ALLOWED_SESSION_DAY_DTYPES:
                raise TypeError(
                    "new_session_day must be uint8/signed-int numpy.ndarray, "
                    f"got {type(nsd).__name__}"
                    + (f"(dtype={nsd.dtype})" if isinstance(nsd, np.ndarray) else "")
                )
            if nsd.shape != (t_cnt, n_cnt):
                raise ValueError(f"new_session_day shape {nsd.shape} != ({t_cnt}, {n_cnt})")
            if bool(((nsd != 0) & (nsd != 1)).any()):
                raise ValueError("new_session_day entries must be in {0, 1}")

        if self.stepper_config is not None and not isinstance(
            self.stepper_config, WorldStepperConfig
        ):
            raise TypeError(
                "stepper_config must be WorldStepperConfig or None, "
                f"got {type(self.stepper_config).__name__}"
            )

        fm8 = validate_fm8_partition_ids(self.fm8_partition_ids, expected_n=n_cnt)
        seen_uids: set[int] = set()
        markets: set[int] = set()
        for idx, asset in enumerate(self.initial_assets):
            if not isinstance(asset, AssetStateV3Py):
                raise TypeError(f"initial_assets[{idx}] must be AssetStateV3Py")
            uid = _require_strict_int(asset.asset_uid, f"initial_assets[{idx}].asset_uid")
            if uid in seen_uids:
                raise ValueError(f"Duplicate asset_uid={uid} in initial_assets")
            seen_uids.add(uid)
            part_mkt = int(fm8[idx]) // FM8_INSTRUMENT_STRIDE
            if int(asset.market_id) != part_mkt:
                raise ValueError(
                    f"FM-8 mismatch at asset[{idx}]: asset.market_id={asset.market_id} != "
                    f"fm8_partition_ids[{idx}] // 16 = {part_mkt}"
                )
            markets.add(int(asset.market_id))
        if self.enforce_fm8_single_market and len(markets) != 1:
            raise ValueError(f"FM-8 single-market violation: tape mixes markets {sorted(markets)}")

        if not isinstance(self.w_dfl, np.ndarray) or self.w_dfl.shape != (t_cnt, n_cnt):
            raise ValueError(f"w_dfl must be ndarray with shape ({t_cnt}, {n_cnt})")
        if (
            not isinstance(self.context_features, np.ndarray)
            or self.context_features.ndim != 3
            or self.context_features.shape[:2] != (t_cnt, n_cnt)
            or self.context_features.shape[2] < 1
        ):
            raise ValueError(f"context_features must be 3D ndarray ({t_cnt}, {n_cnt}, F>=1)")
        if self.killswitch_gross_caps is not None:
            if not isinstance(
                self.killswitch_gross_caps, np.ndarray
            ) or self.killswitch_gross_caps.shape != (t_cnt,):
                raise ValueError(f"killswitch_gross_caps must have shape ({t_cnt},)")
            if bool((self.killswitch_gross_caps < 0.0).any()) or bool(
                (self.killswitch_gross_caps > 1.0).any()
            ):
                raise ValueError("killswitch_gross_caps must lie in [0.0, 1.0]")
        if self.cn_t1_locked_weights is not None:
            if not isinstance(
                self.cn_t1_locked_weights, np.ndarray
            ) or self.cn_t1_locked_weights.shape != (t_cnt, n_cnt):
                raise ValueError(f"cn_t1_locked_weights must have shape ({t_cnt}, {n_cnt})")
            if bool((self.cn_t1_locked_weights < 0.0).any()):
                raise ValueError("cn_t1_locked_weights must be >= 0.0")
        if self.factor_loadings is not None:
            if (
                not isinstance(self.factor_loadings, np.ndarray)
                or self.factor_loadings.ndim != 3
                or self.factor_loadings.shape[:2] != (t_cnt, n_cnt)
                or self.factor_loadings.shape[2] < 1
            ):
                raise ValueError(f"factor_loadings must be 3D ndarray ({t_cnt}, {n_cnt}, K>=1)")

    def slice_window(self, start: int, horizon: int) -> FrontierRolloutTape:
        """Return a contiguous chronological copy `[start : start + horizon]`."""
        s = _require_strict_int(start, "start", min_value=0)
        h = _require_strict_int(horizon, "horizon", min_value=1)
        end = s + h
        if end > self.n_steps:
            raise ValueError(f"Window [{s}:{end}] exceeds tape length T={self.n_steps}")

        def _sl(arr: np.ndarray | None) -> np.ndarray | None:
            return None if arr is None else np.ascontiguousarray(arr[s:end].copy())

        return FrontierRolloutTape(
            initial_assets=[a.clone() for a in self.initial_assets],
            initial_cash_femto=int(self.initial_cash_femto),
            decision_ts_ns=np.ascontiguousarray(self.decision_ts_ns[s:end].copy()),
            open_ts_ns=np.ascontiguousarray(self.open_ts_ns[s:end].copy()),
            close_ts_ns=np.ascontiguousarray(self.close_ts_ns[s:end].copy()),
            label_matured_ts_ns=np.ascontiguousarray(self.label_matured_ts_ns[s:end].copy()),
            prev_close_px_i64=np.ascontiguousarray(self.prev_close_px_i64[s:end].copy()),
            open_px_i64=np.ascontiguousarray(self.open_px_i64[s:end].copy()),
            close_px_i64=np.ascontiguousarray(self.close_px_i64[s:end].copy()),
            fm8_partition_ids=np.ascontiguousarray(self.fm8_partition_ids.copy()),
            w_dfl=np.ascontiguousarray(self.w_dfl[s:end].copy()),
            context_features=np.ascontiguousarray(self.context_features[s:end].copy()),
            adv_micro=_sl(self.adv_micro),
            sigma_q32=_sl(self.sigma_q32),
            commission_ppb=_sl(self.commission_ppb),
            buy_tax_ppb=_sl(self.buy_tax_ppb),
            sell_tax_ppb=_sl(self.sell_tax_ppb),
            borrow_rate_ppb=_sl(self.borrow_rate_ppb),
            funding_rate_ppb=_sl(self.funding_rate_ppb),
            max_part_qty_micro=_sl(self.max_part_qty_micro),
            bar_tradability_bits=_sl(self.bar_tradability_bits),
            new_session_day=_sl(self.new_session_day),
            killswitch_gross_caps=_sl(self.killswitch_gross_caps),
            cn_t1_locked_weights=_sl(self.cn_t1_locked_weights),
            factor_loadings=_sl(self.factor_loadings),
            stepper_config=self.stepper_config,
            data_mode=self.data_mode,
            enforce_fm8_single_market=self.enforce_fm8_single_market,
            window_id=self.window_id,
            era_tag=self.era_tag,
        )

    def subset_assets(
        self,
        indices: np.ndarray | Sequence[int],
        *,
        enforce_single_market: bool = True,
    ) -> FrontierRolloutTape:
        """Create an isolated single-partition sub-tape for exact `0.000e+00` FM-8 execution."""
        _require_strict_bool(enforce_single_market, "enforce_single_market")
        if isinstance(indices, (np.ndarray, Tensor)):
            raw_idx = _require_signed_int_ndarray(indices, "indices", allow_torch=True)
            if raw_idx.ndim != 1:
                raise ValueError(f"indices must be 1D, got shape {raw_idx.shape}")
            idx_list = [int(v) for v in raw_idx.tolist()]
        elif isinstance(indices, Sequence) and not isinstance(indices, (str, bytes, bytearray)):
            idx_list = [_require_strict_int(v, f"indices[{k}]") for k, v in enumerate(indices)]
        else:
            raise TypeError(
                f"indices must be 1D signed-int array/sequence, got {type(indices).__name__}"
            )
        if len(idx_list) < 1:
            raise ValueError("subset_assets requires at least 1 asset index")
        n_a = self.n_assets
        seen_idx: set[int] = set()
        for k, iv in enumerate(idx_list):
            if iv < 0 or iv >= n_a:
                raise IndexError(f"indices[{k}]={iv} out of bounds [0, {n_a})")
            if iv in seen_idx:
                raise ValueError(f"Duplicate asset index {iv} in subset_assets")
            seen_idx.add(iv)
        idx = np.array(idx_list, dtype=np.int64)

        def _col(arr: np.ndarray | None) -> np.ndarray | None:
            if arr is None:
                return None
            return np.ascontiguousarray(arr[:, idx].copy())

        return FrontierRolloutTape(
            initial_assets=[self.initial_assets[int(i)].clone() for i in idx.tolist()],
            initial_cash_femto=int(self.initial_cash_femto),
            decision_ts_ns=np.ascontiguousarray(self.decision_ts_ns.copy()),
            open_ts_ns=np.ascontiguousarray(self.open_ts_ns.copy()),
            close_ts_ns=np.ascontiguousarray(self.close_ts_ns.copy()),
            label_matured_ts_ns=np.ascontiguousarray(self.label_matured_ts_ns.copy()),
            prev_close_px_i64=np.ascontiguousarray(self.prev_close_px_i64[:, idx].copy()),
            open_px_i64=np.ascontiguousarray(self.open_px_i64[:, idx].copy()),
            close_px_i64=np.ascontiguousarray(self.close_px_i64[:, idx].copy()),
            fm8_partition_ids=np.ascontiguousarray(self.fm8_partition_ids[idx].copy()),
            w_dfl=np.ascontiguousarray(self.w_dfl[:, idx].copy()),
            context_features=np.ascontiguousarray(self.context_features[:, idx, :].copy()),
            adv_micro=_col(self.adv_micro),
            sigma_q32=_col(self.sigma_q32),
            commission_ppb=_col(self.commission_ppb),
            buy_tax_ppb=_col(self.buy_tax_ppb),
            sell_tax_ppb=_col(self.sell_tax_ppb),
            borrow_rate_ppb=_col(self.borrow_rate_ppb),
            funding_rate_ppb=_col(self.funding_rate_ppb),
            max_part_qty_micro=_col(self.max_part_qty_micro),
            bar_tradability_bits=_col(self.bar_tradability_bits),
            new_session_day=_col(self.new_session_day),
            killswitch_gross_caps=(
                None
                if self.killswitch_gross_caps is None
                else np.ascontiguousarray(self.killswitch_gross_caps.copy())
            ),
            cn_t1_locked_weights=_col(self.cn_t1_locked_weights),
            factor_loadings=(
                None
                if self.factor_loadings is None
                else np.ascontiguousarray(self.factor_loadings[:, idx, :].copy())
            ),
            stepper_config=self.stepper_config,
            data_mode=self.data_mode,
            enforce_fm8_single_market=bool(enforce_single_market),
            window_id=self.window_id,
            era_tag=self.era_tag,
        )

    def run_target_weights_soa(
        self,
        target_weights: np.ndarray,
        *,
        max_abs_weight: float = 1.0,
        gross_leverage_cap: float = 1.0,
        compute_sha256: bool = True,
        record_trades: bool = True,
        return_final_states: bool = False,
        omp_num_threads: int = 0,
        require_mode_a: bool = True,
    ) -> SoARolloutResult:
        """Execute `[B, T, N]` target weight trajectories in ONE zero-copy C++20 SoA call."""
        self.validate(require_mode_a=require_mode_a)
        assert_strict_ieee_fp32_runtime(target_weights)
        if not isinstance(target_weights, np.ndarray) or target_weights.ndim != 3:
            raise ValueError("target_weights must be 3D [B, T, N] float32/float64 numpy.ndarray")
        b_cnt, t_cnt, n_cnt = target_weights.shape
        if b_cnt < 1 or t_cnt != self.n_steps or n_cnt != self.n_assets:
            raise ValueError(
                f"target_weights shape {target_weights.shape} incompatible with "
                f"(B>=1, T={self.n_steps}, N={self.n_assets})"
            )
        tw64 = np.ascontiguousarray(target_weights, dtype=np.float64)
        max_w = _require_finite_float(max_abs_weight, "max_abs_weight", min_value=0.0)
        gross_cap = _require_finite_float(gross_leverage_cap, "gross_leverage_cap", min_value=0.0)
        # Note: C++20 rollout treats gross_leverage_cap == 0.0 as disabled, so zero weights cleanly.
        if gross_cap == 0.0:
            tw64 = np.zeros_like(tw64)
            c_gross_cap = 1.0
        else:
            c_gross_cap = gross_cap

        base_cfg = WorldStepperConfig() if self.stepper_config is None else self.stepper_config
        world_cfgs = [
            WorldStepperConfig(
                world_seed=int(base_cfg.world_seed),
                env_id=int(base_cfg.env_id),
                rho_ow_step_q32=int(base_cfg.rho_ow_step_q32),
                rho_refill_q32=int(base_cfg.rho_refill_q32),
                ow_lambda_trans_q32=int(base_cfg.ow_lambda_trans_q32),
                ow_lambda_perm_q32=int(base_cfg.ow_lambda_perm_q32),
                strict_depl_overflow=bool(base_cfg.strict_depl_overflow),
                backend="cpp",
            )
            for _ in range(b_cnt)
        ]
        stepper = WorldStepperV3SoA(
            self.initial_assets,
            self.initial_cash_femto,
            n_worlds=b_cnt,
            config=world_cfgs,
            initial_mark_prices_i64=self.prev_close_px_i64[0],
            data_mode=self.data_mode,
            enforce_fm8_single_market=self.enforce_fm8_single_market,
        )
        return stepper.rollout_soa(
            decision_ts_ns=self.decision_ts_ns,
            open_ts_ns=self.open_ts_ns,
            close_ts_ns=self.close_ts_ns,
            prev_close_px_i64=self.prev_close_px_i64,
            open_px_i64=self.open_px_i64,
            close_px_i64=self.close_px_i64,
            adv_micro=self.adv_micro,
            sigma_q32=self.sigma_q32,
            commission_ppb=self.commission_ppb,
            buy_tax_ppb=self.buy_tax_ppb,
            sell_tax_ppb=self.sell_tax_ppb,
            borrow_rate_ppb=self.borrow_rate_ppb,
            funding_rate_ppb=self.funding_rate_ppb,
            max_part_qty_micro=self.max_part_qty_micro,
            bar_tradability_bits=self.bar_tradability_bits,
            new_session_day=self.new_session_day,
            target_weights=tw64,
            fm8_partition_ids=np.ascontiguousarray(self.fm8_partition_ids, dtype=np.int32),
            max_abs_weight=max_w,
            gross_leverage_cap=c_gross_cap,
            omp_num_threads=omp_num_threads,
            compute_sha256=compute_sha256,
            record_trades=record_trades,
            return_final_states=return_final_states,
        )


def _split_fm8_partitions(fm8_ids: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Return deterministic sorted list of `(partition_id, asset_indices)` pairs."""
    unique_pids = sorted({int(p) for p in fm8_ids.tolist()})
    return [(pid, np.flatnonzero(fm8_ids == pid)) for pid in unique_pids]


# ---------------------------------------------------------------------------
# Pure-FP32 Single-Zero F5 / OMNI_5FAM Execution Overlay Policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrontierF5PolicyConfig:
    """Immutable config for `FrontierF5ExecutionPolicy` (strictly `F5` / `OMNI_5FAM` ONLY)."""

    family_id: str = "F5"
    architecture_variant: str | None = None
    context_dim: int = 8
    hidden_dim: int = 32
    max_delta_w: float = 0.25
    max_abs_weight: float = 0.50
    max_gross: float = 1.0
    enabled: bool = True
    init_seed: int = 150412

    def __post_init__(self) -> None:
        assert_stage4_rl_f5_only(self.family_id, architecture_variant=self.architecture_variant)
        _require_strict_int(self.context_dim, "context_dim", min_value=1)
        _require_strict_int(self.hidden_dim, "hidden_dim", min_value=4)
        _require_finite_float(self.max_delta_w, "max_delta_w", min_value=0.0, strict_min=True)
        _require_finite_float(self.max_abs_weight, "max_abs_weight", min_value=0.0, strict_min=True)
        _require_finite_float(self.max_gross, "max_gross", min_value=0.0, strict_min=True)
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_int(self.init_seed, "init_seed", min_value=0, max_value=_MAX_SEED_I64)

    @property
    def canonical_family_id(self) -> str:
        fam, _ = assert_stage4_rl_f5_only(
            self.family_id, architecture_variant=self.architecture_variant
        )
        return fam

    @property
    def resolved_variant(self) -> str:
        _, var = assert_stage4_rl_f5_only(
            self.family_id, architecture_variant=self.architecture_variant
        )
        return var


@dataclass(frozen=True)
class FrontierF5PolicyOutput:
    """Pure-FP32 output receipt of `FrontierF5ExecutionPolicy`."""

    w_exec: Tensor  # float32[..., N]
    delta_w: Tensor  # float32[..., N]
    raw_u: Tensor  # float32[..., N]
    enabled: bool
    effective_gross_cap_max: float


class FrontierF5ExecutionPolicy(nn.Module):
    """Pure-`FP32` `Single-Zero W_out=0` `F5` / `OMNI_5FAM` execution overlay policy.

    Guarantees:
    - All `nn.Parameter`s strictly IEEE `torch.float32` (`#1934`), backward guarded by
      `StrictIEEEFP32AutogradGuard`.
    - `enabled=False => 0.000e+00` bit-identical passthrough to Stage-3 `w_dfl` (even when `w_out`
      is non-zero!).
    - Single-Zero terminal output head (`w_out.weight == 0`, `w_out.bias == 0`) over non-zero
      `SiLU` hidden layers -> literal `0.000e+00` Step-0 residual delta with LIVE Step-0 gradient!
    - Strictly per-asset encoder + per-`FM-8`-partition upward-`FP64` feasibility projection ->
      literal `0.000e+00` cross-market bleed in BOTH forward and backward!
    - Isolated `torch.Generator` initialization -> ZERO global RNG mutation!
    """

    def __init__(self, config: FrontierF5PolicyConfig | None = None) -> None:
        super().__init__()
        assert_strict_ieee_fp32_runtime()
        if config is not None and not isinstance(config, FrontierF5PolicyConfig):
            raise TypeError(
                f"config must be FrontierF5PolicyConfig or None, got {type(config).__name__}"
            )
        self.config = FrontierF5PolicyConfig() if config is None else config
        self.canonical_family_id = self.config.canonical_family_id
        self.architecture_variant = self.config.resolved_variant

        in_dim = self.config.context_dim + 3  # [context, w_dfl, w_prev, w_dfl - w_prev]
        h_dim = self.config.hidden_dim

        prev_rng = torch.get_rng_state()
        try:
            self.in_norm_weight = nn.Parameter(torch.ones(in_dim, dtype=torch.float32))
            self.fc1 = nn.Linear(in_dim, h_dim, dtype=torch.float32)
            self.fc2 = nn.Linear(h_dim, h_dim, dtype=torch.float32)
            self.w_out = nn.Linear(h_dim, 1, dtype=torch.float32)
        finally:
            torch.set_rng_state(prev_rng)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        assert_strict_ieee_fp32_runtime()
        with torch.no_grad():
            nn.init.ones_(self.in_norm_weight)
            gen = torch.Generator().manual_seed(int(self.config.init_seed))
            std1 = math.sqrt(2.0 / float(self.fc1.in_features))
            std2 = math.sqrt(2.0 / float(self.fc2.in_features))
            self.fc1.weight.copy_(
                torch.randn(self.fc1.weight.shape, generator=gen, dtype=torch.float32) * std1
            )
            self.fc1.bias.zero_()
            self.fc2.weight.copy_(
                torch.randn(self.fc2.weight.shape, generator=gen, dtype=torch.float32) * std2
            )
            self.fc2.bias.zero_()
            # Single-Zero terminal head: Step-0 delta is literal 0.000e+00, Step-0 grad is LIVE!
            self.w_out.weight.zero_()
            self.w_out.bias.zero_()

    def single_zero_param_ids(self) -> frozenset[int]:
        return frozenset({id(self.w_out.weight), id(self.w_out.bias)})

    def forward(
        self,
        w_dfl: Tensor,
        context_features: Tensor,
        fm8_partition_ids: Tensor | np.ndarray,
        *,
        w_prev: Tensor | None = None,
        killswitch_gross_cap: float | Tensor | None = None,
        killswitch_decision: KillSwitchDecision | None = None,
        cn_t1_locked_weights: Tensor | None = None,
    ) -> FrontierF5PolicyOutput:
        """Compute strictly feasible `F5` execution target weights in pure `FP32`."""
        assert_strict_ieee_fp32_runtime(
            w_dfl,
            context_features,
            w_prev,
            killswitch_gross_cap if isinstance(killswitch_gross_cap, Tensor) else None,
            cn_t1_locked_weights,
            module=self,
            device=w_dfl.device if isinstance(w_dfl, Tensor) else None,
        )
        if not isinstance(w_dfl, Tensor) or not isinstance(context_features, Tensor):
            raise TypeError("w_dfl and context_features must be torch.Tensor")
        if w_dfl.ndim < 1:
            raise ValueError(f"w_dfl must have ndim >= 1, got {tuple(w_dfl.shape)}")
        n_assets = int(w_dfl.shape[-1])
        expected_ctx = (*w_dfl.shape, self.config.context_dim)
        if tuple(context_features.shape) != expected_ctx:
            raise ValueError(
                f"context_features shape {tuple(context_features.shape)} != {expected_ctx}"
            )
        fm8_np = validate_fm8_partition_ids(fm8_partition_ids, expected_n=n_assets)
        dev = w_dfl.device
        lead_shape = w_dfl.shape[:-1]
        max_w = float(self.config.max_abs_weight)

        if w_prev is not None:
            if not isinstance(w_prev, Tensor):
                raise TypeError(f"w_prev must be torch.Tensor or None, got {type(w_prev).__name__}")
            if tuple(w_prev.shape) != tuple(w_dfl.shape):
                raise ValueError(
                    f"w_prev shape {tuple(w_prev.shape)} != w_dfl shape {tuple(w_dfl.shape)}"
                )

        base_cap = _resolve_ks_cap_scalar(
            self.config.max_gross,
            killswitch_gross_cap=(
                None if isinstance(killswitch_gross_cap, Tensor) else killswitch_gross_cap
            ),
            killswitch_decision=killswitch_decision,
        )
        eff_cap_t = torch.full((*lead_shape, 1), base_cap, dtype=torch.float64, device=dev)
        if isinstance(killswitch_gross_cap, Tensor):
            ks_t = killswitch_gross_cap.to(device=dev, dtype=torch.float64)
            if ks_t.numel() > 0 and (
                bool((ks_t < 0.0).any().item()) or bool((ks_t > 1.0).any().item())
            ):
                raise ValueError("killswitch_gross_cap tensor entries must lie in [0.0, 1.0]")
            if tuple(ks_t.shape) == tuple(lead_shape):
                ks_t = ks_t.unsqueeze(-1)
            elif tuple(ks_t.shape) != (*lead_shape, 1):
                raise ValueError(
                    f"killswitch_gross_cap shape {tuple(ks_t.shape)} incompatible with "
                    f"prefix {lead_shape}"
                )
            eff_cap_t = torch.minimum(eff_cap_t, ks_t)

        if cn_t1_locked_weights is not None:
            if not isinstance(cn_t1_locked_weights, Tensor):
                raise TypeError(
                    "cn_t1_locked_weights must be torch.Tensor or None, "
                    f"got {type(cn_t1_locked_weights).__name__}"
                )
            if tuple(cn_t1_locked_weights.shape) != tuple(w_dfl.shape):
                raise ValueError(
                    f"cn_t1_locked_weights shape {tuple(cn_t1_locked_weights.shape)} != "
                    f"w_dfl shape {tuple(w_dfl.shape)}"
                )
            lock64 = cn_t1_locked_weights.to(device=dev, dtype=torch.float64)
            if lock64.numel() > 0 and bool((lock64 < 0.0).any().item()):
                raise ValueError("cn_t1_locked_weights must be >= 0.0")
            cn_idx_all = np.flatnonzero((fm8_np // FM8_INSTRUMENT_STRIDE) == int(MarketId.CN_A))
            if lock64.numel() > 0 and cn_idx_all.size > 0:
                cn_t = torch.tensor(cn_idx_all, dtype=torch.long, device=dev)
                cn_locks = torch.index_select(lock64, dim=-1, index=cn_t)
                if bool((cn_locks > max_w + _CN_T1_TOL).any().item()):
                    raise ValueError(
                        "CN_T1_LOCK_EXCEEDS_MAX_ABS_WEIGHT: cn_t1_locked_weights exceeds "
                        f"max_abs_weight={max_w}"
                    )
            lock64 = torch.clamp(lock64, min=0.0, max=max_w)
        else:
            lock64 = None

        eff_cap_max = float(eff_cap_t.amax().item()) if eff_cap_t.numel() > 0 else float(base_cap)

        if not self.config.enabled:
            zeros = torch.zeros_like(w_dfl)
            allow_f64_out = w_dfl.dtype == torch.float64
            return FrontierF5PolicyOutput(
                w_exec=_guard_autograd_fp32(w_dfl.clone(), self, allow_fp64_grad=allow_f64_out),
                delta_w=_guard_autograd_fp32(zeros, self, allow_fp64_grad=allow_f64_out),
                raw_u=_guard_autograd_fp32(
                    torch.zeros_like(w_dfl, dtype=torch.float32), self, allow_fp64_grad=False
                ),
                enabled=False,
                effective_gross_cap_max=eff_cap_max,
            )

        if w_dfl.numel() == 0:
            empty_32 = torch.empty(w_dfl.shape, dtype=torch.float32, device=dev)
            return FrontierF5PolicyOutput(
                w_exec=_guard_autograd_fp32(empty_32, self, allow_fp64_grad=False),
                delta_w=_guard_autograd_fp32(
                    torch.empty(w_dfl.shape, dtype=w_dfl.dtype, device=dev),
                    self,
                    allow_fp64_grad=(w_dfl.dtype == torch.float64),
                ),
                raw_u=_guard_autograd_fp32(empty_32.clone(), self, allow_fp64_grad=False),
                enabled=True,
                effective_gross_cap_max=eff_cap_max,
            )

        # Overflow-safe upward FP64 input assembly & RMSNorm (immune to 2e38 - (-2e38) & 1e308!)
        w_dfl_64 = w_dfl.to(dtype=torch.float64)
        ctx_64 = context_features.to(device=dev, dtype=torch.float64)
        w_prev_64 = (
            torch.zeros_like(w_dfl_64)
            if w_prev is None
            else w_prev.to(device=dev, dtype=torch.float64)
        )
        ctx_max = ctx_64.abs().amax(dim=-1, keepdim=True)
        row_scale = torch.maximum(
            torch.maximum(ctx_max, w_dfl_64.abs().unsqueeze(-1)),
            w_prev_64.abs().unsqueeze(-1),
        ).clamp(min=1.0)
        rs_s = row_scale.squeeze(-1)
        w_dfl_u = w_dfl_64 / rs_s
        w_prev_u = w_prev_64 / rs_s
        dw_u = w_dfl_u - w_prev_u
        x_unit = torch.cat(
            [ctx_64 / row_scale, w_dfl_u.unsqueeze(-1), w_prev_u.unsqueeze(-1), dw_u.unsqueeze(-1)],
            dim=-1,
        )
        eps_scaled = (math.sqrt(1e-6) / row_scale).pow(2)
        rms_u = torch.sqrt(x_unit.pow(2).mean(dim=-1, keepdim=True) + eps_scaled)
        x_norm = ((x_unit / rms_u) * self.in_norm_weight.to(device=dev, dtype=torch.float64)).to(
            dtype=torch.float32
        )

        h = F.silu(self.fc1(x_norm))
        h = F.silu(self.fc2(h))
        raw_u = self.w_out(h).squeeze(-1)

        # Upward FP64 bounded residual + strictly per-FM-8-partition feasibility projection
        delta64 = float(self.config.max_delta_w) * torch.tanh(raw_u.to(dtype=torch.float64))
        w_cand = w_dfl_64 + delta64
        w_box = torch.clamp(w_cand, min=-max_w, max=max_w)

        # Assemble per-partition output columns cleanly without cross-market gradient coupling!
        out_cols: dict[int, Tensor] = {}
        for pid, idx_np in _split_fm8_partitions(fm8_np):
            idx_t = torch.tensor(idx_np, dtype=torch.long, device=dev)
            wp = torch.index_select(w_box, dim=-1, index=idx_t)
            is_cn = (pid // FM8_INSTRUMENT_STRIDE) == int(MarketId.CN_A)
            if is_cn:
                lo_p = (
                    torch.zeros_like(wp)
                    if lock64 is None
                    else torch.index_select(lock64, dim=-1, index=idx_t)
                )
                wp = torch.maximum(wp, lo_p)
                gross = wp.abs().sum(dim=-1, keepdim=True)
                lock_sum = lo_p.sum(dim=-1, keepdim=True)
                excess = wp - lo_p
                ex_sum = excess.sum(dim=-1, keepdim=True).clamp(min=1e-18)
                rem = torch.clamp(eff_cap_t - lock_sum, min=0.0)
                scaled_feas = lo_p + excess * (rem / ex_sum)
                safe_ls = lock_sum.clamp(min=1e-18)
                scaled_infeas = lo_p * (eff_cap_t / safe_ls)
                scaled_cn = torch.where(lock_sum <= eff_cap_t, scaled_feas, scaled_infeas)
                wp_proj = torch.where(gross > eff_cap_t, scaled_cn, wp)
            else:
                gross = wp.abs().sum(dim=-1, keepdim=True)
                safe_g = gross.clamp(min=1e-18)
                scaled = wp * (eff_cap_t / safe_g)
                wp_proj = torch.where(
                    eff_cap_t <= 0.0,
                    torch.zeros_like(wp),
                    torch.where(gross > eff_cap_t, scaled, wp),
                )
            # Guard FP64 -> FP32 1-ULP overshoot per partition while preserving exact gradient flow!
            wp_32 = wp_proj.to(dtype=torch.float32)
            with torch.no_grad():
                g32_64 = wp_32.detach().to(dtype=torch.float64).abs().sum(dim=-1, keepdim=True)
                over = (g32_64 > eff_cap_t) & (g32_64 > 0.0)
                if bool(over.any().item()):
                    # Margin shrinks only overflowing rows by <= ~2 FP32 ULPs
                    shrink = torch.where(
                        over,
                        (eff_cap_t / g32_64.clamp(min=1e-300)) * (1.0 - 4.0 * 2.0**-24),
                        torch.ones_like(g32_64),
                    ).clamp(min=0.0, max=1.0)
                else:
                    shrink = None
            if shrink is not None:
                wp_proj = wp_proj * shrink
            for local_j, global_i in enumerate(idx_np.tolist()):
                out_cols[global_i] = wp_proj[..., local_j]

        w_exec_64 = torch.stack([out_cols[i] for i in range(n_assets)], dim=-1)
        w_exec_32 = w_exec_64.to(dtype=torch.float32)
        if not bool(torch.isfinite(w_exec_32).all().item()) or not bool(
            torch.isfinite(raw_u).all().item()
        ):
            raise ValueError("Non-finite output generated inside FrontierF5ExecutionPolicy.forward")
        delta_actual_64 = w_exec_64 - w_dfl_64
        delta_out = delta_actual_64.to(dtype=w_dfl.dtype)
        if not bool(torch.isfinite(delta_out).all().item()):
            raise ValueError(
                "Non-finite delta_w generated inside FrontierF5ExecutionPolicy.forward"
            )
        w_exec_guarded = _guard_autograd_fp32(w_exec_32, self, allow_fp64_grad=False)
        return FrontierF5PolicyOutput(
            w_exec=w_exec_guarded,
            delta_w=_guard_autograd_fp32(
                delta_out, self, allow_fp64_grad=(w_dfl.dtype == torch.float64)
            ),
            raw_u=_guard_autograd_fp32(raw_u, self, allow_fp64_grad=False),
            enabled=True,
            effective_gross_cap_max=eff_cap_max,
        )

    def rollout_policy_weights_np(
        self,
        tape: FrontierRolloutTape,
        *,
        w_init: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sequentially compute causal `[T, N]` float32 target weights across `tape`."""
        tape.validate()
        t_cnt, n_cnt = tape.n_steps, tape.n_assets
        out = np.empty((t_cnt, n_cnt), dtype=np.float32)
        if w_init is None:
            prev = np.zeros(n_cnt, dtype=np.float32)
        else:
            # Validate raw dtype BEFORE any float32 cast (#1934)!
            w_init_64 = _coerce_strict_ieee_float64_nd(
                w_init, "w_init", allow_sequence=False, allow_torch=True
            )
            if w_init_64.shape != (n_cnt,):
                raise ValueError(f"w_init shape {w_init_64.shape} != ({n_cnt},)")
            with np.errstate(over="ignore"):
                prev = w_init_64.astype(np.float32, copy=True)
            if not bool(np.isfinite(prev).all()):
                raise ValueError("w_init overflows finite IEEE float32")
        assert_strict_ieee_fp32_runtime(prev, module=self)
        with torch.no_grad():
            for t in range(t_cnt):
                ks_t = (
                    None
                    if tape.killswitch_gross_caps is None
                    else float(tape.killswitch_gross_caps[t])
                )
                lock_t = (
                    None
                    if tape.cn_t1_locked_weights is None
                    else torch.from_numpy(tape.cn_t1_locked_weights[t])
                )
                res = self.forward(
                    torch.from_numpy(tape.w_dfl[t]),
                    torch.from_numpy(tape.context_features[t]),
                    tape.fm8_partition_ids,
                    w_prev=torch.from_numpy(prev),
                    killswitch_gross_cap=ks_t,
                    cn_t1_locked_weights=lock_t,
                )
                wt = res.w_exec.detach().cpu().numpy().astype(np.float32, copy=True)
                out[t] = wt
                prev = wt
        return out


# ---------------------------------------------------------------------------
# Engine 1: VerifiableFinancialPRM (PRM-Exec, Exact Upward FP64 + Ng99 Shaping)
# ---------------------------------------------------------------------------


def compute_telescoping_shaping_fp64(
    raw_rewards: np.ndarray | Sequence[float],
    potentials: np.ndarray | Sequence[float],
    *,
    gamma: float = 0.99,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Exact Ng, Harada & Russell (ICML 1999) potential-based reward shaping in IEEE FP64.

    Applies `F_t = gamma * Phi(s_{t+1}) - Phi(s_t)` for `t = 0 .. H-1` so that
        `sum_{t=0}^{H-1} gamma^t (r_t + F_t) == sum_{t=0}^{H-1} gamma^t r_t
                                                + gamma^H * Phi(s_H) - Phi(s_0)`.
    With absorbing terminal potential `Phi(s_H) == 0.0`, the shift `-Phi(s_0)` is strictly
    policy-invariant, preserving the exact optimal policy `pi*` while slashing variance.

    Returns `(shaped_rewards, shaping_terms, disc_raw, disc_shaped, telescoping_residual)`.
    """
    assert_strict_ieee_fp32_runtime()
    g = _require_finite_float(gamma, "gamma", min_value=0.0, max_value=1.0, strict_min=False)
    r = _coerce_strict_ieee_float64_nd(
        raw_rewards, "raw_rewards", allow_sequence=True, allow_torch=False
    ).ravel()
    phi = _coerce_strict_ieee_float64_nd(
        potentials, "potentials", allow_sequence=True, allow_torch=False
    ).ravel()
    h_len = int(r.size)
    if h_len < 1:
        raise ValueError("raw_rewards must be non-empty")
    if int(phi.size) != h_len + 1:
        raise ValueError(
            f"potentials length {phi.size} must equal len(raw_rewards) + 1 ({h_len + 1})"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        shaping = g * phi[1:] - phi[:-1]
        shaped = r + shaping
    if not (bool(np.isfinite(shaping).all()) and bool(np.isfinite(shaped).all())):
        raise ValueError("Overflow in telescoping shaping: non-finite shaping or shaped reward")

    # Exact Shewchuk math.fsum compensated FP64 discounted returns (immune to 1e16 cancellation!)
    powers = np.empty(h_len, dtype=np.float64)
    p_cur = 1.0
    for t in range(h_len):
        powers[t] = p_cur
        p_cur *= g
    gamma_h = p_cur

    with np.errstate(over="ignore", invalid="ignore"):
        pr_terms = (powers * r).tolist()
        ps_terms = (powers * shaping).tolist()
    if not all(math.isfinite(v) for v in pr_terms) or not all(math.isfinite(v) for v in ps_terms):
        raise ValueError("Overflow in discounted telescoping return terms")
    try:
        disc_raw = math.fsum(pr_terms)
        disc_shaped = math.fsum(pr_terms + ps_terms)
        shift_actual = math.fsum(ps_terms)
    except OverflowError as exc:
        raise ValueError("Overflow in discounted telescoping return summation") from exc
    expected_shift = gamma_h * float(phi[-1]) - float(phi[0])
    if not math.isfinite(expected_shift):
        raise ValueError("Overflow in expected telescoping potential shift")
    residual = abs(math.fsum([shift_actual, -expected_shift]))
    if not math.isfinite(residual):
        raise ValueError("Overflow in telescoping residual")
    return shaped, shaping, float(disc_raw), float(disc_shaped), float(residual)


@dataclass(frozen=True)
class PRMConfig:
    """Immutable configuration for deterministic `VerifiableFinancialPRM` (`PRM-Exec`)."""

    family_id: str = "F5"
    architecture_variant: str | None = None
    enabled: bool = True
    max_gross: float = 1.0
    max_abs_weight: float | None = None
    # 5 exact component weights
    w_is: float = 1.0
    w_ow: float = 1.0
    w_ow_perm: float = 0.25
    w_factor: float = 0.20
    w_turnover: float = 0.15
    w_churn: float = 1.50
    w_cash_hide: float = 1.00
    # Hard disqualifying cliffs (anti-reward-hacking!)
    ks_cliff_penalty: float = 10.0
    ks_linear_penalty: float = 25.0
    law_cliff_penalty: float = 10.0
    cash_hide_cliff_penalty: float = 5.0
    churn_cliff_penalty: float = 5.0
    # Thresholds
    clip_favorable_is: bool = True
    max_step_turnover: float = 1.25
    max_churn_flip: float = 0.60
    churn_pause_bars: int = 1  # catches lag-1 AND 2-bar pause flip-flop [+, +, -, -]
    min_gross_floor: float = 0.0
    cash_hide_hard_ratio: float = 0.25
    # Potential-based shaping (Ng, Harada & Russell 1999)
    use_potential_shaping: bool = True
    gamma: float = 0.99
    zero_terminal_potential: bool = True
    phi_dd_coeff: float = 1.0
    phi_ow_coeff: float = 0.5
    phi_inv_coeff: float = 0.1
    # Episodic CVaR utility combination
    cvar_p_tail: float = 0.10
    cvar_tau: float = 1e-3
    lambda_cvar: float = 1.0
    lambda_prm: float = 0.10

    def __post_init__(self) -> None:
        assert_stage4_rl_f5_only(self.family_id, architecture_variant=self.architecture_variant)
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_bool(self.clip_favorable_is, "clip_favorable_is")
        _require_strict_bool(self.use_potential_shaping, "use_potential_shaping")
        _require_strict_bool(self.zero_terminal_potential, "zero_terminal_potential")
        _require_finite_float(self.max_gross, "max_gross", min_value=0.0, strict_min=True)
        if self.max_abs_weight is not None:
            _require_finite_float(
                self.max_abs_weight, "max_abs_weight", min_value=0.0, strict_min=True
            )
        for nm in (
            "w_is",
            "w_ow",
            "w_ow_perm",
            "w_factor",
            "w_turnover",
            "w_churn",
            "w_cash_hide",
            "ks_cliff_penalty",
            "ks_linear_penalty",
            "law_cliff_penalty",
            "cash_hide_cliff_penalty",
            "churn_cliff_penalty",
            "min_gross_floor",
            "phi_dd_coeff",
            "phi_ow_coeff",
            "phi_inv_coeff",
            "lambda_cvar",
            "lambda_prm",
        ):
            _require_finite_float(getattr(self, nm), nm, min_value=0.0)
        _require_finite_float(
            self.max_step_turnover, "max_step_turnover", min_value=0.0, strict_min=True
        )
        _require_finite_float(self.max_churn_flip, "max_churn_flip", min_value=0.0, strict_min=True)
        _require_strict_int(
            self.churn_pause_bars, "churn_pause_bars", min_value=0, max_value=INT64_MAX
        )
        _require_finite_float(
            self.cash_hide_hard_ratio, "cash_hide_hard_ratio", min_value=0.0, max_value=1.0
        )
        _require_finite_float(self.gamma, "gamma", min_value=0.0, max_value=1.0, strict_min=False)
        _require_finite_float(
            self.cvar_p_tail,
            "cvar_p_tail",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
        )
        _require_finite_float(self.cvar_tau, "cvar_tau", min_value=0.0, strict_min=True)


@dataclass(frozen=True)
class PRMEpisodeBreakdown:
    """Exact upward-`FP64` step-level and episodic receipt from `VerifiableFinancialPRM`."""

    enabled: bool
    n_steps: int
    n_assets: int
    # Per-step exact 5-component signals [T]
    r_is: np.ndarray
    r_ow: np.ndarray
    r_killswitch: np.ndarray
    r_factor: np.ndarray
    r_turnover_compliance: np.ndarray
    raw_step_rewards: np.ndarray
    shaping_terms: np.ndarray
    shaped_step_rewards: np.ndarray
    potentials: np.ndarray  # [T + 1]
    # Physical diagnostics [T]
    is_bps: np.ndarray
    ow_impact_bps: np.ndarray
    ow_notional_ratio: np.ndarray
    ks_safety_margin: np.ndarray
    factor_residual_l2: np.ndarray
    step_turnover: np.ndarray
    churn_flip: np.ndarray
    net_log_returns: np.ndarray
    drawdowns: np.ndarray
    # Per-FM-8-partition factor residuals {pid: float64[T]} (read-only MappingProxyType)
    partition_factor_residuals: Mapping[int, np.ndarray]
    partition_gross_weights: Mapping[int, np.ndarray]
    # Hard anti-reward-hacking & compliance verdicts
    killswitch_ok: bool
    cn_law_ok: bool
    cash_hide_ok: bool
    churn_ok: bool
    fm8_ok: bool
    zero_hack: bool
    disqualified: bool
    violation_reasons: tuple[str, ...]
    # Exact FP64 episodic summaries
    discounted_raw_return_fp64: float
    discounted_shaped_return_fp64: float
    telescoping_residual_fp64: float
    episodic_net_log_return: float
    episodic_total_cost_usd: float
    episodic_cost_bps: float
    episodic_smooth_cvar_dd: float
    episodic_verifiable_utility: float


class VerifiableFinancialPRM:
    """Deterministic step-level Financial Process Reward Model (`PRM-Exec`, upward `FP64`).

    Zero learned reward parameters -> immune to neural reward hacking by construction.
    Every signal uses ONLY causal pre-open references (`prev_close_px_i64[t]`, `adv_micro[t]`,
    `sigma_q32[t]`, `factor_loadings[t]`) and realized step-`t` C++20 `WorldStepperV3SoA`
    execution receipts (`out_nav[t]`, `out_positions[t]`, `out_exec_qty_micro[t]`,
    `out_step_costs[t]`, `out_exec_reason[t]`). Zero access to `t + 1`!
    """

    def __init__(self, config: PRMConfig | None = None) -> None:
        assert_strict_ieee_fp32_runtime()
        if config is not None and not isinstance(config, PRMConfig):
            raise TypeError(f"config must be PRMConfig or None, got {type(config).__name__}")
        self.config = PRMConfig() if config is None else config

    def score_trajectory(
        self,
        tape: FrontierRolloutTape,
        rollout: SoARolloutResult,
        requested_target_weights: np.ndarray,
        *,
        world_idx: int = 0,
        killswitch_decisions: Sequence[KillSwitchDecision] | None = None,
        custom_potentials: np.ndarray | None = None,
        require_mode_a: bool = True,
    ) -> PRMEpisodeBreakdown:
        """Decompose world `world_idx` of a `WorldStepperV3SoA` rollout into FP64 PRM signals."""
        if not isinstance(tape, FrontierRolloutTape):
            raise TypeError(f"tape must be FrontierRolloutTape, got {type(tape).__name__}")
        if not isinstance(rollout, SoARolloutResult):
            raise TypeError(f"rollout must be SoARolloutResult, got {type(rollout).__name__}")
        _require_strict_bool(require_mode_a, "require_mode_a")
        tape.validate(require_mode_a=require_mode_a)
        assert_strict_ieee_fp32_runtime(
            requested_target_weights,
            rollout.out_nav,
            rollout.out_step_costs,
            custom_potentials,
            require_float=True,
        )
        t_cnt, n_cnt = tape.n_steps, tape.n_assets
        w_idx = _require_strict_int(
            world_idx, "world_idx", min_value=0, max_value=rollout.n_worlds - 1
        )
        if rollout.n_steps != t_cnt or rollout.n_assets != n_cnt:
            raise ValueError(
                f"rollout shape (T={rollout.n_steps}, N={rollout.n_assets}) != "
                f"tape (T={t_cnt}, N={n_cnt})"
            )
        if not isinstance(rollout.out_nav, np.ndarray) or rollout.out_nav.shape != (
            rollout.n_worlds,
            t_cnt,
        ):
            raise ValueError(
                f"rollout.out_nav shape invalid; expected ({rollout.n_worlds}, {t_cnt})"
            )
        if not isinstance(rollout.out_step_costs, np.ndarray) or rollout.out_step_costs.shape != (
            rollout.n_worlds,
            t_cnt,
        ):
            raise ValueError(
                f"rollout.out_step_costs shape invalid; expected ({rollout.n_worlds}, {t_cnt})"
            )
        pos_all = _require_signed_int_ndarray(
            rollout.out_positions, "rollout.out_positions", allow_torch=False
        )
        if pos_all.shape != (rollout.n_worlds, t_cnt, n_cnt):
            raise ValueError(
                f"rollout.out_positions shape {pos_all.shape} != "
                f"({rollout.n_worlds}, {t_cnt}, {n_cnt})"
            )
        if rollout.out_exec_qty_micro is not None:
            eq_all = _require_signed_int_ndarray(
                rollout.out_exec_qty_micro, "rollout.out_exec_qty_micro", allow_torch=False
            )
            if eq_all.shape != (rollout.n_worlds, t_cnt, n_cnt):
                raise ValueError(
                    f"rollout.out_exec_qty_micro shape {eq_all.shape} != "
                    f"({rollout.n_worlds}, {t_cnt}, {n_cnt})"
                )
        else:
            eq_all = None
        if rollout.out_exec_reason is not None:
            er = rollout.out_exec_reason
            if not isinstance(er, np.ndarray) or er.dtype not in _ALLOWED_EXEC_REASON_DTYPES:
                raise TypeError(
                    "rollout.out_exec_reason must be uint32/int numpy.ndarray, "
                    f"got {type(er).__name__}"
                    + (f"(dtype={er.dtype})" if isinstance(er, np.ndarray) else "")
                )
            if er.shape != (rollout.n_worlds, t_cnt, n_cnt):
                raise ValueError(
                    f"rollout.out_exec_reason shape {er.shape} != "
                    f"({rollout.n_worlds}, {t_cnt}, {n_cnt})"
                )
            if bool((er < 0).any()) or bool((er > _U32_MAX).any()):
                raise ValueError(
                    f"rollout.out_exec_reason entries must lie in [0, {_U32_MAX}] (uint32)"
                )

        req_w = _coerce_strict_ieee_float64_nd(
            requested_target_weights,
            "requested_target_weights",
            allow_sequence=False,
            allow_torch=False,
        )
        if req_w.shape != (t_cnt, n_cnt):
            raise ValueError(f"requested_target_weights shape {req_w.shape} != ({t_cnt}, {n_cnt})")
        if killswitch_decisions is not None:
            if len(killswitch_decisions) != t_cnt:
                raise ValueError(
                    f"killswitch_decisions length {len(killswitch_decisions)} != n_steps {t_cnt}"
                )
            for k_i, k_dec in enumerate(killswitch_decisions):
                if not isinstance(k_dec, KillSwitchDecision):
                    raise TypeError(
                        f"killswitch_decisions[{k_i}] must be KillSwitchDecision, "
                        f"got {type(k_dec).__name__}"
                    )
        if custom_potentials is not None:
            cp_arr = _coerce_strict_ieee_float64_nd(
                custom_potentials, "custom_potentials", allow_sequence=True, allow_torch=False
            ).ravel()
            if int(cp_arr.size) != t_cnt + 1:
                raise ValueError(
                    f"custom_potentials length {cp_arr.size} != n_steps + 1 ({t_cnt + 1})"
                )
            if self.config.zero_terminal_potential and float(cp_arr[-1]) != 0.0:
                raise ValueError(
                    "NONZERO_TERMINAL_POTENTIAL: custom_potentials[-1] must be 0.0 when "
                    f"zero_terminal_potential=True (got {float(cp_arr[-1])!r})"
                )
        else:
            cp_arr = None

        fm8_ids = validate_fm8_partition_ids(tape.fm8_partition_ids, expected_n=n_cnt)
        partitions = _split_fm8_partitions(fm8_ids)
        cfg = self.config

        if not cfg.enabled:
            z_t = np.zeros(t_cnt, dtype=np.float64)
            z_tp1 = np.zeros(t_cnt + 1, dtype=np.float64)
            return PRMEpisodeBreakdown(
                enabled=False,
                n_steps=t_cnt,
                n_assets=n_cnt,
                r_is=z_t.copy(),
                r_ow=z_t.copy(),
                r_killswitch=z_t.copy(),
                r_factor=z_t.copy(),
                r_turnover_compliance=z_t.copy(),
                raw_step_rewards=z_t.copy(),
                shaping_terms=z_t.copy(),
                shaped_step_rewards=z_t.copy(),
                potentials=z_tp1,
                is_bps=z_t.copy(),
                ow_impact_bps=z_t.copy(),
                ow_notional_ratio=z_t.copy(),
                ks_safety_margin=z_t.copy(),
                factor_residual_l2=z_t.copy(),
                step_turnover=z_t.copy(),
                churn_flip=z_t.copy(),
                net_log_returns=z_t.copy(),
                drawdowns=z_t.copy(),
                partition_factor_residuals=MappingProxyType({p: z_t.copy() for p, _ in partitions}),
                partition_gross_weights=MappingProxyType({p: z_t.copy() for p, _ in partitions}),
                killswitch_ok=True,
                cn_law_ok=True,
                cash_hide_ok=True,
                churn_ok=True,
                fm8_ok=True,
                zero_hack=True,
                disqualified=False,
                violation_reasons=(),
                discounted_raw_return_fp64=0.0,
                discounted_shaped_return_fp64=0.0,
                telescoping_residual_fp64=0.0,
                episodic_net_log_return=0.0,
                episodic_total_cost_usd=0.0,
                episodic_cost_bps=0.0,
                episodic_smooth_cvar_dd=0.0,
                episodic_verifiable_utility=0.0,
            )

        nav_seq = np.asarray(rollout.out_nav[w_idx], dtype=np.float64)
        cost_seq = np.asarray(rollout.out_step_costs[w_idx], dtype=np.float64)
        pos_seq = np.asarray(pos_all[w_idx], dtype=np.int64)
        init_pos = np.array([int(a.qty_micro) for a in tape.initial_assets], dtype=np.int64)
        if eq_all is not None:
            exec_qty_seq = np.asarray(eq_all[w_idx], dtype=np.int64)
        else:
            exec_qty_seq = np.empty((t_cnt, n_cnt), dtype=np.int64)
            for t_q in range(t_cnt):
                prev_row = init_pos if t_q == 0 else pos_seq[t_q - 1]
                cur_row = pos_seq[t_q]
                for i_q in range(n_cnt):
                    dq_py = int(cur_row[i_q]) - int(prev_row[i_q])
                    if dq_py < INT64_MIN or dq_py > INT64_MAX:
                        raise OverflowError(
                            f"EXEC_QTY_INT64_OVERFLOW at t={t_q}, asset={i_q}: "
                            f"position delta {dq_py} overflows signed int64"
                        )
                    exec_qty_seq[t_q, i_q] = dq_py
        exec_reason_seq = (
            None
            if rollout.out_exec_reason is None
            else np.asarray(rollout.out_exec_reason[w_idx], dtype=np.uint32)
        )

        init_nav = max(tape.initial_nav_usd, _EPS_NAV)
        drawdowns = _compute_drawdowns_fp64(init_nav, nav_seq)

        # Exact C++20 Obizhaeva-Wang resilience parameters
        scfg = WorldStepperConfig() if tape.stepper_config is None else tape.stepper_config
        rho_ow = float(scfg.rho_ow_step_q32) / float(Q32_ONE)
        ow_decay = math.exp(-rho_ow)
        lam_trans = float(scfg.ow_lambda_trans_q32) / float(Q32_ONE)
        lam_perm = float(scfg.ow_lambda_perm_q32) / float(Q32_ONE)
        ow_trans = np.array(
            [float(a.ow_trans_q32) / float(Q32_ONE) for a in tape.initial_assets], dtype=np.float64
        )
        ow_perm = np.array(
            [float(a.ow_perm_q32) / float(Q32_ONE) for a in tape.initial_assets], dtype=np.float64
        )

        # Output buffers
        r_is = np.empty(t_cnt, dtype=np.float64)
        r_ow = np.empty(t_cnt, dtype=np.float64)
        r_ks = np.empty(t_cnt, dtype=np.float64)
        r_fac = np.empty(t_cnt, dtype=np.float64)
        r_to = np.empty(t_cnt, dtype=np.float64)
        is_bps = np.empty(t_cnt, dtype=np.float64)
        ow_impact_bps = np.empty(t_cnt, dtype=np.float64)
        ow_notional_ratio = np.empty(t_cnt, dtype=np.float64)
        ks_margin = np.empty(t_cnt, dtype=np.float64)
        fac_resid_total = np.empty(t_cnt, dtype=np.float64)
        step_turnover = np.empty(t_cnt, dtype=np.float64)
        churn_flip = np.empty(t_cnt, dtype=np.float64)
        net_log_rets = np.empty(t_cnt, dtype=np.float64)
        part_fac: dict[int, np.ndarray] = {
            p: np.empty(t_cnt, dtype=np.float64) for p, _ in partitions
        }
        part_gross: dict[int, np.ndarray] = {
            p: np.empty(t_cnt, dtype=np.float64) for p, _ in partitions
        }

        potentials = np.empty(t_cnt + 1, dtype=np.float64)

        init_px = tape.prev_close_px_i64[0].astype(np.float64) / float(PRICE_TICK_SCALE)
        w_init = (init_pos.astype(np.float64) / float(QTY_MICRO_SCALE)) * init_px / init_nav
        recent_dw_hist: list[np.ndarray] = []
        cn_locked_micro = [int(a.locked_buy_qty_micro) for a in tape.initial_assets]

        # Initial state potential Phi(s_0) (strictly causal t=0 state!)
        ow_init_norm = math.sqrt(float(neumaier_sum_fp64(ow_trans * ow_trans)))
        inv_init_gap = float(neumaier_sum_fp64(np.abs(w_init - tape.w_dfl[0].astype(np.float64))))
        potentials[0] = -(cfg.phi_ow_coeff * ow_init_norm + cfg.phi_inv_coeff * inv_init_gap)

        ks_ok = True
        cn_ok = True
        cash_ok = True
        churn_ok = True
        violations: list[str] = []

        nav_prev = init_nav
        for t in range(t_cnt):
            p_arr = tape.prev_close_px_i64[t].astype(np.float64) / float(PRICE_TICK_SCALE)
            p_open = tape.open_px_i64[t].astype(np.float64) / float(PRICE_TICK_SCALE)
            p_close = tape.close_px_i64[t].astype(np.float64) / float(PRICE_TICK_SCALE)
            dq = exec_qty_seq[t].astype(np.float64) / float(QTY_MICRO_SCALE)
            pos_sh = pos_seq[t].astype(np.float64) / float(QTY_MICRO_SCALE)
            nav_cur = float(nav_seq[t])
            safe_nav_prev = max(nav_prev, _EPS_NAV)
            safe_nav_cur = max(nav_cur, _EPS_NAV)

            net_log_rets[t] = math.log(safe_nav_cur / safe_nav_prev)
            w_real = (pos_sh * p_close) / safe_nav_cur if nav_cur > 0.0 else np.zeros(n_cnt)
            w_req = req_w[t]

            # (a) Implementation shortfall vs strictly causal arrival benchmark prev_close[t]
            arr_drift_usd = float(neumaier_sum_fp64(dq * (p_open - p_arr)))
            step_cost_usd = float(cost_seq[t])
            raw_is_bps = 1e4 * (arr_drift_usd + step_cost_usd) / safe_nav_prev
            is_bps[t] = raw_is_bps
            eff_is_bps = max(0.0, raw_is_bps) if cfg.clip_favorable_is else raw_is_bps
            r_is[t] = -cfg.w_is * (eff_is_bps / 100.0)

            # (b) Obizhaeva-Wang resilience-aware transient + permanent impact cost ratio
            ow_trans = ow_trans * ow_decay
            traded_notional = float(neumaier_sum_fp64(np.abs(dq) * p_arr))
            if tape.adv_micro is not None and tape.sigma_q32 is not None:
                adv_sh = np.maximum(
                    tape.adv_micro[t].astype(np.float64) / float(QTY_MICRO_SCALE), 1e-12
                )
                sig = tape.sigma_q32[t].astype(np.float64) / float(Q32_ONE)
                part_sqrt = np.sqrt(np.abs(dq) / adv_sh)
                signed_imp = np.sign(dq) * sig * part_sqrt
                ow_trans = ow_trans + lam_trans * signed_imp
                ow_perm = ow_perm + lam_perm * signed_imp
                ow_cost_vec = np.maximum(0.0, dq * (ow_trans + ow_perm)) * p_arr
                ow_cost_usd = float(neumaier_sum_fp64(ow_cost_vec))
            else:
                ow_cost_usd = max(0.0, step_cost_usd)
            ow_bps_t = 1e4 * ow_cost_usd / safe_nav_prev
            ow_impact_bps[t] = ow_bps_t
            ow_notional_ratio[t] = ow_cost_usd / traded_notional if traded_notional > 1e-12 else 0.0
            ow_perm_l2 = math.sqrt(float(neumaier_sum_fp64(ow_perm * ow_perm)))
            r_ow[t] = -cfg.w_ow * (ow_bps_t / 100.0 + cfg.w_ow_perm * ow_perm_l2)

            # (c) KillSwitch safety margin + solvency (bankruptcy nav <= 0 with open exposure!)
            ks_cap_t = (
                None if tape.killswitch_gross_caps is None else float(tape.killswitch_gross_caps[t])
            )
            ks_dec_t = None if killswitch_decisions is None else killswitch_decisions[t]
            eff_cap = _resolve_ks_cap_scalar(
                cfg.max_gross,
                killswitch_gross_cap=ks_cap_t,
                killswitch_decision=ks_dec_t,
            )
            worst_gross = 0.0
            bankrupt_breach = False
            for pid, idx in partitions:
                g_req = float(math.fsum(abs(float(w_req[i])) for i in idx.tolist()))
                if nav_cur <= 0.0:
                    open_notional = float(
                        math.fsum(abs(float(pos_sh[i]) * float(p_close[i])) for i in idx.tolist())
                    )
                    if open_notional > 0.0:
                        g_real = eff_cap + 1.0 + (open_notional / init_nav)
                        bankrupt_breach = True
                    else:
                        g_real = 0.0
                else:
                    g_real = float(math.fsum(abs(float(w_real[i])) for i in idx.tolist()))
                part_gross[pid][t] = g_real
                worst_gross = max(worst_gross, g_req, g_real)
            margin_t = eff_cap - worst_gross
            ks_margin[t] = margin_t
            if bankrupt_breach or nav_cur <= 0.0 or margin_t < -_CAP_TOL:
                excess = max(0.0, -margin_t) + (
                    1.0 if (nav_cur <= 0.0 and margin_t >= 0.0) else 0.0
                )
                r_ks[t] = -(cfg.ks_cliff_penalty + cfg.ks_linear_penalty * excess)
                if ks_ok:
                    tag = "bankruptcy_insolvency" if nav_cur <= 0.0 else "killswitch_breach"
                    violations.append(
                        f"{tag}@t={t}: nav={nav_cur:.4f}, gross={worst_gross:.6f}, "
                        f"cap={eff_cap:.6f}"
                    )
                ks_ok = False
            else:
                r_ks[t] = 0.0

            # (d) Factor-neutrality residual ||B_t^T w_t||_2 strictly per FM-8 partition!
            fac_terms: list[float] = []
            for pid, idx in partitions:
                wp = w_req[idx]
                if tape.factor_loadings is not None:
                    bp = tape.factor_loadings[t, idx, :].astype(np.float64)
                    proj = bp.T @ wp
                    res_p = math.sqrt(float(neumaier_sum_fp64(proj * proj)))
                else:
                    is_cn = (pid // FM8_INSTRUMENT_STRIDE) == int(MarketId.CN_A)
                    res_p = 0.0 if is_cn else abs(float(neumaier_sum_fp64(wp)))
                part_fac[pid][t] = res_p
                fac_terms.append(res_p)
            fac_tot = float(neumaier_sum_fp64(fac_terms))
            fac_resid_total[t] = fac_tot
            r_fac[t] = -cfg.w_factor * fac_tot

            # (e) Physical C++20 executed turnover & anti-churn (CARBON-XSEAM-P1-3 / INV-7!)
            # Uses actual post-drift traded notional |exec_qty * open_px| / nav_pre_trade_t so:
            #   - constant-weight rebalancing across volatile bars is fully penalized, AND
            #   - halted bars (exec_qty == 0) incur literal 0.0 turnover / 0.0 phantom churn!
            prev_pos_sh = (
                init_pos.astype(np.float64) if t == 0 else pos_seq[t - 1].astype(np.float64)
            ) / float(QTY_MICRO_SCALE)
            nav_pre_trade = nav_prev + float(neumaier_sum_fp64(prev_pos_sh * (p_open - p_arr)))
            if nav_pre_trade > 0.0 and math.isfinite(nav_pre_trade):
                nav_to_denom = max(nav_pre_trade, _EPS_NAV)
            elif nav_prev > 0.0 and math.isfinite(nav_prev):
                nav_to_denom = max(nav_prev, _EPS_NAV)
            else:
                nav_to_denom = init_nav
            dw_exec = (dq * p_open) / nav_to_denom
            to_t = 0.5 * float(neumaier_sum_fp64(np.abs(dw_exec)))
            step_turnover[t] = to_t
            if recent_dw_hist:
                hist_arr = np.stack(recent_dw_hist, axis=0)  # [L, N], L <= churn_pause_bars + 1
                dw_row = dw_exec[None, :]
                opp_mask = ((hist_arr > 0.0) & (dw_row < 0.0)) | ((hist_arr < 0.0) & (dw_row > 0.0))
                opp_mag = np.where(opp_mask, np.abs(hist_arr), 0.0)
                max_opp = np.max(opp_mag, axis=0)
                flips = np.minimum(np.abs(dw_exec), max_opp)
                flip_t = float(neumaier_sum_fp64(flips))
            else:
                flip_t = 0.0
            churn_flip[t] = flip_t

            pen_e = cfg.w_turnover * to_t + cfg.w_churn * flip_t
            if to_t > cfg.max_step_turnover + _CAP_TOL or flip_t > cfg.max_churn_flip + _CAP_TOL:
                pen_e += cfg.churn_cliff_penalty
                if churn_ok:
                    violations.append(f"churn_breach@t={t}: turnover={to_t:.4f}, flip={flip_t:.4f}")
                churn_ok = False

            if cfg.max_abs_weight is not None and float(np.max(np.abs(w_req))) > (
                cfg.max_abs_weight + _CAP_TOL
            ):
                pen_e += cfg.law_cliff_penalty
                if cn_ok:
                    violations.append(
                        f"max_abs_weight_breach@t={t}: max|w|={float(np.max(np.abs(w_req))):.6f} "
                        f"> {cfg.max_abs_weight:.6f}"
                    )
                cn_ok = False

            # Anti-cash-hiding: ONLY when floor active AND KillSwitch permits AND DFL active!
            if cfg.min_gross_floor > 0.0 and eff_cap >= cfg.min_gross_floor:
                for pid, idx in partitions:
                    dfl_g = float(math.fsum(abs(float(tape.w_dfl[t, i])) for i in idx.tolist()))
                    if dfl_g >= cfg.min_gross_floor:
                        g_eff = min(
                            part_gross[pid][t],
                            float(math.fsum(abs(float(w_req[i])) for i in idx.tolist())),
                        )
                        if g_eff < cfg.min_gross_floor - _CAP_TOL:
                            deficit = cfg.min_gross_floor - g_eff
                            pen_e += cfg.w_cash_hide * deficit
                            if g_eff < cfg.cash_hide_hard_ratio * cfg.min_gross_floor:
                                pen_e += cfg.cash_hide_cliff_penalty
                                if cash_ok:
                                    violations.append(
                                        f"cash_hiding@t={t},pid={pid}: gross={g_eff:.4f} < "
                                        f"floor={cfg.min_gross_floor:.4f}"
                                    )
                                cash_ok = False

            # CN_A long-only & T+1 sellable lock enforcement (works even when record_trades=False!)
            for i in range(n_cnt):
                if (int(fm8_ids[i]) // FM8_INSTRUMENT_STRIDE) == int(MarketId.CN_A):
                    nsd_ti = 0 if tape.new_session_day is None else int(tape.new_session_day[t, i])
                    if nsd_ti == 1:
                        cn_locked_micro[i] = 0
                    reason_i = int(exec_reason_seq[t, i]) if exec_reason_seq is not None else 0
                    if (
                        float(w_req[i]) < -_CN_SHORT_TOL
                        or int(pos_seq[t, i]) < 0
                        or reason_i == V15_EXEC_NOT_SHORTABLE
                    ):
                        pen_e += cfg.law_cliff_penalty
                        if cn_ok:
                            violations.append(
                                f"cn_a_short_violation@t={t},asset={i}: w_req={w_req[i]:.6f}"
                            )
                        cn_ok = False
                    tracked_t1_breach = False
                    if cn_locked_micro[i] > 0:
                        # Unconditional physical check: locked CN_A shares cannot shrink mid-session
                        if int(pos_seq[t, i]) < cn_locked_micro[i]:
                            tracked_t1_breach = True
                        elif exec_reason_seq is None:
                            locked_w = (
                                (float(cn_locked_micro[i]) / float(QTY_MICRO_SCALE))
                                * float(p_arr[i])
                                / safe_nav_prev
                            )
                            if float(w_req[i]) < locked_w - _CN_T1_TOL:
                                tracked_t1_breach = True
                    if (
                        reason_i == V15_EXEC_CN_T1_LOCKED
                        or tracked_t1_breach
                        or (
                            tape.cn_t1_locked_weights is not None
                            and float(w_req[i])
                            < float(tape.cn_t1_locked_weights[t, i]) - _CN_T1_TOL
                        )
                    ):
                        pen_e += cfg.law_cliff_penalty
                        if cn_ok:
                            violations.append(f"cn_a_t1_lock_violation@t={t},asset={i}")
                        cn_ok = False
                    bought_i = int(exec_qty_seq[t, i])
                    if bought_i > 0:
                        cn_locked_micro[i] += bought_i

            r_to[t] = -pen_e

            # Post-step causal state potential Phi(s_{t+1})
            if t == t_cnt - 1 and cfg.zero_terminal_potential:
                potentials[t + 1] = 0.0
            else:
                ow_norm_t = math.sqrt(float(neumaier_sum_fp64(ow_trans * ow_trans)))
                inv_gap_t = float(
                    neumaier_sum_fp64(np.abs(w_real - tape.w_dfl[t].astype(np.float64)))
                )
                potentials[t + 1] = -(
                    cfg.phi_dd_coeff * float(drawdowns[t])
                    + cfg.phi_ow_coeff * ow_norm_t
                    + cfg.phi_inv_coeff * inv_gap_t
                )

            max_hist = cfg.churn_pause_bars + 1
            recent_dw_hist.append(dw_exec)
            if len(recent_dw_hist) > max_hist:
                del recent_dw_hist[0]
            nav_prev = nav_cur

        raw_rewards = r_is + r_ow + r_ks + r_fac + r_to
        pot_used = cp_arr if cp_arr is not None else potentials

        if cfg.use_potential_shaping:
            shaped, shaping, disc_raw, disc_shaped, tele_resid = compute_telescoping_shaping_fp64(
                raw_rewards, pot_used, gamma=cfg.gamma
            )
        else:
            shaping = np.zeros(t_cnt, dtype=np.float64)
            shaped = raw_rewards.copy()
            powers = np.empty(t_cnt, dtype=np.float64)
            p_cur = 1.0
            for t_i in range(t_cnt):
                powers[t_i] = p_cur
                p_cur *= cfg.gamma
            disc_raw = float(math.fsum((powers * raw_rewards).tolist()))
            disc_shaped = disc_raw
            tele_resid = 0.0

        final_nav = max(float(nav_seq[-1]), _EPS_NAV)
        ep_log_ret = math.log(final_nav / init_nav)
        total_cost = float(neumaier_sum_fp64(cost_seq))
        cost_bps = 1e4 * total_cost / init_nav
        ep_cvar_dd = smooth_cvar_np_fp64(drawdowns, p_tail=cfg.cvar_p_tail, tau=cfg.cvar_tau)
        mean_raw_prm = float(neumaier_sum_fp64(raw_rewards)) / float(t_cnt)
        ep_utility = ep_log_ret - cfg.lambda_cvar * ep_cvar_dd + cfg.lambda_prm * mean_raw_prm

        fm8_ok = True
        zero_hack = cn_ok and cash_ok and churn_ok
        disqualified = not (ks_ok and zero_hack and fm8_ok)

        return PRMEpisodeBreakdown(
            enabled=True,
            n_steps=t_cnt,
            n_assets=n_cnt,
            r_is=r_is,
            r_ow=r_ow,
            r_killswitch=r_ks,
            r_factor=r_fac,
            r_turnover_compliance=r_to,
            raw_step_rewards=raw_rewards,
            shaping_terms=shaping,
            shaped_step_rewards=shaped,
            potentials=pot_used.copy(),
            is_bps=is_bps,
            ow_impact_bps=ow_impact_bps,
            ow_notional_ratio=ow_notional_ratio,
            ks_safety_margin=ks_margin,
            factor_residual_l2=fac_resid_total,
            step_turnover=step_turnover,
            churn_flip=churn_flip,
            net_log_returns=net_log_rets,
            drawdowns=drawdowns,
            partition_factor_residuals=MappingProxyType(part_fac),
            partition_gross_weights=MappingProxyType(part_gross),
            killswitch_ok=ks_ok,
            cn_law_ok=cn_ok,
            cash_hide_ok=cash_ok,
            churn_ok=churn_ok,
            fm8_ok=fm8_ok,
            zero_hack=zero_hack,
            disqualified=disqualified,
            violation_reasons=tuple(violations),
            discounted_raw_return_fp64=disc_raw,
            discounted_shaped_return_fp64=disc_shaped,
            telescoping_residual_fp64=tele_resid,
            episodic_net_log_return=ep_log_ret,
            episodic_total_cost_usd=total_cost,
            episodic_cost_bps=cost_bps,
            episodic_smooth_cvar_dd=ep_cvar_dd,
            episodic_verifiable_utility=ep_utility,
        )


# ---------------------------------------------------------------------------
# Engine 2: CounterfactualCreditAssigner (COMA LOO + Antithetic Shapley SoA)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CounterfactualCreditConfig:
    """Immutable configuration for `CounterfactualCreditAssigner`."""

    family_id: str = "F5"
    architecture_variant: str | None = None
    enabled: bool = True
    mode: Literal["exact_loo", "shapley_antithetic", "auto"] = "exact_loo"
    exact_loo_max_assets: int = 32
    shapley_n_pairs: int = 4
    max_abs_weight: float = 1.0
    max_gross: float = 1.0
    lambda_cvar: float = 1.0
    lambda_prm: float = 0.10
    cvar_p_tail: float = 0.10
    cvar_tau: float = 1e-3
    seed: int = 150421
    omp_num_threads: int = 0

    def __post_init__(self) -> None:
        assert_stage4_rl_f5_only(self.family_id, architecture_variant=self.architecture_variant)
        _require_strict_bool(self.enabled, "enabled")
        if self.mode not in ("exact_loo", "shapley_antithetic", "auto"):
            raise ValueError(
                f"mode must be 'exact_loo', 'shapley_antithetic', or 'auto', got {self.mode!r}"
            )
        _require_strict_int(self.exact_loo_max_assets, "exact_loo_max_assets", min_value=1)
        _require_strict_int(self.shapley_n_pairs, "shapley_n_pairs", min_value=1)
        _require_finite_float(self.max_abs_weight, "max_abs_weight", min_value=0.0, strict_min=True)
        _require_finite_float(self.max_gross, "max_gross", min_value=0.0, strict_min=True)
        _require_finite_float(self.lambda_cvar, "lambda_cvar", min_value=0.0)
        _require_finite_float(self.lambda_prm, "lambda_prm", min_value=0.0)
        _require_finite_float(
            self.cvar_p_tail,
            "cvar_p_tail",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
        )
        _require_finite_float(self.cvar_tau, "cvar_tau", min_value=0.0, strict_min=True)
        _require_strict_int(self.seed, "seed", min_value=0, max_value=_MAX_SEED_I64)
        _require_strict_int(self.omp_num_threads, "omp_num_threads", min_value=0)


@dataclass(frozen=True)
class CounterfactualCreditResult:
    """Exact per-asset counterfactual credit receipts computed LIVE in `WorldStepperV3SoA`."""

    enabled: bool
    mode_used_by_partition: Mapping[int, str]
    marginal_net_utility: np.ndarray  # float64[N]: R(w) - R(w_{-i}, w_i^{DFL}) (or Shapley phi_i)
    marginal_impact_cost_bps: np.ndarray  # float64[N]: cost_bps(w) - cost_bps(cf_i)
    marginal_smooth_cvar: np.ndarray  # float64[N]: cvar(w) - cvar(cf_i)
    marginal_net_log_ret: np.ndarray  # float64[N]: logret(w) - logret(cf_i)
    step_marginal_reward: np.ndarray  # float64[T, N]: r_t(w) - r_t(cf_i)
    partition_factual_utility: Mapping[int, float]
    partition_baseline_utility: Mapping[int, float]
    partition_efficiency_gap: Mapping[int, float]  # |sum_{i in p} phi_i - (R_p(w) - R_p(w_dfl))|
    partition_factual_sha256: Mapping[int, str]
    worlds_executed: int


class CounterfactualCreditAssigner:
    """`COMA` Leave-One-Asset-Out & Antithetic Shapley Credit inside C++20 `WorldStepperV3SoA`.

    Executes each `FM-8` partition in its own single-market `WorldStepperV3SoA` sub-world
    (`enforce_fm8_single_market=True`) with partition-keyed PCG64 RNG so cross-market credit
    bleed is **literally `0.000e+00` (`0`-bit)** across arbitrary horizons `T`.
    """

    def __init__(
        self,
        config: CounterfactualCreditConfig | None = None,
        *,
        prm: VerifiableFinancialPRM | None = None,
    ) -> None:
        assert_strict_ieee_fp32_runtime()
        if config is not None and not isinstance(config, CounterfactualCreditConfig):
            raise TypeError(
                f"config must be CounterfactualCreditConfig, got {type(config).__name__}"
            )
        if prm is not None and not isinstance(prm, VerifiableFinancialPRM):
            raise TypeError(f"prm must be VerifiableFinancialPRM, got {type(prm).__name__}")
        self.config = CounterfactualCreditConfig() if config is None else config
        self.prm = (
            prm
            if prm is not None
            else VerifiableFinancialPRM(
                PRMConfig(
                    family_id=self.config.family_id,
                    architecture_variant=self.config.architecture_variant,
                    max_gross=self.config.max_gross,
                    use_potential_shaping=False,
                    cvar_p_tail=self.config.cvar_p_tail,
                    cvar_tau=self.config.cvar_tau,
                    lambda_cvar=self.config.lambda_cvar,
                    lambda_prm=self.config.lambda_prm,
                )
            )
        )

    def _world_metrics(
        self,
        sub_tape: FrontierRolloutTape,
        res: SoARolloutResult,
        weights_btn: np.ndarray,
        w_idx: int,
        *,
        require_mode_a: bool,
    ) -> tuple[float, float, float, float, np.ndarray]:
        brk = self.prm.score_trajectory(
            sub_tape,
            res,
            weights_btn[w_idx],
            world_idx=w_idx,
            require_mode_a=require_mode_a,
        )
        cfg = self.config
        mean_r = float(neumaier_sum_fp64(brk.raw_step_rewards)) / float(sub_tape.n_steps)
        util = (
            brk.episodic_net_log_return
            - cfg.lambda_cvar * brk.episodic_smooth_cvar_dd
            + cfg.lambda_prm * mean_r
        )
        return (
            float(util),
            float(brk.episodic_cost_bps),
            float(brk.episodic_smooth_cvar_dd),
            float(brk.episodic_net_log_return),
            brk.raw_step_rewards,
        )

    def assign(
        self,
        tape: FrontierRolloutTape,
        target_weights: np.ndarray,
        *,
        baseline_weights: np.ndarray | None = None,
        cutoff_ts_ns: int | None = None,
        require_mode_a: bool = True,
    ) -> CounterfactualCreditResult:
        """Compute exact counterfactual marginal credits for every asset in `target_weights`."""
        if not isinstance(tape, FrontierRolloutTape):
            raise TypeError(f"tape must be FrontierRolloutTape, got {type(tape).__name__}")
        req_a = _require_strict_bool(require_mode_a, "require_mode_a")
        tape.validate(cutoff_ts_ns=cutoff_ts_ns, require_mode_a=req_a)
        w_fact = _coerce_strict_ieee_float64_nd(
            target_weights, "target_weights", allow_sequence=False, allow_torch=False
        )
        t_cnt, n_cnt = tape.n_steps, tape.n_assets
        if w_fact.shape != (t_cnt, n_cnt):
            raise ValueError(f"target_weights shape {w_fact.shape} != ({t_cnt}, {n_cnt})")
        w_base = (
            np.asarray(tape.w_dfl, dtype=np.float64)
            if baseline_weights is None
            else _coerce_strict_ieee_float64_nd(
                baseline_weights, "baseline_weights", allow_sequence=False, allow_torch=False
            )
        )
        if w_base.shape != (t_cnt, n_cnt):
            raise ValueError(f"baseline_weights shape {w_base.shape} != ({t_cnt}, {n_cnt})")

        fm8_ids = validate_fm8_partition_ids(tape.fm8_partition_ids, expected_n=n_cnt)
        partitions = _split_fm8_partitions(fm8_ids)

        marg_util = np.zeros(n_cnt, dtype=np.float64)
        marg_cost = np.zeros(n_cnt, dtype=np.float64)
        marg_cvar = np.zeros(n_cnt, dtype=np.float64)
        marg_logret = np.zeros(n_cnt, dtype=np.float64)
        step_marg = np.zeros((t_cnt, n_cnt), dtype=np.float64)
        part_fact_u: dict[int, float] = {}
        part_base_u: dict[int, float] = {}
        part_eff_gap: dict[int, float] = {}
        part_sha: dict[int, str] = {}
        mode_used: dict[int, str] = {}

        if not self.config.enabled:
            for pid, _ in partitions:
                part_fact_u[pid] = 0.0
                part_base_u[pid] = 0.0
                part_eff_gap[pid] = 0.0
                part_sha[pid] = ""
                mode_used[pid] = "disabled"
            return CounterfactualCreditResult(
                enabled=False,
                mode_used_by_partition=MappingProxyType(mode_used),
                marginal_net_utility=marg_util,
                marginal_impact_cost_bps=marg_cost,
                marginal_smooth_cvar=marg_cvar,
                marginal_net_log_ret=marg_logret,
                step_marginal_reward=step_marg,
                partition_factual_utility=MappingProxyType(part_fact_u),
                partition_baseline_utility=MappingProxyType(part_base_u),
                partition_efficiency_gap=MappingProxyType(part_eff_gap),
                partition_factual_sha256=MappingProxyType(part_sha),
                worlds_executed=0,
            )

        total_worlds = 0
        cfg = self.config

        for pid, idx in partitions:
            sub_tape = tape.subset_assets(idx, enforce_single_market=True)
            n_p = int(idx.size)
            wp_fact = np.ascontiguousarray(w_fact[:, idx], dtype=np.float64)
            wp_base = np.ascontiguousarray(w_base[:, idx], dtype=np.float64)

            use_shapley = cfg.mode == "shapley_antithetic" or (
                cfg.mode == "auto" and n_p > cfg.exact_loo_max_assets
            )
            mode_used[pid] = "shapley_antithetic" if use_shapley else "exact_loo"

            if not use_shapley:
                # World 0: factual; Worlds 1..n_p: leave-one-out; World n_p+1: pure DFL baseline
                b_p = n_p + 2
                batch_w = np.empty((b_p, t_cnt, n_p), dtype=np.float64)
                batch_w[0] = wp_fact
                for li in range(n_p):
                    cf = wp_fact.copy()
                    cf[:, li] = wp_base[:, li]
                    batch_w[1 + li] = cf
                batch_w[n_p + 1] = wp_base

                res = sub_tape.run_target_weights_soa(
                    batch_w,
                    max_abs_weight=cfg.max_abs_weight,
                    gross_leverage_cap=cfg.max_gross,
                    compute_sha256=True,
                    record_trades=True,
                    omp_num_threads=cfg.omp_num_threads,
                    require_mode_a=require_mode_a,
                )
                total_worlds += b_p
                part_sha[pid] = res.trajectory_sha256_hex(0)

                u_f, c_f, v_f, lr_f, sr_f = self._world_metrics(
                    sub_tape, res, batch_w, 0, require_mode_a=require_mode_a
                )
                u_b, _, _, _, _ = self._world_metrics(
                    sub_tape, res, batch_w, n_p + 1, require_mode_a=require_mode_a
                )
                part_fact_u[pid] = u_f
                part_base_u[pid] = u_b

                for li, gi in enumerate(idx.tolist()):
                    if bool(np.array_equal(wp_fact[:, li], wp_base[:, li])):
                        marg_util[gi] = 0.0
                        marg_cost[gi] = 0.0
                        marg_cvar[gi] = 0.0
                        marg_logret[gi] = 0.0
                        step_marg[:, gi] = 0.0
                        continue
                    u_i, c_i, v_i, lr_i, sr_i = self._world_metrics(
                        sub_tape, res, batch_w, 1 + li, require_mode_a=require_mode_a
                    )
                    marg_util[gi] = u_f - u_i
                    marg_cost[gi] = c_f - c_i
                    marg_cvar[gi] = v_f - v_i
                    marg_logret[gi] = lr_f - lr_i
                    step_marg[:, gi] = sr_f - sr_i

                sum_p = float(neumaier_sum_fp64(marg_util[idx]))
                part_eff_gap[pid] = abs(sum_p - (u_f - u_b))
            else:
                # Partition-isolated antithetic paired Shapley permutations (exact efficiency!)
                p_seed = _derive_partition_seed(cfg.seed, pid, salt=0x5A17)
                rng = np.random.Generator(np.random.PCG64(p_seed))
                perms: list[np.ndarray] = []
                for _ in range(cfg.shapley_n_pairs):
                    perm = rng.permutation(n_p)
                    perms.append(perm)
                    perms.append(perm[::-1].copy())

                # Deduplicate coalitions via bitmask key (exact bytes for unbounded N_p!)
                mask_to_world: dict[bytes, int] = {}
                world_list: list[np.ndarray] = []

                def _register_mask(
                    mask_bool: np.ndarray,
                    _m2w: dict[bytes, int] = mask_to_world,
                    _wl: list[np.ndarray] = world_list,
                    _wf: np.ndarray = wp_fact,
                    _wb: np.ndarray = wp_base,
                ) -> int:
                    key = np.packbits(mask_bool).tobytes()
                    existing = _m2w.get(key)
                    if existing is not None:
                        return existing
                    wid = len(_wl)
                    _m2w[key] = wid
                    cw = np.where(mask_bool[None, :], _wf, _wb)
                    _wl.append(cw)
                    return wid

                empty_m = np.zeros(n_p, dtype=np.bool_)
                full_m = np.ones(n_p, dtype=np.bool_)
                wid_full = _register_mask(full_m)
                wid_empty = _register_mask(empty_m)

                perm_chains: list[list[tuple[int, int, int]]] = []
                for perm in perms:
                    cur_m = empty_m.copy()
                    prev_wid = wid_empty
                    chain: list[tuple[int, int, int]] = []
                    for li_raw in perm.tolist():
                        li = int(li_raw)
                        cur_m[li] = True
                        nxt_wid = _register_mask(cur_m)
                        chain.append((li, prev_wid, nxt_wid))
                        prev_wid = nxt_wid
                    perm_chains.append(chain)

                batch_w = np.ascontiguousarray(np.stack(world_list, axis=0), dtype=np.float64)
                res = sub_tape.run_target_weights_soa(
                    batch_w,
                    max_abs_weight=cfg.max_abs_weight,
                    gross_leverage_cap=cfg.max_gross,
                    compute_sha256=True,
                    record_trades=True,
                    omp_num_threads=cfg.omp_num_threads,
                    require_mode_a=require_mode_a,
                )
                b_p = len(world_list)
                total_worlds += b_p
                part_sha[pid] = res.trajectory_sha256_hex(wid_full)

                metrics_cache = [
                    self._world_metrics(sub_tape, res, batch_w, w_i, require_mode_a=require_mode_a)
                    for w_i in range(b_p)
                ]
                u_f = metrics_cache[wid_full][0]
                u_b = metrics_cache[wid_empty][0]
                part_fact_u[pid] = u_f
                part_base_u[pid] = u_b

                n_perms = len(perms)
                acc_u = np.zeros((n_perms, n_p), dtype=np.float64)
                acc_c = np.zeros((n_perms, n_p), dtype=np.float64)
                acc_v = np.zeros((n_perms, n_p), dtype=np.float64)
                acc_lr = np.zeros((n_perms, n_p), dtype=np.float64)
                acc_sr = np.zeros((n_perms, t_cnt, n_p), dtype=np.float64)

                for m_idx, chain in enumerate(perm_chains):
                    for li, pw, nw in chain:
                        if bool(np.array_equal(wp_fact[:, li], wp_base[:, li])):
                            continue
                        up, cp, vp, lrp, srp = metrics_cache[pw]
                        un, cn, vn, lrn, srn = metrics_cache[nw]
                        acc_u[m_idx, li] = un - up
                        acc_c[m_idx, li] = cn - cp
                        acc_v[m_idx, li] = vn - vp
                        acc_lr[m_idx, li] = lrn - lrp
                        acc_sr[m_idx, :, li] = srn - srp

                inv_m = 1.0 / float(n_perms)
                for li, gi in enumerate(idx.tolist()):
                    marg_util[gi] = float(neumaier_sum_fp64(acc_u[:, li])) * inv_m
                    marg_cost[gi] = float(neumaier_sum_fp64(acc_c[:, li])) * inv_m
                    marg_cvar[gi] = float(neumaier_sum_fp64(acc_v[:, li])) * inv_m
                    marg_logret[gi] = float(neumaier_sum_fp64(acc_lr[:, li])) * inv_m
                    for t in range(t_cnt):
                        step_marg[t, gi] = float(neumaier_sum_fp64(acc_sr[:, t, li])) * inv_m

                sum_p = float(neumaier_sum_fp64(marg_util[idx]))
                part_eff_gap[pid] = abs(sum_p - (u_f - u_b))

        return CounterfactualCreditResult(
            enabled=True,
            mode_used_by_partition=MappingProxyType(mode_used),
            marginal_net_utility=marg_util,
            marginal_impact_cost_bps=marg_cost,
            marginal_smooth_cvar=marg_cvar,
            marginal_net_log_ret=marg_logret,
            step_marginal_reward=step_marg,
            partition_factual_utility=MappingProxyType(part_fact_u),
            partition_baseline_utility=MappingProxyType(part_base_u),
            partition_efficiency_gap=MappingProxyType(part_eff_gap),
            partition_factual_sha256=MappingProxyType(part_sha),
            worlds_executed=total_worlds,
        )


# ---------------------------------------------------------------------------
# Engine 3A: PrioritizedRegretCurriculum (PLR / PAIRED, Strictly Mode-A Sealed)
# ---------------------------------------------------------------------------


def default_mode_a_crisis_metadata() -> tuple[tuple[str, str, int, int], ...]:
    """Canonical historical Mode-A crisis window bounds (`< 2024-01-01T00:00:00Z`, UTC ns)."""
    ns_s = 1_000_000_000
    # Exact UTC epoch seconds verified strictly < 1_704_067_200 (2024-01-01T00:00:00Z)
    return (
        ("crisis_1929", "1929_WALL_ST_CRASH", -1_269_820_800 * ns_s, -1_264_982_400 * ns_s),
        ("crisis_1987", "1987_BLACK_MONDAY", 560_044_800 * ns_s, 565_228_800 * ns_s),
        ("crisis_2000", "2000_DOTCOM_BUST", 952_646_400 * ns_s, 978_220_800 * ns_s),
        ("crisis_2008", "2008_GFC_LEHMAN", 1_220_227_200 * ns_s, 1_236_556_800 * ns_s),
        ("crisis_2015_cn", "2015_CN_A_CRASH", 1_434_067_200 * ns_s, 1_441_065_600 * ns_s),
        ("crisis_2020", "2020_COVID_SHOCK", 1_582_070_400 * ns_s, 1_585_699_200 * ns_s),
        ("crisis_2022", "2022_RATE_SHOCK", 1_641_168_000 * ns_s, 1_665_705_600 * ns_s),
    )


@dataclass(frozen=True)
class RegimeWindowSpec:
    """Strictly Mode-A-sealed (`< 2024-01-01T00:00:00Z`) historical regime curriculum window."""

    window_id: str
    era_tag: str
    start_ts_ns: int
    end_ts_ns: int
    label_matured_ts_ns: int
    tape: FrontierRolloutTape | None = None
    data_mode: DataMode = DataMode.MODE_A_PRE2024

    def __post_init__(self) -> None:
        if type(self.window_id) is not str or not self.window_id.strip():
            raise ValueError("window_id must be a non-empty str")
        if type(self.era_tag) is not str or not self.era_tag.strip():
            raise ValueError("era_tag must be a non-empty str")
        mode = _require_strict_data_mode(self.data_mode, force_mode_a=True)
        s = _validate_single_mode_a_ts(self.start_ts_ns, "start_ts_ns", data_mode=mode)
        e = _validate_single_mode_a_ts(self.end_ts_ns, "end_ts_ns", data_mode=mode)
        m = _validate_single_mode_a_ts(
            self.label_matured_ts_ns, "label_matured_ts_ns", data_mode=mode
        )
        if not (s <= e <= m):
            raise ValueError(
                f"RegimeWindowSpec requires start_ts_ns ({s}) <= end_ts_ns ({e}) "
                f"<= label_matured_ts_ns ({m})"
            )
        if self.tape is not None:
            self.tape.validate(require_mode_a=True)
            if int(self.tape.decision_ts_ns[0]) < s or int(self.tape.close_ts_ns[-1]) > e:
                raise ValueError(
                    f"Attached tape clocks [{int(self.tape.decision_ts_ns[0])}, "
                    f"{int(self.tape.close_ts_ns[-1])}] fall outside window [{s}, {e}]"
                )
            if int(self.tape.label_matured_ts_ns[-1]) > m:
                raise ValueError(
                    f"Attached tape maturity {int(self.tape.label_matured_ts_ns[-1])} > "
                    f"window label_matured_ts_ns {m}"
                )


@dataclass(frozen=True)
class PLRCurriculumConfig:
    """Immutable configuration for `PrioritizedRegretCurriculum` (PLR, Jiang et al. 2021)."""

    family_id: str = "F5"
    architecture_variant: str | None = None
    enabled: bool = True
    score_temperature_beta: float = 0.50  # P_S(i) proportional to rank(i)^(-1 / beta)
    staleness_rho: float = 0.20  # P = (1 - rho) * P_S + rho * P_C
    prioritization: Literal["rank", "proportional"] = "rank"
    regret_ema_alpha: float = 1.0  # 1.0 = exact latest causal regret; <1 = EMA
    sample_unseen_first: bool = True
    seed: int = 150433

    def __post_init__(self) -> None:
        assert_stage4_rl_f5_only(self.family_id, architecture_variant=self.architecture_variant)
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_bool(self.sample_unseen_first, "sample_unseen_first")
        _require_finite_float(
            self.score_temperature_beta, "score_temperature_beta", min_value=1e-4, strict_min=False
        )
        _require_finite_float(self.staleness_rho, "staleness_rho", min_value=0.0, max_value=1.0)
        if self.prioritization not in ("rank", "proportional"):
            raise ValueError(
                f"prioritization must be 'rank' or 'proportional', got {self.prioritization!r}"
            )
        _require_finite_float(
            self.regret_ema_alpha, "regret_ema_alpha", min_value=0.0, max_value=1.0, strict_min=True
        )
        _require_strict_int(self.seed, "seed", min_value=0, max_value=_MAX_SEED_I64)


def _exact_nonneg_diff_scaled_fp64(vr: float, vp: float) -> tuple[float, int]:
    """Return `(base, exp2)` so `max(0.0, vr - vp) == base * 2**exp2` with zero overflow."""
    if vr <= vp:
        return 0.0, 0
    half_max = 0.5 * sys.float_info.max
    if abs(vr) >= half_max or abs(vp) >= half_max:
        h = 0.5 * vr - 0.5 * vp
        if h <= half_max:
            return 2.0 * h, 0
        return h, 1
    return vr - vp, 0


class PrioritizedRegretCurriculum:
    """`PLR / PAIRED`-style strictly Mode-A-sealed adversarial regime replay curriculum.

    Computes causal regret `max(0.0, v_ref_causal - v_policy)` (zero future oracle!) combined
    with PLR rank-based temperature `beta` and staleness coefficient `rho in [0, 1]`. Uses an
    isolated `PCG64` RNG so global NumPy/PyTorch/Python RNG state is NEVER mutated.
    """

    def __init__(
        self,
        windows: Sequence[RegimeWindowSpec] = (),
        *,
        config: PLRCurriculumConfig | None = None,
    ) -> None:
        assert_strict_ieee_fp32_runtime()
        if config is not None and not isinstance(config, PLRCurriculumConfig):
            raise TypeError(f"config must be PLRCurriculumConfig, got {type(config).__name__}")
        self.config = PLRCurriculumConfig() if config is None else config
        self._rng = np.random.Generator(np.random.PCG64(int(self.config.seed)))
        self._windows: list[RegimeWindowSpec] = []
        self._id_to_idx: dict[str, int] = {}
        self._scores: list[float] = []
        self._score_exp2: list[int] = []  # 0 or 1; true regret = _scores[i] * (2 ** _score_exp2[i])
        self._seen: list[bool] = []
        self._last_seen_step: list[int] = []
        self._visit_counts: list[int] = []
        self._global_step: int = 0
        self._round_robin_cursor: int = 0

        for w in windows:
            self.register_window(w)

    def __len__(self) -> int:
        return len(self._windows)

    @property
    def global_step(self) -> int:
        return self._global_step

    @property
    def window_ids(self) -> tuple[str, ...]:
        return tuple(w.window_id for w in self._windows)

    def _score_sort_key(self, idx: int) -> tuple[int, float]:
        b = self._scores[idx]
        if b <= 0.0:
            return (-10_000, 0.0)
        mant, exp = math.frexp(b)
        return (exp + self._score_exp2[idx], mant)

    def _score_finite_float(self, idx: int) -> float:
        b = self._scores[idx]
        e2 = self._score_exp2[idx]
        if e2 == 0:
            return float(b)
        half_max = 0.5 * sys.float_info.max
        return float(sys.float_info.max if b >= half_max else 2.0 * b)

    def register_window(self, window: RegimeWindowSpec) -> None:
        """Register a Mode-A-sealed regime window (raises `SealViolationError` on `>= 2024Z`)."""
        assert_strict_ieee_fp32_runtime()
        if not isinstance(window, RegimeWindowSpec):
            raise TypeError(f"window must be RegimeWindowSpec, got {type(window).__name__}")
        # Re-validate Mode A seal & tape clock bounds defense-in-depth (blocks post-init mutation!)
        mode = _require_strict_data_mode(window.data_mode, force_mode_a=True)
        s = _validate_single_mode_a_ts(window.start_ts_ns, "start_ts_ns", data_mode=mode)
        e = _validate_single_mode_a_ts(window.end_ts_ns, "end_ts_ns", data_mode=mode)
        m = _validate_single_mode_a_ts(
            window.label_matured_ts_ns, "label_matured_ts_ns", data_mode=mode
        )
        if not (s <= e <= m):
            raise ValueError(
                f"RegimeWindowSpec requires start_ts_ns ({s}) <= end_ts_ns ({e}) "
                f"<= label_matured_ts_ns ({m})"
            )
        if window.tape is not None:
            if not isinstance(window.tape, FrontierRolloutTape):
                raise TypeError(
                    f"window.tape must be FrontierRolloutTape, got {type(window.tape).__name__}"
                )
            window.tape.validate(require_mode_a=True)
            if int(window.tape.decision_ts_ns[0]) < s or int(window.tape.close_ts_ns[-1]) > e:
                raise ValueError(
                    f"Attached tape clocks [{int(window.tape.decision_ts_ns[0])}, "
                    f"{int(window.tape.close_ts_ns[-1])}] fall outside window [{s}, {e}]"
                )
            if int(window.tape.label_matured_ts_ns[-1]) > m:
                raise ValueError(
                    f"Attached tape maturity {int(window.tape.label_matured_ts_ns[-1])} > "
                    f"window label_matured_ts_ns {m}"
                )
        if window.window_id in self._id_to_idx:
            raise ValueError(f"Duplicate window_id={window.window_id!r}")
        idx = len(self._windows)
        self._windows.append(window)
        self._id_to_idx[window.window_id] = idx
        self._scores.append(0.0)
        self._score_exp2.append(0)
        self._seen.append(False)
        self._last_seen_step.append(0)
        self._visit_counts.append(0)

    def get_window(self, window_id: str) -> RegimeWindowSpec:
        if window_id not in self._id_to_idx:
            raise KeyError(f"Unknown window_id={window_id!r}")
        return self._windows[self._id_to_idx[window_id]]

    def get_regret(self, window_id: str) -> float:
        if window_id not in self._id_to_idx:
            raise KeyError(f"Unknown window_id={window_id!r}")
        return self._score_finite_float(self._id_to_idx[window_id])

    def update_score(
        self,
        window_id: str,
        *,
        v_policy: float,
        v_ref_causal: float,
        cutoff_ts_ns: int | None = None,
    ) -> float:
        """Update strictly causal regret `max(0.0, v_ref_causal - v_policy)` for `window_id`."""
        assert_strict_ieee_fp32_runtime()
        if window_id not in self._id_to_idx:
            raise KeyError(f"Unknown window_id={window_id!r}")
        vp = _require_finite_float(v_policy, "v_policy")
        vr = _require_finite_float(v_ref_causal, "v_ref_causal")
        idx = self._id_to_idx[window_id]
        win = self._windows[idx]
        if cutoff_ts_ns is not None:
            cut = _validate_single_mode_a_ts(cutoff_ts_ns, "cutoff_ts_ns")
            if win.label_matured_ts_ns >= cut:
                raise ValueError(
                    f"IMMATURE_WINDOW_UPDATE: {window_id!r} matures at "
                    f"{win.label_matured_ts_ns} >= cutoff_ts_ns={cut} "
                    "(strictly < cutoff_ts_ns required)"
                )
        r_base, r_exp2 = _exact_nonneg_diff_scaled_fp64(vr, vp)
        self._global_step += 1
        if not self._seen[idx]:
            self._scores[idx] = r_base
            self._score_exp2[idx] = r_exp2
            self._seen[idx] = True
        else:
            a = float(self.config.regret_ema_alpha)
            o_base = self._scores[idx]
            o_exp2 = self._score_exp2[idx]
            hi_e = max(o_exp2, r_exp2)
            s_old = o_base if o_exp2 == hi_e else 0.5 * o_base
            s_new = r_base if r_exp2 == hi_e else 0.5 * r_base
            s_ema = a * s_new + (1.0 - a) * s_old
            if hi_e == 1 and s_ema <= 0.5 * sys.float_info.max:
                self._scores[idx] = 2.0 * s_ema
                self._score_exp2[idx] = 0
            else:
                self._scores[idx] = s_ema
                self._score_exp2[idx] = hi_e
        self._last_seen_step[idx] = self._global_step
        self._visit_counts[idx] += 1
        return self._score_finite_float(idx)

    def sampling_probabilities(self, *, cutoff_ts_ns: int | None = None) -> dict[str, float]:
        """Compute exact upward-`FP64` PLR distribution `P = (1 - rho) * P_S + rho * P_C`."""
        assert_strict_ieee_fp32_runtime()
        eligible = self._eligible_indices(cutoff_ts_ns=cutoff_ts_ns)
        m = len(eligible)
        if m == 0:
            raise ValueError("No eligible matured Mode-A windows available in curriculum")
        probs = self._compute_probs_array(eligible)
        return {self._windows[i].window_id: float(probs[k]) for k, i in enumerate(eligible)}

    def _eligible_indices(self, *, cutoff_ts_ns: int | None) -> list[int]:
        if cutoff_ts_ns is None:
            return list(range(len(self._windows)))
        cut = _validate_single_mode_a_ts(cutoff_ts_ns, "cutoff_ts_ns")
        return [i for i, w in enumerate(self._windows) if w.label_matured_ts_ns < cut]

    def _compute_probs_array(self, eligible: Sequence[int]) -> np.ndarray:
        m = len(eligible)
        if not self.config.enabled or m == 1:
            return np.full(m, 1.0 / float(m), dtype=np.float64)

        beta = float(self.config.score_temperature_beta)
        rho = float(self.config.staleness_rho)

        # Score distribution P_S in overflow/underflow-safe log-space
        if self.config.prioritization == "rank":
            order = sorted(
                range(m),
                key=lambda k: (
                    -self._score_sort_key(eligible[k])[0],
                    -self._score_sort_key(eligible[k])[1],
                    self._windows[eligible[k]].window_id,
                ),
            )
            ranks = np.empty(m, dtype=np.float64)
            for r_pos, k in enumerate(order):
                ranks[k] = float(r_pos + 1)
            log_w = -np.log(ranks) / beta
            max_lw = float(np.max(log_w))
            w_s = np.array(
                [math.exp(d) if (d := float(lw) - max_lw) >= -745.0 else 0.0 for lw in log_w],
                dtype=np.float64,
            )
            p_s = w_s / float(neumaier_sum_fp64(w_s))
        else:
            pos_idx = [k for k in range(m) if self._scores[eligible[k]] > 0.0]
            if pos_idx:
                ln2 = math.log(2.0)
                lw_pos: dict[int, float] = {}
                for k in pos_idx:
                    gi = eligible[k]
                    mant, exp = math.frexp(self._scores[gi])
                    ln_r = math.log(mant) + float(exp + self._score_exp2[gi]) * ln2
                    lw_pos[k] = ln_r / beta
                max_lw = max(lw_pos.values())
                w_s = np.zeros(m, dtype=np.float64)
                for k, lw in lw_pos.items():
                    d = lw - max_lw
                    w_s[k] = math.exp(d) if d >= -745.0 else 0.0
                w_sum = float(neumaier_sum_fp64(w_s))
                p_s = w_s / w_sum if w_sum > 0.0 else np.full(m, 1.0 / float(m), dtype=np.float64)
            else:
                p_s = np.full(m, 1.0 / float(m), dtype=np.float64)

        # Staleness distribution P_C
        ages = np.array(
            [max(0, self._global_step - self._last_seen_step[i]) for i in eligible],
            dtype=np.float64,
        )
        age_sum = float(neumaier_sum_fp64(ages))
        p_c = ages / age_sum if age_sum > 0.0 else np.full(m, 1.0 / float(m), dtype=np.float64)

        p = (1.0 - rho) * p_s + rho * p_c
        p = np.maximum(p, 0.0)
        p_sum = float(neumaier_sum_fp64(p))
        return p / p_sum

    def sample(
        self,
        batch_size: int = 1,
        *,
        replace: bool = True,
        cutoff_ts_ns: int | None = None,
    ) -> list[RegimeWindowSpec]:
        """Deterministically sample `batch_size` Mode-A windows using isolated PCG64 RNG."""
        assert_strict_ieee_fp32_runtime()
        bs = _require_strict_int(batch_size, "batch_size", min_value=1)
        _require_strict_bool(replace, "replace")
        eligible = self._eligible_indices(cutoff_ts_ns=cutoff_ts_ns)
        m = len(eligible)
        if m == 0:
            raise ValueError("No eligible matured Mode-A windows available in curriculum")
        if not replace and bs > m:
            raise ValueError(f"batch_size={bs} > eligible window count {m} with replace=False")

        if not self.config.enabled:
            picked: list[RegimeWindowSpec] = []
            for _ in range(bs):
                picked.append(self._windows[eligible[self._round_robin_cursor % m]])
                self._round_robin_cursor += 1
            return picked

        chosen: list[int] = []
        if self.config.sample_unseen_first:
            unseen = sorted(
                (i for i in eligible if not self._seen[i]),
                key=lambda i: (self._last_seen_step[i], i),
            )
            for ui in unseen:
                if len(chosen) >= bs:
                    break
                chosen.append(ui)
                self._global_step += 1
                self._last_seen_step[ui] = self._global_step

        rem = bs - len(chosen)
        if rem > 0:
            pool = eligible if replace else [i for i in eligible if i not in set(chosen)]
            probs = self._compute_probs_array(pool)
            probs = probs / float(np.sum(probs))
            if replace or int(np.count_nonzero(probs > 0.0)) >= rem:
                local_sel = self._rng.choice(len(pool), size=rem, replace=replace, p=probs)
                for k in local_sel.tolist():
                    chosen.append(pool[int(k)])
            else:
                # Extreme low-beta / sparse-regret with replace=False: draw all positive-prob
                # windows first (weighted), then deterministically fill remaining slots by
                # descending exact regret key, staleness age, and lexicographic window_id.
                pos_local = [k for k in range(len(pool)) if probs[k] > 0.0]
                picked_local: list[int] = []
                if pos_local:
                    p_pos = probs[pos_local]
                    p_pos = p_pos / float(np.sum(p_pos))
                    order_pos = self._rng.choice(
                        len(pos_local), size=len(pos_local), replace=False, p=p_pos
                    )
                    picked_local.extend(pos_local[int(j)] for j in order_pos.tolist())
                picked_set = set(picked_local)
                zero_local = [k for k in range(len(pool)) if k not in picked_set]
                zero_local.sort(
                    key=lambda k: (
                        -self._score_sort_key(pool[k])[0],
                        -self._score_sort_key(pool[k])[1],
                        -max(0, self._global_step - self._last_seen_step[pool[k]]),
                        self._windows[pool[k]].window_id,
                    )
                )
                need = rem - len(picked_local)
                picked_local.extend(zero_local[:need])
                for k in picked_local:
                    chosen.append(pool[k])
        return [self._windows[i] for i in chosen]


# ---------------------------------------------------------------------------
# Engine 3B: ReSTEMVerifiableDistiller (Singh et al. / DeepMind 2024)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReSTEMConfig:
    """Immutable configuration for `ReSTEMVerifiableDistiller` (`F5` / `OMNI_5FAM` ONLY)."""

    family_id: str = "F5"
    architecture_variant: str | None = None
    enabled: bool = True
    n_candidates_k: int = 8
    exploration_sigma: float = 0.08
    include_policy_mean: bool = True
    include_smooth_pacing_candidates: bool = True
    improvement_margin: float = 0.0
    advantage_temperature: float = 0.05
    max_adv_weight: float = 20.0
    dfl_anchor_lambda: float = 0.05
    m_step_epochs: int = 2
    learning_rate: float = 1e-2
    grad_clip_norm: float = 1.0
    max_abs_weight: float = 0.50
    max_gross: float = 1.0
    lambda_cvar: float = 1.0
    lambda_prm: float = 0.25
    cvar_p_tail: float = 0.10
    cvar_tau: float = 1e-3
    top_k_keep: int | None = None
    seed: int = 150499
    omp_num_threads: int = 0

    def __post_init__(self) -> None:
        assert_stage4_rl_f5_only(self.family_id, architecture_variant=self.architecture_variant)
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_bool(self.include_policy_mean, "include_policy_mean")
        _require_strict_bool(
            self.include_smooth_pacing_candidates, "include_smooth_pacing_candidates"
        )
        _require_strict_int(self.n_candidates_k, "n_candidates_k", min_value=2)
        _require_finite_float(
            self.exploration_sigma, "exploration_sigma", min_value=0.0, strict_min=True
        )
        _require_finite_float(self.improvement_margin, "improvement_margin", min_value=0.0)
        _require_finite_float(
            self.advantage_temperature, "advantage_temperature", min_value=0.0, strict_min=True
        )
        _require_finite_float(self.max_adv_weight, "max_adv_weight", min_value=1.0)
        _require_finite_float(self.dfl_anchor_lambda, "dfl_anchor_lambda", min_value=0.0)
        _require_strict_int(self.m_step_epochs, "m_step_epochs", min_value=1)
        _require_finite_float(self.learning_rate, "learning_rate", min_value=0.0, strict_min=True)
        _require_finite_float(self.grad_clip_norm, "grad_clip_norm", min_value=0.0, strict_min=True)
        _require_finite_float(self.max_abs_weight, "max_abs_weight", min_value=0.0, strict_min=True)
        _require_finite_float(self.max_gross, "max_gross", min_value=0.0, strict_min=True)
        _require_finite_float(self.lambda_cvar, "lambda_cvar", min_value=0.0)
        _require_finite_float(self.lambda_prm, "lambda_prm", min_value=0.0)
        _require_finite_float(
            self.cvar_p_tail,
            "cvar_p_tail",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
        )
        _require_finite_float(self.cvar_tau, "cvar_tau", min_value=0.0, strict_min=True)
        if self.top_k_keep is not None:
            _require_strict_int(self.top_k_keep, "top_k_keep", min_value=1)
        _require_strict_int(self.seed, "seed", min_value=0, max_value=_MAX_SEED_I64)
        _require_strict_int(self.omp_num_threads, "omp_num_threads", min_value=0)


def _is_lower_hex64(s: Any) -> bool:
    return type(s) is str and len(s) == 64 and all(ch in _HEX_LOWER_CHARS for ch in s)


def _check_advantage_consistency(net: float, dfl: float, adv: float, label: str) -> None:
    """Verify `adv == net - dfl` up to tight IEEE-754 FP64 ULP rounding without overflow."""
    scale = max(1.0, abs(net), abs(dfl), abs(adv))
    if scale >= 0.25 * sys.float_info.max:
        err = abs(0.5 * adv - (0.5 * net - 0.5 * dfl))
        tol = max(1e-12, 16.0 * math.ulp(0.5 * scale))
    else:
        err = abs(adv - (net - dfl))
        tol = max(1e-12, 16.0 * math.ulp(scale))
    if err > tol:
        raise ValueError(
            f"ELITE_ADVANTAGE_MISMATCH: {label} advantage_fp64={adv!r} != "
            f"net_cvar_utility ({net!r}) - v_dfl_utility ({dfl!r})"
        )


def _canon_f64_bits(val: float) -> bytes:
    """Pack canonical IEEE-754 binary64 (normalizing `-0.0 -> +0.0`) for contract digests."""
    fv = 0.0 if val == 0.0 else float(val)
    return struct.pack("<d", fv)


def _scoring_contract_sha256(cfg: ReSTEMConfig, pcfg: PRMConfig) -> str:
    """Digest utility-defining `ReSTEMConfig` + `PRMConfig` fields (excludes optimizer knobs)."""
    h = hashlib.sha256(b"V15_RESTEM_SCORING_CONTRACT_V1")
    fam, var = assert_stage4_rl_f5_only(
        cfg.family_id, architecture_variant=cfg.architecture_variant
    )
    pfam, pvar = assert_stage4_rl_f5_only(
        pcfg.family_id, architecture_variant=pcfg.architecture_variant
    )
    for tag in (fam, var, pfam, pvar):
        b = tag.encode("utf-8")
        h.update(struct.pack("<Q", len(b)))
        h.update(b)
    for fv in (
        cfg.max_abs_weight,
        cfg.max_gross,
        cfg.lambda_cvar,
        cfg.lambda_prm,
        cfg.cvar_p_tail,
        cfg.cvar_tau,
        pcfg.max_gross,
        pcfg.w_is,
        pcfg.w_ow,
        pcfg.w_ow_perm,
        pcfg.w_factor,
        pcfg.w_turnover,
        pcfg.w_churn,
        pcfg.w_cash_hide,
        pcfg.ks_cliff_penalty,
        pcfg.ks_linear_penalty,
        pcfg.law_cliff_penalty,
        pcfg.cash_hide_cliff_penalty,
        pcfg.churn_cliff_penalty,
        pcfg.max_step_turnover,
        pcfg.max_churn_flip,
        pcfg.min_gross_floor,
        pcfg.cash_hide_hard_ratio,
        pcfg.gamma,
        pcfg.phi_dd_coeff,
        pcfg.phi_ow_coeff,
        pcfg.phi_inv_coeff,
        pcfg.cvar_p_tail,
        pcfg.cvar_tau,
        pcfg.lambda_cvar,
        pcfg.lambda_prm,
    ):
        h.update(_canon_f64_bits(fv))
    if pcfg.max_abs_weight is None:
        h.update(b"\x00")
    else:
        h.update(b"\x01")
        h.update(_canon_f64_bits(pcfg.max_abs_weight))
    h.update(
        struct.pack(
            "<BBBBq",
            1 if pcfg.enabled else 0,
            1 if pcfg.clip_favorable_is else 0,
            1 if pcfg.use_potential_shaping else 0,
            1 if pcfg.zero_terminal_potential else 0,
            int(pcfg.churn_pause_bars),
        )
    )
    return h.hexdigest()


def _freeze_ndarray_copy(arr: np.ndarray) -> np.ndarray:
    cp = np.ascontiguousarray(arr).copy()
    cp.setflags(write=False)
    return cp


def _compute_elite_provenance_hmac(
    *,
    window_id: str,
    candidate_idx: int,
    label_matured_max_ts_ns: int,
    fm8_partition_ids: np.ndarray,
    w_dfl: np.ndarray,
    w_prev_seq: np.ndarray,
    w_elite: np.ndarray,
    context_features: np.ndarray,
    killswitch_gross_caps: np.ndarray | None,
    cn_t1_locked_weights: np.ndarray | None,
    net_cvar_utility: float,
    v_dfl_utility: float,
    advantage_fp64: float,
    zero_hack: bool,
    killswitch_ok: bool,
    fm8_ok: bool,
    trajectory_sha256: str,
    scoring_contract_sha256: str,
) -> str:
    """Compute unforgeable process-scoped HMAC-SHA256 binding an elite to genuine `e_step`."""
    mac = hmac.new(_ELITE_PROVENANCE_HMAC_KEY, b"V15_RESTEM_ELITE_V2", hashlib.sha256)

    def _feed_bytes(b: bytes) -> None:
        mac.update(struct.pack("<Q", len(b)))
        mac.update(b)

    def _feed_arr(a: np.ndarray | None) -> None:
        if a is None:
            mac.update(b"\x00")
            return
        mac.update(b"\x01")
        ac = np.ascontiguousarray(a)
        _feed_bytes(ac.dtype.str.encode("ascii"))
        mac.update(struct.pack("<Q", ac.ndim))
        for d in ac.shape:
            mac.update(struct.pack("<Q", int(d)))
        _feed_bytes(ac.tobytes())

    _feed_bytes(scoring_contract_sha256.encode("ascii"))
    _feed_bytes(window_id.encode("utf-8"))
    mac.update(struct.pack("<qq", int(candidate_idx), int(label_matured_max_ts_ns)))
    _feed_arr(fm8_partition_ids)
    _feed_arr(w_dfl)
    _feed_arr(w_prev_seq)
    _feed_arr(w_elite)
    _feed_arr(context_features)
    _feed_arr(killswitch_gross_caps)
    _feed_arr(cn_t1_locked_weights)
    mac.update(
        struct.pack(
            "<dddBBB",
            float(net_cvar_utility),
            float(v_dfl_utility),
            float(advantage_fp64),
            1 if zero_hack else 0,
            1 if killswitch_ok else 0,
            1 if fm8_ok else 0,
        )
    )
    _feed_bytes(trajectory_sha256.encode("ascii"))
    return mac.hexdigest()


def _validate_elite_structure(el: Any, prefix: str) -> tuple[int, int, int, np.ndarray]:
    """Validate structural, Mode-A seal, dtype, shape, and flag invariants of an elite."""
    if type(el.window_id) is not str or not el.window_id.strip():
        raise ValueError(f"{prefix}.window_id must be a non-empty str")
    _require_strict_int(
        el.candidate_idx, f"{prefix}.candidate_idx", min_value=0, max_value=INT64_MAX
    )
    _validate_single_mode_a_ts(el.label_matured_max_ts_ns, f"{prefix}.label_matured_max_ts_ns")
    zh = _require_strict_bool(el.zero_hack, f"{prefix}.zero_hack")
    ko = _require_strict_bool(el.killswitch_ok, f"{prefix}.killswitch_ok")
    fo = _require_strict_bool(el.fm8_ok, f"{prefix}.fm8_ok")
    if not (zh and ko and fo):
        raise ValueError(
            f"UNVERIFIED_ELITE_REJECTED: {prefix} failed verifiable safety guards "
            f"(zero_hack={zh}, killswitch_ok={ko}, fm8_ok={fo})"
        )
    for fn in ("w_dfl", "w_prev_seq", "w_elite", "context_features"):
        arr = getattr(el, fn)
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"{prefix}.{fn} must be numpy.ndarray, got {type(arr).__name__}")
        assert_strict_ieee_fp32_runtime(arr, require_float=True, require_finite=True)
    if el.w_elite.ndim != 2 or int(el.w_elite.shape[0]) < 1 or int(el.w_elite.shape[1]) < 1:
        raise ValueError(f"{prefix}.w_elite must be non-empty 2D (T, N), got {el.w_elite.shape}")
    t_cnt, n_cnt = int(el.w_elite.shape[0]), int(el.w_elite.shape[1])
    if el.w_dfl.shape != (t_cnt, n_cnt):
        raise ValueError(f"{prefix}.w_dfl shape {el.w_dfl.shape} != ({t_cnt}, {n_cnt})")
    if el.w_prev_seq.shape != (t_cnt, n_cnt):
        raise ValueError(f"{prefix}.w_prev_seq shape {el.w_prev_seq.shape} != ({t_cnt}, {n_cnt})")
    if (
        el.context_features.ndim != 3
        or tuple(el.context_features.shape[:2]) != (t_cnt, n_cnt)
        or int(el.context_features.shape[2]) < 1
    ):
        raise ValueError(
            f"{prefix}.context_features shape {el.context_features.shape} != "
            f"({t_cnt}, {n_cnt}, F>=1)"
        )
    f_dim = int(el.context_features.shape[2])
    fm8 = validate_fm8_partition_ids(el.fm8_partition_ids, expected_n=n_cnt)
    if el.killswitch_gross_caps is not None:
        if not isinstance(el.killswitch_gross_caps, np.ndarray):
            raise TypeError(
                f"{prefix}.killswitch_gross_caps must be numpy.ndarray, "
                f"got {type(el.killswitch_gross_caps).__name__}"
            )
        assert_strict_ieee_fp32_runtime(
            el.killswitch_gross_caps, require_float=True, require_finite=True
        )
        if el.killswitch_gross_caps.shape != (t_cnt,):
            raise ValueError(
                f"{prefix}.killswitch_gross_caps shape {el.killswitch_gross_caps.shape} != "
                f"({t_cnt},)"
            )
        if bool((el.killswitch_gross_caps < 0.0).any()) or bool(
            (el.killswitch_gross_caps > 1.0).any()
        ):
            raise ValueError(f"{prefix}.killswitch_gross_caps must lie in [0.0, 1.0]")
    if el.cn_t1_locked_weights is not None:
        if not isinstance(el.cn_t1_locked_weights, np.ndarray):
            raise TypeError(
                f"{prefix}.cn_t1_locked_weights must be numpy.ndarray, "
                f"got {type(el.cn_t1_locked_weights).__name__}"
            )
        assert_strict_ieee_fp32_runtime(
            el.cn_t1_locked_weights, require_float=True, require_finite=True
        )
        if el.cn_t1_locked_weights.shape != (t_cnt, n_cnt):
            raise ValueError(
                f"{prefix}.cn_t1_locked_weights shape {el.cn_t1_locked_weights.shape} != "
                f"({t_cnt}, {n_cnt})"
            )
        if bool((el.cn_t1_locked_weights < 0.0).any()):
            raise ValueError(f"{prefix}.cn_t1_locked_weights must be >= 0.0")
    net_v = _require_finite_float(el.net_cvar_utility, f"{prefix}.net_cvar_utility")
    dfl_v = _require_finite_float(el.v_dfl_utility, f"{prefix}.v_dfl_utility")
    adv_v = _require_finite_float(el.advantage_fp64, f"{prefix}.advantage_fp64")
    _check_advantage_consistency(net_v, dfl_v, adv_v, prefix)
    if not _is_lower_hex64(el.trajectory_sha256):
        raise ValueError(
            f"INVALID_ELITE_SHA256: {prefix}.trajectory_sha256 must be 64 lowercase hex chars"
        )
    if type(el.provenance_hmac) is not str or (
        el.provenance_hmac != "" and not _is_lower_hex64(el.provenance_hmac)
    ):
        raise ValueError(
            f"UNVERIFIED_ELITE_REJECTED: {prefix}.provenance_hmac must be empty or 64-char hex"
        )
    return t_cnt, n_cnt, f_dim, fm8


def _safe_clipped_pos_ratio_fp64(num: float, den: float, cap: float) -> float:
    """Compute `min(num / den, cap)` for finite `num > 0`, `den > 0`, `cap >= 0` (zero overflow)."""
    if cap <= 0.0 or num <= 0.0:
        return 0.0
    mn, en = math.frexp(num)
    md, ed = math.frexp(den)
    _, ec = math.frexp(cap)
    if (en - ed) > (ec + 2):
        return cap
    if (en - ed) < (ec - 60):
        return (num / den) if (en - ed) > -1020 else 0.0
    q = math.ldexp(mn / md, en - ed)
    return cap if q >= cap else q


@dataclass(frozen=True)
class VerifiedEliteTrajectory:
    """Verified Mode-A elite execution trajectory passing ALL anti-hack & safety guards."""

    window_id: str
    candidate_idx: int
    label_matured_max_ts_ns: int
    fm8_partition_ids: np.ndarray  # int32[N]
    w_dfl: np.ndarray  # float32[T, N]
    w_prev_seq: np.ndarray  # float32[T, N]
    w_elite: np.ndarray  # float32[T, N]
    context_features: np.ndarray  # float32[T, N, F]
    killswitch_gross_caps: np.ndarray | None  # float32[T]
    cn_t1_locked_weights: np.ndarray | None  # float32[T, N]
    net_cvar_utility: float
    v_dfl_utility: float
    advantage_fp64: float
    zero_hack: bool
    killswitch_ok: bool
    fm8_ok: bool
    trajectory_sha256: str
    provenance_hmac: str = ""

    def __post_init__(self) -> None:
        _, _, _, fm8 = _validate_elite_structure(self, "VerifiedEliteTrajectory")
        object.__setattr__(self, "fm8_partition_ids", _freeze_ndarray_copy(fm8))
        object.__setattr__(self, "w_dfl", _freeze_ndarray_copy(self.w_dfl))
        object.__setattr__(self, "w_prev_seq", _freeze_ndarray_copy(self.w_prev_seq))
        object.__setattr__(self, "w_elite", _freeze_ndarray_copy(self.w_elite))
        object.__setattr__(self, "context_features", _freeze_ndarray_copy(self.context_features))
        if self.killswitch_gross_caps is not None:
            object.__setattr__(
                self, "killswitch_gross_caps", _freeze_ndarray_copy(self.killswitch_gross_caps)
            )
        if self.cn_t1_locked_weights is not None:
            object.__setattr__(
                self, "cn_t1_locked_weights", _freeze_ndarray_copy(self.cn_t1_locked_weights)
            )


@dataclass(frozen=True)
class ReSTEMEStepResult:
    """Audit receipt from `ReSTEMVerifiableDistiller.e_step(...)`."""

    enabled: bool
    n_windows: int
    n_candidates_evaluated: int
    n_candidates_accepted: int
    n_rejected_hack: int
    n_rejected_killswitch: int
    n_rejected_margin: int
    elites: tuple[VerifiedEliteTrajectory, ...]
    window_v_dfl: Mapping[str, float]
    window_v_policy: Mapping[str, float]
    window_best_verified: Mapping[str, float]
    worlds_executed: int


@dataclass(frozen=True)
class ReSTEMMStepReceipt:
    """Audit receipt from `ReSTEMVerifiableDistiller.m_step(...)`."""

    enabled: bool
    updated: bool
    n_elites_used: int
    epochs_run: int
    loss_before_fp64: float
    loss_after_fp64: float
    distill_mse_fp64: float
    anchor_loss_fp64: float
    grad_norm_fp64: float
    param_delta_l2_fp64: float
    mean_elite_advantage_fp64: float


def _ema_smooth_schedule(
    w_target: np.ndarray, alpha: float, *, w_init: np.ndarray | None = None
) -> np.ndarray:
    """Causal exponential pacing schedule `w[t] = alpha * w_tgt[t] + (1 - alpha) * w[t-1]`."""
    t_cnt, n_cnt = w_target.shape
    out = np.empty((t_cnt, n_cnt), dtype=np.float64)
    prev = (
        np.zeros(n_cnt, dtype=np.float64)
        if w_init is None
        else np.asarray(w_init, dtype=np.float64).copy()
    )
    for t in range(t_cnt):
        cur = alpha * w_target[t] + (1.0 - alpha) * prev
        out[t] = cur
        prev = cur
    return out


class ReSTEMVerifiableDistiller:
    """`ReST^EM` (Generate -> Strictly Verify -> Advantage-Weighted Self-Distill) for `F5` RL.

    Zero reward hacking: every candidate trajectory is executed LIVE in C++20 `WorldStepperV3SoA`
    and must pass deterministic `VerifiableFinancialPRM` (`zero_hack`, `killswitch_ok`, `fm8_ok`)
    AND strictly beat frozen Stage-3 `w_dfl` (`utility > V_dfl + margin`) to enter `M-step`.
    """

    def __init__(
        self,
        policy: FrontierF5ExecutionPolicy,
        *,
        config: ReSTEMConfig | None = None,
        prm: VerifiableFinancialPRM | None = None,
    ) -> None:
        if not isinstance(policy, FrontierF5ExecutionPolicy):
            raise TypeError(
                f"policy must be FrontierF5ExecutionPolicy, got {type(policy).__name__}"
            )
        if config is not None and not isinstance(config, ReSTEMConfig):
            raise TypeError(f"config must be ReSTEMConfig, got {type(config).__name__}")
        if prm is not None and not isinstance(prm, VerifiableFinancialPRM):
            raise TypeError(f"prm must be VerifiableFinancialPRM, got {type(prm).__name__}")
        assert_strict_ieee_fp32_runtime(module=policy)
        self.policy = policy
        self.config = ReSTEMConfig() if config is None else config
        assert_stage4_rl_f5_only(
            policy.config.family_id, architecture_variant=policy.config.architecture_variant
        )
        self.prm = (
            prm
            if prm is not None
            else VerifiableFinancialPRM(
                PRMConfig(
                    family_id=self.config.family_id,
                    architecture_variant=self.config.architecture_variant,
                    max_gross=self.config.max_gross,
                    max_abs_weight=self.config.max_abs_weight,
                    use_potential_shaping=False,
                    cvar_p_tail=self.config.cvar_p_tail,
                    cvar_tau=self.config.cvar_tau,
                    lambda_cvar=self.config.lambda_cvar,
                    lambda_prm=self.config.lambda_prm,
                )
            )
        )
        self._rng = np.random.Generator(np.random.PCG64(int(self.config.seed)))

    def _evaluate_candidates_partition_isolated(
        self,
        tape: FrontierRolloutTape,
        batch_w: np.ndarray,
    ) -> tuple[list[float], list[bool], list[bool], list[bool], list[str], int]:
        """Run `[B, T, N]` candidates per-`FM-8`-partition inside `WorldStepperV3SoA`."""
        b_cnt = int(batch_w.shape[0])
        fm8_ids = validate_fm8_partition_ids(tape.fm8_partition_ids, expected_n=tape.n_assets)
        partitions = _split_fm8_partitions(fm8_ids)
        cfg = self.config

        utils_acc = np.zeros((b_cnt, len(partitions)), dtype=np.float64)
        ks_ok_all = [True] * b_cnt
        hack_ok_all = [True] * b_cnt
        fm8_ok_all = [True] * b_cnt
        sha_parts: list[list[str]] = [[] for _ in range(b_cnt)]
        worlds_exec = 0

        for p_ord, (_, idx) in enumerate(partitions):
            sub_tape = tape.subset_assets(idx, enforce_single_market=True)
            sub_w = np.ascontiguousarray(batch_w[:, :, idx], dtype=np.float64)
            # Run with generous C++ box/gross so PRM inspects any raw candidate breaches cleanly
            with np.errstate(over="ignore"):
                raw_max_abs = float(np.max(np.abs(sub_w)))
                raw_max_gross = float(np.max(np.sum(np.abs(sub_w), axis=-1)))
            if not math.isfinite(raw_max_abs) or not math.isfinite(raw_max_gross):
                raise ValueError(
                    "CANDIDATE_WEIGHT_OVERFLOW: candidate weight magnitude overflows IEEE FP64"
                )
            max_abs_obs = max(cfg.max_abs_weight, raw_max_abs + 1e-3, 1.0)
            max_gross_obs = max(cfg.max_gross, raw_max_gross + 1e-3, 1.0)
            if not math.isfinite(max_abs_obs):
                max_abs_obs = sys.float_info.max
            if not math.isfinite(max_gross_obs):
                max_gross_obs = sys.float_info.max
            res = sub_tape.run_target_weights_soa(
                sub_w,
                max_abs_weight=max_abs_obs,
                gross_leverage_cap=max_gross_obs,
                compute_sha256=True,
                record_trades=True,
                omp_num_threads=cfg.omp_num_threads,
                require_mode_a=True,
            )
            worlds_exec += b_cnt
            for b in range(b_cnt):
                brk = self.prm.score_trajectory(
                    sub_tape, res, sub_w[b], world_idx=b, require_mode_a=True
                )
                mean_r = float(neumaier_sum_fp64(brk.raw_step_rewards)) / float(sub_tape.n_steps)
                u_bp = (
                    brk.episodic_net_log_return
                    - cfg.lambda_cvar * brk.episodic_smooth_cvar_dd
                    + cfg.lambda_prm * mean_r
                )
                utils_acc[b, p_ord] = u_bp
                ks_ok_all[b] = ks_ok_all[b] and brk.killswitch_ok
                hack_ok_all[b] = hack_ok_all[b] and brk.zero_hack
                fm8_ok_all[b] = fm8_ok_all[b] and brk.fm8_ok
                sha_parts[b].append(res.trajectory_sha256_hex(b))

        inv_p = 1.0 / float(len(partitions))
        utils = [float(neumaier_sum_fp64(utils_acc[b])) * inv_p for b in range(b_cnt)]
        digests = [
            (
                sha_parts[b][0]
                if len(sha_parts[b]) == 1
                else hashlib.sha256("|".join(sha_parts[b]).encode("ascii")).hexdigest()
            )
            for b in range(b_cnt)
        ]
        return utils, hack_ok_all, ks_ok_all, fm8_ok_all, digests, worlds_exec

    def e_step(
        self,
        windows: Sequence[FrontierRolloutTape],
        *,
        cutoff_ts_ns: int | None = None,
        curriculum: PrioritizedRegretCurriculum | None = None,
        injected_candidates: Mapping[int, np.ndarray] | None = None,
    ) -> ReSTEMEStepResult:
        """`E-step`: Generate `K` candidates per Mode-A window in `WorldStepperV3SoA` & filter."""
        assert_strict_ieee_fp32_runtime(module=self.policy)
        cfg = self.config
        if len(windows) < 1:
            raise ValueError("e_step requires at least 1 Mode-A FrontierRolloutTape window")
        for w_tape in windows:
            if not isinstance(w_tape, FrontierRolloutTape):
                raise TypeError(
                    f"windows elements must be FrontierRolloutTape, got {type(w_tape).__name__}"
                )
            w_tape.validate(cutoff_ts_ns=cutoff_ts_ns, require_mode_a=True)
        if curriculum is not None and not isinstance(curriculum, PrioritizedRegretCurriculum):
            raise TypeError(
                f"curriculum must be PrioritizedRegretCurriculum, got {type(curriculum).__name__}"
            )
        if injected_candidates is not None:
            if not isinstance(injected_candidates, Mapping):
                raise TypeError(
                    f"injected_candidates must be Mapping, got {type(injected_candidates).__name__}"
                )
            for k_ord, raw_extra in injected_candidates.items():
                k_i = _require_strict_int(k_ord, "injected_candidates key", min_value=0)
                if k_i >= len(windows):
                    raise IndexError(
                        f"injected_candidates key {k_i} out of range for {len(windows)} windows"
                    )
                ex64 = _coerce_strict_ieee_float64_nd(
                    raw_extra,
                    f"injected_candidates[{k_i}]",
                    allow_sequence=False,
                    allow_torch=False,
                )
                wt_k = windows[k_i]
                if ex64.ndim != 3 or ex64.shape[1:] != (wt_k.n_steps, wt_k.n_assets):
                    raise ValueError(
                        f"injected_candidates[{k_i}] shape {ex64.shape} != "
                        f"(*, {wt_k.n_steps}, {wt_k.n_assets})"
                    )

        if not cfg.enabled:
            return ReSTEMEStepResult(
                enabled=False,
                n_windows=len(windows),
                n_candidates_evaluated=0,
                n_candidates_accepted=0,
                n_rejected_hack=0,
                n_rejected_killswitch=0,
                n_rejected_margin=0,
                elites=(),
                window_v_dfl=MappingProxyType({}),
                window_v_policy=MappingProxyType({}),
                window_best_verified=MappingProxyType({}),
                worlds_executed=0,
            )

        all_elites: list[VerifiedEliteTrajectory] = []
        n_eval = 0
        n_acc = 0
        n_rej_hack = 0
        n_rej_ks = 0
        n_rej_margin = 0
        win_v_dfl: dict[str, float] = {}
        win_v_pol: dict[str, float] = {}
        win_best_ver: dict[str, float] = {}
        total_worlds = 0

        for w_ord, tape in enumerate(windows):
            wid = tape.window_id if tape.window_id else f"win_{w_ord}"
            t_cnt, n_cnt = tape.n_steps, tape.n_assets
            fm8_ids = validate_fm8_partition_ids(tape.fm8_partition_ids, expected_n=n_cnt)
            w_dfl_64 = np.asarray(tape.w_dfl, dtype=np.float64)
            w_dfl_proj = _project_weights_fm8_np_fp64(
                w_dfl_64,
                fm8_ids,
                max_abs_weight=cfg.max_abs_weight,
                max_gross=cfg.max_gross,
                killswitch_caps=tape.killswitch_gross_caps,
                cn_t1_locked=tape.cn_t1_locked_weights,
            )

            init_nav = max(tape.initial_nav_usd, _EPS_NAV)
            p0 = tape.prev_close_px_i64[0].astype(np.float64) / float(PRICE_TICK_SCALE)
            q0 = np.array([int(a.qty_micro) for a in tape.initial_assets], dtype=np.float64)
            w_init_64 = ((q0 / float(QTY_MICRO_SCALE)) * p0) / init_nav
            with np.errstate(over="ignore"):
                w_init_32 = np.ascontiguousarray(w_init_64, dtype=np.float32)
            if not bool(np.isfinite(w_init_32).all()):
                raise ValueError("Initial asset weight vector overflows finite IEEE float32")

            w_pol_32 = self.policy.rollout_policy_weights_np(tape, w_init=w_init_32)
            w_pol_64 = w_pol_32.astype(np.float64)

            cand_list: list[np.ndarray] = []
            if cfg.include_policy_mean:
                cand_list.append(w_pol_64.copy())
            if cfg.include_smooth_pacing_candidates:
                for alpha in (0.35, 0.65):
                    if len(cand_list) < cfg.n_candidates_k:
                        sm = _ema_smooth_schedule(w_dfl_proj, alpha, w_init=w_init_64)
                        cand_list.append(
                            _project_weights_fm8_np_fp64(
                                sm,
                                fm8_ids,
                                max_abs_weight=cfg.max_abs_weight,
                                max_gross=cfg.max_gross,
                                killswitch_caps=tape.killswitch_gross_caps,
                                cn_t1_locked=tape.cn_t1_locked_weights,
                            )
                        )
            while len(cand_list) < cfg.n_candidates_k:
                noise = self._rng.normal(0.0, cfg.exploration_sigma, size=(t_cnt, n_cnt))
                # Also smooth half the perturbations temporally for coherent multi-step execution
                if (len(cand_list) % 2) == 1:
                    noise = _ema_smooth_schedule(noise, 0.5)
                raw_c = w_pol_64 + noise
                proj_c = _project_weights_fm8_np_fp64(
                    raw_c,
                    fm8_ids,
                    max_abs_weight=cfg.max_abs_weight,
                    max_gross=cfg.max_gross,
                    killswitch_caps=tape.killswitch_gross_caps,
                    cn_t1_locked=tape.cn_t1_locked_weights,
                )
                cand_list.append(proj_c)

            # Optional raw caller-injected candidates (unprojected for direct verifier audit!)
            if injected_candidates is not None and w_ord in injected_candidates:
                extra = injected_candidates[w_ord]
                extra_64 = _coerce_strict_ieee_float64_nd(
                    extra,
                    f"injected_candidates[{w_ord}]",
                    allow_sequence=False,
                    allow_torch=False,
                )
                if extra_64.ndim != 3:
                    raise ValueError(
                        f"injected_candidates[{w_ord}] must be 3D [K_extra, T, N] ndarray"
                    )
                if extra_64.shape[1:] != (t_cnt, n_cnt):
                    raise ValueError(
                        f"injected_candidates[{w_ord}] shape {extra_64.shape} != "
                        f"(*, {t_cnt}, {n_cnt})"
                    )
                for ei in range(int(extra_64.shape[0])):
                    cand_list.append(extra_64[ei].copy())

            # Pre-filter extreme non-FP32 / FP64-sum-overflow injected candidates before C++ SoA
            # so injected 1e308 arrays are cleanly rejected as hacks without RuntimeWarnings!
            eval_cands: list[tuple[int, np.ndarray]] = []
            for k_idx, cw in enumerate(cand_list):
                with np.errstate(over="ignore"):
                    sum_ok = bool(np.isfinite(np.sum(np.abs(cw), axis=-1)).all())
                    cw32_ok = bool(np.isfinite(cw.astype(np.float32)).all())
                if (not sum_ok) or (not cw32_ok):
                    n_eval += 1
                    n_rej_hack += 1
                    continue
                eval_cands.append((k_idx, cw))

            # World 0 = frozen DFL ref; World 1 = policy mean (if separate); rest = candidates
            batch_list = [w_dfl_proj]
            pol_world_idx: int | None = None
            for k_idx, cw in eval_cands:
                if cfg.include_policy_mean and k_idx == 0:
                    pol_world_idx = len(batch_list)
                batch_list.append(cw)
            if pol_world_idx is None:
                pol_world_idx = len(batch_list)
                batch_list.append(w_pol_64)

            batch_w = np.ascontiguousarray(np.stack(batch_list, axis=0), dtype=np.float64)
            utils, hack_oks, ks_oks, fm8_oks, digests, w_exec = (
                self._evaluate_candidates_partition_isolated(tape, batch_w)
            )
            total_worlds += w_exec

            v_dfl = utils[0]
            v_pol = utils[pol_world_idx]
            win_v_dfl[wid] = v_dfl
            win_v_pol[wid] = v_pol

            with np.errstate(over="ignore"):
                w_dfl_32 = np.ascontiguousarray(tape.w_dfl, dtype=np.float32).copy()
                ctx_32 = np.ascontiguousarray(tape.context_features, dtype=np.float32).copy()
                ks_32 = (
                    None
                    if tape.killswitch_gross_caps is None
                    else np.ascontiguousarray(tape.killswitch_gross_caps, dtype=np.float32).copy()
                )
                lock_32 = (
                    None
                    if tape.cn_t1_locked_weights is None
                    else np.ascontiguousarray(tape.cn_t1_locked_weights, dtype=np.float32).copy()
                )
            if not (
                bool(np.isfinite(w_dfl_32).all())
                and bool(np.isfinite(ctx_32).all())
                and (lock_32 is None or bool(np.isfinite(lock_32).all()))
            ):
                raise ValueError(
                    "tape.w_dfl, tape.context_features, or tape.cn_t1_locked_weights "
                    "overflows finite IEEE float32"
                )

            contract_sha = _scoring_contract_sha256(cfg, self.prm.config)
            win_elites: list[VerifiedEliteTrajectory] = []
            max_mat = int(np.max(tape.label_matured_ts_ns))
            for e_pos, (k_idx, cw) in enumerate(eval_cands):
                b_i = 1 + e_pos
                n_eval += 1
                u_k = utils[b_i]
                h_ok = hack_oks[b_i]
                k_ok = ks_oks[b_i]
                f_ok = fm8_oks[b_i]
                if not k_ok:
                    n_rej_ks += 1
                    continue
                with np.errstate(over="ignore"):
                    w_el_32 = np.ascontiguousarray(cw, dtype=np.float32)
                if (
                    (not h_ok)
                    or (not f_ok)
                    or (not bool(np.isfinite(w_el_32).all()))
                    or (float(np.max(np.abs(cw))) > cfg.max_abs_weight + _CAP_TOL)
                    or (
                        float(np.max(np.abs(w_el_32.astype(np.float64))))
                        > cfg.max_abs_weight + _CAP_TOL
                    )
                ):
                    n_rej_hack += 1
                    continue
                adv = u_k - v_dfl
                if (
                    (not math.isfinite(u_k))
                    or (not math.isfinite(adv))
                    or (adv <= cfg.improvement_margin)
                ):
                    n_rej_margin += 1
                    continue
                w_prev_seq = np.empty((t_cnt, n_cnt), dtype=np.float32)
                w_prev_seq[0] = w_init_32
                if t_cnt > 1:
                    w_prev_seq[1:] = w_el_32[:-1]
                fm8_cp = np.ascontiguousarray(fm8_ids.copy())
                # Verify post-FP32-cast financial laws BEFORE signing so m_step NEVER self-rejects!
                law_fail = self._check_elite_financial_laws_msg(
                    w_el_32=w_el_32,
                    w_dfl_32=w_dfl_32,
                    w_prev_seq=w_prev_seq,
                    ks_caps=ks_32,
                    cn_t1_locked=lock_32,
                    fm8=fm8_cp,
                    idx=k_idx,
                )
                if law_fail is not None:
                    if "gross=" in law_fail:
                        n_rej_ks += 1
                    else:
                        n_rej_hack += 1
                    continue
                prov_hmac = _compute_elite_provenance_hmac(
                    window_id=wid,
                    candidate_idx=k_idx,
                    label_matured_max_ts_ns=max_mat,
                    fm8_partition_ids=fm8_cp,
                    w_dfl=w_dfl_32,
                    w_prev_seq=w_prev_seq,
                    w_elite=w_el_32,
                    context_features=ctx_32,
                    killswitch_gross_caps=ks_32,
                    cn_t1_locked_weights=lock_32,
                    net_cvar_utility=float(u_k),
                    v_dfl_utility=float(v_dfl),
                    advantage_fp64=float(adv),
                    zero_hack=True,
                    killswitch_ok=True,
                    fm8_ok=True,
                    trajectory_sha256=digests[b_i],
                    scoring_contract_sha256=contract_sha,
                )
                win_elites.append(
                    VerifiedEliteTrajectory(
                        window_id=wid,
                        candidate_idx=k_idx,
                        label_matured_max_ts_ns=max_mat,
                        fm8_partition_ids=fm8_cp,
                        w_dfl=w_dfl_32,
                        w_prev_seq=w_prev_seq,
                        w_elite=w_el_32,
                        context_features=ctx_32,
                        killswitch_gross_caps=ks_32,
                        cn_t1_locked_weights=lock_32,
                        net_cvar_utility=float(u_k),
                        v_dfl_utility=float(v_dfl),
                        advantage_fp64=float(adv),
                        zero_hack=True,
                        killswitch_ok=True,
                        fm8_ok=True,
                        trajectory_sha256=digests[b_i],
                        provenance_hmac=prov_hmac,
                    )
                )

            win_elites.sort(key=lambda e: (-e.advantage_fp64, e.candidate_idx))
            if cfg.top_k_keep is not None and len(win_elites) > cfg.top_k_keep:
                win_elites = win_elites[: cfg.top_k_keep]
            n_acc += len(win_elites)
            all_elites.extend(win_elites)

            best_v = win_elites[0].net_cvar_utility if win_elites else v_dfl
            win_best_ver[wid] = float(best_v)
            if curriculum is not None and wid in curriculum.window_ids:
                curriculum.update_score(
                    wid,
                    v_policy=v_pol,
                    v_ref_causal=max(v_dfl, best_v),
                    cutoff_ts_ns=cutoff_ts_ns,
                )

        return ReSTEMEStepResult(
            enabled=True,
            n_windows=len(windows),
            n_candidates_evaluated=n_eval,
            n_candidates_accepted=n_acc,
            n_rejected_hack=n_rej_hack,
            n_rejected_killswitch=n_rej_ks,
            n_rejected_margin=n_rej_margin,
            elites=tuple(all_elites),
            window_v_dfl=MappingProxyType(win_v_dfl),
            window_v_policy=MappingProxyType(win_v_pol),
            window_best_verified=MappingProxyType(win_best_ver),
            worlds_executed=total_worlds,
        )

    def _compute_m_step_loss(
        self,
        elites: Sequence[VerifiedEliteTrajectory],
        alpha_weights: np.ndarray,
    ) -> tuple[Tensor, float, float]:
        """Compute upward-`FP64` advantage-weighted regression + Stage-3 DFL anchor loss."""
        cfg = self.config
        total_loss = torch.zeros((), dtype=torch.float64)
        mse_sum = 0.0
        anc_sum = 0.0
        for m_idx, el in enumerate(elites):
            w_m = float(alpha_weights[m_idx])
            # Copy read-only elite buffers so torch.from_numpy emits ZERO non-writable warnings.
            w_dfl_t = torch.from_numpy(np.array(el.w_dfl, copy=True))
            w_prev_t = torch.from_numpy(np.array(el.w_prev_seq, copy=True))
            w_el_64 = torch.from_numpy(np.array(el.w_elite, dtype=np.float64, copy=True))
            ctx_t = torch.from_numpy(np.array(el.context_features, copy=True))
            ks_t = (
                None
                if el.killswitch_gross_caps is None
                else torch.from_numpy(np.array(el.killswitch_gross_caps, copy=True))
            )
            lock_t = (
                None
                if el.cn_t1_locked_weights is None
                else torch.from_numpy(np.array(el.cn_t1_locked_weights, copy=True))
            )
            out = self.policy.forward(
                w_dfl_t,
                ctx_t,
                el.fm8_partition_ids,
                w_prev=w_prev_t,
                killswitch_gross_cap=ks_t,
                cn_t1_locked_weights=lock_t,
            )
            w_pred_64 = out.w_exec.to(dtype=torch.float64)
            w_dfl_64 = w_dfl_t.to(dtype=torch.float64)
            mse = (w_pred_64 - w_el_64).pow(2).mean()
            anc = (w_pred_64 - w_dfl_64).pow(2).mean()
            total_loss = total_loss + w_m * (mse + cfg.dfl_anchor_lambda * anc)
            mse_sum += w_m * float(mse.detach().item())
            anc_sum += w_m * float(anc.detach().item())
        return _guard_autograd_fp32(total_loss, self.policy, allow_fp64_grad=True), mse_sum, anc_sum

    def _check_elite_financial_laws_msg(
        self,
        *,
        w_el_32: np.ndarray,
        w_dfl_32: np.ndarray,
        w_prev_seq: np.ndarray,
        ks_caps: np.ndarray | None,
        cn_t1_locked: np.ndarray | None,
        fm8: np.ndarray,
        idx: int,
    ) -> str | None:
        """Return violation message if `w_el_32` breaks any exchange law, else `None`."""
        cfg = self.config
        pcfg = self.prm.config
        w_el = np.asarray(w_el_32, dtype=np.float64)
        w_dfl = np.asarray(w_dfl_32, dtype=np.float64)
        w_prev_s = np.asarray(w_prev_seq, dtype=np.float64)
        t_cnt, n_cnt = w_el.shape

        max_w_lim = (
            cfg.max_abs_weight
            if pcfg.max_abs_weight is None
            else min(cfg.max_abs_weight, pcfg.max_abs_weight)
        )
        max_w_obs = float(np.max(np.abs(w_el)))
        if max_w_obs > max_w_lim + _CAP_TOL:
            return (
                f"UNVERIFIED_ELITE_REJECTED: elites[{idx}] max|w_elite|={max_w_obs:.6f} > "
                f"max_abs_weight={max_w_lim:.6f}"
            )
        if t_cnt > 1 and not bool(np.allclose(w_prev_s[1:], w_el[:-1], atol=1e-5, rtol=0.0)):
            return f"UNVERIFIED_ELITE_REJECTED: elites[{idx}] w_prev_seq[1:] != w_elite[:-1]"

        partitions = _split_fm8_partitions(fm8)
        eff_max_gross = min(cfg.max_gross, pcfg.max_gross)
        w_prev = w_prev_s[0]
        recent_hist: list[np.ndarray] = []

        for t in range(t_cnt):
            wt = w_el[t]
            ks_t = eff_max_gross if ks_caps is None else min(eff_max_gross, float(ks_caps[t]))
            for pid, p_idx in partitions:
                g_p = float(math.fsum(abs(float(wt[i])) for i in p_idx.tolist()))
                if g_p > ks_t + _CAP_TOL:
                    return (
                        f"UNVERIFIED_ELITE_REJECTED: elites[{idx}] t={t},pid={pid} "
                        f"gross={g_p:.6f} > cap={ks_t:.6f}"
                    )
                if pcfg.min_gross_floor > 0.0 and ks_t >= pcfg.min_gross_floor:
                    dfl_g = float(math.fsum(abs(float(w_dfl[t, i])) for i in p_idx.tolist()))
                    if dfl_g >= pcfg.min_gross_floor and g_p < (
                        pcfg.cash_hide_hard_ratio * pcfg.min_gross_floor - _CAP_TOL
                    ):
                        return (
                            f"UNVERIFIED_ELITE_REJECTED: elites[{idx}] cash-hiding at "
                            f"t={t},pid={pid}: gross={g_p:.6f}"
                        )
            for i in range(n_cnt):
                if (int(fm8[i]) // FM8_INSTRUMENT_STRIDE) == int(MarketId.CN_A):
                    if float(wt[i]) < -_CN_SHORT_TOL:
                        return (
                            f"UNVERIFIED_ELITE_REJECTED: elites[{idx}] CN_A short at "
                            f"t={t},asset={i}: w={wt[i]:.6f}"
                        )
                    if (
                        cn_t1_locked is not None
                        and float(wt[i]) < float(cn_t1_locked[t, i]) - _CN_T1_TOL
                    ):
                        return (
                            f"UNVERIFIED_ELITE_REJECTED: elites[{idx}] CN_A T+1 breach at "
                            f"t={t},asset={i}"
                        )
            dw_cur = wt - w_prev
            for pid, p_idx in partitions:
                dw_p = dw_cur[p_idx]
                to_p = 0.5 * float(neumaier_sum_fp64(np.abs(dw_p)))
                if recent_hist:
                    h_p = np.stack([hr[p_idx] for hr in recent_hist], axis=0)
                    dwp_row = dw_p[None, :]
                    opp_m = ((h_p > 0.0) & (dwp_row < 0.0)) | ((h_p < 0.0) & (dwp_row > 0.0))
                    max_opp = np.max(np.where(opp_m, np.abs(h_p), 0.0), axis=0)
                    flip_p = float(neumaier_sum_fp64(np.minimum(np.abs(dw_p), max_opp)))
                else:
                    flip_p = 0.0
                if (
                    to_p > pcfg.max_step_turnover + _CAP_TOL
                    or flip_p > pcfg.max_churn_flip + _CAP_TOL
                ):
                    return (
                        f"UNVERIFIED_ELITE_REJECTED: elites[{idx}] churn/turnover breach at "
                        f"t={t},pid={pid}: turnover={to_p:.4f}, flip={flip_p:.4f}"
                    )
            recent_hist.append(dw_cur)
            if len(recent_hist) > pcfg.churn_pause_bars + 1:
                del recent_hist[0]
            w_prev = wt
        return None

    def _reverify_elite_financial_laws(
        self, el: VerifiedEliteTrajectory, fm8: np.ndarray, idx: int
    ) -> None:
        """Deterministic exchange-law & anti-hack re-verification of `el.w_elite`."""
        msg = self._check_elite_financial_laws_msg(
            w_el_32=el.w_elite,
            w_dfl_32=el.w_dfl,
            w_prev_seq=el.w_prev_seq,
            ks_caps=el.killswitch_gross_caps,
            cn_t1_locked=el.cn_t1_locked_weights,
            fm8=fm8,
            idx=idx,
        )
        if msg is not None:
            raise ValueError(msg)

    def m_step(
        self,
        elites: Sequence[VerifiedEliteTrajectory],
        *,
        optimizer: torch.optim.Optimizer | None = None,
        cutoff_ts_ns: int | None = None,
    ) -> ReSTEMMStepReceipt:
        """`M-step`: Pure-`FP32` advantage-weighted supervised self-distillation with DFL anchor."""
        assert_strict_ieee_fp32_runtime(module=self.policy)
        # Always validate cutoff_ts_ns, optimizer, and elites BEFORE enabled=False early returns!
        cut = (
            None
            if cutoff_ts_ns is None
            else _validate_single_mode_a_ts(cutoff_ts_ns, "cutoff_ts_ns")
        )
        if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError(
                f"optimizer must be torch.optim.Optimizer, got {type(optimizer).__name__}"
            )
        if isinstance(elites, (str, bytes, bytearray)) or not isinstance(elites, Sequence):
            raise TypeError(
                f"elites must be Sequence[VerifiedEliteTrajectory], got {type(elites).__name__}"
            )
        cfg = self.config
        contract_sha = _scoring_contract_sha256(cfg, self.prm.config)

        # Defense-in-depth re-verification of EVERY elite entry (even when enabled=False!)
        advs = np.empty(len(elites), dtype=np.float64)
        for idx, el in enumerate(elites):
            if not isinstance(el, VerifiedEliteTrajectory):
                raise TypeError(f"elites[{idx}] must be VerifiedEliteTrajectory")
            _, _, f_dim, fm8 = _validate_elite_structure(el, f"elites[{idx}]")
            if f_dim != self.policy.config.context_dim:
                raise ValueError(
                    f"elites[{idx}].context_features dim {f_dim} != "
                    f"policy context_dim {self.policy.config.context_dim}"
                )
            if cut is not None and el.label_matured_max_ts_ns >= cut:
                raise ValueError(
                    f"IMMATURE_ELITE_REJECTED: elites[{idx}] matures at "
                    f"{el.label_matured_max_ts_ns} >= {cut} (strictly < cutoff_ts_ns required)"
                )
            adv_val = float(el.advantage_fp64)
            if adv_val <= cfg.improvement_margin:
                raise ValueError(
                    f"ELITE_MARGIN_VIOLATION: elites[{idx}] advantage={adv_val} <= "
                    f"margin={cfg.improvement_margin}"
                )
            self._reverify_elite_financial_laws(el, fm8, idx)
            expected_hmac = _compute_elite_provenance_hmac(
                window_id=el.window_id,
                candidate_idx=el.candidate_idx,
                label_matured_max_ts_ns=el.label_matured_max_ts_ns,
                fm8_partition_ids=fm8,
                w_dfl=el.w_dfl,
                w_prev_seq=el.w_prev_seq,
                w_elite=el.w_elite,
                context_features=el.context_features,
                killswitch_gross_caps=el.killswitch_gross_caps,
                cn_t1_locked_weights=el.cn_t1_locked_weights,
                net_cvar_utility=el.net_cvar_utility,
                v_dfl_utility=el.v_dfl_utility,
                advantage_fp64=el.advantage_fp64,
                zero_hack=el.zero_hack,
                killswitch_ok=el.killswitch_ok,
                fm8_ok=el.fm8_ok,
                trajectory_sha256=el.trajectory_sha256,
                scoring_contract_sha256=contract_sha,
            )
            if not hmac.compare_digest(el.provenance_hmac, expected_hmac):
                raise ValueError(
                    f"UNVERIFIED_ELITE_REJECTED: elites[{idx}] failed e_step provenance HMAC "
                    "(forged or cross-objective replay)"
                )
            advs[idx] = adv_val

        if not cfg.enabled or not self.policy.config.enabled:
            return ReSTEMMStepReceipt(
                enabled=False,
                updated=False,
                n_elites_used=0,
                epochs_run=0,
                loss_before_fp64=0.0,
                loss_after_fp64=0.0,
                distill_mse_fp64=0.0,
                anchor_loss_fp64=0.0,
                grad_norm_fp64=0.0,
                param_delta_l2_fp64=0.0,
                mean_elite_advantage_fp64=0.0,
            )
        if len(elites) == 0:
            return ReSTEMMStepReceipt(
                enabled=True,
                updated=False,
                n_elites_used=0,
                epochs_run=0,
                loss_before_fp64=0.0,
                loss_after_fp64=0.0,
                distill_mse_fp64=0.0,
                anchor_loss_fp64=0.0,
                grad_norm_fp64=0.0,
                param_delta_l2_fp64=0.0,
                mean_elite_advantage_fp64=0.0,
            )

        # Overflow-free clipped-exp advantage weighting in exact FP64 (zero RuntimeWarnings!)
        log_cap = math.log(cfg.max_adv_weight)
        temp = float(cfg.advantage_temperature)
        log_w = np.array(
            [_safe_clipped_pos_ratio_fp64(float(a_i), temp, log_cap) for a_i in advs],
            dtype=np.float64,
        )
        log_w = log_w - float(np.max(log_w))
        exp_w = np.array(
            [math.exp(float(d)) if float(d) >= -745.0 else 0.0 for d in log_w],
            dtype=np.float64,
        )
        alpha = exp_w / float(neumaier_sum_fp64(exp_w))

        opt = (
            optimizer
            if optimizer is not None
            else torch.optim.Adam(self.policy.parameters(), lr=cfg.learning_rate)
        )
        snap_before = [p.detach().to(dtype=torch.float64).clone() for p in self.policy.parameters()]

        with torch.no_grad():
            loss0_t, _, _ = self._compute_m_step_loss(elites, alpha)
            loss_before = float(loss0_t.item())

        last_grad_norm = 0.0
        for _ in range(cfg.m_step_epochs):
            opt.zero_grad(set_to_none=True)
            loss_t, _, _ = self._compute_m_step_loss(elites, alpha)
            loss_t.backward()
            # Upward FP64 global gradient norm clipping
            sq_terms = [
                float(p.grad.detach().to(dtype=torch.float64).pow(2).sum().item())
                for p in self.policy.parameters()
                if p.grad is not None
            ]
            gnorm = math.sqrt(float(neumaier_sum_fp64(sq_terms))) if sq_terms else 0.0
            last_grad_norm = gnorm
            if gnorm > cfg.grad_clip_norm and gnorm > 0.0:
                scale = cfg.grad_clip_norm / gnorm
                with torch.no_grad():
                    for p in self.policy.parameters():
                        if p.grad is not None:
                            p.grad.mul_(scale)
            opt.step()
            assert_strict_ieee_fp32_runtime(module=self.policy)

        with torch.no_grad():
            loss_end_t, mse_end, anc_end = self._compute_m_step_loss(elites, alpha)
            loss_after = float(loss_end_t.item())
            diff_sq = [
                float((p.detach().to(dtype=torch.float64) - pb).pow(2).sum().item())
                for p, pb in zip(self.policy.parameters(), snap_before, strict=True)
            ]
            delta_l2 = math.sqrt(float(neumaier_sum_fp64(diff_sq)))

        return ReSTEMMStepReceipt(
            enabled=True,
            updated=True,
            n_elites_used=len(elites),
            epochs_run=cfg.m_step_epochs,
            loss_before_fp64=loss_before,
            loss_after_fp64=loss_after,
            distill_mse_fp64=float(mse_end),
            anchor_loss_fp64=float(anc_end),
            grad_norm_fp64=float(last_grad_norm),
            param_delta_l2_fp64=float(delta_l2),
            mean_elite_advantage_fp64=float(neumaier_sum_fp64(advs)) / float(advs.size),
        )

    def run_iteration(
        self,
        curriculum: PrioritizedRegretCurriculum,
        *,
        batch_size: int = 2,
        replace: bool = False,
        cutoff_ts_ns: int | None = None,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> tuple[ReSTEMEStepResult, ReSTEMMStepReceipt]:
        """Run one full `PLR sample -> E-step verify -> M-step distill -> PLR update` cycle."""
        assert_strict_ieee_fp32_runtime(module=self.policy)
        if not isinstance(curriculum, PrioritizedRegretCurriculum):
            raise TypeError(
                f"curriculum must be PrioritizedRegretCurriculum, got {type(curriculum).__name__}"
            )
        specs = curriculum.sample(batch_size=batch_size, replace=replace, cutoff_ts_ns=cutoff_ts_ns)
        tapes: list[FrontierRolloutTape] = []
        for sp in specs:
            if sp.tape is None:
                raise ValueError(f"Window {sp.window_id!r} has no attached FrontierRolloutTape")
            tapes.append(sp.tape)
        e_res = self.e_step(tapes, cutoff_ts_ns=cutoff_ts_ns, curriculum=curriculum)
        m_res = self.m_step(e_res.elites, optimizer=optimizer, cutoff_ts_ns=cutoff_ts_ns)
        return e_res, m_res


# ---------------------------------------------------------------------------
# Engine 4: MinimaxCVaRVerifiedLookahead + B4 Adversarial Crowding Self-Play
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StressScenarioSpec:
    """Causal execution stress scenario parameters executed LIVE in `WorldStepperV3SoA`."""

    name: str
    spread_commission_mult: float = 1.0
    sigma_mult: float = 1.0
    adv_mult: float = 1.0
    ow_lambda_mult: float = 1.0
    return_shock_sigma: float = 0.0  # e.g. -3.0 => -3sigma adverse bar shock
    correlation_spike: float = 0.0  # in [0, 1]; 1.0 => synchronous cross-asset shock
    extra_half_spread_bps: float = 0.0  # modeled bid-ask slippage added to commission_ppb

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("StressScenarioSpec.name must be non-empty str")
        _require_finite_float(
            self.spread_commission_mult, "spread_commission_mult", min_value=0.0, strict_min=True
        )
        _require_finite_float(self.sigma_mult, "sigma_mult", min_value=0.0, strict_min=True)
        _require_finite_float(self.adv_mult, "adv_mult", min_value=1e-4, strict_min=False)
        _require_finite_float(self.ow_lambda_mult, "ow_lambda_mult", min_value=0.0)
        _require_finite_float(self.return_shock_sigma, "return_shock_sigma")
        _require_finite_float(
            self.correlation_spike, "correlation_spike", min_value=0.0, max_value=1.0
        )
        _require_finite_float(self.extra_half_spread_bps, "extra_half_spread_bps", min_value=0.0)


def default_stress_scenarios() -> tuple[StressScenarioSpec, ...]:
    """Canonical 4 causal stress scenarios (normal, 3x crunch, -3sigma crash, corr spike)."""
    return (
        StressScenarioSpec(
            name="NORMAL",
            spread_commission_mult=1.0,
            sigma_mult=1.0,
            adv_mult=1.0,
            ow_lambda_mult=1.0,
            return_shock_sigma=0.0,
            correlation_spike=0.0,
            extra_half_spread_bps=0.0,
        ),
        StressScenarioSpec(
            name="LIQUIDITY_CRUNCH_3X",
            spread_commission_mult=3.0,
            sigma_mult=1.5,
            adv_mult=1.0 / 3.0,
            ow_lambda_mult=1.75,
            return_shock_sigma=-0.5,
            correlation_spike=0.4,
            extra_half_spread_bps=15.0,
        ),
        StressScenarioSpec(
            name="CRASH_MINUS_3SIGMA",
            spread_commission_mult=2.5,
            sigma_mult=2.5,
            adv_mult=0.45,
            ow_lambda_mult=1.5,
            return_shock_sigma=-3.0,
            correlation_spike=0.85,
            extra_half_spread_bps=10.0,
        ),
        StressScenarioSpec(
            name="CORRELATION_SPIKE",
            spread_commission_mult=2.0,
            sigma_mult=2.0,
            adv_mult=0.55,
            ow_lambda_mult=1.4,
            return_shock_sigma=-2.0,
            correlation_spike=1.0,
            extra_half_spread_bps=8.0,
        ),
    )


def build_causal_19q_stress_scenarios(
    q19_log_returns: np.ndarray | Tensor,
    *,
    base_sigma_daily: float = 0.015,
) -> tuple[StressScenarioSpec, ...]:
    """Calibrate the 4 canonical stress scenarios strictly from causal `19Q` quantile outputs.

    Expects `q19_log_returns` with trailing dimension `19` (strictly non-decreasing across the 19
    canonical quantile levels `[0.01, ..., 0.99]`; index 0 = `q01`, index 2 = `q05`, index 9 =
    `q50`, index 16 = `q95`, index 18 = `q99`). Zero future data!
    """
    arr = _coerce_strict_ieee_float64_nd(
        q19_log_returns, "q19_log_returns", allow_sequence=True, allow_torch=True
    )
    sig_b = _require_finite_float(
        base_sigma_daily, "base_sigma_daily", min_value=1e-6, strict_min=False
    )
    if arr.ndim < 1 or int(arr.shape[-1]) != 19:
        raise ValueError(f"q19_log_returns trailing dim must be 19, got {arr.shape}")
    if arr.size < 19:
        raise ValueError(f"q19_log_returns must be non-empty (got shape {arr.shape})")
    with np.errstate(over="ignore", invalid="ignore"):
        q_diffs = arr[..., 1:] - arr[..., :-1]
    if bool(((arr[..., 1:] < arr[..., :-1]) & (q_diffs < -1e-9)).any()):
        raise ValueError(
            "NON_MONOTONIC_19Q_REJECTED: quantile crossing detected in q19_log_returns"
        )

    def _safe_median_col(col: np.ndarray) -> float:
        s = np.sort(col)
        m_len = int(s.size)
        mid = m_len // 2
        if m_len % 2 == 1:
            return float(s[mid])
        return 0.5 * float(s[mid - 1]) + 0.5 * float(s[mid])

    def _safe_span_ratio(hi_v: float, lo_v: float, denom: float, cap: float) -> float:
        base_d, exp2_d = _exact_nonneg_diff_scaled_fp64(hi_v, lo_v)
        if base_d <= 0.0:
            return 0.0
        if exp2_d > 0:
            return _safe_clipped_pos_ratio_fp64(base_d, 0.5 * denom, cap)
        return _safe_clipped_pos_ratio_fp64(base_d, denom, cap)

    flat = arr.reshape(-1, 19)
    q01 = _safe_median_col(flat[:, 0])
    q05 = _safe_median_col(flat[:, 2])
    q50 = _safe_median_col(flat[:, 9])
    q95 = _safe_median_col(flat[:, 16])

    # Normal distribution 90% span is 2 * 1.6448536 * sigma ~= 3.2897 * sigma
    disp_mult = max(_safe_span_ratio(q95, q05, 3.289707 * sig_b, 4.0), 0.75)
    crash_z = -max(_safe_span_ratio(q50, q01, sig_b, 6.0), 2.5)
    corr_z = -max(_safe_span_ratio(q50, q05, sig_b, 4.5), 1.5)

    return (
        StressScenarioSpec(name="NORMAL", sigma_mult=max(0.5, min(disp_mult, 1.5))),
        StressScenarioSpec(
            name="LIQUIDITY_CRUNCH_3X",
            spread_commission_mult=3.0,
            sigma_mult=1.5 * disp_mult,
            adv_mult=1.0 / 3.0,
            ow_lambda_mult=1.75,
            return_shock_sigma=-0.5 * disp_mult,
            correlation_spike=0.4,
            extra_half_spread_bps=15.0 * disp_mult,
        ),
        StressScenarioSpec(
            name="CRASH_MINUS_3SIGMA",
            spread_commission_mult=2.5,
            sigma_mult=2.0 * disp_mult,
            adv_mult=max(0.20, 0.50 / disp_mult),
            ow_lambda_mult=1.5,
            return_shock_sigma=crash_z,
            correlation_spike=0.85,
            extra_half_spread_bps=10.0 * disp_mult,
        ),
        StressScenarioSpec(
            name="CORRELATION_SPIKE",
            spread_commission_mult=2.0,
            sigma_mult=1.75 * disp_mult,
            adv_mult=max(0.25, 0.60 / disp_mult),
            ow_lambda_mult=1.4,
            return_shock_sigma=corr_z,
            correlation_spike=1.0,
            extra_half_spread_bps=8.0 * disp_mult,
        ),
    )


def _validate_ma_step_config_nonneg(ma: MaStepConfigPy) -> tuple[int, int, int]:
    """Validate `B4` `MaStepConfigPy` impact/crowding coefficients are strict non-negative ints."""
    pred_k = _require_strict_int(ma.pred_impact_k_ppb, "ma_config.pred_impact_k_ppb", min_value=0)
    mm_k = _require_strict_int(ma.mm_toxicity_k_ppb, "ma_config.mm_toxicity_k_ppb", min_value=0)
    crowd_k = _require_strict_int(
        ma.mom_crowd_mult_ppb, "ma_config.mom_crowd_mult_ppb", min_value=0
    )
    return pred_k, mm_k, crowd_k


@dataclass(frozen=True)
class AdversarialCrowdingConfig:
    """`B4` `MaStepConfigPy` / `SelfPlayLeagueManager`-calibrated adversarial crowding check."""

    enabled: bool = True
    adv_liquidity_drain_frac: float = 0.55  # opponent drains 55% of top/bar ADV!
    opposite_flow_squeeze_scale: float = 1.0  # scales B4 predator + MM toxicity squeeze
    ma_config: MaStepConfigPy | None = None

    def __post_init__(self) -> None:
        _require_strict_bool(self.enabled, "enabled")
        _require_finite_float(
            self.adv_liquidity_drain_frac,
            "adv_liquidity_drain_frac",
            min_value=0.0,
            max_value=0.95,
        )
        _require_finite_float(
            self.opposite_flow_squeeze_scale, "opposite_flow_squeeze_scale", min_value=0.0
        )
        if self.ma_config is not None:
            if not isinstance(self.ma_config, MaStepConfigPy):
                raise TypeError(
                    f"ma_config must be MaStepConfigPy, got {type(self.ma_config).__name__}"
                )
            _validate_ma_step_config_nonneg(self.ma_config)


@dataclass(frozen=True)
class AdversarialCrowdingReport:
    """Audit report from `B4`-compatible adversarial crowding self-play stress check."""

    enabled: bool
    adv_mult_applied: float
    squeeze_bps_applied: float
    predator_frontrun_bps: float
    mm_toxicity_bps: float
    myopic_crowded_utility: float
    minimax_crowded_utility: float
    crowding_gain_over_myopic: float


def make_b4_league_policy_fn(
    policy: FrontierF5ExecutionPolicy,
    *,
    fm8_partition_ids: np.ndarray,
    w_dfl_provider: Callable[[CausalMaObservation], np.ndarray],
    context_provider: Callable[[CausalMaObservation], np.ndarray],
    max_gross: float = 1.0,
) -> Callable[[CausalMaObservation], list[int]]:
    """Wrap `FrontierF5ExecutionPolicy` as a causal `SelfPlayLeagueManager` `PolicyFn`."""
    if not isinstance(policy, FrontierF5ExecutionPolicy):
        raise TypeError(f"policy must be FrontierF5ExecutionPolicy, got {type(policy).__name__}")
    assert_strict_ieee_fp32_runtime(module=policy)
    if not callable(w_dfl_provider):
        raise TypeError("w_dfl_provider must be callable")
    if not callable(context_provider):
        raise TypeError("context_provider must be callable")
    fm8 = validate_fm8_partition_ids(fm8_partition_ids)
    g_cap = _require_finite_float(max_gross, "max_gross", min_value=0.0, strict_min=True)
    partitions = _split_fm8_partitions(fm8)

    def _to_strict_tensor(raw: Any, name: str) -> Tensor:
        if isinstance(raw, Tensor):
            assert_strict_ieee_fp32_runtime(raw, require_float=True, require_finite=True)
            return raw.detach().to(device="cpu")
        if isinstance(raw, np.ndarray):
            assert_strict_ieee_fp32_runtime(raw, require_float=True, require_finite=True)
            return torch.from_numpy(np.array(raw, copy=True))
        arr64 = _coerce_strict_ieee_float64_nd(raw, name, allow_sequence=True, allow_torch=False)
        return torch.from_numpy(arr64)

    def _policy_fn(obs: CausalMaObservation) -> list[int]:
        assert_strict_ieee_fp32_runtime(module=policy)
        n_a = len(obs.asset_uids)
        if int(fm8.shape[0]) != n_a:
            raise ValueError(f"FM-8 length {fm8.shape[0]} != obs assets {n_a}")
        w_dfl_t = _to_strict_tensor(w_dfl_provider(obs), "w_dfl_provider(obs)")
        ctx_t = _to_strict_tensor(context_provider(obs), "context_provider(obs)")
        nav_usd = max(float(obs.nav_femto) / float(FEMTO_SCALE), _EPS_NAV)
        prev_w = np.zeros(n_a, dtype=np.float64)
        ref_px = np.zeros(n_a, dtype=np.float64)
        for i in range(n_a):
            raw_px: int | None = obs.prev_close_px_i64[i]
            if (raw_px is None or raw_px <= 0) and obs.open_px_available:
                raw_px = obs.open_px_i64[i]
            if raw_px is None or raw_px <= 0:
                raw_px = obs.anchor_px_i64[i]
            if raw_px is not None and raw_px > 0:
                px_i = float(raw_px) / float(PRICE_TICK_SCALE)
                ref_px[i] = px_i
                prev_w[i] = ((float(obs.agent_qty_micro[i]) / float(QTY_MICRO_SCALE)) * px_i) / (
                    nav_usd
                )
        prev_w_t = torch.from_numpy(prev_w)
        ks_in = g_cap if g_cap <= 1.0 else None
        with torch.no_grad():
            out = policy.forward(
                w_dfl_t,
                ctx_t,
                fm8,
                w_prev=prev_w_t,
                killswitch_gross_cap=ks_in,
            )
            w_tgt = out.w_exec.detach().cpu().numpy().astype(np.float64)
        # Preserve legal max_gross > 1.0 while still enforcing g_cap < policy.config.max_gross.
        if g_cap > 1.0:
            for _, p_idx in partitions:
                gp = float(math.fsum(abs(float(w_tgt[j])) for j in p_idx.tolist()))
                if gp > g_cap:
                    w_tgt[p_idx] = w_tgt[p_idx] * (g_cap / gp)
        orders: list[int] = []
        for i in range(n_a):
            if ref_px[i] <= 0.0:
                orders.append(0)
            else:
                raw_qty_f = ((w_tgt[i] * nav_usd) / ref_px[i]) * float(QTY_MICRO_SCALE)
                if (not math.isfinite(raw_qty_f)) or abs(raw_qty_f) > _MAX_SAFE_I64_F64:
                    raise OverflowError(
                        f"ORDER_QTY_INT64_OVERFLOW: asset={i} target qty {raw_qty_f!r} "
                        "exceeds signed int64 bounds"
                    )
                tgt_qty = int(round(raw_qty_f))
                delta_qty = tgt_qty - int(obs.agent_qty_micro[i])
                if delta_qty < INT64_MIN or delta_qty > INT64_MAX:
                    raise OverflowError(
                        f"ORDER_QTY_INT64_OVERFLOW: asset={i} order qty {delta_qty} "
                        "exceeds signed int64 bounds"
                    )
                orders.append(delta_qty)
        return orders

    return _policy_fn


@dataclass(frozen=True)
class MinimaxLookaheadConfig:
    """Immutable configuration for `MinimaxCVaRVerifiedLookahead` (`F5` / `OMNI_5FAM` ONLY)."""

    family_id: str = "F5"
    architecture_variant: str | None = None
    enabled: bool = True
    horizon_steps: int = 4
    beam_width: int = 4
    beam_rounds: int = 2
    max_abs_weight: float = 0.50
    max_gross: float = 1.0
    min_gross_floor: float = 0.0
    lambda_cvar: float = 2.0
    lambda_prm: float = 0.25
    lambda_terminal_track: float = 0.05  # penalizes non-completion per ml4t-rl-execution
    cvar_p_tail: float = 0.10
    cvar_tau: float = 1e-3
    causal_model_based: bool = True  # True => builds stress bars strictly from step-0 causal state!
    default_sigma_daily: float = 0.015
    default_adv_shares: float = 50_000.0
    default_commission_bps: float = 2.0
    include_b4_crowding: bool = True
    seed: int = 150477
    omp_num_threads: int = 0

    def __post_init__(self) -> None:
        assert_stage4_rl_f5_only(self.family_id, architecture_variant=self.architecture_variant)
        _require_strict_bool(self.enabled, "enabled")
        _require_strict_bool(self.causal_model_based, "causal_model_based")
        _require_strict_bool(self.include_b4_crowding, "include_b4_crowding")
        _require_strict_int(self.horizon_steps, "horizon_steps", min_value=1)
        _require_strict_int(self.beam_width, "beam_width", min_value=1)
        _require_strict_int(self.beam_rounds, "beam_rounds", min_value=1)
        _require_finite_float(self.max_abs_weight, "max_abs_weight", min_value=0.0, strict_min=True)
        _require_finite_float(self.max_gross, "max_gross", min_value=0.0, strict_min=True)
        _require_finite_float(self.min_gross_floor, "min_gross_floor", min_value=0.0)
        _require_finite_float(self.lambda_cvar, "lambda_cvar", min_value=0.0)
        _require_finite_float(self.lambda_prm, "lambda_prm", min_value=0.0)
        _require_finite_float(self.lambda_terminal_track, "lambda_terminal_track", min_value=0.0)
        _require_finite_float(
            self.cvar_p_tail,
            "cvar_p_tail",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
        )
        _require_finite_float(self.cvar_tau, "cvar_tau", min_value=0.0, strict_min=True)
        _require_finite_float(
            self.default_sigma_daily, "default_sigma_daily", min_value=1e-6, strict_min=False
        )
        _require_finite_float(
            self.default_adv_shares, "default_adv_shares", min_value=1.0, strict_min=False
        )
        _require_finite_float(self.default_commission_bps, "default_commission_bps", min_value=0.0)
        _require_strict_int(self.seed, "seed", min_value=0, max_value=_MAX_SEED_I64)
        _require_strict_int(self.omp_num_threads, "omp_num_threads", min_value=0)


@dataclass(frozen=True)
class MinimaxLookaheadPlan:
    """Output plan from `MinimaxCVaRVerifiedLookahead.plan(...)`."""

    enabled: bool
    minimax_action: np.ndarray  # float32[N]: step-0 optimal target weight for policy distillation
    minimax_schedule: np.ndarray  # float32[H, N]: full H-step minimax-optimal execution schedule
    myopic_schedule: np.ndarray  # float32[H, N]: naive 1-step instant execution baseline
    scenario_names: tuple[str, ...]
    candidate_labels: tuple[str, ...]
    selected_candidate_idx: int
    selected_candidate_label: str
    worst_scenario_name: str
    minimax_worst_case_utility: float
    minimax_mean_utility: float
    myopic_worst_case_utility: float
    myopic_mean_utility: float
    minimax_gain_over_myopic: float
    scenario_utilities_fp64: np.ndarray  # float64[M, S]
    effective_gross_cap: float
    crowding_report: AdversarialCrowdingReport | None
    worlds_executed: int


def _scale_px_i64(base_px: int, mult: float) -> int:
    m = max(mult, 1e-4)
    if float(base_px) >= float(_MAX_I64_SAFE_PX) / m:
        return _MAX_I64_SAFE_PX
    val = round(float(base_px) * m)
    return int(min(max(val, 1), _MAX_I64_SAFE_PX))


def _safe_scale_add_i64(
    base_f64: np.ndarray,
    mult: float,
    add: float = 0.0,
    *,
    min_val: int = 0,
) -> np.ndarray:
    """Compute `clamp(round(base * mult + add), min_val, INT64_MAX - 1024)` without warnings."""
    out = np.empty(base_f64.shape, dtype=np.int64)
    hi = _MAX_SAFE_I64_F64
    hi_int = INT64_MAX - 1024
    lo_f = float(min_val)
    flat_in = base_f64.ravel()
    flat_out = out.ravel()
    for i in range(flat_in.size):
        b = float(flat_in[i])
        if b == 0.0 or mult == 0.0:
            val = add
        elif mult > 1.0 and abs(b) > hi / mult:
            val = math.copysign(hi, b)
        else:
            prod = b * mult
            val = hi if (add > 0.0 and prod > hi - add) else (prod + add)
        if not math.isfinite(val) or val >= hi:
            flat_out[i] = hi_int if (val > 0.0 or not math.isfinite(val)) else min_val
        elif val <= lo_f:
            flat_out[i] = min_val
        else:
            flat_out[i] = int(round(val))
    return out


def _safe_scale_u64(base_val: int, mult: float) -> int:
    """Compute `clamp(round(base_val * mult), 0, 2**64 - 1)` without OverflowError or warnings."""
    if base_val <= 0 or mult <= 0.0:
        return 0
    cap_f = float(_U64_MAX)
    b_f = float(base_val)
    if mult >= 1.0 and b_f >= cap_f / mult:
        return _U64_MAX
    scaled = b_f * mult
    if (not math.isfinite(scaled)) or scaled >= cap_f:
        return _U64_MAX
    return min(max(int(round(scaled)), 0), _U64_MAX)


class MinimaxCVaRVerifiedLookahead:
    """Model-based stress-scenario beam search over `WorldStepperV3SoA` + fast distillation.

    Plans over `M` candidate multi-step execution schedules across causal `19Q` stress scenarios
    plus `B4` adversarial crowding perturbation inside isolated per-`FM-8`-partition C++20
    `WorldStepperV3SoA` worlds (zero-cost rollback — never mutates caller's tape!), chooses the
    minimax worst-case CVaR-optimal schedule, and provides `distill_loss(policy_out, action)` so
    live policy inference stays single-pass `< 1 ms`.
    """

    def __init__(
        self,
        config: MinimaxLookaheadConfig | None = None,
        *,
        scenarios: Sequence[StressScenarioSpec] | None = None,
        crowding_config: AdversarialCrowdingConfig | None = None,
        prm: VerifiableFinancialPRM | None = None,
    ) -> None:
        assert_strict_ieee_fp32_runtime()
        if config is not None and not isinstance(config, MinimaxLookaheadConfig):
            raise TypeError(f"config must be MinimaxLookaheadConfig, got {type(config).__name__}")
        if crowding_config is not None and not isinstance(
            crowding_config, AdversarialCrowdingConfig
        ):
            raise TypeError(
                f"crowding_config must be AdversarialCrowdingConfig, "
                f"got {type(crowding_config).__name__}"
            )
        if prm is not None and not isinstance(prm, VerifiableFinancialPRM):
            raise TypeError(f"prm must be VerifiableFinancialPRM, got {type(prm).__name__}")
        self.config = MinimaxLookaheadConfig() if config is None else config
        if scenarios is None:
            self.scenarios: tuple[StressScenarioSpec, ...] = default_stress_scenarios()
        else:
            sc_tuple = tuple(scenarios)
            for s_i, sc in enumerate(sc_tuple):
                if not isinstance(sc, StressScenarioSpec):
                    raise TypeError(
                        f"scenarios[{s_i}] must be StressScenarioSpec, got {type(sc).__name__}"
                    )
            self.scenarios = sc_tuple
        if len(self.scenarios) < 1:
            raise ValueError("MinimaxCVaRVerifiedLookahead requires at least 1 StressScenarioSpec")
        self.crowding_config = (
            AdversarialCrowdingConfig(enabled=self.config.include_b4_crowding)
            if crowding_config is None
            else crowding_config
        )
        self.prm = (
            prm
            if prm is not None
            else VerifiableFinancialPRM(
                PRMConfig(
                    family_id=self.config.family_id,
                    architecture_variant=self.config.architecture_variant,
                    max_gross=self.config.max_gross,
                    min_gross_floor=self.config.min_gross_floor,
                    use_potential_shaping=False,
                    cvar_p_tail=self.config.cvar_p_tail,
                    cvar_tau=self.config.cvar_tau,
                    lambda_cvar=self.config.lambda_cvar,
                    lambda_prm=self.config.lambda_prm,
                )
            )
        )

    def _build_b4_crowding_scenario(
        self,
        *,
        opponent_flow_intensity: float = 0.0,
    ) -> tuple[StressScenarioSpec, float, float]:
        """Translate frozen `B4` `MaStepConfigPy` params into an adversarial crowding scenario."""
        cc = self.crowding_config
        ma = MaStepConfigPy() if cc.ma_config is None else cc.ma_config
        pred_k, mm_k, crowd_k = _validate_ma_step_config_nonneg(ma)
        scale = cc.opposite_flow_squeeze_scale * (1.0 + max(0.0, opponent_flow_intensity))
        pred_bps = (float(pred_k) / float(RATE_PPB_SCALE)) * 1e4 * scale
        mm_bps = (float(mm_k) / float(RATE_PPB_SCALE)) * 1e4 * 0.25 * scale
        squeeze_bps = pred_bps + mm_bps
        adv_mult = max(0.05, 1.0 - cc.adv_liquidity_drain_frac)
        crowd_mult = 1.0 + (float(crowd_k) / float(RATE_PPB_SCALE)) * scale
        spec = StressScenarioSpec(
            name="B4_ADVERSARIAL_CROWDING",
            spread_commission_mult=max(2.0, crowd_mult * 1.5),
            sigma_mult=max(1.5, crowd_mult),
            adv_mult=adv_mult,
            ow_lambda_mult=max(1.5, crowd_mult * 1.35),
            return_shock_sigma=-1.25 * min(scale, 2.5),
            correlation_spike=0.75,
            extra_half_spread_bps=squeeze_bps,
        )
        return spec, float(pred_bps), float(mm_bps)

    def _materialize_scenario_sub_tape(
        self,
        sub_tape: FrontierRolloutTape,
        scenario: StressScenarioSpec,
        h_steps: int,
        *,
        expected_returns: np.ndarray | None = None,
        target_sign: np.ndarray | None = None,
        eff_cap: float,
        require_mode_a: bool = True,
        decision_cutoff_ts_ns: int | None = None,
    ) -> FrontierRolloutTape:
        """Build an isolated scenario `FrontierRolloutTape` (zero mutation to original tape)."""
        cfg = self.config
        if not cfg.causal_model_based:
            if decision_cutoff_ts_ns is None:
                raise ValueError(
                    "UNMATURED_HISTORICAL_REPLAY_FORBIDDEN: causal_model_based=False requires "
                    "explicit decision_cutoff_ts_ns maturity gate"
                )
            cutoff_i = _require_strict_int(decision_cutoff_ts_ns, "decision_cutoff_ts_ns")
            is_mode_a_chk = bool(require_mode_a) or (sub_tape.data_mode == DataMode.MODE_A_PRE2024)
            if is_mode_a_chk and cutoff_i >= SEAL_CUTOFF_TS_NS:
                raise SealViolationError(
                    f"Mode A seal violation: decision_cutoff_ts_ns={cutoff_i} >= "
                    f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                )
            n_rep = min(int(h_steps), int(sub_tape.n_steps))
            if n_rep > 0:
                max_mat_ns = max(
                    int(np.max(sub_tape.label_matured_ts_ns[:n_rep])),
                    int(np.max(sub_tape.close_ts_ns[:n_rep])),
                )
                if max_mat_ns > cutoff_i:
                    raise ValueError(
                        f"UNMATURED_HISTORICAL_REPLAY_FORBIDDEN: replay bars [0:{n_rep}] mature at "
                        f"{max_mat_ns} > decision_cutoff_ts_ns ({cutoff_i})"
                    )
        n_p = sub_tape.n_assets
        prev_px = np.empty((h_steps, n_p), dtype=np.int64)
        open_px = np.empty((h_steps, n_p), dtype=np.int64)
        close_px = np.empty((h_steps, n_p), dtype=np.int64)

        if sub_tape.sigma_q32 is not None:
            sig0 = sub_tape.sigma_q32[0].astype(np.float64) / float(Q32_ONE)
        else:
            sig0 = np.full(n_p, cfg.default_sigma_daily, dtype=np.float64)
        sig0 = np.maximum(sig0, 1e-5)

        if sub_tape.adv_micro is not None:
            adv0 = sub_tape.adv_micro[0].astype(np.float64)
        else:
            adv0 = np.full(n_p, cfg.default_adv_shares * float(QTY_MICRO_SCALE), dtype=np.float64)

        if sub_tape.commission_ppb is not None:
            comm0 = sub_tape.commission_ppb[0].astype(np.float64)
        else:
            comm0 = np.full(n_p, cfg.default_commission_bps * 1e5, dtype=np.float64)

        extra_ppb = scenario.extra_half_spread_bps * 1e5  # 1 bps = 1e-4 = 1e5 ppb
        adv_out = np.empty((h_steps, n_p), dtype=np.int64)
        sig_out = np.empty((h_steps, n_p), dtype=np.int64)
        comm_out = np.empty((h_steps, n_p), dtype=np.int64)

        # Deterministic synthetic clocks anchored cleanly inside [EARLIEST_VALID_TS_NS, ceiling]
        # where ceiling is SEAL_CUTOFF_TS_NS - 1 in Mode A and _MAX_VALID_TS_NS (< 2**62) in Mode B.
        dec0 = int(sub_tape.decision_ts_ns[0])
        bar_dt = 60_000_000_000  # 60s causal synthetic lookahead step
        if sub_tape.n_steps >= h_steps and not cfg.causal_model_based:
            dec_ts = sub_tape.decision_ts_ns[:h_steps].copy()
            opn_ts = sub_tape.open_ts_ns[:h_steps].copy()
            cls_ts = sub_tape.close_ts_ns[:h_steps].copy()
            mat_ts = sub_tape.label_matured_ts_ns[:h_steps].copy()
        else:
            is_mode_a = bool(require_mode_a) or (sub_tape.data_mode == DataMode.MODE_A_PRE2024)
            ceiling = (SEAL_CUTOFF_TS_NS - 1) if is_mode_a else _MAX_VALID_TS_NS
            n_spans = 3 * h_steps - 1
            if dec0 + n_spans * bar_dt <= ceiling:
                start_dec = dec0
                step_ns = bar_dt
            elif ceiling - dec0 >= n_spans:
                start_dec = dec0
                step_ns = (ceiling - dec0) // n_spans
            else:
                step_ns = 1
                start_dec = ceiling - n_spans
            if start_dec < EARLIEST_VALID_TS_NS:
                raise ValueError(
                    f"horizon_steps={h_steps} cannot fit inside valid timestamp range "
                    f"[{EARLIEST_VALID_TS_NS}, {ceiling}]"
                )
            dec_ts = np.array([start_dec + 3 * t * step_ns for t in range(h_steps)], dtype=np.int64)
            opn_ts = np.array(
                [start_dec + (3 * t + 1) * step_ns for t in range(h_steps)], dtype=np.int64
            )
            cls_ts = np.array(
                [start_dec + (3 * t + 2) * step_ns for t in range(h_steps)], dtype=np.int64
            )
            mat_ts = cls_ts.copy()

        inv_sqrt_h = 1.0 / math.sqrt(float(max(h_steps, 1)))
        is_cn = (int(sub_tape.fm8_partition_ids[0]) // FM8_INSTRUMENT_STRIDE) == int(MarketId.CN_A)

        if cfg.causal_model_based:
            # STRICTLY CAUSAL: reads ONLY step-0 pre-open `prev_close_px_i64[0]`, `sig0`, `adv0`!
            cur_px = sub_tape.prev_close_px_i64[0].astype(np.int64).copy()
            sig0_q32 = sig0 * float(Q32_ONE)
            adv_t = _safe_scale_add_i64(adv0, scenario.adv_mult, 0.0, min_val=1)
            sig_t = _safe_scale_add_i64(sig0_q32, scenario.sigma_mult, 0.0, min_val=0)
            comm_t = _safe_scale_add_i64(
                comm0, scenario.spread_commission_mult, extra_ppb, min_val=0
            )
            for t in range(h_steps):
                prev_px[t] = cur_px
                adv_out[t] = adv_t
                sig_out[t] = sig_t
                comm_out[t] = comm_t

                next_px = np.empty(n_p, dtype=np.int64)
                for i in range(n_p):
                    mu_i = 0.0 if expected_returns is None else float(expected_returns[i]) / h_steps
                    # Under adverse shock, squeeze acts against target direction on crowding/crash
                    base_shock = scenario.return_shock_sigma * (float(sig0[i]) * inv_sqrt_h)
                    if scenario.correlation_spike >= 0.99 or is_cn:
                        dir_shock = base_shock
                    elif target_sign is not None and float(target_sign[i]) != 0.0:
                        sgn = 1.0 if float(target_sign[i]) > 0.0 else -1.0
                        # Blend synchronous market drop (corr_spike) + directional squeeze
                        c_sp = scenario.correlation_spike
                        t_sync = 0.0 if c_sp == 0.0 else c_sp * base_shock
                        t_dir = 0.0 if c_sp == 1.0 else (1.0 - c_sp) * sgn * base_shock
                        dir_shock = t_sync + t_dir
                    else:
                        dir_shock = base_shock
                    # Guard against inf - inf -> NaN (never allow min(0.5, nan) -> +0.5 rally!)
                    if math.isnan(base_shock) or math.isnan(dir_shock):
                        raise ValueError("NON_FINITE_SCENARIO_SHOCK: NaN shock in lookahead")
                    if (
                        math.isinf(mu_i)
                        and math.isinf(dir_shock)
                        and math.copysign(1.0, mu_i) != math.copysign(1.0, dir_shock)
                    ):
                        raise ValueError(
                            "NON_FINITE_SCENARIO_SHOCK: indeterminate inf - inf in mu_i + dir_shock"
                        )
                    if abs(mu_i) >= 0.5 * sys.float_info.max or (
                        abs(dir_shock) >= 0.5 * sys.float_info.max
                    ):
                        half_tot = 0.5 * mu_i + 0.5 * dir_shock
                        if math.isnan(half_tot):
                            raise ValueError("NON_FINITE_SCENARIO_SHOCK: NaN in mu_i + dir_shock")
                        tot_ret = (
                            0.5
                            if half_tot > 0.25
                            else (-0.5 if half_tot < -0.25 else 2.0 * half_tot)
                        )
                    else:
                        tot_ret = mu_i + dir_shock
                        if math.isnan(tot_ret):
                            raise ValueError("NON_FINITE_SCENARIO_SHOCK: NaN in mu_i + dir_shock")
                        tot_ret = max(-0.5, min(0.5, tot_ret))
                    # Front-load open gap mildly (35% at open, 65% open-to-close)
                    r_open = math.exp(max(-0.5, min(0.5, 0.35 * tot_ret)))
                    r_close = math.exp(tot_ret)
                    open_px[t, i] = _scale_px_i64(int(cur_px[i]), r_open)
                    next_px[i] = _scale_px_i64(int(cur_px[i]), r_close)
                close_px[t] = next_px
                cur_px = next_px
        else:
            # Matured Mode-A historical stress replay: perturbs actual bars [0:h_steps]
            for t in range(h_steps):
                src_t = min(t, sub_tape.n_steps - 1)
                p_prev = sub_tape.prev_close_px_i64[src_t]
                p_opn = sub_tape.open_px_i64[src_t]
                p_cls = sub_tape.close_px_i64[src_t]
                sig_src = (
                    sub_tape.sigma_q32[src_t].astype(np.float64) / float(Q32_ONE)
                    if sub_tape.sigma_q32 is not None
                    else sig0
                )
                adv_src = (
                    sub_tape.adv_micro[src_t].astype(np.float64)
                    if sub_tape.adv_micro is not None
                    else adv0
                )
                c_src = (
                    sub_tape.commission_ppb[src_t].astype(np.float64)
                    if sub_tape.commission_ppb is not None
                    else comm0
                )
                prev_px[t] = p_prev if t == 0 else close_px[t - 1]
                adv_out[t] = _safe_scale_add_i64(adv_src, scenario.adv_mult, 0.0, min_val=1)
                sig_out[t] = _safe_scale_add_i64(
                    sig_src * float(Q32_ONE), scenario.sigma_mult, 0.0, min_val=0
                )
                comm_out[t] = _safe_scale_add_i64(
                    c_src, scenario.spread_commission_mult, extra_ppb, min_val=0
                )
                for i in range(n_p):
                    shock = scenario.return_shock_sigma * (float(sig_src[i]) * inv_sqrt_h)
                    if math.isnan(shock):
                        raise ValueError("NON_FINITE_SCENARIO_SHOCK: NaN replay shock")
                    c_shock = max(-0.5, min(0.5, shock))
                    r_o_hist = float(p_opn[i]) / max(float(p_prev[i]), 1.0)
                    r_c_hist = float(p_cls[i]) / max(float(p_prev[i]), 1.0)
                    open_px[t, i] = _scale_px_i64(
                        int(prev_px[t, i]), r_o_hist * math.exp(max(-0.5, min(0.5, 0.35 * c_shock)))
                    )
                    close_px[t, i] = _scale_px_i64(int(prev_px[t, i]), r_c_hist * math.exp(c_shock))

        base_sc = (
            WorldStepperConfig() if sub_tape.stepper_config is None else sub_tape.stepper_config
        )
        stress_sc = WorldStepperConfig(
            world_seed=int(base_sc.world_seed),
            env_id=int(base_sc.env_id),
            rho_ow_step_q32=int(base_sc.rho_ow_step_q32),
            rho_refill_q32=int(base_sc.rho_refill_q32),
            ow_lambda_trans_q32=_safe_scale_u64(
                int(base_sc.ow_lambda_trans_q32), scenario.ow_lambda_mult
            ),
            ow_lambda_perm_q32=_safe_scale_u64(
                int(base_sc.ow_lambda_perm_q32), scenario.ow_lambda_mult
            ),
            strict_depl_overflow=bool(base_sc.strict_depl_overflow),
            backend="cpp",
        )

        def _tile_opt_bar(arr: np.ndarray | None) -> np.ndarray | None:
            if arr is None:
                return None
            if cfg.causal_model_based:
                return np.ascontiguousarray(np.repeat(arr[:1].copy(), h_steps, axis=0))
            src_idx = [min(t, sub_tape.n_steps - 1) for t in range(h_steps)]
            return np.ascontiguousarray(arr[src_idx].copy())

        w_dfl_h = np.repeat(sub_tape.w_dfl[:1].copy(), h_steps, axis=0)
        ctx_h = np.repeat(sub_tape.context_features[:1].copy(), h_steps, axis=0)
        # Attach killswitch_gross_caps only when eff_cap <= 1.0 (preserves legal max_gross > 1.0).
        ks_h = np.full(h_steps, eff_cap, dtype=np.float32) if eff_cap <= 1.0 else None
        lock_h = _tile_opt_bar(sub_tape.cn_t1_locked_weights)
        fac_h = _tile_opt_bar(sub_tape.factor_loadings)
        return FrontierRolloutTape(
            initial_assets=[a.clone() for a in sub_tape.initial_assets],
            initial_cash_femto=int(sub_tape.initial_cash_femto),
            decision_ts_ns=dec_ts,
            open_ts_ns=opn_ts,
            close_ts_ns=cls_ts,
            label_matured_ts_ns=mat_ts,
            prev_close_px_i64=prev_px,
            open_px_i64=open_px,
            close_px_i64=close_px,
            fm8_partition_ids=sub_tape.fm8_partition_ids.copy(),
            w_dfl=w_dfl_h,
            context_features=ctx_h,
            adv_micro=adv_out,
            sigma_q32=sig_out,
            commission_ppb=comm_out,
            buy_tax_ppb=_tile_opt_bar(sub_tape.buy_tax_ppb),
            sell_tax_ppb=_tile_opt_bar(sub_tape.sell_tax_ppb),
            borrow_rate_ppb=_tile_opt_bar(sub_tape.borrow_rate_ppb),
            funding_rate_ppb=_tile_opt_bar(sub_tape.funding_rate_ppb),
            max_part_qty_micro=_tile_opt_bar(sub_tape.max_part_qty_micro),
            bar_tradability_bits=_tile_opt_bar(sub_tape.bar_tradability_bits),
            new_session_day=_tile_opt_bar(sub_tape.new_session_day),
            killswitch_gross_caps=ks_h,
            cn_t1_locked_weights=lock_h,
            factor_loadings=fac_h,
            stepper_config=stress_sc,
            data_mode=sub_tape.data_mode,
            enforce_fm8_single_market=True,
            window_id=f"{sub_tape.window_id}_{scenario.name}",
            era_tag=scenario.name,
        )

    def _build_initial_beam(
        self,
        w_prev: np.ndarray,
        w_target: np.ndarray,
        fm8_ids: np.ndarray,
        h_steps: int,
        *,
        eff_cap: float,
        cn_t1_locked: np.ndarray | None = None,
        extra_schedules: Sequence[np.ndarray] | None = None,
    ) -> tuple[list[np.ndarray], list[str]]:
        """Generate diverse deterministic multi-step execution schedules `[H, N]`."""
        cfg = self.config
        ks_arr = np.full(h_steps, eff_cap, dtype=np.float64)
        lock_arr = (
            None if cn_t1_locked is None else np.repeat(cn_t1_locked[None, :], h_steps, axis=0)
        )

        def _proj(sched: np.ndarray) -> np.ndarray:
            return _project_weights_fm8_np_fp64(
                sched,
                fm8_ids,
                max_abs_weight=cfg.max_abs_weight,
                max_gross=cfg.max_gross,
                killswitch_caps=ks_arr,
                cn_t1_locked=lock_arr,
            )

        t_grid = np.arange(1, h_steps + 1, dtype=np.float64) / float(h_steps)
        schedules: list[np.ndarray] = []
        labels: list[str] = []

        # Candidate 0 is ALWAYS the naive myopic 1-step instant schedule
        myopic = np.repeat(w_target[None, :], h_steps, axis=0)
        schedules.append(_proj(myopic))
        labels.append("myopic_instant")

        # Multi-step pacing schedules reaching full target (gamma=1.0)
        pacing_curves: list[tuple[str, np.ndarray]] = [
            ("twap_linear", t_grid),
            ("front_loaded_sqrt", np.sqrt(t_grid)),
            ("back_loaded_quad", t_grid**2),
            ("ow_exp_paced", 1.0 - np.exp(-2.0 * t_grid)),
        ]
        # Scale ow_exp_paced endpoint to 1.0 when h_steps >= 1
        for nm, frac in pacing_curves:
            f_norm = frac / max(float(frac[-1]), 1e-12)
            sc = w_prev[None, :] + f_norm[:, None] * (w_target - w_prev)[None, :]
            schedules.append(_proj(sc))
            labels.append(nm)

        # Defensive de-risking & stress-scaled TWAP schedules (respecting min_gross_floor)
        for scale in (0.75, 0.50, 0.25, 0.10):
            wt_s = w_target * scale
            if cfg.min_gross_floor > 0.0:
                g_s = float(math.fsum(abs(float(v)) for v in wt_s))
                g_t = float(math.fsum(abs(float(v)) for v in w_target))
                if g_t >= cfg.min_gross_floor and g_s < cfg.min_gross_floor:
                    continue
            sc_twap = w_prev[None, :] + t_grid[:, None] * (wt_s - w_prev)[None, :]
            schedules.append(_proj(sc_twap))
            labels.append(f"defensive_twap_{int(round(scale * 100))}pct")
            sc_hold = np.repeat(wt_s[None, :], h_steps, axis=0)
            schedules.append(_proj(sc_hold))
            labels.append(f"defensive_flat_{int(round(scale * 100))}pct")

        # Hold initial inventory (if legal under min_gross_floor)
        hold_g = float(math.fsum(abs(float(v)) for v in w_prev))
        tgt_g = float(math.fsum(abs(float(v)) for v in w_target))
        if (
            cfg.min_gross_floor == 0.0
            or tgt_g < cfg.min_gross_floor
            or hold_g >= cfg.min_gross_floor
        ):
            schedules.append(_proj(np.repeat(w_prev[None, :], h_steps, axis=0)))
            labels.append("hold_inventory")

        if extra_schedules is not None:
            for e_idx, es in enumerate(extra_schedules):
                assert_strict_ieee_fp32_runtime(es)
                e64 = np.asarray(es, dtype=np.float64)
                if e64.shape != (h_steps, int(fm8_ids.shape[0])):
                    raise ValueError(
                        f"extra_schedules[{e_idx}] shape {e64.shape} != "
                        f"({h_steps}, {fm8_ids.shape[0]})"
                    )
                schedules.append(_proj(e64))
                labels.append(f"extra_{e_idx}")

        return schedules, labels

    def _eval_beam_on_partition(
        self,
        sub_tape: FrontierRolloutTape,
        schedules: Sequence[np.ndarray],
        scenarios: Sequence[StressScenarioSpec],
        w_target_p: np.ndarray,
        *,
        eff_cap: float,
        expected_returns_p: np.ndarray | None,
        require_mode_a: bool,
        decision_cutoff_ts_ns: int | None = None,
    ) -> tuple[np.ndarray, int]:
        """Evaluate `[M, H, N_p]` beam across `S` stress scenarios inside `WorldStepperV3SoA`."""
        cfg = self.config
        m_cnt = len(schedules)
        s_cnt = len(scenarios)
        h_steps = int(schedules[0].shape[0])
        batch_w = np.ascontiguousarray(np.stack(schedules, axis=0), dtype=np.float64)
        sgn = np.sign(w_target_p)
        util_mat = np.empty((m_cnt, s_cnt), dtype=np.float64)
        worlds = 0

        for s_idx, scen in enumerate(scenarios):
            scen_tape = self._materialize_scenario_sub_tape(
                sub_tape,
                scen,
                h_steps,
                expected_returns=expected_returns_p,
                target_sign=sgn,
                eff_cap=eff_cap,
                require_mode_a=require_mode_a,
                decision_cutoff_ts_ns=decision_cutoff_ts_ns,
            )
            res = scen_tape.run_target_weights_soa(
                batch_w,
                max_abs_weight=cfg.max_abs_weight,
                gross_leverage_cap=max(eff_cap, 1e-12) if eff_cap > 0.0 else 0.0,
                compute_sha256=False,
                record_trades=True,
                omp_num_threads=cfg.omp_num_threads,
                require_mode_a=require_mode_a,
            )
            worlds += m_cnt
            for m_i in range(m_cnt):
                brk = self.prm.score_trajectory(
                    scen_tape, res, batch_w[m_i], world_idx=m_i, require_mode_a=require_mode_a
                )
                mean_r = float(neumaier_sum_fp64(brk.raw_step_rewards)) / float(h_steps)
                term_gap = float(neumaier_sum_fp64((batch_w[m_i, -1] - w_target_p) ** 2))
                u = (
                    brk.episodic_net_log_return
                    - cfg.lambda_cvar * brk.episodic_smooth_cvar_dd
                    + cfg.lambda_prm * mean_r
                    - cfg.lambda_terminal_track * term_gap
                )
                if brk.disqualified:
                    u -= 100.0
                util_mat[m_i, s_idx] = float(u)
        return util_mat, worlds

    def plan(
        self,
        tape: FrontierRolloutTape,
        *,
        w_prev: np.ndarray | None = None,
        w_target: np.ndarray | None = None,
        expected_returns: np.ndarray | None = None,
        killswitch_gross_cap: float | None = None,
        killswitch_decision: KillSwitchDecision | None = None,
        extra_schedules: Sequence[np.ndarray] | None = None,
        q19_log_returns: np.ndarray | Tensor | None = None,
        opponent_flow_intensity: float = 0.0,
        require_mode_a: bool = True,
        decision_cutoff_ts_ns: int | None = None,
    ) -> MinimaxLookaheadPlan:
        """Select the minimax worst-case CVaR-optimal `H`-step schedule via `WorldStepperV3SoA`."""
        if not isinstance(tape, FrontierRolloutTape):
            raise TypeError(f"tape must be FrontierRolloutTape, got {type(tape).__name__}")
        req_a = _require_strict_bool(require_mode_a, "require_mode_a")
        tape.validate(require_mode_a=req_a)
        if self.config.enabled and not self.config.causal_model_based:
            if decision_cutoff_ts_ns is None:
                raise ValueError(
                    "UNMATURED_HISTORICAL_REPLAY_FORBIDDEN: causal_model_based=False requires "
                    "explicit decision_cutoff_ts_ns maturity gate"
                )
            cutoff_chk = _require_strict_int(decision_cutoff_ts_ns, "decision_cutoff_ts_ns")
            if (req_a or tape.data_mode == DataMode.MODE_A_PRE2024) and (
                cutoff_chk >= SEAL_CUTOFF_TS_NS
            ):
                raise SealViolationError(
                    f"Mode A seal violation: decision_cutoff_ts_ns={cutoff_chk} >= "
                    f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                )
            n_rep_chk = min(int(self.config.horizon_steps), int(tape.n_steps))
            if n_rep_chk > 0:
                max_mat_chk = max(
                    int(np.max(tape.label_matured_ts_ns[:n_rep_chk])),
                    int(np.max(tape.close_ts_ns[:n_rep_chk])),
                )
                if max_mat_chk > cutoff_chk:
                    raise ValueError(
                        f"UNMATURED_HISTORICAL_REPLAY_FORBIDDEN: replay bars [0:{n_rep_chk}] "
                        f"mature at {max_mat_chk} > decision_cutoff_ts_ns ({cutoff_chk})"
                    )
        assert_strict_ieee_fp32_runtime(
            w_prev, w_target, expected_returns, q19_log_returns, require_float=True
        )
        opp_int = _require_finite_float(
            opponent_flow_intensity, "opponent_flow_intensity", min_value=0.0
        )

        cfg = self.config
        n_cnt = tape.n_assets
        h_steps = cfg.horizon_steps
        fm8_ids = validate_fm8_partition_ids(tape.fm8_partition_ids, expected_n=n_cnt)

        wt_raw = (
            np.ascontiguousarray(tape.w_dfl[0]).copy()
            if w_target is None
            else (
                np.ascontiguousarray(w_target).copy()
                if isinstance(w_target, np.ndarray)
                else np.empty(0, dtype=np.float64)
            )
        )
        wt = (
            np.asarray(tape.w_dfl[0], dtype=np.float64).copy()
            if w_target is None
            else _coerce_strict_ieee_float64_nd(
                w_target, "w_target", allow_sequence=False, allow_torch=False
            ).copy()
        )
        if wt.shape != (n_cnt,):
            raise ValueError(f"w_target shape {wt.shape} != ({n_cnt},)")

        if w_prev is None:
            init_nav = max(tape.initial_nav_usd, _EPS_NAV)
            p0 = tape.prev_close_px_i64[0].astype(np.float64) / float(PRICE_TICK_SCALE)
            q0 = np.array([int(a.qty_micro) for a in tape.initial_assets], dtype=np.float64)
            wp = ((q0 / float(QTY_MICRO_SCALE)) * p0) / init_nav
        else:
            wp = _coerce_strict_ieee_float64_nd(
                w_prev, "w_prev", allow_sequence=False, allow_torch=False
            ).copy()
            if wp.shape != (n_cnt,):
                raise ValueError(f"w_prev shape {wp.shape} != ({n_cnt},)")

        if expected_returns is not None:
            mu_all = _coerce_strict_ieee_float64_nd(
                expected_returns, "expected_returns", allow_sequence=False, allow_torch=False
            ).copy()
            if mu_all.shape != (n_cnt,):
                raise ValueError(f"expected_returns shape {mu_all.shape} != ({n_cnt},)")
        else:
            mu_all = None

        # Validate extra_schedules BEFORE enabled=False return and BEFORE es[:, idx] slicing!
        validated_extra: list[np.ndarray] | None = None
        if extra_schedules is not None:
            validated_extra = []
            for e_idx, es in enumerate(extra_schedules):
                e64 = _coerce_strict_ieee_float64_nd(
                    es, f"extra_schedules[{e_idx}]", allow_sequence=False, allow_torch=False
                )
                if e64.ndim != 2 or e64.shape != (h_steps, n_cnt):
                    raise ValueError(
                        f"extra_schedules[{e_idx}] shape {e64.shape} != ({h_steps}, {n_cnt})"
                    )
                validated_extra.append(e64)

        # Validate caller killswitch_gross_cap strictly BEFORE min() (blocks NaN, bool, float16!)
        caller_ks: float | None = None
        if killswitch_gross_cap is not None:
            caller_ks = _require_finite_float(
                killswitch_gross_cap,
                "killswitch_gross_cap",
                min_value=0.0,
                max_value=1.0,
            )
        tape_ks0 = (
            None if tape.killswitch_gross_caps is None else float(tape.killswitch_gross_caps[0])
        )
        if caller_ks is None:
            ks_eff_in = tape_ks0
        elif tape_ks0 is None:
            ks_eff_in = caller_ks
        else:
            ks_eff_in = min(tape_ks0, caller_ks)
        eff_cap = _resolve_ks_cap_scalar(
            cfg.max_gross,
            killswitch_gross_cap=ks_eff_in,
            killswitch_decision=killswitch_decision,
        )
        # Validate q19_log_returns (including Python sequences) BEFORE enabled=False early return!
        calibrated_q19_scens = (
            list(build_causal_19q_stress_scenarios(q19_log_returns))
            if q19_log_returns is not None
            else None
        )

        if not cfg.enabled:
            # Preserve exact caller dtype (float32 or float64) for literal 0.000e+00 passthrough!
            wt_exact = np.ascontiguousarray(wt_raw).copy()
            sched_exact = np.repeat(wt_exact[None, :], h_steps, axis=0)
            return MinimaxLookaheadPlan(
                enabled=False,
                minimax_action=wt_exact,
                minimax_schedule=sched_exact,
                myopic_schedule=sched_exact.copy(),
                scenario_names=(),
                candidate_labels=("passthrough_dfl",),
                selected_candidate_idx=0,
                selected_candidate_label="passthrough_dfl",
                worst_scenario_name="disabled",
                minimax_worst_case_utility=0.0,
                minimax_mean_utility=0.0,
                myopic_worst_case_utility=0.0,
                myopic_mean_utility=0.0,
                minimax_gain_over_myopic=0.0,
                scenario_utilities_fp64=np.zeros((1, 1), dtype=np.float64),
                effective_gross_cap=eff_cap,
                crowding_report=None,
                worlds_executed=0,
            )

        base_scens = (
            calibrated_q19_scens if calibrated_q19_scens is not None else list(self.scenarios)
        )
        crowd_idx: int | None = None
        pred_bps = 0.0
        mm_bps = 0.0
        crowd_scen: StressScenarioSpec | None = None
        if self.crowding_config.enabled:
            crowd_scen, pred_bps, mm_bps = self._build_b4_crowding_scenario(
                opponent_flow_intensity=opp_int
            )
            crowd_idx = len(base_scens)
            base_scens.append(crowd_scen)

        scenarios = tuple(base_scens)
        scen_names = tuple(s.name for s in scenarios)
        partitions = _split_fm8_partitions(fm8_ids)
        lock0 = None if tape.cn_t1_locked_weights is None else tape.cn_t1_locked_weights[0]

        best_sched_full = np.empty((h_steps, n_cnt), dtype=np.float64)
        myopic_sched_full = np.empty((h_steps, n_cnt), dtype=np.float64)
        total_worlds = 0
        part_best_mats: list[np.ndarray] = []
        part_myopic_rows: list[np.ndarray] = []
        rep_labels: tuple[str, ...] = ()
        rep_mat: np.ndarray | None = None
        rep_sel_idx = 0
        rep_sel_label = ""

        # Strictly per-FM-8-partition minimax planning -> literal 0.000e+00 cross-market bleed!
        for p_ord, (pid, idx) in enumerate(partitions):
            sub_tape = tape.subset_assets(idx, enforce_single_market=True)
            sub_fm8 = fm8_ids[idx]
            sub_wp = wp[idx]
            sub_wt = wt[idx]
            sub_lock = None if lock0 is None else lock0[idx]
            sub_mu = None if mu_all is None else mu_all[idx]
            sub_extra = None if validated_extra is None else [es[:, idx] for es in validated_extra]

            scheds, labels = self._build_initial_beam(
                sub_wp,
                sub_wt,
                sub_fm8,
                h_steps,
                eff_cap=eff_cap,
                cn_t1_locked=sub_lock,
                extra_schedules=sub_extra,
            )
            myopic_sched_full[:, idx] = scheds[0]

            util_mat, w_exec = self._eval_beam_on_partition(
                sub_tape,
                scheds,
                scenarios,
                sub_wt,
                eff_cap=eff_cap,
                expected_returns_p=sub_mu,
                require_mode_a=require_mode_a,
                decision_cutoff_ts_ns=decision_cutoff_ts_ns,
            )
            total_worlds += w_exec
            myopic_row = util_mat[0].copy()

            # Beam refinement rounds: interpolate midpoints between top surviving beam pairs
            ks_arr = np.full(h_steps, eff_cap, dtype=np.float64)
            lock_h = None if sub_lock is None else np.repeat(sub_lock[None, :], h_steps, axis=0)
            p_rng = np.random.Generator(
                np.random.PCG64(_derive_partition_seed(cfg.seed, pid, salt=0xB3A1))
            )
            for rnd in range(1, cfg.beam_rounds):
                worst_v = np.min(util_mat, axis=1)
                mean_v = np.mean(util_mat, axis=1)
                rank_idx = sorted(
                    range(len(scheds)),
                    key=lambda m_i: (-float(worst_v[m_i]), -float(mean_v[m_i]), m_i),
                )
                top_k = rank_idx[: min(cfg.beam_width, len(rank_idx))]
                new_scheds: list[np.ndarray] = []
                new_labels: list[str] = []
                for a_pos in range(len(top_k)):
                    for b_pos in range(a_pos + 1, len(top_k)):
                        mid = 0.5 * (scheds[top_k[a_pos]] + scheds[top_k[b_pos]])
                        new_scheds.append(
                            _project_weights_fm8_np_fp64(
                                mid,
                                sub_fm8,
                                max_abs_weight=cfg.max_abs_weight,
                                max_gross=cfg.max_gross,
                                killswitch_caps=ks_arr,
                                cn_t1_locked=lock_h,
                            )
                        )
                        new_labels.append(f"beam_r{rnd}_blend_{a_pos}_{b_pos}")
                # Deterministic micro-perturbation around best survivor
                best_s = scheds[top_k[0]]
                jitter = p_rng.normal(0.0, 0.02 / float(rnd), size=best_s.shape)
                new_scheds.append(
                    _project_weights_fm8_np_fp64(
                        best_s + jitter,
                        sub_fm8,
                        max_abs_weight=cfg.max_abs_weight,
                        max_gross=cfg.max_gross,
                        killswitch_caps=ks_arr,
                        cn_t1_locked=lock_h,
                    )
                )
                new_labels.append(f"beam_r{rnd}_refine")

                if new_scheds:
                    new_u, w_new = self._eval_beam_on_partition(
                        sub_tape,
                        new_scheds,
                        scenarios,
                        sub_wt,
                        eff_cap=eff_cap,
                        expected_returns_p=sub_mu,
                        require_mode_a=require_mode_a,
                        decision_cutoff_ts_ns=decision_cutoff_ts_ns,
                    )
                    total_worlds += w_new
                    scheds.extend(new_scheds)
                    labels.extend(new_labels)
                    util_mat = np.vstack([util_mat, new_u])

            worst_all = np.min(util_mat, axis=1)
            mean_all = np.mean(util_mat, axis=1)
            best_m = min(
                range(len(scheds)),
                key=lambda m_i: (-float(worst_all[m_i]), -float(mean_all[m_i]), m_i),
            )
            best_sched_full[:, idx] = scheds[best_m]
            part_best_mats.append(util_mat[best_m])
            part_myopic_rows.append(myopic_row)
            if p_ord == 0:
                rep_labels = tuple(labels)
                rep_mat = util_mat
                rep_sel_idx = int(best_m)
                rep_sel_label = labels[best_m]

        if rep_mat is None:
            raise RuntimeError("MinimaxCVaRVerifiedLookahead.plan produced zero FM-8 partitions")
        # Aggregate per-scenario utilities evenly across FM-8 partitions
        agg_best_scen = np.mean(np.stack(part_best_mats, axis=0), axis=0)
        agg_myopic_scen = np.mean(np.stack(part_myopic_rows, axis=0), axis=0)

        worst_s_idx = int(np.argmin(agg_best_scen))
        minimax_worst = float(agg_best_scen[worst_s_idx])
        minimax_mean = float(neumaier_sum_fp64(agg_best_scen)) / float(len(scenarios))
        myopic_worst = float(np.min(agg_myopic_scen))
        myopic_mean = float(neumaier_sum_fp64(agg_myopic_scen)) / float(len(scenarios))

        crowd_rep: AdversarialCrowdingReport | None = None
        if crowd_idx is not None and crowd_scen is not None:
            mc_u = float(agg_myopic_scen[crowd_idx])
            mm_u = float(agg_best_scen[crowd_idx])
            crowd_rep = AdversarialCrowdingReport(
                enabled=True,
                adv_mult_applied=float(crowd_scen.adv_mult),
                squeeze_bps_applied=float(crowd_scen.extra_half_spread_bps),
                predator_frontrun_bps=pred_bps,
                mm_toxicity_bps=mm_bps,
                myopic_crowded_utility=mc_u,
                minimax_crowded_utility=mm_u,
                crowding_gain_over_myopic=mm_u - mc_u,
            )

        sched_32 = np.ascontiguousarray(best_sched_full, dtype=np.float32)
        myopic_32 = np.ascontiguousarray(myopic_sched_full, dtype=np.float32)
        return MinimaxLookaheadPlan(
            enabled=True,
            minimax_action=np.ascontiguousarray(sched_32[0].copy(), dtype=np.float32),
            minimax_schedule=sched_32,
            myopic_schedule=myopic_32,
            scenario_names=scen_names,
            candidate_labels=rep_labels,
            selected_candidate_idx=rep_sel_idx,
            selected_candidate_label=rep_sel_label,
            worst_scenario_name=scen_names[worst_s_idx],
            minimax_worst_case_utility=minimax_worst,
            minimax_mean_utility=minimax_mean,
            myopic_worst_case_utility=myopic_worst,
            myopic_mean_utility=myopic_mean,
            minimax_gain_over_myopic=minimax_worst - myopic_worst,
            scenario_utilities_fp64=rep_mat,
            effective_gross_cap=eff_cap,
            crowding_report=crowd_rep,
            worlds_executed=total_worlds,
        )

    def distill_loss(
        self,
        policy_out: Tensor,
        minimax_action: Tensor | np.ndarray,
        *,
        w_dfl: Tensor | np.ndarray | None = None,
        anchor_lambda: float = 0.0,
        huber_delta: float | None = None,
        module: nn.Module | None = None,
    ) -> Tensor:
        """Pure-`FP32` input / upward-`FP64` distillation loss `policy_out -> minimax_action`.

        Protected by `StrictIEEEFP32AutogradGuard` in `backward()` so sub-FP32/TF32/autocast
        violations fail closed during gradient computation.
        """
        if not isinstance(policy_out, Tensor):
            assert_strict_ieee_fp32_runtime(module=module)
            raise TypeError(f"policy_out must be torch.Tensor, got {type(policy_out).__name__}")
        assert_strict_ieee_fp32_runtime(
            policy_out,
            module=module,
            device=policy_out.device,
            require_float=True,
        )
        if policy_out.numel() == 0:
            raise ValueError(
                f"distill_loss requires non-empty policy_out (got shape {tuple(policy_out.shape)})"
            )
        anc_lam = _require_finite_float(anchor_lambda, "anchor_lambda", min_value=0.0)
        if huber_delta is not None:
            hd = _require_finite_float(huber_delta, "huber_delta", min_value=0.0, strict_min=True)
        else:
            hd = None

        if isinstance(minimax_action, Tensor):
            assert_strict_ieee_fp32_runtime(
                minimax_action, device=minimax_action.device, require_float=True
            )
            tgt_t = minimax_action.detach().to(device=policy_out.device, dtype=torch.float64)
        else:
            tgt_np = _coerce_strict_ieee_float64_nd(
                minimax_action, "minimax_action", allow_sequence=True, allow_torch=False
            )
            tgt_t = torch.from_numpy(tgt_np).to(device=policy_out.device)
        if tuple(tgt_t.shape) != tuple(policy_out.shape):
            raise ValueError(
                f"minimax_action shape {tuple(tgt_t.shape)} != policy_out shape "
                f"{tuple(policy_out.shape)}"
            )

        dfl_t: Tensor | None = None
        if w_dfl is not None:
            if isinstance(w_dfl, Tensor):
                assert_strict_ieee_fp32_runtime(w_dfl, device=w_dfl.device, require_float=True)
                dfl_t = w_dfl.detach().to(device=policy_out.device, dtype=torch.float64)
            else:
                dfl_np = _coerce_strict_ieee_float64_nd(
                    w_dfl, "w_dfl", allow_sequence=True, allow_torch=False
                )
                dfl_t = torch.from_numpy(dfl_np).to(device=policy_out.device)
            if tuple(dfl_t.shape) != tuple(policy_out.shape):
                raise ValueError(
                    f"w_dfl shape {tuple(dfl_t.shape)} != policy_out shape "
                    f"{tuple(policy_out.shape)}"
                )

        if not self.config.enabled:
            zero_loss = (policy_out.to(dtype=torch.float64) * 0.0).sum()
            return _guard_autograd_fp32(zero_loss, module, allow_fp64_grad=True)

        # Guard policy_out directly in its native dtype so FP64->FP32 backward overflow raises!
        p_guarded = _guard_autograd_fp32(
            policy_out,
            module,
            allow_fp64_grad=(policy_out.dtype == torch.float64),
        )
        p64 = p_guarded.to(dtype=torch.float64)
        if hd is None:
            loss = (p64 - tgt_t).pow(2).mean()
        else:
            loss = F.huber_loss(p64, tgt_t, reduction="mean", delta=hd)

        if dfl_t is not None and anc_lam > 0.0:
            loss = loss + anc_lam * (p64 - dfl_t).pow(2).mean()

        if not bool(torch.isfinite(loss.detach()).all().item()):
            raise ValueError("distill_loss overflow: non-finite loss detected")
        return _guard_autograd_fp32(loss, module, allow_fp64_grad=True)
