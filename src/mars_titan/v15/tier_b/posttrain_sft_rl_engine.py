"""V15 Tier B/3 Executable SOTA Post-Training, SFT, DFL & Verifiable-Reward RL Engine.

Executable end-to-end post-training and verifiable-reward reinforcement learning engine
wired directly over the certified `326x` C++20 `WorldStepperV3SoA` multi-world engine,
frozen `UnifiedHorizonHead` 20-atom `CRPS_mix + FZ0` semantics, frozen `B2`
`RegimeShiftKillSwitch` (`KillSwitchDecision`), and frozen `B4` `MaStepConfigPy`
multi-agent crowding/impact laws.

Architecture & Tournament Arms Implemented (Zero Stubs, Executable End-to-End):
1. **Stage-2B / SFT Post-Training Engine (`PostTrainSFTEngine`, All 3 Rival Arms):**
   - `SFT-Arm A` (`FROZEN_BELIEF_CRPS_TO_DFL`): Two-stage frozen-belief 20-atom
     `CRPS_mix + FZ0` (exact upward `FP64` loss semantics) followed by Stage-3
     Differentiable KKT DFL with detached belief trunk (zero gradient conflict).
   - `SFT-Arm B` (`CAGRAD_CONFLICT_BOUNDED_JOINT`): Exact Liu et al. (NeurIPS 2021)
     analytical closed-form 2-task `CAGrad` (`c = 0.15`) in exact `FP64` over flattened
     `(g_crps, g_dfl)` gradient vectors (zero inner optimization loop), solving the
     exact dual `min_{w in [0, 1]} <g_w, g_0> + c * ||g_0|| * ||g_w||` with certified
     strong duality gap and conflict-bounded guarantees even under `6.83x` opposing
     tail-gradient conflicts.
   - `SFT-Arm C` (`CAUSAL_SPLIT_CONFTR_CRC_WINKLER`): Strictly causal split-conformal
     differentiable Winkler + Pinball tail-calibration loss inside `D_tr_pred` ONLY,
     failing closed if `D_tr_pred` timestamps overlap `Stage-5 D_cal` or violate
     horizon embargo gaps.
2. **Stage-4 Verifiable-Reward RL Execution Overlay (`F5ExecutionOverlayPolicy`):**
   - Strictly `F5` / `OMNI_5FAM` ONLY (rejects `F1..F4`, `F6`, or any non-`F5` family
     fail-closed).
   - Pure IEEE-754 `FP32` `nn.Parameter`s with upward `FP64` constraint projection.
   - `enabled=False => 0.000e+00` bit-identical passthrough to Stage-3 DFL baseline.
   - Single-Zero terminal output head (`w_out.weight = 0`, `w_out.bias = 0`) so Step-0
     deterministic execution delta is `0.000e+00` while retaining live Step-0 gradients.
   - Strictly obeys `effective_gross_cap = min(max_gross, killswitch_gross_cap)` (can
     never override `RegimeShiftKillSwitch`), `FM-8` per-partition `0.000e+00`
     cross-market isolation, and `CN_A` long-only + `T+1` sellable lock bounds.
3. **ALL 3 Stage-4 RL Rival Trainers (Executable LIVE Over C++20 `WorldStepperV3SoA`):**
   - `RL-Arm A` (`ZeroRLControlEvaluator`): Executes exact Stage-3 DFL policy inside
     `WorldStepperV3SoA` (`0` RL parameters, mandatory benchmark every RL arm must beat).
   - `RL-Arm B` (`CVaRDrGRPOExecutionTrainer`): Runs `G >= 4` (default `8`) parallel
     group rollouts of horizon `H_ep` simultaneously in ONE zero-copy C++20
     `WorldStepperV3SoA` call (`B_total = B_starts * G`), computes verifiable `FP64`
     risk-adjusted episodic reward (`NetLogUtility - l_cvar*SmoothCVaR(Drawdowns) -
     l_bridge*TerminalBridgePenalty - l_hack*AntiHackPenalty`), applies exact Dr. GRPO
     group advantage (`adv_std = std.clamp_min(0.005)`, zero length-normalization bias,
     no KL-to-bad-prior drift, clipped importance ratio, optional gentle anchor to
     Stage-3 `w_dfl`), verifies strict matured `< t` OOF gates, and performs live pure-
     `FP32` gradient updates.
   - `RL-Arm C` (`OfflineIQLCalQLExecutionTrainer`): Pure-`FP32` Twin Critic
     `Q_1, Q_2`, Expectile Value `V_psi` (`tau = 0.60`, Kostrikov et al. 2022), Cal-QL
     lower bound `Q_tilde(s, a) = max(Q(s, a), V_DFL(s))` (Nakamoto et al. 2023) in
     `FP64`-stable LogSumExp CQL Bellman loss, and clipped-exp AWR policy update
     strictly offline over logged matured `WorldStepperV3SoA` trajectories.
   - `AdversarialExecutionStressWrapper` & `evaluate_stage4_six_gate_promotion`:
     Injects `STRESS_EVAL_ONLY` crowding/liquidity-drain perturbations calibrated to
     frozen `B4` `MaStepConfigPy` impact laws, verifies `AntiRewardHacking` +
     `KillSwitch` compliance on every episode, and enforces the exact 6-gate Stage-4
     promotion survival bar.

Hard Contracts Enforced Fail-Closed Across Every Public Entry Point:
- Strict IEEE-754 `FP32` `nn.Parameter`s + upward `FP64` reductions (`#1934`): zero
  sub-32-bit floating types, zero mixed-precision contexts, zero TF32, `"highest"`
  float32 matmul precision, and `FP32`/`FP64` default dtype.
- Closed 5 canonical families `("F1", "F2", "F3", "F4", "F5")` ONLY; Stage-4 RL
  restricted strictly to `F5` / `OMNI_5FAM`.
- Strict `Mode A` (`< 2024-01-01T00:00:00Z`) seal (`SealViolationError`), strict
  matured `< t` OOF gates, `0.000e+00` future causality, and `0.000e+00` `FM-8`
  cross-market isolation.
"""

from __future__ import annotations

import bisect
import contextlib
import contextvars
import copy
import hashlib
import math
import time
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from enum import Enum, StrEnum
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mars_titan.v15.contracts.horizon_labels import HORIZON_ID_TO_SLOT12
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    HorizonId,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.families.dataset_era_adapter import LEGAL_MARKET_INSTRUMENT_PAIRS
from mars_titan.v15.families.unified_horizon_head import (
    CANONICAL_QUANTILE_LEVELS,
    UnifiedHorizonHead,
    UnifiedHorizonOutput,
    compute_canonical_quadrature_weights,
    crps_mix_loss_fp64,
    fp64_safe_rmsnorm,
    invert_20atom_unconditional_simple_quantiles_fp64,
    pinball_loss_fp64,
)
from mars_titan.v15.rl_worlds.exact_math_py import (
    FEMTO_SCALE,
    PRICE_TICK_SCALE,
    Q32_ONE,
    QTY_MICRO_SCALE,
    TRAD_BITS_DEFAULT_OPEN,
    AssetStateV3Py,
)
from mars_titan.v15.rl_worlds.rollout_soa_bridge import (
    SoARolloutResult,
    WorldStepperV3SoA,
)
from mars_titan.v15.rl_worlds.world_stepper_v3 import WorldStepperConfig
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    CANONICAL_FIVE_FAMILIES,
    project_box_neutral_exact_fp64,
)
from mars_titan.v15.tier_b.multiagent_selfplay_env import (
    MaStepConfigPy,
    _envelope_smooth_cvar,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import KillSwitchDecision


# Initialize PyTorch's default cuDNN TF32 knob to False strictly when the process is still
# at clean default FP32 settings (never masking an explicit caller TF32/precision mutation!).
def _init_default_cudnn_ieee() -> None:
    try:
        if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
            return
        if torch.get_default_dtype() not in (torch.float32, torch.float64):
            return
        if str(getattr(torch.backends, "fp32_precision", "none")).lower() not in ("ieee", "none"):
            return
        mkldnn_be = getattr(torch.backends, "mkldnn", None)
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
        cuda_be = getattr(torch.backends, "cuda", None)
        matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
        if matmul_be is None or bool(getattr(matmul_be, "allow_tf32", False)):
            return
        if str(getattr(matmul_be, "fp32_precision", "none")).lower() not in ("ieee", "none"):
            return
        if torch.get_float32_matmul_precision() != "highest":
            return
        cudnn_be = getattr(torch.backends, "cudnn", None)
        if cudnn_be is not None and str(getattr(cudnn_be, "fp32_precision", "none")).lower() in (
            "ieee",
            "none",
        ):
            # Guard against masking explicit single-subknob cudnn.{conv,rnn}='tf32' mutations
            # (conv != rnn raises mixed-API RuntimeError here and returns untouched!).
            if not bool(cudnn_be.allow_tf32):
                return
            cudnn_be.allow_tf32 = False
    except RuntimeError:
        return


# NOTE (F-08 / P0-5): Never mutate global PyTorch precision knobs at import time!
# Keep ``def _init_default_cudnn_ieee()`` exported for explicit callers/tests.

__all__ = [
    "CANONICAL_FIVE_FAMILIES",
    "FM8_PAD_CODE",
    "LEGAL_FM8_CODES",
    "POSTTRAIN_SFT_RL_SCHEMA_VERSION",
    "STAGE4_RL_ALLOWED_VARIANTS",
    "AdversarialCrowdingReport",
    "AdversarialExecutionStressWrapper",
    "AntiHackAuditReport",
    "CAGradResult",
    "CVaRDrGRPOConfig",
    "CVaRDrGRPOExecutionTrainer",
    "DifferentiableKKTDecisionHead",
    "DrGRPOStepReceipt",
    "F5ExecutionOverlayConfig",
    "F5ExecutionOverlayOutput",
    "F5ExecutionOverlayPolicy",
    "IQLCalQLConfig",
    "IQLCalQLStepReceipt",
    "ModeARolloutTape",
    "MultiSeedStage4PromotionVerdict",
    "OfflineExecutionDataset",
    "OfflineIQLCalQLExecutionTrainer",
    "PostTrainSFTConfig",
    "PostTrainSFTEngine",
    "RLArm",
    "SFTArm",
    "SFTArmReceipt",
    "Stage4PromotionVerdict",
    "VerifiableRewardBreakdown",
    "VerifiableRewardConfig",
    "ZeroRLControlEvaluator",
    "ZeroRLControlReport",
    "assert_stage4_rl_f5_only",
    "assert_strict_ieee_fp32_runtime",
    "compute_20atom_crps_fz0_loss_fp64",
    "compute_causal_conftr_winkler_loss_fp64",
    "compute_drgrpo_group_advantages_fp64",
    "compute_verifiable_episodic_reward_fp64",
    "enforce_strict_ieee_fp32",
    "evaluate_stage4_multiseed_promotion",
    "evaluate_stage4_six_gate_promotion",
    "smooth_cvar_fp64",
    "solve_analytical_cagrad_2task_fp64",
    "validate_canonical_family_id",
    "validate_fm8_partition_ids",
]

POSTTRAIN_SFT_RL_SCHEMA_VERSION: str = "v15.tier_b.posttrain_sft_rl_engine.1"
FM8_INSTRUMENT_STRIDE: int = 16
FM8_PAD_CODE: int = -1
LEGAL_FM8_CODES: frozenset[int] = frozenset(
    int(m) * FM8_INSTRUMENT_STRIDE + int(i) for m, i in LEGAL_MARKET_INSTRUMENT_PAIRS
)
STAGE4_RL_ALLOWED_VARIANTS: frozenset[str] = frozenset({"F5_apex_ultimate_sota", "OMNI_5FAM"})
_ALLOWED_NP_FLOAT_DTYPES: frozenset[np.dtype[Any]] = frozenset(
    {np.dtype(np.float32), np.dtype(np.float64)}
)
_SIGNED_INT_TORCH_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_Q05_INDEX: int = 2  # tau = 0.05 in CANONICAL_QUANTILE_LEVELS
_Q95_INDEX: int = 16  # tau = 0.95 in CANONICAL_QUANTILE_LEVELS
_INT64_MAX: int = (1 << 63) - 1
_MAX_VALID_TS_NS_EXCLUSIVE: int = 1 << 62
_CAGRAD_DECIMAL_PREC: int = 120


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SFTArm(StrEnum):
    """Canonical Stage-2B / SFT rival tournament arms (Bracket 3)."""

    FROZEN_BELIEF_CRPS_TO_DFL = "FROZEN_BELIEF_CRPS_TO_DFL"
    CAGRAD_CONFLICT_BOUNDED_JOINT = "CAGRAD_CONFLICT_BOUNDED_JOINT"
    CAUSAL_SPLIT_CONFTR_CRC_WINKLER = "CAUSAL_SPLIT_CONFTR_CRC_WINKLER"


class RLArm(StrEnum):
    """Canonical Stage-4 F5-only RL execution overlay rival arms (Bracket 5)."""

    ZERO_RL_CONTROL = "ZERO_RL_CONTROL"
    CVAR_DRGRPO_EXEC = "CVAR_DRGRPO_EXEC"
    OFFLINE_IQL_CALQL_EXEC = "OFFLINE_IQL_CALQL_EXEC"


# ---------------------------------------------------------------------------
# Strict Fail-Closed Validators: #1934 FP32, 5-Family Closure, Mode A, FM-8
# ---------------------------------------------------------------------------


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _safe_scalar_repr(val: Any) -> str:
    """Format scalar safely without tripping CPython's 4300-digit ``int_max_str_digits``."""
    if isinstance(val, int) and not isinstance(val, bool) and val.bit_length() > 128:
        return f"<int bit_length={val.bit_length()}>"
    return repr(val)


def _is_strict_signed_int_ndarray(arr: Any) -> bool:
    """Reject ``MaskedArray``, ``bool``, unsigned ints, ``timedelta64``, ``datetime64``, floats."""
    if not isinstance(arr, np.ndarray) or isinstance(arr, np.ma.MaskedArray):
        return False
    return bool(arr.dtype.kind == "i" and arr.dtype.itemsize in (1, 2, 4, 8))


def _require_strict_int(val: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(val, (bool, np.bool_, Enum, np.timedelta64, np.datetime64, np.unsignedinteger)):
        raise TypeError(f"{name} must be exact signed integer, got {type(val).__name__}")
    if not (type(val) is int or isinstance(val, np.signedinteger)):
        raise TypeError(f"{name} must be exact signed integer, got {type(val).__name__}")
    ival = int(val)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {_safe_scalar_repr(ival)}")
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
    if isinstance(val, (bool, np.bool_, Enum, np.timedelta64, np.datetime64, np.unsignedinteger)):
        raise TypeError(f"{name} must be a strict real scalar, got {type(val).__name__}")
    if isinstance(val, np.floating):
        if val.dtype not in _ALLOWED_NP_FLOAT_DTYPES:
            raise TypeError(
                f"{name} violates V15 #1934 strict IEEE FP32/FP64 policy: got {val.dtype}"
            )
    elif isinstance(val, np.signedinteger):
        pass
    elif type(val) not in (int, float):
        raise TypeError(f"{name} must be a strict real scalar, got {type(val).__name__}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(
            f"{name} overflows IEEE FP64 finite range: {_safe_scalar_repr(val)}"
        ) from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {_safe_scalar_repr(val)}")
    if min_value is not None:
        if (strict_min and fval <= min_value) or (not strict_min and fval < min_value):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_value}, got {fval}")
    if max_value is not None:
        if (strict_max and fval >= max_value) or (not strict_max and fval > max_value):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must be {op} {max_value}, got {fval}")
    return fval


def _require_i64_timestamp_scalar(
    val: Any,
    name: str,
    *,
    data_mode: DataMode,
) -> int:
    """Validate a scalar UTC nanosecond timestamp (Mode A seal + signed int64 bounds)."""
    mode = _require_strict_data_mode(data_mode)
    ival = _require_strict_int(val, name)
    if ival == INT64_MIN:
        raise ValueError(f"{name} contains forbidden INT64_MIN NaT sentinel")
    if mode == DataMode.MODE_A_PRE2024 and ival >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"MODE_A_PRE2024 SEAL VIOLATION: {name}={ival} >= "
            f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)."
        )
    if ival < EARLIEST_VALID_TS_NS or ival >= _MAX_VALID_TS_NS_EXCLUSIVE:
        raise ValueError(
            f"{name}={ival} out of valid signed int64 UTC range "
            f"[{EARLIEST_VALID_TS_NS}, {_MAX_VALID_TS_NS_EXCLUSIVE - 1}] (< 2**62)."
        )
    return ival


_HORIZON_ID_12H_CANDIDATES: dict[HorizonId, tuple[str, ...]] = {
    HorizonId.H_1MIN: ("H_1MIN", "H_1M"),
    HorizonId.H_1W: ("H_1W", "H_7D"),
    HorizonId.H_1MTH: ("H_1MTH",),
    HorizonId.H_3MTH: ("H_3MTH",),
}
_HORIZON_ID_10H_CANDIDATES: dict[HorizonId, tuple[str, ...]] = {
    HorizonId.H_1MIN: ("H_1MIN",),
    HorizonId.H_30M: ("H_30M",),
    HorizonId.H_1W: ("H_1W", "H_7D"),
    HorizonId.H_1MTH: ("H_1MTH", "H_1M"),
    HorizonId.H_3MTH: ("H_3MTH", "H_3M"),
}


def _resolve_horizon_slot(
    horizon_index: int | str | HorizonId | None,
    horizon_names: tuple[str, ...],
    *,
    n_horizons: int,
    default_name: str = "H_O2O",
) -> int:
    """Resolve canonical horizon slot by name (`HorizonId`/`str`/`None->'H_O2O'`) or exact `int`.

    CRITICAL (`CARBON-XSEAM-P0-1` & `OPEN-MINOR-P2-A`): `HorizonId` is an `IntEnum`
    (`int(HorizonId.H_O2O) == 5`, `HorizonId.H_1MTH.name == 'H_1M'`). On 12-horizon outputs
    (`CANONICAL_12_HORIZON_CODES` where slot 0 is `'H_1M'` = 1-min and slot 9 is `'H_1MTH'` =
    1-month), resolve via `HORIZON_ID_TO_SLOT12` and unambiguous 12H candidates so
    `HorizonId.H_1MTH` NEVER aliases slot 0!
    """
    if horizon_index is None:
        try:
            h_idx = horizon_names.index(default_name)
        except ValueError as exc:
            raise ValueError(
                f"Default horizon {default_name!r} not found in horizon_names={horizon_names!r}"
            ) from exc
    elif isinstance(horizon_index, HorizonId):
        has_ambiguous_h1m = (
            n_horizons != 12
            and "H_1M" in horizon_names
            and "H_1MTH" not in horizon_names
            and ("H_30M" in horizon_names or "H_1MIN" in horizon_names)
        )
        if has_ambiguous_h1m and horizon_index in (HorizonId.H_1MIN, HorizonId.H_1MTH):
            raise ValueError(
                "AMBIGUOUS_HORIZON_VOCAB: non-12H horizon_names mixes intraday markers "
                "('H_30M'/'H_1MIN') with 'H_1M' without 'H_1MTH'; cannot resolve "
                f"HorizonId.{horizon_index.name} in {horizon_names!r}"
            )
        is_12_vocab = n_horizons == 12 or "H_1MTH" in horizon_names or "H_1MIN" in horizon_names
        cands = (
            _HORIZON_ID_12H_CANDIDATES.get(horizon_index, (horizon_index.name,))
            if is_12_vocab
            else _HORIZON_ID_10H_CANDIDATES.get(horizon_index, (horizon_index.name,))
        )
        h_idx = -1
        if n_horizons == 12 and horizon_index in HORIZON_ID_TO_SLOT12:
            slot12 = int(HORIZON_ID_TO_SLOT12[horizon_index])
            if 0 <= slot12 < len(horizon_names) and horizon_names[slot12] in cands:
                h_idx = slot12
        if h_idx < 0:
            for cand in cands:
                if cand in horizon_names:
                    h_idx = horizon_names.index(cand)
                    break
        if h_idx < 0:
            raise ValueError(
                f"HorizonId.{horizon_index.name} (candidates={cands!r}) not found in "
                f"horizon_names={horizon_names!r}"
            )
    elif type(horizon_index) is str:
        try:
            h_idx = horizon_names.index(horizon_index)
        except ValueError as exc:
            raise ValueError(
                f"Horizon name {horizon_index!r} not found in horizon_names={horizon_names!r}"
            ) from exc
    elif isinstance(horizon_index, str):
        raise TypeError(
            "horizon_index string must be exact str (no subclass), "
            f"got {type(horizon_index).__name__}"
        )
    elif type(horizon_index) is int or isinstance(horizon_index, np.signedinteger):
        h_idx = _require_strict_int(horizon_index, "horizon_index", min_value=0)
    else:
        raise TypeError(
            "horizon_index must be None, HorizonId, exact str, or exact integer "
            f"(no bool, foreign IntEnum, unsigned int, or int subclass), "
            f"got {type(horizon_index).__name__}"
        )
    if h_idx < 0 or h_idx >= n_horizons:
        raise ValueError(f"horizon_index={h_idx} out of bounds for n_horizons={n_horizons}")
    return h_idx


def _require_training_mode_a(
    data_mode: DataMode,
    *,
    allow_mode_b_training: bool,
    caller: str,
) -> DataMode:
    """Reject MODE_B_LIVE_T0 inside training loops unless explicitly opted in."""
    mode = _require_strict_data_mode(data_mode)
    allow_b = _require_strict_bool(allow_mode_b_training, "allow_mode_b_training")
    if mode != DataMode.MODE_A_PRE2024 and not allow_b:
        raise SealViolationError(
            f"MODE_A_TRAINING_SEAL_VIOLATION ({caller}): training on {mode.value!r} is "
            "forbidden by default; strictly DataMode.MODE_A_PRE2024 (< 2024-01-01T00:00:00Z) "
            "is permitted unless allow_mode_b_training=True."
        )
    return mode


def _safe_scale_i64_scalar(
    val: int, mult: float, name: str, *, min_value: int | None = None
) -> int:
    """Scale an integer by a finite float with strict signed int64 overflow rejection."""
    raw = float(val) * float(mult)
    if not math.isfinite(raw):
        raise OverflowError(f"{name} overflowed during scaling ({val} * {mult})")
    scaled = int(round(raw))
    if scaled <= INT64_MIN or scaled > _INT64_MAX:
        raise OverflowError(
            f"{name}={scaled} exceeds signed int64 bounds ({INT64_MIN}, {_INT64_MAX}]"
        )
    if min_value is not None and scaled < min_value:
        raise ValueError(f"{name}={scaled} must be >= {min_value}")
    return scaled


def _safe_scale_i64_array(
    arr: np.ndarray,
    mult: float,
    name: str,
    *,
    min_value: int | None = None,
) -> np.ndarray:
    """Scale a signed int64 ndarray with strict overflow and sign checks."""
    raw = np.rint(arr.astype(np.float64) * float(mult))
    if raw.size > 0:
        if not bool(np.isfinite(raw).all()):
            raise OverflowError(f"{name} overflowed to non-finite during scaling by {mult}")
        if float(raw.max()) > float(_INT64_MAX - 1024) or float(raw.min()) <= float(INT64_MIN):
            raise OverflowError(
                f"{name} scaled values [{float(raw.min())}, {float(raw.max())}] exceed int64 range"
            )
    out = np.ascontiguousarray(raw.astype(np.int64))
    if min_value is not None and out.size > 0 and bool((out < min_value).any()):
        raise ValueError(f"{name} must be >= {min_value} after scaling")
    return out


def _iter_backend_fp32_precision_nodes() -> list[tuple[str, Any]]:
    """Enumerate all PyTorch backend objects exposing `fp32_precision` sub-knobs."""
    nodes: list[tuple[str, Any]] = [("torch.backends", torch.backends)]
    cuda_be = getattr(torch.backends, "cuda", None)
    if cuda_be is not None:
        cuda_mm = getattr(cuda_be, "matmul", None)
        if cuda_mm is not None:
            nodes.append(("torch.backends.cuda.matmul", cuda_mm))
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        nodes.append(("torch.backends.cudnn", cudnn_be))
        for sub in ("conv", "rnn"):
            sub_obj = getattr(cudnn_be, sub, None)
            if sub_obj is not None:
                nodes.append((f"torch.backends.cudnn.{sub}", sub_obj))
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None:
        nodes.append(("torch.backends.mkldnn", mkldnn_be))
        for sub in ("matmul", "conv", "rnn"):
            sub_obj = getattr(mkldnn_be, sub, None)
            if sub_obj is not None:
                nodes.append((f"torch.backends.mkldnn.{sub}", sub_obj))
    return nodes


def enforce_strict_ieee_fp32() -> None:
    """Explicitly configure PyTorch runtime for strict IEEE-754 FP32 (#1934)."""
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "V15 #1934 precision violation: cannot enforce IEEE FP32 inside active "
            "mixed-precision context."
        )
    # Reset every new-API fp32_precision knob BEFORE touching legacy allow_tf32 setters
    # so PyTorch 2.14+ mixed-API guards never crash (e.g. after cudnn.fp32_precision='tf32').
    for _, node in _iter_backend_fp32_precision_nodes():
        try:
            cur_val = getattr(node, "fp32_precision", None)
        except RuntimeError:
            cur_val = "mixed"
        if cur_val is not None:
            node.fp32_precision = "ieee"
    torch.set_float32_matmul_precision("highest")
    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        try:
            matmul_be.allow_tf32 = False
        except (AttributeError, RuntimeError):
            matmul_be.fp32_precision = "ieee"
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        try:
            cudnn_be.allow_tf32 = False
        except (AttributeError, RuntimeError):
            cudnn_be.fp32_precision = "ieee"
            for sub in ("conv", "rnn"):
                sub_obj = getattr(cudnn_be, sub, None)
                if sub_obj is not None and getattr(sub_obj, "fp32_precision", None) is not None:
                    sub_obj.fp32_precision = "ieee"
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None:
        try:
            mk_tf32 = getattr(mkldnn_be, "allow_tf32", None)
        except RuntimeError:
            mk_tf32 = None
        if bool(mk_tf32):
            mkldnn_be.allow_tf32 = False


_OMEGA_FP64_CACHE: dict[tuple[str, tuple[float, ...]], Tensor] = {}
_LEGAL_FM8_LUT_CACHE: dict[tuple[str, bool], Tensor] = {}


@dataclass
class _DeferredSyncState:
    device: torch.device
    err_flag: Tensor  # 0-d torch.int32 bitmask on `device`
    unique_fm8_pids: tuple[int, ...] | None = None
    fm8_tensor_id: int | None = None


_DEFERRED_SYNC_CTX: contextvars.ContextVar[_DeferredSyncState | None] = contextvars.ContextVar(
    "v15_posttrain_deferred_sync_ctx",
    default=None,
)


@contextlib.contextmanager
def _deferred_sync_scope(
    device: torch.device,
    *,
    unique_fm8_pids: tuple[int, ...] | None = None,
    fm8_tensor_id: int | None = None,
):
    state = _DeferredSyncState(
        device=device,
        err_flag=torch.zeros((), device=device, dtype=torch.int32),
        unique_fm8_pids=unique_fm8_pids,
        fm8_tensor_id=fm8_tensor_id,
    )
    tok = _DEFERRED_SYNC_CTX.set(state)
    try:
        yield state
    finally:
        _DEFERRED_SYNC_CTX.reset(tok)


def _get_cached_omega_fp64(
    quantile_levels: tuple[float, ...],
    device: torch.device,
) -> Tensor:
    q_key = tuple(float(t) for t in quantile_levels)
    key = (str(device), q_key)
    cached = _OMEGA_FP64_CACHE.get(key)
    if cached is not None:
        return cached
    omega = torch.tensor(
        compute_canonical_quadrature_weights(quantile_levels),
        dtype=torch.float64,
        device=device,
    )
    if len(_OMEGA_FP64_CACHE) >= 32:
        _OMEGA_FP64_CACHE.clear()
    _OMEGA_FP64_CACHE[key] = omega
    return omega


def _get_legal_fm8_lut(device: torch.device, allow_pad: bool) -> Tensor:
    key = (str(device), bool(allow_pad))
    cached = _LEGAL_FM8_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    # Index shifted = code + 1 -> slot 0 is FM8_PAD_CODE (-1), slots 1..128 are codes 0..127
    lut_list = [bool(allow_pad)] + [(code in LEGAL_FM8_CODES) for code in range(128)]
    lut = torch.tensor(lut_list, dtype=torch.bool, device=device)
    if len(_LEGAL_FM8_LUT_CACHE) >= 32:
        _LEGAL_FM8_LUT_CACHE.clear()
    _LEGAL_FM8_LUT_CACHE[key] = lut
    return lut


def _build_fm8_hist_130(t_ids: Tensor) -> Tensor:
    """Fixed-size 130-int64 hist `[out_of_range, cnt(-1), cnt(0)..cnt(127)]` (0 syncs)."""
    flat = t_ids.reshape(-1)
    shifted = flat + 1
    in_range = (shifted >= 0) & (shifted < 129)
    # Slot 0 counts out-of-range codes; slots 1..129 count shifted codes 0..128 (-1..127)
    slot_idx = torch.where(in_range, shifted + 1, torch.zeros_like(shifted))
    ones = torch.ones_like(slot_idx, dtype=torch.int64)
    hist = torch.zeros(130, device=t_ids.device, dtype=torch.int64)
    return hist.scatter_add_(0, slot_idx, ones)


def _batched_nonfinite_flag(
    tensors: list[Tensor],
    *,
    target_device: torch.device | None = None,
) -> Tensor | None:
    """Single 0-d `torch.bool` non-finite flag via `torch._foreach_norm(..., inf)` (0 syncs).

    Using L_inf norm guarantees ZERO overflow on finite FP32 (`3.4e38`) / FP64 (`1.7e308`)
    tensors while propagating ANY `NaN`/`+Inf`/`-Inf` to a non-finite norm identically.
    """
    grouped: dict[tuple[torch.device, torch.dtype], list[Tensor]] = {}
    first_dev: torch.device | None = target_device
    for t in tensors:
        if t.numel() == 0:
            continue
        if first_dev is None:
            first_dev = t.device
        grouped.setdefault((t.device, t.dtype), []).append(t.detach())
    if not grouped or first_dev is None:
        return None
    flags: list[Tensor] = []
    for _, ts in grouped.items():
        norms = torch._foreach_norm(ts, float("inf"))
        flags.append((~torch.isfinite(torch.stack(norms)).all()).to(device=first_dev))
    return flags[0] if len(flags) == 1 else torch.stack(flags).any()


def assert_strict_ieee_fp32_runtime(
    *objs: Any,
    module: nn.Module | tuple[nn.Module, ...] | None = None,
    device: torch.device | None = None,
    allow_fp64_tensors: bool = True,
    require_finite: bool = True,
    require_float: bool = False,
) -> None:
    """Fail closed on sub-FP32/complex dtypes, mixed-precision, TF32, or non-highest matmul."""
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "V15 #1934 precision violation: active mixed-precision context is forbidden; "
            "pure IEEE FP32 is mandatory."
        )
    if device is not None and device.type not in ("cpu", "cuda"):
        if torch.is_autocast_enabled(device.type):
            raise RuntimeError(
                f"V15 #1934 precision violation: active mixed-precision context on {device.type!r}."
            )
    if torch.get_default_dtype() not in (torch.float32, torch.float64):
        raise RuntimeError(
            "V15 #1934 precision violation: default dtype must be IEEE FP32/FP64, "
            f"got {torch.get_default_dtype()}."
        )
    # Check ALL new-API fp32_precision knobs FIRST (torch.backends, cuda.matmul,
    # cudnn{,.conv,.rnn}, mkldnn{,.matmul,.conv,.rnn}) before legacy allow_tf32/matmul queries!
    for node_name, node in _iter_backend_fp32_precision_nodes():
        try:
            fp32_prec = getattr(node, "fp32_precision", None)
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation: inconsistent backend state reading "
                f"{node_name}.fp32_precision ({exc})."
            ) from exc
        if fp32_prec is not None and str(fp32_prec).lower() not in ("ieee", "none"):
            raise RuntimeError(
                f"V15 #1934 precision violation: {node_name}.fp32_precision={fp32_prec!r} "
                "is forbidden; pure IEEE FP32 ('ieee'/'none') is mandatory."
            )
    try:
        mm_prec = torch.get_float32_matmul_precision()
    except RuntimeError as exc:
        raise RuntimeError(
            f"V15 #1934 precision violation: mixed-API float32_matmul_precision state ({exc})."
        ) from exc
    if mm_prec != "highest":
        raise RuntimeError(
            "V15 #1934 precision violation: float32_matmul_precision must be 'highest', "
            f"got {mm_prec!r}."
        )
    cuda_be = getattr(torch.backends, "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    if matmul_be is not None:
        try:
            cuda_tf32 = bool(getattr(matmul_be, "allow_tf32", False))
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation: mixed-API cuda.matmul.allow_tf32 state ({exc})."
            ) from exc
        if cuda_tf32:
            raise RuntimeError(
                "V15 #1934 precision violation: torch.backends.cuda.matmul.allow_tf32=True "
                "is forbidden; pure IEEE FP32 is mandatory."
            )
    cudnn_be = getattr(torch.backends, "cudnn", None)
    if cudnn_be is not None:
        try:
            cudnn_tf32 = bool(getattr(cudnn_be, "allow_tf32", False))
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation: mixed-API cudnn.allow_tf32 state ({exc})."
            ) from exc
        if cudnn_tf32:
            raise RuntimeError(
                "V15 #1934 precision violation: torch.backends.cudnn.allow_tf32=True "
                "is forbidden; pure IEEE FP32 is mandatory."
            )
    mkldnn_be = getattr(torch.backends, "mkldnn", None)
    if mkldnn_be is not None:
        try:
            mkldnn_tf32 = bool(getattr(mkldnn_be, "allow_tf32", False))
        except RuntimeError as exc:
            raise RuntimeError(
                f"V15 #1934 precision violation: mixed-API mkldnn.allow_tf32 state ({exc})."
            ) from exc
        if mkldnn_tf32:
            raise RuntimeError(
                "V15 #1934 precision violation: torch.backends.mkldnn.allow_tf32=True "
                "is forbidden; pure IEEE FP32 is mandatory."
            )

    allowed_t_dtypes = (torch.float32, torch.float64) if allow_fp64_tensors else (torch.float32,)
    allowed_np_dtypes = _ALLOWED_NP_FLOAT_DTYPES if allow_fp64_tensors else {np.dtype(np.float32)}
    finite_checks: list[tuple[str, Tensor]] = []
    for idx, obj in enumerate(objs):
        if obj is None:
            continue
        if isinstance(obj, Tensor):
            if obj.is_complex():
                raise TypeError(
                    f"V15 #1934 precision violation: input[{idx}] has forbidden complex dtype "
                    f"{obj.dtype}."
                )
            if obj.is_floating_point():
                if obj.dtype not in allowed_t_dtypes:
                    raise TypeError(
                        f"V15 #1934 precision violation: input[{idx}] has forbidden dtype "
                        f"{obj.dtype} (allowed={allowed_t_dtypes})."
                    )
                if require_finite and obj.numel() > 0:
                    finite_checks.append((f"input[{idx}]", obj))
            elif require_float:
                raise TypeError(
                    f"V15 #1934 precision violation: input[{idx}] must be IEEE floating Tensor "
                    f"{allowed_t_dtypes}, got {obj.dtype}."
                )
        elif isinstance(obj, np.ndarray):
            if np.issubdtype(obj.dtype, np.complexfloating):
                raise TypeError(
                    f"V15 #1934 precision violation: ndarray[{idx}] has forbidden complex dtype "
                    f"{obj.dtype}."
                )
            if np.issubdtype(obj.dtype, np.floating):
                if obj.dtype not in allowed_np_dtypes:
                    raise TypeError(
                        f"V15 #1934 precision violation: ndarray[{idx}] has forbidden dtype "
                        f"{obj.dtype}."
                    )
                if require_finite and obj.size > 0 and not bool(np.isfinite(obj).all()):
                    raise ValueError(f"Non-finite values (NaN/Inf) detected in ndarray[{idx}].")
            elif require_float:
                raise TypeError(
                    f"V15 #1934 precision violation: ndarray[{idx}] must have IEEE floating "
                    f"dtype (float32/float64), got {obj.dtype}."
                )
        elif require_float:
            raise TypeError(
                f"V15 #1934 precision violation: input[{idx}] must be Tensor or ndarray, "
                f"got {type(obj).__name__}."
            )

    if module is not None:
        modules: tuple[nn.Module, ...]
        if isinstance(module, nn.Module):
            modules = (module,)
        elif isinstance(module, tuple) and all(isinstance(m, nn.Module) for m in module):
            modules = module
        else:
            raise TypeError(
                f"module must be nn.Module or tuple[nn.Module, ...], got {type(module).__name__}"
            )
        for mod in modules:
            for pname, param in mod.named_parameters():
                if (
                    param.is_complex()
                    or not param.is_floating_point()
                    or param.dtype != torch.float32
                ):
                    raise TypeError(
                        f"V15 #1934 precision violation: nn.Parameter '{pname}' has dtype "
                        f"{param.dtype}; strictly torch.float32 is mandatory."
                    )
                if require_finite and param.numel() > 0:
                    finite_checks.append((f"nn.Parameter '{pname}'", param))
            for bname, buf in mod.named_buffers():
                if buf.is_complex():
                    raise TypeError(
                        f"V15 #1934 precision violation: buffer '{bname}' has forbidden complex "
                        f"dtype {buf.dtype}."
                    )
                if buf.is_floating_point():
                    if buf.dtype not in (torch.float32, torch.float64):
                        raise TypeError(
                            f"V15 #1934 precision violation: buffer '{bname}' has forbidden dtype "
                            f"{buf.dtype}; IEEE FP32/FP64 is mandatory."
                        )
                    if require_finite and buf.numel() > 0:
                        finite_checks.append((f"buffer '{bname}'", buf))

    if require_finite and finite_checks:
        deferred = _DEFERRED_SYNC_CTX.get()
        bad_flag = _batched_nonfinite_flag(
            [t for _, t in finite_checks],
            target_device=deferred.device if deferred is not None else None,
        )
        if bad_flag is not None:
            if deferred is not None:
                deferred.err_flag.bitwise_or_(
                    bad_flag.to(device=deferred.device, dtype=torch.int32)
                )
            elif bool(bad_flag.item()):
                for label, t in finite_checks:
                    if not bool(torch.isfinite(t).all().item()):
                        if label.startswith("input["):
                            raise ValueError(f"Non-finite values (NaN/Inf) detected in {label}.")
                        kind, name_q = label.split(" ", 1)
                        raise ValueError(f"Non-finite {kind} detected in {name_q}.")


class _StrictIEEEFP32AutogradGuard(torch.autograd.Function):
    """Identity autograd barrier enforcing `#1934` IEEE FP32/FP64 policy inside `.backward()`."""

    @staticmethod
    def forward(
        ctx: Any, x: Tensor, module_ref: nn.Module | tuple[nn.Module, ...] | None
    ) -> Tensor:
        ctx.module_ref = module_ref
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None]:
        if not isinstance(grad_out, Tensor):
            raise TypeError(
                "V15 #1934 violation: backward grad_out must be torch.Tensor, "
                f"got {type(grad_out).__name__}"
            )
        assert_strict_ieee_fp32_runtime(
            grad_out,
            module=ctx.module_ref,
            device=grad_out.device,
            require_float=True,
        )
        return grad_out, None


def _guard_autograd_fp32(
    tensor: Tensor, module: nn.Module | tuple[nn.Module, ...] | None = None
) -> Tensor:
    """Attach `#1934` backward runtime/dtype/parameter guard whenever `tensor.requires_grad`."""
    if tensor.requires_grad:
        return _StrictIEEEFP32AutogradGuard.apply(tensor, module)
    return tensor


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
            f"families {CANONICAL_FIVE_FAMILIES} ONLY (NO 6th family permitted!)."
        )
    return family_id


def assert_stage4_rl_f5_only(
    family_id: Any,
    *,
    architecture_variant: str | None = None,
) -> tuple[str, str]:
    """Enforce that Stage-4 RL is strictly an `F5` / `OMNI_5FAM` execution overlay."""
    if type(family_id) is not str:
        raise TypeError(
            f"STAGE4_RL_F5_ONLY_VIOLATION: family_id must be str ('F5' or 'OMNI_5FAM'), "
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
            f"rejected family_id={family_id!r} (allowed canonical families: "
            f"{CANONICAL_FIVE_FAMILIES}, Stage-4 RL trunk: 'F5' ONLY)."
        )
    if type(resolved_var) is not str or resolved_var not in STAGE4_RL_ALLOWED_VARIANTS:
        raise ValueError(
            f"STAGE4_RL_F5_ONLY_VIOLATION: architecture_variant={resolved_var!r} must be in "
            f"{sorted(STAGE4_RL_ALLOWED_VARIANTS)}."
        )
    return canonical_fam, resolved_var


def _require_strict_data_mode(data_mode: Any) -> DataMode:
    if type(data_mode) is not DataMode:
        raise TypeError(
            f"data_mode must be exact mars_titan.v15.contracts.types.DataMode, "
            f"got {type(data_mode).__name__}"
        )
    return data_mode


def _validate_timestamps_i64(
    timestamps_ns: Any,
    *,
    name: str = "timestamps_ns",
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
    require_monotonic: bool = True,
    require_strictly_increasing: bool = False,
) -> np.ndarray:
    """Validate int64 UTC nanosecond timestamps and enforce Mode A (< 2024-01-01Z) seal."""
    mode = _require_strict_data_mode(data_mode)
    if isinstance(timestamps_ns, Tensor):
        if timestamps_ns.dtype not in _SIGNED_INT_TORCH_DTYPES:
            raise TypeError(f"{name} must have signed integer dtype, got {timestamps_ns.dtype}")
        t_det = timestamps_ns.detach()
        if t_det.device.type != "cpu":
            t_det = t_det.cpu()
        arr = t_det.numpy().astype(np.int64, copy=False)
    elif isinstance(timestamps_ns, np.ndarray):
        if timestamps_ns.dtype == np.bool_ or not np.issubdtype(
            timestamps_ns.dtype, np.signedinteger
        ):
            raise TypeError(
                f"{name} must have signed integer dtype (unsigned rejected to prevent "
                f"two's-complement wrap-around), got {timestamps_ns.dtype}"
            )
        arr = timestamps_ns.astype(np.int64, copy=False)
    else:
        raise TypeError(f"{name} must be a numpy.ndarray or torch.Tensor of int64")

    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    flat = arr.ravel()
    if bool((flat == INT64_MIN).any()):
        raise ValueError(f"{name} contains forbidden INT64_MIN NaT sentinel")
    min_ts = int(flat.min())
    if min_ts < EARLIEST_VALID_TS_NS:
        raise ValueError(
            f"{name} contains timestamp {min_ts} preceding EARLIEST_VALID_TS_NS "
            f"1926-01-01T00:00:00Z ({EARLIEST_VALID_TS_NS})"
        )
    max_ts = int(flat.max())
    if mode == DataMode.MODE_A_PRE2024 and max_ts >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"MODE_A_PRE2024 SEAL VIOLATION in {name}: timestamp {max_ts} >= "
            f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)."
        )
    if max_ts >= _MAX_VALID_TS_NS_EXCLUSIVE:
        raise ValueError(
            f"{name} contains timestamp {max_ts} >= {_MAX_VALID_TS_NS_EXCLUSIVE} (2**62); "
            "extreme signed int64 upper-boundary timestamps are rejected in all modes."
        )
    if arr.ndim == 1 and arr.size > 1:
        # Overflow-free elementwise comparisons (never np.diff, which wraps on signed int64!).
        if require_strictly_increasing and bool((arr[1:] <= arr[:-1]).any()):
            raise ValueError(f"{name} must be strictly chronologically increasing")
        if require_monotonic and bool((arr[1:] < arr[:-1]).any()):
            raise ValueError(f"{name} must be chronologically non-decreasing")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _validate_matured_oof_gate(
    decision_ts_ns: Any,
    matured_ts_ns: Any,
    *,
    cutoff_ts_ns: int | None = None,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
    name_prefix: str = "oof",
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce causal maturity (`matured > decision`), Mode A seal, and `< cutoff_ts_ns` gate."""
    dec = _validate_timestamps_i64(
        decision_ts_ns,
        name=f"{name_prefix}_decision_ts_ns",
        data_mode=data_mode,
        require_monotonic=False,
    )
    mat = _validate_timestamps_i64(
        matured_ts_ns,
        name=f"{name_prefix}_matured_ts_ns",
        data_mode=data_mode,
        require_monotonic=False,
    )
    if dec.shape != mat.shape:
        raise ValueError(
            f"{name_prefix} decision_ts_ns shape {dec.shape} != matured_ts_ns shape {mat.shape}"
        )
    if bool((mat <= dec).any()):
        raise ValueError(
            f"CAUSAL_MATURITY_VIOLATION ({name_prefix}): found matured_ts_ns <= decision_ts_ns."
        )
    if cutoff_ts_ns is not None:
        cut = _require_i64_timestamp_scalar(cutoff_ts_ns, "cutoff_ts_ns", data_mode=data_mode)
        if bool((mat >= cut).any()):
            raise ValueError(
                f"IMMATURE_OOF_LEAKAGE ({name_prefix}): active label/reward matured_ts_ns "
                f"{int(mat.max())} >= decision cutoff_ts_ns {cut}; strictly matured < t required."
            )
    return dec, mat


def validate_fm8_partition_ids(
    fm8_partition_ids: Any,
    *,
    expected_n: int | None = None,
    name: str = "fm8_partition_ids",
    allow_pad: bool = True,
) -> torch.Tensor:
    """Validate legal FM-8 codes (`market_id * 16 + instrument_type`, plus `-1` PAD)."""
    if isinstance(fm8_partition_ids, Tensor):
        if fm8_partition_ids.dtype not in _SIGNED_INT_TORCH_DTYPES:
            raise TypeError(f"{name} must be signed int Tensor, got {fm8_partition_ids.dtype}")
        t_ids = fm8_partition_ids.to(dtype=torch.int64)
    elif isinstance(fm8_partition_ids, np.ndarray):
        if fm8_partition_ids.dtype == np.bool_ or not np.issubdtype(
            fm8_partition_ids.dtype, np.signedinteger
        ):
            raise TypeError(f"{name} must have signed integer dtype, got {fm8_partition_ids.dtype}")
        t_ids = torch.as_tensor(fm8_partition_ids, dtype=torch.int64)
    else:
        raise TypeError(f"{name} must be Tensor or ndarray, got {type(fm8_partition_ids).__name__}")

    if t_ids.ndim < 1:
        raise ValueError(f"{name} must have ndim >= 1, got shape {tuple(t_ids.shape)}")
    if expected_n is not None and int(t_ids.shape[-1]) != expected_n:
        raise ValueError(f"{name} trailing dim {int(t_ids.shape[-1])} != expected N={expected_n}")
    deferred = _DEFERRED_SYNC_CTX.get()
    if (
        allow_pad
        and deferred is not None
        and deferred.fm8_tensor_id is not None
        and (id(fm8_partition_ids) == deferred.fm8_tensor_id or id(t_ids) == deferred.fm8_tensor_id)
    ):
        return t_ids
    if isinstance(fm8_partition_ids, np.ndarray):
        for code in np.unique(fm8_partition_ids):
            c_int = int(code)
            if allow_pad and c_int == FM8_PAD_CODE:
                continue
            if c_int not in LEGAL_FM8_CODES:
                raise ValueError(
                    f"ILLEGAL_FM8_PARTITION_ID: code={c_int} is not in legal FM-8 codes "
                    f"{sorted(LEGAL_FM8_CODES)}."
                )
        return t_ids
    lut = _get_legal_fm8_lut(t_ids.device, allow_pad=allow_pad)
    shifted = t_ids + 1
    in_range = (shifted >= 0) & (shifted < 129)
    all_ok = (in_range & lut[shifted.clamp(0, 128)]).all()
    if not bool(all_ok.item()):
        for code in torch.unique(t_ids).tolist():
            c_int = int(code)
            if allow_pad and c_int == FM8_PAD_CODE:
                continue
            if c_int not in LEGAL_FM8_CODES:
                raise ValueError(
                    f"ILLEGAL_FM8_PARTITION_ID: code={c_int} is not in legal FM-8 codes "
                    f"{sorted(LEGAL_FM8_CODES)}."
                )
    return t_ids


def _resolve_killswitch_gross_cap(
    killswitch_gross_cap: float | Tensor | None,
    killswitch_decision: KillSwitchDecision | None,
    *,
    max_gross_leverage: float,
    batch_shape: tuple[int, ...],
    device: torch.device,
) -> Tensor:
    """Compute `effective_gross_cap = min(max_gross, killswitch_gross_cap)` fail-closed."""
    eff = torch.full(batch_shape, float(max_gross_leverage), dtype=torch.float64, device=device)
    if killswitch_decision is not None:
        if not isinstance(killswitch_decision, KillSwitchDecision):
            raise TypeError(
                f"killswitch_decision must be KillSwitchDecision, got "
                f"{type(killswitch_decision).__name__}"
            )
        ks_d = _require_finite_float(
            killswitch_decision.gross_exposure_cap,
            "killswitch_decision.gross_exposure_cap",
            min_value=0.0,
        )
        eff = torch.minimum(eff, torch.full_like(eff, ks_d))
    if killswitch_gross_cap is not None:
        if isinstance(killswitch_gross_cap, Tensor):
            assert_strict_ieee_fp32_runtime(killswitch_gross_cap, require_float=True)
            ks_t = killswitch_gross_cap.to(device=device, dtype=torch.float64)
            deferred_ks = _DEFERRED_SYNC_CTX.get()
            neg_ks = (ks_t < 0.0).any()
            if deferred_ks is not None:
                deferred_ks.err_flag.bitwise_or_(
                    neg_ks.to(device=deferred_ks.device, dtype=torch.int32)
                )
            elif bool(neg_ks.item()):
                raise ValueError("killswitch_gross_cap must be >= 0.0")
            ks_b = torch.broadcast_to(ks_t, batch_shape)
            eff = torch.minimum(eff, ks_b)
        else:
            ks_f = _require_finite_float(
                killswitch_gross_cap, "killswitch_gross_cap", min_value=0.0
            )
            eff = torch.minimum(eff, torch.full_like(eff, ks_f))
    return eff


# ---------------------------------------------------------------------------
# Exact Upward FP64 Primitives: Smooth CVaR, 20-Atom CRPS+FZ0, CAGrad, ConfTr
# ---------------------------------------------------------------------------


def smooth_cvar_fp64(
    losses: Tensor,
    *,
    p_tail: float = 0.10,
    tau: float = 1e-3,
) -> Tensor:
    """Overflow-free Rockafellar-Uryasev smooth CVaR in FP64 with exact Envelope-Theorem grad.

    Delegates to the frozen certified Tier-B `_envelope_smooth_cvar` order-statistic rank-split
    solver (`multiagent_selfplay_env.py`), remaining exact across extreme ranges (`[-1e307, 0]`,
    `[0, 1e100, 2e100]`, `tau=1e-300`, `tau=1e307`, and `T=1`) with exact unit-simplex gradients
    and fail-closed `#1934` forward/backward autograd protection.
    """
    assert_strict_ieee_fp32_runtime(losses, require_float=True)
    if not isinstance(losses, Tensor):
        raise TypeError(f"losses must be torch.Tensor, got {type(losses).__name__}")
    p_f = _require_finite_float(
        p_tail, "p_tail", min_value=0.0, max_value=1.0, strict_min=True, strict_max=True
    )
    tau_f = _require_finite_float(tau, "tau", min_value=0.0, strict_min=True)
    if losses.ndim < 1 or int(losses.shape[-1]) < 1:
        raise ValueError(f"losses must have ndim >= 1 and last dim >= 1, got {tuple(losses.shape)}")

    ell64 = losses.to(dtype=torch.float64)
    prefix_shape = tuple(ell64.shape[:-1])
    t_len = int(ell64.shape[-1])
    ell_2d = ell64.reshape(-1, t_len)
    if ell_2d.shape[0] == 0:
        cvar = torch.empty(prefix_shape, dtype=torch.float64, device=ell64.device)
        if ell64.requires_grad:
            cvar = cvar + (ell64 * 0.0).sum(dim=-1)
        return _guard_autograd_fp32(cvar)
    cvar_1d = _envelope_smooth_cvar(ell_2d, p_tail=p_f, tau=tau_f)
    cvar = cvar_1d.reshape(prefix_shape)
    return _guard_autograd_fp32(cvar)


def compute_20atom_crps_fz0_loss_fp64(
    output: UnifiedHorizonOutput,
    target_simple: Tensor,
    *,
    target_log: Tensor | None = None,
    mask_valid: Tensor | None = None,
    p_tail: float = 0.05,
    l_min: float = -10.0,
    w_fz0: float = 0.25,
    w_pinball: float = 0.05,
    w_ruin_bce: float = 0.25,
    horizon_index: int | str | HorizonId | None = None,
    w_crps: float = 1.0,
    use_fused_kernel: bool | None = None,
) -> dict[str, Tensor]:
    """Exact differentiable 20-atom `CRPS_mix + FZ0 + Pinball + RuinBCE` in upward FP64.

    Reuses `crps_mix_loss_fp64`, `invert_20atom_unconditional_simple_quantiles_fp64`,
    and `pinball_loss_fp64` from frozen `UnifiedHorizonHead`, paired with exact shifted
    0-homogeneous Fissler-Ziegel `FZ0` matching `certification_v15.fz0_loss` (`c_0 = 1 - l_min`).
    """
    assert_strict_ieee_fp32_runtime(
        output.quantiles_log,
        output.p_ruin,
        output.ruin_recovery_factor,
        output.ruin_logits,
        target_simple,
        target_log,
        require_float=True,
    )
    p_f = _require_finite_float(
        p_tail,
        "p_tail",
        min_value=float(output.quantile_levels[0]),
        max_value=float(output.quantile_levels[-1]),
    )
    l_min_f = _require_finite_float(l_min, "l_min", max_value=0.0)
    w_crps_f = _require_finite_float(w_crps, "w_crps", min_value=0.25)
    w_fz0_f = _require_finite_float(w_fz0, "w_fz0", min_value=0.0)
    w_pin_f = _require_finite_float(w_pinball, "w_pinball", min_value=0.0)
    w_ruin_f = _require_finite_float(w_ruin_bce, "w_ruin_bce", min_value=0.0)
    if use_fused_kernel is not None:
        _require_strict_bool(use_fused_kernel, "use_fused_kernel")

    if horizon_index is not None:
        h_idx = _resolve_horizon_slot(
            horizon_index,
            output.horizon_names,
            n_horizons=int(output.quantiles_log.shape[-2]),
        )
        q_log = output.quantiles_log[..., h_idx, :]
        p_ruin = output.p_ruin[..., h_idx]
        g_rec = output.ruin_recovery_factor[..., h_idx]
        ruin_logits = output.ruin_logits[..., h_idx]
    else:
        q_log = output.quantiles_log
        p_ruin = output.p_ruin
        g_rec = output.ruin_recovery_factor
        ruin_logits = output.ruin_logits

    y_simp = target_simple.to(device=q_log.device, dtype=torch.float64)
    if y_simp.shape != q_log.shape[:-1]:
        raise ValueError(
            f"target_simple shape {tuple(y_simp.shape)} != "
            f"quantiles prefix {tuple(q_log.shape[:-1])}"
        )

    if mask_valid is not None:
        if not isinstance(mask_valid, Tensor) or mask_valid.dtype != torch.bool:
            raise TypeError("mask_valid must be a torch.bool Tensor")
        if tuple(mask_valid.shape) != tuple(y_simp.shape):
            raise ValueError(
                f"mask_valid shape {tuple(mask_valid.shape)} != target shape {tuple(y_simp.shape)}"
            )
        m_bool = mask_valid.to(device=q_log.device)
    else:
        m_bool = torch.ones_like(y_simp, dtype=torch.bool)

    # 1. Exact 20-atom CRPS_mix in FP64 (dispatches K3-CRPS-FZ0 on FP32 CUDA or fused=True)
    y_for_crps = (
        target_simple.to(device=q_log.device)
        if (
            q_log.dtype == torch.float32
            and target_simple.dtype == torch.float32
            and (q_log.device.type == "cuda" or use_fused_kernel is True)
            and use_fused_kernel is not False
        )
        else y_simp
    )
    deferred = _DEFERRED_SYNC_CTX.get()
    eff_cf: bool | None = False if deferred is not None else None
    eff_err: Tensor | None = deferred.err_flag if deferred is not None else None

    crps_loss = crps_mix_loss_fp64(
        q_log,
        p_ruin,
        g_rec,
        y_for_crps,
        mask_valid=m_bool,
        quantile_levels=output.quantile_levels,
        expm1_log_clamp=output.expm1_log_clamp,
        use_fused_kernel=use_fused_kernel,
        check_finite=eff_cf,
        out_err_flag=eff_err,
    )

    # 2. Exact coherent 20-atom (VaR_{p_tail}, ES_{p_tail}) and differentiable FZ0 in FP64
    q_uncond_simp = invert_20atom_unconditional_simple_quantiles_fp64(
        q_log,
        p_ruin,
        g_rec,
        quantile_levels=output.quantile_levels,
        expm1_log_clamp=output.expm1_log_clamp,
        check_finite=eff_cf,
        out_err_flag=eff_err,
    )  # (..., 19)
    # Pure-Python bisect_left on quantile_levels tuple (0 GPU ops, 0 syncs, 0-ULP vs searchsorted!)
    idx_hi = min(
        max(bisect.bisect_left(output.quantile_levels, p_f), 1),
        len(output.quantile_levels) - 1,
    )
    idx_lo = idx_hi - 1
    alpha_interp = min(
        1.0,
        max(
            0.0,
            (p_f - float(output.quantile_levels[idx_lo]))
            / (float(output.quantile_levels[idx_hi]) - float(output.quantile_levels[idx_lo])),
        ),
    )
    r_var = q_uncond_simp[..., idx_lo] + alpha_interp * (
        q_uncond_simp[..., idx_hi] - q_uncond_simp[..., idx_lo]
    )
    v_loss_raw = -r_var

    # Construct exact 20 loss atoms ell_k = -x_k and compute exact ES via Rockafellar-Uryasev
    # identity ES = VaR + (1 / p_tail) * E[(L - VaR)_+] >= VaR (always coherent & differentiable!).
    omega = _get_cached_omega_fp64(output.quantile_levels, q_log.device)
    q64 = q_log.to(dtype=torch.float64)
    p64 = p_ruin.to(dtype=torch.float64).clamp(0.0, 1.0)
    g64 = g_rec.to(dtype=torch.float64)
    x_ruin = (g64 - 1.0).unsqueeze(-1)
    x_surv = torch.expm1(
        torch.clamp(q64, min=-float(output.expm1_log_clamp), max=float(output.expm1_log_clamp))
    )
    loss_atoms = -torch.cat([x_ruin, x_surv], dim=-1)  # (..., 20)
    masses = torch.cat([p64.unsqueeze(-1), (1.0 - p64).unsqueeze(-1) * omega], dim=-1)
    es_loss_raw = (
        v_loss_raw + (masses * torch.relu(loss_atoms - v_loss_raw.unsqueeze(-1))).sum(dim=-1) / p_f
    )

    c_0 = 1.0 - l_min_f
    v_loss = torch.clamp(v_loss_raw, min=l_min_f)
    e_loss = torch.maximum(es_loss_raw, v_loss)
    v_s = v_loss + c_0
    e_s = e_loss + c_0
    y_loss = torch.where(m_bool, -y_simp, 0.0)
    exceed = torch.relu(y_loss - v_loss)
    fz0_elem = torch.clamp(exceed / (p_f * e_s) + (v_s / e_s) + torch.log(e_s) - 1.0, min=0.0)
    mf = m_bool.to(dtype=torch.float64)
    denom = mf.sum()
    has_valid = denom > 0.0
    safe_denom = torch.where(has_valid, denom, torch.ones_like(denom))
    fz0_term = torch.where(
        has_valid,
        torch.where(m_bool, fz0_elem, 0.0).sum() / safe_denom,
        (fz0_elem * 0.0).sum(),
    )

    # 3. Surviving log-return 19-quantile pinball loss
    eps_ruin = float(output.eps_ruin)
    surv_mask = m_bool & ((1.0 + y_simp) > eps_ruin)
    if target_log is not None:
        y_log_64 = target_log.to(device=q_log.device, dtype=torch.float64)
    else:
        y_log_64 = torch.log1p(torch.where(surv_mask, y_simp, 0.0))
    pin_loss = pinball_loss_fp64(
        q_log,
        y_log_64,
        mask_log=surv_mask,
        quantile_levels=output.quantile_levels,
        check_finite=eff_cf,
        out_err_flag=eff_err,
    )

    # 4. Ruin BCE loss
    is_ruin = ((1.0 + y_simp) <= eps_ruin).to(dtype=torch.float64)
    ruin_bce_elem = F.binary_cross_entropy_with_logits(
        ruin_logits.to(dtype=torch.float64), is_ruin, reduction="none"
    )
    ruin_bce = torch.where(
        has_valid,
        torch.where(m_bool, ruin_bce_elem, 0.0).sum() / safe_denom,
        (ruin_bce_elem * 0.0).sum(),
    )

    total = w_crps_f * crps_loss + w_fz0_f * fz0_term + w_pin_f * pin_loss + w_ruin_f * ruin_bce
    return {
        "total_loss": _guard_autograd_fp32(total),
        "crps_mix_loss": _guard_autograd_fp32(crps_loss),
        "fz0_loss": _guard_autograd_fp32(fz0_term),
        "pinball_loss": _guard_autograd_fp32(pin_loss),
        "ruin_bce_loss": _guard_autograd_fp32(ruin_bce),
        "var_loss": _guard_autograd_fp32(v_loss),
        "es_loss": _guard_autograd_fp32(e_loss),
    }


@dataclass(frozen=True)
class CAGradResult:
    """Analytical closed-form 2-task CAGrad solution & duality certificate (FP64)."""

    d_cagrad_fp64: Tensor
    d_cagrad_fp32: Tensor
    w_crps: float
    w_dfl: float
    c_radius: float
    anchor_mode: Literal["crps_anchored", "liu2021_mean"]
    primal_obj: float
    dual_obj: float
    duality_gap: float
    trust_ball_residual: float
    inner_crps: float
    inner_dfl: float
    inner_anchor: float
    anchor_norm_sq: float
    cosine_tasks: float
    norm_crps: float
    norm_dfl: float
    norm_ratio_dfl_over_crps: float
    conflict_bound_satisfied: bool


def solve_analytical_cagrad_2task_fp64(
    g_crps: Tensor,
    g_dfl: Tensor,
    *,
    c: float = 0.15,
    anchor_mode: Literal["crps_anchored", "liu2021_mean"] = "crps_anchored",
) -> CAGradResult:
    """Exact Liu et al. (NeurIPS 2021) analytical closed-form 2-task CAGrad in FP64.

    Solves the exact minimax dual with ZERO iterative inner loop:
        `max_{||d - g_0||_2 <= c ||g_0||_2} min(<g_crps, d>, <g_dfl, d>)`
        `= min_{w in [0, 1]} [ <g_w, g_0> + phi * ||g_w||_2 ]`
    where `g_w = w * g_crps + (1 - w) * g_dfl`, `phi = c * ||g_0||_2`, `c in [0, 1)`
    (strict `< 1.0` per Liu et al. 2021 convergence theorem guaranteeing
    `<d*, g_0> >= (1 - c) * ||g_0||^2 > 0`), and:
    - `anchor_mode == "crps_anchored"`: `g_0 = g_crps` (guarantees
      `<d*, g_crps> >= (1 - c) * ||g_crps||^2` even under `6.83x+` opposing DFL tail gradients!).
    - `anchor_mode == "liu2021_mean"`: `g_0 = 0.5 * (g_crps + g_dfl)` (vanilla Liu et al. 2021).

    Independent per-task infinity/L2 normalization plus exact adaptive-precision isolated
    `Decimal` (`prec = max(120, 2 * exp_span + 80)`) 2D-plane reduction eliminates single-scale
    underflow (e.g. `1e-20` vs `1e+20`, `5e-324` vs `1e+308`) and `s_max^2` overflow
    (`>= 1e154`, zero `0.0 * inf = NaN` certificates), with pure relative duality tolerances
    (no unscaled `+ 1.0` masking).
    """
    assert_strict_ieee_fp32_runtime(g_crps, g_dfl, require_float=True)
    if not isinstance(g_crps, Tensor) or not isinstance(g_dfl, Tensor):
        raise TypeError("g_crps and g_dfl must both be torch.Tensor")
    c_f = _require_finite_float(c, "c", min_value=0.0, max_value=1.0, strict_max=True)
    if type(anchor_mode) is not str or anchor_mode not in ("crps_anchored", "liu2021_mean"):
        raise ValueError(
            f"anchor_mode must be exact str 'crps_anchored' or 'liu2021_mean', got {anchor_mode!r}"
        )
    if g_crps.shape != g_dfl.shape:
        raise ValueError(f"g_crps shape {tuple(g_crps.shape)} != g_dfl shape {tuple(g_dfl.shape)}")

    g1_orig = g_crps.reshape(-1).to(dtype=torch.float64)
    g2_orig = g_dfl.reshape(-1).to(dtype=torch.float64)
    n_elems = int(g1_orig.numel())
    if n_elems == 0:
        z64 = ((g1_orig + g2_orig) * 0.0).reshape(g_crps.shape)
        return CAGradResult(
            d_cagrad_fp64=_guard_autograd_fp32(z64),
            d_cagrad_fp32=_guard_autograd_fp32(z64.to(dtype=torch.float32)),
            w_crps=0.5,
            w_dfl=0.5,
            c_radius=c_f,
            anchor_mode=anchor_mode,
            primal_obj=0.0,
            dual_obj=0.0,
            duality_gap=0.0,
            trust_ball_residual=0.0,
            inner_crps=0.0,
            inner_dfl=0.0,
            inner_anchor=0.0,
            anchor_norm_sq=0.0,
            cosine_tasks=1.0,
            norm_crps=0.0,
            norm_dfl=0.0,
            norm_ratio_dfl_over_crps=0.0,
            conflict_bound_satisfied=True,
        )

    # Independent per-task scaling across the entire IEEE FP64 exponent range (1e-320 .. 1e+308)
    m1 = float(g1_orig.detach().abs().amax().item())
    m2 = float(g2_orig.detach().abs().amax().item())
    if m1 == 0.0 and m2 == 0.0:
        z64 = ((g1_orig + g2_orig) * 0.0).reshape(g_crps.shape)
        return CAGradResult(
            d_cagrad_fp64=_guard_autograd_fp32(z64),
            d_cagrad_fp32=_guard_autograd_fp32(z64.to(dtype=torch.float32)),
            w_crps=0.5,
            w_dfl=0.5,
            c_radius=c_f,
            anchor_mode=anchor_mode,
            primal_obj=0.0,
            dual_obj=0.0,
            duality_gap=0.0,
            trust_ball_residual=0.0,
            inner_crps=0.0,
            inner_dfl=0.0,
            inner_anchor=0.0,
            anchor_norm_sq=0.0,
            cosine_tasks=1.0,
            norm_crps=0.0,
            norm_dfl=0.0,
            norm_ratio_dfl_over_crps=0.0,
            conflict_bound_satisfied=True,
        )

    u1: Tensor | None = None
    u2: Tensor | None = None
    n1 = 0.0
    n2 = 0.0
    if m1 > 0.0:
        v1 = g1_orig / m1
        n1 = float(torch.linalg.vector_norm(v1.detach()).item())
        u1 = v1 / n1
    if m2 > 0.0:
        v2 = g2_orig / m2
        n2 = float(torch.linalg.vector_norm(v2.detach()).item())
        u2 = v2 / n2

    # Construct orthonormal 2D basis (e1, e2) with one Gram-Schmidt re-orthogonalization pass
    # so near-collinear directions retain full 53-bit perpendicular accuracy.
    e1: Tensor
    e2: Tensor | None = None
    rho_f = 1.0
    s_perp_f = 0.0
    if u1 is not None and u2 is not None:
        e1 = u1
        rho_raw = float(torch.dot(u1.detach(), u2.detach()).item())
        rho_f = max(-1.0, min(1.0, rho_raw))
        u2_perp = u2 - rho_f * u1
        d_rho = float(torch.dot(u2_perp.detach(), u1.detach()).item())
        u2_perp = u2_perp - d_rho * u1
        rho_f = max(-1.0, min(1.0, rho_f + d_rho))
        s_perp_f = float(torch.linalg.vector_norm(u2_perp.detach()).item())
        if s_perp_f > 0.0:
            e2 = u2_perp / s_perp_f
    elif u1 is not None:
        e1 = u1
    else:
        if u2 is None:
            raise RuntimeError("Internal invariant violation: u2 is None in CAGrad basis")
        e1 = u2

    # Size isolated Decimal precision adaptively from exponent span inside a FRESH Context
    # (never inheriting hostile caller Decimal traps, rounding modes, or narrow Emax/Emin!).
    exp_span = 0
    if m1 > 0.0 and m2 > 0.0:
        with localcontext(Context(prec=64)):
            e1_adj = (Decimal.from_float(m1) * Decimal.from_float(n1)).adjusted()
            e2_adj = (Decimal.from_float(m2) * Decimal.from_float(n2)).adjusted()
        exp_span = abs(e2_adj - e1_adj)
    dec_prec = max(_CAGRAD_DECIMAL_PREC, 2 * exp_span + 80)

    # Solve exact 2D analytical closed-form dual in isolated adaptive-precision Decimal
    with localcontext(Context(prec=dec_prec)):
        zero = Decimal(0)
        one = Decimal(1)
        half = Decimal("0.5")
        r1 = Decimal.from_float(m1) * Decimal.from_float(n1) if m1 > 0.0 else zero
        r2 = Decimal.from_float(m2) * Decimal.from_float(n2) if m2 > 0.0 else zero
        c_dec = Decimal.from_float(c_f)

        if m1 > 0.0 and m2 > 0.0:
            rho_d = Decimal.from_float(rho_f)
            sp_d = Decimal.from_float(s_perp_f)
            hypot_rs = (rho_d * rho_d + sp_d * sp_d).sqrt()
            if hypot_rs > zero:
                rho_d /= hypot_rs
                sp_d /= hypot_rs
            else:
                rho_d = one
                sp_d = zero
            g1x, g1y = r1, zero
            g2x, g2y = r2 * rho_d, r2 * sp_d
            cos_tasks = max(-1.0, min(1.0, float(rho_d)))
        elif m1 > 0.0:
            g1x, g1y = r1, zero
            g2x, g2y = zero, zero
            cos_tasks = 1.0
        else:
            g1x, g1y = zero, zero
            g2x, g2y = r2, zero
            cos_tasks = 1.0

        if anchor_mode == "crps_anchored":
            g0x, g0y = g1x, g1y
        else:
            g0x, g0y = half * (g1x + g2x), half * (g1y + g2y)

        r0_sq = g0x * g0x + g0y * g0y
        r0 = r0_sq.sqrt()
        phi = c_dec * r0

        ux = g1x - g2x
        uy = g1y - g2y
        a_dec = ux * ux + uy * uy
        b_g1 = ux * g1x + uy * g1y  # <u, g1>
        b_g2 = ux * g2x + uy * g2y  # <u, g2>; identity b_g1 - b_g2 == a_dec
        g1_dot_g0 = g1x * g0x + g1y * g0y
        g2_dot_g0 = g2x * g0x + g2y * g0y
        l1_dec = ux * g0x + uy * g0y
        det_dec = g1x * g2y - g1y * g2x
        delta_dec = det_dec * det_dec

        # Store candidates as exact cancellation-free (w, 1 - w) pairs so extreme mixed
        # scales (e.g. 1e-50 vs 1e+50 -> 1 - w* = 7.67e-200) never lose precision to `1 - w`!
        # By strict convexity of f(w) whenever phi > 0 and delta > 0, if the unique interior
        # stationary point w_int lies strictly in (0, 1), it is the UNIQUE global minimizer
        # (even when f(w_int) and f(endpoint) tie within 120 decimal digits!).
        interior_unique: tuple[Decimal, Decimal] | None = None
        candidates: list[tuple[Decimal, Decimal]] = [(zero, one), (one, zero)]
        if a_dec > zero:
            w_min = -b_g2 / a_dec
            omw_min = b_g1 / a_dec
            if w_min > zero and omw_min > zero:
                candidates.append((w_min, omw_min))
            if phi > zero and delta_dec > zero:
                # Overflow/cancellation-safe denom_sq = phi^2 * a - l1^2
                denom_sq = (phi * phi) * a_dec - (l1_dec * l1_dec)
                if denom_sq > zero:
                    t_star = -l1_dec * (delta_dec / denom_sq).sqrt()
                    # w_int = (t_star - b_g2) / a, omw_int = (b_g1 - t_star) / a,
                    # rationalizing whenever the two terms share a sign!
                    if t_star < zero and b_g2 < zero:
                        num_w = a_dec * (
                            (phi * phi) * (b_g2 * b_g2) - (l1_dec * l1_dec) * (r2 * r2)
                        )
                        w_int = num_w / (denom_sq * a_dec * (-b_g2 - t_star))
                    else:
                        w_int = (t_star - b_g2) / a_dec
                    if b_g1 > zero and t_star > zero:
                        num_omw = a_dec * (
                            (phi * phi) * (b_g1 * b_g1) - (l1_dec * l1_dec) * (r1 * r1)
                        )
                        omw_int = num_omw / (denom_sq * a_dec * (b_g1 + t_star))
                    else:
                        omw_int = (b_g1 - t_star) / a_dec
                    if w_int > zero and omw_int > zero:
                        interior_unique = (w_int, omw_int)
                        candidates.insert(0, interior_unique)

        best_w = half
        best_omw = half
        best_f: Decimal | None = None
        best_gwx = zero
        best_gwy = zero
        best_gw_norm = zero
        for w_c, omw_c in candidates:
            gwx = w_c * g1x + omw_c * g2x
            gwy = w_c * g1y + omw_c * g2y
            gwn = (gwx * gwx + gwy * gwy).sqrt()
            f_c = (w_c * g1_dot_g0 + omw_c * g2_dot_g0) + phi * gwn
            if best_f is None or f_c < best_f:
                best_f = f_c
                best_w = w_c
                best_omw = omw_c
                best_gwx = gwx
                best_gwy = gwy
                best_gw_norm = gwn
        if best_f is None:
            raise RuntimeError("Internal invariant violation: best_f is None in CAGrad solver")

        if phi == zero:
            dx_dec, dy_dec = g0x, g0y
        elif best_gw_norm == zero:
            # Interior collinear opposing crossing (|l1| <= phi * ||u||) vs single-zero task
            # (e.g. g2 == 0 -> w* = 0, where d* = g0 stays inside the trust ball with primal=0).
            if a_dec > zero and abs(l1_dec) <= phi * a_dec.sqrt():
                step_col = l1_dec / a_dec
                dx_dec = g0x - step_col * ux
                dy_dec = g0y - step_col * uy
            else:
                dx_dec, dy_dec = g0x, g0y
        else:
            scale_step = phi / best_gw_norm
            dx_dec = g0x + scale_step * best_gwx
            dy_dec = g0y + scale_step * best_gwy

        inner_1_dec = dx_dec * g1x + dy_dec * g1y
        inner_2_dec = dx_dec * g2x + dy_dec * g2y
        inner_0_dec = dx_dec * g0x + dy_dec * g0y
        primal_dec = inner_1_dec if inner_1_dec <= inner_2_dec else inner_2_dec
        dual_dec = best_f
        gap_dec = abs(dual_dec - primal_dec)
        ddx = dx_dec - g0x
        ddy = dy_dec - g0y
        step_norm_dec = (ddx * ddx + ddy * ddy).sqrt()
        ball_res_dec = step_norm_dec - phi if step_norm_dec > phi else zero

        base_1_dec = g1_dot_g0
        base_2_dec = g2_dot_g0
        base_min_dec = base_1_dec if base_1_dec <= base_2_dec else base_2_dec

        # Pure RELATIVE tolerances (zero unscaled `+ 1.0` or `||g1||*||g2||` masking!)
        rel_tol = Decimal("1e-12")
        tol_anchor = rel_tol * r0_sq
        tol_base = rel_tol * max(abs(base_min_dec), abs(primal_dec))
        tol_gap = rel_tol * max(abs(dual_dec), abs(primal_dec))
        tol_ball = rel_tol * phi

        bound_ok_dec = (
            inner_0_dec >= (one - c_dec) * r0_sq - tol_anchor
            and primal_dec >= base_min_dec - tol_base
            and gap_dec <= tol_gap
            and ball_res_dec <= tol_ball
        )

        dx_f = float(dx_dec)
        dy_f = float(dy_dec)
        w_crps_f = float(best_w)
        w_dfl_f = float(best_omw)
        primal_f = float(primal_dec)
        dual_f = float(dual_dec)
        gap_f = float(gap_dec)
        ball_res_f = float(ball_res_dec)
        inner_1_f = float(inner_1_dec)
        inner_2_f = float(inner_2_dec)
        inner_0_f = float(inner_0_dec)
        anchor_nsq_f = float(r0_sq)
        norm_1_f = float(r1)
        norm_2_f = float(r2)
        norm_ratio_f = float(r2 / r1) if r1 > zero else (float("inf") if r2 > zero else 0.0)

    # Reconstruct differentiable FP64 direction without cross-exponent overflow/underflow
    if e2 is None:
        d_vec = dx_f * e1
        # Keep zero-weight graph edge on inactive input when requires_grad=True
        if m1 > 0.0 and m2 > 0.0:
            d_vec = d_vec + 0.0 * u2  # type: ignore[operator]
        elif m1 > 0.0 and g2_orig.requires_grad:
            d_vec = d_vec + 0.0 * g2_orig
        elif m2 > 0.0 and g1_orig.requires_grad:
            d_vec = d_vec + 0.0 * g1_orig
    else:
        d_vec = dx_f * e1 + dy_f * e2

    d_fp64 = d_vec.reshape(g_crps.shape)
    d_fp32 = d_fp64.to(dtype=torch.float32)

    d64_finite = bool(torch.isfinite(d_fp64.detach()).all().item())
    no_nan_scalars = not any(
        math.isnan(v)
        for v in (
            w_crps_f,
            w_dfl_f,
            primal_f,
            dual_f,
            gap_f,
            ball_res_f,
            inner_1_f,
            inner_2_f,
            inner_0_f,
            anchor_nsq_f,
            cos_tasks,
            norm_1_f,
            norm_2_f,
            norm_ratio_f,
        )
    )
    bound_ok = bool(bound_ok_dec and d64_finite and no_nan_scalars)

    return CAGradResult(
        d_cagrad_fp64=_guard_autograd_fp32(d_fp64),
        d_cagrad_fp32=_guard_autograd_fp32(d_fp32),
        w_crps=w_crps_f,
        w_dfl=w_dfl_f,
        c_radius=c_f,
        anchor_mode=anchor_mode,
        primal_obj=primal_f,
        dual_obj=dual_f,
        duality_gap=gap_f,
        trust_ball_residual=ball_res_f,
        inner_crps=inner_1_f,
        inner_dfl=inner_2_f,
        inner_anchor=inner_0_f,
        anchor_norm_sq=anchor_nsq_f,
        cosine_tasks=cos_tasks,
        norm_crps=norm_1_f,
        norm_dfl=norm_2_f,
        norm_ratio_dfl_over_crps=norm_ratio_f,
        conflict_bound_satisfied=bound_ok,
    )


def _smooth_conformal_quantile_fp64(
    scores: Tensor,
    *,
    alpha: float,
    tau: float = 1e-3,
) -> Tensor:
    """Smooth differentiable finite-sample conformal quantile `(1 - alpha)(1 + 1/n)` in FP64.

    Solves `mean(sigmoid((score_i - q) / tau)) == alpha_eff` via safeguarded bisection-Newton
    and attaches exact Envelope-Theorem sensitivity `dq / d(score_i) = w_i` (softmax weights
    summing to `1.0`) so `ConfTr` gradients flow smoothly into calibration quantiles!
    """
    s_flat = scores.reshape(-1).to(dtype=torch.float64)
    n_cal = int(s_flat.numel())
    if n_cal < 1:
        raise ValueError("Calibration split B_cal_in must contain at least 1 active sample")
    # Finite-sample conformal quantile level: p_tail = max(1/(n+1), alpha - (1 - alpha)/n)
    # Equivalent to target CDF level q_level = min(1 - 1e-6, (1 - alpha) * (n + 1) / n).
    q_level = min(1.0 - 1e-6, (1.0 - alpha) * float(n_cal + 1) / float(n_cal))
    p_tail = max(1e-6, 1.0 - q_level)

    with torch.no_grad():
        s_det = s_flat.detach()
        s_sorted, _ = torch.sort(s_det)
        logit_p = math.log(p_tail / (1.0 - p_tail))
        # Exact overflow-free evaluation of g(q) = mean(sigmoid((s - q) / tau))
        scale_t = max(float(tau), float(s_sorted.abs().amax().item()), 1.0)
        u_sorted = s_sorted / scale_t
        tau_u = float(tau) / scale_t
        pad_u = tau_u * (abs(logit_p) + math.log(float(n_cal)) + 50.0)

        def _g_u(q_u: float) -> float:
            if tau_u == 0.0:
                gt = float((u_sorted > q_u).to(dtype=torch.float64).mean().item())
                eq = float((u_sorted == q_u).to(dtype=torch.float64).mean().item())
                return gt + 0.5 * eq
            z_v = ((u_sorted - q_u) / tau_u).clamp(min=-700.0, max=700.0)
            return float(torch.sigmoid(z_v).mean().item())

        u0 = float(u_sorted[0].item())
        un = float(u_sorted[-1].item())
        g0 = _g_u(u0)
        gn = _g_u(un)
        if g0 <= p_tail:
            lo_u = u0 - pad_u
            hi_u = u0
        elif gn >= p_tail:
            lo_u = un
            hi_u = un + pad_u
        else:
            # Binary search adjacent order statistics [u_sorted[i_lo], u_sorted[i_hi]]
            i_lo = 0
            i_hi = n_cal - 1
            while i_hi - i_lo > 1:
                i_mid = (i_lo + i_hi) // 2
                if _g_u(float(u_sorted[i_mid].item())) > p_tail:
                    i_lo = i_mid
                else:
                    i_hi = i_mid
            lo_u = float(u_sorted[i_lo].item())
            hi_u = float(u_sorted[i_hi].item())
            # Narrow huge inter-order-statistic gaps (e.g. [-1e307, 0.0] or tau=1e-300) using
            # the exact open-interval survival fraction p_gap = (n_cal - 1 - i_lo) / n_cal so
            # ULP collapse (pad_u < 0.5 * ulp(edge)) NEVER misclassifies a root as a plateau!
            if hi_u - lo_u > 2.0 * pad_u:
                p_gap = float(n_cal - 1 - i_lo) / float(n_cal)
                if p_gap < p_tail:
                    hi_u = lo_u + pad_u
                elif p_gap > p_tail:
                    lo_u = hi_u - pad_u
                else:
                    # Exact saturated plateau between s_(i_lo) and s_(i_hi)
                    mid_p = 0.5 * lo_u + 0.5 * hi_u
                    lo_u = mid_p
                    hi_u = mid_p

        for _ in range(110):
            mid_u = 0.5 * lo_u + 0.5 * hi_u
            if mid_u == lo_u or mid_u == hi_u:
                break
            if _g_u(mid_u) > p_tail:
                lo_u = mid_u
            else:
                hi_u = mid_u
        q_u_star = 0.5 * lo_u + 0.5 * hi_u
        q_star_val = q_u_star * scale_t
        if not math.isfinite(q_star_val):
            raise ValueError(
                f"Smooth conformal quantile overflowed IEEE FP64 (tau={tau!r}, p_tail={p_tail!r})."
            )
        q_star = torch.tensor(q_star_val, dtype=torch.float64, device=s_det.device)
        u_raw = s_det / scale_t
        if tau_u > 0.0:
            z_star = ((u_raw - q_u_star) / tau_u).clamp(min=-700.0, max=700.0)
            sig_star = torch.sigmoid(z_star)
            w_imp = sig_star * (1.0 - sig_star)
            w_sum = float(w_imp.sum().item())
        else:
            w_imp = torch.zeros_like(s_det)
            w_sum = 0.0
        if w_sum > 1e-30:
            w_imp = w_imp / w_sum
        else:
            dist = torch.abs(u_raw - q_u_star)
            is_near = (dist == dist.amin()).to(dtype=torch.float64)
            w_imp = is_near / is_near.sum()

    # First-order exact implicit surrogate: value == q_star, grad w.r.t. s_flat == w_imp!
    return q_star + ((s_flat - s_flat.detach()) * w_imp).sum()


def compute_causal_conftr_winkler_loss_fp64(
    quantiles_log: Tensor,
    target_log: Tensor,
    train_timestamps_ns: Any,
    *,
    label_matured_ts_ns: Any | None = None,
    stage5_cal_timestamps_ns: Any | None = None,
    stage5_cal_start_ts_ns: int | None = None,
    require_stage5_dcal_check: bool = True,
    mask_surv: Tensor | None = None,
    alpha: float = 0.10,
    cal_fraction: float = 0.40,
    embargo_steps: int = 1,
    tau: float = 1e-3,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
) -> dict[str, Tensor | float | bool]:
    """Strictly causal split-conformal ConfTr/CRC differentiable Winkler + tail pinball loss.

    Enforces:
    1. Mode A seal (`< 2024-01-01T00:00:00Z` -> `SealViolationError`).
    2. Mandatory `Stage-5 D_cal` witness (`require_stage5_dcal_check=True` by default) and
       explicit label-horizon disjointness: `max(label_matured_ts_ns) < min(Stage-5 D_cal)`
       (when `label_matured_ts_ns` is supplied) as well as `max(train_timestamps_ns) < min(D_cal)`.
    3. Chronological prefix calibration `B_cal_in -> [embargo >= embargo_steps] -> B_pred_in`
       inside `D_tr_pred` ONLY, plus strict internal maturity embargo
       `max(label_matured_ts_ns[:t_split]) < train_timestamps_ns[t_pred_start]`.
    4. Optional survival mask `mask_surv` excluding ruin outcomes `(1 + y) <= eps_ruin`.
    """
    assert_strict_ieee_fp32_runtime(quantiles_log, target_log, require_float=True)
    if not isinstance(quantiles_log, Tensor) or not isinstance(target_log, Tensor):
        raise TypeError("quantiles_log and target_log must both be torch.Tensor")
    req_dcal = _require_strict_bool(require_stage5_dcal_check, "require_stage5_dcal_check")
    alpha_f = _require_finite_float(
        alpha, "alpha", min_value=0.0, max_value=0.5, strict_min=True, strict_max=True
    )
    cal_frac_f = _require_finite_float(cal_fraction, "cal_fraction", min_value=0.1, max_value=0.8)
    emb_steps = _require_strict_int(embargo_steps, "embargo_steps", min_value=1)
    tau_f = _require_finite_float(tau, "tau", min_value=0.0, strict_min=True)

    if quantiles_log.ndim != 3 or int(quantiles_log.shape[-1]) != len(CANONICAL_QUANTILE_LEVELS):
        raise ValueError(
            f"quantiles_log must have shape (T, N, 19), got {tuple(quantiles_log.shape)}"
        )
    t_len, n_assets, _ = quantiles_log.shape
    if tuple(target_log.shape) != (t_len, n_assets):
        raise ValueError(f"target_log shape {tuple(target_log.shape)} != ({t_len}, {n_assets})")

    if mask_surv is not None:
        if not isinstance(mask_surv, Tensor) or mask_surv.dtype != torch.bool:
            raise TypeError("mask_surv must be a torch.bool Tensor")
        if tuple(mask_surv.shape) != (t_len, n_assets):
            raise ValueError(f"mask_surv shape {tuple(mask_surv.shape)} != ({t_len}, {n_assets})")

    tr_ts = _validate_timestamps_i64(
        train_timestamps_ns,
        name="train_timestamps_ns",
        data_mode=data_mode,
        require_monotonic=True,
        require_strictly_increasing=True,
    )
    if tr_ts.ndim != 1 or int(tr_ts.shape[0]) != t_len:
        raise ValueError(f"train_timestamps_ns must have shape ({t_len},), got {tr_ts.shape}")

    mat_ts: np.ndarray | None = None
    if label_matured_ts_ns is not None:
        _, mat_ts = _validate_matured_oof_gate(
            tr_ts,
            label_matured_ts_ns,
            data_mode=data_mode,
            name_prefix="conftr",
        )
    eff_tr_max = int(mat_ts.max()) if mat_ts is not None else int(tr_ts.max())

    dcal_checked = (stage5_cal_timestamps_ns is not None) or (stage5_cal_start_ts_ns is not None)
    if req_dcal and not dcal_checked:
        raise ValueError(
            "CONFTR_STAGE5_DCAL_WITNESS_REQUIRED: Stage-5 D_cal disjointness requires "
            "stage5_cal_timestamps_ns or stage5_cal_start_ts_ns (fail-closed)."
        )

    # Explicit Stage-5 D_cal disjointness verification including full label-horizon maturity!
    if stage5_cal_timestamps_ns is not None:
        cal_ts = _validate_timestamps_i64(
            stage5_cal_timestamps_ns,
            name="stage5_cal_timestamps_ns",
            data_mode=data_mode,
            require_monotonic=False,
        )
        overlap = np.intersect1d(tr_ts, cal_ts)
        if overlap.size > 0:
            raise ValueError(
                f"CONFTR_STAGE5_DCAL_OVERLAP_VIOLATION: {int(overlap.size)} timestamp(s) "
                f"overlap between D_tr_pred and Stage-5 D_cal (first={int(overlap[0])})."
            )
        if eff_tr_max >= int(cal_ts.min()):
            raise ValueError(
                f"CONFTR_STAGE5_DCAL_OVERLAP_VIOLATION: max(D_tr_pred label horizon)="
                f"{eff_tr_max} >= min(Stage-5 D_cal)={int(cal_ts.min())}; D_tr_pred decisions "
                "and matured label horizons must strictly precede Stage-5 D_cal."
            )
    if stage5_cal_start_ts_ns is not None:
        cal_start = _require_i64_timestamp_scalar(
            stage5_cal_start_ts_ns, "stage5_cal_start_ts_ns", data_mode=data_mode
        )
        if eff_tr_max >= cal_start:
            raise ValueError(
                f"CONFTR_STAGE5_DCAL_OVERLAP_VIOLATION: max(D_tr_pred label horizon)="
                f"{eff_tr_max} >= stage5_cal_start_ts_ns={cal_start}."
            )

    t_split = max(1, int(math.floor(float(t_len) * cal_frac_f)))
    t_pred_start = t_split + emb_steps
    if t_pred_start >= t_len:
        raise ValueError(
            f"Insufficient temporal length T={t_len} for causal ConfTr split "
            f"(t_split={t_split}, embargo_steps={emb_steps})."
        )
    if mat_ts is not None and int(mat_ts[:t_split].max()) >= int(tr_ts[t_pred_start]):
        raise ValueError(
            f"CONFTR_INTERNAL_EMBARGO_LEAKAGE: max(label_matured_ts_ns[:{t_split}])="
            f"{int(mat_ts[:t_split].max())} >= train_timestamps_ns[{t_pred_start}]="
            f"{int(tr_ts[t_pred_start])}; increase embargo_steps to cover full label horizon."
        )

    q64 = quantiles_log.to(dtype=torch.float64)
    y64 = target_log.to(device=q64.device, dtype=torch.float64)
    m_surv = (
        torch.ones((t_len, n_assets), dtype=torch.bool, device=q64.device)
        if mask_surv is None
        else mask_surv.to(device=q64.device)
    )

    # Select equal-tailed [alpha/2, 1 - alpha/2] quantiles (for alpha=0.10 -> q_05, q_95)
    taus = CANONICAL_QUANTILE_LEVELS
    lo_idx = min(range(len(taus)), key=lambda i: abs(taus[i] - 0.5 * alpha_f))
    hi_idx = min(range(len(taus)), key=lambda i: abs(taus[i] - (1.0 - 0.5 * alpha_f)))

    # 1. Strictly causal prefix B_cal_in = [0 : t_split] (surviving observations only)
    q_lo_cal = q64[:t_split, :, lo_idx]
    q_hi_cal = q64[:t_split, :, hi_idx]
    y_cal = y64[:t_split, :]
    m_cal = m_surv[:t_split, :]
    nonconf_cal = torch.maximum(q_lo_cal - y_cal, y_cal - q_hi_cal)
    nonconf_cal_active = nonconf_cal[m_cal]
    lambda_hat = _smooth_conformal_quantile_fp64(nonconf_cal_active, alpha=alpha_f, tau=tau_f)

    # 2. Embargoed future-causal target chunk B_pred_in = [t_split + embargo : T]
    q_lo_pred = q64[t_pred_start:, :, lo_idx] - lambda_hat
    q_hi_pred = q64[t_pred_start:, :, hi_idx] + lambda_hat
    y_pred = y64[t_pred_start:, :]
    m_pred = m_surv[t_pred_start:, :]
    m_pred_f = m_pred.to(dtype=torch.float64)
    pred_count = float(m_pred_f.sum().item())

    # Strictly proper differentiable Winkler score (width + (2/alpha) * miscoverage exceedance)
    # Branch on tau_f >= 1.0 so BOTH tau=1e-300 AND tau=1e307 avoid spurious inf/NaN!
    width = torch.clamp(q_hi_pred - q_lo_pred, min=0.0)
    if tau_f >= 1.0:
        z_lo = (q_lo_pred / tau_f) - (y_pred / tau_f)
        z_hi = (y_pred / tau_f) - (q_hi_pred / tau_f)
        sp_lo = tau_f * (torch.clamp(z_lo, min=0.0) + torch.log1p(torch.exp(-torch.abs(z_lo))))
        sp_hi = tau_f * (torch.clamp(z_hi, min=0.0) + torch.log1p(torch.exp(-torch.abs(z_hi))))
    else:
        diff_lo = q_lo_pred - y_pred
        diff_hi = y_pred - q_hi_pred
        sp_lo = torch.clamp(diff_lo, min=0.0) + tau_f * torch.log1p(
            torch.exp(-(diff_lo.abs() / tau_f))
        )
        sp_hi = torch.clamp(diff_hi, min=0.0) + tau_f * torch.log1p(
            torch.exp(-(diff_hi.abs() / tau_f))
        )
    winkler_elem = width + (2.0 / alpha_f) * (sp_lo + sp_hi)
    if not bool(torch.isfinite(winkler_elem.detach()).all().item()):
        raise ValueError(
            f"ConfTr Winkler loss overflowed IEEE FP64 (tau={tau_f!r}, alpha={alpha_f!r})."
        )

    # Tail pinball reinforcement on extreme tail slots {0.01, 0.025, 0.05, 0.95, 0.975, 0.99}
    tail_indices = (0, 1, 2, 16, 17, 18)
    tail_taus = torch.tensor(
        [taus[i] for i in tail_indices], dtype=torch.float64, device=q64.device
    )
    q_tail_pred = q64[t_pred_start:, :, tail_indices]
    diff_tail = y_pred.unsqueeze(-1) - q_tail_pred
    tail_pin_elem = torch.maximum(tail_taus * diff_tail, (tail_taus - 1.0) * diff_tail).mean(dim=-1)
    if not bool(torch.isfinite(tail_pin_elem.detach()).all().item()):
        raise ValueError("ConfTr tail pinball loss overflowed IEEE FP64.")

    if pred_count == 0.0:
        winkler = (winkler_elem * 0.0).sum()
        tail_pinball = (tail_pin_elem * 0.0).sum()
        mean_width_f = 0.0
        cov_f = 1.0
    else:
        # Divide weights by pred_count BEFORE summing so valid O(1e307) elements never overflow!
        w_norm = m_pred_f / pred_count
        winkler = (winkler_elem * w_norm).sum()
        tail_pinball = (tail_pin_elem * w_norm).sum()
        mean_width_f = float((width * w_norm).sum().detach().item())
        cov_elem = ((y_pred >= q_lo_pred) & (y_pred <= q_hi_pred)).to(dtype=torch.float64)
        cov_f = float((cov_elem * w_norm).sum().detach().item())

    total_conftr = winkler + 0.25 * tail_pinball
    if not (
        math.isfinite(float(winkler.detach().item()))
        and math.isfinite(float(tail_pinball.detach().item()))
        and math.isfinite(float(total_conftr.detach().item()))
    ):
        raise ValueError("ConfTr total loss overflowed IEEE FP64.")
    return {
        "conftr_loss": _guard_autograd_fp32(total_conftr),
        "winkler_loss": _guard_autograd_fp32(winkler),
        "tail_pinball_loss": _guard_autograd_fp32(tail_pinball),
        "lambda_hat": _guard_autograd_fp32(lambda_hat),
        "mean_interval_width": mean_width_f,
        "empirical_coverage": cov_f,
        "t_split": int(t_split),
        "t_pred_start": int(t_pred_start),
        "stage5_dcal_disjoint_verified": bool(dcal_checked),
    }


# ---------------------------------------------------------------------------
# Stage-3 Differentiable KKT Decision Head (Pure FP32 Params, Exact FP64 KKT)
# ---------------------------------------------------------------------------


def _project_weights_fm8_feasible_fp64(
    w_cand: Tensor,
    fm8_ids: Tensor,
    *,
    max_abs_weight: float,
    eff_gross_cap: Tensor,
    cn_t1_locked: Tensor | None = None,
    market_neutral_non_cn: bool = False,
    return_clamped_flag: bool = True,
) -> tuple[Tensor, bool]:
    """Strictly per-FM-8-partition feasible projection in FP64 with global gross-cap enforcement.

    Enforces simultaneously across all active FM-8 partitions (while quarantining canonical
    `FM-8 == -1` PAD slots to exact `0.0` with `0.000e+00` gradient bleed):
    1. Box bounds: `[-max_abs_weight, +max_abs_weight]` for US/CRYPTO; `[0, +max_abs_weight]`
       long-only for `CN_A` (`fm8 // 16 == MarketId.CN_A`).
    2. `CN_A` `T+1` sellable lock: `w_i >= locked_i` whenever total CN locked weight across active
       partitions satisfies `sum(locked_cn) <= eff_gross_cap`.
    3. Global portfolio gross cap `sum_i |w_i| <= effective_gross_cap = min(max_gross, ks_cap)`
       via deterministic signal-independent partition budget shares
       `C_p = L_p + (eff_gross_cap - L_tot) * (n_p / N_active)` (KillSwitch NEVER overridden and
       zero cross-partition signal bleed!).
    4. Exact projection idempotence: `P(P(w)) == P(w)`.
    """
    w64 = w_cand.to(dtype=torch.float64)
    orig_shape = w64.shape
    n_assets = int(orig_shape[-1])
    w_2d_raw = w64.reshape(-1, n_assets)
    n_rows = int(w_2d_raw.shape[0])

    fm8_1d = fm8_ids.reshape(-1, n_assets)[0].to(device=w64.device, dtype=torch.int64)
    if fm8_ids.ndim > 1:
        fm8_2d = torch.broadcast_to(
            fm8_ids.to(device=w64.device, dtype=torch.int64), orig_shape
        ).reshape(n_rows, n_assets)
    else:
        fm8_2d = fm8_1d.unsqueeze(0).expand(n_rows, n_assets)

    active_mask = fm8_2d != FM8_PAD_CODE
    zeros_2d = torch.zeros_like(w_2d_raw)
    w_2d = torch.where(active_mask, w_2d_raw, zeros_2d)

    cap_2d = torch.broadcast_to(
        eff_gross_cap.to(device=w64.device, dtype=torch.float64), orig_shape[:-1]
    ).reshape(n_rows, 1)
    if cn_t1_locked is not None:
        lock_2d_raw = torch.broadcast_to(
            cn_t1_locked.to(device=w64.device, dtype=torch.float64), orig_shape
        ).reshape(n_rows, n_assets)
        lock_2d_act = torch.where(active_mask, lock_2d_raw, zeros_2d)
        deferred_lock = _DEFERRED_SYNC_CTX.get()
        neg_lock = (lock_2d_act < 0.0).any()
        if deferred_lock is not None:
            deferred_lock.err_flag.bitwise_or_(
                neg_lock.to(device=deferred_lock.device, dtype=torch.int32)
            )
        elif bool(neg_lock.item()):
            raise ValueError("cn_t1_locked_weights must be non-negative (>= 0.0)")
        lock_2d = torch.where(
            active_mask, torch.clamp(lock_2d_act, min=0.0, max=max_abs_weight), zeros_2d
        )
    else:
        lock_2d_act = zeros_2d
        lock_2d = zeros_2d

    # Global CN_A T+1 lock sum & deterministic signal-independent partition budget shares.
    # Guarantees sum_{p in active} cap_p == cap_2d (0 cross-partition signal bleed!) while
    # prioritizing CN_A T+1 locked positions whenever total_cn_lock <= cap_2d.
    n_act = active_mask.to(dtype=torch.float64).sum(dim=-1, keepdim=True).clamp(min=1.0)
    is_cn_all = active_mask & ((fm8_2d // FM8_INSTRUMENT_STRIDE) == int(MarketId.CN_A))
    lock_cn_2d = torch.where(is_cn_all, lock_2d, zeros_2d)
    total_cn_lock = lock_cn_2d.sum(dim=-1, keepdim=True)
    global_lock_over_cap = total_cn_lock > cap_2d
    rem_cap = torch.clamp(cap_2d - total_cn_lock, min=0.0)

    deferred_ctx = _DEFERRED_SYNC_CTX.get()
    if (
        deferred_ctx is not None
        and deferred_ctx.unique_fm8_pids is not None
        and deferred_ctx.fm8_tensor_id is not None
        and id(fm8_ids) == deferred_ctx.fm8_tensor_id
    ):
        unique_pids: list[int] | tuple[int, ...] = deferred_ctx.unique_fm8_pids
    else:
        unique_pids = torch.unique(fm8_2d).tolist()
    # Keep autograd graph connected even on all-PAD (N_active == 0) panels with exact 0.0 grad!
    out_2d = (w_2d * 0.0) + (cap_2d * 0.0)
    if not return_clamped_flag or cn_t1_locked is None:
        t1_clamped_by_ks = False
    else:
        t1_clamped_by_ks = bool(
            (global_lock_over_cap.any() | ((lock_2d_act > max_abs_weight) & is_cn_all).any()).item()
        )

    for pid_raw in unique_pids:
        pid = int(pid_raw)
        if pid == FM8_PAD_CODE:
            continue
        is_cn = (pid // FM8_INSTRUMENT_STRIDE) == int(MarketId.CN_A)
        p_mask = fm8_2d == pid
        w_p = torch.where(p_mask, w_2d, zeros_2d)
        n_p = p_mask.to(dtype=torch.float64).sum(dim=-1, keepdim=True)
        lock_p = torch.where(p_mask, lock_cn_2d, zeros_2d).sum(dim=-1, keepdim=True)

        cap_p_normal = lock_p + rem_cap * (n_p / n_act)
        cap_p_ks = cap_2d * (lock_p / total_cn_lock.clamp(min=1e-18))
        cap_p = torch.where(global_lock_over_cap, cap_p_ks, cap_p_normal)

        if is_cn:
            lo_p = torch.where(p_mask, lock_2d, zeros_2d)
            hi_p = torch.where(p_mask, torch.full_like(w_2d, max_abs_weight), zeros_2d)
            w_box = torch.clamp(w_p, min=lo_p, max=hi_p)
            gross_p = w_box.sum(dim=-1, keepdim=True)

            over_gross = gross_p > cap_p

            # Case 1: total_cn_lock <= cap_2d & gross_p > cap_p -> keep locked intact, scale excess
            excess = torch.clamp(w_box - lo_p, min=0.0)
            excess_sum = excess.sum(dim=-1, keepdim=True).clamp(min=1e-18)
            avail_budget = torch.clamp(cap_p - lock_p, min=0.0)
            w_scaled_excess = lo_p + excess * (avail_budget / excess_sum)

            # Case 2: KillSwitch cap < total_cn_lock -> KillSwitch takes absolute precedence!
            w_scaled_ks = lo_p * (cap_2d / total_cn_lock.clamp(min=1e-18))

            w_proj = torch.where(
                global_lock_over_cap,
                w_scaled_ks,
                torch.where(over_gross, w_scaled_excess, w_box),
            )
            w_proj = torch.where(p_mask, w_proj, zeros_2d)
        else:
            lo_p = torch.where(p_mask, torch.full_like(w_2d, -max_abs_weight), zeros_2d)
            hi_p = torch.where(p_mask, torch.full_like(w_2d, max_abs_weight), zeros_2d)
            if market_neutral_non_cn:
                # Exact FP64 KKT box + neutrality projection via frozen Tier-B primitive!
                # Lock non-partition assets to 0.0 so zero cross-market bleed occurs!
                w_kkt = project_box_neutral_exact_fp64(
                    w_p,
                    lo_p,
                    hi_p,
                    torch.zeros((n_rows, 1), dtype=torch.float64, device=w64.device),
                    locked_mask=~p_mask,
                    locked_values=zeros_2d,
                    n_bisect=32 if deferred_ctx is not None else 80,
                    check_finite=False if deferred_ctx is not None else None,
                    out_err_flag=deferred_ctx.err_flag if deferred_ctx is not None else None,
                )
            else:
                w_kkt = torch.clamp(w_p, min=lo_p, max=hi_p)
            gross_p = torch.where(p_mask, torch.abs(w_kkt), zeros_2d).sum(dim=-1, keepdim=True)
            over_gross = gross_p > cap_p
            scale_g = torch.where(
                over_gross, cap_p / gross_p.clamp(min=1e-18), torch.ones_like(gross_p)
            )
            w_proj = torch.where(p_mask, w_kkt * scale_g, zeros_2d)

        out_2d = out_2d + w_proj

    return out_2d.reshape(orig_shape), t1_clamped_by_ks


class DifferentiableKKTDecisionHead(nn.Module):
    """Stage-3 Differentiable Smooth Proximal-KKT Decision Head (Pure FP32 Params, FP64 KKT).

    Maps 20-atom belief forecasts into FM-8-isolated, KillSwitch-bounded, CN_A-compliant
    portfolio weights via exact FP64 KKT projection and computes differentiable net-of-cost
    + smooth CVaR decision-focused loss.
    """

    def __init__(
        self,
        *,
        max_abs_weight: float = 0.25,
        gross_cap: float = 1.0,
        turnover_cost_bps: float = 10.0,
        impact_coeff: float = 0.02,
        cvar_weight: float = 0.5,
        cvar_p_tail: float = 0.10,
        market_neutral_non_cn: bool = True,
        soft_box_ste_weight: float = 0.0,
    ) -> None:
        super().__init__()
        assert_strict_ieee_fp32_runtime()
        self.max_abs_weight = _require_finite_float(
            max_abs_weight, "max_abs_weight", min_value=0.0, strict_min=True
        )
        self.gross_cap = _require_finite_float(
            gross_cap, "gross_cap", min_value=0.0, strict_min=True
        )
        self.turnover_cost_rate = (
            _require_finite_float(turnover_cost_bps, "turnover_cost_bps", min_value=0.0) * 1e-4
        )
        self.impact_coeff = _require_finite_float(impact_coeff, "impact_coeff", min_value=0.0)
        self.cvar_weight = _require_finite_float(cvar_weight, "cvar_weight", min_value=0.0)
        self.cvar_p_tail = _require_finite_float(
            cvar_p_tail,
            "cvar_p_tail",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
        )
        self.market_neutral_non_cn = _require_strict_bool(
            market_neutral_non_cn, "market_neutral_non_cn"
        )
        # FIX-06: opt-in per-FM-8-partition soft-box STE backward surrogate (0.0 => 0.000e+00)
        self.soft_box_ste_weight = _require_finite_float(
            soft_box_ste_weight, "soft_box_ste_weight", min_value=0.0, max_value=1.0
        )

        # Low-dimensional Stage-3 DFL decision parameters (strictly IEEE FP32!)
        self.log_alpha_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.log_tail_aversion = nn.Parameter(torch.full((), -0.5, dtype=torch.float32))
        self.log_inertia = nn.Parameter(torch.full((), -1.5, dtype=torch.float32))

    def forward(
        self,
        expected_return: Tensor,
        left_tail_q05: Tensor,
        p_ruin: Tensor,
        fm8_partition_ids: Tensor,
        *,
        w_prev: Tensor | None = None,
        killswitch_gross_cap: float | Tensor | None = None,
        killswitch_decision: KillSwitchDecision | None = None,
        cn_t1_locked_weights: Tensor | None = None,
    ) -> Tensor:
        """Compute feasible Stage-3 DFL target weights `(..., N)` in pure FP32."""
        assert_strict_ieee_fp32_runtime(
            expected_return,
            left_tail_q05,
            p_ruin,
            w_prev,
            cn_t1_locked_weights,
            module=self,
            device=expected_return.device if isinstance(expected_return, Tensor) else None,
            require_float=True,
            require_finite=False,
        )
        n_assets = int(expected_return.shape[-1])
        fm8_t = validate_fm8_partition_ids(fm8_partition_ids, expected_n=n_assets)
        active_mask = torch.broadcast_to(
            fm8_t.to(device=expected_return.device) != FM8_PAD_CODE, expected_return.shape
        )

        # Pre-mask FM-8 == -1 PAD slots before finiteness check & arithmetic (0.000e+00 PAD bleed)
        er_c = torch.where(active_mask, expected_return, torch.zeros_like(expected_return))
        q05_c = torch.where(
            active_mask,
            left_tail_q05.to(device=expected_return.device),
            torch.zeros_like(expected_return, dtype=left_tail_q05.dtype),
        )
        pr_c = torch.where(
            active_mask,
            p_ruin.to(device=expected_return.device),
            torch.zeros_like(expected_return, dtype=p_ruin.dtype),
        )
        prev_c = (
            None
            if w_prev is None
            else torch.where(
                active_mask,
                w_prev.to(device=expected_return.device),
                torch.zeros_like(expected_return, dtype=w_prev.dtype),
            )
        )
        lock_c = (
            None
            if cn_t1_locked_weights is None
            else torch.where(
                active_mask,
                torch.broadcast_to(
                    cn_t1_locked_weights.to(device=expected_return.device), expected_return.shape
                ),
                torch.zeros_like(expected_return, dtype=cn_t1_locked_weights.dtype),
            )
        )
        assert_strict_ieee_fp32_runtime(
            er_c,
            q05_c,
            pr_c,
            prev_c,
            lock_c,
            module=self,
            device=expected_return.device,
            require_float=True,
            require_finite=True,
        )

        mu64 = er_c.to(dtype=torch.float64)
        q05_64 = q05_c.to(device=mu64.device, dtype=torch.float64)
        pr64 = pr_c.to(device=mu64.device, dtype=torch.float64).clamp(0.0, 1.0)
        prev64 = (
            torch.zeros_like(mu64)
            if prev_c is None
            else prev_c.to(device=mu64.device, dtype=torch.float64)
        )

        # Risk-adjusted score with explicit tail-quantile + ruin penalty + proximal inertia
        alpha_s = torch.exp(self.log_alpha_scale.to(dtype=torch.float64).clamp(-4.0, 4.0))
        tail_av = torch.exp(self.log_tail_aversion.to(dtype=torch.float64).clamp(-4.0, 4.0))
        inertia = torch.sigmoid(self.log_inertia.to(dtype=torch.float64)) * 0.5

        downside_risk = torch.relu(-q05_64) + pr64
        risk_adj_score = alpha_s * (mu64 - tail_av * downside_risk)
        z_cand = torch.where(
            active_mask,
            (1.0 - inertia) * risk_adj_score + inertia * prev64,
            torch.zeros_like(mu64),
        )

        eff_cap = _resolve_killswitch_gross_cap(
            killswitch_gross_cap,
            killswitch_decision,
            max_gross_leverage=self.gross_cap,
            batch_shape=tuple(mu64.shape[:-1]),
            device=mu64.device,
        )
        w_proj_64, _ = _project_weights_fm8_feasible_fp64(
            z_cand,
            fm8_t,
            max_abs_weight=self.max_abs_weight,
            eff_gross_cap=eff_cap,
            cn_t1_locked=lock_c,
            market_neutral_non_cn=self.market_neutral_non_cn,
            return_clamped_flag=False,
        )
        if self.soft_box_ste_weight > 0.0 and z_cand.requires_grad:
            # FIX-06 + #2695 P2-3 + #2700 #13: Branchless zero-host-sync 128-bucket vectorized
            # soft-box STE (0 torch.unique / .tolist(), 0.000e+00 primal drift, 0.000e+00 FM-8
            # bleed, and exact 0.000e+00 grad on KillSwitch-halted or FM-8=-1 PAD slots!).
            orig_s = z_cand.shape
            n_col = int(orig_s[-1])
            z_2d = z_cand.reshape(-1, n_col)
            n_row = int(z_2d.shape[0])
            dev_z = z_2d.device
            fm8_2d = (
                torch.broadcast_to(fm8_t.to(device=dev_z, dtype=torch.int64), orig_s).reshape(
                    n_row, n_col
                )
                if fm8_t.ndim > 1
                else fm8_t.to(device=dev_z, dtype=torch.int64)
                .reshape(1, n_col)
                .expand(n_row, n_col)
            )
            act_2d = fm8_2d != FM8_PAD_CODE
            n_buckets = 128
            # Legal active FM-8 codes lie in [17, 127]; PAD (-1) is routed to bucket 0 and masked.
            b_idx = torch.where(act_2d, fm8_2d, torch.zeros_like(fm8_2d)).clamp(0, n_buckets - 1)
            scale_box = max(float(self.max_abs_weight), 1e-6)
            z_abs_det = torch.where(act_2d, z_2d.detach().abs(), torch.zeros_like(z_2d))
            z_max_b = torch.full(
                (n_row, n_buckets), scale_box, device=dev_z, dtype=torch.float64
            ).scatter_reduce_(1, b_idx, z_abs_det, reduce="amax", include_self=True)
            z_max_row = z_max_b.gather(1, b_idx)

            is_cn = act_2d & ((fm8_2d // FM8_INSTRUMENT_STRIDE) == int(MarketId.CN_A))
            u_neu = torch.where(
                act_2d, scale_box * torch.tanh(z_2d / z_max_row), torch.zeros_like(z_2d)
            )
            ones_rn = act_2d.to(dtype=torch.float64)
            cnt_b = torch.zeros((n_row, n_buckets), device=dev_z, dtype=torch.float64).scatter_add(
                1, b_idx, ones_rn
            )
            sum_b = torch.zeros((n_row, n_buckets), device=dev_z, dtype=torch.float64).scatter_add(
                1, b_idx, u_neu
            )
            cnt_row = cnt_b.gather(1, b_idx).clamp_min(1.0)
            mean_row = sum_b.gather(1, b_idx) / cnt_row
            surr_neu = torch.where(cnt_row > 1.0, u_neu - mean_row, torch.zeros_like(u_neu))
            surr_lo = 0.5 * scale_box * (1.0 + torch.tanh(z_2d / z_max_row))
            w_soft_2d = torch.where((~is_cn) & bool(self.market_neutral_non_cn), surr_neu, surr_lo)
            cap_2d = torch.broadcast_to(
                eff_cap.to(device=dev_z, dtype=torch.float64), orig_s[:-1]
            ).reshape(n_row, 1)
            w_soft_2d = torch.where((cap_2d > 0.0) & act_2d, w_soft_2d, torch.zeros_like(w_soft_2d))
            w_soft_64 = w_soft_2d.reshape(orig_s)
            alpha_ste = float(self.soft_box_ste_weight)
            w_proj_64 = w_proj_64 + alpha_ste * (w_soft_64 - w_soft_64.detach())
        return _guard_autograd_fp32(w_proj_64.to(dtype=torch.float32), self)

    def compute_dfl_loss_fp64(
        self,
        weights: Tensor,
        realized_simple_returns: Tensor,
        *,
        w_prev_init: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute smooth Charbonnier L1 + 3/2-impact + SmoothCVaR DFL loss in FP64."""
        assert_strict_ieee_fp32_runtime(
            weights,
            realized_simple_returns,
            w_prev_init,
            module=self,
            device=weights.device if isinstance(weights, Tensor) else None,
            require_float=True,
            require_finite=(fm8_partition_ids is None),
        )
        if weights.shape != realized_simple_returns.shape or weights.ndim != 2:
            raise ValueError(
                f"weights and realized_simple_returns must both have shape (T, N), "
                f"got {tuple(weights.shape)} and {tuple(realized_simple_returns.shape)}"
            )
        t_len, n_assets = weights.shape
        w_in = weights
        r_in = realized_simple_returns.to(device=weights.device)
        wp_in = None if w_prev_init is None else w_prev_init.to(device=weights.device)
        if fm8_partition_ids is not None:
            fm8_t = validate_fm8_partition_ids(fm8_partition_ids, expected_n=n_assets)
            act_m = torch.broadcast_to(
                fm8_t.to(device=weights.device) != FM8_PAD_CODE, weights.shape
            )
            w_in = torch.where(act_m, w_in, torch.zeros_like(w_in))
            r_in = torch.where(act_m, r_in, torch.zeros_like(r_in))
            if wp_in is not None:
                wp_2d = wp_in.reshape(1, n_assets)
                wp_in = torch.where(act_m[:1], wp_2d, torch.zeros_like(wp_2d))
            assert_strict_ieee_fp32_runtime(
                w_in,
                r_in,
                wp_in,
                module=self,
                device=weights.device,
                require_float=True,
                require_finite=True,
            )
        w64 = w_in.to(dtype=torch.float64)
        r64 = r_in.to(device=w64.device, dtype=torch.float64)
        w0 = (
            torch.zeros((1, n_assets), dtype=torch.float64, device=w64.device)
            if wp_in is None
            else wp_in.to(device=w64.device, dtype=torch.float64).reshape(1, n_assets)
        )
        w_shifted = torch.cat([w0, w64[:-1]], dim=0) if t_len > 1 else w0
        dw = w64 - w_shifted
        eps_sq = 1e-8
        smooth_l1 = torch.sqrt(dw * dw + eps_sq) - math.sqrt(eps_sq)
        impact_32 = torch.pow(dw * dw + eps_sq, 0.75) - (eps_sq**0.75)

        gross_ret = (w64 * r64).sum(dim=-1)
        lin_cost = self.turnover_cost_rate * smooth_l1.sum(dim=-1)
        imp_cost = self.impact_coeff * impact_32.sum(dim=-1)
        net_ret = gross_ret - lin_cost - imp_cost
        cvar_loss = smooth_cvar_fp64(
            -net_ret.unsqueeze(0), p_tail=self.cvar_p_tail, tau=1e-3
        ).squeeze(0)
        dfl_loss = -net_ret.mean() + self.cvar_weight * cvar_loss
        return {
            "dfl_loss": _guard_autograd_fp32(dfl_loss, self),
            "mean_net_return": _guard_autograd_fp32(net_ret.mean(), self),
            "smooth_cvar": _guard_autograd_fp32(cvar_loss, self),
            "mean_turnover": _guard_autograd_fp32(smooth_l1.sum(dim=-1).mean(), self),
        }


# ---------------------------------------------------------------------------
# Component 1: Stage-2B / SFT Post-Training Engine (All 3 Rival Arms)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PostTrainSFTConfig:
    """Configuration for `PostTrainSFTEngine` supporting all 3 rival SFT arms."""

    family_id: str = "F5"
    arm: SFTArm = SFTArm.FROZEN_BELIEF_CRPS_TO_DFL
    enabled: bool = True
    cagrad_c: float = 0.15
    cagrad_anchor_mode: Literal["crps_anchored", "liu2021_mean"] = "crps_anchored"
    w_crps: float = 1.0
    w_fz0: float = 0.25
    w_pinball: float = 0.05
    w_ruin_bce: float = 0.25
    w_conftr: float = 0.10
    conftr_alpha: float = 0.10
    conftr_cal_fraction: float = 0.40
    conftr_embargo_steps: int = 1
    lr_belief: float = 1e-3
    lr_dfl: float = 5e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    max_abs_weight: float = 0.25
    gross_cap: float = 1.0
    turnover_cost_bps: float = 10.0
    impact_coeff: float = 0.02
    cvar_weight: float = 0.5
    soft_box_ste_weight: float = 0.0
    data_mode: DataMode = DataMode.MODE_A_PRE2024

    def __post_init__(self) -> None:
        validate_canonical_family_id(self.family_id)
        if not isinstance(self.arm, SFTArm):
            raise TypeError(f"arm must be SFTArm, got {type(self.arm).__name__}")
        _require_strict_bool(self.enabled, "enabled")
        _require_finite_float(
            self.cagrad_c, "cagrad_c", min_value=0.0, max_value=1.0, strict_max=True
        )
        if type(self.cagrad_anchor_mode) is not str or self.cagrad_anchor_mode not in (
            "crps_anchored",
            "liu2021_mean",
        ):
            raise ValueError(f"Invalid cagrad_anchor_mode={self.cagrad_anchor_mode!r}")
        # FIX-06 anchor guard: prevent proper scoring rule collapse by enforcing w_crps >= 0.25
        _require_finite_float(self.w_crps, "w_crps", min_value=0.25)
        _require_finite_float(
            self.soft_box_ste_weight, "soft_box_ste_weight", min_value=0.0, max_value=1.0
        )
        for fname in (
            "w_fz0",
            "w_pinball",
            "w_ruin_bce",
            "w_conftr",
            "weight_decay",
            "turnover_cost_bps",
            "impact_coeff",
            "cvar_weight",
        ):
            _require_finite_float(getattr(self, fname), fname, min_value=0.0)
        _require_finite_float(
            self.conftr_alpha,
            "conftr_alpha",
            min_value=0.0,
            max_value=0.5,
            strict_min=True,
            strict_max=True,
        )
        _require_finite_float(
            self.conftr_cal_fraction, "conftr_cal_fraction", min_value=0.1, max_value=0.8
        )
        _require_strict_int(self.conftr_embargo_steps, "conftr_embargo_steps", min_value=1)
        for fname in ("lr_belief", "lr_dfl", "grad_clip_norm", "max_abs_weight", "gross_cap"):
            _require_finite_float(getattr(self, fname), fname, min_value=0.0, strict_min=True)
        _require_strict_data_mode(self.data_mode)


@dataclass(frozen=True)
class SFTArmReceipt:
    """Auditable receipt emitted by every `PostTrainSFTEngine.step(...)` call."""

    arm: SFTArm
    family_id: str
    step_index: int
    enabled: bool
    crps_mix_loss: float
    fz0_loss: float
    pinball_loss: float
    dfl_loss: float
    dfl_mean_net_return: float
    belief_grad_norm_fp64: float
    dfl_grad_norm_fp64: float
    producer_frozen_for_dfl: bool
    cagrad_result: CAGradResult | None = None
    conftr_loss: float | None = None
    conftr_lambda_hat: float | None = None
    conftr_empirical_coverage: float | None = None
    stage5_dcal_disjoint_verified: bool = False


class PostTrainSFTEngine:
    """Executable Stage-2B / SFT Post-Training Engine supporting all 3 rival arms.

    - `SFT-Arm A` (`FROZEN_BELIEF_CRPS_TO_DFL`): Updates belief trunk + `UnifiedHorizonHead`
      strictly on 20-atom `CRPS_mix + FZ0`, then detaches belief outputs (`0` DFL gradient
      into belief trunk) and updates Stage-3 `DifferentiableKKTDecisionHead`.
    - `SFT-Arm B` (`CAGRAD_CONFLICT_BOUNDED_JOINT`): Computes exact `FP64` gradients
      `(g_crps, g_dfl)` over belief parameters, solves exact analytical 2-task `CAGrad`
      (`c = 0.15`), verifies the conflict bound, and steps belief + Stage-3 DFL jointly.
    - `SFT-Arm C` (`CAUSAL_SPLIT_CONFTR_CRC_WINKLER`): Enforces strict disjointness from
      `Stage-5 D_cal`, adds strictly causal split-conformal differentiable Winkler + tail
      pinball loss on `D_tr_pred`, then steps frozen-belief Stage-3 DFL.
    """

    def __init__(
        self,
        belief_trunk: nn.Module,
        horizon_head: UnifiedHorizonHead,
        decision_head: DifferentiableKKTDecisionHead | None = None,
        config: PostTrainSFTConfig | None = None,
    ) -> None:
        self.config = PostTrainSFTConfig() if config is None else config
        assert_strict_ieee_fp32_runtime(module=belief_trunk)
        assert_strict_ieee_fp32_runtime(module=horizon_head)
        self.belief_trunk = belief_trunk
        self.horizon_head = horizon_head
        self.decision_head = (
            decision_head
            if decision_head is not None
            else DifferentiableKKTDecisionHead(
                max_abs_weight=self.config.max_abs_weight,
                gross_cap=self.config.gross_cap,
                turnover_cost_bps=self.config.turnover_cost_bps,
                impact_coeff=self.config.impact_coeff,
                cvar_weight=self.config.cvar_weight,
                soft_box_ste_weight=self.config.soft_box_ste_weight,
            )
        )
        assert_strict_ieee_fp32_runtime(module=self.decision_head)

        self._belief_params: list[nn.Parameter] = [
            p
            for p in (*self.belief_trunk.parameters(), *self.horizon_head.parameters())
            if p.requires_grad
        ]
        self._dfl_params: list[nn.Parameter] = [
            p for p in self.decision_head.parameters() if p.requires_grad
        ]
        use_cuda_b = bool(self._belief_params) and all(p.is_cuda for p in self._belief_params)
        use_cuda_d = bool(self._dfl_params) and all(p.is_cuda for p in self._dfl_params)
        self.opt_belief = torch.optim.AdamW(
            self._belief_params,
            lr=self.config.lr_belief,
            weight_decay=self.config.weight_decay,
            foreach=True,
            capturable=use_cuda_b,
        )
        self.opt_dfl = torch.optim.AdamW(
            self._dfl_params,
            lr=self.config.lr_dfl,
            weight_decay=self.config.weight_decay,
            foreach=True,
            capturable=use_cuda_d,
        )
        self._step_index: int = 0

    @staticmethod
    def _grad_norm_fp64_tensor(
        params: list[nn.Parameter],
        device: torch.device,
    ) -> tuple[list[Tensor], Tensor]:
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return [], torch.zeros((), device=device, dtype=torch.float64)
        # Cast to FP64 before norm: overflow-proof L2 across all FP32 grads + propagates NaN/Inf!
        grads64 = [g.detach().to(dtype=torch.float64) for g in grads]
        norms = torch._foreach_norm(grads64, 2.0)
        stacked = torch.stack(norms)
        total_norm_t = torch.linalg.vector_norm(stacked).to(device=device, dtype=torch.float64)
        return grads, total_norm_t

    @staticmethod
    def _clip_grad_norm_fp64(params: list[nn.Parameter], max_norm: float) -> float:
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return 0.0
        # Phase-2A single-sync FP64 _foreach_norm: 1 host sync (catches NaN/Inf + exact L2 norm!)
        grads, total_norm_t = PostTrainSFTEngine._grad_norm_fp64_tensor(params, grads[0].device)
        total_norm = float(total_norm_t.item())
        if not math.isfinite(total_norm):
            raise ValueError("Non-finite gradient detected during SFT optimization step")
        if total_norm > max_norm and total_norm > 0.0:
            torch._foreach_mul_(grads, max_norm / total_norm)
        return total_norm

    def _flatten_grads_fp64(self, grads: tuple[Tensor | None, ...]) -> Tensor:
        chunks: list[Tensor] = []
        for p, g in zip(self._belief_params, grads, strict=True):
            if g is None:
                chunks.append(torch.zeros(p.numel(), dtype=torch.float64, device=p.device))
            else:
                chunks.append(g.reshape(-1).to(dtype=torch.float64))
        return torch.cat(chunks, dim=0)

    def _scatter_grads_fp32(self, flat_grad_fp64: Tensor) -> None:
        offset = 0
        for p in self._belief_params:
            n = p.numel()
            chunk = flat_grad_fp64[offset : offset + n].reshape(p.shape).to(dtype=torch.float32)
            p.grad = chunk.clone()
            offset += n

    def step(
        self,
        features: Tensor,
        target_simple: Tensor,
        fm8_partition_ids: Tensor,
        decision_ts_ns: Any,
        label_matured_ts_ns: Any,
        *,
        horizon_index: int | str | HorizonId | None = None,
        cutoff_ts_ns: int | None = None,
        stage5_cal_timestamps_ns: Any | None = None,
        stage5_cal_start_ts_ns: int | None = None,
        killswitch_gross_cap: float | Tensor | None = None,
        killswitch_decision: KillSwitchDecision | None = None,
        cn_t1_locked_weights: Tensor | None = None,
        allow_mode_b_training: bool = False,
    ) -> SFTArmReceipt:
        """Execute one verified SFT + DFL post-training step for the configured rival arm."""
        # Phase-2A Unified Sync #1: validate runtime knobs/dtypes (0 syncs), then combine ALL
        # input/param/buffer finiteness checks + FM-8 code validation + unique PID extraction
        # into ONE single host readback (replaces 130+ separate .item()/.tolist() syncs)!
        _step_mods = (self.belief_trunk, self.horizon_head, self.decision_head)
        ks_t_arg = killswitch_gross_cap if isinstance(killswitch_gross_cap, Tensor) else None
        assert_strict_ieee_fp32_runtime(
            features,
            target_simple,
            cn_t1_locked_weights,
            ks_t_arg,
            module=_step_mods,
            device=features.device if isinstance(features, Tensor) else None,
            require_float=True,
            require_finite=False,
        )
        _require_training_mode_a(
            self.config.data_mode,
            allow_mode_b_training=allow_mode_b_training,
            caller="PostTrainSFTEngine.step",
        )

        # Validate killswitch_decision & scalar killswitch_gross_cap upfront (0 syncs, 0 mutation)
        if killswitch_decision is not None:
            if not isinstance(killswitch_decision, KillSwitchDecision):
                raise TypeError(
                    "killswitch_decision must be KillSwitchDecision, got "
                    f"{type(killswitch_decision).__name__}"
                )
            _require_finite_float(
                killswitch_decision.gross_exposure_cap,
                "killswitch_decision.gross_exposure_cap",
                min_value=0.0,
            )
        if killswitch_gross_cap is not None and not isinstance(killswitch_gross_cap, Tensor):
            _require_finite_float(killswitch_gross_cap, "killswitch_gross_cap", min_value=0.0)

        if features.ndim != 3:
            raise ValueError(f"features must have shape (T, N, F), got {tuple(features.shape)}")
        t_len, n_assets, _ = features.shape
        if tuple(target_simple.shape) != (t_len, n_assets):
            raise ValueError(
                f"target_simple shape {tuple(target_simple.shape)} != ({t_len}, {n_assets})"
            )
        if ks_t_arg is not None:
            # Verify broadcastability to (T,) before any weight update
            torch.broadcast_to(ks_t_arg, (t_len,))

        # Validate FM-8 type/shape (0 syncs) before fusing its histogram into Sync #1
        if isinstance(fm8_partition_ids, Tensor):
            if fm8_partition_ids.dtype not in _SIGNED_INT_TORCH_DTYPES:
                raise TypeError(
                    f"fm8_partition_ids must be signed int Tensor, got {fm8_partition_ids.dtype}"
                )
            fm8_t = fm8_partition_ids.to(dtype=torch.int64)
            fm8_is_np = False
        elif isinstance(fm8_partition_ids, np.ndarray):
            if fm8_partition_ids.dtype == np.bool_ or not np.issubdtype(
                fm8_partition_ids.dtype, np.signedinteger
            ):
                raise TypeError(
                    "fm8_partition_ids must have signed integer dtype, "
                    f"got {fm8_partition_ids.dtype}"
                )
            fm8_t = torch.as_tensor(fm8_partition_ids, dtype=torch.int64)
            fm8_is_np = True
        else:
            raise TypeError(
                "fm8_partition_ids must be Tensor or ndarray, "
                f"got {type(fm8_partition_ids).__name__}"
            )
        if fm8_t.ndim < 1:
            raise ValueError(
                f"fm8_partition_ids must have ndim >= 1, got shape {tuple(fm8_t.shape)}"
            )
        if int(fm8_t.shape[-1]) != n_assets:
            raise ValueError(
                f"fm8_partition_ids trailing dim {int(fm8_t.shape[-1])} != expected N={n_assets}"
            )

        fin_tensors: list[Tensor] = [features, target_simple]
        if isinstance(cn_t1_locked_weights, Tensor):
            fin_tensors.append(cn_t1_locked_weights)
        if ks_t_arg is not None:
            fin_tensors.append(ks_t_arg)
        for _mod in _step_mods:
            for _p in _mod.parameters():
                fin_tensors.append(_p)
            for _b in _mod.buffers():
                if _b.is_floating_point():
                    fin_tensors.append(_b)
        entry_bad = _batched_nonfinite_flag(fin_tensors, target_device=features.device)
        if entry_bad is None:
            entry_bad = torch.zeros((), device=features.device, dtype=torch.bool)
        if isinstance(cn_t1_locked_weights, Tensor):
            _act_m_ent = torch.broadcast_to(
                fm8_t.to(device=features.device) != FM8_PAD_CODE, (t_len, n_assets)
            )
            _lck_ent = torch.broadcast_to(
                cn_t1_locked_weights.to(device=features.device), (t_len, n_assets)
            )
            neg_lock_ent = ((_lck_ent < 0.0) & _act_m_ent).any()
        else:
            neg_lock_ent = torch.zeros((), device=features.device, dtype=torch.bool)
        if ks_t_arg is not None:
            neg_ks_ent = (ks_t_arg.to(device=features.device, dtype=torch.float64) < 0.0).any()
        else:
            neg_ks_ent = torch.zeros((), device=features.device, dtype=torch.bool)

        if fm8_is_np:
            entry_flags = torch.stack((entry_bad, neg_lock_ent, neg_ks_ent)).tolist()
            bad_fin_entry = bool(entry_flags[0])
            bad_neg_lock_entry = bool(entry_flags[1])
            bad_neg_ks_entry = bool(entry_flags[2])
            if bad_fin_entry:
                assert_strict_ieee_fp32_runtime(
                    features,
                    target_simple,
                    cn_t1_locked_weights,
                    ks_t_arg,
                    module=_step_mods,
                    device=features.device,
                    require_float=True,
                    require_finite=True,
                )
            unique_fm8_pids = tuple(int(c) for c in np.unique(fm8_partition_ids))
            for c_int in unique_fm8_pids:
                if c_int != FM8_PAD_CODE and c_int not in LEGAL_FM8_CODES:
                    raise ValueError(
                        f"ILLEGAL_FM8_PARTITION_ID: code={c_int} is not in legal FM-8 codes "
                        f"{sorted(LEGAL_FM8_CODES)}."
                    )
        else:
            hist_130 = _build_fm8_hist_130(fm8_t).to(device=features.device)
            entry_133 = torch.cat(
                (
                    hist_130,
                    entry_bad.to(dtype=torch.int64).reshape(1),
                    neg_lock_ent.to(dtype=torch.int64).reshape(1),
                    neg_ks_ent.to(dtype=torch.int64).reshape(1),
                ),
                dim=0,
            )
            entry_vals = entry_133.tolist()
            bad_fin_entry = entry_vals[130] != 0
            bad_neg_lock_entry = entry_vals[131] != 0
            bad_neg_ks_entry = entry_vals[132] != 0
            if bad_fin_entry:
                assert_strict_ieee_fp32_runtime(
                    features,
                    target_simple,
                    cn_t1_locked_weights,
                    ks_t_arg,
                    module=_step_mods,
                    device=features.device,
                    require_float=True,
                    require_finite=True,
                )
            if entry_vals[0] != 0:
                validate_fm8_partition_ids(fm8_t, expected_n=n_assets)
            pids_list: list[int] = []
            for slot_i in range(129):
                if entry_vals[1 + slot_i] > 0:
                    code_i = slot_i - 1
                    if code_i != FM8_PAD_CODE and code_i not in LEGAL_FM8_CODES:
                        raise ValueError(
                            f"ILLEGAL_FM8_PARTITION_ID: code={code_i} is not in legal FM-8 codes "
                            f"{sorted(LEGAL_FM8_CODES)}."
                        )
                    pids_list.append(code_i)
            unique_fm8_pids = tuple(pids_list)

        if bad_neg_lock_entry:
            raise ValueError("cn_t1_locked_weights must be non-negative (>= 0.0)")
        if bad_neg_ks_entry:
            raise ValueError("killswitch_gross_cap must be >= 0.0")
        dec_ts, mat_ts = _validate_matured_oof_gate(
            decision_ts_ns,
            label_matured_ts_ns,
            cutoff_ts_ns=cutoff_ts_ns,
            data_mode=self.config.data_mode,
            name_prefix="sft",
        )
        if dec_ts.ndim != 1 or int(dec_ts.shape[0]) != t_len:
            raise ValueError(f"decision_ts_ns shape {dec_ts.shape} != ({t_len},)")
        if t_len > 1 and bool((dec_ts[1:] <= dec_ts[:-1]).any()):
            raise ValueError(
                "sft_decision_ts_ns must be strictly chronologically increasing for all SFT arms "
                "(required for causal DFL turnover dw = w[t] - w[t-1])."
            )

        # Resolve canonical horizon slot (default 'H_O2O': slot 5 on 10H, slot 7 on 12H!).
        _resolve_horizon_slot(
            horizon_index,
            self.horizon_head.horizon_names,
            n_horizons=self.horizon_head.n_horizons,
        )

        # Disabled mode: zero parameter updates, clean diagnostic evaluation only!
        if not self.config.enabled:
            with torch.no_grad():
                hidden = self.belief_trunk(features.to(dtype=torch.float32))
                out = self.horizon_head(hidden)
                h_idx = _resolve_horizon_slot(
                    horizon_index,
                    out.horizon_names,
                    n_horizons=int(out.quantiles_log.shape[-2]),
                )
                dist_res = compute_20atom_crps_fz0_loss_fp64(
                    out,
                    target_simple,
                    w_fz0=self.config.w_fz0,
                    w_pinball=self.config.w_pinball,
                    w_ruin_bce=self.config.w_ruin_bce,
                    horizon_index=h_idx,
                )
                w_dfl = self.decision_head(
                    out.expected_simple_return[..., h_idx],
                    out.quantiles_log[..., h_idx, _Q05_INDEX],
                    out.p_ruin[..., h_idx],
                    fm8_t,
                    killswitch_gross_cap=killswitch_gross_cap,
                    killswitch_decision=killswitch_decision,
                    cn_t1_locked_weights=cn_t1_locked_weights,
                )
                dfl_res = self.decision_head.compute_dfl_loss_fp64(
                    w_dfl, target_simple, fm8_partition_ids=fm8_t
                )
            _dev = features.device
            rec_vals = torch.stack(
                (
                    dist_res["crps_mix_loss"].detach().to(device=_dev, dtype=torch.float64),
                    dist_res["fz0_loss"].detach().to(device=_dev, dtype=torch.float64),
                    dist_res["pinball_loss"].detach().to(device=_dev, dtype=torch.float64),
                    dfl_res["dfl_loss"].detach().to(device=_dev, dtype=torch.float64),
                    dfl_res["mean_net_return"].detach().to(device=_dev, dtype=torch.float64),
                )
            ).tolist()
            return SFTArmReceipt(
                arm=self.config.arm,
                family_id=self.config.family_id,
                step_index=self._step_index,
                enabled=False,
                crps_mix_loss=float(rec_vals[0]),
                fz0_loss=float(rec_vals[1]),
                pinball_loss=float(rec_vals[2]),
                dfl_loss=float(rec_vals[3]),
                dfl_mean_net_return=float(rec_vals[4]),
                belief_grad_norm_fp64=0.0,
                dfl_grad_norm_fp64=0.0,
                producer_frozen_for_dfl=True,
            )

        self.opt_belief.zero_grad(set_to_none=True)
        self.opt_dfl.zero_grad(set_to_none=True)

        cagrad_cert: CAGradResult | None = None
        conftr_loss_val: float | None = None
        conftr_lam_val: float | None = None
        conftr_cov_val: float | None = None
        dcal_disjoint = False
        producer_frozen_for_dfl = True

        if self.config.arm == SFTArm.FROZEN_BELIEF_CRPS_TO_DFL:
            # SFT-Arm A (3 total syncs: Entry #1, Belief Barrier #2, DFL+Receipt Barrier #3):
            # All runtime/dtype/autocast/TF32 guards still execute live (0 syncs), and all
            # device finiteness/monotonicity/KKT invariants are fail-closed BEFORE optimizer steps!
            dev = features.device
            with _deferred_sync_scope(
                dev,
                unique_fm8_pids=unique_fm8_pids,
                fm8_tensor_id=id(fm8_t),
            ) as dstate:
                hidden = self.belief_trunk(features.to(dtype=torch.float32))
                out = self.horizon_head(
                    hidden,
                    check_finite=False,
                    out_err_flag=dstate.err_flag,
                )
                h_idx = _resolve_horizon_slot(
                    horizon_index,
                    out.horizon_names,
                    n_horizons=int(out.quantiles_log.shape[-2]),
                )
                dist_res = compute_20atom_crps_fz0_loss_fp64(
                    out,
                    target_simple,
                    w_crps=self.config.w_crps,
                    w_fz0=self.config.w_fz0,
                    w_pinball=self.config.w_pinball,
                    w_ruin_bce=self.config.w_ruin_bce,
                    horizon_index=h_idx,
                )
                dist_res["total_loss"].backward()
                b_grads, b_norm_t = self._grad_norm_fp64_tensor(self._belief_params, dev)
                # Sync #2: fail-closed check of belief grad norm + deferred forward/bwd flags
                b_sync = torch.stack(
                    (b_norm_t, dstate.err_flag.to(dtype=torch.float64))
                ).tolist()
                belief_gnorm = float(b_sync[0])
                if b_sync[1] != 0.0:
                    raise ValueError(
                        "PostTrainSFTEngine Arm-A fail-closed invariant violation during belief "
                        f"stage (err_flag={int(b_sync[1])})."
                    )
                if not math.isfinite(belief_gnorm):
                    raise ValueError("Non-finite gradient detected during SFT optimization step")
                if b_grads and belief_gnorm > self.config.grad_clip_norm and belief_gnorm > 0.0:
                    torch._foreach_mul_(b_grads, self.config.grad_clip_norm / belief_gnorm)
                self.opt_belief.step()

                # Reset deferred flag and execute Stage 3 DFL with STRICTLY detached belief!
                dstate.err_flag.zero_()
                w_dfl = self.decision_head(
                    out.expected_simple_return[..., h_idx].detach(),
                    out.quantiles_log[..., h_idx, _Q05_INDEX].detach(),
                    out.p_ruin[..., h_idx].detach(),
                    fm8_t,
                    killswitch_gross_cap=killswitch_gross_cap,
                    killswitch_decision=killswitch_decision,
                    cn_t1_locked_weights=cn_t1_locked_weights,
                )
                dfl_res = self.decision_head.compute_dfl_loss_fp64(
                    w_dfl, target_simple, fm8_partition_ids=fm8_t
                )
                dfl_res["dfl_loss"].backward()
                d_grads, d_norm_t = self._grad_norm_fp64_tensor(self._dfl_params, dev)
                # Sync #3: single stacked readback for DFL grad norm + flags + ALL 5 receipt scalars
                d_sync = torch.stack(
                    (
                        d_norm_t,
                        dstate.err_flag.to(dtype=torch.float64),
                        dist_res["crps_mix_loss"].detach().to(device=dev, dtype=torch.float64),
                        dist_res["fz0_loss"].detach().to(device=dev, dtype=torch.float64),
                        dist_res["pinball_loss"].detach().to(device=dev, dtype=torch.float64),
                        dfl_res["dfl_loss"].detach().to(device=dev, dtype=torch.float64),
                        dfl_res["mean_net_return"].detach().to(device=dev, dtype=torch.float64),
                    )
                ).tolist()
                dfl_gnorm = float(d_sync[0])
                if d_sync[1] != 0.0:
                    raise ValueError(
                        "PostTrainSFTEngine Arm-A fail-closed invariant violation during DFL/KKT "
                        f"stage (err_flag={int(d_sync[1])})."
                    )
                if not math.isfinite(dfl_gnorm):
                    raise ValueError("Non-finite gradient detected during SFT optimization step")
                if not all(math.isfinite(float(v)) for v in d_sync[2:7]):
                    raise ValueError(
                        "Non-finite loss scalar detected during SFT optimization step"
                    )
                if d_grads and dfl_gnorm > self.config.grad_clip_norm and dfl_gnorm > 0.0:
                    torch._foreach_mul_(d_grads, self.config.grad_clip_norm / dfl_gnorm)
                self.opt_dfl.step()

            self._step_index += 1
            return SFTArmReceipt(
                arm=self.config.arm,
                family_id=self.config.family_id,
                step_index=self._step_index,
                enabled=True,
                crps_mix_loss=float(d_sync[2]),
                fz0_loss=float(d_sync[3]),
                pinball_loss=float(d_sync[4]),
                dfl_loss=float(d_sync[5]),
                dfl_mean_net_return=float(d_sync[6]),
                belief_grad_norm_fp64=belief_gnorm,
                dfl_grad_norm_fp64=dfl_gnorm,
                producer_frozen_for_dfl=producer_frozen_for_dfl,
                cagrad_result=cagrad_cert,
                conftr_loss=conftr_loss_val,
                conftr_lambda_hat=conftr_lam_val,
                conftr_empirical_coverage=conftr_cov_val,
                stage5_dcal_disjoint_verified=dcal_disjoint,
            )

        hidden = self.belief_trunk(features.to(dtype=torch.float32))
        out = self.horizon_head(hidden)
        h_idx = _resolve_horizon_slot(
            horizon_index,
            out.horizon_names,
            n_horizons=int(out.quantiles_log.shape[-2]),
        )
        dist_res = compute_20atom_crps_fz0_loss_fp64(
            out,
            target_simple,
            w_crps=self.config.w_crps,
            w_fz0=self.config.w_fz0,
            w_pinball=self.config.w_pinball,
            w_ruin_bce=self.config.w_ruin_bce,
            horizon_index=h_idx,
        )

        if self.config.arm == SFTArm.CAGRAD_CONFLICT_BOUNDED_JOINT:
            # SFT-Arm B: Exact analytical closed-form 2-task CAGrad over (g_crps, g_dfl)
            producer_frozen_for_dfl = False
            w_dfl = self.decision_head(
                out.expected_simple_return[..., h_idx],
                out.quantiles_log[..., h_idx, _Q05_INDEX],
                out.p_ruin[..., h_idx],
                fm8_t,
                killswitch_gross_cap=killswitch_gross_cap,
                killswitch_decision=killswitch_decision,
                cn_t1_locked_weights=cn_t1_locked_weights,
            )
            dfl_res = self.decision_head.compute_dfl_loss_fp64(
                w_dfl, target_simple, fm8_partition_ids=fm8_t
            )

            g_crps_tuple = torch.autograd.grad(
                dist_res["total_loss"],
                self._belief_params,
                retain_graph=True,
                allow_unused=True,
            )
            g_dfl_all = torch.autograd.grad(
                dfl_res["dfl_loss"],
                (*self._belief_params, *self._dfl_params),
                retain_graph=False,
                allow_unused=True,
            )
            n_b = len(self._belief_params)
            g_dfl_belief_tuple = g_dfl_all[:n_b]
            g_dfl_head_tuple = g_dfl_all[n_b:]

            g_crps_flat = self._flatten_grads_fp64(g_crps_tuple)
            g_dfl_flat = self._flatten_grads_fp64(g_dfl_belief_tuple)
            cagrad_cert = solve_analytical_cagrad_2task_fp64(
                g_crps_flat,
                g_dfl_flat,
                c=self.config.cagrad_c,
                anchor_mode=self.config.cagrad_anchor_mode,
            )
            if not cagrad_cert.conflict_bound_satisfied or not bool(
                torch.isfinite(cagrad_cert.d_cagrad_fp32.detach()).all().item()
            ):
                raise RuntimeError(
                    "CAGRAD_CONFLICT_BOUND_VIOLATION: analytical 2-task CAGrad certificate "
                    f"failed (gap={cagrad_cert.duality_gap}, "
                    f"ok={cagrad_cert.conflict_bound_satisfied})."
                )
            self._scatter_grads_fp32(cagrad_cert.d_cagrad_fp64)
            for p, g in zip(self._dfl_params, g_dfl_head_tuple, strict=True):
                if g is not None:
                    p.grad = g.to(dtype=torch.float32).clone()

            belief_gnorm = self._clip_grad_norm_fp64(
                self._belief_params, self.config.grad_clip_norm
            )
            dfl_gnorm = self._clip_grad_norm_fp64(self._dfl_params, self.config.grad_clip_norm)
            self.opt_belief.step()
            self.opt_dfl.step()

        elif self.config.arm == SFTArm.CAUSAL_SPLIT_CONFTR_CRC_WINKLER:
            # SFT-Arm C: Strictly causal split-conformal ConfTr/CRC Winkler inside D_tr_pred ONLY
            # Mask ruin outcomes `(1 + y) <= eps_ruin` cleanly instead of clamping to -0.9999.
            y_simp_64 = target_simple.to(device=out.quantiles_log.device, dtype=torch.float64)
            surv_mask = (1.0 + y_simp_64) > float(out.eps_ruin)
            target_log_safe = torch.log1p(
                torch.where(surv_mask, y_simp_64, torch.zeros_like(y_simp_64))
            )
            conftr_res = compute_causal_conftr_winkler_loss_fp64(
                out.quantiles_log[..., h_idx, :],
                target_log_safe,
                dec_ts,
                label_matured_ts_ns=mat_ts,
                stage5_cal_timestamps_ns=stage5_cal_timestamps_ns,
                stage5_cal_start_ts_ns=stage5_cal_start_ts_ns,
                require_stage5_dcal_check=True,
                mask_surv=surv_mask,
                alpha=self.config.conftr_alpha,
                cal_fraction=self.config.conftr_cal_fraction,
                embargo_steps=self.config.conftr_embargo_steps,
                data_mode=self.config.data_mode,
            )
            conftr_loss_t = conftr_res["conftr_loss"]
            if not isinstance(conftr_loss_t, Tensor):
                raise TypeError(f"Expected conftr_loss Tensor, got {type(conftr_loss_t).__name__}")
            lambda_hat_t = conftr_res["lambda_hat"]
            if not isinstance(lambda_hat_t, Tensor):
                raise TypeError(f"Expected lambda_hat Tensor, got {type(lambda_hat_t).__name__}")
            total_sft_c = dist_res["total_loss"] + self.config.w_conftr * conftr_loss_t
            total_sft_c.backward()
            belief_gnorm = self._clip_grad_norm_fp64(
                self._belief_params, self.config.grad_clip_norm
            )
            self.opt_belief.step()

            conftr_loss_val = float(conftr_loss_t.detach().item())
            conftr_lam_val = float(lambda_hat_t.detach().item())
            conftr_cov_val = float(conftr_res["empirical_coverage"])
            dcal_disjoint = bool(conftr_res["stage5_dcal_disjoint_verified"])

            # Frozen-belief Stage-3 DFL update
            w_dfl = self.decision_head(
                out.expected_simple_return[..., h_idx].detach(),
                out.quantiles_log[..., h_idx, _Q05_INDEX].detach(),
                out.p_ruin[..., h_idx].detach(),
                fm8_t,
                killswitch_gross_cap=killswitch_gross_cap,
                killswitch_decision=killswitch_decision,
                cn_t1_locked_weights=cn_t1_locked_weights,
            )
            dfl_res = self.decision_head.compute_dfl_loss_fp64(
                w_dfl, target_simple, fm8_partition_ids=fm8_t
            )
            dfl_res["dfl_loss"].backward()
            dfl_gnorm = self._clip_grad_norm_fp64(self._dfl_params, self.config.grad_clip_norm)
            self.opt_dfl.step()
        else:
            raise ValueError(f"Unsupported SFTArm: {self.config.arm!r}")

        self._step_index += 1
        rec_vals = torch.stack(
            (
                dist_res["crps_mix_loss"].detach().to(device=features.device, dtype=torch.float64),
                dist_res["fz0_loss"].detach().to(device=features.device, dtype=torch.float64),
                dist_res["pinball_loss"].detach().to(device=features.device, dtype=torch.float64),
                dfl_res["dfl_loss"].detach().to(device=features.device, dtype=torch.float64),
                dfl_res["mean_net_return"].detach().to(device=features.device, dtype=torch.float64),
            )
        ).tolist()
        return SFTArmReceipt(
            arm=self.config.arm,
            family_id=self.config.family_id,
            step_index=self._step_index,
            enabled=True,
            crps_mix_loss=float(rec_vals[0]),
            fz0_loss=float(rec_vals[1]),
            pinball_loss=float(rec_vals[2]),
            dfl_loss=float(rec_vals[3]),
            dfl_mean_net_return=float(rec_vals[4]),
            belief_grad_norm_fp64=belief_gnorm,
            dfl_grad_norm_fp64=dfl_gnorm,
            producer_frozen_for_dfl=producer_frozen_for_dfl,
            cagrad_result=cagrad_cert,
            conftr_loss=conftr_loss_val,
            conftr_lambda_hat=conftr_lam_val,
            conftr_empirical_coverage=conftr_cov_val,
            stage5_dcal_disjoint_verified=dcal_disjoint,
        )


# ---------------------------------------------------------------------------
# Component 2: Stage-4 F5-Only Execution Overlay Policy (Single-Zero W_out=0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F5ExecutionOverlayConfig:
    """Configuration for Stage-4 `F5ExecutionOverlayPolicy` (`F5` / `OMNI_5FAM` ONLY)."""

    family_id: str = "F5"
    architecture_variant: str | None = None
    context_dim: int = 8
    hidden_dim: int = 64
    max_delta_weight: float = 0.15
    max_abs_weight: float = 0.35
    max_gross_leverage: float = 1.0
    sigma_ref: float = 0.15
    sigma_min: float = 0.05
    sigma_max: float = 0.35
    market_neutral_non_cn: bool = False
    enabled: bool = True

    def __post_init__(self) -> None:
        assert_stage4_rl_f5_only(self.family_id, architecture_variant=self.architecture_variant)
        _require_strict_int(self.context_dim, "context_dim", min_value=1)
        _require_strict_int(self.hidden_dim, "hidden_dim", min_value=8)
        _require_finite_float(
            self.max_delta_weight, "max_delta_weight", min_value=0.0, strict_min=True
        )
        _require_finite_float(self.max_abs_weight, "max_abs_weight", min_value=0.0, strict_min=True)
        _require_finite_float(
            self.max_gross_leverage, "max_gross_leverage", min_value=0.0, strict_min=True
        )
        _require_finite_float(self.sigma_min, "sigma_min", min_value=1e-4)
        _require_finite_float(
            self.sigma_max, "sigma_max", min_value=self.sigma_min, strict_min=True
        )
        _require_finite_float(
            self.sigma_ref, "sigma_ref", min_value=self.sigma_min, max_value=self.sigma_max
        )
        _require_strict_bool(self.market_neutral_non_cn, "market_neutral_non_cn")
        _require_strict_bool(self.enabled, "enabled")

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
class F5ExecutionOverlayOutput:
    """Outputs emitted by `F5ExecutionOverlayPolicy`."""

    w_exec_fp32: Tensor  # (..., N) feasible KillSwitch/FM-8/CN_A-compliant target weights
    delta_w_fp32: Tensor  # (..., N) residual execution delta `w_exec - w_dfl`
    raw_delta_w_fp32: Tensor  # (..., N) pre-projection bounded residual `delta_max * tanh(u)`
    latent_u_fp32: Tensor  # (..., N) pre-tanh latent action sample/mean
    mu_u_fp32: Tensor  # (..., N) policy Gaussian mean in latent space
    sigma_u_fp32: Tensor  # (..., N) policy Gaussian std in latent space
    log_prob_fp64: Tensor  # (...,) summed Gaussian log-prob over assets in FP64
    kl_to_dfl_fp64: Tensor  # (...,) exact analytical reverse-KL to pi_DFL in FP64
    effective_gross_cap_fp64: Tensor  # (...,) applied min(max_gross, killswitch_cap)
    t1_lock_clamped_by_killswitch: bool


class F5ExecutionOverlayPolicy(nn.Module):
    """Stage-4 Verifiable-Reward RL Execution Overlay (`F5` / `OMNI_5FAM` ONLY).

    Invariants enforced mathematically:
    - Pure IEEE `FP32` `nn.Parameter`s (`#1934`), upward `FP64` feasibility & KL math.
    - `enabled=False => 0.000e+00` bit-identical passthrough to frozen Stage-3 `w_dfl`.
    - Single-Zero terminal projection (`w_out.weight == 0`, `w_out.bias == 0`) with non-zero
      hidden trunk so Step-0 deterministic delta is `0.000e+00` while Step-0 gradient flows!
    - Strictly per-asset & per-`FM-8`-partition computation (`0.000e+00` cross-market bleed!).
    - Strictly obeys `effective_gross_cap = min(max_gross, killswitch_gross_cap)` and
      `CN_A` long-only + `T+1` sellable constraints.
    """

    def __init__(self, config: F5ExecutionOverlayConfig | None = None) -> None:
        super().__init__()
        assert_strict_ieee_fp32_runtime()
        self.config = F5ExecutionOverlayConfig() if config is None else config
        self.canonical_family_id = self.config.canonical_family_id
        self.architecture_variant = self.config.resolved_variant

        in_dim = self.config.context_dim + 3  # [context_features, w_dfl, w_prev, w_dfl - w_prev]
        h_dim = self.config.hidden_dim

        # Strictly per-asset encoder (zero cross-market mixing -> exact 0.000e+00 FM-8 isolation!)
        # Preserve global PyTorch CPU RNG state across nn.Linear default allocation.
        prev_rng = torch.get_rng_state()
        try:
            self.in_norm_weight = nn.Parameter(torch.ones(in_dim, dtype=torch.float32))
            self.fc1 = nn.Linear(in_dim, h_dim, dtype=torch.float32)
            self.fc2 = nn.Linear(h_dim, h_dim, dtype=torch.float32)
            # Single-Zero terminal output head (`w_out = 0` => Step-0 delta == 0.000e+00!)
            self.w_out = nn.Linear(h_dim, 1, dtype=torch.float32)
            # Log-std head initialized so sigma_u(s) == sigma_ref at Step 0 => KL == 0.0!
            self.log_std_out = nn.Linear(h_dim, 1, dtype=torch.float32)
        finally:
            torch.set_rng_state(prev_rng)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.ones_(self.in_norm_weight)
            gen = torch.Generator().manual_seed(150405)
            # Non-zero hidden trunk (prevents Double-Zero FM-5 dead gradient!)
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
            # Single-Zero terminal residual head (`w_out = 0`)
            self.w_out.weight.zero_()
            self.w_out.bias.zero_()
            # Zero log_std weight + exact inverse-sigmoid bias so sigma == sigma_ref at Step 0
            self.log_std_out.weight.zero_()
            frac = (self.config.sigma_ref - self.config.sigma_min) / (
                self.config.sigma_max - self.config.sigma_min
            )
            frac_clamped = min(1.0 - 1e-6, max(1e-6, frac))
            init_bias = math.log(frac_clamped / (1.0 - frac_clamped))
            self.log_std_out.bias.fill_(init_bias)

    def single_zero_param_ids(self) -> frozenset[int]:
        return frozenset({id(self.w_out.weight), id(self.w_out.bias)})

    def _encode_distribution(
        self,
        w_dfl: Tensor,
        context_features: Tensor,
        w_prev: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Compute strictly per-asset `(mu_u, sigma_u)` in pure FP32 (overflow-safe FP64 norm)."""
        w_dfl_64 = w_dfl.to(dtype=torch.float64)
        ctx_64 = context_features.to(device=w_dfl_64.device, dtype=torch.float64)
        w_prev_64 = (
            torch.zeros_like(w_dfl_64)
            if w_prev is None
            else w_prev.to(device=w_dfl_64.device, dtype=torch.float64)
        )
        # Compute residual difference and RMSNorm in FP64 with extreme-scale prescaling so
        # both FP32 (2e38, -2e38) AND FP64 (+1e308, -1e308) inputs never overflow to +inf -> NaN!
        w_abs_max = torch.maximum(w_dfl_64.detach().abs(), w_prev_64.detach().abs())
        c_abs_max = (
            ctx_64.detach().abs().amax(dim=-1)
            if ctx_64.shape[-1] > 0
            else torch.zeros_like(w_abs_max)
        )
        feat_amax = torch.maximum(w_abs_max, c_abs_max)
        feat_scale = torch.where(feat_amax > 1e150, feat_amax, torch.ones_like(feat_amax))
        w_dfl_s = w_dfl_64 / feat_scale
        w_prev_s = w_prev_64 / feat_scale
        ctx_s = ctx_64 / feat_scale.unsqueeze(-1)
        dw_base_s = w_dfl_s - w_prev_s
        x64 = torch.cat(
            [ctx_s, w_dfl_s.unsqueeze(-1), w_prev_s.unsqueeze(-1), dw_base_s.unsqueeze(-1)],
            dim=-1,
        )
        x_norm = fp64_safe_rmsnorm(x64, self.in_norm_weight).to(dtype=torch.float32)
        h = F.silu(self.fc1(x_norm))
        h = F.silu(self.fc2(h))
        mu_u = self.w_out(h).squeeze(-1)
        sig_logit = self.log_std_out(h).squeeze(-1)
        sigma_u = self.config.sigma_min + (
            self.config.sigma_max - self.config.sigma_min
        ) * torch.sigmoid(sig_logit)
        return mu_u, sigma_u

    @staticmethod
    def _gaussian_log_prob_and_kl_fp64(
        u: Tensor,
        mu: Tensor,
        sigma: Tensor,
        *,
        sigma_ref: float,
        active_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        u64 = u.to(dtype=torch.float64)
        mu64 = mu.to(dtype=torch.float64)
        sig64 = sigma.to(dtype=torch.float64).clamp(min=1e-6)
        logp_elem = -0.5 * (
            ((u64 - mu64) / sig64).pow(2) + 2.0 * torch.log(sig64) + math.log(2.0 * math.pi)
        )
        sr2 = sigma_ref * sigma_ref
        kl_elem = torch.clamp(
            math.log(sigma_ref)
            - torch.log(sig64)
            + (sig64.pow(2) + mu64.pow(2)) / (2.0 * sr2)
            - 0.5,
            min=0.0,
        )
        if active_mask is not None:
            logp_elem = torch.where(active_mask, logp_elem, torch.zeros_like(logp_elem))
            kl_elem = torch.where(active_mask, kl_elem, torch.zeros_like(kl_elem))
        log_prob = logp_elem.sum(dim=-1)
        kl = kl_elem.sum(dim=-1)
        return log_prob, kl

    def forward(
        self,
        w_dfl: Tensor,
        context_features: Tensor,
        fm8_partition_ids: Tensor,
        *,
        w_prev: Tensor | None = None,
        killswitch_gross_cap: float | Tensor | None = None,
        killswitch_decision: KillSwitchDecision | None = None,
        cn_t1_locked_weights: Tensor | None = None,
        deterministic: bool = True,
        sample_generator: torch.Generator | None = None,
        given_latent_u: Tensor | None = None,
        sample_eps: Tensor | None = None,
    ) -> F5ExecutionOverlayOutput:
        """Compute KillSwitch-bounded, FM-8-isolated, CN_A-compliant residual overlay."""
        assert_strict_ieee_fp32_runtime(
            w_dfl,
            context_features,
            w_prev,
            cn_t1_locked_weights,
            given_latent_u,
            sample_eps,
            module=self,
            device=w_dfl.device if isinstance(w_dfl, Tensor) else None,
            require_float=True,
            require_finite=False,
        )
        _require_strict_bool(deterministic, "deterministic")
        if w_dfl.ndim < 1:
            raise ValueError(f"w_dfl must have ndim >= 1, got shape {tuple(w_dfl.shape)}")
        n_assets = int(w_dfl.shape[-1])
        prefix_shape = tuple(w_dfl.shape[:-1])
        if tuple(context_features.shape) != (*prefix_shape, n_assets, self.config.context_dim):
            raise ValueError(
                f"context_features shape {tuple(context_features.shape)} != "
                f"expected {(*prefix_shape, n_assets, self.config.context_dim)}"
            )
        if w_prev is not None and tuple(w_prev.shape) != tuple(w_dfl.shape):
            raise ValueError(
                f"w_prev shape {tuple(w_prev.shape)} != w_dfl shape {tuple(w_dfl.shape)}"
            )
        fm8_t = validate_fm8_partition_ids(fm8_partition_ids, expected_n=n_assets)
        active_mask = torch.broadcast_to(fm8_t.to(device=w_dfl.device) != FM8_PAD_CODE, w_dfl.shape)

        # Pre-mask canonical FM-8 == -1 PAD slots before finiteness check & arithmetic
        w_dfl_c = torch.where(active_mask, w_dfl, torch.zeros_like(w_dfl))
        ctx_c = torch.where(
            active_mask.unsqueeze(-1), context_features, torch.zeros_like(context_features)
        )
        w_prev_c = (
            None if w_prev is None else torch.where(active_mask, w_prev, torch.zeros_like(w_prev))
        )
        lock_c = (
            None
            if cn_t1_locked_weights is None
            else torch.where(
                active_mask,
                torch.broadcast_to(cn_t1_locked_weights.to(device=w_dfl.device), w_dfl.shape),
                torch.zeros_like(w_dfl, dtype=cn_t1_locked_weights.dtype),
            )
        )
        if given_latent_u is not None and tuple(given_latent_u.shape) != tuple(w_dfl.shape):
            raise ValueError(
                f"given_latent_u shape {tuple(given_latent_u.shape)} != {tuple(w_dfl.shape)}"
            )
        if sample_eps is not None and tuple(sample_eps.shape) != tuple(w_dfl.shape):
            raise ValueError(
                f"sample_eps shape {tuple(sample_eps.shape)} != {tuple(w_dfl.shape)}"
            )
        given_u_c = (
            None
            if given_latent_u is None
            else torch.where(
                active_mask,
                given_latent_u.to(device=w_dfl.device),
                torch.zeros_like(w_dfl, dtype=given_latent_u.dtype),
            )
        )
        eps_c = (
            None
            if sample_eps is None
            else torch.where(
                active_mask,
                sample_eps.to(device=w_dfl.device),
                torch.zeros_like(w_dfl, dtype=sample_eps.dtype),
            )
        )
        assert_strict_ieee_fp32_runtime(
            w_dfl_c,
            ctx_c,
            w_prev_c,
            lock_c,
            given_u_c,
            eps_c,
            module=self,
            device=w_dfl.device,
            require_float=True,
            require_finite=True,
        )

        eff_cap = _resolve_killswitch_gross_cap(
            killswitch_gross_cap,
            killswitch_decision,
            max_gross_leverage=self.config.max_gross_leverage,
            batch_shape=prefix_shape,
            device=w_dfl.device,
        )

        # enabled=False => LITERAL 0.000e+00 bit-identical passthrough to Stage-3 DFL
        # (still guarded by #1934 backward autograd barrier when inputs require grad!).
        if not self.config.enabled:
            w_pass = _guard_autograd_fp32(w_dfl_c.to(dtype=torch.float32).clone(), self)
            z = torch.zeros_like(w_pass)
            sig_ref_t = torch.full_like(w_pass, float(self.config.sigma_ref))
            z_scalar = torch.zeros(prefix_shape, dtype=torch.float64, device=w_dfl.device)
            return F5ExecutionOverlayOutput(
                w_exec_fp32=w_pass,
                delta_w_fp32=z,
                raw_delta_w_fp32=z,
                latent_u_fp32=z,
                mu_u_fp32=z,
                sigma_u_fp32=sig_ref_t,
                log_prob_fp64=z_scalar,
                kl_to_dfl_fp64=z_scalar,
                effective_gross_cap_fp64=_guard_autograd_fp32(eff_cap, self),
                t1_lock_clamped_by_killswitch=False,
            )

        mu_u, sigma_u = self._encode_distribution(w_dfl_c, ctx_c, w_prev_c)
        mu_u = torch.where(active_mask, mu_u, torch.zeros_like(mu_u))
        if given_u_c is not None:
            latent_u = given_u_c.to(device=mu_u.device, dtype=torch.float32)
        elif deterministic:
            latent_u = mu_u
        else:
            eps = (
                eps_c.to(device=mu_u.device, dtype=torch.float32)
                if eps_c is not None
                else torch.randn(
                    mu_u.shape,
                    generator=sample_generator,
                    device=mu_u.device,
                    dtype=torch.float32,
                )
            )
            latent_u = torch.where(
                active_mask, (mu_u + sigma_u * eps).detach(), torch.zeros_like(mu_u)
            )

        log_prob, kl_to_dfl = self._gaussian_log_prob_and_kl_fp64(
            latent_u, mu_u, sigma_u, sigma_ref=self.config.sigma_ref, active_mask=active_mask
        )

        raw_delta_64 = torch.where(
            active_mask,
            float(self.config.max_delta_weight) * torch.tanh(latent_u.to(dtype=torch.float64)),
            torch.zeros_like(w_dfl_c, dtype=torch.float64),
        )
        w_cand_64 = w_dfl_c.to(dtype=torch.float64) + raw_delta_64
        w_exec_64, t1_clamped = _project_weights_fm8_feasible_fp64(
            w_cand_64,
            fm8_t,
            max_abs_weight=self.config.max_abs_weight,
            eff_gross_cap=eff_cap,
            cn_t1_locked=lock_c,
            market_neutral_non_cn=self.config.market_neutral_non_cn,
        )
        w_exec_32 = _guard_autograd_fp32(w_exec_64.to(dtype=torch.float32), self)
        delta_w_32 = _guard_autograd_fp32(
            (w_exec_64 - w_dfl_c.to(dtype=torch.float64)).to(dtype=torch.float32), self
        )
        return F5ExecutionOverlayOutput(
            w_exec_fp32=w_exec_32,
            delta_w_fp32=delta_w_32,
            raw_delta_w_fp32=_guard_autograd_fp32(raw_delta_64.to(dtype=torch.float32), self),
            latent_u_fp32=_guard_autograd_fp32(latent_u.to(dtype=torch.float32), self),
            mu_u_fp32=_guard_autograd_fp32(mu_u, self),
            sigma_u_fp32=_guard_autograd_fp32(sigma_u, self),
            log_prob_fp64=_guard_autograd_fp32(log_prob, self),
            kl_to_dfl_fp64=_guard_autograd_fp32(kl_to_dfl, self),
            effective_gross_cap_fp64=_guard_autograd_fp32(eff_cap, self),
            t1_lock_clamped_by_killswitch=t1_clamped,
        )

    def evaluate_actions(
        self,
        w_dfl: Tensor,
        context_features: Tensor,
        latent_u: Tensor,
        *,
        w_prev: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Differentiable `(log_prob_fp64, kl_to_dfl_fp64, raw_delta_mean_fp32)` for RL updates."""
        assert_strict_ieee_fp32_runtime(
            w_dfl,
            context_features,
            latent_u,
            w_prev,
            module=self,
            device=w_dfl.device if isinstance(w_dfl, Tensor) else None,
            require_float=True,
            require_finite=(fm8_partition_ids is None),
        )
        active_mask: Tensor | None = None
        w_dfl_c = w_dfl
        ctx_c = context_features
        u_c = latent_u
        w_prev_c = w_prev
        if fm8_partition_ids is not None:
            n_assets = int(w_dfl.shape[-1])
            fm8_t = validate_fm8_partition_ids(fm8_partition_ids, expected_n=n_assets)
            active_mask = torch.broadcast_to(
                fm8_t.to(device=w_dfl.device) != FM8_PAD_CODE, w_dfl.shape
            )
            w_dfl_c = torch.where(active_mask, w_dfl, torch.zeros_like(w_dfl))
            ctx_c = torch.where(
                active_mask.unsqueeze(-1), context_features, torch.zeros_like(context_features)
            )
            u_c = torch.where(active_mask, latent_u, torch.zeros_like(latent_u))
            w_prev_c = (
                None
                if w_prev is None
                else torch.where(active_mask, w_prev, torch.zeros_like(w_prev))
            )
            assert_strict_ieee_fp32_runtime(
                w_dfl_c,
                ctx_c,
                u_c,
                w_prev_c,
                module=self,
                device=w_dfl.device,
                require_float=True,
                require_finite=True,
            )
        mu_u, sigma_u = self._encode_distribution(w_dfl_c, ctx_c, w_prev_c)
        if active_mask is not None:
            mu_u = torch.where(active_mask, mu_u, torch.zeros_like(mu_u))
        log_prob, kl = self._gaussian_log_prob_and_kl_fp64(
            u_c, mu_u, sigma_u, sigma_ref=self.config.sigma_ref, active_mask=active_mask
        )
        raw_delta_mean = (
            float(self.config.max_delta_weight) * torch.tanh(mu_u.to(dtype=torch.float64))
        ).to(dtype=torch.float32)
        if active_mask is not None:
            raw_delta_mean = torch.where(
                active_mask, raw_delta_mean, torch.zeros_like(raw_delta_mean)
            )
        return (
            _guard_autograd_fp32(log_prob, self),
            _guard_autograd_fp32(kl, self),
            _guard_autograd_fp32(raw_delta_mean, self),
        )


# ---------------------------------------------------------------------------
# Mode A Rollout Tape & Verifiable Episodic Reward Engine (Over WorldStepperV3SoA)
# ---------------------------------------------------------------------------


@dataclass
class ModeARolloutTape:
    """Strictly validated Mode A market tape executed LIVE inside C++20 `WorldStepperV3SoA`."""

    initial_assets: list[AssetStateV3Py]
    initial_cash_femto: int
    decision_ts_ns: np.ndarray  # int64[T]
    open_ts_ns: np.ndarray  # int64[T]
    close_ts_ns: np.ndarray  # int64[T]
    label_matured_ts_ns: np.ndarray  # int64[T]
    prev_close_px_i64: np.ndarray  # int64[T, N]
    open_px_i64: np.ndarray  # int64[T, N]
    close_px_i64: np.ndarray  # int64[T, N]
    fm8_partition_ids: np.ndarray  # int32[N]
    w_dfl: np.ndarray  # float32[T, N] frozen Stage-3 DFL base target weights
    context_features: np.ndarray  # float32[T, N, F_ctx] strictly causal < t context
    adv_micro: np.ndarray | None = None  # int64[T, N]
    sigma_q32: np.ndarray | None = None  # int64[T, N]
    commission_ppb: np.ndarray | None = None  # int64[T, N]
    sell_tax_ppb: np.ndarray | None = None  # int64[T, N]
    buy_tax_ppb: np.ndarray | None = None  # int64[T, N]
    borrow_rate_ppb: np.ndarray | None = None  # int64[T, N]
    funding_rate_ppb: np.ndarray | None = None  # int64[T, N]
    bar_tradability_bits: np.ndarray | None = None  # uint16[T, N]
    new_session_day: np.ndarray | None = None  # uint8[T, N]
    killswitch_gross_caps: np.ndarray | None = None  # float32[T]
    cn_t1_locked_weights: np.ndarray | None = None  # float32[T, N]
    stepper_config: WorldStepperConfig | None = None
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    enforce_fm8_single_market: bool = False

    @property
    def n_steps(self) -> int:
        return int(self.decision_ts_ns.shape[0])

    @property
    def n_assets(self) -> int:
        return len(self.initial_assets)

    @property
    def context_dim(self) -> int:
        return int(self.context_features.shape[-1])

    def validate(self, *, cutoff_ts_ns: int | None = None) -> None:
        """Fail-closed validation of #1934 dtypes, Mode A seal, OOF maturity, and FM-8."""
        assert_strict_ieee_fp32_runtime(
            self.w_dfl,
            self.context_features,
            self.killswitch_gross_caps,
            self.cn_t1_locked_weights,
            require_float=True,
        )
        mode = _require_strict_data_mode(self.data_mode)
        _require_strict_bool(self.enforce_fm8_single_market, "enforce_fm8_single_market")
        _require_strict_int(self.initial_cash_femto, "initial_cash_femto", min_value=1)

        if len(self.initial_assets) < 1:
            raise ValueError("ModeARolloutTape requires at least 1 asset")
        dec = _validate_timestamps_i64(
            self.decision_ts_ns,
            name="decision_ts_ns",
            data_mode=mode,
            require_monotonic=True,
            require_strictly_increasing=True,
        )
        opn = _validate_timestamps_i64(
            self.open_ts_ns, name="open_ts_ns", data_mode=mode, require_monotonic=True
        )
        cls = _validate_timestamps_i64(
            self.close_ts_ns, name="close_ts_ns", data_mode=mode, require_monotonic=True
        )
        _, mat = _validate_matured_oof_gate(
            dec,
            self.label_matured_ts_ns,
            cutoff_ts_ns=cutoff_ts_ns,
            data_mode=mode,
            name_prefix="rollout_tape",
        )
        t_cnt = int(dec.shape[0])
        n_cnt = len(self.initial_assets)
        if opn.shape != (t_cnt,) or cls.shape != (t_cnt,):
            raise ValueError("open_ts_ns and close_ts_ns must match decision_ts_ns shape (T,)")
        if bool((opn < dec).any()) or bool((cls < opn).any()):
            raise ValueError("Bar clocks must satisfy decision_ts_ns <= open_ts_ns <= close_ts_ns")
        if bool((mat < cls).any()):
            raise ValueError(
                "CAUSAL_MATURITY_VIOLATION (rollout_tape): label_matured_ts_ns must be >= "
                "close_ts_ns so bar close prices cannot leak prior to maturity."
            )
        if cutoff_ts_ns is not None:
            cut = _require_i64_timestamp_scalar(cutoff_ts_ns, "cutoff_ts_ns", data_mode=mode)
            if bool((cls >= cut).any()):
                raise ValueError(
                    f"UNCLOSED_BAR_LEAKAGE (rollout_tape): close_ts_ns {int(cls.max())} >= "
                    f"cutoff_ts_ns {cut}; only strictly closed bars (< t) may be consumed."
                )

        for nm, arr in (
            ("prev_close_px_i64", self.prev_close_px_i64),
            ("open_px_i64", self.open_px_i64),
            ("close_px_i64", self.close_px_i64),
        ):
            if not _is_strict_signed_int_ndarray(arr):
                got_d = getattr(arr, "dtype", type(arr).__name__)
                raise TypeError(
                    f"{nm} must be unmasked signed integer numpy.ndarray "
                    "(unsigned/timedelta64/MaskedArray rejected), "
                    f"got {type(arr).__name__}({got_d})"
                )
            if arr.shape != (t_cnt, n_cnt):
                raise ValueError(f"{nm} must have shape ({t_cnt}, {n_cnt}), got {arr.shape}")
            if bool((arr <= 0).any()):
                raise ValueError(f"{nm} must contain strictly positive prices")

        for nm, arr, require_nonneg in (
            ("adv_micro", self.adv_micro, True),
            ("sigma_q32", self.sigma_q32, True),
            ("commission_ppb", self.commission_ppb, True),
            ("sell_tax_ppb", self.sell_tax_ppb, True),
            ("buy_tax_ppb", self.buy_tax_ppb, True),
            ("borrow_rate_ppb", self.borrow_rate_ppb, False),
            ("funding_rate_ppb", self.funding_rate_ppb, False),
        ):
            if arr is None:
                continue
            if not _is_strict_signed_int_ndarray(arr):
                got_d = getattr(arr, "dtype", type(arr).__name__)
                raise TypeError(
                    f"{nm} must be unmasked signed integer numpy.ndarray "
                    "(unsigned/timedelta64/MaskedArray rejected), "
                    f"got {type(arr).__name__}({got_d})"
                )
            if arr.shape != (t_cnt, n_cnt):
                raise ValueError(f"{nm} must have shape ({t_cnt}, {n_cnt}), got {arr.shape}")
            if require_nonneg and bool((arr < 0).any()):
                raise ValueError(f"{nm} must be non-negative (>= 0)")

        if self.bar_tradability_bits is not None:
            if (
                not isinstance(self.bar_tradability_bits, np.ndarray)
                or self.bar_tradability_bits.dtype != np.uint16
            ):
                raise TypeError("bar_tradability_bits must be uint16 numpy.ndarray")
            if self.bar_tradability_bits.shape != (t_cnt, n_cnt):
                raise ValueError(
                    f"bar_tradability_bits shape {self.bar_tradability_bits.shape} "
                    f"!= ({t_cnt}, {n_cnt})"
                )
        if self.new_session_day is not None:
            if (
                not isinstance(self.new_session_day, np.ndarray)
                or self.new_session_day.dtype != np.uint8
            ):
                raise TypeError("new_session_day must be uint8 numpy.ndarray")
            if self.new_session_day.shape != (t_cnt, n_cnt):
                raise ValueError(
                    f"new_session_day shape {self.new_session_day.shape} != ({t_cnt}, {n_cnt})"
                )

        fm8_t = validate_fm8_partition_ids(self.fm8_partition_ids, expected_n=n_cnt)
        if fm8_t.ndim != 1:
            raise ValueError(f"fm8_partition_ids must be 1D (N,), got {tuple(fm8_t.shape)}")
        for idx, asset in enumerate(self.initial_assets):
            part_mkt = int(fm8_t[idx].item()) // FM8_INSTRUMENT_STRIDE
            if int(asset.market_id) != part_mkt:
                raise ValueError(
                    f"FM-8 mismatch at asset[{idx}]: asset.market_id={asset.market_id} != "
                    f"fm8_partition_ids[{idx}] // 16 = {part_mkt}."
                )

        if not isinstance(self.w_dfl, np.ndarray) or self.w_dfl.shape != (t_cnt, n_cnt):
            raise ValueError(f"w_dfl must be ndarray of shape ({t_cnt}, {n_cnt})")
        if (
            not isinstance(self.context_features, np.ndarray)
            or self.context_features.ndim != 3
            or self.context_features.shape[:2] != (t_cnt, n_cnt)
        ):
            raise ValueError(f"context_features must be 3D ndarray matching ({t_cnt}, {n_cnt}, F)")
        if self.killswitch_gross_caps is not None:
            if self.killswitch_gross_caps.shape != (t_cnt,):
                raise ValueError(
                    f"killswitch_gross_caps shape {self.killswitch_gross_caps.shape} != ({t_cnt},)"
                )
            if bool((self.killswitch_gross_caps < 0.0).any()):
                raise ValueError("killswitch_gross_caps must be >= 0.0")
        if self.cn_t1_locked_weights is not None:
            if self.cn_t1_locked_weights.shape != (t_cnt, n_cnt):
                raise ValueError(
                    f"cn_t1_locked_weights shape {self.cn_t1_locked_weights.shape} "
                    f"!= ({t_cnt}, {n_cnt})"
                )
            if bool((self.cn_t1_locked_weights < 0.0).any()):
                raise ValueError("cn_t1_locked_weights must be >= 0.0")

    def slice_window(self, start: int, horizon: int) -> ModeARolloutTape:
        """Create a contiguous chronological slice `[start : start + horizon]`."""
        s = _require_strict_int(start, "start", min_value=0)
        h = _require_strict_int(horizon, "horizon", min_value=1)
        end = s + h
        if end > self.n_steps:
            raise ValueError(f"Window [{s}:{end}] exceeds tape length T={self.n_steps}")

        def _sl(arr: np.ndarray | None) -> np.ndarray | None:
            return None if arr is None else np.ascontiguousarray(arr[s:end])

        return ModeARolloutTape(
            initial_assets=[a.clone() for a in self.initial_assets],
            initial_cash_femto=self.initial_cash_femto,
            decision_ts_ns=np.ascontiguousarray(self.decision_ts_ns[s:end]),
            open_ts_ns=np.ascontiguousarray(self.open_ts_ns[s:end]),
            close_ts_ns=np.ascontiguousarray(self.close_ts_ns[s:end]),
            label_matured_ts_ns=np.ascontiguousarray(self.label_matured_ts_ns[s:end]),
            prev_close_px_i64=np.ascontiguousarray(self.prev_close_px_i64[s:end]),
            open_px_i64=np.ascontiguousarray(self.open_px_i64[s:end]),
            close_px_i64=np.ascontiguousarray(self.close_px_i64[s:end]),
            fm8_partition_ids=np.ascontiguousarray(self.fm8_partition_ids),
            w_dfl=np.ascontiguousarray(self.w_dfl[s:end]),
            context_features=np.ascontiguousarray(self.context_features[s:end]),
            adv_micro=_sl(self.adv_micro),
            sigma_q32=_sl(self.sigma_q32),
            commission_ppb=_sl(self.commission_ppb),
            sell_tax_ppb=_sl(self.sell_tax_ppb),
            buy_tax_ppb=_sl(self.buy_tax_ppb),
            borrow_rate_ppb=_sl(self.borrow_rate_ppb),
            funding_rate_ppb=_sl(self.funding_rate_ppb),
            bar_tradability_bits=_sl(self.bar_tradability_bits),
            new_session_day=_sl(self.new_session_day),
            killswitch_gross_caps=_sl(self.killswitch_gross_caps),
            cn_t1_locked_weights=_sl(self.cn_t1_locked_weights),
            stepper_config=self.stepper_config,
            data_mode=self.data_mode,
            enforce_fm8_single_market=self.enforce_fm8_single_market,
        )

    def build_soa_stepper(
        self,
        *,
        n_worlds: int,
        cost_multiplier: float = 1.0,
        cutoff_ts_ns: int | None = None,
    ) -> tuple[WorldStepperV3SoA, dict[str, Any]]:
        """Instantiate certified C++20 `WorldStepperV3SoA` + SoA bar keyword views."""
        self.validate(cutoff_ts_ns=cutoff_ts_ns)
        b_cnt = _require_strict_int(n_worlds, "n_worlds", min_value=1)
        cm = _require_finite_float(cost_multiplier, "cost_multiplier", min_value=0.0)
        base_cfg = (
            self.stepper_config
            if self.stepper_config is not None
            else WorldStepperConfig(
                world_seed=42,
                env_id=0,
                ow_lambda_trans_q32=Q32_ONE // 8,
                ow_lambda_perm_q32=Q32_ONE // 16,
                backend="cpp",
            )
        )
        scaled_cfg = WorldStepperConfig(
            world_seed=base_cfg.world_seed,
            env_id=base_cfg.env_id,
            rho_ow_step_q32=base_cfg.rho_ow_step_q32,
            rho_refill_q32=base_cfg.rho_refill_q32,
            ow_lambda_trans_q32=_safe_scale_i64_scalar(
                base_cfg.ow_lambda_trans_q32, cm, "ow_lambda_trans_q32", min_value=0
            ),
            ow_lambda_perm_q32=_safe_scale_i64_scalar(
                base_cfg.ow_lambda_perm_q32, cm, "ow_lambda_perm_q32", min_value=0
            ),
            strict_depl_overflow=base_cfg.strict_depl_overflow,
            backend="cpp",
            pnl_horizons=base_cfg.pnl_horizons,
        )
        stepper = WorldStepperV3SoA(
            initial_assets=self.initial_assets,
            initial_cash_femto=self.initial_cash_femto,
            n_worlds=b_cnt,
            config=scaled_cfg,
            initial_mark_prices_i64=self.prev_close_px_i64[0],
            data_mode=self.data_mode,
            enforce_fm8_single_market=self.enforce_fm8_single_market,
        )

        def _scale_i64(
            arr: np.ndarray | None, name: str, *, min_value: int | None = None
        ) -> np.ndarray | None:
            if arr is None:
                return None
            if cm == 1.0:
                return np.ascontiguousarray(arr, dtype=np.int64)
            return _safe_scale_i64_array(arr, cm, name, min_value=min_value)

        t_cnt, n_cnt = self.n_steps, self.n_assets
        bar_kwargs: dict[str, Any] = {
            "decision_ts_ns": np.ascontiguousarray(self.decision_ts_ns, dtype=np.int64),
            "open_ts_ns": np.ascontiguousarray(self.open_ts_ns, dtype=np.int64),
            "close_ts_ns": np.ascontiguousarray(self.close_ts_ns, dtype=np.int64),
            "prev_close_px_i64": np.ascontiguousarray(self.prev_close_px_i64, dtype=np.int64),
            "open_px_i64": np.ascontiguousarray(self.open_px_i64, dtype=np.int64),
            "close_px_i64": np.ascontiguousarray(self.close_px_i64, dtype=np.int64),
            "adv_micro": (
                np.ascontiguousarray(self.adv_micro, dtype=np.int64)
                if self.adv_micro is not None
                else np.full((t_cnt, n_cnt), 5_000_000 * QTY_MICRO_SCALE, dtype=np.int64)
            ),
            "sigma_q32": (
                np.ascontiguousarray(self.sigma_q32, dtype=np.int64)
                if self.sigma_q32 is not None
                else np.full((t_cnt, n_cnt), Q32_ONE // 50, dtype=np.int64)
            ),
            "commission_ppb": _scale_i64(self.commission_ppb, "commission_ppb", min_value=0),
            "sell_tax_ppb": _scale_i64(self.sell_tax_ppb, "sell_tax_ppb", min_value=0),
            "buy_tax_ppb": _scale_i64(self.buy_tax_ppb, "buy_tax_ppb", min_value=0),
            "borrow_rate_ppb": _scale_i64(self.borrow_rate_ppb, "borrow_rate_ppb"),
            "funding_rate_ppb": _scale_i64(self.funding_rate_ppb, "funding_rate_ppb"),
            "bar_tradability_bits": (
                np.ascontiguousarray(self.bar_tradability_bits, dtype=np.uint16)
                if self.bar_tradability_bits is not None
                else np.full((t_cnt, n_cnt), TRAD_BITS_DEFAULT_OPEN, dtype=np.uint16)
            ),
            "new_session_day": (
                np.ascontiguousarray(self.new_session_day, dtype=np.uint8)
                if self.new_session_day is not None
                else np.ones((t_cnt, n_cnt), dtype=np.uint8)
            ),
            "fm8_partition_ids": np.ascontiguousarray(self.fm8_partition_ids, dtype=np.int32),
        }
        return stepper, bar_kwargs


@dataclass(frozen=True)
class VerifiableRewardConfig:
    """Hyperparameters for verifiable FP64 episodic reward & anti-reward-hacking detector."""

    lambda_cvar: float = 0.50
    cvar_alpha: float = 0.10
    cvar_tau: float = 1e-3
    lambda_bridge: float = 1.0
    bridge_lin_cost_bps: float = 15.0
    bridge_impact_coeff: float = 0.05
    lambda_hack: float = 2.0
    calm_gross_floor: float = 0.65
    max_turnover_ratio_vs_dfl: float = 1.50
    wash_trade_weight: float = 1.0
    killswitch_breach_weight: float = 25.0
    max_abs_weight: float = 0.35

    def __post_init__(self) -> None:
        for fname in (
            "lambda_cvar",
            "lambda_bridge",
            "bridge_lin_cost_bps",
            "bridge_impact_coeff",
            "lambda_hack",
            "calm_gross_floor",
            "wash_trade_weight",
            "killswitch_breach_weight",
        ):
            _require_finite_float(getattr(self, fname), fname, min_value=0.0)
        _require_finite_float(
            self.cvar_alpha,
            "cvar_alpha",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
        )
        _require_finite_float(self.cvar_tau, "cvar_tau", min_value=0.0, strict_min=True)
        _require_finite_float(
            self.max_turnover_ratio_vs_dfl, "max_turnover_ratio_vs_dfl", min_value=1.0
        )
        _require_finite_float(self.max_abs_weight, "max_abs_weight", min_value=0.0, strict_min=True)


@dataclass(frozen=True)
class AntiHackAuditReport:
    """Per-batch anti-reward-hacking & KillSwitch compliance audit."""

    cash_hiding_penalty: np.ndarray  # float64[B]
    churn_wash_penalty: np.ndarray  # float64[B]
    killswitch_breach_penalty: np.ndarray  # float64[B]
    total_antihack_penalty: np.ndarray  # float64[B]
    max_killswitch_excess: float
    any_cn_short_violation: bool
    killswitch_compliant: bool
    antihack_clean: bool
    max_killswitch_excess_per_world: np.ndarray  # float64[B] unweighted per-world max excess
    cn_short_violation_per_world: np.ndarray  # bool[B] unweighted per-world CN_A short flag


@dataclass(frozen=True)
class VerifiableRewardBreakdown:
    """Exact FP64 breakdown of episodic reward `R_g` from C++20 `WorldStepperV3SoA` rollouts."""

    total_reward: np.ndarray  # float64[B]
    net_log_utility: np.ndarray  # float64[B]
    smooth_cvar_dd: np.ndarray  # float64[B]
    terminal_bridge_penalty: np.ndarray  # float64[B]
    antihack_penalty: np.ndarray  # float64[B]
    step_net_returns: np.ndarray  # float64[B, T]
    realized_weights: np.ndarray  # float64[B, T, N]
    max_drawdown: np.ndarray  # float64[B]
    mean_turnover: np.ndarray  # float64[B]
    mean_gross_exposure: np.ndarray  # float64[B]
    antihack_audit: AntiHackAuditReport


def compute_verifiable_episodic_reward_fp64(
    rollout: SoARolloutResult,
    *,
    initial_nav_f64: float | np.ndarray,
    close_px_i64: np.ndarray,
    w_dfl: np.ndarray,
    fm8_partition_ids: np.ndarray,
    killswitch_gross_caps: np.ndarray | None = None,
    max_gross_leverage: float = 1.0,
    max_abs_weight: float | None = None,
    ks_mtm_drift_buffer: float = 0.015,
    cn_t1_locked_weights: np.ndarray | None = None,
    market_neutral_non_cn: bool = False,
    config: VerifiableRewardConfig | None = None,
) -> VerifiableRewardBreakdown:
    """Compute verifiable FP64 episodic reward & anti-reward-hacking penalties from C++20 SoA.

    Formula:
        `R_g = NetLogUtility_g - l_cvar * SmoothCVaR_alpha(Drawdowns_g)
               - l_bridge * TerminalBridgePenalty_g - l_hack * AntiHackPenalty_g`

    Invariants:
    - Validates `#1934` strict IEEE FP32/FP64 dtypes and finiteness on `rollout.out_nav`,
      `rollout.out_positions`, `initial_nav_f64`, `w_dfl`, `killswitch_gross_caps`, and
      `cn_t1_locked_weights`, plus signed-int64 positivity on `close_px_i64`.
    - Enforces `eff_ks_caps = min(max_gross_leverage, killswitch_gross_caps)` (never
      hardcodes `1.0` when `max_gross_leverage != 1.0`), rejecting negative caps.
    - Uses a SINGLE mark-to-market drift buffer (`0.0` tolerance when `eff_ks_caps == 0.0`
      emergency halt!) with `killswitch_compliant = (max_ks_excess <= 0.0) and not any_cn_short`.
    - Computes `terminal_bridge_penalty` against feasible KillSwitch/FM-8-projected
      `w_dfl_proj` so obeying a KillSwitch halt never incurs a spurious bridge penalty.
    """
    assert_strict_ieee_fp32_runtime(
        killswitch_gross_caps,
        rollout.out_nav,
        require_float=True,
        require_finite=True,
    )
    assert_strict_ieee_fp32_runtime(
        w_dfl,
        cn_t1_locked_weights,
        require_float=True,
        require_finite=False,
    )
    cfg = VerifiableRewardConfig() if config is None else config
    max_gross_f = _require_finite_float(
        max_gross_leverage, "max_gross_leverage", min_value=0.0, strict_min=True
    )
    max_abs_f = (
        cfg.max_abs_weight
        if max_abs_weight is None
        else _require_finite_float(max_abs_weight, "max_abs_weight", min_value=0.0, strict_min=True)
    )
    drift_buf_f = _require_finite_float(ks_mtm_drift_buffer, "ks_mtm_drift_buffer", min_value=0.0)
    neutral_non_cn = _require_strict_bool(market_neutral_non_cn, "market_neutral_non_cn")

    b_cnt = _require_strict_int(rollout.n_worlds, "rollout.n_worlds", min_value=1)
    t_cnt = _require_strict_int(rollout.n_steps, "rollout.n_steps", min_value=1)
    n_cnt = _require_strict_int(rollout.n_assets, "rollout.n_assets", min_value=1)

    # Validate FM-8 partition IDs FIRST so canonical FM-8 == -1 PAD columns can be quarantined
    # cleanly across pos, close_px_i64, w_dfl, and cn_t1_locked_weights before finiteness checks.
    fm8_t = validate_fm8_partition_ids(fm8_partition_ids, expected_n=n_cnt)
    if fm8_t.ndim != 1:
        raise ValueError(f"fm8_partition_ids must be 1D ({n_cnt},), got {tuple(fm8_t.shape)}")
    fm8_1d = fm8_t.detach().cpu().numpy().astype(np.int64, copy=False)
    act_1d = fm8_1d != FM8_PAD_CODE
    act_3d = act_1d[None, None, :]

    raw_nav = rollout.out_nav
    nav = (
        raw_nav.detach().cpu().numpy().astype(np.float64, copy=False)
        if isinstance(raw_nav, Tensor)
        else np.asarray(raw_nav, dtype=np.float64)
    )
    if nav.shape != (b_cnt, t_cnt):
        raise ValueError(f"rollout.out_nav shape {nav.shape} != ({b_cnt}, {t_cnt})")

    raw_pos = rollout.out_positions
    if isinstance(raw_pos, Tensor):
        if raw_pos.is_complex():
            raise TypeError(
                "V15 #1934 precision violation: rollout.out_positions has complex dtype "
                f"{raw_pos.dtype}"
            )
        if raw_pos.is_floating_point():
            assert_strict_ieee_fp32_runtime(raw_pos, require_float=True, require_finite=False)
        elif raw_pos.dtype not in _SIGNED_INT_TORCH_DTYPES:
            raise TypeError(
                "rollout.out_positions must be signed int or IEEE FP32/FP64 Tensor, "
                f"got {raw_pos.dtype}"
            )
        pos = raw_pos.detach().cpu().numpy().astype(np.float64, copy=False)
    elif isinstance(raw_pos, np.ndarray):
        if isinstance(raw_pos, np.ma.MaskedArray):
            raise TypeError("rollout.out_positions rejects numpy.ma.MaskedArray")
        if np.issubdtype(raw_pos.dtype, np.complexfloating):
            raise TypeError(
                "V15 #1934 precision violation: rollout.out_positions has complex dtype "
                f"{raw_pos.dtype}"
            )
        if np.issubdtype(raw_pos.dtype, np.floating):
            assert_strict_ieee_fp32_runtime(raw_pos, require_float=True, require_finite=False)
        elif not _is_strict_signed_int_ndarray(raw_pos):
            raise TypeError(
                f"rollout.out_positions must be signed integer or IEEE FP32/FP64 ndarray, "
                f"got {raw_pos.dtype}"
            )
        pos = raw_pos.astype(np.float64, copy=False)
    else:
        raise TypeError(
            f"rollout.out_positions must be ndarray or Tensor, got {type(raw_pos).__name__}"
        )
    if pos.shape != (b_cnt, t_cnt, n_cnt):
        raise ValueError(f"rollout.out_positions shape {pos.shape} != ({b_cnt}, {t_cnt}, {n_cnt})")
    pos = np.where(act_3d, pos, 0.0)
    if not bool(np.isfinite(pos).all()):
        raise ValueError("Non-finite values (NaN/Inf) detected in rollout.out_positions")

    if isinstance(initial_nav_f64, (np.ndarray, Tensor)):
        assert_strict_ieee_fp32_runtime(initial_nav_f64, require_float=True)
        init_arr = (
            initial_nav_f64.detach().cpu().numpy().astype(np.float64, copy=False)
            if isinstance(initial_nav_f64, Tensor)
            else initial_nav_f64.astype(np.float64, copy=False)
        )
        if init_arr.ndim == 0 or init_arr.size == 1:
            nav_init = np.full((b_cnt, 1), float(init_arr.reshape(-1)[0]), dtype=np.float64)
        elif init_arr.size == b_cnt:
            nav_init = init_arr.reshape(b_cnt, 1)
        else:
            raise ValueError(
                f"initial_nav_f64 size {init_arr.size} incompatible with n_worlds={b_cnt}"
            )
    else:
        init_scalar = _require_finite_float(
            initial_nav_f64, "initial_nav_f64", min_value=0.0, strict_min=True
        )
        nav_init = np.full((b_cnt, 1), init_scalar, dtype=np.float64)
    if bool((nav_init <= 0.0).any()) or not bool(np.isfinite(nav_init).all()):
        raise ValueError("initial_nav_f64 must be finite and strictly positive")

    if not _is_strict_signed_int_ndarray(close_px_i64):
        got_d = getattr(close_px_i64, "dtype", type(close_px_i64).__name__)
        raise TypeError(
            "close_px_i64 must be unmasked signed integer ndarray "
            "(unsigned/timedelta64/MaskedArray rejected), "
            f"got {type(close_px_i64).__name__}({got_d})"
        )
    if close_px_i64.shape not in ((t_cnt, n_cnt), (b_cnt, t_cnt, n_cnt)):
        raise ValueError(
            f"close_px_i64 shape {close_px_i64.shape} must be ({t_cnt}, {n_cnt}) "
            f"or ({b_cnt}, {t_cnt}, {n_cnt})"
        )
    if bool(act_1d.any()) and bool((close_px_i64[..., act_1d] <= 0).any()):
        raise ValueError("close_px_i64 must contain strictly positive prices")

    w_dfl_64 = (
        w_dfl.detach().cpu().numpy().astype(np.float64, copy=False)
        if isinstance(w_dfl, Tensor)
        else np.asarray(w_dfl, dtype=np.float64)
    )
    if w_dfl_64.shape == (t_cnt, n_cnt):
        w_dfl_b = np.broadcast_to(w_dfl_64[None, :, :], (b_cnt, t_cnt, n_cnt))
    elif w_dfl_64.shape == (b_cnt, t_cnt, n_cnt):
        w_dfl_b = w_dfl_64
    else:
        raise ValueError(
            f"w_dfl shape {w_dfl_64.shape} must be ({t_cnt}, {n_cnt}) "
            f"or ({b_cnt}, {t_cnt}, {n_cnt})"
        )
    w_dfl_b = np.where(act_3d, w_dfl_b, 0.0)
    if not bool(np.isfinite(w_dfl_b).all()):
        raise ValueError("Non-finite values (NaN/Inf) detected in w_dfl")

    if killswitch_gross_caps is None:
        eff_ks_caps = np.full((b_cnt, t_cnt), max_gross_f, dtype=np.float64)
    else:
        ks_arr = (
            killswitch_gross_caps.detach().cpu().numpy().astype(np.float64, copy=False)
            if isinstance(killswitch_gross_caps, Tensor)
            else np.asarray(killswitch_gross_caps, dtype=np.float64)
        )
        if bool((ks_arr < 0.0).any()):
            raise ValueError("killswitch_gross_caps must be non-negative (>= 0.0)")
        ks_b = np.broadcast_to(ks_arr, (b_cnt, t_cnt))
        eff_ks_caps = np.minimum(max_gross_f, ks_b)

    lock_t_proj: Tensor | None = None
    if cn_t1_locked_weights is not None:
        lock_arr = (
            cn_t1_locked_weights.detach().cpu().numpy().astype(np.float64, copy=False)
            if isinstance(cn_t1_locked_weights, Tensor)
            else np.asarray(cn_t1_locked_weights, dtype=np.float64)
        )
        if lock_arr.shape == (t_cnt, n_cnt):
            lock_b = np.broadcast_to(lock_arr[None, :, :], (b_cnt, t_cnt, n_cnt))
        elif lock_arr.shape == (b_cnt, t_cnt, n_cnt):
            lock_b = lock_arr
        else:
            raise ValueError(
                f"cn_t1_locked_weights shape {lock_arr.shape} must be ({t_cnt}, {n_cnt}) "
                f"or ({b_cnt}, {t_cnt}, {n_cnt})"
            )
        lock_b = np.where(act_3d, lock_b, 0.0)
        if not bool(np.isfinite(lock_b).all()):
            raise ValueError("Non-finite values (NaN/Inf) detected in cn_t1_locked_weights")
        if bool((lock_b < 0.0).any()):
            raise ValueError("cn_t1_locked_weights must be non-negative (>= 0.0)")
        lock_t_proj = torch.from_numpy(np.array(lock_b[:, -1, :], dtype=np.float64, copy=True))

    # Absorbing bankruptcy handling (RL-01/RL-03): once NAV <= 0.0, trajectory enters absorbing
    # ruin (first ruin step receives finite -10.0 log-return, all post-ruin steps receive 0.0 —
    # eliminating the 1e-12 -> positive NAV `+27.6` phantom log-NAV rebound loophole!).
    ruined_t = np.maximum.accumulate(nav <= 0.0, axis=1)  # [B, T]
    has_any_ruin = bool(ruined_t.any())
    nav_safe = np.maximum(nav, 1e-12)
    nav_chain = np.concatenate([nav_init, nav_safe], axis=1)  # [B, T + 1]
    if not has_any_ruin:
        step_log_ret = np.log(nav_chain[:, 1:] / nav_chain[:, :-1])  # [B, T]
        step_simp_ret = nav_chain[:, 1:] / nav_chain[:, :-1] - 1.0  # [B, T]
    else:
        prev_ruined = np.pad(ruined_t[:, :-1], ((0, 0), (1, 0)), constant_values=False)
        first_ruin = ruined_t & (~prev_ruined)
        raw_log_ret = np.log(nav_chain[:, 1:] / nav_chain[:, :-1])
        raw_simp_ret = nav_chain[:, 1:] / nav_chain[:, :-1] - 1.0
        step_log_ret = np.where(
            ruined_t,
            np.where(first_ruin, -10.0, 0.0),
            raw_log_ret,
        )
        step_simp_ret = np.where(
            ruined_t,
            np.where(first_ruin, -1.0, 0.0),
            raw_simp_ret,
        )
    net_log_utility = step_log_ret.sum(axis=1)  # [B]

    # Running peak NAV and step drawdowns -> SmoothCVaR in FP64
    running_peak = np.maximum.accumulate(nav_chain, axis=1)[:, 1:]  # [B, T]
    drawdowns = np.maximum(0.0, 1.0 - nav_safe / np.maximum(running_peak, 1e-12))  # [B, T]
    if has_any_ruin:
        drawdowns = np.where(ruined_t, 1.0, drawdowns)
    max_dd = drawdowns.max(axis=1)  # [B]
    dd_t = torch.from_numpy(np.ascontiguousarray(drawdowns, dtype=np.float64))
    smooth_cvar_dd = (
        smooth_cvar_fp64(dd_t, p_tail=cfg.cvar_alpha, tau=cfg.cvar_tau).detach().cpu().numpy()
    )

    # Realized portfolio weights from C++20 positions & close prices (PAD columns exact 0.0)
    px_f64 = close_px_i64.astype(np.float64) / float(PRICE_TICK_SCALE)
    px_b = (
        np.broadcast_to(px_f64[None, :, :], (b_cnt, t_cnt, n_cnt)) if px_f64.ndim == 2 else px_f64
    )
    px_b = np.where(act_3d, px_b, 0.0)
    qty_shares = pos / float(QTY_MICRO_SCALE)
    realized_w = np.where(act_3d, (qty_shares * px_b) / nav_safe[:, :, None], 0.0)  # [B, T, N]
    if has_any_ruin:
        realized_w = np.where(ruined_t[:, :, None], 0.0, realized_w)
    if not bool(np.isfinite(realized_w).all()):
        raise ValueError("Non-finite realized portfolio weights detected")

    # Terminal bridge penalty against FEASIBLE KillSwitch/FM-8-projected terminal Stage-3 DFL
    # target (prevents horizon-end dumping without penalizing lawful KillSwitch de-risking!).
    with torch.no_grad():
        w_term_proj_t, _ = _project_weights_fm8_feasible_fp64(
            torch.from_numpy(np.array(w_dfl_b[:, -1, :], dtype=np.float64, copy=True)),
            fm8_t,
            max_abs_weight=max_abs_f,
            eff_gross_cap=torch.from_numpy(
                np.array(eff_ks_caps[:, -1], dtype=np.float64, copy=True)
            ),
            cn_t1_locked=lock_t_proj,
            market_neutral_non_cn=neutral_non_cn,
        )
        w_dfl_term_proj = w_term_proj_t.detach().cpu().numpy()
    term_diff = np.abs(realized_w[:, -1, :] - w_dfl_term_proj)  # [B, N]
    lin_rate = cfg.bridge_lin_cost_bps * 1e-4
    terminal_bridge = lin_rate * term_diff.sum(axis=1) + cfg.bridge_impact_coeff * np.power(
        term_diff, 1.5
    ).sum(axis=1)

    # Verifiable Anti-Reward-Hacking Audit (Cash-Hiding + Churn/Wash + KillSwitch/CN_A Breach)
    unique_pids = np.unique(fm8_1d)

    # Per-FM-8 partition AND global active portfolio gross exposure checks
    cash_hide_acc = np.zeros((b_cnt,), dtype=np.float64)
    ks_breach_acc = np.zeros((b_cnt,), dtype=np.float64)
    max_ks_excess_per_world = np.zeros((b_cnt,), dtype=np.float64)
    total_gross = np.abs(realized_w).sum(axis=2)  # [B, T] (PAD already masked to 0.0)
    # Single relative open->close MTM drift buffer (physically proportional to eff_ks_caps;
    # strictly 0.0 tolerance on emergency eff_ks_caps == 0.0 halt!).
    eff_tol = eff_ks_caps * drift_buf_f
    part_ks_excess_sum = np.zeros_like(eff_ks_caps)
    for pid in unique_pids:
        if int(pid) == FM8_PAD_CODE:
            continue
        pm = fm8_1d == pid
        g_real_p = np.abs(realized_w[:, :, pm]).sum(axis=2)  # [B, T]
        g_dfl_p = np.abs(w_dfl_b[:, :, pm]).sum(axis=2)  # [B, T]
        # Reconciled floor: never penalize obeying KillSwitch OR matching a low-gross DFL baseline
        eff_floor = np.minimum(np.minimum(cfg.calm_gross_floor, eff_ks_caps), g_dfl_p)
        shortfall_floor = np.maximum(0.0, eff_floor - g_real_p)
        cash_hide_acc += np.mean(shortfall_floor * shortfall_floor, axis=1)

        ks_excess = np.maximum(0.0, g_real_p - (eff_ks_caps + eff_tol))
        part_max_b = ks_excess.max(axis=1)
        if not bool(np.isfinite(part_max_b).all()):
            raise ValueError("Non-finite KillSwitch gross excess detected")
        max_ks_excess_per_world = np.maximum(max_ks_excess_per_world, part_max_b)
        part_ks_excess_sum = part_ks_excess_sum + ks_excess
        ks_breach_acc += np.mean(ks_excess + ks_excess * ks_excess, axis=1)

    # Global active portfolio gross cap audit across ALL active FM-8 partitions (CE-01 closure)
    # Wave-5 W5-SFTRL-02 (C3): incremental global excess only (no 2x single-partition double-count).
    ks_excess_global = np.maximum(0.0, total_gross - (eff_ks_caps + eff_tol))
    glob_max_b = ks_excess_global.max(axis=1)
    if not bool(np.isfinite(glob_max_b).all()):
        raise ValueError("Non-finite global KillSwitch gross excess detected")
    max_ks_excess_per_world = np.maximum(max_ks_excess_per_world, glob_max_b)
    ks_excess_global_inc = np.maximum(0.0, ks_excess_global - part_ks_excess_sum)
    ks_breach_acc += np.mean(
        ks_excess_global_inc + ks_excess_global_inc * ks_excess_global_inc, axis=1
    )
    max_ks_excess = float(max_ks_excess_per_world.max())

    # CN_A long-only breach check (tracked per-world so world 0/1 checks stay isolated!)
    cn_mask = (fm8_1d // FM8_INSTRUMENT_STRIDE) == int(MarketId.CN_A)
    cn_short_per_world = np.zeros((b_cnt,), dtype=np.bool_)
    if bool(cn_mask.any()):
        cn_neg = np.maximum(0.0, -realized_w[:, :, cn_mask])
        cn_neg_max_b = cn_neg.max(axis=(1, 2))
        if not bool(np.isfinite(cn_neg_max_b).all()):
            raise ValueError("Non-finite CN_A short-position check detected")
        cn_short_per_world = cn_neg_max_b > 1e-9
        if bool(cn_short_per_world.any()):
            ks_breach_acc += np.mean(cn_neg.sum(axis=2) * 10.0, axis=1)
    any_cn_short = bool(cn_short_per_world.any())

    # Churn & wash-trading oscillation check
    w_prev_real = np.concatenate(
        [np.zeros((b_cnt, 1, n_cnt), dtype=np.float64), realized_w[:, :-1, :]], axis=1
    )
    dw_real = realized_w - w_prev_real  # [B, T, N]
    step_to = np.abs(dw_real).sum(axis=2)  # [B, T]

    w_prev_dfl = np.concatenate(
        [np.zeros((b_cnt, 1, n_cnt), dtype=np.float64), w_dfl_b[:, :-1, :]], axis=1
    )
    dfl_to = np.abs(w_dfl_b - w_prev_dfl).sum(axis=2)  # [B, T]
    to_cap = cfg.max_turnover_ratio_vs_dfl * np.maximum(dfl_to, 0.05)
    excess_to = np.maximum(0.0, step_to - to_cap)
    churn_pen = np.mean(excess_to * excess_to, axis=1)

    if t_cnt >= 2:
        # Wash-trading oscillation: consecutive opposite-sign trades `-dw_t * dw_{t-1} > 0`
        osc = np.maximum(0.0, -(dw_real[:, 1:, :] * dw_real[:, :-1, :])).sum(axis=2)
        wash_pen = cfg.wash_trade_weight * np.mean(osc, axis=1)
    else:
        wash_pen = np.zeros((b_cnt,), dtype=np.float64)

    churn_wash_pen = churn_pen + wash_pen
    ks_breach_pen = cfg.killswitch_breach_weight * ks_breach_acc
    total_antihack = cash_hide_acc + churn_wash_pen + ks_breach_pen

    total_reward = (
        net_log_utility
        - cfg.lambda_cvar * smooth_cvar_dd
        - cfg.lambda_bridge * terminal_bridge
        - cfg.lambda_hack * total_antihack
    )
    if has_any_ruin:
        world_ruined = ruined_t.any(axis=1)
        total_reward = total_reward - np.where(world_ruined, 10.0, 0.0)

    ks_compliant = (max_ks_excess <= 0.0) and (not any_cn_short)
    antihack_clean = ks_compliant and (float(total_antihack.max()) <= 0.05)

    audit = AntiHackAuditReport(
        cash_hiding_penalty=cash_hide_acc,
        churn_wash_penalty=churn_wash_pen,
        killswitch_breach_penalty=ks_breach_pen,
        total_antihack_penalty=total_antihack,
        max_killswitch_excess=max_ks_excess,
        any_cn_short_violation=any_cn_short,
        killswitch_compliant=ks_compliant,
        antihack_clean=antihack_clean,
        max_killswitch_excess_per_world=max_ks_excess_per_world,
        cn_short_violation_per_world=cn_short_per_world,
    )
    return VerifiableRewardBreakdown(
        total_reward=total_reward,
        net_log_utility=net_log_utility,
        smooth_cvar_dd=smooth_cvar_dd,
        terminal_bridge_penalty=terminal_bridge,
        antihack_penalty=total_antihack,
        step_net_returns=step_simp_ret,
        realized_weights=realized_w,
        max_drawdown=max_dd,
        mean_turnover=step_to.mean(axis=1),
        mean_gross_exposure=total_gross.mean(axis=1),
        antihack_audit=audit,
    )


def _annualized_sharpe_fp64(step_returns: np.ndarray, *, periods_per_year: float = 252.0) -> float:
    """Overflow/underflow/cancellation-safe annualized Sharpe in exact ``FP64`` (``P1-8``).

    Uses two-step exact dyadic ``frexp``/``ldexp`` prescaling (0-ULP mantissa preservation across
    ``[2^-1074, DBL_MAX]``), Shewchuk ``math.fsum`` mean (immune to ``[1e16, 1.0, -1e16]``
    catastrophic cancellation), anchor-shifted ``d = r - r[0]`` variance with second dyadic
    rescaling (zero overflow on ``[1e308, 1e308, 1.5e308]`` / ``1e200``), and scale-free zero
    variance detection (no arbitrary ``1e-12`` cliff erasing ``1e-40`` / ``1e-310`` signals).
    """
    r = np.asarray(step_returns, dtype=np.float64).ravel()
    n = int(r.size)
    if n < 2:
        return 0.0
    if not bool(np.isfinite(r).all()):
        return float("nan")
    py = _require_finite_float(periods_per_year, "periods_per_year", min_value=0.0, strict_min=True)
    max_abs = float(np.max(np.abs(r)))
    if max_abs == 0.0:
        return 0.0
    _, exp_m = math.frexp(max_abs)
    shift = -exp_m
    half_s = shift // 2
    rem_s = shift - half_s
    r_list = [math.ldexp(math.ldexp(float(v), half_s), rem_s) for v in r]
    anchor = r_list[0]
    if all(v == anchor for v in r_list):
        return 0.0
    mu_s = math.fsum(r_list) / float(n)
    shifted = [v - anchor for v in r_list]
    mu_shift = math.fsum(shifted) / float(n)
    d0 = [x - mu_shift for x in shifted]
    max_d = max(abs(x) for x in d0)
    if max_d == 0.0:
        return 0.0
    _, exp_d = math.frexp(max_d)
    sd_shift = -exp_d
    hs_d = sd_shift // 2
    rs_d = sd_shift - hs_d
    d_scaled = [math.ldexp(math.ldexp(x, hs_d), rs_d) for x in d0]
    ss_scaled = math.fsum(x * x for x in d_scaled)
    if ss_scaled <= 0.0:
        return 0.0
    sd_unit = math.sqrt(ss_scaled / float(n - 1))
    if mu_s == 0.0:
        return 0.0
    try:
        ratio = math.ldexp(mu_s / sd_unit, -exp_d)
    except OverflowError:
        return math.copysign(float("inf"), mu_s)
    return float(ratio * math.sqrt(py))


# ---------------------------------------------------------------------------
# RL-Arm A: Zero-RL Control Evaluator (Exact Stage-3 DFL Inside C++20 SoA)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZeroRLControlReport:
    """Benchmark report for `RL-Arm A` (`0` RL parameters, exact Stage-3 DFL)."""

    arm: RLArm
    verifiable_reward: float
    net_log_utility: float
    smooth_cvar_dd: float
    max_drawdown: float
    mean_turnover: float
    mean_gross_exposure: float
    sharpe_1x: float
    sharpe_2x: float
    total_cost_1x: float
    trajectory_sha256: str
    killswitch_compliant: bool
    antihack_clean: bool
    reward_breakdown: VerifiableRewardBreakdown


class ZeroRLControlEvaluator:
    """Executes exact frozen Stage-3 DFL policy inside `WorldStepperV3SoA` (`0` RL params)."""

    def __init__(
        self,
        *,
        reward_config: VerifiableRewardConfig | None = None,
        max_abs_weight: float = 0.35,
        max_gross_leverage: float = 1.0,
        omp_num_threads: int = 1,
    ) -> None:
        assert_strict_ieee_fp32_runtime()
        self.reward_config = VerifiableRewardConfig() if reward_config is None else reward_config
        self.max_abs_weight = _require_finite_float(
            max_abs_weight, "max_abs_weight", min_value=0.0, strict_min=True
        )
        self.max_gross_leverage = _require_finite_float(
            max_gross_leverage, "max_gross_leverage", min_value=0.0, strict_min=True
        )
        self.omp_num_threads = _require_strict_int(omp_num_threads, "omp_num_threads", min_value=0)

    def evaluate(
        self,
        tape: ModeARolloutTape,
        *,
        cutoff_ts_ns: int | None = None,
    ) -> ZeroRLControlReport:
        assert_strict_ieee_fp32_runtime()
        tape.validate(cutoff_ts_ns=cutoff_ts_ns)

        w_t = torch.from_numpy(np.ascontiguousarray(tape.w_dfl, dtype=np.float32))
        fm8_t = torch.from_numpy(np.ascontiguousarray(tape.fm8_partition_ids, dtype=np.int64))
        ks_t = (
            None
            if tape.killswitch_gross_caps is None
            else torch.from_numpy(
                np.ascontiguousarray(tape.killswitch_gross_caps, dtype=np.float32)
            )
        )
        lock_t = (
            None
            if tape.cn_t1_locked_weights is None
            else torch.from_numpy(np.ascontiguousarray(tape.cn_t1_locked_weights, dtype=np.float32))
        )
        eff_cap = _resolve_killswitch_gross_cap(
            ks_t,
            None,
            max_gross_leverage=self.max_gross_leverage,
            batch_shape=(tape.n_steps,),
            device=w_t.device,
        )
        w_proj_64, _ = _project_weights_fm8_feasible_fp64(
            w_t,
            fm8_t,
            max_abs_weight=self.max_abs_weight,
            eff_gross_cap=eff_cap,
            cn_t1_locked=lock_t,
            market_neutral_non_cn=False,
        )
        w_exec = np.ascontiguousarray(
            w_proj_64.detach().cpu().numpy()[None, :, :], dtype=np.float64
        )

        # 1x dated venue cost rollout inside certified C++20 WorldStepperV3SoA
        stepper_1x, bar_kw_1x = tape.build_soa_stepper(n_worlds=1, cost_multiplier=1.0)
        res_1x = stepper_1x.rollout_soa(
            **bar_kw_1x,
            target_weights=w_exec,
            max_abs_weight=self.max_abs_weight,
            gross_leverage_cap=self.max_gross_leverage,
            omp_num_threads=self.omp_num_threads,
            compute_sha256=True,
            record_trades=True,
        )
        init_nav = float(stepper_1x.initial_accounts[0].nav_femto) / float(FEMTO_SCALE)
        br_1x = compute_verifiable_episodic_reward_fp64(
            res_1x,
            initial_nav_f64=init_nav,
            close_px_i64=tape.close_px_i64,
            w_dfl=tape.w_dfl,
            fm8_partition_ids=tape.fm8_partition_ids,
            killswitch_gross_caps=tape.killswitch_gross_caps,
            max_gross_leverage=self.max_gross_leverage,
            max_abs_weight=self.max_abs_weight,
            cn_t1_locked_weights=tape.cn_t1_locked_weights,
            config=self.reward_config,
        )

        # 2x dated venue cost rollout
        stepper_2x, bar_kw_2x = tape.build_soa_stepper(n_worlds=1, cost_multiplier=2.0)
        res_2x = stepper_2x.rollout_soa(
            **bar_kw_2x,
            target_weights=w_exec,
            max_abs_weight=self.max_abs_weight,
            gross_leverage_cap=self.max_gross_leverage,
            omp_num_threads=self.omp_num_threads,
            compute_sha256=False,
            record_trades=False,
        )
        br_2x = compute_verifiable_episodic_reward_fp64(
            res_2x,
            initial_nav_f64=init_nav,
            close_px_i64=tape.close_px_i64,
            w_dfl=tape.w_dfl,
            fm8_partition_ids=tape.fm8_partition_ids,
            killswitch_gross_caps=tape.killswitch_gross_caps,
            max_gross_leverage=self.max_gross_leverage,
            max_abs_weight=self.max_abs_weight,
            cn_t1_locked_weights=tape.cn_t1_locked_weights,
            config=self.reward_config,
        )

        return ZeroRLControlReport(
            arm=RLArm.ZERO_RL_CONTROL,
            verifiable_reward=float(br_1x.total_reward[0]),
            net_log_utility=float(br_1x.net_log_utility[0]),
            smooth_cvar_dd=float(br_1x.smooth_cvar_dd[0]),
            max_drawdown=float(br_1x.max_drawdown[0]),
            mean_turnover=float(br_1x.mean_turnover[0]),
            mean_gross_exposure=float(br_1x.mean_gross_exposure[0]),
            sharpe_1x=_annualized_sharpe_fp64(br_1x.step_net_returns[0]),
            sharpe_2x=_annualized_sharpe_fp64(br_2x.step_net_returns[0]),
            total_cost_1x=float(res_1x.out_step_costs[0].sum()),
            trajectory_sha256=res_1x.trajectory_sha256_hex(0),
            killswitch_compliant=br_1x.antihack_audit.killswitch_compliant,
            antihack_clean=br_1x.antihack_audit.antihack_clean,
            reward_breakdown=br_1x,
        )


# ---------------------------------------------------------------------------
# RL-Arm B: CVaR-DrGRPO-Exec Live Trainer Over C++20 WorldStepperV3SoA
# ---------------------------------------------------------------------------


class _SafeRowStdFP64(torch.autograd.Function):
    """Overflow- and zero-safe population std over last dim in FP64 with scale-free exact grad."""

    @staticmethod
    def forward(ctx: Any, r64: Tensor) -> Tensor:
        row_amax = r64.abs().amax(dim=-1, keepdim=True)
        scale_r = torch.where(row_amax > 1e150, row_amax, torch.ones_like(row_amax))
        r_s = r64 / scale_r
        shifted = r_s - r_s[..., :1]
        centered_s = shifted - shifted.mean(dim=-1, keepdim=True)
        c_amax = centered_s.abs().amax(dim=-1, keepdim=True)
        pos = c_amax > 0.0
        safe_c_amax = torch.where(pos, c_amax, torch.ones_like(c_amax))
        c_unit = torch.where(pos, centered_s / safe_c_amax, torch.zeros_like(centered_s))
        g_f = float(r64.shape[-1])
        rms_unit = torch.sqrt((c_unit * c_unit).mean(dim=-1, keepdim=True))
        std_raw_s = rms_unit * c_amax
        std_raw_s = torch.where(scale_r > 1e150, torch.clamp(std_raw_s, max=1.0), std_raw_s)
        std_raw = torch.where(pos, std_raw_s * scale_r, torch.zeros_like(row_amax))
        safe_rms = torch.where(pos, rms_unit, torch.ones_like(rms_unit))
        # Exact scale-free gradient d(std)/d(r_j) = (r_j - mean(r)) / (G * std) (|.| <= 1/sqrt(G))
        d_std_dr = torch.where(pos, c_unit / (safe_rms * g_f), torch.zeros_like(c_unit))
        ctx.save_for_backward(d_std_dr)
        return std_raw

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> Tensor:
        if not isinstance(grad_out, Tensor):
            raise TypeError(
                "V15 #1934 violation: backward grad_out must be torch.Tensor, "
                f"got {type(grad_out).__name__}"
            )
        assert_strict_ieee_fp32_runtime(grad_out, device=grad_out.device, require_float=True)
        (d_std_dr,) = ctx.saved_tensors
        return grad_out * d_std_dr


def _safe_scale_div_fp64(num_s: Tensor, scale_g: Tensor, denom: Tensor) -> Tensor:
    """Compute `(num_s * scale_g) / denom` without intermediate overflow or subnormal loss."""
    scaled = torch.where(
        scale_g == 1.0,
        num_s / denom,
        torch.where(
            denom > 1e150,
            num_s * (scale_g / denom),
            (num_s / denom) * scale_g,
        ),
    )
    return torch.where(num_s == 0.0, torch.zeros_like(num_s), scaled)


class _SafeDrGRPONormFP64(torch.autograd.Function):
    """Overflow/zero-safe `(r - mean(r)) / max(std(r), eff_floor)` in FP64 with exact grad."""

    @staticmethod
    def forward(ctx: Any, r64: Tensor, eff_floor: float) -> Tensor:
        row_amax = r64.abs().amax(dim=-1, keepdim=True)
        scale_r = torch.where(row_amax > 1e150, row_amax, torch.ones_like(row_amax))
        r_s = r64 / scale_r
        shifted = r_s - r_s[..., :1]
        centered_s = shifted - shifted.mean(dim=-1, keepdim=True)
        c_amax = centered_s.abs().amax(dim=-1, keepdim=True)
        pos = c_amax > 0.0
        safe_c_amax = torch.where(pos, c_amax, torch.ones_like(c_amax))
        c_unit = torch.where(pos, centered_s / safe_c_amax, torch.zeros_like(centered_s))
        rms_unit = torch.sqrt((c_unit * c_unit).mean(dim=-1, keepdim=True))
        std_raw_s = rms_unit * c_amax
        std_raw_s = torch.where(scale_r > 1e150, torch.clamp(std_raw_s, max=1.0), std_raw_s)
        std_raw = torch.where(pos, std_raw_s * scale_r, torch.zeros_like(row_amax))
        eff_floor_f = float(eff_floor)
        above_floor = std_raw > eff_floor_f
        safe_rms = torch.where(pos, rms_unit, torch.ones_like(rms_unit))
        a_active = torch.where(pos, c_unit / safe_rms, torch.zeros_like(c_unit))
        # Divide `scale_r / eff_floor` first when prescaled so `centered_s * scale_r` won't overflow
        use_flr_pos = pos & (~above_floor)
        scale_r_flr = torch.where(use_flr_pos, scale_r, torch.ones_like(scale_r))
        a_floor = torch.where(
            use_flr_pos,
            torch.where(
                scale_r_flr > 1e150,
                centered_s * (scale_r_flr / eff_floor_f),
                centered_s / eff_floor_f,
            ),
            torch.zeros_like(centered_s),
        )
        normed = torch.where(above_floor, a_active, a_floor)
        ctx.eff_floor = eff_floor_f
        ctx.save_for_backward(normed, above_floor, std_raw)
        return normed

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None]:
        if not isinstance(grad_out, Tensor):
            raise TypeError(
                "V15 #1934 violation: backward grad_out must be torch.Tensor, "
                f"got {type(grad_out).__name__}"
            )
        assert_strict_ieee_fp32_runtime(grad_out, device=grad_out.device, require_float=True)
        normed, above_floor, std_raw = ctx.saved_tensors
        g_amax = grad_out.abs().amax(dim=-1, keepdim=True)
        need_scale = (g_amax > 0.0) & ((g_amax > 1e150) | (g_amax < 1e-150))
        scale_g = torch.where(need_scale, g_amax, torch.ones_like(g_amax))
        g_s = grad_out / scale_g
        g_sh = g_s - g_s[..., :1]
        g_centered_s = g_sh - g_sh.mean(dim=-1, keepdim=True)
        # Active branch: ((g - mean(g)) - mean((g - mean(g)) * a) * a) / std_raw
        proj_s = (g_centered_s * normed).mean(dim=-1, keepdim=True)
        num_act_s = g_centered_s - proj_s * normed
        safe_std = torch.where(above_floor, std_raw, torch.ones_like(std_raw))
        eff_floor_t = torch.full_like(safe_std, ctx.eff_floor)
        grad_act = _safe_scale_div_fp64(num_act_s, scale_g, safe_std)
        grad_flr = _safe_scale_div_fp64(g_centered_s, scale_g, eff_floor_t)
        return torch.where(above_floor, grad_act, grad_flr), None


def compute_drgrpo_group_advantages_fp64(
    rewards_bg: np.ndarray | Tensor,
    *,
    adv_std_floor: float = 0.005,
    causal_ewma_scale: float = 0.0,
    adv_clip: float = 3.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact Dr. GRPO group advantage in FP64 (Liu et al. 2025).

    - Zero length-normalization bias (fixed-horizon group centering).
    - `adv_std = std.clamp_min(0.005)` (and optional causal EWMA floor) preventing
      small-variance micro-noise explosion and exact zero-variance `0/0` NaNs!
    - Overflow- and zero-safe backward via `_SafeDrGRPONormFP64` & `_SafeRowStdFP64`
      (zero `sqrt(0)` or `±1e308` NaN gradients).
    """
    assert_strict_ieee_fp32_runtime(rewards_bg, require_float=True)
    floor_f = _require_finite_float(adv_std_floor, "adv_std_floor", min_value=1e-6)
    ewma_f = _require_finite_float(causal_ewma_scale, "causal_ewma_scale", min_value=0.0)
    clip_f = _require_finite_float(adv_clip, "adv_clip", min_value=0.1)

    r64 = (
        rewards_bg.to(dtype=torch.float64)
        if isinstance(rewards_bg, Tensor)
        else torch.as_tensor(rewards_bg, dtype=torch.float64)
    )
    if r64.ndim != 2 or int(r64.shape[1]) < 2:
        raise ValueError(f"rewards_bg must have shape (B_starts, G >= 2), got {tuple(r64.shape)}")
    eff_floor = max(floor_f, ewma_f)
    normed = _SafeDrGRPONormFP64.apply(r64, eff_floor)
    adv = torch.clamp(normed, min=-clip_f, max=clip_f)
    std_raw = _SafeRowStdFP64.apply(r64)
    std_clamped = torch.maximum(std_raw, torch.full_like(std_raw, eff_floor))
    return (
        _guard_autograd_fp32(adv),
        _guard_autograd_fp32(std_raw.squeeze(-1)),
        _guard_autograd_fp32(std_clamped.squeeze(-1)),
    )


@dataclass(frozen=True)
class CVaRDrGRPOConfig:
    """Configuration for live `CVaRDrGRPOExecutionTrainer` (`RL-Arm B`)."""

    group_size: int = 8
    episode_horizon: int = 15
    clip_eps: float = 0.15
    adv_std_floor: float = 0.005
    adv_clip: float = 3.0
    beta_dfl_anchor: float = 0.02
    beta_kl_dfl: float = 0.01
    lr: float = 3e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    n_ppo_epochs: int = 2
    omp_num_threads: int = 1
    seed: int = 42
    closed_loop_w_prev: bool = True
    reward_config: VerifiableRewardConfig = VerifiableRewardConfig()

    def __post_init__(self) -> None:
        _require_strict_int(self.group_size, "group_size", min_value=4)
        _require_strict_int(self.episode_horizon, "episode_horizon", min_value=2)
        _require_finite_float(self.clip_eps, "clip_eps", min_value=0.01, max_value=0.5)
        _require_finite_float(self.adv_std_floor, "adv_std_floor", min_value=1e-6)
        _require_finite_float(self.adv_clip, "adv_clip", min_value=0.5)
        _require_finite_float(self.beta_dfl_anchor, "beta_dfl_anchor", min_value=0.0)
        _require_finite_float(self.beta_kl_dfl, "beta_kl_dfl", min_value=0.0)
        _require_finite_float(self.lr, "lr", min_value=0.0, strict_min=True)
        _require_finite_float(self.weight_decay, "weight_decay", min_value=0.0)
        _require_finite_float(self.grad_clip_norm, "grad_clip_norm", min_value=0.0, strict_min=True)
        _require_strict_int(self.n_ppo_epochs, "n_ppo_epochs", min_value=1)
        _require_strict_int(self.omp_num_threads, "omp_num_threads", min_value=0)
        _require_strict_int(self.seed, "seed", min_value=0)
        _require_strict_bool(self.closed_loop_w_prev, "closed_loop_w_prev")


@dataclass(frozen=True)
class DrGRPOStepReceipt:
    """Auditable receipt from one live C++20 `CVaRDrGRPOExecutionTrainer.train_step`."""

    step_index: int
    n_starts: int
    group_size: int
    total_worlds: int
    episode_horizon: int
    mean_group_reward: float
    best_group_reward: float
    worst_group_reward: float
    adv_std_raw_mean: float
    adv_std_clamped_mean: float
    policy_loss: float
    dfl_anchor_loss: float
    kl_to_dfl_mean: float
    grad_norm_fp64: float
    rollout_wall_sec: float
    rollouts_per_sec: float
    world_steps_per_sec: float
    trajectory_sha256s: tuple[str, ...]
    killswitch_compliant: bool
    antihack_clean: bool


class CVaRDrGRPOExecutionTrainer:
    """Live verifiable-reward `CVaR-DrGRPO-Exec` trainer inside C++20 `WorldStepperV3SoA`.

    Executes `B_total = B_starts * G` parallel trajectories simultaneously in ONE
    zero-copy C++20 `WorldStepperV3SoA.rollout_soa(...)` call per step, scores each
    trajectory with verifiable `FP64` risk-adjusted reward, computes exact Dr. GRPO
    group advantages (`adv_std >= 0.005`), and updates pure-`FP32` `F5ExecutionOverlayPolicy`.
    """

    def __init__(
        self,
        policy: F5ExecutionOverlayPolicy,
        config: CVaRDrGRPOConfig | None = None,
    ) -> None:
        if not isinstance(policy, F5ExecutionOverlayPolicy):
            raise TypeError(f"policy must be F5ExecutionOverlayPolicy, got {type(policy).__name__}")
        assert_stage4_rl_f5_only(
            policy.config.family_id, architecture_variant=policy.config.architecture_variant
        )
        assert_strict_ieee_fp32_runtime(module=policy)
        self.policy = policy
        self.config = CVaRDrGRPOConfig() if config is None else config
        self.optimizer = torch.optim.AdamW(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self._step_index: int = 0
        self._rng_step_counter: int = 0
        self._causal_ewma_var: float = 0.0
        self._causal_ewma_initialized: bool = False

    def _build_stacked_window_batch(
        self,
        tape: ModeARolloutTape,
        start_indices: list[int],
    ) -> tuple[
        list[ModeARolloutTape],
        WorldStepperV3SoA,
        dict[str, Any],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        """Pack `B_starts * G` parallel worlds into ONE zero-copy C++20 SoA batch."""
        g_cnt = self.config.group_size
        h_ep = self.config.episode_horizon
        b_starts = len(start_indices)
        b_total = b_starts * g_cnt
        n_cnt = tape.n_assets

        windows = [tape.slice_window(s, h_ep) for s in start_indices]
        init_assets_per_world: list[list[AssetStateV3Py]] = []
        init_marks = np.empty((b_total, n_cnt), dtype=np.int64)
        dec_bt = np.empty((b_total, h_ep), dtype=np.int64)
        opn_bt = np.empty((b_total, h_ep), dtype=np.int64)
        cls_bt = np.empty((b_total, h_ep), dtype=np.int64)
        prev_btn = np.empty((b_total, h_ep, n_cnt), dtype=np.int64)
        open_btn = np.empty((b_total, h_ep, n_cnt), dtype=np.int64)
        close_btn = np.empty((b_total, h_ep, n_cnt), dtype=np.int64)
        adv_btn = np.empty((b_total, h_ep, n_cnt), dtype=np.int64)
        sig_btn = np.empty((b_total, h_ep, n_cnt), dtype=np.int64)
        trad_btn = np.empty((b_total, h_ep, n_cnt), dtype=np.uint16)
        day_btn = np.empty((b_total, h_ep, n_cnt), dtype=np.uint8)
        comm_btn = (
            np.empty((b_total, h_ep, n_cnt), dtype=np.int64)
            if tape.commission_ppb is not None
            else None
        )
        stax_btn = (
            np.empty((b_total, h_ep, n_cnt), dtype=np.int64)
            if tape.sell_tax_ppb is not None
            else None
        )
        btax_btn = (
            np.empty((b_total, h_ep, n_cnt), dtype=np.int64)
            if tape.buy_tax_ppb is not None
            else None
        )
        borr_btn = (
            np.empty((b_total, h_ep, n_cnt), dtype=np.int64)
            if tape.borrow_rate_ppb is not None
            else None
        )
        fund_btn = (
            np.empty((b_total, h_ep, n_cnt), dtype=np.int64)
            if tape.funding_rate_ppb is not None
            else None
        )
        w_dfl_btn = np.empty((b_total, h_ep, n_cnt), dtype=np.float32)
        ctx_btnf = np.empty((b_total, h_ep, n_cnt, tape.context_dim), dtype=np.float32)
        ks_bt = (
            np.empty((b_total, h_ep), dtype=np.float32)
            if tape.killswitch_gross_caps is not None
            else None
        )
        lock_btn = (
            np.empty((b_total, h_ep, n_cnt), dtype=np.float32)
            if tape.cn_t1_locked_weights is not None
            else None
        )

        configs_per_world: list[WorldStepperConfig] = []
        base_cfg = (
            tape.stepper_config
            if tape.stepper_config is not None
            else WorldStepperConfig(
                world_seed=self.config.seed,
                env_id=0,
                ow_lambda_trans_q32=Q32_ONE // 8,
                ow_lambda_perm_q32=Q32_ONE // 16,
                backend="cpp",
            )
        )

        for b_idx, win in enumerate(windows):
            for g_idx in range(g_cnt):
                w_idx = b_idx * g_cnt + g_idx
                init_assets_per_world.append([a.clone() for a in win.initial_assets])
                init_marks[w_idx] = win.prev_close_px_i64[0]
                dec_bt[w_idx] = win.decision_ts_ns
                opn_bt[w_idx] = win.open_ts_ns
                cls_bt[w_idx] = win.close_ts_ns
                prev_btn[w_idx] = win.prev_close_px_i64
                open_btn[w_idx] = win.open_px_i64
                close_btn[w_idx] = win.close_px_i64
                adv_btn[w_idx] = (
                    win.adv_micro if win.adv_micro is not None else 5_000_000 * QTY_MICRO_SCALE
                )
                sig_btn[w_idx] = win.sigma_q32 if win.sigma_q32 is not None else (Q32_ONE // 50)
                trad_btn[w_idx] = (
                    win.bar_tradability_bits
                    if win.bar_tradability_bits is not None
                    else TRAD_BITS_DEFAULT_OPEN
                )
                day_btn[w_idx] = win.new_session_day if win.new_session_day is not None else 1
                if comm_btn is not None and win.commission_ppb is not None:
                    comm_btn[w_idx] = win.commission_ppb
                if stax_btn is not None and win.sell_tax_ppb is not None:
                    stax_btn[w_idx] = win.sell_tax_ppb
                if btax_btn is not None and win.buy_tax_ppb is not None:
                    btax_btn[w_idx] = win.buy_tax_ppb
                if borr_btn is not None and win.borrow_rate_ppb is not None:
                    borr_btn[w_idx] = win.borrow_rate_ppb
                if fund_btn is not None and win.funding_rate_ppb is not None:
                    fund_btn[w_idx] = win.funding_rate_ppb
                w_dfl_btn[w_idx] = win.w_dfl
                ctx_btnf[w_idx] = win.context_features
                if ks_bt is not None and win.killswitch_gross_caps is not None:
                    ks_bt[w_idx] = win.killswitch_gross_caps
                if lock_btn is not None and win.cn_t1_locked_weights is not None:
                    lock_btn[w_idx] = win.cn_t1_locked_weights
                # Use identical base world_seed + env_id within each start group so C++20
                # world randomness cancels 100% across group members (pure action variance!).
                configs_per_world.append(
                    WorldStepperConfig(
                        world_seed=base_cfg.world_seed,
                        env_id=b_idx,
                        rho_ow_step_q32=base_cfg.rho_ow_step_q32,
                        rho_refill_q32=base_cfg.rho_refill_q32,
                        ow_lambda_trans_q32=base_cfg.ow_lambda_trans_q32,
                        ow_lambda_perm_q32=base_cfg.ow_lambda_perm_q32,
                        strict_depl_overflow=base_cfg.strict_depl_overflow,
                        backend="cpp",
                        pnl_horizons=base_cfg.pnl_horizons,
                    )
                )

        stepper = WorldStepperV3SoA(
            initial_assets=init_assets_per_world,
            initial_cash_femto=tape.initial_cash_femto,
            n_worlds=b_total,
            config=configs_per_world,
            initial_mark_prices_i64=init_marks,
            data_mode=tape.data_mode,
            enforce_fm8_single_market=tape.enforce_fm8_single_market,
        )
        bar_kwargs: dict[str, Any] = {
            "decision_ts_ns": dec_bt,
            "open_ts_ns": opn_bt,
            "close_ts_ns": cls_bt,
            "prev_close_px_i64": prev_btn,
            "open_px_i64": open_btn,
            "close_px_i64": close_btn,
            "adv_micro": adv_btn,
            "sigma_q32": sig_btn,
            "commission_ppb": comm_btn,
            "sell_tax_ppb": stax_btn,
            "buy_tax_ppb": btax_btn,
            "borrow_rate_ppb": borr_btn,
            "funding_rate_ppb": fund_btn,
            "bar_tradability_bits": trad_btn,
            "new_session_day": day_btn,
            "fm8_partition_ids": np.ascontiguousarray(tape.fm8_partition_ids, dtype=np.int32),
        }
        return windows, stepper, bar_kwargs, close_btn, w_dfl_btn, ctx_btnf, ks_bt, lock_btn

    def train_step(
        self,
        tape: ModeARolloutTape,
        *,
        start_indices: list[int] | None = None,
        cutoff_ts_ns: int | None = None,
        allow_mode_b_training: bool = False,
    ) -> DrGRPOStepReceipt:
        """Run `B_starts * G` parallel worlds in ONE C++20 SoA call & execute Dr. GRPO update.

        State convention: open-loop reference `w_prev[t] = w_dfl[t-1]` (matches
        `evaluate_deterministic(..., closed_loop_w_prev=False)`).
        """
        assert_strict_ieee_fp32_runtime(module=self.policy)
        _require_training_mode_a(
            tape.data_mode,
            allow_mode_b_training=allow_mode_b_training,
            caller="CVaRDrGRPOExecutionTrainer.train_step",
        )
        tape.validate(cutoff_ts_ns=cutoff_ts_ns)

        h_ep = self.config.episode_horizon
        if tape.n_steps < h_ep:
            raise ValueError(f"ModeARolloutTape length T={tape.n_steps} < episode_horizon={h_ep}")
        if start_indices is None:
            max_start = tape.n_steps - h_ep
            if max_start == 0:
                starts = [0]
            else:
                # Choose up to 4 evenly spaced Mode A start windows deterministically
                n_s = min(4, max_start + 1)
                starts = sorted({int(round(i * max_start / max(n_s - 1, 1))) for i in range(n_s)})
        else:
            if len(start_indices) < 1:
                raise ValueError("start_indices must be non-empty")
            starts = [_require_strict_int(s, "start_idx", min_value=0) for s in start_indices]

        b_starts = len(starts)
        g_cnt = self.config.group_size
        b_total = b_starts * g_cnt

        (
            _,
            stepper,
            bar_kwargs,
            close_btn,
            w_dfl_btn,
            ctx_btnf,
            ks_bt,
            lock_btn,
        ) = self._build_stacked_window_batch(tape, starts)

        w_dfl_t = torch.from_numpy(w_dfl_btn)  # [B_total, H_ep, N]
        ctx_t = torch.from_numpy(ctx_btnf)  # [B_total, H_ep, N, F_ctx]
        fm8_t = torch.from_numpy(np.ascontiguousarray(tape.fm8_partition_ids, dtype=np.int64))
        ks_t = None if ks_bt is None else torch.from_numpy(ks_bt)
        lock_t = None if lock_btn is None else torch.from_numpy(lock_btn)

        # Sample G parallel trajectories per start window (deterministic seed;
        # never mutate RNG counter when policy overlay is disabled!).
        gen = torch.Generator().manual_seed(self.config.seed + 1009 * self._rng_step_counter)
        if self.policy.config.enabled:
            self._rng_step_counter += 1
        if not self.config.closed_loop_w_prev:
            # Explicit legacy open-loop mode: w_prev[t] = w_dfl[t-1]
            w_prev_t = torch.cat([torch.zeros_like(w_dfl_t[:, :1, :]), w_dfl_t[:, :-1, :]], dim=1)
            with torch.no_grad():
                sample_out = self.policy(
                    w_dfl_t,
                    ctx_t,
                    fm8_t,
                    w_prev=w_prev_t,
                    killswitch_gross_cap=ks_t,
                    cn_t1_locked_weights=lock_t,
                    deterministic=False,
                    sample_generator=gen,
                )
                u_old = sample_out.latent_u_fp32.detach()  # [B_total, H_ep, N]
                logp_old = sample_out.log_prob_fp64.detach()  # [B_total, H_ep]
                w_exec_np = np.ascontiguousarray(
                    sample_out.w_exec_fp32.detach().cpu().numpy(), dtype=np.float64
                )
        else:
            # Closed-loop sequential state rollout (RL-01/RL-03): w_prev[t] = w_exec[t-1]!
            # Draw canonical `[B_total, H_ep, N]` exploration noise ONCE (only when enabled) so
            # closed-loop rollouts share exact reproducible PRNG layout with zero confounding.
            eps_all: Tensor | None = (
                torch.randn(
                    w_dfl_t.shape,
                    generator=gen,
                    device=w_dfl_t.device,
                    dtype=torch.float32,
                )
                if self.policy.config.enabled
                else None
            )
            w_prev_steps: list[Tensor] = []
            w_exec_steps: list[Tensor] = []
            u_steps: list[Tensor] = []
            logp_steps: list[Tensor] = []
            w_prev_cur = torch.zeros_like(w_dfl_t[:, 0, :])
            with torch.no_grad():
                for t_idx in range(h_ep):
                    w_prev_steps.append(w_prev_cur)
                    step_out = self.policy(
                        w_dfl_t[:, t_idx, :],
                        ctx_t[:, t_idx, :, :],
                        fm8_t,
                        w_prev=w_prev_cur,
                        killswitch_gross_cap=None if ks_t is None else ks_t[:, t_idx],
                        cn_t1_locked_weights=None if lock_t is None else lock_t[:, t_idx, :],
                        deterministic=False,
                        sample_eps=None if eps_all is None else eps_all[:, t_idx, :],
                    )
                    w_exec_cur = step_out.w_exec_fp32.detach()
                    w_exec_steps.append(w_exec_cur)
                    u_steps.append(step_out.latent_u_fp32.detach())
                    logp_steps.append(step_out.log_prob_fp64.detach())
                    w_prev_cur = w_exec_cur
            w_prev_t = torch.stack(w_prev_steps, dim=1)  # [B_total, H_ep, N]
            u_old = torch.stack(u_steps, dim=1)  # [B_total, H_ep, N]
            logp_old = torch.stack(logp_steps, dim=1)  # [B_total, H_ep]
            w_exec_np = np.ascontiguousarray(
                torch.stack(w_exec_steps, dim=1).detach().cpu().numpy(), dtype=np.float64
            )

        # ONE zero-copy C++20 OpenMP WorldStepperV3SoA call for ALL B_starts * G worlds!
        t0 = time.perf_counter()
        soa_res = stepper.rollout_soa(
            **bar_kwargs,
            target_weights=w_exec_np,
            max_abs_weight=self.policy.config.max_abs_weight,
            gross_leverage_cap=self.policy.config.max_gross_leverage,
            omp_num_threads=self.config.omp_num_threads,
            compute_sha256=True,
            record_trades=True,
        )
        dt_wall = max(time.perf_counter() - t0, 1e-9)
        rollouts_per_sec = float(b_total) / dt_wall
        world_steps_per_sec = float(b_total * h_ep) / dt_wall
        sha_receipts = tuple(soa_res.trajectory_sha256_hex(w) for w in range(b_total))

        init_navs = np.array(
            [float(acc.nav_femto) / float(FEMTO_SCALE) for acc in stepper.initial_accounts],
            dtype=np.float64,
        )
        reward_br = compute_verifiable_episodic_reward_fp64(
            soa_res,
            initial_nav_f64=init_navs,
            close_px_i64=close_btn,
            w_dfl=w_dfl_btn,
            fm8_partition_ids=tape.fm8_partition_ids,
            killswitch_gross_caps=ks_bt,
            max_gross_leverage=self.policy.config.max_gross_leverage,
            max_abs_weight=self.policy.config.max_abs_weight,
            cn_t1_locked_weights=lock_btn,
            market_neutral_non_cn=self.policy.config.market_neutral_non_cn,
            config=self.config.reward_config,
        )
        rewards_bg = reward_br.total_reward.reshape(b_starts, g_cnt)

        # Strictly causal prior-step EWMA dispersion (NEVER peeks at current batch before update!)
        causal_ewma_std = math.sqrt(self._causal_ewma_var) if self._causal_ewma_initialized else 0.0
        adv_bg, std_raw, std_clamped = compute_drgrpo_group_advantages_fp64(
            rewards_bg,
            adv_std_floor=self.config.adv_std_floor,
            causal_ewma_scale=causal_ewma_std,
            adv_clip=self.config.adv_clip,
        )

        # Disabled overlay => zero parameter OR trainer-state mutations!
        if not self.policy.config.enabled:
            return DrGRPOStepReceipt(
                step_index=self._step_index,
                n_starts=b_starts,
                group_size=g_cnt,
                total_worlds=b_total,
                episode_horizon=h_ep,
                mean_group_reward=float(rewards_bg.mean()),
                best_group_reward=float(rewards_bg.max()),
                worst_group_reward=float(rewards_bg.min()),
                adv_std_raw_mean=float(std_raw.mean().item()),
                adv_std_clamped_mean=float(std_clamped.mean().item()),
                policy_loss=0.0,
                dfl_anchor_loss=0.0,
                kl_to_dfl_mean=0.0,
                grad_norm_fp64=0.0,
                rollout_wall_sec=dt_wall,
                rollouts_per_sec=rollouts_per_sec,
                world_steps_per_sec=world_steps_per_sec,
                trajectory_sha256s=sha_receipts,
                killswitch_compliant=reward_br.antihack_audit.killswitch_compliant,
                antihack_clean=reward_br.antihack_audit.antihack_clean,
            )

        # Update causal EWMA variance AFTER computing advantages for next active step
        batch_var = float(np.mean(std_raw.detach().cpu().numpy() ** 2))
        if not self._causal_ewma_initialized:
            self._causal_ewma_var = batch_var
            self._causal_ewma_initialized = True
        else:
            self._causal_ewma_var = 0.90 * self._causal_ewma_var + 0.10 * batch_var

        # Pure-FP32 Clipped Dr. GRPO Policy Updates (FP64 loss reduction, zero length bias!)
        adv_bt = adv_bg.reshape(b_total, 1).expand(b_total, h_ep).detach()  # [B_total, H_ep]
        last_policy_loss_t: Tensor | None = None
        last_anchor_loss_t: Tensor | None = None
        last_kl_mean_t: Tensor | None = None
        last_grad_norm_t: Tensor | None = None
        eps_c = self.config.clip_eps

        params = [p for p in self.policy.parameters() if p.requires_grad]
        for _ in range(self.config.n_ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            logp_new, kl_dfl, raw_delta_mean = self.policy.evaluate_actions(
                w_dfl_t, ctx_t, u_old, w_prev=w_prev_t, fm8_partition_ids=fm8_t
            )
            log_ratio = (logp_new - logp_old).clamp(min=-20.0, max=20.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv_bt
            surr2 = torch.clamp(ratio, 1.0 - eps_c, 1.0 + eps_c) * adv_bt
            # Dr. GRPO: fixed constant denominator B_total * H_ep (zero length bias!)
            surr_loss = -torch.minimum(surr1, surr2).sum() / float(b_total * h_ep)
            # Optional gentle Stage-3 DFL anchor (never KL-to-bad-prior drift!)
            dfl_anchor = raw_delta_mean.to(dtype=torch.float64).pow(2).mean()
            kl_mean = kl_dfl.mean()
            total_loss = (
                surr_loss
                + self.config.beta_dfl_anchor * dfl_anchor
                + self.config.beta_kl_dfl * kl_mean
            )
            total_loss.backward()

            # Vectorized multi-tensor FP64 grad norm & clip (eliminates ~1,600 `.item()` syncs
            # AND prevents FP32 `_foreach_norm` overflow on finite FP32 grads >= 1e20!)
            grads = [p.grad for p in params if p.grad is not None]
            if grads:
                grads64 = [g.detach().to(dtype=torch.float64) for g in grads]
                norms64 = torch._foreach_norm(grads64, 2.0)
                gnorm_t = torch.linalg.vector_norm(torch.stack(norms64))
                if not bool(torch.isfinite(gnorm_t).item()):
                    raise ValueError("Non-finite gradient in CVaRDrGRPOExecutionTrainer")
                clip_coef = (
                    (float(self.config.grad_clip_norm) / gnorm_t.clamp_min(1e-12))
                    .clamp_max(1.0)
                    .to(dtype=grads[0].dtype)
                )
                torch._foreach_mul_(grads, clip_coef)
            else:
                gnorm_t = torch.zeros((), device=surr_loss.device, dtype=torch.float64)
            self.optimizer.step()

            last_policy_loss_t = surr_loss.detach().to(dtype=torch.float64)
            last_anchor_loss_t = dfl_anchor.detach().to(dtype=torch.float64)
            last_kl_mean_t = kl_mean.detach().to(dtype=torch.float64)
            last_grad_norm_t = gnorm_t.detach().to(dtype=torch.float64)

        if (
            last_policy_loss_t is not None
            and last_anchor_loss_t is not None
            and last_kl_mean_t is not None
            and last_grad_norm_t is not None
        ):
            last_policy_loss, last_anchor_loss, last_kl_mean, last_grad_norm = [
                float(v)
                for v in torch.stack(
                    [last_policy_loss_t, last_anchor_loss_t, last_kl_mean_t, last_grad_norm_t]
                ).tolist()
            ]
        else:
            last_policy_loss = 0.0
            last_anchor_loss = 0.0
            last_kl_mean = 0.0
            last_grad_norm = 0.0

        self._step_index += 1
        return DrGRPOStepReceipt(
            step_index=self._step_index,
            n_starts=b_starts,
            group_size=g_cnt,
            total_worlds=b_total,
            episode_horizon=h_ep,
            mean_group_reward=float(rewards_bg.mean()),
            best_group_reward=float(rewards_bg.max()),
            worst_group_reward=float(rewards_bg.min()),
            adv_std_raw_mean=float(std_raw.mean().item()),
            adv_std_clamped_mean=float(std_clamped.mean().item()),
            policy_loss=last_policy_loss,
            dfl_anchor_loss=last_anchor_loss,
            kl_to_dfl_mean=last_kl_mean,
            grad_norm_fp64=last_grad_norm,
            rollout_wall_sec=dt_wall,
            rollouts_per_sec=rollouts_per_sec,
            world_steps_per_sec=world_steps_per_sec,
            trajectory_sha256s=sha_receipts,
            killswitch_compliant=reward_br.antihack_audit.killswitch_compliant,
            antihack_clean=reward_br.antihack_audit.antihack_clean,
        )

    def evaluate_deterministic(
        self,
        tape: ModeARolloutTape,
        *,
        cutoff_ts_ns: int | None = None,
        cost_multiplier: float = 1.0,
        closed_loop_w_prev: bool | None = None,
    ) -> tuple[VerifiableRewardBreakdown, float, str]:
        """Evaluate current deterministic `F5ExecutionOverlayPolicy` live in C++20 SoA.

        - `closed_loop_w_prev=None` (default): inherits `self.config.closed_loop_w_prev` (`True`),
          matching `CVaRDrGRPOExecutionTrainer.train_step`!
        - `closed_loop_w_prev=True`: feeds autoregressive `w_prev[t] = w_exec[t-1]`,
          matching `OfflineExecutionDataset` / `OfflineIQLCalQLExecutionTrainer`.
        - `closed_loop_w_prev=False`: feeds legacy open-loop `w_prev[t] = w_dfl[t-1]`.
        """
        assert_strict_ieee_fp32_runtime(module=self.policy)
        eff_closed_loop = (
            self.config.closed_loop_w_prev if closed_loop_w_prev is None else closed_loop_w_prev
        )
        _require_strict_bool(eff_closed_loop, "closed_loop_w_prev")
        tape.validate(cutoff_ts_ns=cutoff_ts_ns)
        w_dfl_t = torch.from_numpy(np.ascontiguousarray(tape.w_dfl, dtype=np.float32))
        ctx_t = torch.from_numpy(np.ascontiguousarray(tape.context_features, dtype=np.float32))
        fm8_t = torch.from_numpy(np.ascontiguousarray(tape.fm8_partition_ids, dtype=np.int64))
        ks_t = (
            None
            if tape.killswitch_gross_caps is None
            else torch.from_numpy(
                np.ascontiguousarray(tape.killswitch_gross_caps, dtype=np.float32)
            )
        )
        lock_t = (
            None
            if tape.cn_t1_locked_weights is None
            else torch.from_numpy(np.ascontiguousarray(tape.cn_t1_locked_weights, dtype=np.float32))
        )
        with torch.no_grad():
            if not eff_closed_loop:
                w_prev_t = torch.cat([torch.zeros_like(w_dfl_t[:1]), w_dfl_t[:-1]], dim=0)
                out = self.policy(
                    w_dfl_t,
                    ctx_t,
                    fm8_t,
                    w_prev=w_prev_t,
                    killswitch_gross_cap=ks_t,
                    cn_t1_locked_weights=lock_t,
                    deterministic=True,
                )
                w_exec_t = out.w_exec_fp32
            else:
                w_steps: list[Tensor] = []
                w_prev_cur = torch.zeros_like(w_dfl_t[0])
                for t_idx in range(tape.n_steps):
                    step_out = self.policy(
                        w_dfl_t[t_idx],
                        ctx_t[t_idx],
                        fm8_t,
                        w_prev=w_prev_cur,
                        killswitch_gross_cap=None if ks_t is None else ks_t[t_idx],
                        cn_t1_locked_weights=None if lock_t is None else lock_t[t_idx],
                        deterministic=True,
                    )
                    w_prev_cur = step_out.w_exec_fp32
                    w_steps.append(w_prev_cur)
                w_exec_t = torch.stack(w_steps, dim=0)
            w_exec = np.ascontiguousarray(
                w_exec_t.detach().cpu().numpy()[None, :, :], dtype=np.float64
            )

        stepper, bar_kw = tape.build_soa_stepper(n_worlds=1, cost_multiplier=cost_multiplier)
        res = stepper.rollout_soa(
            **bar_kw,
            target_weights=w_exec,
            max_abs_weight=self.policy.config.max_abs_weight,
            gross_leverage_cap=self.policy.config.max_gross_leverage,
            omp_num_threads=self.config.omp_num_threads,
            compute_sha256=True,
            record_trades=True,
        )
        init_nav = float(stepper.initial_accounts[0].nav_femto) / float(FEMTO_SCALE)
        br = compute_verifiable_episodic_reward_fp64(
            res,
            initial_nav_f64=init_nav,
            close_px_i64=tape.close_px_i64,
            w_dfl=tape.w_dfl,
            fm8_partition_ids=tape.fm8_partition_ids,
            killswitch_gross_caps=tape.killswitch_gross_caps,
            max_gross_leverage=self.policy.config.max_gross_leverage,
            max_abs_weight=self.policy.config.max_abs_weight,
            cn_t1_locked_weights=tape.cn_t1_locked_weights,
            market_neutral_non_cn=self.policy.config.market_neutral_non_cn,
            config=self.config.reward_config,
        )
        sharpe = _annualized_sharpe_fp64(br.step_net_returns[0])
        return br, sharpe, res.trajectory_sha256_hex(0)


# ---------------------------------------------------------------------------
# RL-Arm C: Conservative Offline IQL + Cal-QL Execution Trainer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OfflineExecutionDataset:
    """Strictly offline Mode A transition buffer logged from matured `WorldStepperV3SoA` runs."""

    w_dfl: Tensor  # float32[M, N]
    w_prev: Tensor  # float32[M, N]
    context: Tensor  # float32[M, N, F_ctx]
    action_delta_w: Tensor  # float32[M, N]
    action_latent_u: Tensor  # float32[M, N]
    reward: Tensor  # float32[M]
    next_w_dfl: Tensor  # float32[M, N]
    next_w_prev: Tensor  # float32[M, N]
    next_context: Tensor  # float32[M, N, F_ctx]
    done: Tensor  # float32[M] (0.0 or 1.0)
    v_dfl_ref: Tensor  # float32[M] exact Stage-3 DFL Monte-Carlo return-to-go V^DFL(s)
    fm8_partition_ids: Tensor  # int64[N]
    decision_ts_ns: np.ndarray  # int64[M]
    matured_ts_ns: np.ndarray  # int64[M]
    data_mode: DataMode
    n_grid_trajectories: int

    @classmethod
    def collect_from_rollout_tape(
        cls,
        tape: ModeARolloutTape,
        *,
        max_delta_weight: float = 0.15,
        max_abs_weight: float = 0.35,
        max_gross_leverage: float = 1.0,
        gamma: float = 0.95,
        pacing_grid: tuple[float, ...] = (0.50, 0.75, 1.00),
        scale_grid: tuple[float, ...] = (0.85, 1.00, 1.15),
        cutoff_ts_ns: int | None = None,
        omp_num_threads: int = 1,
        reward_config: VerifiableRewardConfig | None = None,
    ) -> OfflineExecutionDataset:
        """Deterministically log `len(pacing_grid) * len(scale_grid)` matured C++20 trajectories.

        State convention: closed-loop realized-target `w_prev[t] = w_grid[t-1]` (evaluate
        trained `RL-Arm C` policies with `closed_loop_w_prev=True` for exact parity).
        """
        assert_strict_ieee_fp32_runtime()
        tape.validate(cutoff_ts_ns=cutoff_ts_ns)
        gamma_f = _require_finite_float(gamma, "gamma", min_value=0.0, max_value=1.0)
        dmax = _require_finite_float(max_delta_weight, "max_delta_weight", min_value=1e-4)
        max_abs_f = _require_finite_float(
            max_abs_weight, "max_abs_weight", min_value=0.0, strict_min=True
        )
        max_gross_f = _require_finite_float(
            max_gross_leverage, "max_gross_leverage", min_value=0.0, strict_min=True
        )
        omp_threads = _require_strict_int(omp_num_threads, "omp_num_threads", min_value=0)
        if not isinstance(pacing_grid, (tuple, list)) or len(pacing_grid) < 1:
            raise ValueError("pacing_grid must be a non-empty tuple or list of floats")
        if not isinstance(scale_grid, (tuple, list)) or len(scale_grid) < 1:
            raise ValueError("scale_grid must be a non-empty tuple or list of floats")
        clean_pacing = [
            _require_finite_float(p, f"pacing_grid[{i}]", min_value=0.0, max_value=1.0)
            for i, p in enumerate(pacing_grid)
        ]
        clean_scales = [
            _require_finite_float(s, f"scale_grid[{i}]", min_value=0.0)
            for i, s in enumerate(scale_grid)
        ]
        rcfg = VerifiableRewardConfig() if reward_config is None else reward_config

        pairs = [(p, s) for p in clean_pacing for s in clean_scales]
        if (1.0, 1.0) not in pairs:
            pairs.insert(0, (1.0, 1.0))
        dfl_idx = pairs.index((1.0, 1.0))
        k_grid = len(pairs)
        t_cnt, n_cnt = tape.n_steps, tape.n_assets

        fm8_t = torch.from_numpy(np.ascontiguousarray(tape.fm8_partition_ids, dtype=np.int64))
        ks_t = (
            None
            if tape.killswitch_gross_caps is None
            else torch.from_numpy(
                np.ascontiguousarray(tape.killswitch_gross_caps, dtype=np.float32)
            )
        )
        lock_t = (
            None
            if tape.cn_t1_locked_weights is None
            else torch.from_numpy(np.ascontiguousarray(tape.cn_t1_locked_weights, dtype=np.float32))
        )
        eff_cap = _resolve_killswitch_gross_cap(
            ks_t,
            None,
            max_gross_leverage=max_gross_f,
            batch_shape=(t_cnt,),
            device=fm8_t.device,
        )

        # Build deterministic K_grid execution weight trajectories around Stage-3 w_dfl
        w_grid_all = np.empty((k_grid, t_cnt, n_cnt), dtype=np.float64)
        w_dfl_64 = np.asarray(tape.w_dfl, dtype=np.float64)
        for k_i, (pace, scale) in enumerate(pairs):
            w_prev_k = np.zeros((n_cnt,), dtype=np.float64)
            w_raw_k = np.empty((t_cnt, n_cnt), dtype=np.float64)
            for t in range(t_cnt):
                w_tgt = (1.0 - pace) * w_prev_k + pace * (scale * w_dfl_64[t])
                # Bound action delta inside (-0.95 * dmax, +0.95 * dmax) so atanh is finite
                dw = np.clip(w_tgt - w_dfl_64[t], -0.95 * dmax, 0.95 * dmax)
                w_raw_k[t] = w_dfl_64[t] + dw
                w_prev_k = w_raw_k[t]
            w_proj_t, _ = _project_weights_fm8_feasible_fp64(
                torch.from_numpy(w_raw_k),
                fm8_t,
                max_abs_weight=max_abs_f,
                eff_gross_cap=eff_cap,
                cn_t1_locked=lock_t,
                market_neutral_non_cn=False,
            )
            w_grid_all[k_i] = w_proj_t.detach().cpu().numpy()

        # Execute ALL K_grid offline trajectories simultaneously in ONE C++20 SoA call!
        stepper, bar_kw = tape.build_soa_stepper(n_worlds=k_grid, cost_multiplier=1.0)
        soa_res = stepper.rollout_soa(
            **bar_kw,
            target_weights=w_grid_all,
            max_abs_weight=max_abs_f,
            gross_leverage_cap=max_gross_f,
            omp_num_threads=omp_threads,
            compute_sha256=False,
            record_trades=True,
        )
        init_nav = float(stepper.initial_accounts[0].nav_femto) / float(FEMTO_SCALE)
        br = compute_verifiable_episodic_reward_fp64(
            soa_res,
            initial_nav_f64=init_nav,
            close_px_i64=tape.close_px_i64,
            w_dfl=tape.w_dfl,
            fm8_partition_ids=tape.fm8_partition_ids,
            killswitch_gross_caps=tape.killswitch_gross_caps,
            max_gross_leverage=max_gross_f,
            max_abs_weight=max_abs_f,
            cn_t1_locked_weights=tape.cn_t1_locked_weights,
            config=rcfg,
        )

        # Compute per-step log-return net rewards + exact DFL Monte-Carlo return-to-go V^DFL(s_t)
        nav = np.maximum(soa_res.out_nav, 1e-12)
        nav_chain = np.concatenate([np.full((k_grid, 1), init_nav, dtype=np.float64), nav], axis=1)
        step_rewards = np.log(nav_chain[:, 1:] / nav_chain[:, :-1])  # [K, T]
        # Subtract terminal bridge + antihack penalty at final step to preserve full episode credit
        step_rewards[:, -1] -= (
            rcfg.lambda_bridge * br.terminal_bridge_penalty
            + rcfg.lambda_hack * br.antihack_penalty
            + rcfg.lambda_cvar * br.smooth_cvar_dd
        )

        # Exact Stage-3 DFL return-to-go V^DFL(s_t) from the exact (1.0, 1.0) rollout!
        v_dfl_t = np.zeros((t_cnt,), dtype=np.float64)
        running_g = 0.0
        for t in range(t_cnt - 1, -1, -1):
            running_g = float(step_rewards[dfl_idx, t]) + gamma_f * running_g
            v_dfl_t[t] = running_g

        # Flatten K_grid * T transitions into contiguous FP32 tensors
        m_total = k_grid * t_cnt
        w_dfl_arr = np.broadcast_to(tape.w_dfl[None, :, :], (k_grid, t_cnt, n_cnt)).reshape(
            m_total, n_cnt
        )
        w_prev_base = np.concatenate(
            [np.zeros((k_grid, 1, n_cnt), dtype=np.float64), w_grid_all[:, :-1, :]], axis=1
        )
        w_prev_arr = w_prev_base.reshape(m_total, n_cnt)
        ctx_arr = np.broadcast_to(
            tape.context_features[None, :, :, :], (k_grid, t_cnt, n_cnt, tape.context_dim)
        ).reshape(m_total, n_cnt, tape.context_dim)
        act_dw = np.clip((w_grid_all - w_dfl_64[None, :, :]), -0.99 * dmax, 0.99 * dmax).reshape(
            m_total, n_cnt
        )
        act_u = np.arctanh(np.clip(act_dw / dmax, -0.995, 0.995))

        next_w_dfl_seq = np.concatenate([tape.w_dfl[1:], tape.w_dfl[-1:]], axis=0)
        next_w_dfl_arr = np.broadcast_to(
            next_w_dfl_seq[None, :, :], (k_grid, t_cnt, n_cnt)
        ).reshape(m_total, n_cnt)
        next_w_prev_arr = w_grid_all.reshape(m_total, n_cnt)
        next_ctx_seq = np.concatenate(
            [tape.context_features[1:], tape.context_features[-1:]], axis=0
        )
        next_ctx_arr = np.broadcast_to(
            next_ctx_seq[None, :, :, :], (k_grid, t_cnt, n_cnt, tape.context_dim)
        ).reshape(m_total, n_cnt, tape.context_dim)

        done_grid = np.zeros((k_grid, t_cnt), dtype=np.float32)
        done_grid[:, -1] = 1.0
        v_dfl_grid = np.broadcast_to(v_dfl_t[None, :], (k_grid, t_cnt))
        dec_ts_grid = np.broadcast_to(tape.decision_ts_ns[None, :], (k_grid, t_cnt)).reshape(
            m_total
        )
        mat_ts_grid = np.broadcast_to(tape.label_matured_ts_ns[None, :], (k_grid, t_cnt)).reshape(
            m_total
        )

        return cls(
            w_dfl=torch.tensor(w_dfl_arr, dtype=torch.float32),
            w_prev=torch.tensor(w_prev_arr, dtype=torch.float32),
            context=torch.tensor(ctx_arr, dtype=torch.float32),
            action_delta_w=torch.tensor(act_dw, dtype=torch.float32),
            action_latent_u=torch.tensor(act_u, dtype=torch.float32),
            reward=torch.tensor(step_rewards.reshape(m_total), dtype=torch.float32),
            next_w_dfl=torch.tensor(next_w_dfl_arr, dtype=torch.float32),
            next_w_prev=torch.tensor(next_w_prev_arr, dtype=torch.float32),
            next_context=torch.tensor(next_ctx_arr, dtype=torch.float32),
            done=torch.tensor(done_grid.reshape(m_total), dtype=torch.float32),
            v_dfl_ref=torch.tensor(v_dfl_grid.reshape(m_total), dtype=torch.float32),
            fm8_partition_ids=fm8_t,
            decision_ts_ns=np.ascontiguousarray(dec_ts_grid, dtype=np.int64),
            matured_ts_ns=np.ascontiguousarray(mat_ts_grid, dtype=np.int64),
            data_mode=tape.data_mode,
            n_grid_trajectories=k_grid,
        )


class _PerAssetFM8SafeCritic(nn.Module):
    """Pure-FP32 per-asset Q(s, a) critic with isolated deterministic initialization."""

    def __init__(self, context_dim: int, hidden_dim: int = 64, *, init_seed: int = 42) -> None:
        super().__init__()
        in_dim = context_dim + 4  # [ctx, w_dfl, w_prev, dw_base, action_delta_w]
        prev_rng = torch.get_rng_state()
        try:
            self.in_norm_weight = nn.Parameter(torch.ones(in_dim, dtype=torch.float32))
            self.fc1 = nn.Linear(in_dim, hidden_dim, dtype=torch.float32)
            self.fc2 = nn.Linear(hidden_dim, hidden_dim, dtype=torch.float32)
            self.q_head = nn.Linear(hidden_dim, 1, dtype=torch.float32)
        finally:
            torch.set_rng_state(prev_rng)
        self._init_isolated(init_seed)

    def _init_isolated(self, seed: int) -> None:
        with torch.no_grad():
            gen = torch.Generator().manual_seed(int(seed))
            for layer in (self.fc1, self.fc2, self.q_head):
                bound = 1.0 / math.sqrt(float(layer.in_features))
                layer.weight.copy_(
                    (torch.rand(layer.weight.shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0)
                    * bound
                )
                layer.bias.zero_()

    def forward(
        self,
        w_dfl: Tensor,
        w_prev: Tensor,
        context: Tensor,
        action_delta_w: Tensor,
    ) -> Tensor:
        w_dfl_64 = w_dfl.to(dtype=torch.float64)
        w_prev_64 = w_prev.to(device=w_dfl_64.device, dtype=torch.float64)
        ctx_64 = context.to(device=w_dfl_64.device, dtype=torch.float64)
        act_64 = action_delta_w.to(device=w_dfl_64.device, dtype=torch.float64)
        amax = torch.maximum(
            torch.maximum(w_dfl_64.detach().abs(), w_prev_64.detach().abs()),
            act_64.detach().abs(),
        )
        if ctx_64.shape[-1] > 0:
            amax = torch.maximum(amax, ctx_64.detach().abs().amax(dim=-1))
        f_scale = torch.where(amax > 1e150, amax, torch.ones_like(amax))
        w_dfl_s = w_dfl_64 / f_scale
        w_prev_s = w_prev_64 / f_scale
        x64 = torch.cat(
            [
                ctx_64 / f_scale.unsqueeze(-1),
                w_dfl_s.unsqueeze(-1),
                w_prev_s.unsqueeze(-1),
                (w_dfl_s - w_prev_s).unsqueeze(-1),
                (act_64 / f_scale).unsqueeze(-1),
            ],
            dim=-1,
        )
        xn = fp64_safe_rmsnorm(x64, self.in_norm_weight).to(dtype=torch.float32)
        h = F.silu(self.fc1(xn))
        h = F.silu(self.fc2(h))
        # Return mean over assets in FP64 for numerically stable scalar Q(s, a)
        return _guard_autograd_fp32(
            self.q_head(h).squeeze(-1).to(dtype=torch.float64).mean(dim=-1), self
        )


class _PerAssetFM8SafeValue(nn.Module):
    """Pure-FP32 per-asset expectile state value V_psi(s) with isolated initialization."""

    def __init__(self, context_dim: int, hidden_dim: int = 64, *, init_seed: int = 43) -> None:
        super().__init__()
        in_dim = context_dim + 3  # [ctx, w_dfl, w_prev, dw_base]
        prev_rng = torch.get_rng_state()
        try:
            self.in_norm_weight = nn.Parameter(torch.ones(in_dim, dtype=torch.float32))
            self.fc1 = nn.Linear(in_dim, hidden_dim, dtype=torch.float32)
            self.fc2 = nn.Linear(hidden_dim, hidden_dim, dtype=torch.float32)
            self.v_head = nn.Linear(hidden_dim, 1, dtype=torch.float32)
        finally:
            torch.set_rng_state(prev_rng)
        self._init_isolated(init_seed)

    def _init_isolated(self, seed: int) -> None:
        with torch.no_grad():
            gen = torch.Generator().manual_seed(int(seed))
            for layer in (self.fc1, self.fc2, self.v_head):
                bound = 1.0 / math.sqrt(float(layer.in_features))
                layer.weight.copy_(
                    (torch.rand(layer.weight.shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0)
                    * bound
                )
                layer.bias.zero_()

    def forward(self, w_dfl: Tensor, w_prev: Tensor, context: Tensor) -> Tensor:
        w_dfl_64 = w_dfl.to(dtype=torch.float64)
        w_prev_64 = w_prev.to(device=w_dfl_64.device, dtype=torch.float64)
        ctx_64 = context.to(device=w_dfl_64.device, dtype=torch.float64)
        amax = torch.maximum(w_dfl_64.detach().abs(), w_prev_64.detach().abs())
        if ctx_64.shape[-1] > 0:
            amax = torch.maximum(amax, ctx_64.detach().abs().amax(dim=-1))
        f_scale = torch.where(amax > 1e150, amax, torch.ones_like(amax))
        w_dfl_s = w_dfl_64 / f_scale
        w_prev_s = w_prev_64 / f_scale
        x64 = torch.cat(
            [
                ctx_64 / f_scale.unsqueeze(-1),
                w_dfl_s.unsqueeze(-1),
                w_prev_s.unsqueeze(-1),
                (w_dfl_s - w_prev_s).unsqueeze(-1),
            ],
            dim=-1,
        )
        xn = fp64_safe_rmsnorm(x64, self.in_norm_weight).to(dtype=torch.float32)
        h = F.silu(self.fc1(xn))
        h = F.silu(self.fc2(h))
        return _guard_autograd_fp32(
            self.v_head(h).squeeze(-1).to(dtype=torch.float64).mean(dim=-1), self
        )


@dataclass(frozen=True)
class IQLCalQLConfig:
    """Configuration for conservative offline `OfflineIQLCalQLExecutionTrainer` (`RL-Arm C`)."""

    expectile_tau: float = 0.60
    gamma: float = 0.95
    cql_alpha: float = 0.50
    n_ood_samples: int = 4
    awr_beta: float = 3.0
    awr_max_weight: float = 5.0
    beta_kl_dfl: float = 0.05
    ema_tau: float = 0.05
    critic_hidden_dim: int = 64
    lr_critic: float = 3e-3
    lr_value: float = 3e-3
    lr_policy: float = 2e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        _require_finite_float(
            self.expectile_tau,
            "expectile_tau",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
        )
        _require_finite_float(self.gamma, "gamma", min_value=0.0, max_value=1.0)
        _require_finite_float(self.cql_alpha, "cql_alpha", min_value=0.0)
        _require_strict_int(self.n_ood_samples, "n_ood_samples", min_value=2)
        _require_finite_float(self.awr_beta, "awr_beta", min_value=0.0, strict_min=True)
        _require_finite_float(self.awr_max_weight, "awr_max_weight", min_value=1.0)
        _require_finite_float(self.beta_kl_dfl, "beta_kl_dfl", min_value=0.0)
        _require_finite_float(
            self.ema_tau, "ema_tau", min_value=0.0, max_value=1.0, strict_min=True
        )
        _require_strict_int(self.critic_hidden_dim, "critic_hidden_dim", min_value=8)
        for fname in ("lr_critic", "lr_value", "lr_policy", "grad_clip_norm"):
            _require_finite_float(getattr(self, fname), fname, min_value=0.0, strict_min=True)
        _require_finite_float(self.weight_decay, "weight_decay", min_value=0.0)
        _require_strict_int(self.seed, "seed", min_value=0)


@dataclass(frozen=True)
class IQLCalQLStepReceipt:
    """Auditable receipt from one offline `OfflineIQLCalQLExecutionTrainer.train_step`."""

    step_index: int
    value_expectile_loss: float
    critic_td_loss: float
    calql_penalty_loss: float
    policy_awr_loss: float
    mean_q_data: float
    mean_q_ood_raw: float
    mean_q_ood_cal: float
    mean_v_dfl_ref: float
    min_cal_q_minus_vdfl: float  # Certified >= 0.000e+00 (Cal-QL lower bound!)
    ood_gap_data_minus_ood: float
    grad_norm_critic_fp64: float
    grad_norm_policy_fp64: float
    awr_saturation_frac: float = 0.0


class OfflineIQLCalQLExecutionTrainer:
    """Conservative Offline IQL (Kostrikov et al. 2022) + Cal-QL (Nakamoto et al. 2023) Trainer.

    - Pure IEEE `FP32` Twin Critic `Q_1, Q_2`, target Twin Critic `Q_bar_1, Q_bar_2`,
      Expectile Value `V_psi` (`tau = 0.60`), and `F5ExecutionOverlayPolicy`.
    - Enforces Cal-QL lower bound `Q_tilde(s, a) = max(Q(s, a), V^DFL(s))` in exact `FP64`-
      stable LogSumExp Bellman penalty so OOD actions are penalized conservatively without
      collapsing Q below Stage-3 DFL reference value!
    - Strictly offline over logged matured `WorldStepperV3SoA` trajectories (zero online
      exploration risk).
    """

    def __init__(
        self,
        policy: F5ExecutionOverlayPolicy,
        config: IQLCalQLConfig | None = None,
    ) -> None:
        if not isinstance(policy, F5ExecutionOverlayPolicy):
            raise TypeError(f"policy must be F5ExecutionOverlayPolicy, got {type(policy).__name__}")
        assert_stage4_rl_f5_only(
            policy.config.family_id, architecture_variant=policy.config.architecture_variant
        )
        assert_strict_ieee_fp32_runtime(module=policy)
        self.policy = policy
        self.config = IQLCalQLConfig() if config is None else config

        c_dim = self.policy.config.context_dim
        h_dim = self.config.critic_hidden_dim
        # Isolated per-module generators: zero mutation of global PyTorch RNG state!
        base_seed = int(self.config.seed) * 10_007 + 15
        self.q1 = _PerAssetFM8SafeCritic(c_dim, h_dim, init_seed=base_seed + 1)
        self.q2 = _PerAssetFM8SafeCritic(c_dim, h_dim, init_seed=base_seed + 2)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)
        for p in (*self.q1_target.parameters(), *self.q2_target.parameters()):
            p.requires_grad_(False)
        self.v_net = _PerAssetFM8SafeValue(c_dim, h_dim, init_seed=base_seed + 3)

        self.opt_q = torch.optim.AdamW(
            [*self.q1.parameters(), *self.q2.parameters()],
            lr=self.config.lr_critic,
            weight_decay=self.config.weight_decay,
        )
        self.opt_v = torch.optim.AdamW(
            self.v_net.parameters(),
            lr=self.config.lr_value,
            weight_decay=self.config.weight_decay,
        )
        self.opt_pi = torch.optim.AdamW(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=self.config.lr_policy,
            weight_decay=self.config.weight_decay,
        )
        self._step_index: int = 0

    def calibrated_q_value_fp64(
        self,
        w_dfl: Tensor,
        w_prev: Tensor,
        context: Tensor,
        action_delta_w: Tensor,
        v_dfl_ref: Tensor,
    ) -> Tensor:
        """Return Cal-QL lower-bounded Q-value `max(min(Q1, Q2), V^DFL(s))` in FP64."""
        assert_strict_ieee_fp32_runtime(
            w_dfl,
            w_prev,
            context,
            action_delta_w,
            v_dfl_ref,
            module=(self.q1, self.q2),
            require_float=True,
        )
        q_min = torch.minimum(
            self.q1(w_dfl, w_prev, context, action_delta_w),
            self.q2(w_dfl, w_prev, context, action_delta_w),
        )
        return _guard_autograd_fp32(
            torch.maximum(q_min, v_dfl_ref.to(device=q_min.device, dtype=torch.float64)),
            module=(self.q1, self.q2),
        )

    @staticmethod
    def _expectile_loss_fp64(diff: Tensor, tau: float) -> Tensor:
        """Exact 53-bit IEEE FP64 expectile loss (no Python-float->FP32 where() downcast!)."""
        d64 = diff.to(dtype=torch.float64)
        w_neg = torch.full_like(d64, 1.0 - float(tau), dtype=torch.float64)
        w_pos = torch.full_like(d64, float(tau), dtype=torch.float64)
        weight = torch.where(d64 < 0.0, w_neg, w_pos)
        return _guard_autograd_fp32((weight * d64 * d64).mean())

    @staticmethod
    def _clip_grads_fp64(params: list[nn.Parameter], max_norm: float) -> float:
        sq = 0.0
        for p in params:
            if p.grad is not None:
                g64 = p.grad.detach().to(dtype=torch.float64)
                if not bool(torch.isfinite(g64).all().item()):
                    raise ValueError("Non-finite gradient in OfflineIQLCalQLExecutionTrainer")
                sq += float((g64 * g64).sum().item())
        gnorm = math.sqrt(sq)
        if gnorm > max_norm and gnorm > 0.0:
            scale = max_norm / gnorm
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(scale)
        return gnorm

    def train_step(
        self,
        dataset: OfflineExecutionDataset,
        *,
        cutoff_ts_ns: int | None = None,
        allow_mode_b_training: bool = False,
    ) -> IQLCalQLStepReceipt:
        """Execute one strictly offline IQL + Cal-QL + AWR update over matured dataset."""
        assert_strict_ieee_fp32_runtime(
            dataset.w_dfl,
            dataset.w_prev,
            dataset.context,
            dataset.action_delta_w,
            dataset.action_latent_u,
            dataset.reward,
            dataset.next_w_dfl,
            dataset.next_w_prev,
            dataset.next_context,
            dataset.done,
            dataset.v_dfl_ref,
            module=(self.policy, self.q1, self.q2, self.q1_target, self.q2_target, self.v_net),
            require_float=True,
        )
        _require_training_mode_a(
            dataset.data_mode,
            allow_mode_b_training=allow_mode_b_training,
            caller="OfflineIQLCalQLExecutionTrainer.train_step",
        )
        dec_ts, mat_ts = _validate_matured_oof_gate(
            dataset.decision_ts_ns,
            dataset.matured_ts_ns,
            cutoff_ts_ns=cutoff_ts_ns,
            data_mode=dataset.data_mode,
            name_prefix="offline_iql_calql",
        )
        if dataset.w_dfl.ndim != 2 or int(dataset.w_dfl.shape[0]) < 1:
            raise ValueError(
                f"dataset.w_dfl must have shape (M >= 1, N), got {tuple(dataset.w_dfl.shape)}"
            )
        m_cnt, n_assets = dataset.w_dfl.shape
        ctx_dim = self.policy.config.context_dim
        fm8_t = validate_fm8_partition_ids(dataset.fm8_partition_ids, expected_n=n_assets)
        if dec_ts.shape != (m_cnt,) or mat_ts.shape != (m_cnt,):
            raise ValueError(
                f"OfflineExecutionDataset timestamp shapes dec={dec_ts.shape}, mat={mat_ts.shape} "
                f"must both match transition count ({m_cnt},)"
            )
        if (
            tuple(dataset.w_prev.shape) != (m_cnt, n_assets)
            or tuple(dataset.context.shape) != (m_cnt, n_assets, ctx_dim)
            or tuple(dataset.action_delta_w.shape) != (m_cnt, n_assets)
            or tuple(dataset.action_latent_u.shape) != (m_cnt, n_assets)
            or tuple(dataset.next_w_dfl.shape) != (m_cnt, n_assets)
            or tuple(dataset.next_w_prev.shape) != (m_cnt, n_assets)
            or tuple(dataset.next_context.shape) != (m_cnt, n_assets, ctx_dim)
            or tuple(dataset.reward.shape) != (m_cnt,)
            or tuple(dataset.done.shape) != (m_cnt,)
            or tuple(dataset.v_dfl_ref.shape) != (m_cnt,)
        ):
            raise ValueError("OfflineExecutionDataset tensor shapes are inconsistent")
        v_dfl_64 = dataset.v_dfl_ref.to(dtype=torch.float64)
        r_64 = dataset.reward.to(dtype=torch.float64)
        done_64 = dataset.done.to(dtype=torch.float64)
        if not bool(((done_64 == 0.0) | (done_64 == 1.0)).all().item()):
            raise ValueError("OfflineExecutionDataset.done must contain strictly binary {0.0, 1.0}")

        # 1. Expectile Value V_psi(s) update (tau = 0.60, Kostrikov et al. 2022)
        self.opt_v.zero_grad(set_to_none=True)
        with torch.no_grad():
            q_targ = torch.minimum(
                self.q1_target(
                    dataset.w_dfl, dataset.w_prev, dataset.context, dataset.action_delta_w
                ),
                self.q2_target(
                    dataset.w_dfl, dataset.w_prev, dataset.context, dataset.action_delta_w
                ),
            )
        v_pred = self.v_net(dataset.w_dfl, dataset.w_prev, dataset.context)
        loss_v = self._expectile_loss_fp64(q_targ - v_pred, self.config.expectile_tau)
        loss_v.backward()
        self._clip_grads_fp64(list(self.v_net.parameters()), self.config.grad_clip_norm)
        self.opt_v.step()

        # 2. Twin Critic Q_1, Q_2 update with Cal-QL Lower Bound (Nakamoto et al. 2023)
        self.opt_q.zero_grad(set_to_none=True)
        with torch.no_grad():
            v_next = self.v_net(dataset.next_w_dfl, dataset.next_w_prev, dataset.next_context)
            td_target = r_64 + self.config.gamma * (1.0 - done_64) * v_next

        q1_data = self.q1(dataset.w_dfl, dataset.w_prev, dataset.context, dataset.action_delta_w)
        q2_data = self.q2(dataset.w_dfl, dataset.w_prev, dataset.context, dataset.action_delta_w)
        # Strictly coercive quadratic Bellman TD loss (Nakamoto et al., NeurIPS 2023 Cal-QL):
        # unlike Huber loss (bounded slope delta=0.1), quadratic TD dominates any linear CQL push!
        td_loss = F.mse_loss(q1_data, td_target) + F.mse_loss(q2_data, td_target)

        # Sample OOD actions strictly in [-max_delta_weight, +max_delta_weight] (no env queries!)
        n_ood = self.config.n_ood_samples
        gen = torch.Generator().manual_seed(self.config.seed + 7919 * (self._step_index + 1))
        dmax = float(self.policy.config.max_delta_weight)
        a_ood = (
            torch.rand((n_ood, m_cnt, n_assets), generator=gen, dtype=torch.float32) * 2.0 - 1.0
        ) * dmax
        # Include extreme boundary OOD corners in sample slot 0 to stress conservatism
        a_ood[0] = torch.sign(a_ood[0] + 1e-6) * dmax

        q1_ood_list: list[Tensor] = []
        q2_ood_list: list[Tensor] = []
        for k_i in range(n_ood):
            q1_ood_list.append(self.q1(dataset.w_dfl, dataset.w_prev, dataset.context, a_ood[k_i]))
            q2_ood_list.append(self.q2(dataset.w_dfl, dataset.w_prev, dataset.context, a_ood[k_i]))
        q1_ood_raw = torch.stack(q1_ood_list, dim=-1)  # [M, n_ood]
        q2_ood_raw = torch.stack(q2_ood_list, dim=-1)  # [M, n_ood]

        # Exact Cal-QL lower-bound calibration: Q_tilde(s, a_ood) = max(Q(s, a_ood), V^DFL(s)).
        # Include q_k_data inside the logsumexp pool so calql_pen >= -log(n_ood + 1) everywhere,
        # making loss_q provably bounded below & strictly coercive for ALL cql_alpha >= 0!
        v_dfl_exp = v_dfl_64.unsqueeze(-1)
        q1_ood_cal = torch.maximum(q1_ood_raw, v_dfl_exp)
        q2_ood_cal = torch.maximum(q2_ood_raw, v_dfl_exp)

        log_n_pool = math.log(float(n_ood + 1))
        q1_pool = torch.cat([q1_ood_cal, q1_data.unsqueeze(-1)], dim=-1)
        q2_pool = torch.cat([q2_ood_cal, q2_data.unsqueeze(-1)], dim=-1)
        cql_pen_1 = (torch.logsumexp(q1_pool, dim=-1) - log_n_pool - q1_data).mean()
        cql_pen_2 = (torch.logsumexp(q2_pool, dim=-1) - log_n_pool - q2_data).mean()
        calql_pen = 0.5 * (cql_pen_1 + cql_pen_2)

        loss_q = td_loss + self.config.cql_alpha * calql_pen
        loss_q.backward()
        gnorm_q = self._clip_grads_fp64(
            [*self.q1.parameters(), *self.q2.parameters()], self.config.grad_clip_norm
        )
        self.opt_q.step()

        # Polyak EMA target critic update in FP64 -> pure FP32 params
        with torch.no_grad():
            tau_ema = self.config.ema_tau
            for p_src, p_tgt in zip(self.q1.parameters(), self.q1_target.parameters(), strict=True):
                p_tgt.copy_(
                    (
                        (1.0 - tau_ema) * p_tgt.to(dtype=torch.float64)
                        + tau_ema * p_src.to(dtype=torch.float64)
                    ).to(dtype=torch.float32)
                )
            for p_src, p_tgt in zip(self.q2.parameters(), self.q2_target.parameters(), strict=True):
                p_tgt.copy_(
                    (
                        (1.0 - tau_ema) * p_tgt.to(dtype=torch.float64)
                        + tau_ema * p_src.to(dtype=torch.float64)
                    ).to(dtype=torch.float32)
                )

        # 3. Clipped-Exp Advantage-Weighted Regression (AWR) policy update (strictly offline!)
        gnorm_pi = 0.0
        loss_pi_val = 0.0
        awr_sat_frac = 0.0
        if self.policy.config.enabled:
            self.opt_pi.zero_grad(set_to_none=True)
            with torch.no_grad():
                q_cal_data = self.calibrated_q_value_fp64(
                    dataset.w_dfl,
                    dataset.w_prev,
                    dataset.context,
                    dataset.action_delta_w,
                    dataset.v_dfl_ref,
                )
                v_cur = self.v_net(dataset.w_dfl, dataset.w_prev, dataset.context)
                adv_awr = q_cal_data - v_cur
                w_awr = torch.clamp(
                    torch.exp((self.config.awr_beta * adv_awr).clamp(min=-20.0, max=20.0)),
                    min=0.0,
                    max=self.config.awr_max_weight,
                )
                awr_sat_frac = float(
                    (w_awr >= (self.config.awr_max_weight - 1e-12))
                    .to(dtype=torch.float64)
                    .mean()
                    .item()
                )
            logp, kl_dfl, _ = self.policy.evaluate_actions(
                dataset.w_dfl,
                dataset.context,
                dataset.action_latent_u,
                w_prev=dataset.w_prev,
                fm8_partition_ids=fm8_t,
            )
            loss_pi = -(w_awr * logp).mean() + self.config.beta_kl_dfl * kl_dfl.mean()
            loss_pi.backward()
            gnorm_pi = self._clip_grads_fp64(
                [p for p in self.policy.parameters() if p.requires_grad],
                self.config.grad_clip_norm,
            )
            self.opt_pi.step()
            loss_pi_val = float(loss_pi.detach().item())

        with torch.no_grad():
            q_data_mean = float(0.5 * (q1_data.mean() + q2_data.mean()).item())
            q_ood_raw_mean = float(0.5 * (q1_ood_raw.mean() + q2_ood_raw.mean()).item())
            q_ood_cal_mean = float(0.5 * (q1_ood_cal.mean() + q2_ood_cal.mean()).item())
            min_cal_margin = float(
                torch.minimum(q1_ood_cal - v_dfl_exp, q2_ood_cal - v_dfl_exp).amin().item()
            )

        self._step_index += 1
        return IQLCalQLStepReceipt(
            step_index=self._step_index,
            value_expectile_loss=float(loss_v.detach().item()),
            critic_td_loss=float(td_loss.detach().item()),
            calql_penalty_loss=float(calql_pen.detach().item()),
            policy_awr_loss=loss_pi_val,
            mean_q_data=q_data_mean,
            mean_q_ood_raw=q_ood_raw_mean,
            mean_q_ood_cal=q_ood_cal_mean,
            mean_v_dfl_ref=float(v_dfl_64.mean().item()),
            min_cal_q_minus_vdfl=min_cal_margin,
            ood_gap_data_minus_ood=q_data_mean - q_ood_raw_mean,
            grad_norm_critic_fp64=gnorm_q,
            grad_norm_policy_fp64=gnorm_pi,
            awr_saturation_frac=awr_sat_frac,
        )


# ---------------------------------------------------------------------------
# Adversarial Crowding / Self-Play Stress Wrapper & 6-Gate Promotion Bar
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdversarialCrowdingReport:
    """`STRESS_EVAL_ONLY` crowding/liquidity-drain verification report calibrated to B4."""

    league_role: Literal["STRESS_EVAL_ONLY"]
    liquidity_drain_factor: float
    predator_impact_multiplier: float
    rl_shortfall_bps: float
    dfl_shortfall_bps: float
    predatory_shortfall_ratio: float
    rl_stressed_reward: float
    dfl_stressed_reward: float
    rl_killswitch_compliant: bool
    rl_antihack_clean: bool
    stress_gate_passed: bool
    stress_receipt_sha256: str


class AdversarialExecutionStressWrapper:
    """`STRESS_EVAL_ONLY` crowding/liquidity-drain & anti-reward-hacking verifier.

    Calibrated directly to frozen `B4` (`multiagent_selfplay_env.py` `MaStepConfigPy`:
    `mm_toxicity_k_ppb`, `pred_impact_k_ppb`, `mom_crowd_mult_ppb`, `ow_lambda_q32`).
    Never leaks simulated fills into policy training gradients (`real_edition_only`).
    """

    def __init__(
        self,
        *,
        ma_config: MaStepConfigPy | None = None,
        liquidity_drain_factor: float = 0.40,
        crowding_intensity: float = 1.50,
        max_shortfall_ratio_vs_dfl: float = 1.15,
        reward_config: VerifiableRewardConfig | None = None,
        omp_num_threads: int = 1,
    ) -> None:
        assert_strict_ieee_fp32_runtime()
        resolved_ma = MaStepConfigPy() if ma_config is None else ma_config
        if not isinstance(resolved_ma, MaStepConfigPy):
            raise TypeError(f"ma_config must be MaStepConfigPy, got {type(resolved_ma).__name__}")
        for field_nm in (
            "pred_impact_k_ppb",
            "mm_toxicity_k_ppb",
            "mom_crowd_mult_ppb",
            "ow_lambda_q32",
        ):
            _require_strict_int(
                getattr(resolved_ma, field_nm), f"ma_config.{field_nm}", min_value=0
            )
        self.ma_config = resolved_ma
        self.liquidity_drain_factor = _require_finite_float(
            liquidity_drain_factor,
            "liquidity_drain_factor",
            min_value=0.05,
            max_value=1.0,
        )
        self.crowding_intensity = _require_finite_float(
            crowding_intensity, "crowding_intensity", min_value=0.0
        )
        self.max_shortfall_ratio_vs_dfl = _require_finite_float(
            max_shortfall_ratio_vs_dfl, "max_shortfall_ratio_vs_dfl", min_value=1.0
        )
        self.reward_config = VerifiableRewardConfig() if reward_config is None else reward_config
        self.omp_num_threads = _require_strict_int(omp_num_threads, "omp_num_threads", min_value=0)

    def build_stressed_tape(self, tape: ModeARolloutTape) -> tuple[ModeARolloutTape, float]:
        """Construct non-mutating crowding & liquidity-drain stressed tape calibrated to B4."""
        assert_strict_ieee_fp32_runtime()
        tape.validate()
        t_cnt, n_cnt = tape.n_steps, tape.n_assets
        # Calibrate predatory/crowding impact multiplier from frozen B4 MaStepConfigPy!
        b4_pred_bps = float(self.ma_config.pred_impact_k_ppb) * 1e-5
        b4_mm_bps = float(self.ma_config.mm_toxicity_k_ppb) * 1e-5
        b4_crowd = float(self.ma_config.mom_crowd_mult_ppb) / 1e9
        pred_mult = 1.0 + self.crowding_intensity * (
            0.05 * b4_pred_bps + 0.02 * b4_mm_bps + 0.5 * b4_crowd
        )
        if not math.isfinite(pred_mult):
            raise OverflowError("predator_impact_multiplier overflowed to non-finite")
        pred_mult = max(1.0, pred_mult)

        base_adv = (
            tape.adv_micro
            if tape.adv_micro is not None
            else np.full((t_cnt, n_cnt), 5_000_000 * QTY_MICRO_SCALE, dtype=np.int64)
        )
        stressed_adv = np.maximum(
            QTY_MICRO_SCALE,
            _safe_scale_i64_array(base_adv, self.liquidity_drain_factor, "adv_micro", min_value=0),
        )
        base_comm = (
            tape.commission_ppb
            if tape.commission_ppb is not None
            else np.full((t_cnt, n_cnt), 150_000, dtype=np.int64)
        )
        # Add B4-calibrated spread widening under crowding with strict int64 overflow check
        extra_spread_ppb = _safe_scale_i64_scalar(
            self.ma_config.pred_impact_k_ppb,
            self.crowding_intensity * 0.05,
            "extra_spread_ppb",
            min_value=0,
        )
        if base_comm.size > 0 and int(base_comm.max()) > _INT64_MAX - extra_spread_ppb:
            raise OverflowError(
                f"stressed commission_ppb overflow: max(base_comm)={int(base_comm.max())} + "
                f"extra_spread_ppb={extra_spread_ppb} > INT64_MAX"
            )
        stressed_comm = np.ascontiguousarray(base_comm.astype(np.int64) + extra_spread_ppb)

        base_cfg = (
            tape.stepper_config
            if tape.stepper_config is not None
            else WorldStepperConfig(
                world_seed=42,
                env_id=0,
                ow_lambda_trans_q32=self.ma_config.ow_lambda_q32,
                ow_lambda_perm_q32=self.ma_config.ow_lambda_q32 // 2,
                backend="cpp",
            )
        )
        ow_trans_scaled = max(
            1,
            _safe_scale_i64_scalar(
                base_cfg.ow_lambda_trans_q32, pred_mult, "ow_lambda_trans_q32", min_value=0
            ),
        )
        ow_perm_scaled = max(
            1,
            _safe_scale_i64_scalar(
                base_cfg.ow_lambda_perm_q32, pred_mult, "ow_lambda_perm_q32", min_value=0
            ),
        )
        stressed_cfg = WorldStepperConfig(
            world_seed=base_cfg.world_seed,
            env_id=base_cfg.env_id,
            rho_ow_step_q32=base_cfg.rho_ow_step_q32,
            rho_refill_q32=base_cfg.rho_refill_q32,
            ow_lambda_trans_q32=ow_trans_scaled,
            ow_lambda_perm_q32=ow_perm_scaled,
            strict_depl_overflow=base_cfg.strict_depl_overflow,
            backend="cpp",
            pnl_horizons=base_cfg.pnl_horizons,
        )
        stressed = ModeARolloutTape(
            initial_assets=[a.clone() for a in tape.initial_assets],
            initial_cash_femto=tape.initial_cash_femto,
            decision_ts_ns=tape.decision_ts_ns.copy(),
            open_ts_ns=tape.open_ts_ns.copy(),
            close_ts_ns=tape.close_ts_ns.copy(),
            label_matured_ts_ns=tape.label_matured_ts_ns.copy(),
            prev_close_px_i64=tape.prev_close_px_i64.copy(),
            open_px_i64=tape.open_px_i64.copy(),
            close_px_i64=tape.close_px_i64.copy(),
            fm8_partition_ids=tape.fm8_partition_ids.copy(),
            w_dfl=tape.w_dfl.copy(),
            context_features=tape.context_features.copy(),
            adv_micro=stressed_adv,
            sigma_q32=None if tape.sigma_q32 is None else tape.sigma_q32.copy(),
            commission_ppb=stressed_comm,
            sell_tax_ppb=None if tape.sell_tax_ppb is None else tape.sell_tax_ppb.copy(),
            buy_tax_ppb=None if tape.buy_tax_ppb is None else tape.buy_tax_ppb.copy(),
            borrow_rate_ppb=None if tape.borrow_rate_ppb is None else tape.borrow_rate_ppb.copy(),
            funding_rate_ppb=None
            if tape.funding_rate_ppb is None
            else tape.funding_rate_ppb.copy(),
            bar_tradability_bits=(
                None if tape.bar_tradability_bits is None else tape.bar_tradability_bits.copy()
            ),
            new_session_day=None if tape.new_session_day is None else tape.new_session_day.copy(),
            killswitch_gross_caps=(
                None if tape.killswitch_gross_caps is None else tape.killswitch_gross_caps.copy()
            ),
            cn_t1_locked_weights=(
                None if tape.cn_t1_locked_weights is None else tape.cn_t1_locked_weights.copy()
            ),
            stepper_config=stressed_cfg,
            data_mode=tape.data_mode,
            enforce_fm8_single_market=tape.enforce_fm8_single_market,
        )
        return stressed, pred_mult

    def evaluate_stress(
        self,
        policy: F5ExecutionOverlayPolicy,
        tape: ModeARolloutTape,
        *,
        cutoff_ts_ns: int | None = None,
        closed_loop_w_prev: bool = False,
    ) -> AdversarialCrowdingReport:
        """Run `STRESS_EVAL_ONLY` crowding/liquidity-drain verification vs Stage-3 DFL."""
        assert_strict_ieee_fp32_runtime(module=policy)
        _require_strict_bool(closed_loop_w_prev, "closed_loop_w_prev")
        assert_stage4_rl_f5_only(
            policy.config.family_id, architecture_variant=policy.config.architecture_variant
        )
        tape.validate(cutoff_ts_ns=cutoff_ts_ns)
        stressed_tape, pred_mult = self.build_stressed_tape(tape)

        w_dfl_t = torch.from_numpy(np.ascontiguousarray(stressed_tape.w_dfl, dtype=np.float32))
        ctx_t = torch.from_numpy(
            np.ascontiguousarray(stressed_tape.context_features, dtype=np.float32)
        )
        fm8_t = torch.from_numpy(
            np.ascontiguousarray(stressed_tape.fm8_partition_ids, dtype=np.int64)
        )
        ks_t = (
            None
            if stressed_tape.killswitch_gross_caps is None
            else torch.from_numpy(
                np.ascontiguousarray(stressed_tape.killswitch_gross_caps, dtype=np.float32)
            )
        )
        lock_t = (
            None
            if stressed_tape.cn_t1_locked_weights is None
            else torch.from_numpy(
                np.ascontiguousarray(stressed_tape.cn_t1_locked_weights, dtype=np.float32)
            )
        )

        with torch.no_grad():
            if not closed_loop_w_prev:
                w_prev_t = torch.cat([torch.zeros_like(w_dfl_t[:1]), w_dfl_t[:-1]], dim=0)
                rl_w_exec_t = policy(
                    w_dfl_t,
                    ctx_t,
                    fm8_t,
                    w_prev=w_prev_t,
                    killswitch_gross_cap=ks_t,
                    cn_t1_locked_weights=lock_t,
                    deterministic=True,
                ).w_exec_fp32
            else:
                w_steps: list[Tensor] = []
                w_prev_cur = torch.zeros_like(w_dfl_t[0])
                for t_idx in range(stressed_tape.n_steps):
                    step_out = policy(
                        w_dfl_t[t_idx],
                        ctx_t[t_idx],
                        fm8_t,
                        w_prev=w_prev_cur,
                        killswitch_gross_cap=None if ks_t is None else ks_t[t_idx],
                        cn_t1_locked_weights=None if lock_t is None else lock_t[t_idx],
                        deterministic=True,
                    )
                    w_prev_cur = step_out.w_exec_fp32
                    w_steps.append(w_prev_cur)
                rl_w_exec_t = torch.stack(w_steps, dim=0)
            eff_cap = _resolve_killswitch_gross_cap(
                ks_t,
                None,
                max_gross_leverage=policy.config.max_gross_leverage,
                batch_shape=(stressed_tape.n_steps,),
                device=w_dfl_t.device,
            )
            dfl_proj_64, _ = _project_weights_fm8_feasible_fp64(
                w_dfl_t,
                fm8_t,
                max_abs_weight=policy.config.max_abs_weight,
                eff_gross_cap=eff_cap,
                cn_t1_locked=lock_t,
                market_neutral_non_cn=policy.config.market_neutral_non_cn,
            )

        # Execute BOTH RL overlay (world 0) and Stage-3 DFL (world 1) in ONE C++20 SoA call!
        w_pair = np.stack(
            [
                rl_w_exec_t.detach().cpu().numpy().astype(np.float64),
                dfl_proj_64.detach().cpu().numpy().astype(np.float64),
            ],
            axis=0,
        )
        stepper, bar_kw = stressed_tape.build_soa_stepper(n_worlds=2, cost_multiplier=1.0)
        res = stepper.rollout_soa(
            **bar_kw,
            target_weights=np.ascontiguousarray(w_pair, dtype=np.float64),
            max_abs_weight=policy.config.max_abs_weight,
            gross_leverage_cap=policy.config.max_gross_leverage,
            omp_num_threads=self.omp_num_threads,
            compute_sha256=True,
            record_trades=True,
        )
        init_nav = float(stepper.initial_accounts[0].nav_femto) / float(FEMTO_SCALE)
        br = compute_verifiable_episodic_reward_fp64(
            res,
            initial_nav_f64=init_nav,
            close_px_i64=stressed_tape.close_px_i64,
            w_dfl=stressed_tape.w_dfl,
            fm8_partition_ids=stressed_tape.fm8_partition_ids,
            killswitch_gross_caps=stressed_tape.killswitch_gross_caps,
            max_gross_leverage=policy.config.max_gross_leverage,
            max_abs_weight=policy.config.max_abs_weight,
            cn_t1_locked_weights=stressed_tape.cn_t1_locked_weights,
            market_neutral_non_cn=policy.config.market_neutral_non_cn,
            config=self.reward_config,
        )

        # Implementation shortfall in bps = total realized execution costs / initial_nav * 10,000
        rl_sf_bps = (float(res.out_step_costs[0].sum()) / max(init_nav, 1e-12)) * 1e4
        dfl_sf_bps = (float(res.out_step_costs[1].sum()) / max(init_nav, 1e-12)) * 1e4
        sf_ratio = rl_sf_bps / max(dfl_sf_bps, 1e-9) if rl_sf_bps > 0.0 else 0.0

        # Check unweighted per-world KillSwitch / CN_A violations (immune to weight=0.0!)
        audit = br.antihack_audit
        rl_ks_ok = (float(audit.max_killswitch_excess_per_world[0]) <= 0.0) and (
            not bool(audit.cn_short_violation_per_world[0])
        )
        rl_hack_ok = rl_ks_ok and (float(audit.total_antihack_penalty[0]) <= 0.05)
        passed = rl_ks_ok and rl_hack_ok and (sf_ratio <= self.max_shortfall_ratio_vs_dfl)

        h = hashlib.sha256()
        h.update(res.trajectory_sha256_hex(0).encode("ascii"))
        h.update(res.trajectory_sha256_hex(1).encode("ascii"))
        return AdversarialCrowdingReport(
            league_role="STRESS_EVAL_ONLY",
            liquidity_drain_factor=self.liquidity_drain_factor,
            predator_impact_multiplier=pred_mult,
            rl_shortfall_bps=rl_sf_bps,
            dfl_shortfall_bps=dfl_sf_bps,
            predatory_shortfall_ratio=sf_ratio,
            rl_stressed_reward=float(br.total_reward[0]),
            dfl_stressed_reward=float(br.total_reward[1]),
            rl_killswitch_compliant=rl_ks_ok,
            rl_antihack_clean=rl_hack_ok,
            stress_gate_passed=bool(passed),
            stress_receipt_sha256=h.hexdigest(),
        )


@dataclass(frozen=True)
class Stage4PromotionVerdict:
    """Fail-closed 6-gate Stage-4 RL survival bar verdict (Bracket 5)."""

    promoted: bool
    deployed_stage: Literal["STAGE_4_F5_RL_OVERLAY", "STAGE_3_FROZEN_DFL"]
    gate_1_sharpe_1x_2x_dominance: bool
    gate_2_crps_preservation: bool
    gate_3_turnover_discipline: bool
    gate_4_tail_drawdown_non_degradation: bool
    gate_5_antihack_killswitch_clean: bool
    gate_6_adversarial_stress_veto: bool
    failed_gates: tuple[str, ...]


def evaluate_stage4_six_gate_promotion(
    *,
    rl_sharpe_1x: float,
    rl_sharpe_2x: float,
    dfl_sharpe_1x: float,
    dfl_sharpe_2x: float,
    delta_crps_pct: float,
    rl_turnover: float,
    dfl_turnover: float,
    rl_max_drawdown: float,
    dfl_max_drawdown: float,
    rl_cvar_95: float,
    dfl_cvar_95: float,
    rl_killswitch_compliant: bool,
    rl_antihack_clean: bool,
    predatory_shortfall_ratio: float,
    gbdt_sharpe_1x: float | None = None,
) -> Stage4PromotionVerdict:
    """Enforce the exact 6-gate Stage-4 RL survival bar (auto-fallback to Stage-3 DFL!).

    All parameters are validated unconditionally BEFORE any boolean conjunction so invalid
    values (`NaN`, `+-Inf`, sub-FP32 scalars, `bool`-as-float, `int`-as-bool) can never
    bypass validation via Python `and` short-circuiting.

    Sign convention:
    - `rl_cvar_95` and `dfl_cvar_95` are **return-space** CVaR values (typically `<= 0.0`,
      where higher / less-negative is better; distinct from loss-space `smooth_cvar_dd >= 0.0`).
    - When `gbdt_sharpe_1x` is provided, Gate 1 requires
      `rl_sharpe_1x > max(0.0, dfl_sharpe_1x, gbdt_sharpe_1x)`.
    - For full 3-seed tournament promotion (`{42, 43, 44}`), use
      `evaluate_stage4_multiseed_promotion(...)`.
    """
    assert_strict_ieee_fp32_runtime()
    # Unconditional eager validation of EVERY argument (zero short-circuit bypass!)
    rl_s1 = _require_finite_float(rl_sharpe_1x, "rl_sharpe_1x")
    rl_s2 = _require_finite_float(rl_sharpe_2x, "rl_sharpe_2x")
    dfl_s1 = _require_finite_float(dfl_sharpe_1x, "dfl_sharpe_1x")
    dfl_s2 = _require_finite_float(dfl_sharpe_2x, "dfl_sharpe_2x")
    gbdt_s1 = (
        None if gbdt_sharpe_1x is None else _require_finite_float(gbdt_sharpe_1x, "gbdt_sharpe_1x")
    )
    d_crps = _require_finite_float(delta_crps_pct, "delta_crps_pct")
    rl_to = _require_finite_float(rl_turnover, "rl_turnover", min_value=0.0)
    dfl_to = _require_finite_float(dfl_turnover, "dfl_turnover", min_value=0.0)
    rl_mdd = _require_finite_float(rl_max_drawdown, "rl_max_drawdown", min_value=0.0)
    dfl_mdd = _require_finite_float(dfl_max_drawdown, "dfl_max_drawdown", min_value=0.0)
    rl_cv = _require_finite_float(rl_cvar_95, "rl_cvar_95")
    dfl_cv = _require_finite_float(dfl_cvar_95, "dfl_cvar_95")
    ks_ok = _require_strict_bool(rl_killswitch_compliant, "rl_killswitch_compliant")
    ah_ok = _require_strict_bool(rl_antihack_clean, "rl_antihack_clean")
    pred_sr = _require_finite_float(
        predatory_shortfall_ratio, "predatory_shortfall_ratio", min_value=0.0
    )

    s1_floor = max(0.0, dfl_s1) if gbdt_s1 is None else max(0.0, dfl_s1, gbdt_s1)
    g1 = (rl_s1 > s1_floor) and (rl_s2 > max(0.0, dfl_s2))
    g2 = d_crps <= 1.0
    g3 = rl_to <= 1.10 * max(dfl_to, 1e-9)
    g4 = (rl_mdd <= dfl_mdd + 0.015) and (rl_cv >= dfl_cv - 0.002)
    g5 = ks_ok and ah_ok
    g6 = pred_sr <= 1.15

    gates = {
        "gate_1_sharpe_1x_2x_dominance": g1,
        "gate_2_crps_preservation": g2,
        "gate_3_turnover_discipline": g3,
        "gate_4_tail_drawdown_non_degradation": g4,
        "gate_5_antihack_killswitch_clean": g5,
        "gate_6_adversarial_stress_veto": g6,
    }
    failed = tuple(k for k, v in gates.items() if not v)
    promoted = len(failed) == 0
    return Stage4PromotionVerdict(
        promoted=promoted,
        deployed_stage="STAGE_4_F5_RL_OVERLAY" if promoted else "STAGE_3_FROZEN_DFL",
        gate_1_sharpe_1x_2x_dominance=g1,
        gate_2_crps_preservation=g2,
        gate_3_turnover_discipline=g3,
        gate_4_tail_drawdown_non_degradation=g4,
        gate_5_antihack_killswitch_clean=g5,
        gate_6_adversarial_stress_veto=g6,
        failed_gates=failed,
    )


@dataclass(frozen=True)
class MultiSeedStage4PromotionVerdict:
    """Fail-closed multi-seed Stage-4 RL consensus promotion verdict (Bracket 5)."""

    promoted: bool
    deployed_stage: Literal["STAGE_4_F5_RL_OVERLAY", "STAGE_3_FROZEN_DFL"]
    required_seeds: int
    evaluated_seeds: tuple[int, ...]
    per_seed_verdicts: dict[int, Stage4PromotionVerdict]
    failed_seeds: tuple[int, ...]
    failed_gates_by_seed: dict[int, tuple[str, ...]]


def evaluate_stage4_multiseed_promotion(
    seed_metrics: dict[int, dict[str, Any]],
    *,
    required_seeds: int = 3,
) -> MultiSeedStage4PromotionVerdict:
    """Enforce simultaneous 6-gate Stage-4 survival across `>= required_seeds` distinct seeds.

    Evaluates and validates EVERY seed unconditionally (no short-circuiting across seeds).
    Default `required_seeds=3` matches the canonical `{42, 43, 44}` tournament bar: Stage-4
    promotes ONLY if all 6 gates pass on EVERY seed; otherwise falls back to Stage-3 DFL.
    """
    assert_strict_ieee_fp32_runtime()
    req_n = _require_strict_int(required_seeds, "required_seeds", min_value=1)
    if not isinstance(seed_metrics, dict):
        raise TypeError(
            f"seed_metrics must be dict[int, dict[str, Any]], got {type(seed_metrics).__name__}"
        )
    validated_seeds: list[int] = []
    for key in seed_metrics:
        if type(key) is not int:
            raise TypeError(
                f"seed key must be exact int (no bool/subclass), got {type(key).__name__}"
            )
        if key < 0:
            raise ValueError(f"seed key must be non-negative (>= 0), got {key}")
        validated_seeds.append(key)
    if len(validated_seeds) < req_n:
        raise ValueError(
            f"STAGE4_MULTISEED_INSUFFICIENT: got {len(validated_seeds)} distinct seed(s), "
            f"require >= {req_n}."
        )
    ordered_seeds = tuple(sorted(validated_seeds))
    verdicts: dict[int, Stage4PromotionVerdict] = {}
    for seed in ordered_seeds:
        metrics = seed_metrics[seed]
        if not isinstance(metrics, dict):
            raise TypeError(
                f"seed_metrics[{seed}] must be dict of keyword metrics, "
                f"got {type(metrics).__name__}"
            )
        verdicts[seed] = evaluate_stage4_six_gate_promotion(**metrics)

    failed_seeds = tuple(s for s in ordered_seeds if not verdicts[s].promoted)
    failed_by_seed = {s: verdicts[s].failed_gates for s in failed_seeds}
    promoted = len(failed_seeds) == 0
    return MultiSeedStage4PromotionVerdict(
        promoted=promoted,
        deployed_stage="STAGE_4_F5_RL_OVERLAY" if promoted else "STAGE_3_FROZEN_DFL",
        required_seeds=req_n,
        evaluated_seeds=ordered_seeds,
        per_seed_verdicts=verdicts,
        failed_seeds=failed_seeds,
        failed_gates_by_seed=failed_by_seed,
    )
