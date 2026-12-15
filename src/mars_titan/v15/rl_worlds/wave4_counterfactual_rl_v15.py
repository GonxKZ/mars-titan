#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 4 Pillar B: Counterfactual RL & Certified 11+1 Promotion Gate (Locks 5–6).

Implements the 3-Model Locked Wave 4 Counterfactual RL & Certification Specification
(`#844` Persistent Codex Astra Team #5 + `#855` Neon XHigh + `#867` Carbon High) cleanly in
`scratch/` with ZERO repository edits, ZERO top-level `torch` import, ZERO bare `assert`s,
strict IEEE-754 FP64/FP32 + exact integer `OW2` arithmetic, `#419` strict standalone family
isolation (`F1..F5`), `0-ULP` OFF reversibility, and `O(N)` / `O(NK)` scaling to `N = 15,000`.

Core Locked Guarantees Implemented:
  1. Phase-0 Causal & Seal Guards (`P0-01..04`, `P0-09`, `RL-W4-01..03b`):
     - Rejects `Mode B` (`>= 19723`), `EVAL` (`> 18627`), `Reserve` (`13149..14609`),
       `np.ma.MaskedArray`, non-int epoch days/asset IDs, and sub-FP32 dtypes.
     - Structural `DecisionViewV15[t]` vs `ExecutionViewV15[t+1]` split (`0` next-open halt leak).
     - `MaturedOriginLagQueue` (`lag >= 2`, `mat_day <= current_day`) curing `P0-03`.
     - Full `4`-dict SFT restore manifest (`model`, `decoupled`, `f5_tabm`, `fp_head_b`).
     - Full `7`-channel `0-ULP` uint64 bitwise OR-XOR (`alpha, sigma, q, ep, fp_u/d/s`).
  2. Lock 1 Exact `OW2` Unit Conversions (`T5-AUD-01`):
     - Exact root-dollar energy `E_OW2_USD = 0.5 * sum((j_T_Q32 / 2^32)^2)` (matches `U:386`).
     - Exact pre-trade GP price overhang `I_pre = (alpha_P * h_P + alpha_T * h_T) / 2^96`.
  3. Lock 5 `OW2` `GP_f`, `4`-Action `A1+`, Unbiased `K=5` Continuation & `21`-Param Ridge LCB:
     - `4`-action `A1+ = {a_0_mand, a_05_half, a_1_gp, a_R_derisk}` (`190.20 MiB` @ `N=15k`).
     - Mandatory `5%` ADV participation cap on ALL actions INCLUDING PIT exits (`P0-11`, `M03`).
     - Unbiased `K=5` continuing-book differential utility with `OW2` energy, `ES05` tail cost,
       and non-censored halted-inventory penalty (`0` `P30/P32` bias, `0` `P08` censorship).
     - Expanding purged OOF pre-DEV folds (`<= 17149`, embargo `>= 7d`, pre-fold SFT & calibrator).
     - `21`-param (`6` causal features + intercept) paired-diff Ridge + circular block-bootstrap
       with central fit separated from resamples and per-resample standardization (`M11`).
     - Strictly standalone `StandaloneFamilyRLAdapter` (`#419`) with `0-ULP` OFF `GP_f` fallback.
  4. Lock 6 Certified `11+1` Promotion Gate & Tri-State Verdict (`ADMIT / REJECT / INCONCLUSIVE`):
     - Exact Rockafellar–Uryasev `ES05` (`M06`), `O(NK)` factor `VaR05` (`M05`), gross `i128`
       ledger turnover (`M10`), `Dual DSR >= 0.95` (`STAT-01`), `8`-block CPCV/CSCV
       `PBO <= 0.10` (`STAT-02`), `27`-cell `STRESS-01`, `CRASH-01`, discretionary `ENTRY-01`,
       all `7/7` `0-femto` accounting receipts, immutable `GATE_Z_FIXED` (`M12`),
       and standalone per-family deployment decoupled from `5/5` universal claims (`T5-AUD-06`).
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import re
import sys
import unicodedata
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Any, Literal, Self
from urllib.parse import unquote

import numpy as np

# ---------------------------------------------------------------------------
# 0. Canonical Constants, Immutable Seals & Typed Exceptions
# ---------------------------------------------------------------------------

FamilyCode = Literal["F1", "F2", "F3", "F4", "F5"]
ActionName = Literal["a_0_mand", "a_05_half", "a_1_gp", "a_R_derisk"]
GateVerdict = Literal["ADMIT", "REJECT", "INCONCLUSIVE"]

CANONICAL_FAMILIES: tuple[FamilyCode, ...] = ("F1", "F2", "F3", "F4", "F5")
ACTION_NAMES_A1_PLUS: tuple[ActionName, ...] = (
    "a_0_mand",
    "a_05_half",
    "a_1_gp",
    "a_R_derisk",
)
NON_GP_ACTIONS_A1_PLUS: tuple[ActionName, ...] = (
    "a_0_mand",
    "a_05_half",
    "a_R_derisk",
)

CRITIC_FEATURE_NAMES_V15: tuple[str, ...] = (
    "gp_net_edge_over_wait",
    "ow2_trans_energy_over_nav",
    "epistemic_to_edge_smooth",
    "executable_l1_dist_to_gp",
    "prudential_dd_solvency",
    "signed_adverse_fp_prob",
)

# Canonical UTC epoch-day boundaries (Mode-A Discovery / Reserve / EVAL / Mode-B seals)
MIN_VALID_EPOCH_DAY: int = -16071  # 1926-01-01 (DS1 historical floor!)
RESERVE_2006_START_DAY: int = 13149  # 2006-01-01 (SEALED!)
RESERVE_2009_END_DAY: int = 14609  # 2009-12-31 (SEALED!)
PRE_DEV_TRAIN_MAX_DAY: int = 17149  # 2016-12-14 (strict pre-DEV OOF RL ceiling!)
CAL_STAGE2_MAX_DAY: int = 17335  # 2017-06-18
CAL_RL_MAX_DAY: int = 17521  # 2017-12-21
DEV_START_DAY: int = 17533  # 2018-01-02
DISCOVERY_MAX_EPOCH_DAY: int = 18627  # 2020-12-31 (strict pre-EVAL wall!)
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 (SEALED FOREVER!)

# Exact C++20 `v15_exact_math.hpp` fixed-point scales (Lock 1)
PRICE_TICK_SCALE: int = 1_000_000_000  # 10^9
QTY_MICRO_SCALE: int = 1_000_000  # 10^6
FEMTO_SCALE: int = 1_000_000_000_000_000  # 10^15 == PRICE_TICK_SCALE * QTY_MICRO_SCALE
Q32_ONE: int = 1 << 32
Q64_ONE: int = 1 << 64
Q96_ONE: int = 1 << 96
OW2_MAX_I64: int = (1 << 63) - 1  # matches verify_ow_mode2_commit2_blueprint.py:32
OW2_PULLBACK_DEN: int = 1 << 30  # exact Astra §23 pullback denominator (D = 2^30)

CANONICAL_HORIZONS: frozenset[str] = frozenset(
    {"H_O2O", "H_C2C", "H_1D", "H_5D", "H_10D", "H_21D", "H_63D", "H_126D"}
)
FORBIDDEN_HORIZONS: frozenset[str] = frozenset(
    {"O20", "H_O20", "4H_STUB", "H_4H_STUB", "UNSUPPORTED_4H"}
)
BANNED_SOURCE_TOKENS: tuple[str, ...] = (
    "scaler_train",
    "mode_b",
    "modeb",
    "intraday_10tf_v2",
    "quantmind",
    "omni_5fam",
    "static_gics",
    "static_sic",
)

# Immutable Lock-6 Promotion Gate Thresholds (STRICTLY DECOUPLED from critic `z_score`!)
GATE_Z_FIXED: float = 1.96
GATE_MIN_DELTA_SR_2X: float = 0.15
GATE_MIN_DELTA_SR_3X: float = 0.0
GATE_MAX_DD_DETERIORATION: float = 0.01
GATE_MAX_ES05_RATIO: float = 1.00
GATE_MIN_DSR: float = 0.95
GATE_MAX_PBO: float = 0.10
GATE_STRESS_FEES: tuple[int, ...] = (1, 2, 3)
GATE_STRESS_IMPACTS: tuple[int, ...] = (1, 2, 4)
GATE_STRESS_SPREADS: tuple[int, ...] = (1, 2, 3)

# Lock-6 `ENTRY-01` Discretionary Participation Thresholds
ENTRY01_MAX_TAU_IDX: int = 4
ENTRY01_MIN_ENTRY_GROSS: float = 0.25
ENTRY01_MIN_MEAN_GROSS: float = 0.50
ENTRY01_MIN_DISC_FILL_FRAC: float = 76.0 / 756.0
ENTRY01_MIN_EXPOSED_FRAC: float = 152.0 / 756.0

# Exact 7 Comparator Accounting Receipt Keys (closing `P24` 6/7 survivors!)
REQUIRED_ACCOUNTING_RECEIPT_KEYS: tuple[str, ...] = (
    "rl_1x",
    "rl_2x",
    "rl_3x",
    "gp_2x",
    "gp_3x",
    "det_wait_2x",
    "gp01_v2",
)

# Complete canonical gate receipt schema (`T6-P0-G02`: partial receipts are never aggregated!)
REQUIRED_HARD_CHECK_KEYS: tuple[str, ...] = (
    "preflight_all_metrics_finite",
    "preflight_metric_domains_valid",
    "preflight_stat_01_trial_counts",
    "preflight_step_returns_valid",
    "preflight_trajectory_risk_consistent",
    "preflight_sharpe_and_stat_evidence_consistent",
    "preflight_comparator_identity_bound",
    "preflight_ckpt_4dict_restored",
    "preflight_step_sha256_verified",
    "gate_2_delta_sr_3x_ge_0",
    "gate_4_max_dd_deterioration_le_001",
    "gate_5_es05_le_gp",
    "gate_6_gp01_v2_pass",
    "gate_8_7ch_xor_zero_and_sha",
    "gate_9_zero_state_action_mismatches",
    "gate_10_all_7_comparators_0femto",
    "gate_11_zero_hidden_syncs",
    "stat_02_pbo_le_010",
    "stress_01_27cell_pass",
    "crash_01_no_extra_bankruptcy",
    "entry_01_discretionary_pass",
    *(f"acct_0femto_{k}" for k in REQUIRED_ACCOUNTING_RECEIPT_KEYS),
)
REQUIRED_SUPERIORITY_CHECK_KEYS: tuple[str, ...] = (
    "gate_1_delta_sr_2x_ge_015",
    "gate_1b_beats_det_wait_2x",
    "gate_3_paired_log_wealth_lcb_gt_0",
    "gate_7_h_frozen_lcb_gt_0",
    "stat_01_dsr_net_ge_095",
    "stat_01_dsr_active_ge_095",
    "crash_01_sample_sufficient",
)


class Wave4SealViolationError(RuntimeError):
    """Fail-closed seal error (Mode B, EVAL, Reserve, banned source, or MaskedArray)."""


class Wave4CausalViolationError(RuntimeError):
    """Fail-closed causality error (unmatured label, future open/halt, or backward fold leak)."""


class Wave4IntegrityError(RuntimeError):
    """Fail-closed integrity error (family mixing, recipe mismatch, XOR, or missing head)."""


# ---------------------------------------------------------------------------
# 1. Fail-Closed Validators, Provenance & Lag>=2 Matured Origin Queue
# ---------------------------------------------------------------------------


def validate_standalone_family(family: str) -> FamilyCode:
    """Enforce `#419` strict standalone family isolation (`F1..F5` only, ZERO `OMNI_5FAM`)."""
    if not isinstance(family, str):
        raise TypeError(f"FAMILY_MUST_BE_STR: got {type(family).__name__}")
    fam = family.strip().upper()
    if fam not in CANONICAL_FAMILIES:
        raise Wave4IntegrityError(
            f"CROSS_FAMILY_MIXING_OR_OMNI_FORBIDDEN (#419): expected one of "
            f"{CANONICAL_FAMILIES}, got {family!r}"
        )
    return fam  # type: ignore[return-value]


def validate_canonical_horizon(horizon: str) -> str:
    """Enforce `INV-84` typed canonical horizon names (rejects `O20`/`H_O20`/4h stubs)."""
    if not isinstance(horizon, str) or not horizon.strip():
        raise ValueError(f"INVALID_HORIZON_NAME: {horizon!r}")
    hu = horizon.strip().upper()
    if hu in FORBIDDEN_HORIZONS or hu not in CANONICAL_HORIZONS:
        raise ValueError(
            f"UNSUPPORTED_HORIZON (INV-84): {horizon!r} not in {sorted(CANONICAL_HORIZONS)}"
        )
    return hu


def _scan_nested_input(obj: Any, *, name: str, mode: Literal["fp", "int", "bool"]) -> None:
    """Recursively validate raw nested inputs BEFORE `np.asarray` coercion (`T5-R2-P0-01`)."""
    if isinstance(obj, np.ma.MaskedArray):
        raise Wave4SealViolationError(f"MASKED_ARRAY_FORBIDDEN ({name})")
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for item in obj.flat:
                _scan_nested_input(item, name=name, mode=mode)
            return
        if mode == "fp":
            if obj.dtype == np.bool_:
                raise TypeError(f"BOOL_FORBIDDEN_IN_FP_ARRAY ({name})")
            dt_s = str(obj.dtype).lower()
            if (
                obj.dtype.char not in ("f", "d")
                or obj.dtype.itemsize not in (4, 8)
                or "bfloat" in dt_s
                or "float8" in dt_s
            ):
                raise TypeError(f"STRICT_FP32_FP64_DTYPE_REQUIRED (#1934, {name}): got {obj.dtype}")
            return
        if mode == "int":
            if obj.dtype == np.bool_:
                raise TypeError(f"BOOL_FORBIDDEN_IN_INT_ARRAY ({name})")
            if obj.dtype.kind not in ("i", "u"):
                raise TypeError(f"INTEGER_DTYPE_REQUIRED ({name}): got {obj.dtype}")
            if obj.dtype.kind == "u" and obj.size > 0:
                max_u = int(np.max(obj))
                if max_u > OW2_MAX_I64:
                    raise OverflowError(
                        f"UINT_INT64_OVERFLOW ({name}): max={max_u} > {OW2_MAX_I64}"
                    )
            return
        if obj.dtype == np.bool_:
            return
        if obj.dtype.kind in ("i", "u"):
            if obj.size > 0 and not bool(np.all((obj == 0) | (obj == 1))):
                raise ValueError(f"NON_BINARY_BOOL_MASK ({name})")
            return
        raise TypeError(f"STRICT_BOOL_MASK_REQUIRED ({name}): got {obj.dtype}")

    if isinstance(obj, list | tuple | deque):
        for item in obj:
            _scan_nested_input(item, name=name, mode=mode)
        return

    if isinstance(obj, bool | np.bool_):
        if mode == "fp":
            raise TypeError(f"BOOL_FORBIDDEN_IN_FP_ARRAY ({name})")
        if mode == "int":
            raise TypeError(f"BOOL_FORBIDDEN_IN_INT_ARRAY ({name})")
        return

    if mode == "fp":
        if type(obj) not in (float, np.float32, np.float64):
            raise TypeError(
                f"STRICT_FP32_FP64_DTYPE_REQUIRED (#1934, {name}): got {type(obj).__name__}"
            )
        return
    if mode == "int":
        if not isinstance(obj, int | np.integer):
            raise TypeError(f"INTEGER_DTYPE_REQUIRED ({name}): got {type(obj).__name__}")
        iv = int(obj)
        if iv > OW2_MAX_I64 or iv < -(1 << 63):
            raise OverflowError(f"INT64_RANGE_OVERFLOW ({name}): value={iv}")
        return
    if isinstance(obj, int | np.integer):
        iv = int(obj)
        if iv not in (0, 1):
            raise ValueError(f"NON_BINARY_BOOL_MASK ({name}): got {iv}")
        return
    raise TypeError(f"STRICT_BOOL_MASK_REQUIRED ({name}): got {type(obj).__name__}")


def _deep_copy_payload(obj: Any) -> Any:
    """Recursively copy arrays (incl. `dtype.hasobject`) and containers for queue isolation."""
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject:
            return copy.deepcopy(obj)
        return obj.copy()
    if isinstance(obj, dict):
        return {k: _deep_copy_payload(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_copy_payload(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_deep_copy_payload(v) for v in obj)
    return copy.deepcopy(obj)


def _validate_strict_scalar_epoch_day(day: Any, *, label: str) -> int:
    """Require strict non-bool Python/NumPy integer and pass all Mode-A epoch-day seals."""
    if isinstance(day, bool | np.bool_) or not isinstance(day, int | np.integer):
        raise TypeError(f"STRICT_INT_EPOCH_DAY_REQUIRED ({label}): got {type(day).__name__}")
    d_int = int(day)
    validate_epoch_days_sealed([d_int], label=label)
    return d_int


def _is_valid_sha256_hex(val: Any) -> bool:
    """Return True iff `val` is a strict 64-character lowercase hexadecimal SHA-256 digest."""
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _require_strict_real_scalar(val: Any, *, name: str, finite: bool = True) -> float:
    """Strict non-bool int or IEEE FP32/FP64 scalar (rejects fp16/longdouble/str, `T6-A-P1-01`)."""
    if isinstance(val, bool | np.bool_) or not (
        isinstance(val, int | np.integer) or type(val) in (float, np.float32, np.float64)
    ):
        raise TypeError(f"STRICT_REAL_SCALAR_REQUIRED ({name}): got {type(val).__name__}")
    fv = float(val)
    if finite and not math.isfinite(fv):
        raise ValueError(f"NON_FINITE_SCALAR ({name}): {fv}")
    return fv


def validate_source_identifiers(source_names: Sequence[str]) -> None:
    """Reject empty, encoded/NFKC-obfuscated, control-char, traversal, or banned source names."""
    if isinstance(source_names, str | bytes) or not source_names:
        raise Wave4SealViolationError("EMPTY_SOURCE_IDENTIFIERS")
    for raw in source_names:
        if not isinstance(raw, str) or not raw.strip():
            raise Wave4SealViolationError(f"INVALID_SOURCE_IDENTIFIER: {raw!r}")
        cur = raw
        for _ in range(16):
            try:
                dec = unquote(cur, errors="strict")
            except UnicodeDecodeError as exc:
                raise Wave4SealViolationError(f"MALFORMED_PERCENT_UTF8_FORBIDDEN: {raw!r}") from exc
            nxt = unicodedata.normalize("NFKC", dec)
            if any(unicodedata.category(ch) == "Cc" for ch in nxt):
                raise Wave4SealViolationError(f"CONTROL_CHAR_SOURCE_FORBIDDEN: {raw!r}")
            nxt = "".join(ch for ch in nxt if unicodedata.category(ch) != "Cf")
            if nxt == cur:
                break
            cur = nxt
        if "%" in cur:
            raise Wave4SealViolationError(f"UNDECODED_PERCENT_SOURCE_FORBIDDEN: {raw!r}")
        s = cur.strip()
        if not s:
            raise Wave4SealViolationError(f"EMPTY_POST_DECODE_SOURCE_IDENTIFIER: {raw!r}")
        if ".." in s or "\\" in s or s.startswith("/"):
            raise Wave4SealViolationError(f"PATH_TRAVERSAL_SOURCE_FORBIDDEN: {raw!r}")
        norm = re.sub(r"[-./\s]+", "_", s.lower())
        for tok in BANNED_SOURCE_TOKENS:
            if tok in norm:
                raise Wave4SealViolationError(f"BANNED_SOURCE_TOKEN ({tok!r}) in {raw!r}")


def validate_strict_fp32_fp64_array(
    arr: Any,
    *,
    name: str,
    require_finite: bool = True,
    ndim: int | None = None,
) -> np.ndarray:
    """Reject `MaskedArray`, non-IEEE FP32/FP64 (incl. nested/longdouble), bools, non-finites."""
    _scan_nested_input(arr, name=name, mode="fp")
    a = np.asarray(arr)
    dt_s = str(a.dtype).lower()
    if (
        a.dtype.char not in ("f", "d")
        or a.dtype.itemsize not in (4, 8)
        or "bfloat" in dt_s
        or "float8" in dt_s
    ):
        raise TypeError(f"STRICT_FP32_FP64_DTYPE_REQUIRED (#1934, {name}): got {a.dtype}")
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"NDIM_MISMATCH ({name}): expected {ndim}, got {a.ndim}")
    out = np.ascontiguousarray(a, dtype=np.float64)
    if require_finite and out.size > 0 and not bool(np.all(np.isfinite(out))):
        raise ValueError(f"NON_FINITE_VALUES ({name})")
    return out


def validate_strict_int_array(arr: Any, *, name: str, ndim: int | None = None) -> np.ndarray:
    """Reject `MaskedArray` (incl. nested), floats, bools, objects, and `uint64 -> int64` wrap."""
    _scan_nested_input(arr, name=name, mode="int")
    a = np.asarray(arr)
    if a.dtype == np.bool_ or a.dtype.kind not in ("i", "u"):
        raise TypeError(f"INTEGER_DTYPE_REQUIRED ({name}): got {a.dtype}")
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"NDIM_MISMATCH ({name}): expected {ndim}, got {a.ndim}")
    if a.dtype.kind == "u" and a.size > 0:
        max_u = int(np.max(a))
        if max_u > OW2_MAX_I64:
            raise OverflowError(f"UINT_INT64_OVERFLOW ({name}): max={max_u} > {OW2_MAX_I64}")
    return np.ascontiguousarray(a, dtype=np.int64)


def validate_strict_bool_array(arr: Any, *, name: str, ndim: int | None = None) -> np.ndarray:
    """Reject `MaskedArray` (incl. nested), floats (`NaN -> True` trap!), and non-{0,1} ints."""
    _scan_nested_input(arr, name=name, mode="bool")
    a = np.asarray(arr)
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"NDIM_MISMATCH ({name}): expected {ndim}, got {a.ndim}")
    if a.dtype == np.bool_:
        return np.ascontiguousarray(a, dtype=bool)
    if a.dtype.kind in ("i", "u"):
        if a.size > 0 and not bool(np.all((a == 0) | (a == 1))):
            raise ValueError(f"NON_BINARY_BOOL_MASK ({name})")
        return np.ascontiguousarray(a.astype(bool), dtype=bool)
    raise TypeError(f"STRICT_BOOL_MASK_REQUIRED ({name}): got {a.dtype}")


def validate_epoch_days_sealed(
    days: Any,
    *,
    max_allowed_day: int = DISCOVERY_MAX_EPOCH_DAY,
    forbid_reserve: bool = True,
    require_monotonic: bool = True,
    label: str = "epoch_days",
) -> np.ndarray:
    """Fail-closed per-segment seal (`P0-01`): rejects Mode B, EVAL, Reserve, DS1<floor, Masked."""
    if not isinstance(forbid_reserve, bool) or not forbid_reserve:
        raise Wave4SealViolationError(
            f"DISCOVERY_SEALS_REQUIRED ({label}): forbid_reserve cannot be disabled"
        )
    if isinstance(max_allowed_day, bool | np.bool_) or not isinstance(
        max_allowed_day, int | np.integer
    ):
        raise TypeError(f"MAX_ALLOWED_DAY_MUST_BE_INT ({label})")
    max_day = int(max_allowed_day)
    if max_day >= MODE_B_EPOCH_DAY:
        raise Wave4SealViolationError(
            f"MODE_B_SEAL_VIOLATION ({label}): max_allowed_day={max_day} >= {MODE_B_EPOCH_DAY}"
        )
    if max_day > DISCOVERY_MAX_EPOCH_DAY:
        raise Wave4SealViolationError(
            f"EVAL_SEAL_VIOLATION ({label}): max_allowed_day={max_day} > {DISCOVERY_MAX_EPOCH_DAY}"
        )
    if RESERVE_2006_START_DAY <= max_day <= RESERVE_2009_END_DAY:
        raise Wave4SealViolationError(
            f"RESERVE_2006_2009_SEAL_VIOLATION ({label}): max_allowed_day={max_day}"
        )
    if max_day < MIN_VALID_EPOCH_DAY:
        raise Wave4SealViolationError(
            f"EPOCH_DAY_BELOW_DS1_FLOOR ({label}): "
            f"max_allowed_day={max_day} < {MIN_VALID_EPOCH_DAY}"
        )
    try:
        d_arr = validate_strict_int_array(days, name=label, ndim=1)
    except OverflowError as exc:
        raise Wave4SealViolationError(
            f"MODE_B_DAY_DETECTED_UINT_OVERFLOW ({label}): {exc}"
        ) from exc
    if d_arr.size == 0:
        raise ValueError(f"EMPTY_EPOCH_DAYS ({label})")
    if bool(np.any(d_arr >= MODE_B_EPOCH_DAY)):
        bad = int(d_arr[d_arr >= MODE_B_EPOCH_DAY][0])
        raise Wave4SealViolationError(f"MODE_B_DAY_DETECTED ({label}): day={bad}")
    if bool(np.any(d_arr > DISCOVERY_MAX_EPOCH_DAY)):
        bad = int(d_arr[d_arr > DISCOVERY_MAX_EPOCH_DAY][0])
        raise Wave4SealViolationError(
            f"EVAL_SEAL_VIOLATION ({label}): day={bad} > {DISCOVERY_MAX_EPOCH_DAY}"
        )
    if bool(np.any(d_arr > max_day)):
        bad = int(d_arr[d_arr > max_day][0])
        raise Wave4SealViolationError(
            f"DISCOVERY_SEAL_EXCEEDED ({label}): day={bad} > max_allowed_day={max_day}"
        )
    in_res = (d_arr >= RESERVE_2006_START_DAY) & (d_arr <= RESERVE_2009_END_DAY)
    if bool(np.any(in_res)):
        bad = int(d_arr[in_res][0])
        raise Wave4SealViolationError(f"RESERVE_2006_2009_DAY_DETECTED ({label}): day={bad}")
    if bool(np.any(d_arr < MIN_VALID_EPOCH_DAY)):
        bad = int(d_arr[d_arr < MIN_VALID_EPOCH_DAY][0])
        raise Wave4SealViolationError(
            f"EPOCH_DAY_BELOW_DS1_FLOOR ({label}): day={bad} < {MIN_VALID_EPOCH_DAY}"
        )
    if require_monotonic and d_arr.size > 1 and bool(np.any(np.diff(d_arr) <= 0)):
        raise ValueError(f"NON_MONOTONIC_EPOCH_DAYS ({label})")
    return d_arr


def validate_checkpoint_restore_manifest(
    checkpoint_state_keys: Sequence[str],
    restored_state_keys: Sequence[str],
    *,
    family: FamilyCode,
    state_digests_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Enforce `P0-04`/`M08`: all saved SFT heads (`model`, `decoupled`, `tabm`, `fp`) restored."""
    fam = validate_standalone_family(family)
    ckpt_set = {str(k) for k in checkpoint_state_keys}
    rest_set = {str(k) for k in restored_state_keys}
    required_core = {"model_state_dict", "decoupled_head_state_dict"}
    optional_if_present = {"f5_tabm_head_state_dict", "fp_head_b_state_dict"}
    expected = set(required_core) | (ckpt_set & optional_if_present)
    if fam == "F5" and "f5_tabm_head_state_dict" in ckpt_set:
        expected.add("f5_tabm_head_state_dict")
    missing_in_ckpt = sorted(required_core - ckpt_set)
    if missing_in_ckpt:
        raise Wave4IntegrityError(f"CHECKPOINT_MISSING_CORE_DICTS ({fam}): {missing_in_ckpt}")
    missing_restored = sorted(expected - rest_set)
    if missing_restored:
        raise Wave4IntegrityError(
            f"INCOMPLETE_SFT_RESTORE (P0-04/M08, {fam}): omitted {missing_restored}"
        )
    h = hashlib.sha256()
    h.update(f"V15_CKPT_MANIFEST|{fam}|".encode())
    digest_map: dict[str, str] = {}
    for key in sorted(expected):
        dig = "" if state_digests_sha256 is None else state_digests_sha256.get(key, "")
        if state_digests_sha256 is not None:
            if not _is_valid_sha256_hex(dig):
                raise Wave4IntegrityError(f"INVALID_STATE_DICT_SHA256 ({key}): {dig!r}")
            digest_map[key] = str(dig)
        h.update(f"{key}={dig}|".encode())
    return {
        "family": fam,
        "restored_keys": sorted(expected),
        "all_present_heads_restored": True,
        "state_digests_sha256": digest_map,
        "manifest_sha256": h.hexdigest(),
    }


@dataclass(frozen=True)
class PendingOriginEntry:
    """Single origin queued until its exact `H_O2O` label matures (`mat_day <= current_day`)."""

    origin_day: int
    maturity_day: int
    payload: Any


class MaturedOriginLagQueue:
    """Exact fail-closed session-indexed `lag >= 2` queue (`P0-03` / `RL-W4-03b` / `M09`).

    Session counter `_session_idx` advances strictly once per monotonic trading day (NOT per
    `push_origin` call!), preventing BOTH multi-push same-day lag-1 leakage AND abstained-day
    deadlocks. Deep-copies array/container payloads on push and pop, and flushes across `> 30`d
    Reserve gaps.
    """

    def __init__(self, *, min_lag_sessions: int = 2, max_calendar_gap_days: int = 30) -> None:
        if isinstance(min_lag_sessions, bool | np.bool_) or not isinstance(
            min_lag_sessions, int | np.integer
        ):
            raise TypeError(f"MIN_LAG_MUST_BE_INT: got {type(min_lag_sessions).__name__}")
        if isinstance(max_calendar_gap_days, bool | np.bool_) or not isinstance(
            max_calendar_gap_days, int | np.integer
        ):
            raise TypeError(f"MAX_GAP_MUST_BE_INT: got {type(max_calendar_gap_days).__name__}")
        if int(min_lag_sessions) < 2:
            raise Wave4CausalViolationError(
                f"H_O2O_REQUIRES_MIN_LAG_GE_2 (P0-03): got {min_lag_sessions}"
            )
        if int(max_calendar_gap_days) < 1:
            raise ValueError(f"MAX_CALENDAR_GAP_MUST_BE_GE_1: {max_calendar_gap_days}")
        if int(max_calendar_gap_days) > 30:
            raise Wave4SealViolationError(
                f"MAX_CALENDAR_GAP_EXCEEDS_30_RESERVE_GUARD: {max_calendar_gap_days} > 30"
            )
        self._min_lag_sessions = int(min_lag_sessions)
        self._max_gap_days = int(max_calendar_gap_days)
        self._buf: deque[tuple[int, PendingOriginEntry]] = deque()
        self._session_idx: int = -1
        self._last_day: int | None = None

    def reset(self) -> None:
        self._buf.clear()
        self._session_idx = -1
        self._last_day = None

    def pop_matured(self, current_day: int) -> list[PendingOriginEntry]:
        """Advance trading session clock and release strictly matured origins (`lag >= 2`)."""
        d = _validate_strict_scalar_epoch_day(current_day, label="matured_queue_current_day")
        if self._last_day is not None:
            if d <= self._last_day:
                raise Wave4CausalViolationError(
                    f"NON_MONOTONIC_QUEUE_DAY: prev={self._last_day}, cur={d}"
                )
            if (d - self._last_day) > self._max_gap_days:
                self._buf.clear()
        self._last_day = d
        self._session_idx += 1

        matured: list[PendingOriginEntry] = []
        remaining: deque[tuple[int, PendingOriginEntry]] = deque()
        for enq_session, entry in self._buf:
            if (
                entry.maturity_day <= d
                and (self._session_idx - enq_session) >= self._min_lag_sessions
            ):
                matured.append(
                    PendingOriginEntry(
                        origin_day=entry.origin_day,
                        maturity_day=entry.maturity_day,
                        payload=_deep_copy_payload(entry.payload),
                    )
                )
            else:
                remaining.append((enq_session, entry))
        self._buf = remaining
        return matured

    def push_origin(self, *, origin_day: int, maturity_day: int, payload: Any) -> None:
        """Enqueue a sealed origin at `origin_day` maturing strictly at `maturity_day`."""
        od = _validate_strict_scalar_epoch_day(origin_day, label="matured_queue_origin_day")
        md = _validate_strict_scalar_epoch_day(maturity_day, label="matured_queue_maturity_day")
        if md <= od:
            raise Wave4CausalViolationError(
                f"INVALID_MATURITY_DAY (P0-03): maturity_day={md} <= origin_day={od}"
            )
        if od <= RESERVE_2009_END_DAY and md >= RESERVE_2006_START_DAY:
            raise Wave4SealViolationError(
                f"RESERVE_SPANNING_ORIGIN_MATURITY: origin_day={od}..maturity_day={md}"
            )
        if (md - od) > self._max_gap_days:
            raise Wave4CausalViolationError(
                f"MATURITY_HORIZON_EXCEEDS_MAX_GAP (T6-A-P0-03): {md - od} > {self._max_gap_days}"
            )
        if self._last_day is None:
            self._last_day = od
            self._session_idx = 0
        elif od < self._last_day:
            raise Wave4CausalViolationError(
                f"BACKWARD_ORIGIN_DAY (P0-03): origin_day={od} < last_day={self._last_day}"
            )
        elif od > self._last_day:
            if (od - self._last_day) > self._max_gap_days:
                self._buf.clear()
            self._last_day = od
            self._session_idx += 1
        self._buf.append(
            (
                self._session_idx,
                PendingOriginEntry(
                    origin_day=od,
                    maturity_day=md,
                    payload=_deep_copy_payload(payload),
                ),
            )
        )


class HiddenSyncGuardV15:
    """Runtime guard verifying `0` PyTorch host synchronizations in audited pure-FP64 RL paths."""

    def __init__(self) -> None:
        self.violations: list[str] = []
        self._saved: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> Self:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return self
        guard = self

        def _wrap(obj: Any, attr: str, label: str, *, gpu_only: bool = False) -> None:
            orig = getattr(obj, attr, None)
            if orig is None:
                return

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                if not gpu_only or (
                    args and getattr(getattr(args[0], "device", None), "type", "cpu") != "cpu"
                ):
                    guard.violations.append(label)
                return orig(*args, **kwargs)

            self._saved.append((obj, attr, orig))
            setattr(obj, attr, _wrapped)

        tensor_cls = getattr(torch_mod, "Tensor", None)
        if tensor_cls is not None:
            _wrap(tensor_cls, "item", "torch.Tensor.item")
            _wrap(tensor_cls, "tolist", "torch.Tensor.tolist")
            _wrap(tensor_cls, "cpu", "torch.Tensor.cpu(gpu)", gpu_only=True)
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None:
            _wrap(cuda_mod, "synchronize", "torch.cuda.synchronize")
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        for obj, attr, orig in reversed(self._saved):
            setattr(obj, attr, orig)
        self._saved.clear()


# ---------------------------------------------------------------------------
# 2. Lock 1 Exact `OW2` Root-Dollar Unit & Energy Conversions (`T5-AUD-01`)
# ---------------------------------------------------------------------------


def trunc0_div_int(num: int, den: int) -> int:
    """Exact C++ integer truncation toward zero (`num / den` for positive `den`)."""
    n = _require_strict_int_scalar(num, name="num")
    d = _require_strict_int_scalar(den, name="den")
    if d <= 0:
        raise ValueError(f"DENOMINATOR_MUST_BE_POSITIVE: {d}")
    if n >= 0:
        return n // d
    return -((-n) // d)


def compute_ow2_alpha_q64_exact(
    open_px_i64: int,
    adv_micro_i64: int,
    sigma_q32_u64: int,
    lam_q32_u64: int,
) -> int:
    """Exact `U:245–268` Q64 liquidity root: `isqrt(floor(lam * sigma * F * B^2 / (p * a)))`."""
    p = _require_strict_int_scalar(open_px_i64, name="open_px_i64")
    a = _require_strict_int_scalar(adv_micro_i64, name="adv_micro_i64")
    s = _require_strict_int_scalar(sigma_q32_u64, name="sigma_q32_u64")
    lam = _require_strict_int_scalar(lam_q32_u64, name="lam_q32_u64")
    if p <= 0 or a <= 0:
        raise ValueError(f"OW2_INVALID_PRICE_OR_ADV (M02): open_px={p}, adv_micro={a}")
    if s < 0 or lam < 0:
        raise ValueError(f"OW2_NEGATIVE_SIGMA_OR_LAMBDA: sigma={s}, lam={lam}")
    if s == 0 or lam == 0:
        return 0
    num = lam * s * FEMTO_SCALE * Q64_ONE
    q = num // (p * a)
    return math.isqrt(q)


def compute_ow2_stored_energy_femto_exact(
    jp_q32: np.ndarray | Sequence[int],
    jt_q32: np.ndarray | Sequence[int],
) -> int:
    """Exact femto-USD Gatheral energy `sum(floor(F * (jp^2 + jt^2) / (2 * 2^64)))` (Lock 1)."""
    jp = validate_strict_int_array(jp_q32, name="jp_q32", ndim=1)
    jt = validate_strict_int_array(jt_q32, name="jt_q32", ndim=1)
    if jp.shape != jt.shape:
        raise ValueError(f"OW2_STATE_SHAPE_MISMATCH: {jp.shape} vs {jt.shape}")
    total_femto = 0
    den = 2 * Q64_ONE
    for p_v, t_v in zip(jp.tolist(), jt.tolist(), strict=True):
        total_femto += (FEMTO_SCALE * (p_v * p_v + t_v * t_v)) // den
    return int(total_femto)


def compute_ow2_transient_energy_usd(jt_q32: np.ndarray | Sequence[int]) -> float:
    """Exact USD Gatheral transient energy `0.5 * sum((j_T_Q32 / 2^32)^2)` (`T5-AUD-01`)."""
    jt = validate_strict_int_array(jt_q32, name="jt_q32", ndim=1)
    if jt.size == 0:
        return 0.0
    # Compute sum of exact integer squares first to avoid catastrophic FP cancellation
    sq_sum = 0
    for v in jt.tolist():
        sq_sum += v * v
    return float(sq_sum) / float(2 * Q64_ONE)


def compute_ow2_pretrade_overhang_rel(
    jp_q32: np.ndarray | Sequence[int],
    jt_q32: np.ndarray | Sequence[int],
    *,
    gamma_q32: int,
    open_px_i64: np.ndarray | Sequence[int],
    adv_micro_i64: np.ndarray | Sequence[int],
    sigma_q32: np.ndarray | Sequence[int],
    lam_p_q32: int,
    lam_t_q32: int,
) -> np.ndarray:
    """Exact pre-trade overhang `I_pre = (alpha_P*h_P + alpha_T*h_T) / 2^96` (Lock 1).

    Fixes `R:1050` unit mismatch and fails closed on non-positive `adv_micro`/`open_px` (`M02`).
    """
    g = _require_strict_int_scalar(gamma_q32, name="gamma_q32")
    lp = _require_strict_int_scalar(lam_p_q32, name="lam_p_q32")
    lt = _require_strict_int_scalar(lam_t_q32, name="lam_t_q32")
    if g < 0 or g > Q32_ONE:
        raise ValueError(f"INVALID_GAMMA_Q32: {g}")
    jp = validate_strict_int_array(jp_q32, name="jp_q32", ndim=1)
    jt = validate_strict_int_array(jt_q32, name="jt_q32", ndim=1)
    px = validate_strict_int_array(open_px_i64, name="open_px_i64", ndim=1)
    adv = validate_strict_int_array(adv_micro_i64, name="adv_micro_i64", ndim=1)
    sig = validate_strict_int_array(sigma_q32, name="sigma_q32", ndim=1)
    n = int(jp.shape[0])
    if not (jt.shape[0] == n and px.shape[0] == n and adv.shape[0] == n and sig.shape[0] == n):
        raise ValueError("OW2_OVERHANG_LENGTH_MISMATCH")
    out = np.zeros((n,), dtype=np.float64)
    inv_q96 = 1.0 / float(Q96_ONE)
    for i in range(n):
        hp = int(jp[i])
        ht = trunc0_div_int(int(jt[i]) * g, Q32_ONE)
        ap = compute_ow2_alpha_q64_exact(int(px[i]), int(adv[i]), int(sig[i]), lp)
        at = compute_ow2_alpha_q64_exact(int(px[i]), int(adv[i]), int(sig[i]), lt)
        out[i] = float(ap * hp + at * ht) * inv_q96
    return out


# ---------------------------------------------------------------------------
# 3. Frozen `7`-Channel Standalone Forecast Bundle & Exact `0-ULP` OR-XOR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrozenForecastBundleV15:
    """Immutable, copy-isolated `7`-channel standalone forecast bundle (`#419`, `RL-W4-02`)."""

    family: FamilyCode
    horizon_name: str
    checkpoint_provenance_sha256: str
    day_ints: tuple[int, ...]
    alpha_seq: tuple[np.ndarray, ...]
    sigma_seq: tuple[np.ndarray, ...]
    quantiles_seq: tuple[np.ndarray, ...]  # [N_t, Q]
    epistemic_score_seq: tuple[np.ndarray, ...]  # [N_t]
    fp_up_seq: tuple[np.ndarray, ...]  # [N_t]
    fp_down_seq: tuple[np.ndarray, ...]  # [N_t]
    fp_survive_seq: tuple[np.ndarray, ...]  # [N_t]
    asset_ids_seq: tuple[np.ndarray, ...] | None = None  # [N_t] int64 (`T5-R2-P0-11`)
    forecast_sha256: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "family", validate_standalone_family(self.family))
        object.__setattr__(self, "horizon_name", validate_canonical_horizon(self.horizon_name))
        if not _is_valid_sha256_hex(self.checkpoint_provenance_sha256):
            raise Wave4IntegrityError(
                f"INVALID_CHECKPOINT_PROVENANCE_SHA256 (M07): {self.checkpoint_provenance_sha256!r}"
            )
        if not isinstance(self.forecast_sha256, str):
            raise TypeError(
                f"FORECAST_SHA256_MUST_BE_STR: got {type(self.forecast_sha256).__name__}"
            )
        if self.forecast_sha256 and not _is_valid_sha256_hex(self.forecast_sha256):
            raise Wave4IntegrityError(f"INVALID_FORECAST_SHA256: {self.forecast_sha256!r}")
        d_arr = validate_epoch_days_sealed(
            self.day_ints,
            max_allowed_day=DISCOVERY_MAX_EPOCH_DAY,
            forbid_reserve=True,
            label=f"forecast_{self.family}",
        )
        object.__setattr__(self, "day_ints", tuple(int(x) for x in d_arr.tolist()))
        t_len = len(self.day_ints)
        seqs = (
            ("alpha_seq", self.alpha_seq),
            ("sigma_seq", self.sigma_seq),
            ("quantiles_seq", self.quantiles_seq),
            ("epistemic_score_seq", self.epistemic_score_seq),
            ("fp_up_seq", self.fp_up_seq),
            ("fp_down_seq", self.fp_down_seq),
            ("fp_survive_seq", self.fp_survive_seq),
        )
        for nm, sq in seqs:
            if len(sq) != t_len:
                raise ValueError(f"FORECAST_CHANNEL_LEN_MISMATCH ({nm}): {len(sq)} != {t_len}")
        if self.asset_ids_seq is not None and len(self.asset_ids_seq) != t_len:
            raise ValueError(
                f"FORECAST_CHANNEL_LEN_MISMATCH (asset_ids_seq): "
                f"{len(self.asset_ids_seq)} != {t_len}"
            )
        frozen_aids: list[np.ndarray] = []
        frozen_ch: dict[str, list[np.ndarray]] = {nm: [] for nm, _ in seqs}
        for t in range(t_len):
            a = validate_strict_fp32_fp64_array(self.alpha_seq[t], name=f"alpha[{t}]", ndim=1)
            s = validate_strict_fp32_fp64_array(self.sigma_seq[t], name=f"sigma[{t}]", ndim=1)
            q = validate_strict_fp32_fp64_array(self.quantiles_seq[t], name=f"q[{t}]", ndim=2)
            ep = validate_strict_fp32_fp64_array(
                self.epistemic_score_seq[t], name=f"ep[{t}]", ndim=1
            )
            fu = validate_strict_fp32_fp64_array(self.fp_up_seq[t], name=f"fp_up[{t}]", ndim=1)
            fd = validate_strict_fp32_fp64_array(self.fp_down_seq[t], name=f"fp_down[{t}]", ndim=1)
            fs = validate_strict_fp32_fp64_array(
                self.fp_survive_seq[t], name=f"fp_surv[{t}]", ndim=1
            )
            n_t = int(a.shape[0])
            if not (
                s.shape[0] == n_t
                and q.shape[0] == n_t
                and q.shape[1] >= 2
                and ep.shape[0] == n_t
                and fu.shape[0] == n_t
                and fd.shape[0] == n_t
                and fs.shape[0] == n_t
            ):
                raise ValueError(f"FORECAST_ASSET_SHAPE_MISMATCH at t={t}")
            if self.asset_ids_seq is None:
                aids_t = np.arange(1, n_t + 1, dtype=np.int64)
            else:
                aids_t = validate_strict_int_array(
                    self.asset_ids_seq[t], name=f"asset_ids[{t}]", ndim=1
                ).copy()
                if aids_t.shape[0] != n_t:
                    raise ValueError(f"FORECAST_ASSET_IDS_LEN_MISMATCH at t={t}")
                if int(np.unique(aids_t).size) != n_t:
                    raise ValueError(f"FORECAST_DUPLICATE_ASSET_IDS at t={t}")
            aids_t.setflags(write=False)
            frozen_aids.append(aids_t)
            if bool(np.any(s <= 0.0)) or bool(np.any(ep < 0.0)):
                raise ValueError(f"INVALID_SIGMA_OR_EPISTEMIC at t={t}")
            if bool(np.any(fu < 0.0)) or bool(np.any(fd < 0.0)) or bool(np.any(fs < 0.0)):
                raise ValueError(f"NEGATIVE_FIRST_PASSAGE_PROB at t={t}")
            simplex_err = float(np.max(np.abs((fu + fd + fs) - 1.0))) if n_t > 0 else 0.0
            if simplex_err > 1e-6:
                raise ValueError(f"FP_SIMPLEX_VIOLATION at t={t}: max_err={simplex_err:.3e}")
            # Defensive read-only copies of ALL 7 channels (`T6-A-P0-04`: no caller aliasing!)
            for nm, arr in (
                ("alpha_seq", a),
                ("sigma_seq", s),
                ("quantiles_seq", q),
                ("epistemic_score_seq", ep),
                ("fp_up_seq", fu),
                ("fp_down_seq", fd),
                ("fp_survive_seq", fs),
            ):
                c_arr = np.array(arr, dtype=np.float64, copy=True)
                c_arr.setflags(write=False)
                frozen_ch[nm].append(c_arr)
        for nm, lst in frozen_ch.items():
            object.__setattr__(self, nm, tuple(lst))
        object.__setattr__(self, "asset_ids_seq", tuple(frozen_aids))
        digest = compute_7channel_bundle_sha256(self)
        if self.forecast_sha256 and self.forecast_sha256 != digest:
            raise Wave4IntegrityError(
                f"FORECAST_SHA256_MISMATCH: expected={self.forecast_sha256}, actual={digest}"
            )
        object.__setattr__(self, "forecast_sha256", digest)


def compute_7channel_bundle_sha256(bundle: FrozenForecastBundleV15) -> str:
    """Exact SHA-256 over identity, provenance, days, asset IDs, and ALL 7 FP64 channels."""
    h = hashlib.sha256()
    h.update(
        f"V15_FC7|{bundle.family}|{bundle.horizon_name}|{bundle.checkpoint_provenance_sha256}|"
        f"{len(bundle.day_ints)}\n".encode()
    )
    for t in range(len(bundle.day_ints)):
        h.update(f"{bundle.day_ints[t]}|".encode())
        if bundle.asset_ids_seq is not None:
            aids_c = np.ascontiguousarray(bundle.asset_ids_seq[t], dtype=np.int64)
            h.update(f"aids:{aids_c.shape}|".encode())
            h.update(aids_c.tobytes())
        for arr in (
            bundle.alpha_seq[t],
            bundle.sigma_seq[t],
            bundle.quantiles_seq[t],
            bundle.epistemic_score_seq[t],
            bundle.fp_up_seq[t],
            bundle.fp_down_seq[t],
            bundle.fp_survive_seq[t],
        ):
            c = np.ascontiguousarray(arr, dtype=np.float64)
            h.update(f"{c.shape}|".encode())
            h.update(c.tobytes())
    return h.hexdigest()


def make_frozen_forecast_bundle_v15(
    *,
    family: FamilyCode,
    horizon_name: str,
    checkpoint_provenance_sha256: str,
    day_ints: Sequence[int] | np.ndarray,
    alpha_seq: Sequence[np.ndarray],
    sigma_seq: Sequence[np.ndarray],
    quantiles_seq: Sequence[np.ndarray],
    epistemic_score_seq: Sequence[np.ndarray],
    fp_up_seq: Sequence[np.ndarray],
    fp_down_seq: Sequence[np.ndarray],
    fp_survive_seq: Sequence[np.ndarray],
    asset_ids_seq: Sequence[np.ndarray] | None = None,
) -> FrozenForecastBundleV15:
    """Create a deep-copied, read-only `7`-channel forecast bundle sealed at construction."""
    d_arr = validate_epoch_days_sealed(day_ints, label=f"make_fc_{family}")

    def _freeze_seq(seq: Sequence[np.ndarray], nm: str, ndim: int) -> tuple[np.ndarray, ...]:
        out: list[np.ndarray] = []
        for idx, x in enumerate(seq):
            a = np.array(
                validate_strict_fp32_fp64_array(x, name=f"{nm}[{idx}]", ndim=ndim),
                dtype=np.float64,
                copy=True,
            )
            a.setflags(write=False)
            out.append(a)
        return tuple(out)

    frozen_aids: tuple[np.ndarray, ...] | None = None
    if asset_ids_seq is not None:
        aids_list: list[np.ndarray] = []
        for idx, x in enumerate(asset_ids_seq):
            ai = validate_strict_int_array(x, name=f"asset_ids[{idx}]", ndim=1).copy()
            ai.setflags(write=False)
            aids_list.append(ai)
        frozen_aids = tuple(aids_list)

    return FrozenForecastBundleV15(
        family=validate_standalone_family(family),
        horizon_name=validate_canonical_horizon(horizon_name),
        checkpoint_provenance_sha256=str(checkpoint_provenance_sha256),
        day_ints=tuple(int(x) for x in d_arr.tolist()),
        alpha_seq=_freeze_seq(alpha_seq, "alpha", 1),
        sigma_seq=_freeze_seq(sigma_seq, "sigma", 1),
        quantiles_seq=_freeze_seq(quantiles_seq, "quantiles", 2),
        epistemic_score_seq=_freeze_seq(epistemic_score_seq, "epistemic", 1),
        fp_up_seq=_freeze_seq(fp_up_seq, "fp_up", 1),
        fp_down_seq=_freeze_seq(fp_down_seq, "fp_down", 1),
        fp_survive_seq=_freeze_seq(fp_survive_seq, "fp_survive", 1),
        asset_ids_seq=frozen_aids,
    )


def compute_7channel_bitwise_xor(
    before: FrozenForecastBundleV15,
    after: FrozenForecastBundleV15,
) -> dict[str, Any]:
    """Exact uint64 bitwise OR-XOR across ALL `7` channels + identity/provenance (`P0-11`)."""
    channel_names = (
        "alpha",
        "sigma",
        "quantiles",
        "epistemic_score",
        "fp_up",
        "fp_down",
        "fp_survive",
    )
    if before.family != after.family:
        return {
            "family": before.family,
            "after_family": after.family,
            "all_zero": False,
            "or_xor_u64": 1,
            "per_channel_or_xor": {k: 1 for k in channel_names},
            "provenance_match": False,
            "sha256_match": False,
            "failure_reason": f"FAMILY_MISMATCH:{before.family}!={after.family}",
        }
    prov_match = before.checkpoint_provenance_sha256 == after.checkpoint_provenance_sha256
    if before.horizon_name != after.horizon_name:
        return {
            "family": before.family,
            "after_family": after.family,
            "all_zero": False,
            "or_xor_u64": 1,
            "per_channel_or_xor": {k: 1 for k in channel_names},
            "provenance_match": prov_match,
            "sha256_match": False,
            "failure_reason": f"HORIZON_MISMATCH:{before.horizon_name}!={after.horizon_name}",
        }
    if len(before.day_ints) != len(after.day_ints) or before.day_ints != after.day_ints:
        return {
            "family": before.family,
            "after_family": after.family,
            "all_zero": False,
            "or_xor_u64": 1,
            "per_channel_or_xor": {k: 1 for k in channel_names},
            "provenance_match": prov_match,
            "sha256_match": False,
            "failure_reason": "DAY_GRID_MISMATCH",
        }
    if (
        before.asset_ids_seq is None
        or after.asset_ids_seq is None
        or len(before.asset_ids_seq) != len(before.day_ints)
        or len(after.asset_ids_seq) != len(after.day_ints)
        or any(
            not np.array_equal(before.asset_ids_seq[t], after.asset_ids_seq[t])
            for t in range(len(before.day_ints))
        )
    ):
        return {
            "family": before.family,
            "after_family": after.family,
            "all_zero": False,
            "or_xor_u64": 1,
            "per_channel_or_xor": {k: 1 for k in channel_names},
            "provenance_match": prov_match,
            "sha256_match": False,
            "failure_reason": "ASSET_IDS_MISMATCH",
        }
    per_ch: dict[str, int] = {k: 0 for k in channel_names}
    pairs = (
        ("alpha", before.alpha_seq, after.alpha_seq),
        ("sigma", before.sigma_seq, after.sigma_seq),
        ("quantiles", before.quantiles_seq, after.quantiles_seq),
        ("epistemic_score", before.epistemic_score_seq, after.epistemic_score_seq),
        ("fp_up", before.fp_up_seq, after.fp_up_seq),
        ("fp_down", before.fp_down_seq, after.fp_down_seq),
        ("fp_survive", before.fp_survive_seq, after.fp_survive_seq),
    )
    for cname, seq0, seq1 in pairs:
        acc_or = 0
        for t in range(len(before.day_ints)):
            a0 = np.ascontiguousarray(seq0[t], dtype=np.float64)
            a1 = np.ascontiguousarray(seq1[t], dtype=np.float64)
            if a0.shape != a1.shape:
                acc_or |= 1
                continue
            if a0.size > 0:
                xor_bits = np.bitwise_xor(a0.view(np.uint64), a1.view(np.uint64))
                acc_or |= int(np.bitwise_or.reduce(xor_bits.reshape(-1)))
        per_ch[cname] = int(acc_or)
    total_or = 0
    for v in per_ch.values():
        total_or |= int(v)
    sha0 = compute_7channel_bundle_sha256(before)
    sha1 = compute_7channel_bundle_sha256(after)
    # Verify BOTH `before` AND `after` stored digests match recomputed digests (`T5-R2-P0-11`)!
    sha_match = (
        (sha0 == before.forecast_sha256) and (sha1 == after.forecast_sha256) and (sha0 == sha1)
    )
    all_zero = bool(total_or == 0 and prov_match and sha_match)
    return {
        "family": before.family,
        "after_family": after.family,
        "all_zero": all_zero,
        "or_xor_u64": int(total_or),
        "per_channel_or_xor": per_ch,
        "provenance_match": bool(prov_match),
        "sha256_match": bool(sha_match),
        "before_sha256": sha0,
        "after_sha256": sha1,
    }


# ---------------------------------------------------------------------------
# 4. Strict `DecisionView[t]` vs `ExecutionView[t+1]`, `OW2` GP, & `A1+`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionViewV15:
    """Strictly `<= t` causal observables for decisions (`P0-02`: ZERO `t+1` open/halt!)."""

    day_int: int
    asset_ids: np.ndarray  # [N] int64
    prev_close_px_i64: np.ndarray  # [N] int64 (<= close_t)
    adv_usd_causal: np.ndarray  # [N] float64 (<= t)
    adv_micro_causal: np.ndarray  # [N] int64 (<= t)
    sigma_q32_causal: np.ndarray  # [N] int64 (<= t)
    asof_tradable: np.ndarray  # [N] bool (known <= t ONLY; NEVER t+1 open halt!)
    active_pit_mask: np.ndarray  # [N] bool (in PIT universe as of t)
    live_qty_micro: np.ndarray  # [N] int64
    live_nav_femto: int
    peak_nav_femto: int
    margin_headroom: float  # [0, 1] fraction of equity headroom above maintenance
    ow_perm_q32: np.ndarray  # [N] int64 (pre-decay state from t-1)
    ow_trans_q32: np.ndarray  # [N] int64 (pre-decay state from t-1)
    edge_half_spread_rel: np.ndarray  # [N] float64 (strictly <= t-1 rolling 21d EDGE)
    stale_age_sessions: np.ndarray  # [N] int64 (sessions since last valid market print)

    def __post_init__(self) -> None:
        day_c = _validate_strict_scalar_epoch_day(self.day_int, label="DecisionViewV15")
        aids = validate_strict_int_array(self.asset_ids, name="asset_ids", ndim=1)
        n = int(aids.shape[0])
        if n == 0:
            raise ValueError("DecisionViewV15 cannot have 0 assets")
        if int(np.unique(aids).size) != n:
            raise ValueError("DecisionViewV15 duplicate asset_ids forbidden")
        px = validate_strict_int_array(self.prev_close_px_i64, name="prev_close_px_i64", ndim=1)
        advm = validate_strict_int_array(self.adv_micro_causal, name="adv_micro_causal", ndim=1)
        sigq = validate_strict_int_array(self.sigma_q32_causal, name="sigma_q32_causal", ndim=1)
        qty = validate_strict_int_array(self.live_qty_micro, name="live_qty_micro", ndim=1)
        owp = validate_strict_int_array(self.ow_perm_q32, name="ow_perm_q32", ndim=1)
        owt = validate_strict_int_array(self.ow_trans_q32, name="ow_trans_q32", ndim=1)
        stale = validate_strict_int_array(
            self.stale_age_sessions, name="stale_age_sessions", ndim=1
        )
        advu = validate_strict_fp32_fp64_array(self.adv_usd_causal, name="adv_usd_causal", ndim=1)
        spr = validate_strict_fp32_fp64_array(
            self.edge_half_spread_rel, name="edge_half_spread_rel", ndim=1
        )
        trad = validate_strict_bool_array(self.asof_tradable, name="asof_tradable", ndim=1)
        pit = validate_strict_bool_array(self.active_pit_mask, name="active_pit_mask", ndim=1)
        if not all(
            arr.shape[0] == n
            for arr in (px, advm, sigq, qty, owp, owt, stale, advu, spr, trad, pit)
        ):
            raise ValueError("DecisionViewV15 field length mismatch")
        if bool(np.any(px <= 0)) or bool(np.any(advu <= 0.0)) or bool(np.any(advm <= 0)):
            raise ValueError("DecisionViewV15 requires strictly positive prev_close & causal ADV")
        if bool(np.any(sigq < 0)) or bool(np.any(stale < 0)):
            raise ValueError("DecisionViewV15 negative sigma_q32 or stale_age forbidden")
        if bool(np.any(spr < 0.0)):
            raise ValueError("DecisionViewV15 negative half-spread forbidden")
        if (
            isinstance(self.live_nav_femto, bool | np.bool_)
            or isinstance(self.peak_nav_femto, bool | np.bool_)
            or not isinstance(self.live_nav_femto, int | np.integer)
            or not isinstance(self.peak_nav_femto, int | np.integer)
            or int(self.live_nav_femto) <= 0
            or int(self.peak_nav_femto) <= 0
        ):
            raise ValueError("DecisionViewV15 requires positive live_nav_femto and peak_nav_femto")
        _require_strict_real_scalar(self.margin_headroom, name="margin_headroom")
        # Canonicalize & freeze all arrays in `int64`/`float64`/`bool` (`T5-R2-P0-04`!)
        object.__setattr__(self, "day_int", day_c)
        object.__setattr__(self, "live_nav_femto", int(self.live_nav_femto))
        object.__setattr__(self, "peak_nav_femto", int(self.peak_nav_femto))
        object.__setattr__(self, "margin_headroom", float(self.margin_headroom))
        for fname, farr in (
            ("asset_ids", aids),
            ("prev_close_px_i64", px),
            ("adv_micro_causal", advm),
            ("sigma_q32_causal", sigq),
            ("live_qty_micro", qty),
            ("ow_perm_q32", owp),
            ("ow_trans_q32", owt),
            ("stale_age_sessions", stale),
            ("adv_usd_causal", advu),
            ("edge_half_spread_rel", spr),
            ("asof_tradable", trad),
            ("active_pit_mask", pit),
        ):
            c_arr = farr.copy()
            c_arr.setflags(write=False)
            object.__setattr__(self, fname, c_arr)


@dataclass(frozen=True)
class ExecutionViewV15:
    """Strictly `t+1` execution-time tape applied ONLY inside the simulator (`P0-02`).

    `delist_recovery_px_i64` (optional): `-1` denotes active asset; `>= 0` denotes terminal
    delisting settled at exact nano-price recovery (`0` = `-100%` total bankruptcy).
    """

    exec_day_int: int
    open_px_i64: np.ndarray  # [N] int64
    close_px_i64: np.ndarray  # [N] int64
    exec_open_halt_mask: np.ndarray  # [N] bool (known ONLY at open t+1!)
    adv_micro_exec: np.ndarray  # [N] int64
    delist_recovery_px_i64: np.ndarray | None = None

    def __post_init__(self) -> None:
        day_c = _validate_strict_scalar_epoch_day(self.exec_day_int, label="ExecutionViewV15")
        op = validate_strict_int_array(self.open_px_i64, name="open_px_i64", ndim=1)
        cl = validate_strict_int_array(self.close_px_i64, name="close_px_i64", ndim=1)
        advm = validate_strict_int_array(self.adv_micro_exec, name="adv_micro_exec", ndim=1)
        hl = validate_strict_bool_array(
            self.exec_open_halt_mask, name="exec_open_halt_mask", ndim=1
        )
        if op.shape[0] == 0 or not (op.shape == cl.shape == advm.shape == hl.shape):
            raise ValueError("ExecutionViewV15 field length mismatch")
        if bool(np.any(op < 0)) or bool(np.any(cl < 0)) or bool(np.any(advm < 0)):
            raise ValueError("ExecutionViewV15 negative price or ADV forbidden")
        tradable = ~hl
        if bool(np.any(tradable & (op <= 0))) or bool(np.any(tradable & (advm <= 0))):
            raise ValueError(
                "ExecutionViewV15 requires positive open_px_i64 and adv_micro_exec on non-halted"
            )
        dr_c: np.ndarray | None = None
        if self.delist_recovery_px_i64 is not None:
            dr = validate_strict_int_array(
                self.delist_recovery_px_i64, name="delist_recovery_px_i64", ndim=1
            )
            if dr.shape != op.shape:
                raise ValueError("ExecutionViewV15 delist_recovery_px_i64 length mismatch")
            if bool(np.any(dr < -1)):
                raise ValueError(
                    "ExecutionViewV15 delist_recovery_px_i64 must be >= -1 (-1=active, >=0=delist)"
                )
            dr_c = dr.copy()
            dr_c.setflags(write=False)
        active_non_delisted = np.ones_like(hl, dtype=bool) if dr_c is None else (dr_c < 0)
        if bool(np.any(tradable & active_non_delisted & (cl <= 0))):
            raise ValueError(
                "ExecutionViewV15 active non-halted bar requires positive close_px_i64 "
                "(use delist_recovery_px_i64=0 for explicit -100% bankruptcy)"
            )
        object.__setattr__(self, "exec_day_int", day_c)
        for fname, farr in (
            ("open_px_i64", op),
            ("close_px_i64", cl),
            ("adv_micro_exec", advm),
            ("exec_open_halt_mask", hl),
        ):
            c_arr = farr.copy()
            c_arr.setflags(write=False)
            object.__setattr__(self, fname, c_arr)
        if dr_c is not None:
            object.__setattr__(self, "delist_recovery_px_i64", dr_c)


def _canonicalize_pov_rate(
    rate: Any,
    *,
    name: str = "max_adv_participation",
    max_frac: Fraction = Fraction(1, 20),
) -> tuple[float, Fraction]:
    """Canonicalize FP32/FP64/int participation rate before widening (`T6-A-P1-02`).

    Uses shortest round-trip decimal for `np.float32` so `np.float32(0.05) -> Fraction(1, 20)`
    without widening to `0.05000000074505806`, and exact rational conversion for FP64/int with
    ZERO upward rounding (so `0.049999999 -> Fraction(49999999, 1000000000)`).
    """
    _require_strict_real_scalar(rate, name=name)
    if isinstance(rate, int | np.integer):
        frac = Fraction(int(rate), 1)
    elif isinstance(rate, np.float32):
        frac = Fraction(Decimal(str(rate)))
    else:
        frac = Fraction(Decimal(str(float(rate))))
    if frac <= 0 or frac > max_frac:
        raise ValueError(f"INVALID_{name.upper()}: {rate}")
    return float(frac), frac


@dataclass(frozen=True)
class Wave4ActionSpecV15:
    """Versioned contract binding GP, `4`-action `A1+`, lot size, POV cap, and `OW2` params."""

    family: FamilyCode
    horizon_name: str = "H_O2O"
    portfolio_mode: Literal["long_only", "dollar_neutral"] = "long_only"
    ow_impact_mode: int = 2
    max_abs_weight: float = 0.125
    gross_leverage_cap: float = 1.0
    max_adv_participation: float = 0.05
    lot_size_micro: int = 1_000
    gp_risk_aversion_gamma: float = 10.0
    gp_cost_safety_margin: float = 1.5
    gp_discount_beta: float = 0.995
    ow_gamma_q32: int = round(math.exp(-math.log(2.0) / 1.0) * Q32_ONE)
    ow_lam_perm_q32: int = round(0.05 * Q32_ONE)
    ow_lam_trans_q32: int = round(0.25 * Q32_ONE)
    cost_mult: float = 1.0
    min_net_edge_improvement: float = 0.0

    def __post_init__(self) -> None:
        # Store canonical family & horizon BEFORE hashing (`T6-A-P1-03`: " f1 " == "F1")!
        object.__setattr__(self, "family", validate_standalone_family(self.family))
        object.__setattr__(self, "horizon_name", validate_canonical_horizon(self.horizon_name))
        if self.portfolio_mode not in ("long_only", "dollar_neutral"):
            raise ValueError(f"INVALID_PORTFOLIO_MODE: {self.portfolio_mode!r}")
        # Strict scalar typing (`T6-A-P1-01`): no fp16/longdouble/float-int/bool coercions!
        for iname in ("ow_impact_mode", "lot_size_micro", "ow_gamma_q32"):
            _require_strict_int_scalar(getattr(self, iname), name=iname)
        for lname in ("ow_lam_perm_q32", "ow_lam_trans_q32"):
            if int(_require_strict_int_scalar(getattr(self, lname), name=lname)) < 0:
                raise ValueError(f"INVALID_{lname.upper()}: {getattr(self, lname)}")
        for fname in (
            "max_abs_weight",
            "gross_leverage_cap",
            "max_adv_participation",
            "gp_risk_aversion_gamma",
            "gp_cost_safety_margin",
            "gp_discount_beta",
            "cost_mult",
            "min_net_edge_improvement",
        ):
            _require_strict_real_scalar(getattr(self, fname), name=fname)
        if self.ow_impact_mode not in (0, 1, 2):
            raise ValueError(f"INVALID_OW_IMPACT_MODE: {self.ow_impact_mode}")
        if int(self.lot_size_micro) <= 0:
            raise ValueError(f"INVALID_LOT_SIZE_MICRO: {self.lot_size_micro}")
        # Certified immutable `5%` ADV ceiling with canonical FP32/exact rational (`T6-A-P1-02`)!
        pov_canon, _ = _canonicalize_pov_rate(
            self.max_adv_participation, name="max_adv_participation", max_frac=Fraction(1, 20)
        )
        object.__setattr__(self, "max_adv_participation", pov_canon)
        # Canonicalize FP32 gross/weight caps before widening (`P2-01`: `np.float32(0.1) == 0.1`)!
        for cap_name in ("gross_leverage_cap", "max_abs_weight"):
            raw_cap = getattr(self, cap_name)
            if isinstance(raw_cap, np.float32):
                cap_canon = float(Fraction(Decimal(str(raw_cap))))
                object.__setattr__(self, cap_name, cap_canon)
        if float(self.gross_leverage_cap) <= 0.0 or float(self.max_abs_weight) <= 0.0:
            raise ValueError("LEVERAGE_AND_WEIGHT_CAPS_MUST_BE_POSITIVE")
        # `T5-R2-P0-07`: Telescoping OW2 energy contract requires `0 <= gamma <= 2^32`,
        # non-negative integer lambdas, and strictly positive finite `cost_mult`!
        if not (0 <= int(self.ow_gamma_q32) <= Q32_ONE):
            raise ValueError(f"INVALID_OW_GAMMA_Q32: {self.ow_gamma_q32} not in [0, {Q32_ONE}]")
        if float(self.cost_mult) <= 0.0:
            raise ValueError(f"INVALID_COST_MULT: {self.cost_mult}")
        if float(self.gp_risk_aversion_gamma) < 0.0:
            raise ValueError(f"INVALID_GP_RISK_AVERSION: {self.gp_risk_aversion_gamma}")
        if float(self.gp_cost_safety_margin) < 0.0:
            raise ValueError(f"INVALID_GP_COST_SAFETY_MARGIN: {self.gp_cost_safety_margin}")
        if not (0.0 < float(self.gp_discount_beta) <= 1.0):
            raise ValueError(f"INVALID_GP_DISCOUNT_BETA: {self.gp_discount_beta}")
        if float(self.min_net_edge_improvement) < 0.0:
            raise ValueError(f"INVALID_MIN_NET_EDGE_IMPROVEMENT: {self.min_net_edge_improvement}")

    def recipe_sha256(self) -> str:
        """Return canonical 64-hex SHA-256 hash binding ALL action/GP/OW2 contract parameters."""
        payload = {
            "schema": "mars_titan.v15.wave4_a1plus_spec.1",
            "family": str(self.family),
            "horizon_name": str(self.horizon_name),
            "portfolio_mode": str(self.portfolio_mode),
            "ow_impact_mode": int(self.ow_impact_mode),
            "actions": list(ACTION_NAMES_A1_PLUS),
            "features": list(CRITIC_FEATURE_NAMES_V15),
            "max_abs_weight": float(self.max_abs_weight),
            "gross_leverage_cap": float(self.gross_leverage_cap),
            "max_adv_participation": float(self.max_adv_participation),
            "lot_size_micro": int(self.lot_size_micro),
            "gp_risk_aversion_gamma": float(self.gp_risk_aversion_gamma),
            "gp_cost_safety_margin": float(self.gp_cost_safety_margin),
            "gp_discount_beta": float(self.gp_discount_beta),
            "ow_gamma_q32": int(self.ow_gamma_q32),
            "ow_lam_perm_q32": int(self.ow_lam_perm_q32),
            "ow_lam_trans_q32": int(self.ow_lam_trans_q32),
            "cost_mult": float(self.cost_mult),
            "min_net_edge_improvement": float(self.min_net_edge_improvement),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_effective_ow2_lambdas_q32(spec: Wave4ActionSpecV15) -> tuple[int, int]:
    """Single source of truth for `cost_mult`-scaled `(lam_p_q32, lam_t_q32)` (`T5-R2-P0-06`)."""
    lam_p = round(float(spec.ow_lam_perm_q32) * float(spec.cost_mult))
    lam_t = round(float(spec.ow_lam_trans_q32) * float(spec.cost_mult))
    if lam_p < 0 or lam_t < 0:
        raise ValueError(f"NEGATIVE_EFFECTIVE_OW2_LAMBDAS: ({lam_p}, {lam_t})")
    return int(lam_p), int(lam_t)


def compute_exact_pov_cap_micro(
    adv_micro: np.ndarray, *, max_adv_participation: float, lot_size_micro: int
) -> np.ndarray:
    """Exact integer lot-aligned POV ceiling `L * floor(p * ADV_micro / L)` (`T6-A-P1-02`)."""
    advm = validate_strict_int_array(adv_micro, name="adv_micro", ndim=1)
    lot = _require_strict_int_scalar(lot_size_micro, name="lot_size_micro")
    if lot <= 0:
        raise ValueError(f"INVALID_LOT_SIZE_MICRO: {lot}")
    _, frac = _canonicalize_pov_rate(
        max_adv_participation, name="max_adv_participation", max_frac=Fraction(1, 20)
    )
    p_num, p_den = frac.numerator, frac.denominator
    den = p_den * lot
    out = np.empty((advm.shape[0],), dtype=np.int64)
    for i in range(advm.shape[0]):
        a_i = max(0, int(advm[i]))
        out[i] = lot * ((a_i * p_num) // den)
    return out


def trunc_qty_to_lot_i64(
    raw_qty: np.ndarray | Sequence[float | int], lot_size_micro: int
) -> np.ndarray:
    """Exact towards-zero integer lot truncation (NEVER over-shoots or overflows `int64`!)."""
    lot = _require_strict_int_scalar(lot_size_micro, name="lot_size_micro")
    if lot <= 0:
        raise ValueError(f"INVALID_LOT_SIZE_MICRO: {lot}")
    if isinstance(raw_qty, np.ma.MaskedArray):
        raise Wave4SealViolationError("MASKED_ARRAY_FORBIDDEN (raw_qty)")
    arr = np.asarray(raw_qty)
    if arr.dtype == np.bool_:
        raise TypeError("STRICT_NUMERIC_ARRAY_REQUIRED (raw_qty): got bool")
    i64_min = -(1 << 63)
    if arr.dtype.kind in ("i", "u"):
        qi = validate_strict_int_array(raw_qty, name="raw_qty")
        vals = [trunc0_div_int(int(v), lot) * lot for v in qi.flat]
        return np.asarray(vals, dtype=np.int64).reshape(qi.shape)
    q = validate_strict_fp32_fp64_array(raw_qty, name="raw_qty")
    out_vals: list[int] = []
    for v in q.flat:
        iv = math.trunc(float(v))
        tv = trunc0_div_int(iv, lot) * lot
        if not (i64_min <= tv <= OW2_MAX_I64):
            raise OverflowError(f"TRUNC_QTY_INT64_OVERFLOW: {v!r} -> {tv}")
        out_vals.append(tv)
    return np.asarray(out_vals, dtype=np.int64).reshape(q.shape)


def _primal_1d_l1_l2_box(
    r_vec: np.ndarray,
    h_diag: np.ndarray,
    w_prev: np.ndarray,
    c1: np.ndarray,
    mu_gross: float,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Exact closed-form 1D minimizer of `0.5*h*w^2 - r*w + c1*|w-wp| + mu*|w|` on `[lo, hi]`."""
    # Evaluate exact piecewise-linear marginal cost breakpoints at `0` and `w_prev`
    # Optimal point lies among `{lo, hi, 0, w_prev}` or interior stationary points where
    # `h*w - r + s_c*c1 + s_m*mu == 0` for valid sign pairs `(s_c, s_m) in {-1, +1}^2`.
    n = int(r_vec.shape[0])
    cand_list = [
        lo,
        hi,
        np.clip(w_prev, lo, hi),
        np.clip(np.zeros(n, dtype=np.float64), lo, hi),
    ]
    for sc in (-1.0, 1.0):
        for sm in (-1.0, 1.0):
            w_int = (r_vec - sc * c1 - sm * mu_gross) / h_diag
            cand_list.append(np.clip(w_int, lo, hi))
    best_w = cand_list[0].copy()
    best_obj = (
        0.5 * h_diag * (best_w * best_w)
        - r_vec * best_w
        + c1 * np.abs(best_w - w_prev)
        + mu_gross * np.abs(best_w)
    )
    for wc in cand_list[1:]:
        obj = (
            0.5 * h_diag * (wc * wc) - r_vec * wc + c1 * np.abs(wc - w_prev) + mu_gross * np.abs(wc)
        )
        better = obj < best_obj
        best_w = np.where(better, wc, best_w)
        best_obj = np.where(better, obj, best_obj)
    return best_w


def project_weights_legal_exact(
    w_target: np.ndarray,
    *,
    w_live: np.ndarray,
    frozen_mask: np.ndarray,
    lo_bound: np.ndarray,
    hi_bound: np.ndarray,
    gross_cap: float,
    portfolio_mode: Literal["long_only", "dollar_neutral"],
    dual_tol: float = 1e-11,
) -> np.ndarray:
    """Joint L2 projection onto `[lo, hi]`, frozen legs, `sum(|w|)<=gross_cap`, and `sum(w)==0`.

    Cures `R:1127–1151`'s `+0.0545` dollar-neutrality break when halted `fixed_sum != 0` by solving
    the coupled `(nu, mu)` dual over box + gross + net jointly rather than post-hoc rescaling!
    """
    wt = validate_strict_fp32_fp64_array(w_target, name="w_target", ndim=1)
    wl = validate_strict_fp32_fp64_array(w_live, name="w_live", ndim=1)
    frz = validate_strict_bool_array(frozen_mask, name="frozen_mask", ndim=1)
    lo_raw = validate_strict_fp32_fp64_array(lo_bound, name="lo_bound", ndim=1)
    hi_raw = validate_strict_fp32_fp64_array(hi_bound, name="hi_bound", ndim=1)
    if portfolio_mode not in ("long_only", "dollar_neutral"):
        raise ValueError(f"INVALID_PORTFOLIO_MODE: {portfolio_mode!r}")
    gc = _require_strict_real_scalar(gross_cap, name="gross_cap")
    if gc < 0.0:
        raise ValueError(f"INVALID_GROSS_CAP: {gross_cap}")
    dtol = _require_strict_real_scalar(dual_tol, name="dual_tol")
    if dtol <= 0.0:
        raise ValueError(f"INVALID_DUAL_TOL: {dual_tol}")
    n = int(wt.shape[0])
    if not (
        wl.shape[0] == n and frz.shape[0] == n and lo_raw.shape[0] == n and hi_raw.shape[0] == n
    ):
        raise ValueError("PROJECT_WEIGHTS_LENGTH_MISMATCH")
    lo = np.where(frz, wl, lo_raw)
    hi = np.where(frz, wl, hi_raw)
    if bool(np.any((~frz) & (lo > hi))):
        raise ValueError("INFEASIBLE_BOX_BOUNDS")
    is_dn = portfolio_mode == "dollar_neutral"
    if not is_dn:
        if bool(np.any((~frz) & (hi < 0.0))):
            raise ValueError("INFEASIBLE_LONG_ONLY_BOX_BOUNDS")
        lo = np.where(frz, wl, np.maximum(lo, 0.0))
    pos_min = float(np.sum(np.maximum(lo, 0.0)))
    neg_min = float(np.sum(np.maximum(-hi, 0.0)))
    halted_gross = float(np.sum(np.abs(wl[frz]))) if bool(np.any(frz)) else 0.0
    dn_min = (2.0 * max(pos_min, neg_min)) if is_dn else 0.0
    # Never expand `eff_cap` past `gross_cap` merely to satisfy neutrality (`A-T03-P0-01`),
    # and when neutrality + gross are incompatible, NEVER allow discretionary worsening of net!
    eff_cap = max(gc, halted_gross, pos_min + neg_min)
    is_dn_solve = is_dn and (dn_min <= eff_cap + dtol)
    lo_solve = lo
    hi_solve = hi
    if is_dn and not is_dn_solve:
        s_fixed = pos_min - neg_min
        if s_fixed > 0.0:
            hi_solve = np.maximum(lo, np.where(frz, hi, np.minimum(hi, np.maximum(wl, 0.0))))
        elif s_fixed < 0.0:
            lo_solve = np.minimum(hi, np.where(frz, lo, np.maximum(lo, np.minimum(wl, 0.0))))
    ones = np.ones((n,), dtype=np.float64)
    zeros = np.zeros((n,), dtype=np.float64)

    def _inner_nu(mu_val: float) -> np.ndarray:
        if not is_dn_solve:
            return _primal_1d_l1_l2_box(wt, ones, wl, zeros, mu_val, lo_solve, hi_solve)
        if float(np.sum(lo_solve)) >= -1e-13:
            return lo_solve.copy()
        if float(np.sum(hi_solve)) <= 1e-13:
            return hi_solve.copy()
        w0 = _primal_1d_l1_l2_box(wt, ones, wl, zeros, mu_val, lo_solve, hi_solve)
        s0 = float(np.sum(w0))
        if abs(s0) <= dtol:
            return w0
        b_scale = float(
            np.max(np.abs(wt) + np.maximum(np.abs(lo_solve), np.abs(hi_solve)) + mu_val) + 1.0
        )
        if s0 > 0.0:
            nu_lo, nu_hi = 0.0, b_scale
            for _ in range(48):
                if (
                    float(
                        np.sum(
                            _primal_1d_l1_l2_box(
                                wt - nu_hi, ones, wl, zeros, mu_val, lo_solve, hi_solve
                            )
                        )
                    )
                    <= 0.0
                ):
                    break
                nu_hi *= 2.0
        else:
            nu_lo, nu_hi = -b_scale, 0.0
            for _ in range(48):
                if (
                    float(
                        np.sum(
                            _primal_1d_l1_l2_box(
                                wt - nu_lo, ones, wl, zeros, mu_val, lo_solve, hi_solve
                            )
                        )
                    )
                    >= 0.0
                ):
                    break
                nu_lo *= 2.0
        w_mid = w0
        for _ in range(80):
            nu_mid = 0.5 * (nu_lo + nu_hi)
            w_mid = _primal_1d_l1_l2_box(wt - nu_mid, ones, wl, zeros, mu_val, lo_solve, hi_solve)
            s_mid = float(np.sum(w_mid))
            if abs(s_mid) <= dtol or (nu_hi - nu_lo) <= 1e-15 * max(1.0, abs(nu_mid)):
                break
            if s_mid > 0.0:
                nu_lo = nu_mid
            else:
                nu_hi = nu_mid
        return w_mid

    w_star = _inner_nu(0.0)
    if float(np.sum(np.abs(w_star))) > eff_cap + dtol:
        mu_lo = 0.0
        mu_hi = float(np.max(np.abs(wt) + np.maximum(np.abs(lo), np.abs(hi))) + 1.0)
        for _ in range(48):
            if float(np.sum(np.abs(_inner_nu(mu_hi)))) <= eff_cap + dtol:
                break
            mu_hi *= 2.0
        for _ in range(80):
            mu_mid = 0.5 * (mu_lo + mu_hi)
            w_m = _inner_nu(mu_mid)
            g_m = float(np.sum(np.abs(w_m)))
            w_star = w_m
            if abs(g_m - eff_cap) <= dtol or (mu_hi - mu_lo) <= 1e-15 * max(1.0, mu_mid):
                break
            if g_m > eff_cap:
                mu_lo = mu_mid
            else:
                mu_hi = mu_mid
    return np.where(frz, wl, w_star)


@dataclass(frozen=True)
class OW2GPStepResult:
    """Output of `OW2`-repaired standalone GP (`Lock 5.1`: residual separated from abstention)."""

    weights: np.ndarray
    delta_weights: np.ndarray
    ow2_pretrade_overhang: np.ndarray
    net_edge_improvement: float
    solver_kkt_residual: float
    policy_abstained: bool
    dual_nu: float = 0.0
    dual_mu: float = 0.0


def solve_ow2_repaired_gp_step(
    *,
    alpha: np.ndarray,
    sigma: np.ndarray,
    decision_view: DecisionViewV15,
    spec: Wave4ActionSpecV15,
) -> OW2GPStepResult:
    """Exact `O(N)` `OW2`-repaired GP-Gatheral KKT solver (`Lock 5.1`, `Commit #5`)."""
    a_v = validate_strict_fp32_fp64_array(alpha, name="alpha", ndim=1)
    s_v = validate_strict_fp32_fp64_array(sigma, name="sigma", ndim=1)
    n = int(a_v.shape[0])
    if s_v.shape[0] != n or decision_view.asset_ids.shape[0] != n:
        raise ValueError("OW2_GP_INPUT_LENGTH_MISMATCH")
    if bool(np.any(s_v <= 0.0)):
        raise ValueError("OW2_GP_SIGMA_MUST_BE_POSITIVE")
    nav_usd = float(decision_view.live_nav_femto) / float(FEMTO_SCALE)
    px_usd = decision_view.prev_close_px_i64.astype(np.float64) / float(PRICE_TICK_SCALE)
    qty_sh = decision_view.live_qty_micro.astype(np.float64) / float(QTY_MICRO_SCALE)
    w_live = (qty_sh * px_usd) / max(nav_usd, 1e-9)

    lam_p_eff, lam_t_eff = compute_effective_ow2_lambdas_q32(spec)
    if spec.ow_impact_mode == 2:
        i_pre = compute_ow2_pretrade_overhang_rel(
            decision_view.ow_perm_q32,
            decision_view.ow_trans_q32,
            gamma_q32=spec.ow_gamma_q32,
            open_px_i64=decision_view.prev_close_px_i64,
            adv_micro_i64=decision_view.adv_micro_causal,
            sigma_q32=decision_view.sigma_q32_causal,
            lam_p_q32=lam_p_eff,
            lam_t_q32=lam_t_eff,
        )
    else:
        i_pre = (decision_view.ow_trans_q32.astype(np.float64) / float(Q32_ONE)) * float(
            spec.cost_mult
        )

    lam_tot = float(lam_p_eff + lam_t_eff) / float(Q32_ONE)
    # Discrete-bar OW2 (`mode=2`) charges endpoint impact `I_pre * dw + 1.0 * lam_q * dw^2`
    # (`2x` quadratic Hessian vs continuous `0.5 * lam_q * dw^2`). Uses physical `sigma_q32_causal`
    # and physical `adv_usd = adv_micro * px` for impact while reserving `s_v` for risk (`P0-06`)!
    quad_coeff = 2.0 if spec.ow_impact_mode == 2 else 1.0
    d_eff = np.maximum(float(spec.gp_risk_aversion_gamma) * (s_v * s_v), 1e-8)
    sigma_phys = np.maximum(decision_view.sigma_q32_causal.astype(np.float64) / float(Q32_ONE), 0.0)
    adv_usd_phys = np.maximum(
        (decision_view.adv_micro_causal.astype(np.float64) / float(QTY_MICRO_SCALE)) * px_usd,
        1e-9,
    )
    lam_q = np.maximum(lam_tot * sigma_phys * (nav_usd / adv_usd_phys), 1e-10)
    h_diag = d_eff + quad_coeff * lam_q
    c1 = np.maximum(
        float(spec.gp_cost_safety_margin)
        * decision_view.edge_half_spread_rel
        * float(spec.cost_mult),
        0.0,
    )

    # Strictly causal decision-time constraints ONLY (`asof_tradable` & `active_pit_mask`).
    frozen = ~np.asarray(decision_view.asof_tradable, dtype=bool)
    exited = (~np.asarray(decision_view.active_pit_mask, dtype=bool)) & (~frozen)
    max_dw = float(spec.max_adv_participation) * (decision_view.adv_usd_causal / max(nav_usd, 1e-9))

    base_lo = (
        np.zeros((n,), dtype=np.float64)
        if spec.portfolio_mode == "long_only"
        else np.full((n,), -float(spec.max_abs_weight))
    )
    base_hi = np.full((n,), float(spec.max_abs_weight), dtype=np.float64)
    # Exited PIT holdings target 0.0 within `max_dw` (enforcing `5%` ADV cap on PIT exits too!)
    base_lo = np.where(exited, np.minimum(0.0, w_live), base_lo)
    base_hi = np.where(exited, np.maximum(0.0, w_live), base_hi)
    lo = np.maximum(base_lo, w_live - max_dw)
    hi = np.minimum(base_hi, w_live + max_dw)
    # For exited positions, force monotone progress toward 0 within `max_dw`
    lo = np.where(exited & (w_live > 0.0), np.maximum(0.0, w_live - max_dw), lo)
    hi = np.where(exited & (w_live > 0.0), np.maximum(0.0, w_live - max_dw), hi)
    lo = np.where(exited & (w_live < 0.0), np.minimum(0.0, w_live + max_dw), lo)
    hi = np.where(exited & (w_live < 0.0), np.minimum(0.0, w_live + max_dw), hi)
    bad = lo > hi
    lo = np.where(bad, w_live, lo)
    hi = np.where(bad, w_live, hi)
    lo = np.where(frozen, w_live, lo)
    hi = np.where(frozen, w_live, hi)

    r_base = a_v + quad_coeff * lam_q * w_live - i_pre
    is_dn = spec.portfolio_mode == "dollar_neutral"
    contract_cap = float(spec.gross_leverage_cap)
    pos_min = float(np.sum(np.maximum(lo, 0.0)))
    neg_min = float(np.sum(np.maximum(-hi, 0.0)))
    frz_gross = float(np.sum(np.abs(w_live[frozen]))) if bool(np.any(frozen)) else 0.0
    dn_min = (2.0 * max(pos_min, neg_min)) if is_dn else 0.0
    dual_tol = 1e-11
    # Never expand `eff_cap` past contractual `gross_leverage_cap` for neutrality (`A-T03-P0-01`),
    # and when neutrality + gross are incompatible, NEVER allow net worsening (`T04-P1-01`)!
    eff_cap = max(contract_cap, frz_gross, pos_min + neg_min)
    is_dn_solve = is_dn and (dn_min <= eff_cap + dual_tol)
    lo_solve = lo
    hi_solve = hi
    if is_dn and not is_dn_solve:
        s_fixed = pos_min - neg_min
        if s_fixed > 0.0:
            hi_solve = np.maximum(lo, np.where(frozen, hi, np.minimum(hi, np.maximum(w_live, 0.0))))
        elif s_fixed < 0.0:
            lo_solve = np.minimum(hi, np.where(frozen, lo, np.maximum(lo, np.minimum(w_live, 0.0))))

    def _solve_inner_nu(mu_val: float) -> tuple[np.ndarray, float]:
        if not is_dn_solve:
            return _primal_1d_l1_l2_box(r_base, h_diag, w_live, c1, mu_val, lo_solve, hi_solve), 0.0
        if float(np.sum(lo_solve)) >= -1e-13:
            return lo_solve.copy(), 0.0
        if float(np.sum(hi_solve)) <= 1e-13:
            return hi_solve.copy(), 0.0
        w0 = _primal_1d_l1_l2_box(r_base, h_diag, w_live, c1, mu_val, lo_solve, hi_solve)
        s0 = float(np.sum(w0))
        if abs(s0) <= dual_tol:
            return w0, 0.0
        b_scale = float(
            np.max(
                np.abs(r_base)
                + h_diag * np.maximum(np.abs(lo_solve), np.abs(hi_solve))
                + c1
                + mu_val
            )
            + 1.0
        )
        if s0 > 0.0:
            nu_lo, nu_hi = 0.0, b_scale
            for _ in range(48):
                if (
                    float(
                        np.sum(
                            _primal_1d_l1_l2_box(
                                r_base - nu_hi, h_diag, w_live, c1, mu_val, lo_solve, hi_solve
                            )
                        )
                    )
                    <= 0.0
                ):
                    break
                nu_hi *= 2.0
        else:
            nu_lo, nu_hi = -b_scale, 0.0
            for _ in range(48):
                if (
                    float(
                        np.sum(
                            _primal_1d_l1_l2_box(
                                r_base - nu_lo, h_diag, w_live, c1, mu_val, lo_solve, hi_solve
                            )
                        )
                    )
                    >= 0.0
                ):
                    break
                nu_lo *= 2.0
        w_m = w0
        nu_m = 0.0
        for _ in range(80):
            nu_m = 0.5 * (nu_lo + nu_hi)
            w_m = _primal_1d_l1_l2_box(
                r_base - nu_m, h_diag, w_live, c1, mu_val, lo_solve, hi_solve
            )
            sm = float(np.sum(w_m))
            if abs(sm) <= dual_tol or (nu_hi - nu_lo) <= 1e-15 * max(1.0, abs(nu_m)):
                break
            if sm > 0.0:
                nu_lo = nu_m
            else:
                nu_hi = nu_m
        return w_m, float(nu_m)

    w_star, nu_star = _solve_inner_nu(0.0)
    mu_star = 0.0
    if float(np.sum(np.abs(w_star))) > eff_cap + dual_tol:
        mu_lo = 0.0
        mu_hi = float(np.max(np.abs(r_base) + c1 + h_diag * float(spec.max_abs_weight)) + 1.0)
        for _ in range(48):
            wt_m, _ = _solve_inner_nu(mu_hi)
            if float(np.sum(np.abs(wt_m))) <= eff_cap + dual_tol:
                break
            mu_hi *= 2.0
        for _ in range(80):
            mu_mid = 0.5 * (mu_lo + mu_hi)
            w_m, nu_m = _solve_inner_nu(mu_mid)
            gm = float(np.sum(np.abs(w_m)))
            w_star, nu_star, mu_star = w_m, nu_m, mu_mid
            if abs(gm - eff_cap) <= dual_tol or (mu_hi - mu_lo) <= 1e-15 * max(1.0, mu_mid):
                break
            if gm > eff_cap:
                mu_lo = mu_mid
            else:
                mu_hi = mu_mid

    w_star = np.where(frozen, w_live, w_star)

    def _eval_obj(w_vec: np.ndarray) -> float:
        dw_v = w_vec - w_live
        return float(
            0.5 * np.sum(d_eff * (w_vec * w_vec))
            - np.sum(a_v * w_vec)
            + np.sum(c1 * np.abs(dw_v))
            + (0.5 * quad_coeff) * np.sum(lam_q * (dw_v * dw_v))
            + np.sum(i_pre * dw_v)
        )

    # Always compute true solver KKT feasibility residual against ORIGINAL contract constraints!
    box_viol = float(max(0.0, np.max(lo - w_star), np.max(w_star - hi)))
    gross_viol = max(0.0, float(np.sum(np.abs(w_star))) - contract_cap)
    net_viol = abs(float(np.sum(w_star))) if is_dn else 0.0
    lo_sign_viol = float(max(0.0, np.max(-w_star))) if not is_dn else 0.0
    solver_kkt_residual = float(max(box_viol, gross_viol, net_viol, lo_sign_viol))

    obj_star = _eval_obj(w_star)
    obj_hold = _eval_obj(w_live)
    net_imp = max(0.0, obj_hold - obj_star)
    w_live_feas = bool(
        np.all(w_live >= lo - 1e-10)
        and np.all(w_live <= hi + 1e-10)
        and float(np.sum(np.abs(w_live))) <= contract_cap + 1e-10
        and ((not is_dn) or abs(float(np.sum(w_live))) <= 1e-9)
    )
    policy_abstained = False
    if (
        w_live_feas
        and float(spec.min_net_edge_improvement) > 0.0
        and net_imp < float(spec.min_net_edge_improvement)
    ):
        w_star = w_live.copy()
        net_imp = 0.0
        policy_abstained = True
    dw = w_star - w_live
    if not policy_abstained and float(np.sum(np.abs(dw))) <= 1e-12:
        policy_abstained = True

    return OW2GPStepResult(
        weights=w_star,
        delta_weights=dw,
        ow2_pretrade_overhang=i_pre,
        net_edge_improvement=float(net_imp),
        solver_kkt_residual=solver_kkt_residual,
        policy_abstained=policy_abstained,
        dual_nu=float(nu_star),
        dual_mu=float(mu_star),
    )


@dataclass(frozen=True)
class A1PlusProposalsV15:
    """`4`-action `A1+` micro-share proposals + exact `6` repaired causal features + provenance."""

    qty_by_action: dict[ActionName, np.ndarray]  # [N] int64 micro-shares per action
    weights_by_action: dict[ActionName, np.ndarray]  # [N] float64 target weights per action
    critic_features_6d: np.ndarray  # [6] float64
    gp_step: OW2GPStepResult
    recipe_sha256: str
    dn_derisk_feasible: bool = True
    dn_derisk_net_residual_femto: int = 0
    feasible_by_action: dict[ActionName, bool] = field(default_factory=dict)
    feasible_actions: tuple[ActionName, ...] = ()
    net_residual_femto_by_action: dict[ActionName, int] = field(default_factory=dict)
    gross_after_femto_by_action: dict[ActionName, int] = field(default_factory=dict)
    gross_cap_femto: int = 0


def _split_closing_and_opening_slice(q0: int, d: int) -> tuple[int, int]:
    """Split executable order `d` into `(d_close, d_open)` with `d_close + d_open == d`."""
    if d == 0:
        return 0, 0
    q1 = q0 + d
    if q0 == 0 or (q0 > 0 and d > 0) or (q0 < 0 and d < 0):
        return 0, d
    if (q0 > 0 and q1 >= 0) or (q0 < 0 and q1 <= 0):
        return d, 0
    return -q0, q1


def _enforce_post_lot_gross_cap_py(
    dq_py: list[int],
    *,
    q_live_py: list[int],
    px_py: list[int],
    frz_py: list[bool],
    ex_py: list[bool],
    lot: int,
    gross_cap_femto: int,
) -> list[int]:
    """Strictly `O(N)` post-lot integer gross cap trimming discretionary openings (`T04-P0-01`).

    Preserves all frozen, mandatory PIT exit, and position-closing slices; trims ONLY
    discretionary opening slices (`d_open`, including sign-flip openings when `q0 * q1 < 0`)
    until post-lot integer gross is `<= gross_cap_femto` (or no discretionary openings remain).
    """
    n = len(dq_py)
    d = list(dq_py)
    gross_after = sum(abs(q_live_py[i] + d[i]) * px_py[i] for i in range(n))
    if gross_after <= gross_cap_femto:
        return d
    excess = gross_after - gross_cap_femto
    for i in range(n):
        if excess <= 0:
            break
        if frz_py[i] or ex_py[i] or d[i] == 0:
            continue
        q0 = q_live_py[i]
        d_close, d_open = _split_closing_and_opening_slice(q0, d[i])
        if d_open == 0 or px_py[i] <= 0:
            continue
        s_i = lot * px_py[i]
        open_lots = abs(d_open) // lot
        if open_lots > 0 and s_i > 0:
            k = min(open_lots, (excess + s_i - 1) // s_i)
            if k > 0:
                sgn_open = 1 if d_open > 0 else -1
                d[i] -= sgn_open * k * lot
                excess -= k * s_i
        # If an odd-lot sign-flip opening still exceeds cap, exact full exit (`d = -q0`) is legal!
        if excess > 0 and d_close == -q0 and q0 != 0:
            rem_open = q0 + d[i]
            if q0 * rem_open < 0:
                d[i] = -q0
                excess -= abs(rem_open) * px_py[i]
    return d


def _repair_exec_dn_openings_py(
    dq_py: list[int],
    *,
    q_live_py: list[int],
    px_py: list[int],
    frz_py: list[bool],
    lot: int,
    dq_pre_gross_py: list[int] | None = None,
    gross_cap_femto: int | None = None,
) -> list[int]:
    """Strictly `O(N)` execution-time DN guard (`A-T06-P0-02`, `T08..T11`).

    Separates every executable order into pinned closing slice `d_close` and trimmable
    discretionary opening slice `d_open`. NEVER cancels closing slices, NEVER creates unrequested
    orders on zero-order assets, evaluates order-independent pre-trimming single-reduction and
    bounded grouped Diophantine recovery (including reserved-2-var multi-group Diophantine inside
    the `<= 1,024` budget) ahead of index-dependent sequential trimming, uses ZERO `sorted()`
    calls, and guarantees `|r_final| <= |r_base|` and gross cap.
    """
    n = len(dq_py)

    def _run_step1_on_seq() -> tuple[list[int], int, bool]:
        d_close = [0] * n
        d_op = [0] * n
        has_open = False
        for i in range(n):
            if frz_py[i] or dq_py[i] == 0:
                continue
            dc, do = _split_closing_and_opening_slice(q_live_py[i], dq_py[i])
            d_close[i] = dc
            d_op[i] = do
            if do != 0:
                has_open = True

        q_base = [q_live_py[i] + d_close[i] for i in range(n)]
        r_base = sum(q_base[i] * px_py[i] for i in range(n))
        r_cur = sum((q_base[i] + d_op[i]) * px_py[i] for i in range(n))
        if not has_open or r_cur == 0:
            d_out = [d_close[i] + d_op[i] for i in range(n)]
            return d_out, r_cur, False

        sgn = 1 if r_cur > 0 else -1
        target = abs(r_cur)
        avail = [0] * n
        opp_avail = [0] * n
        steps = [lot * px_py[i] for i in range(n)]
        for i in range(n):
            if frz_py[i] or steps[i] <= 0 or d_op[i] == 0:
                continue
            if d_op[i] * sgn > 0:
                avail[i] = abs(d_op[i]) // lot
            elif d_op[i] * sgn < 0:
                opp_avail[i] = abs(d_op[i]) // lot

        def _take_open_lots(
            idxs: list[int], av_vec: list[int], k_need: int, delta_sign: int
        ) -> None:
            rem = k_need
            for idx in idxs:
                if rem <= 0:
                    break
                take = min(av_vec[idx], rem)
                if take > 0:
                    d_op[idx] += delta_sign * take * lot
                    av_vec[idx] -= take
                    rem -= take

        solved = False
        two_sided = False
        seen: dict[int, int] = {}
        opp_seen: dict[int, int] = {}
        by_step: dict[int, list[int]] = {}
        step_cap: dict[int, int] = {}
        opp_by_step: dict[int, list[int]] = {}
        opp_step_cap: dict[int, int] = {}
        for i in range(n):
            s_i = steps[i]
            if s_i <= 0:
                continue
            if opp_avail[i] > 0:
                if s_i not in opp_seen:
                    opp_seen[s_i] = i
                opp_by_step.setdefault(s_i, []).append(i)
                opp_step_cap[s_i] = opp_step_cap.get(s_i, 0) + opp_avail[i]
            av = avail[i]
            if av <= 0:
                continue
            by_step.setdefault(s_i, []).append(i)
            step_cap[s_i] = step_cap.get(s_i, 0) + av
            if target % s_i == 0 and (target // s_i) <= av:
                d_op[i] -= sgn * (target // s_i) * lot
                solved = True
                break
            if s_i < target:
                comp = target - s_i
                if comp == s_i and av >= 2:
                    d_op[i] -= sgn * 2 * lot
                    solved = True
                    break
                j = seen.get(comp)
                if j is not None:
                    d_op[j] -= sgn * lot
                    d_op[i] -= sgn * lot
                    solved = True
                    break
                if s_i not in seen:
                    seen[s_i] = i

        if not solved:
            for s_a, tot_a in step_cap.items():
                if target % s_a == 0 and (target // s_a) <= tot_a:
                    _take_open_lots(by_step[s_a], avail, target // s_a, -sgn)
                    solved = True
                    break

        step_keys = list(step_cap.keys())[:32]
        if not solved:
            for idx_a in range(len(step_keys)):
                if solved:
                    break
                s_a = step_keys[idx_a]
                cap_a = step_cap[s_a]
                for idx_b in range(idx_a + 1, len(step_keys)):
                    s_b = step_keys[idx_b]
                    cap_b = step_cap[s_b]
                    g = math.gcd(s_a, s_b)
                    if target % g != 0:
                        continue
                    a1, b1, t1 = s_a // g, s_b // g, target // g
                    ka_min = 0 if b1 == 1 else (t1 * pow(a1, -1, b1)) % b1
                    ka_max = min(cap_a, t1 // a1)
                    if ka_max < ka_min:
                        continue
                    rem_rhs = t1 - b1 * cap_b
                    if rem_rhs <= 0:
                        t_lo = 0
                    else:
                        ka_lo = (rem_rhs + a1 - 1) // a1
                        t_lo = 0 if ka_lo <= ka_min else ((ka_lo - ka_min) + b1 - 1) // b1
                    t_hi = (ka_max - ka_min) // b1
                    if t_lo <= t_hi:
                        k_a = ka_min + t_lo * b1
                        k_b = (t1 - a1 * k_a) // b1
                        if (
                            0 <= k_a <= cap_a
                            and 0 <= k_b <= cap_b
                            and k_a * s_a + k_b * s_b == target
                        ):
                            _take_open_lots(by_step[s_a], avail, k_a, -sgn)
                            _take_open_lots(by_step[s_b], avail, k_b, -sgn)
                            solved = True
                            break

        if not solved:
            fit_items: list[tuple[int, int]] = []
            too_many = False
            for i in range(n):
                av = avail[i]
                s_i = steps[i]
                if av <= 0 or s_i <= 0 or s_i > target:
                    continue
                k_cap = min(av, target // s_i)
                if len(fit_items) + k_cap > 16:
                    too_many = True
                    break
                for _ in range(k_cap):
                    fit_items.append((s_i, i))
            if not too_many and fit_items:
                mid = len(fit_items) // 2
                left_it, right_it = fit_items[:mid], fit_items[mid:]
                left_map: dict[int, int] = {0: 0}
                for bit, (s_v, _) in enumerate(left_it):
                    bmask = 1 << bit
                    for sm, mk in list(left_map.items()):
                        ns = sm + s_v
                        if ns <= target and ns not in left_map:
                            left_map[ns] = mk | bmask
                right_map: dict[int, int] = {0: 0}
                for bit, (s_v, _) in enumerate(right_it):
                    bmask = 1 << bit
                    for sm, mk in list(right_map.items()):
                        ns = sm + s_v
                        if ns <= target and ns not in right_map:
                            right_map[ns] = mk | bmask
                for r_sum, r_mk in right_map.items():
                    l_mk = left_map.get(target - r_sum)
                    if l_mk is not None:
                        for bit, (_, a_idx) in enumerate(left_it):
                            if l_mk & (1 << bit):
                                d_op[a_idx] -= sgn * lot
                        for bit, (_, a_idx) in enumerate(right_it):
                            if r_mk & (1 << bit):
                                d_op[a_idx] -= sgn * lot
                        solved = True
                        break

        if not solved:
            for s_a in step_cap:
                if s_a > target:
                    j_opp = opp_seen.get(s_a - target)
                    if j_opp is not None:
                        d_op[by_step[s_a][0]] -= sgn * lot
                        d_op[j_opp] += sgn * lot
                        solved = True
                        two_sided = True
                        break

        if not solved:
            opp_keys = list(opp_step_cap.keys())[:16]
            for s_a in step_keys[:16]:
                if solved:
                    break
                cap_a = step_cap[s_a]
                for s_b in opp_keys:
                    cap_b = opp_step_cap[s_b]
                    g = math.gcd(s_a, s_b)
                    if target % g != 0:
                        continue
                    a1, b1, t1 = s_a // g, s_b // g, target // g
                    ka_min = 0 if b1 == 1 else (t1 * pow(a1, -1, b1)) % b1
                    ka_lo = max(1, (t1 + b1 + a1 - 1) // a1)
                    ka_hi = min(cap_a, (t1 + b1 * cap_b) // a1)
                    if ka_hi < ka_min or ka_hi < ka_lo:
                        continue
                    t_lo = 0 if ka_lo <= ka_min else ((ka_lo - ka_min) + b1 - 1) // b1
                    t_hi = (ka_hi - ka_min) // b1
                    if t_lo <= t_hi:
                        k_a = ka_min + t_lo * b1
                        k_b = (a1 * k_a - t1) // b1
                        if (
                            1 <= k_a <= cap_a
                            and 1 <= k_b <= cap_b
                            and k_a * s_a - k_b * s_b == target
                        ):
                            _take_open_lots(by_step[s_a], avail, k_a, -sgn)
                            _take_open_lots(opp_by_step[s_b], opp_avail, k_b, sgn)
                            solved = True
                            two_sided = True
                            break

        greedy_modified = False
        if not solved:
            r = r_cur
            for i in range(n):
                av = avail[i]
                s_i = steps[i]
                if av > 0 and s_i > 0 and s_i <= abs(r):
                    k = min(av, abs(r) // s_i)
                    d_op[i] -= sgn * k * lot
                    avail[i] -= k
                    r -= sgn * k * s_i
                    greedy_modified = True
                    if r == 0:
                        break
            if r != 0:
                best_i = -1
                best_abs = abs(r)
                for i in range(n):
                    if avail[i] > 0 and steps[i] > 0:
                        cand_abs = abs(r - sgn * steps[i])
                        if cand_abs < best_abs:
                            best_abs = cand_abs
                            best_i = i
                if best_i >= 0:
                    d_op[best_i] -= sgn * lot
                    greedy_modified = True

        # Odd-lot reversal exact full-close (`T08-P1-01`: `d_close == -q0`, `|d_op| < lot`):
        # check exact single odd-lot closure BEFORE partial odd reductions (`A-T15-P1-02`)!
        r_odd = sum((q_base[i] + d_op[i]) * px_py[i] for i in range(n))
        if r_odd != 0:
            odd_exact_hit = False
            for i in range(n):
                if (
                    not frz_py[i]
                    and q_live_py[i] != 0
                    and d_close[i] == -q_live_py[i]
                    and d_op[i] != 0
                    and abs(d_op[i]) < lot
                    and px_py[i] > 0
                    and r_odd - d_op[i] * px_py[i] == 0
                ):
                    d_op[i] = 0
                    r_odd = 0
                    odd_exact_hit = True
                    if not greedy_modified:
                        solved = True
                    break
            if not odd_exact_hit:
                for i in range(n):
                    if (
                        not frz_py[i]
                        and q_live_py[i] != 0
                        and d_close[i] == -q_live_py[i]
                        and d_op[i] != 0
                        and abs(d_op[i]) < lot
                        and px_py[i] > 0
                    ):
                        r_try = r_odd - d_op[i] * px_py[i]
                        if abs(r_try) < abs(r_odd):
                            d_op[i] = 0
                            r_odd = r_try

        r_best = sum((q_base[i] + d_op[i]) * px_py[i] for i in range(n))
        if abs(r_best) > abs(r_base) or (abs(r_best) == abs(r_base) and r_best != r_base):
            return list(d_close), r_base, False
        needs_grouped_comparison = two_sided or not solved
        return [d_close[i] + d_op[i] for i in range(n)], r_best, needs_grouped_comparison

    if dq_pre_gross_py is None or gross_cap_femto is None:
        d_s1_only, _, _ = _run_step1_on_seq()
        return d_s1_only

    d_close_orig = [0] * n
    d_open_orig = [0] * n
    has_orig_open = False
    for i in range(n):
        if frz_py[i] or dq_pre_gross_py[i] == 0:
            continue
        dc_o, do_o = _split_closing_and_opening_slice(q_live_py[i], dq_pre_gross_py[i])
        d_close_orig[i] = dc_o
        d_open_orig[i] = do_o
        if do_o != 0:
            has_orig_open = True

    q_base_o = [q_live_py[i] + d_close_orig[i] for i in range(n)]
    r_base_o = sum(q_base_o[i] * px_py[i] for i in range(n))
    gross_base_o = sum(abs(q_base_o[i]) * px_py[i] for i in range(n))
    rem_gross_cap = gross_cap_femto - gross_base_o
    r_orig = sum((q_base_o[i] + d_open_orig[i]) * px_py[i] for i in range(n))
    gross_orig = sum(abs(q_base_o[i] + d_open_orig[i]) * px_py[i] for i in range(n))
    gross_was_trimmed = gross_orig > gross_cap_femto

    # When gross was NOT trimmed (`dq_py == dq_pre_gross_py`), run Step 1 first (`A:2268`!).
    # Preserve immediate return for originally neutral orders and deterministic exact 1-sided
    # shortcuts; when reaching `r=0` required 2-sided opposing trims (`A-T14-P1-01`) or
    # greedy / partial odd-lot heuristics (`A-T15-P1-02`), retain `d_step1_cache` as incumbent
    # so grouped recovery selects the order-invariant minimum-gross `$0`-net!
    d_step1_cache: list[int] | None = None
    r_step1_cache = 0
    if not gross_was_trimmed:
        d_step1_cache, r_step1_cache, s1_needs_grouped = _run_step1_on_seq()
        if (r_step1_cache == 0 and not s1_needs_grouped) or not has_orig_open or rem_gross_cap <= 0:
            return d_step1_cache
    elif not has_orig_open or rem_gross_cap <= 0:
        return d_close_orig

    best_d = list(d_close_orig)
    best_abs_r = abs(r_base_o)
    best_gross = gross_base_o
    if d_step1_cache is not None:
        gross_s1 = sum(abs(q_live_py[i] + d_step1_cache[i]) * px_py[i] for i in range(n))
        if (abs(r_step1_cache), gross_s1) < (best_abs_r, best_gross):
            best_d = list(d_step1_cache)
            best_abs_r = abs(r_step1_cache)
            best_gross = gross_s1

    def _legal_open_count(i_idx: int) -> int:
        """Strictly `O(1)` cardinality of legal opening choices (`A-T09-P1-02`)."""
        do_i = d_open_orig[i_idx]
        px_i = px_py[i_idx]
        if do_i == 0 or px_i <= 0:
            return 1
        m_orig = abs(do_i)
        m_cap = min(m_orig, rem_gross_cap // px_i)
        first = (m_orig % lot) or lot
        if m_cap < first:
            return 1
        return 2 + (m_cap - first) // lot

    def _legal_open_opts(i_idx: int) -> list[int]:
        do_i = d_open_orig[i_idx]
        px_i = px_py[i_idx]
        if do_i == 0 or px_i <= 0:
            return [0]
        m_orig = abs(do_i)
        m_cap = min(m_orig, rem_gross_cap // px_i)
        first = (m_orig % lot) or lot
        if m_cap < first:
            return [0]
        s_i = 1 if do_i > 0 else -1
        k_max = (m_cap - first) // lot
        return [0] + [s_i * (first + k * lot) for k in range(k_max + 1)]

    def _is_legal_single(i_chk: int, u_val: int) -> bool:
        if frz_py[i_chk]:
            return u_val == 0
        dc_v = d_close_orig[i_chk] + u_val
        if abs(dc_v) > abs(dq_pre_gross_py[i_chk]):
            return False
        return dc_v % lot == 0 or (q_live_py[i_chk] != 0 and dc_v == -q_live_py[i_chk])

    def _is_legal_candidate(cand_d: list[int]) -> bool:
        g_tot = 0
        for i_chk in range(n):
            dc_v = cand_d[i_chk]
            if frz_py[i_chk] and dc_v != 0:
                return False
            if abs(dc_v) > abs(dq_pre_gross_py[i_chk]):
                return False
            if dc_v % lot != 0 and not (q_live_py[i_chk] != 0 and dc_v == -q_live_py[i_chk]):
                return False
            g_tot += abs(q_live_py[i_chk] + dc_v) * px_py[i_chk]
        return g_tot <= gross_cap_femto

    # Layer 2A-0 (`O(N)`, `T10-P0-01` & `T11-P1-01`): Ahead of sequential gross trimming,
    # test if a single legal discretionary reduction on `dq_pre_gross` removes `r_orig` exactly!
    if gross_was_trimmed and r_orig != 0 and (gross_orig - abs(r_orig)) <= gross_cap_femto:
        best_red_i = -1
        best_red_u = 0
        best_red_key = (-1, -1, -2)
        for i in range(n):
            do_i = d_open_orig[i]
            px_i = px_py[i]
            if do_i == 0 or px_i <= 0 or r_orig * do_i <= 0:
                continue
            if abs(r_orig) % px_i != 0:
                continue
            red_m = abs(r_orig) // px_i
            m_orig = abs(do_i)
            if red_m > m_orig:
                continue
            if red_m % lot != 0 and red_m != m_orig:
                continue
            s_i = 1 if do_i > 0 else -1
            u_new = s_i * (m_orig - red_m)
            red_key = (px_i, m_orig, s_i)
            if red_key > best_red_key and _is_legal_single(i, u_new):
                best_red_key = red_key
                best_red_i = i
                best_red_u = u_new
        if best_red_i >= 0:
            cand_d = [d_close_orig[k] + d_open_orig[k] for k in range(n)]
            cand_d[best_red_i] = d_close_orig[best_red_i] + best_red_u
            if _is_legal_candidate(cand_d):
                return cand_d

    # Exact gross lower bound for `$0`-net solutions: no `$0`-net vector can have smaller gross!
    min_zero_gross = gross_base_o + abs(r_base_o)

    # Layer 2A (`O(N)` strict, `T09-P1-01`): Single-opening exact hedge scan tracking scalar
    # winner in `O(1)` per candidate and materializing/validating ONCE (`0` `O(N^2)` scans!).
    best_single: tuple[int, int] | None = None
    for i in range(n):
        do_i = d_open_orig[i]
        px_i = px_py[i]
        if do_i == 0 or px_i <= 0 or r_base_o * do_i >= 0:
            continue
        s_i = 1 if do_i > 0 else -1
        m_orig = abs(do_i)
        m_cap = min(m_orig, rem_gross_cap // px_i)
        r_rem = m_orig % lot
        m_ideal = abs(r_base_o) // px_i
        cands_m: list[int] = []
        if r_rem == 0:
            k_max = m_cap // lot
            if k_max > 0:
                k_fl = min(k_max, m_ideal // lot)
                for k_try in (k_fl, k_fl + 1, k_max):
                    if 1 <= k_try <= k_max:
                        cands_m.append(k_try * lot)
        elif m_cap >= r_rem:
            k_max = (m_cap - r_rem) // lot
            k_fl = 0 if m_ideal < r_rem else min(k_max, (m_ideal - r_rem) // lot)
            for k_try in (0, k_fl, k_fl + 1, k_max):
                if 0 <= k_try <= k_max:
                    cands_m.append(r_rem + k_try * lot)
        for m_val in cands_m:
            cand_g = gross_base_o + m_val * px_i
            if cand_g > gross_cap_femto:
                continue
            cand_r = r_base_o + s_i * m_val * px_i
            if (abs(cand_r), cand_g) < (best_abs_r, best_gross) and _is_legal_single(
                i, s_i * m_val
            ):
                best_abs_r = abs(cand_r)
                best_gross = cand_g
                best_single = (i, s_i * m_val)

    if best_single is not None:
        cand_d = list(d_close_orig)
        cand_d[best_single[0]] += best_single[1]
        if _is_legal_candidate(cand_d):
            best_d = cand_d

    if best_abs_r == 0 and best_gross == min_zero_gross:
        return best_d

    # Layer 2A-Diophantine (`O(N)` aggregate + `O(1)` exact math, `T09..T11`):
    # Aggregate regular openings by `(sign, px)` retaining per-asset capacities (`0` sort!),
    # preserve odd-lot offsets separately, solve single-group, 2-group, and reserved-2-var
    # multi-group Diophantine inside the `<= 1,024` budget, and validate ONCE!
    # Unified group tuple: `(sgn, px, first_micro, max_total_micro, is_reg, entries)`
    GroupT = tuple[int, int, int, int, bool, list[tuple[int, int]]]
    pos_reg_tot: dict[int, int] = {}
    pos_reg_entries: dict[int, list[tuple[int, int]]] = {}
    neg_reg_tot: dict[int, int] = {}
    neg_reg_entries: dict[int, list[tuple[int, int]]] = {}
    pos_odd: dict[tuple[int, int], tuple[int, int]] = {}
    neg_odd: dict[tuple[int, int], tuple[int, int]] = {}
    same_odd_by_key: dict[tuple[int, int], list[tuple[int, int]]] = {}
    odd_singletons: list[GroupT] = []
    reg_overflow = False
    odd_overflow = False
    for i in range(n):
        do_i = d_open_orig[i]
        px_i = px_py[i]
        if do_i == 0 or px_i <= 0:
            continue
        m_orig = abs(do_i)
        m_cap = min(m_orig, rem_gross_cap // px_i)
        first_i = (m_orig % lot) or lot
        if m_cap < first_i:
            continue
        if m_orig % lot == 0:
            lots_i = m_cap // lot
            reg_tot = pos_reg_tot if do_i > 0 else neg_reg_tot
            reg_ent = pos_reg_entries if do_i > 0 else neg_reg_entries
            if px_i in reg_tot:
                reg_tot[px_i] += lots_i
                reg_ent[px_i].append((i, lots_i))
            elif len(reg_tot) < 16:
                reg_tot[px_i] = lots_i
                reg_ent[px_i] = [(i, lots_i)]
            else:
                reg_overflow = True
        else:
            key_i = (px_i, first_i)
            odd_map = pos_odd if do_i > 0 else neg_odd
            cur_rep = odd_map.get(key_i)
            if cur_rep is None:
                if len(odd_map) < 16:
                    odd_map[key_i] = (i, m_cap)
            elif m_cap > cur_rep[1]:
                odd_map[key_i] = (i, m_cap)
            if len(odd_singletons) < 12:
                odd_singletons.append(
                    (1 if do_i > 0 else -1, px_i, first_i, m_cap, False, [(i, m_cap)])
                )
            else:
                odd_overflow = True
            if r_base_o * do_i < 0:
                lst = same_odd_by_key.get(key_i)
                if lst is None:
                    if len(same_odd_by_key) < 16:
                        same_odd_by_key[key_i] = [(i, m_cap)]
                elif len(lst) < 2:
                    lst.append((i, m_cap))
                elif m_cap > min(lst[0][1], lst[1][1]):
                    rep_slot = 0 if lst[0][1] <= lst[1][1] else 1
                    lst[rep_slot] = (i, m_cap)

    def _apply_group_qty(cand_d: list[int], grp: GroupT, u_signed: int) -> bool:
        if u_signed == 0:
            return True
        _, _, _, _, is_reg, entries = grp
        sgn_g = 1 if u_signed > 0 else -1
        if not is_reg:
            cand_d[entries[0][0]] += u_signed
            return True
        rem_lots = abs(u_signed) // lot
        for idx_e, cap_lots_e in entries:
            if rem_lots <= 0:
                break
            take = min(cap_lots_e, rem_lots)
            if take > 0:
                cand_d[idx_e] += sgn_g * take * lot
                rem_lots -= take
        return rem_lots == 0

    def _solve_one_group(grp: GroupT, r_rem: int, g_rem: int) -> tuple[int, int, int] | None:
        sgn_g, px_g, f_g, m_cap_g, _, _ = grp
        if g_rem <= 0 or r_rem * sgn_g >= 0:
            return None
        m_eff = min(m_cap_g, g_rem // px_g)
        if m_eff < f_g:
            return None
        k_max = (m_eff - f_g) // lot
        m_id = abs(r_rem) // px_g
        k_fl = 0 if m_id < f_g else min(k_max, (m_id - f_g) // lot)
        best_1: tuple[int, int, int] | None = None
        for k_try in (0, k_fl, k_fl + 1, k_max):
            if not (0 <= k_try <= k_max):
                continue
            m_val = f_g + k_try * lot
            g_add = m_val * px_g
            if g_add > g_rem:
                continue
            abs_r = abs(r_rem + sgn_g * g_add)
            if best_1 is None or (abs_r, g_add) < (best_1[0], best_1[1]):
                best_1 = (abs_r, g_add, sgn_g * m_val)
        return best_1

    def _solve_two_groups(
        grp1: GroupT, grp2: GroupT, r_rem: int, g_rem: int
    ) -> tuple[int, int, int, int] | None:
        if g_rem <= 0:
            return None
        sgn1, p1, f1, m1_cap, reg1, ent1 = grp1
        sgn2, p2, f2, m2_cap, reg2, ent2 = grp2
        if not reg1 and not reg2 and ent1[0][0] == ent2[0][0]:
            return None
        m1_eff = min(m1_cap, g_rem // p1)
        m2_eff = min(m2_cap, g_rem // p2)
        if m1_eff < f1 or m2_eff < f2:
            return None
        x_max = (m1_eff - f1) // lot
        y_max = (m2_eff - f2) // lot
        a_coef = lot * p1
        b_coef = lot * p2
        g = math.gcd(a_coef, b_coef)
        a1 = a_coef // g
        b1 = b_coef // g
        inv_a1 = 0 if b1 == 1 else pow(a1, -1, b1)
        best_2: tuple[int, int, int, int] | None = None

        if sgn1 != sgn2:
            # Opposite signs: ensure `p_pos` has `+1`, `p_neg` has `-1`
            swapped = sgn1 < 0
            if swapped:
                p1, f1, x_max, a1, p2, f2, y_max, b1 = p2, f2, y_max, b1, p1, f1, x_max, a1
                inv_a1 = 0 if b1 == 1 else pow(a1, -1, b1)
            c_rhs = -r_rem - f1 * p1 + f2 * p2
            if c_rhs % g == 0:
                c_tgts: tuple[int, ...] = (c_rhs,)
            else:
                c_lo = (c_rhs // g) * g
                c_tgts = (c_lo, c_lo + g)
            for c_tgt in c_tgts:
                c1 = c_tgt // g
                x0 = 0 if b1 == 1 else (c1 * inv_a1) % b1
                if x0 > x_max:
                    continue
                y0 = (a1 * x0 - c1) // b1
                if y0 > y_max:
                    continue
                t_lo = 0 if y0 >= 0 else (-y0 + a1 - 1) // a1
                t_hi = min((x_max - x0) // b1, (y_max - y0) // a1)
                if t_lo > t_hi:
                    continue
                x_val = x0 + t_lo * b1
                y_val = y0 + t_lo * a1
                u_pos = f1 + lot * x_val
                u_neg = -(f2 + lot * y_val)
                g_add = u_pos * p1 + (-u_neg) * p2
                if g_add > g_rem:
                    continue
                abs_r = abs(r_rem + u_pos * p1 + u_neg * p2)
                u1_out, u2_out = (u_neg, u_pos) if swapped else (u_pos, u_neg)
                if best_2 is None or (abs_r, g_add) < (best_2[0], best_2[1]):
                    best_2 = (abs_r, g_add, u1_out, u2_out)
            return best_2

        # Same sign (`sgn1 == sgn2`): only helpful when opposing `r_rem`!
        if r_rem * sgn1 >= 0:
            return None
        c_rhs = abs(r_rem) - f1 * p1 - f2 * p2
        if c_rhs < 0:
            g_add = f1 * p1 + f2 * p2
            if g_add <= g_rem:
                abs_r = abs(r_rem + sgn1 * g_add)
                return (abs_r, g_add, sgn1 * f1, sgn1 * f2)
            return None
        if c_rhs % g == 0:
            c_tgts_s: tuple[int, ...] = (c_rhs,)
        else:
            c_lo = (c_rhs // g) * g
            c_tgts_s = (c_lo, c_lo + g)
        for c_tgt in c_tgts_s:
            if c_tgt < 0:
                continue
            c1 = c_tgt // g
            x0 = 0 if b1 == 1 else (c1 * inv_a1) % b1
            x_hi = min(x_max, c1 // a1)
            if x_hi < x0:
                continue
            rem_rhs = c1 - b1 * y_max
            if rem_rhs <= 0:
                t_lo = 0
            else:
                x_lo = (rem_rhs + a1 - 1) // a1
                t_lo = 0 if x_lo <= x0 else ((x_lo - x0) + b1 - 1) // b1
            t_hi = (x_hi - x0) // b1
            if t_lo > t_hi:
                continue
            x_val = x0 + t_lo * b1
            y_val = (c1 - a1 * x_val) // b1
            u1 = sgn1 * (f1 + lot * x_val)
            u2 = sgn1 * (f2 + lot * y_val)
            g_add = abs(u1) * p1 + abs(u2) * p2
            if g_add > g_rem:
                continue
            abs_r = abs(r_rem + u1 * p1 + u2 * p2)
            if best_2 is None or (abs_r, g_add) < (best_2[0], best_2[1]):
                best_2 = (abs_r, g_add, u1, u2)
        return best_2

    # Build unified regular-aggregated + odd-lot groups (`<= 32` per sign, strictly `O(1)` pairs!)
    reg_groups: list[GroupT] = []
    pos_groups: list[GroupT] = []
    for p_v, tot_l in pos_reg_tot.items():
        cap_l = min(tot_l, rem_gross_cap // (lot * p_v))
        if cap_l > 0:
            grp_p: GroupT = (1, p_v, lot, cap_l * lot, True, pos_reg_entries[p_v])
            pos_groups.append(grp_p)
            reg_groups.append(grp_p)
    for (p_v, f_v), (idx_o, m_cap_o) in pos_odd.items():
        pos_groups.append((1, p_v, f_v, m_cap_o, False, [(idx_o, m_cap_o)]))

    neg_groups: list[GroupT] = []
    for p_v, tot_l in neg_reg_tot.items():
        cap_l = min(tot_l, rem_gross_cap // (lot * p_v))
        if cap_l > 0:
            grp_n: GroupT = (-1, p_v, lot, cap_l * lot, True, neg_reg_entries[p_v])
            neg_groups.append(grp_n)
            reg_groups.append(grp_n)
    for (p_v, f_v), (idx_o, m_cap_o) in neg_odd.items():
        neg_groups.append((-1, p_v, f_v, m_cap_o, False, [(idx_o, m_cap_o)]))

    # Single aggregated opposing regular group check (`O(1)` over `<= 16` distinct prices!)
    if r_base_o != 0:
        opp_grps_1 = pos_groups if r_base_o < 0 else neg_groups
        best_agg_1: tuple[GroupT, int] | None = None
        for grp_1 in opp_grps_1:
            if not grp_1[4]:
                continue
            sol_1 = _solve_one_group(grp_1, r_base_o, rem_gross_cap)
            if sol_1 is not None:
                abs_r1, g_add1, u_1 = sol_1
                cand_g1 = gross_base_o + g_add1
                if (abs_r1, cand_g1) < (best_abs_r, best_gross):
                    best_abs_r = abs_r1
                    best_gross = cand_g1
                    best_agg_1 = (grp_1, u_1)
        if best_agg_1 is not None:
            cand_d = list(d_close_orig)
            if _apply_group_qty(cand_d, best_agg_1[0], best_agg_1[1]) and _is_legal_candidate(
                cand_d
            ):
                best_d = cand_d
        if best_abs_r == 0 and best_gross == min_zero_gross:
            return best_d

    # 2-Group Diophantine (opposite-sign AND same-sign opposing pairs, strictly `O(1)` pairs!)
    best_grp_pair: tuple[GroupT, int, GroupT, int] | None = None
    for grp1 in pos_groups:
        for grp2 in neg_groups:
            sol_p = _solve_two_groups(grp1, grp2, r_base_o, rem_gross_cap)
            if sol_p is not None:
                abs_rp, g_addp, u1_p, u2_p = sol_p
                cand_gp = gross_base_o + g_addp
                if (abs_rp, cand_gp) < (best_abs_r, best_gross):
                    best_abs_r = abs_rp
                    best_gross = cand_gp
                    best_grp_pair = (grp1, u1_p, grp2, u2_p)

    if r_base_o != 0 and abs(r_base_o) <= rem_gross_cap:
        s_opp = -1 if r_base_o > 0 else 1
        same_groups: list[GroupT] = []
        opp_rtot2 = pos_reg_tot if s_opp > 0 else neg_reg_tot
        opp_rent2 = pos_reg_entries if s_opp > 0 else neg_reg_entries
        for p_v, tot_l in opp_rtot2.items():
            cap_l = min(tot_l, rem_gross_cap // (lot * p_v))
            if cap_l > 0:
                same_groups.append((s_opp, p_v, lot, cap_l * lot, True, opp_rent2[p_v]))
        for (px_k, f_k), entries_k in same_odd_by_key.items():
            for idx_e, m_cap_e in entries_k:
                same_groups.append((s_opp, px_k, f_k, m_cap_e, False, [(idx_e, m_cap_e)]))
        n_so = len(same_groups)
        for p_a in range(n_so):
            for p_b in range(p_a + 1, n_so):
                sol_s = _solve_two_groups(
                    same_groups[p_a], same_groups[p_b], r_base_o, rem_gross_cap
                )
                if sol_s is not None:
                    abs_rs, g_adds, u1_s, u2_s = sol_s
                    cand_gs = gross_base_o + g_adds
                    if (abs_rs, cand_gs) < (best_abs_r, best_gross):
                        best_abs_r = abs_rs
                        best_gross = cand_gs
                        best_grp_pair = (same_groups[p_a], u1_s, same_groups[p_b], u2_s)

    if best_grp_pair is not None:
        g1_w, u1_w, g2_w, u2_w = best_grp_pair
        cand_d = list(d_close_orig)
        if (
            _apply_group_qty(cand_d, g1_w, u1_w)
            and _apply_group_qty(cand_d, g2_w, u2_w)
            and _is_legal_candidate(cand_d)
        ):
            best_d = cand_d

    if best_abs_r == 0 and best_gross == min_zero_gross:
        return best_d

    # Layer 2B-MultiGroup (`T11-P0-01` & `A-T12-P0-01`): Preserve every eligible odd-lot
    # reversal as an independent singleton (`<= 12` can fit inside `<= 1,024` residual budget!),
    # reserve the 2 largest-cardinality groups for the exact 2-var Diophantine solver, and
    # enumerate remaining grids ONLY when their product `<= 1,024` (`0` `sorted()`, `O(1)` check!).
    all_groups: list[GroupT] = reg_groups + odd_singletons
    if not reg_overflow and not odd_overflow and len(all_groups) >= 3:
        g_cnts = [2 + (grp[3] - grp[2]) // lot for grp in all_groups]
        r1_pos = -1
        r2_pos = -1
        r1_key = (-1, -1, -2)
        r2_key = (-1, -1, -2)
        for g_i, grp_i in enumerate(all_groups):
            g_key = (g_cnts[g_i], grp_i[1], grp_i[0])
            if g_key > r1_key:
                r2_pos, r2_key = r1_pos, r1_key
                r1_pos, r1_key = g_i, g_key
            elif g_key > r2_key:
                r2_pos, r2_key = g_i, g_key
        rem_g_idxs = [g_i for g_i in range(len(all_groups)) if g_i not in (r1_pos, r2_pos)]
        rem_prod = 1
        rem_ok = True
        for g_i in rem_g_idxs:
            rem_prod *= g_cnts[g_i]
            if rem_prod > 1024:
                rem_ok = False
                break
        if rem_ok:
            res1 = all_groups[r1_pos]
            res2 = all_groups[r2_pos]
            rem_opts: list[list[int]] = []
            rem_px: list[int] = []
            for g_i in rem_g_idxs:
                s_g, p_g, f_g, m_g, _, _ = all_groups[g_i]
                k_m = (m_g - f_g) // lot
                rem_opts.append([0] + [s_g * (f_g + k * lot) for k in range(k_m + 1)])
                rem_px.append(p_g)
            best_mg: tuple[tuple[int, ...], int, int] | None = None
            for combo in itertools.product(*rem_opts):
                g_used = 0
                r_used = 0
                for pos_c, u_c in enumerate(combo):
                    if u_c != 0:
                        pv_c = rem_px[pos_c]
                        g_used += abs(u_c) * pv_c
                        r_used += u_c * pv_c
                if g_used > rem_gross_cap:
                    continue
                r_rem = r_base_o + r_used
                g_rem = rem_gross_cap - g_used
                cand_g0 = gross_base_o + g_used
                if (abs(r_rem), cand_g0) < (best_abs_r, best_gross):
                    best_abs_r = abs(r_rem)
                    best_gross = cand_g0
                    best_mg = (combo, 0, 0)
                s_r1 = _solve_one_group(res1, r_rem, g_rem)
                if s_r1 is not None:
                    ar1, ga1, u1v = s_r1
                    cg1 = gross_base_o + g_used + ga1
                    if (ar1, cg1) < (best_abs_r, best_gross):
                        best_abs_r = ar1
                        best_gross = cg1
                        best_mg = (combo, u1v, 0)
                s_r2 = _solve_one_group(res2, r_rem, g_rem)
                if s_r2 is not None:
                    ar2, ga2, u2v = s_r2
                    cg2 = gross_base_o + g_used + ga2
                    if (ar2, cg2) < (best_abs_r, best_gross):
                        best_abs_r = ar2
                        best_gross = cg2
                        best_mg = (combo, 0, u2v)
                s_r12 = _solve_two_groups(res1, res2, r_rem, g_rem)
                if s_r12 is not None:
                    ar12, ga12, u12a, u12b = s_r12
                    cg12 = gross_base_o + g_used + ga12
                    if (ar12, cg12) < (best_abs_r, best_gross):
                        best_abs_r = ar12
                        best_gross = cg12
                        best_mg = (combo, u12a, u12b)
            if best_mg is not None:
                c_win, u1_w, u2_w = best_mg
                cand_d = list(d_close_orig)
                ok_mg = _apply_group_qty(cand_d, res1, u1_w) and _apply_group_qty(
                    cand_d, res2, u2_w
                )
                for pos_c, u_c in enumerate(c_win):
                    if ok_mg and u_c != 0:
                        ok_mg = _apply_group_qty(cand_d, all_groups[rem_g_idxs[pos_c]], u_c)
                if ok_mg and _is_legal_candidate(cand_d):
                    best_d = cand_d

    if best_abs_r == 0:
        return best_d

    # Layer 2B-NearestResidual (`A-T13-P1-01`): When exact `$0` net was not achieved,
    # reserve the 1 largest-cardinality group (`len >= 2`), enumerate the remaining
    # coordinates ONLY if their cardinality product `<= 1,024`, and evaluate `0` + nearest
    # legal lot levels (`floor`/`ceil`) via `_solve_one_group` for exact min `(abs(net), gross)`!
    if not reg_overflow and not odd_overflow and len(all_groups) >= 2:
        g1_cnts = [2 + (grp[3] - grp[2]) // lot for grp in all_groups]
        r_max_pos = 0
        r_max_key = (g1_cnts[0], all_groups[0][1], all_groups[0][0])
        for g_i in range(1, len(all_groups)):
            g_key = (g1_cnts[g_i], all_groups[g_i][1], all_groups[g_i][0])
            if g_key > r_max_key:
                r_max_pos = g_i
                r_max_key = g_key
        rem1_idxs = [g_i for g_i in range(len(all_groups)) if g_i != r_max_pos]
        rem1_prod = 1
        rem1_ok = True
        for g_i in rem1_idxs:
            rem1_prod *= g1_cnts[g_i]
            if rem1_prod > 1024:
                rem1_ok = False
                break
        if rem1_ok:
            res_one = all_groups[r_max_pos]
            rem1_opts: list[list[int]] = []
            rem1_px: list[int] = []
            for g_i in rem1_idxs:
                s_g, p_g, f_g, m_g, _, _ = all_groups[g_i]
                k_m = (m_g - f_g) // lot
                rem1_opts.append([0] + [s_g * (f_g + k * lot) for k in range(k_m + 1)])
                rem1_px.append(p_g)
            best_nr: tuple[tuple[int, ...], int] | None = None
            for combo in itertools.product(*rem1_opts):
                g_used = 0
                r_used = 0
                for pos_c, u_c in enumerate(combo):
                    if u_c != 0:
                        pv_c = rem1_px[pos_c]
                        g_used += abs(u_c) * pv_c
                        r_used += u_c * pv_c
                if g_used > rem_gross_cap:
                    continue
                r_rem = r_base_o + r_used
                g_rem = rem_gross_cap - g_used
                cand_g0 = gross_base_o + g_used
                if (abs(r_rem), cand_g0) < (best_abs_r, best_gross):
                    best_abs_r = abs(r_rem)
                    best_gross = cand_g0
                    best_nr = (combo, 0)
                s_r1 = _solve_one_group(res_one, r_rem, g_rem)
                if s_r1 is not None:
                    ar1, ga1, u1v = s_r1
                    cg1 = gross_base_o + g_used + ga1
                    if (ar1, cg1) < (best_abs_r, best_gross):
                        best_abs_r = ar1
                        best_gross = cg1
                        best_nr = (combo, u1v)
            if best_nr is not None:
                c_win, u_res_w = best_nr
                cand_d = list(d_close_orig)
                ok_nr = _apply_group_qty(cand_d, res_one, u_res_w)
                for pos_c, u_c in enumerate(c_win):
                    if ok_nr and u_c != 0:
                        ok_nr = _apply_group_qty(cand_d, all_groups[rem1_idxs[pos_c]], u_c)
                if ok_nr and _is_legal_candidate(cand_d):
                    best_d = cand_d

    # Layer 2B (`O(1)` cardinality check BEFORE allocation, `A-T09-P1-02`):
    # Materialize per-asset option lists ONLY when exact total/opposing product `<= 1,024`!
    all_idxs: list[int] = []
    prod_all = 1
    all_ok = True
    opp_idxs: list[int] = []
    prod_opp = 1
    opp_ok = True
    for i in range(n):
        if d_open_orig[i] == 0 or px_py[i] <= 0:
            continue
        if not all_ok and not opp_ok:
            break
        is_opp = r_base_o * d_open_orig[i] < 0
        if not all_ok and not is_opp:
            continue
        cnt_i = _legal_open_count(i)
        if cnt_i <= 1:
            continue
        if all_ok:
            prod_all *= cnt_i
            if prod_all > 1024:
                all_ok = False
            else:
                all_idxs.append(i)
        if opp_ok and is_opp:
            prod_opp *= cnt_i
            if prod_opp > 1024:
                opp_ok = False
            else:
                opp_idxs.append(i)

    enum_idxs: list[int] = (
        all_idxs if (all_ok and all_idxs) else (opp_idxs if (opp_ok and opp_idxs) else [])
    )

    if enum_idxs:
        enum_opts = [_legal_open_opts(idx) for idx in enum_idxs]
        enum_px = [px_py[idx] for idx in enum_idxs]
        best_combo: tuple[int, ...] | None = None
        for combo in itertools.product(*enum_opts):
            g_add = 0
            r_add = 0
            for pos, u_val in enumerate(combo):
                if u_val != 0:
                    p_v = enum_px[pos]
                    g_add += abs(u_val) * p_v
                    r_add += u_val * p_v
            if g_add > rem_gross_cap:
                continue
            cand_g = gross_base_o + g_add
            cand_abs_r = abs(r_base_o + r_add)
            if (cand_abs_r, cand_g) < (best_abs_r, best_gross):
                best_abs_r = cand_abs_r
                best_gross = cand_g
                best_combo = combo
        if best_combo is not None:
            cand_d = list(d_close_orig)
            for pos, u_val in enumerate(best_combo):
                cand_d[enum_idxs[pos]] += u_val
            if _is_legal_candidate(cand_d):
                best_d = cand_d
    elif r_base_o != 0 and best_abs_r > 0:
        # Layer 2C (`O(N)` fallback when combo product `> 1,024`): linear greedy opposing hedge!
        cand_d = list(d_close_orig)
        r_g = r_base_o
        rem_g = rem_gross_cap
        for i in range(n):
            if r_g == 0 or rem_g <= 0:
                break
            do_i = d_open_orig[i]
            px_i = px_py[i]
            if do_i == 0 or px_i <= 0 or r_g * do_i >= 0:
                continue
            s_i = 1 if do_i > 0 else -1
            m_orig = abs(do_i)
            m_lim = min(m_orig, rem_g // px_i, abs(r_g) // px_i)
            r_rem = m_orig % lot
            if r_rem == 0:
                m_take = (m_lim // lot) * lot
            elif m_lim >= r_rem:
                m_take = r_rem + ((m_lim - r_rem) // lot) * lot
            else:
                m_take = 0
            if m_take > 0:
                cand_d[i] += s_i * m_take
                r_g += s_i * m_take * px_i
                rem_g -= m_take * px_i
        cand_g = gross_base_o + (rem_gross_cap - rem_g)
        if (abs(r_g), cand_g) < (best_abs_r, best_gross) and _is_legal_candidate(cand_d):
            best_d = cand_d
            best_abs_r = abs(r_g)
            best_gross = cand_g

    # Final fallback to sequential Step 1 ONLY if gross was trimmed AND Step 2 missed `$0` net
    if gross_was_trimmed and best_abs_r > 0:
        d_s1_fb, r_s1_fb, _ = _run_step1_on_seq()
        g_s1_fb = sum(abs(q_live_py[i] + d_s1_fb[i]) * px_py[i] for i in range(n))
        if (abs(r_s1_fb), g_s1_fb) < (best_abs_r, best_gross):
            return d_s1_fb

    return best_d


def _reduce_post_lot_gross_to_cap_py(
    dq_py: list[int],
    *,
    q_live_py: list[int],
    px_py: list[int],
    frz_py: list[bool],
    ex_py: list[bool],
    dq_mand_py: list[int],
    cap_py: list[int],
    lot: int,
    gross_cap_femto: int,
    dollar_neutral: bool,
) -> list[int]:
    """Strictly `O(N)` post-lot gross reduction when `gross_after > gross_cap_femto` (`T05-P1-01`).

    Called after discretionary expansions have been trimmed. Preserves frozen and mandatory PIT
    legs. In `dollar_neutral` mode, first applies exact net-neutral paired reductions (same-step
    and bounded `16x16` distinct-step LCM pairs), then checks exact legal full unwind (`0` gross,
    `0` net) before any unilateral fallback.
    """
    n = len(dq_py)
    d = list(dq_py)
    gross_after = sum(abs(q_live_py[i] + d[i]) * px_py[i] for i in range(n))
    if gross_after <= gross_cap_femto:
        return d
    excess = gross_after - gross_cap_femto

    if not dollar_neutral:
        for i in range(n):
            if excess <= 0:
                break
            if frz_py[i] or ex_py[i]:
                continue
            q1 = q_live_py[i] + d[i]
            s_i = lot * px_py[i]
            if q1 == 0 or s_i <= 0:
                continue
            if q1 > 0:
                av = max(0, min(q1 // lot, (cap_py[i] + d[i]) // lot))
                k = min(av, (excess + s_i - 1) // s_i)
                if k > 0:
                    d[i] -= k * lot
                    excess -= k * s_i
            else:
                av = max(0, min((-q1) // lot, (cap_py[i] - d[i]) // lot))
                k = min(av, (excess + s_i - 1) // s_i)
                if k > 0:
                    d[i] += k * lot
                    excess -= k * s_i
        return d

    # Dollar-neutral exact net-preserving paired gross reductions (`O(N)`)!
    long_av = [0] * n
    short_av = [0] * n
    long_by_step: dict[int, list[int]] = {}
    short_by_step: dict[int, list[int]] = {}
    long_tot: dict[int, int] = {}
    short_tot: dict[int, int] = {}
    for i in range(n):
        if frz_py[i] or ex_py[i]:
            continue
        q1 = q_live_py[i] + d[i]
        s_i = lot * px_py[i]
        if q1 == 0 or s_i <= 0:
            continue
        if q1 > 0:
            av = max(0, min(q1 // lot, (cap_py[i] + d[i]) // lot))
            if av > 0:
                long_av[i] = av
                long_by_step.setdefault(s_i, []).append(i)
                long_tot[s_i] = long_tot.get(s_i, 0) + av
        else:
            av = max(0, min((-q1) // lot, (cap_py[i] - d[i]) // lot))
            if av > 0:
                short_av[i] = av
                short_by_step.setdefault(s_i, []).append(i)
                short_tot[s_i] = short_tot.get(s_i, 0) + av

    def _take_lots(idxs: list[int], av_arr: list[int], k_need: int, sgn_d: int) -> None:
        rem = k_need
        for idx in idxs:
            if rem <= 0:
                break
            t = min(av_arr[idx], rem)
            if t > 0:
                d[idx] += sgn_d * t * lot
                av_arr[idx] -= t
                rem -= t

    # Pass A (`O(N)`): same-step neutral pairs (`s_L == s_S`, cuts gross by `2*k*s`, `delta_net=0`)
    for s_val, tot_l in list(long_tot.items()):
        if excess <= 0:
            break
        tot_s = short_tot.get(s_val, 0)
        pair_cap = min(tot_l, tot_s)
        if pair_cap <= 0:
            continue
        k = min(pair_cap, (excess + 2 * s_val - 1) // (2 * s_val))
        if k > 0:
            _take_lots(long_by_step[s_val], long_av, k, -1)
            _take_lots(short_by_step[s_val], short_av, k, 1)
            long_tot[s_val] -= k
            short_tot[s_val] -= k
            excess -= 2 * k * s_val

    if excess <= 0:
        return d

    # Pass B (`O(1)` bounded `<= 16 x 16`): distinct-step LCM neutral pairs (`delta_net == 0`)
    l_keys = [k for k, v in long_tot.items() if v > 0][:16]
    s_keys = [k for k, v in short_tot.items() if v > 0][:16]
    for s_l in l_keys:
        if excess <= 0 or long_tot.get(s_l, 0) <= 0:
            continue
        for s_s in s_keys:
            if excess <= 0 or long_tot.get(s_l, 0) <= 0:
                break
            if short_tot.get(s_s, 0) <= 0:
                continue
            g = math.gcd(s_l, s_s)
            u_l = s_s // g
            u_s = s_l // g
            unit_gross = 2 * u_l * s_l
            max_units = min(long_tot[s_l] // u_l, short_tot[s_s] // u_s)
            if max_units <= 0 or unit_gross <= 0:
                continue
            m_take = min(max_units, (excess + unit_gross - 1) // unit_gross)
            if m_take > 0:
                _take_lots(long_by_step[s_l], long_av, m_take * u_l, -1)
                _take_lots(short_by_step[s_s], short_av, m_take * u_s, 1)
                long_tot[s_l] -= m_take * u_l
                short_tot[s_s] -= m_take * u_s
                excess -= m_take * unit_gross

    if excess <= 0:
        return d

    # Pass C (`O(N)`): exact legal full unwind (`0` gross, `0` net) when no frozen inventory exists
    if not any(frz_py[i] and q_live_py[i] != 0 for i in range(n)):
        can_unwind = True
        d_zero = [0] * n
        for i in range(n):
            if frz_py[i] or q_live_py[i] == 0:
                continue
            if ex_py[i]:
                if q_live_py[i] + dq_mand_py[i] != 0:
                    can_unwind = False
                    break
                d_zero[i] = dq_mand_py[i]
            else:
                if abs(q_live_py[i]) > cap_py[i] or (abs(q_live_py[i]) % lot != 0):
                    can_unwind = False
                    break
                d_zero[i] = -q_live_py[i]
        if can_unwind:
            return d_zero

    return d


def _repair_dn_derisk_lot_residual(
    dq: np.ndarray,
    *,
    qty_live: np.ndarray,
    px_i64: np.ndarray,
    frozen: np.ndarray,
    exited: np.ndarray,
    dq_mand: np.ndarray,
    cap_micro: np.ndarray,
    lot: int,
    strict_derisk: bool = True,
) -> tuple[np.ndarray, bool, int]:
    """Strictly `O(N)` lot dollar-neutral repair preserving mandatory PIT exits (`T04-P1-01`).

    Uses ZERO `sorted()` calls, solves exact 1-/2-asset, grouped linear Diophantine (same-side
    and opposite-side reducing pairs), bounded `K<=16` exact meet-in-the-middle, full-unwind
    exact zero, and linear greedy fallback, re-applies unconditional POV/reducing/int64 bounds
    in Python ints, and returns `(repaired_dq, r_final == 0, r_final)`.
    """
    n = int(dq.shape[0])
    q0 = [int(v) for v in qty_live.tolist()]
    d_init = [int(v) for v in dq.tolist()]
    d_mand = [int(v) for v in dq_mand.tolist()]
    px = [int(v) for v in px_i64.tolist()]
    cap = [int(v) for v in cap_micro.tolist()]
    frz = [bool(v) for v in frozen.tolist()]
    ex = [bool(v) for v in exited.tolist()]
    i64_min = -(1 << 63)
    for i in range(n):
        if frz[i]:
            d_init[i] = 0
        elif ex[i]:
            d_init[i] = d_mand[i]
    r_init = sum(q0[i] * px[i] for i in range(n))
    has_mand = any(ex[i] and d_mand[i] != 0 for i in range(n))

    def _apply_grouped(
        d_vec: list[int],
        idxs: list[int],
        av_vec: list[int],
        k_need: int,
        delta_sign: int,
    ) -> None:
        rem = k_need
        for idx in idxs:
            if rem <= 0:
                break
            take = min(av_vec[idx], rem)
            if take > 0:
                d_vec[idx] += delta_sign * take * lot
                av_vec[idx] -= take
                rem -= take

    def _solve_linear(d_start: list[int], *, allow_undo: bool = False) -> tuple[list[int], int]:
        d = list(d_start)
        r = sum((q0[i] + d[i]) * px[i] for i in range(n))
        if r == 0:
            return d, 0
        sgn = 1 if r > 0 else -1
        target = abs(r)
        avail = [0] * n
        opp_avail = [0] * n
        steps = [lot * px[i] for i in range(n)]
        for i in range(n):
            if frz[i] or ex[i] or steps[i] <= 0:
                continue
            if strict_derisk:
                if sgn > 0:
                    if q0[i] > 0:
                        avail[i] = max(0, min((q0[i] + d[i]) // lot, (cap[i] + d[i]) // lot))
                    elif q0[i] < 0:
                        opp_avail[i] = max(0, min((-q0[i] - d[i]) // lot, (cap[i] - d[i]) // lot))
                        if allow_undo and d[i] > 0:
                            avail[i] = d[i] // lot
                else:
                    if q0[i] < 0:
                        avail[i] = max(0, min((-q0[i] - d[i]) // lot, (cap[i] - d[i]) // lot))
                    elif q0[i] > 0:
                        opp_avail[i] = max(0, min((q0[i] + d[i]) // lot, (cap[i] + d[i]) // lot))
                        if allow_undo and d[i] < 0:
                            avail[i] = (-d[i]) // lot
            else:
                # For general arms (`a_0_mand`, `a_05_half`, `a_1_gp`), trim post-lot `q1 = q0 + d`
                # strictly toward `0` (reducing gross so post-lot `gross_cap_femto` is preserved!).
                q1 = q0[i] + d[i]
                if sgn > 0:
                    if q1 > 0:
                        avail[i] = max(0, min(q1 // lot, (cap[i] + d[i]) // lot))
                    elif q1 < 0:
                        opp_avail[i] = max(0, min((-q1) // lot, (cap[i] - d[i]) // lot))
                else:
                    if q1 < 0:
                        avail[i] = max(0, min((-q1) // lot, (cap[i] - d[i]) // lot))
                    elif q1 > 0:
                        opp_avail[i] = max(0, min(q1 // lot, (cap[i] + d[i]) // lot))

        # Pass 1 (`O(N)`): exact single-asset multiple, 2-asset sum, or opposing-side 1-lot diff!
        seen: dict[int, int] = {}
        opp_seen: dict[int, int] = {}
        by_step: dict[int, list[int]] = {}
        step_cap: dict[int, int] = {}
        opp_by_step: dict[int, list[int]] = {}
        opp_step_cap: dict[int, int] = {}
        for i in range(n):
            s_i = steps[i]
            if s_i <= 0:
                continue
            if opp_avail[i] > 0:
                if s_i not in opp_seen:
                    opp_seen[s_i] = i
                opp_by_step.setdefault(s_i, []).append(i)
                opp_step_cap[s_i] = opp_step_cap.get(s_i, 0) + opp_avail[i]
            av = avail[i]
            if av <= 0:
                continue
            by_step.setdefault(s_i, []).append(i)
            step_cap[s_i] = step_cap.get(s_i, 0) + av
            if target % s_i == 0 and (target // s_i) <= av:
                d[i] -= sgn * (target // s_i) * lot
                return d, 0
            if s_i < target:
                comp = target - s_i
                if comp == s_i and av >= 2:
                    d[i] -= sgn * 2 * lot
                    return d, 0
                j = seen.get(comp)
                if j is not None:
                    d[j] -= sgn * lot
                    d[i] -= sgn * lot
                    return d, 0
                if s_i not in seen:
                    seen[s_i] = i

        # Check exact grouped single-step multiple (`k * s_a == target`) & opposing 1-lot diff!
        for s_a, tot_a in step_cap.items():
            if target % s_a == 0 and (target // s_a) <= tot_a:
                _apply_grouped(d, by_step[s_a], avail, target // s_a, -sgn)
                return d, 0
            if s_a > target:
                j_opp = opp_seen.get(s_a - target)
                if j_opp is not None:
                    i_heavy = by_step[s_a][0]
                    d[i_heavy] -= sgn * lot
                    d[j_opp] += sgn * lot
                    return d, 0

        # Pass 1b (`O(1)` bounded over `<= 32` distinct step sizes): exact 2-step Diophantine
        # `k_a * s_a + k_b * s_b == target` (solves repeated books at `N = 15,000` in `< 1 ms`!)
        step_keys = list(step_cap.keys())[:32]
        for idx_a in range(len(step_keys)):
            s_a = step_keys[idx_a]
            cap_a = step_cap[s_a]
            for idx_b in range(idx_a + 1, len(step_keys)):
                s_b = step_keys[idx_b]
                cap_b = step_cap[s_b]
                g = math.gcd(s_a, s_b)
                if target % g != 0:
                    continue
                a1, b1, t1 = s_a // g, s_b // g, target // g
                ka_min = 0 if b1 == 1 else (t1 * pow(a1, -1, b1)) % b1
                ka_max = min(cap_a, t1 // a1)
                if ka_max < ka_min:
                    continue
                rem_rhs = t1 - b1 * cap_b
                if rem_rhs <= 0:
                    t_lo = 0
                else:
                    ka_lo = (rem_rhs + a1 - 1) // a1
                    t_lo = 0 if ka_lo <= ka_min else ((ka_lo - ka_min) + b1 - 1) // b1
                t_hi = (ka_max - ka_min) // b1
                if t_lo <= t_hi:
                    k_a = ka_min + t_lo * b1
                    k_b = (t1 - a1 * k_a) // b1
                    if 0 <= k_a <= cap_a and 0 <= k_b <= cap_b and k_a * s_a + k_b * s_b == target:
                        _apply_grouped(d, by_step[s_a], avail, k_a, -sgn)
                        _apply_grouped(d, by_step[s_b], avail, k_b, -sgn)
                        return d, 0

        # Pass 1c (`O(1)` bounded over `<= 16 x 16` distinct heavy/light steps): opposite-side
        # exact Diophantine `k_a * s_a - k_b * s_b == target` (fixes non-zero drift books!)
        opp_keys = list(opp_step_cap.keys())[:16]
        for s_a in step_keys[:16]:
            cap_a = step_cap[s_a]
            for s_b in opp_keys:
                cap_b = opp_step_cap[s_b]
                g = math.gcd(s_a, s_b)
                if target % g != 0:
                    continue
                a1, b1, t1 = s_a // g, s_b // g, target // g
                ka_min = 0 if b1 == 1 else (t1 * pow(a1, -1, b1)) % b1
                ka_lo = max(1, (t1 + b1 + a1 - 1) // a1)
                ka_hi = min(cap_a, (t1 + b1 * cap_b) // a1)
                if ka_hi < ka_min or ka_hi < ka_lo:
                    continue
                t_lo = 0 if ka_lo <= ka_min else ((ka_lo - ka_min) + b1 - 1) // b1
                t_hi = (ka_hi - ka_min) // b1
                if t_lo <= t_hi:
                    k_a = ka_min + t_lo * b1
                    k_b = (a1 * k_a - t1) // b1
                    if 1 <= k_a <= cap_a and 1 <= k_b <= cap_b and k_a * s_a - k_b * s_b == target:
                        _apply_grouped(d, by_step[s_a], avail, k_a, -sgn)
                        _apply_grouped(d, opp_by_step[s_b], opp_avail, k_b, sgn)
                        return d, 0

        # Pass 2 (`O(N)` scan + `O(1)` exact meet-in-the-middle when `<= 16` fitting lots, 0 sort!)
        fit_items: list[tuple[int, int]] = []
        too_many = False
        for i in range(n):
            av = avail[i]
            s_i = steps[i]
            if av <= 0 or s_i <= 0 or s_i > target:
                continue
            k_cap = min(av, target // s_i)
            if len(fit_items) + k_cap > 16:
                too_many = True
                break
            for _ in range(k_cap):
                fit_items.append((s_i, i))

        if not too_many and fit_items:
            mid = len(fit_items) // 2
            left_it = fit_items[:mid]
            right_it = fit_items[mid:]
            left_map: dict[int, int] = {0: 0}
            for bit, (s_v, _) in enumerate(left_it):
                bmask = 1 << bit
                for sm, mk in list(left_map.items()):
                    ns = sm + s_v
                    if ns <= target and ns not in left_map:
                        left_map[ns] = mk | bmask
            right_map: dict[int, int] = {0: 0}
            for bit, (s_v, _) in enumerate(right_it):
                bmask = 1 << bit
                for sm, mk in list(right_map.items()):
                    ns = sm + s_v
                    if ns <= target and ns not in right_map:
                        right_map[ns] = mk | bmask
            for r_sum, r_mk in right_map.items():
                l_mk = left_map.get(target - r_sum)
                if l_mk is not None:
                    for bit, (_, a_idx) in enumerate(left_it):
                        if l_mk & (1 << bit):
                            d[a_idx] -= sgn * lot
                    for bit, (_, a_idx) in enumerate(right_it):
                        if r_mk & (1 << bit):
                            d[a_idx] -= sgn * lot
                    return d, 0

        # Pass 3 (Strictly `O(N)` linear greedy + single-lot polish; ZERO sorting!)
        for i in range(n):
            av = avail[i]
            s_i = steps[i]
            if av > 0 and s_i > 0 and s_i <= abs(r):
                k = min(av, abs(r) // s_i)
                d[i] -= sgn * k * lot
                avail[i] -= k
                r -= sgn * k * s_i
                if r == 0:
                    return d, 0
        best_i = -1
        best_abs = abs(r)
        for i in range(n):
            if avail[i] > 0 and steps[i] > 0:
                cand_abs = abs(r - sgn * steps[i])
                if cand_abs < best_abs:
                    best_abs = cand_abs
                    best_i = i
        if best_i >= 0:
            d[best_i] -= sgn * lot
            r -= sgn * steps[best_i]
        return d, r

    d_best, r_best = _solve_linear(d_init, allow_undo=False)
    if r_best != 0 and any((not ex[i]) and d_init[i] != 0 for i in range(n)):
        if strict_derisk:
            d_u, r_u = _solve_linear(d_init, allow_undo=True)
            if abs(r_u) < abs(r_best):
                d_best, r_best = d_u, r_u
        if r_best != 0:
            d_m, r_m = _solve_linear(d_mand, allow_undo=False)
            if abs(r_m) < abs(r_best):
                d_best, r_best = d_m, r_m

    # Exact full-unwind check (`O(N)`): if all live positions can legally close to `0` (`r == 0`),
    # prefer exact neutrality (e.g. `[1,1,-1,-1]` `[100,90,120,70]` -> `[-1,-1,+1,+1]`)!
    if r_best != 0 and not any(frz[i] and q0[i] != 0 for i in range(n)):
        can_unwind = True
        d_zero = [0] * n
        for i in range(n):
            if frz[i] or q0[i] == 0:
                continue
            if ex[i]:
                if q0[i] + d_mand[i] != 0:
                    can_unwind = False
                    break
                d_zero[i] = d_mand[i]
            else:
                if abs(q0[i]) > cap[i] or (abs(q0[i]) % lot != 0):
                    can_unwind = False
                    break
                d_zero[i] = -q0[i]
        if can_unwind:
            d_best = d_zero
            r_best = 0

    if not has_mand and abs(r_best) > abs(r_init):
        d_best = [0] * n

    # Final unconditional Python-int safety re-cap & exact signed-int postcondition (`T04-P1-01`)
    for i in range(n):
        if frz[i]:
            d_best[i] = 0
        elif ex[i]:
            d_best[i] = d_mand[i]
        elif strict_derisk:
            q_i = q0[i]
            if q_i == 0:
                d_best[i] = 0
            elif q_i > 0:
                d_best[i] = max(-q_i, min(0, d_best[i]))
            else:
                d_best[i] = max(0, min(-q_i, d_best[i]))
        d_best[i] = max(-cap[i], min(cap[i], d_best[i]))
        if not (i64_min <= d_best[i] <= OW2_MAX_I64) or not (
            i64_min <= q0[i] + d_best[i] <= OW2_MAX_I64
        ):
            raise OverflowError(f"DERISK_REPAIR_INT64_OVERFLOW at asset={i}")

    r_final = sum((q0[i] + d_best[i]) * px[i] for i in range(n))
    return np.asarray(d_best, dtype=np.int64), bool(r_final == 0), int(r_final)


def build_a1_plus_action_proposals(
    *,
    decision_view: DecisionViewV15,
    alpha_t: np.ndarray,
    sigma_t: np.ndarray,
    epistemic_t: np.ndarray,
    fp_up_t: np.ndarray,
    fp_down_t: np.ndarray,
    spec: Wave4ActionSpecV15,
) -> A1PlusProposalsV15:
    """Build exact `4`-action `A1+` proposals & `6` causal features (`Lock 5.2/5.4`, `P0-11`)."""
    a_v = validate_strict_fp32_fp64_array(alpha_t, name="alpha_t", ndim=1)
    s_v = validate_strict_fp32_fp64_array(sigma_t, name="sigma_t", ndim=1)
    ep_v = validate_strict_fp32_fp64_array(epistemic_t, name="epistemic_t", ndim=1)
    fu_v = validate_strict_fp32_fp64_array(fp_up_t, name="fp_up_t", ndim=1)
    fd_v = validate_strict_fp32_fp64_array(fp_down_t, name="fp_down_t", ndim=1)
    n = int(a_v.shape[0])
    if not (
        s_v.shape[0]
        == ep_v.shape[0]
        == fu_v.shape[0]
        == fd_v.shape[0]
        == decision_view.asset_ids.shape[0]
    ):
        raise ValueError("A1_PLUS_INPUT_LENGTH_MISMATCH")

    nav_femto = int(decision_view.live_nav_femto)
    nav_usd = float(nav_femto) / float(FEMTO_SCALE)
    px_i64 = decision_view.prev_close_px_i64
    px_usd = px_i64.astype(np.float64) / float(PRICE_TICK_SCALE)
    qty_live = decision_view.live_qty_micro
    w_live = (qty_live.astype(np.float64) / float(QTY_MICRO_SCALE)) * px_usd / max(nav_usd, 1e-9)

    frozen = ~np.asarray(decision_view.asof_tradable, dtype=bool)
    exited = (~np.asarray(decision_view.active_pit_mask, dtype=bool)) & (~frozen)
    base_lo = (
        np.zeros((n,), dtype=np.float64)
        if spec.portfolio_mode == "long_only"
        else np.full((n,), -float(spec.max_abs_weight))
    )
    base_hi = np.full((n,), float(spec.max_abs_weight), dtype=np.float64)
    # Exact integer causal ADV participation cap `L * floor(p * ADV_micro / L)` (`T5-R2-P0-04`)
    max_part_micro = compute_exact_pov_cap_micro(
        decision_view.adv_micro_causal,
        max_adv_participation=float(spec.max_adv_participation),
        lot_size_micro=int(spec.lot_size_micro),
    )
    max_dw_share = (
        (max_part_micro.astype(np.float64) / float(QTY_MICRO_SCALE)) * px_usd / max(nav_usd, 1e-9)
    )
    max_dw = np.minimum(
        float(spec.max_adv_participation) * (decision_view.adv_usd_causal / max(nav_usd, 1e-9)),
        max_dw_share,
    )
    w_exit_tgt = np.where(
        w_live > 0.0,
        np.maximum(0.0, w_live - max_dw),
        np.where(w_live < 0.0, np.minimum(0.0, w_live + max_dw), 0.0),
    )

    # 1) `a_0_mand` (`w_M`): compulsory legal adjustments ONLY (pinned PIT exits within POV + cap)
    w_m_raw = np.where(exited, w_exit_tgt, w_live)
    lo_m = np.maximum(base_lo, w_live - max_dw)
    hi_m = np.minimum(base_hi, w_live + max_dw)
    lo_m = np.where(exited, w_exit_tgt, lo_m)
    hi_m = np.where(exited, w_exit_tgt, hi_m)
    bad_m = lo_m > hi_m
    lo_m = np.where(bad_m, w_live, lo_m)
    hi_m = np.where(bad_m, w_live, hi_m)
    lo_m = np.where(frozen, w_live, lo_m)
    hi_m = np.where(frozen, w_live, hi_m)
    w_mand = project_weights_legal_exact(
        w_m_raw,
        w_live=w_live,
        frozen_mask=frozen,
        lo_bound=lo_m,
        hi_bound=hi_m,
        gross_cap=float(spec.gross_leverage_cap),
        portfolio_mode=spec.portfolio_mode,
    )

    # 2) `a_1_gp` (`w_G`): repaired OW2 GP proposal
    gp_res = solve_ow2_repaired_gp_step(
        alpha=a_v, sigma=s_v, decision_view=decision_view, spec=spec
    )
    w_gp = gp_res.weights.copy()

    # 3) `a_05_half`: convex midpoint `0.5 * (w_M + w_G)`
    w_half = 0.5 * (w_mand + w_gp)

    # 4) `a_R_derisk`: pin executable PIT exits first & derive reduction bounds strictly from
    #    `w_live` (`w_live == 0 => w_R == 0`, NEVER opens new positions or flips signs, `P0-05`!)
    w_r_raw = np.where(frozen, w_live, np.where(exited, w_exit_tgt, 0.5 * w_live))
    is_zero_live = qty_live == 0
    lo_r = np.where(
        is_zero_live,
        0.0,
        np.where(
            w_live > 0.0,
            np.maximum(0.0, w_live - max_dw),
            np.maximum(w_live, base_lo),
        ),
    )
    hi_r = np.where(
        is_zero_live,
        0.0,
        np.where(
            w_live > 0.0,
            np.minimum(w_live, base_hi),
            np.minimum(0.0, w_live + max_dw),
        ),
    )
    lo_r = np.where(exited, w_exit_tgt, lo_r)
    hi_r = np.where(exited, w_exit_tgt, hi_r)
    bad_r = lo_r > hi_r
    if bool(np.any(bad_r)):
        lo_r = np.where(bad_r, w_exit_tgt, lo_r)
        hi_r = np.where(bad_r, w_exit_tgt, hi_r)
    lo_r = np.where(frozen, w_live, lo_r)
    hi_r = np.where(frozen, w_live, hi_r)
    w_derisk = project_weights_legal_exact(
        w_r_raw,
        w_live=w_live,
        frozen_mask=frozen,
        lo_bound=lo_r,
        hi_bound=hi_r,
        gross_cap=float(spec.gross_leverage_cap),
        portfolio_mode=spec.portfolio_mode,
    )
    w_derisk = np.where(is_zero_live, 0.0, w_derisk)

    weights_by_action: dict[ActionName, np.ndarray] = {
        "a_0_mand": w_mand,
        "a_05_half": w_half,
        "a_1_gp": w_gp,
        "a_R_derisk": w_derisk,
    }
    # Derive exact mandatory PIT quantities ONCE in Python ints (`A-T03-P0-02` + `A-T03-P1-02`)!
    lot_i = int(spec.lot_size_micro)
    i64_min = -(1 << 63)
    q_live_py = [int(v) for v in qty_live.tolist()]
    cap_py = [int(v) for v in max_part_micro.tolist()]
    frz_py = [bool(v) for v in frozen.tolist()]
    ex_py = [bool(v) for v in exited.tolist()]
    dq_mand_py = [0] * n
    for i in range(n):
        if ex_py[i] and not frz_py[i]:
            q_i = q_live_py[i]
            abs_q = abs(q_i)
            cap_i = cap_py[i]
            mag = abs_q if abs_q <= cap_i else (cap_i // lot_i) * lot_i
            dq_mand_py[i] = -mag if q_i > 0 else (mag if q_i < 0 else 0)
    dq_mand_exact = np.asarray(dq_mand_py, dtype=np.int64)

    # Exact rational contractual gross ceiling in femto-dollars (`T04-P0-01`)!
    gross_cap_frac = Fraction(Decimal(str(float(spec.gross_leverage_cap))))
    gross_cap_femto = (nav_femto * gross_cap_frac.numerator) // gross_cap_frac.denominator
    px_py = [int(v) for v in px_i64.tolist()]

    qty_by_action: dict[ActionName, np.ndarray] = {}
    feasible_by_action: dict[ActionName, bool] = {}
    net_residual_by_action: dict[ActionName, int] = {}
    gross_after_by_action: dict[ActionName, int] = {}
    for aname, w_tgt in weights_by_action.items():
        tgt_q_f = (w_tgt * float(nav_femto)) / px_i64.astype(np.float64)
        raw_dq = tgt_q_f - qty_live.astype(np.float64)
        dq_py = [int(v) for v in trunc_qty_to_lot_i64(raw_dq, lot_i).tolist()]
        for i in range(n):
            if frz_py[i]:
                dq_py[i] = 0
                continue
            q_i = q_live_py[i]
            if ex_py[i]:
                # Pin exact integer mandatory PIT exit across ALL 4 actions (`A-T03-P1-02`)!
                dq_py[i] = dq_mand_py[i]
            elif aname == "a_R_derisk":
                # Never open new positions or flip signs (`T5-R2-P0-05`, Python-int safe `P0-02`)!
                if q_i == 0:
                    dq_py[i] = 0
                elif q_i > 0:
                    dq_py[i] = max(-q_i, min(0, dq_py[i]))
                else:
                    dq_py[i] = max(0, min(-q_i, dq_py[i]))
            if spec.portfolio_mode == "long_only" and (q_i + dq_py[i]) < 0:
                dq_py[i] = -q_i
            dq_py[i] = max(-cap_py[i], min(cap_py[i], dq_py[i]))
            if not (i64_min <= dq_py[i] <= OW2_MAX_I64) or not (
                i64_min <= q_i + dq_py[i] <= OW2_MAX_I64
            ):
                raise OverflowError(f"PROPOSAL_QTY_INT64_OVERFLOW ({aname}) at asset={i}")
        # Enforce exact post-lot integer gross cap trimming discretionary expansions (`T04-P0-01`)
        # and reducing over-cap neutral/long books (`T05-P1-01`: e.g. `[100,-100] @ $501`)!
        dq_py = _enforce_post_lot_gross_cap_py(
            dq_py,
            q_live_py=q_live_py,
            px_py=px_py,
            frz_py=frz_py,
            ex_py=ex_py,
            lot=lot_i,
            gross_cap_femto=gross_cap_femto,
        )
        dq_py = _reduce_post_lot_gross_to_cap_py(
            dq_py,
            q_live_py=q_live_py,
            px_py=px_py,
            frz_py=frz_py,
            ex_py=ex_py,
            dq_mand_py=dq_mand_py,
            cap_py=cap_py,
            lot=lot_i,
            gross_cap_femto=gross_cap_femto,
            dollar_neutral=(spec.portfolio_mode == "dollar_neutral"),
        )
        dq_arr = np.asarray(dq_py, dtype=np.int64)
        # Post-lot executable dollar-neutrality repair across ALL 4 arms (`T04-P1-01`)!
        if spec.portfolio_mode == "dollar_neutral":
            dq_arr, _, _ = _repair_dn_derisk_lot_residual(
                dq_arr,
                qty_live=qty_live,
                px_i64=px_i64,
                frozen=frozen,
                exited=exited,
                dq_mand=dq_mand_exact,
                cap_micro=max_part_micro,
                lot=lot_i,
                strict_derisk=(aname == "a_R_derisk"),
            )
            dq_py = [int(v) for v in dq_arr.tolist()]
        qty_by_action[aname] = dq_arr
        net_res_i = sum((q_live_py[i] + dq_py[i]) * px_py[i] for i in range(n))
        gross_after_i = sum(abs(q_live_py[i] + dq_py[i]) * px_py[i] for i in range(n))
        gross_ok_i = gross_after_i <= gross_cap_femto
        net_ok_i = (net_res_i == 0) if spec.portfolio_mode == "dollar_neutral" else True
        long_only_ok_i = (
            all((q_live_py[i] + dq_py[i]) >= 0 for i in range(n))
            if spec.portfolio_mode == "long_only"
            else True
        )
        net_residual_by_action[aname] = int(net_res_i)
        gross_after_by_action[aname] = int(gross_after_i)
        feasible_by_action[aname] = bool(gross_ok_i and net_ok_i and long_only_ok_i)
    # Repair shared GP baseline before OFF/ON return if `a_1_gp` remained infeasible while
    # any certified alternative arm is feasible (`T05-P1-01`, `A-T07-P1-01`: preserves `0-ULP`
    # OFF parity AND executable safety!)
    if not feasible_by_action["a_1_gp"]:
        safe_arm: ActionName | None = next(
            (k for k in ("a_R_derisk", "a_0_mand", "a_05_half") if feasible_by_action[k]),
            None,
        )
        if safe_arm is not None:
            qty_by_action["a_1_gp"] = qty_by_action[safe_arm].copy()
            net_residual_by_action["a_1_gp"] = net_residual_by_action[safe_arm]
            gross_after_by_action["a_1_gp"] = gross_after_by_action[safe_arm]
            feasible_by_action["a_1_gp"] = True
    feasible_actions = tuple(a for a in ACTION_NAMES_A1_PLUS if feasible_by_action[a])
    dn_derisk_feasible = bool(feasible_by_action["a_R_derisk"])
    dn_derisk_net_residual_femto = int(net_residual_by_action["a_R_derisk"])

    # Exact 6 Clean Causal Critic Features (`Lock 5.4`)
    gp_edge = max(float(gp_res.net_edge_improvement), 0.0)
    if spec.ow_impact_mode == 2:
        ow2_e_nav = compute_ow2_transient_energy_usd(decision_view.ow_trans_q32) / max(
            nav_usd, 1e-9
        )
    else:
        ow2_e_nav = float(np.sum((gp_res.ow2_pretrade_overhang**2) * np.abs(w_live)))

    active_tr = qty_by_action["a_1_gp"] != qty_by_action["a_0_mand"]
    mean_ep = (
        float(np.mean(ep_v[active_tr]))
        if bool(np.any(active_tr))
        else (float(np.mean(ep_v)) if ep_v.size > 0 else 0.0)
    )
    # Smooth unsaturating epistemic-to-edge feature (cures `R:1238` hard cap at 50!)
    ep_to_edge_smooth = math.log1p(max(mean_ep, 0.0) / max(gp_edge, 1e-6))

    # Executable L1 distance between `q_GP` and `q_mand` in NAV fraction
    exec_diff_notional_femto = np.sum(
        np.abs(qty_by_action["a_1_gp"] - qty_by_action["a_0_mand"]).astype(np.float64)
        * px_i64.astype(np.float64)
    )
    exec_l1_dist = float(exec_diff_notional_femto) / float(max(nav_femto, 1))

    # Prudential drawdown & solvency stress
    live_dd = max(
        0.0,
        float(max(decision_view.peak_nav_femto, nav_femto) - nav_femto)
        / float(max(decision_view.peak_nav_femto, 1)),
    )
    solvency_stress = max(0.0, 1.0 - min(max(float(decision_view.margin_headroom), 0.0), 1.0))
    prudential_dd_solvency = max(live_dd, solvency_stress)

    # Signed exposure-weighted adverse First-Passage probability (cures `R:1247` dropped shorts!)
    w_ref = w_gp if float(np.sum(np.abs(w_gp))) > 1e-12 else w_live
    abs_w = np.abs(w_ref)
    gross_ref = float(np.sum(abs_w))
    if gross_ref > 1e-12:
        adv_fp_i = np.where(w_ref > 0.0, fd_v, np.where(w_ref < 0.0, fu_v, 0.0))
        signed_adverse_fp = float(np.sum(abs_w * adv_fp_i) / gross_ref)
    else:
        signed_adverse_fp = 0.0

    feats = np.asarray(
        [
            gp_edge,
            ow2_e_nav,
            ep_to_edge_smooth,
            exec_l1_dist,
            prudential_dd_solvency,
            signed_adverse_fp,
        ],
        dtype=np.float64,
    )
    if not bool(np.all(np.isfinite(feats))):
        raise ValueError(f"NON_FINITE_CRITIC_FEATURES: {feats!r}")

    return A1PlusProposalsV15(
        qty_by_action=qty_by_action,
        weights_by_action=weights_by_action,
        critic_features_6d=feats,
        gp_step=gp_res,
        recipe_sha256=spec.recipe_sha256(),
        dn_derisk_feasible=dn_derisk_feasible,
        dn_derisk_net_residual_femto=dn_derisk_net_residual_femto,
        feasible_by_action=feasible_by_action,
        feasible_actions=feasible_actions,
        net_residual_femto_by_action=net_residual_by_action,
        gross_after_femto_by_action=gross_after_by_action,
        gross_cap_femto=int(gross_cap_femto),
    )


# ---------------------------------------------------------------------------
# 5. Unbiased `K=5` Differential Target, Purged OOF Folds, & `21`-Param Ridge LCB
# ---------------------------------------------------------------------------


def compute_unbiased_differential_continuation_target(
    *,
    nav_end_action_usd: float,
    nav_end_gp_usd: float,
    jt_end_action_q32: np.ndarray,
    jt_end_gp_q32: np.ndarray,
    weights_end_action: np.ndarray,
    weights_end_gp: np.ndarray,
    edge_half_spread_end: np.ndarray,
    impact_quad_end: np.ndarray,
    branch_loss_action: float,
    branch_loss_gp: float,
    zeta_gp_es05: float,
    halted_mask_end: np.ndarray,
    lambda_es: float = 0.25,
    es_alpha: float = 0.05,
    halted_haircut: float = 0.05,
    gp_distance_reg_coeff: float = 0.0,
) -> float:
    """Lock `5.3` antisymmetric unbiased continuing-book differential utility (`T5-R2-P0-10`).

    Guarantees:
      1. Exact antisymmetry `U(a, g) == -U(g, a)` when `gp_distance_reg_coeff == 0.0`, and
         identically `0.0` at `a == g` (`0-ULP`).
      2. Exact `OW2` root-dollar stored energy `E_OW2_USD = 0.5 * sum((j_T / 2^32)^2)` (Lock 1).
      3. Zero artificial unwind toll on continuing holdings (`gp_distance_reg_coeff` defaults to
         `0.0`; optional explicit regularization if non-zero).
      4. Never drops halted states (`P08`); applies signed differential halted-weight haircut.
    """
    for sname, sval in (
        ("nav_end_action_usd", nav_end_action_usd),
        ("nav_end_gp_usd", nav_end_gp_usd),
        ("branch_loss_action", branch_loss_action),
        ("branch_loss_gp", branch_loss_gp),
        ("zeta_gp_es05", zeta_gp_es05),
        ("lambda_es", lambda_es),
        ("es_alpha", es_alpha),
        ("halted_haircut", halted_haircut),
        ("gp_distance_reg_coeff", gp_distance_reg_coeff),
    ):
        _require_strict_real_scalar(sval, name=sname)  # finite strict FP32/FP64 (`T6-A-P1-01`)
    if nav_end_action_usd <= 0.0 or nav_end_gp_usd <= 0.0:
        raise ValueError("TERMINAL_NAV_MUST_BE_POSITIVE")
    if float(gp_distance_reg_coeff) < 0.0 or not math.isfinite(float(gp_distance_reg_coeff)):
        raise ValueError(f"INVALID_GP_DISTANCE_REG_COEFF: {gp_distance_reg_coeff}")
    if float(lambda_es) < 0.0 or not math.isfinite(float(lambda_es)):
        raise ValueError(f"INVALID_LAMBDA_ES: {lambda_es}")
    if not (0.0 < float(es_alpha) <= 1.0) or not math.isfinite(float(es_alpha)):
        raise ValueError(f"INVALID_ES_ALPHA: {es_alpha}")
    if float(halted_haircut) < 0.0 or not math.isfinite(float(halted_haircut)):
        raise ValueError(f"INVALID_HALTED_HAIRCUT: {halted_haircut}")
    jt_a = validate_strict_int_array(jt_end_action_q32, name="jt_end_action_q32", ndim=1)
    jt_g = validate_strict_int_array(jt_end_gp_q32, name="jt_end_gp_q32", ndim=1)
    e_a = compute_ow2_transient_energy_usd(jt_a)
    e_g = compute_ow2_transient_energy_usd(jt_g)
    eff_nav_a = max(float(nav_end_action_usd) - e_a, 1e-9)
    eff_nav_g = max(float(nav_end_gp_usd) - e_g, 1e-9)
    log_wealth_diff = math.log(eff_nav_a) - math.log(eff_nav_g)

    wa = validate_strict_fp32_fp64_array(weights_end_action, name="weights_end_action", ndim=1)
    wg = validate_strict_fp32_fp64_array(weights_end_gp, name="weights_end_gp", ndim=1)
    spr = validate_strict_fp32_fp64_array(edge_half_spread_end, name="edge_half_spread_end", ndim=1)
    imp = validate_strict_fp32_fp64_array(impact_quad_end, name="impact_quad_end", ndim=1)
    hl = validate_strict_bool_array(halted_mask_end, name="halted_mask_end", ndim=1)
    if not (jt_a.shape == jt_g.shape == wa.shape == wg.shape == spr.shape == imp.shape == hl.shape):
        raise ValueError("DIFFERENTIAL_CONTINUATION_SHAPE_MISMATCH")

    # Optional explicit GP-distance regularization (`0.0` by default to preserve antisymmetry!)
    reg_pen = 0.0
    if float(gp_distance_reg_coeff) > 0.0:
        abs_dw = np.abs(wa - wg)
        reg_pen = float(gp_distance_reg_coeff) * float(np.sum((spr + 0.5 * imp * abs_dw) * abs_dw))

    # Rockafellar–Uryasev paired tail-cost advantage at common threshold `zeta_gp_es05` (`§3.11`)
    tail_a = max(float(branch_loss_action) - float(zeta_gp_es05), 0.0)
    tail_g = max(float(branch_loss_gp) - float(zeta_gp_es05), 0.0)
    tail_pen = (float(lambda_es) / float(es_alpha)) * (tail_a - tail_g)

    # Signed antisymmetric halted/stale terminal inventory differential penalty (`P08`, `P0-10`)
    diff_halted_gross = float(np.sum(np.abs(wa[hl])) - np.sum(np.abs(wg[hl])))
    halted_pen = float(halted_haircut) * diff_halted_gross

    return float(log_wealth_diff - reg_pen - tail_pen - halted_pen)


@dataclass(frozen=True)
class PurgedPreDevOOFFold:
    """One strictly causal expanding purged pre-DEV OOF fold (`<= 17149`, embargo `>= 7d`)."""

    fold_id: int
    train_start_idx: int
    train_end_idx: int
    train_max_day: int
    cal_max_day: int
    oof_start_idx: int
    oof_end_idx: int
    oof_start_day: int
    oof_end_day: int
    embargo_sessions: int


def build_expanding_purged_oof_pre_dev_folds(
    day_ints: Sequence[int] | np.ndarray,
    *,
    n_folds: int = 4,
    min_train_sessions: int = 252,
    horizon_k: int = 5,
    label_maturity_lag: int = 2,
    max_pre_dev_day: int = PRE_DEV_TRAIN_MAX_DAY,
    per_fold_ckpt_train_max_days: Sequence[int] | None = None,
    per_fold_cal_max_days: Sequence[int] | None = None,
) -> list[PurgedPreDevOOFFold]:
    """Build expanding purged OOF pre-DEV folds (`[CARBON-T5-R03]`, `P0-10`, `RL-W4-07b`).

    Enforces:
      - `max_pre_dev_day <= PRE_DEV_TRAIN_MAX_DAY (17149)` (ZERO DEV/EVAL/Mode-B/Reserve!).
      - Embargo gap `>= label_maturity_lag + horizon_k` (`>= 7` trading sessions).
      - Strictly pre-fold SFT (`ckpt_train_max_day < oof_start_day`) and strictly pre-fold
        calibrator (`cal_max_day < oof_start_day`) per fold (forbids backward in-sample eval!).
    """
    if isinstance(max_pre_dev_day, bool | np.bool_) or not isinstance(
        max_pre_dev_day, int | np.integer
    ):
        raise TypeError(f"MAX_PRE_DEV_DAY_MUST_BE_INT: got {type(max_pre_dev_day).__name__}")
    if int(max_pre_dev_day) > PRE_DEV_TRAIN_MAX_DAY:
        raise Wave4SealViolationError(
            f"OOF_PRE_DEV_EXCEEDS_17149: "
            f"max_pre_dev_day={max_pre_dev_day} > {PRE_DEV_TRAIN_MAX_DAY}"
        )
    for nm, iv in (
        ("n_folds", n_folds),
        ("min_train_sessions", min_train_sessions),
        ("horizon_k", horizon_k),
        ("label_maturity_lag", label_maturity_lag),
    ):
        if isinstance(iv, bool | np.bool_) or not isinstance(iv, int | np.integer):
            raise TypeError(f"{nm.upper()}_MUST_BE_INT: got {type(iv).__name__}")
    if int(min_train_sessions) < 1:
        raise ValueError(f"MIN_TRAIN_SESSIONS_MUST_BE_GE_1: {min_train_sessions}")
    if int(horizon_k) < 1:
        raise ValueError(f"HORIZON_K_MUST_BE_GE_1: {horizon_k}")
    if int(label_maturity_lag) < 2:
        raise Wave4CausalViolationError(f"H_O2O_MATURITY_LAG_MUST_BE_GE_2: {label_maturity_lag}")
    days = validate_epoch_days_sealed(
        day_ints,
        max_allowed_day=int(max_pre_dev_day),
        forbid_reserve=True,
        label="oof_pre_dev_days",
    )
    embargo = int(label_maturity_lag) + int(horizon_k)
    if embargo < 7:
        raise Wave4CausalViolationError(f"INSUFFICIENT_OOF_EMBARGO: {embargo} < 7")
    t_total = int(days.shape[0])
    if int(n_folds) < 1:
        raise ValueError(f"INVALID_N_FOLDS: {n_folds}")
    if per_fold_ckpt_train_max_days is not None and len(per_fold_ckpt_train_max_days) != int(
        n_folds
    ):
        raise ValueError("PER_FOLD_CKPT_DAYS_LENGTH_MISMATCH")
    if per_fold_cal_max_days is not None and len(per_fold_cal_max_days) != int(n_folds):
        raise ValueError("PER_FOLD_CAL_DAYS_LENGTH_MISMATCH")
    usable = t_total - int(min_train_sessions) - embargo
    if usable < int(n_folds) * max(int(horizon_k) + 2, 10):
        raise ValueError(
            f"INSUFFICIENT_PRE_DEV_SESSIONS_FOR_OOF: "
            f"total={t_total}, usable={usable}, folds={n_folds}"
        )
    fold_len = usable // int(n_folds)
    folds: list[PurgedPreDevOOFFold] = []
    for k in range(int(n_folds)):
        oof_start = int(min_train_sessions) + embargo + k * fold_len
        oof_end = (
            t_total - 1 if k == int(n_folds) - 1 else min(t_total - 1, oof_start + fold_len - 1)
        )
        train_end = oof_start - embargo - 1
        if train_end < 0 or train_end >= oof_start:
            raise Wave4CausalViolationError(
                f"INVALID_OOF_TRAIN_INDEX (fold={k}): train_end={train_end}, oof_start={oof_start}"
            )
        train_start_d = int(days[0])
        train_max_d = int(days[train_end])
        oof_start_d = int(days[oof_start])
        oof_end_d = int(days[oof_end])
        # Block ANY train/embargo OR OOF/K-step horizon span crossing sealed Reserve (`P0-03`)!
        train_h_end_d = int(days[min(train_end + embargo, t_total - 1)])
        oof_h_end_d = int(days[min(oof_end + int(horizon_k), t_total - 1)])
        # Whole train -> embargo -> OOF -> K span MUST NOT bridge sealed Reserve (`T6-A-P0-03`)
        if train_start_d <= RESERVE_2009_END_DAY and oof_h_end_d >= RESERVE_2006_START_DAY:
            raise Wave4SealViolationError(
                f"OOF_FOLD_HORIZON_SPANS_RESERVE (fold={k}): "
                f"train={train_start_d}..{train_h_end_d}, oof={oof_start_d}..{oof_h_end_d}"
            )
        if per_fold_ckpt_train_max_days is not None:
            ckpt_d = _validate_strict_scalar_epoch_day(
                per_fold_ckpt_train_max_days[k], label=f"ckpt_train_max_day_fold_{k}"
            )
            if ckpt_d >= oof_start_d or ckpt_d > train_max_d:
                raise Wave4CausalViolationError(
                    f"BACKWARD_INSAMPLE_SFT_LEAK (fold={k}): ckpt_train_max_day={ckpt_d} "
                    f"not <= train_max_day={train_max_d} < oof_start_day={oof_start_d}"
                )
        cal_d = train_max_d
        if per_fold_cal_max_days is not None:
            cal_d = _validate_strict_scalar_epoch_day(
                per_fold_cal_max_days[k], label=f"cal_max_day_fold_{k}"
            )
            if cal_d >= oof_start_d or cal_d > train_max_d:
                raise Wave4CausalViolationError(
                    f"BACKWARD_CALIBRATOR_LEAK (RL-W4-07b, fold={k}): cal_max_day={cal_d} "
                    f"not <= train_max_day={train_max_d} < oof_start_day={oof_start_d}"
                )
        folds.append(
            PurgedPreDevOOFFold(
                fold_id=k,
                train_start_idx=0,
                train_end_idx=train_end,
                train_max_day=train_max_d,
                cal_max_day=cal_d,
                oof_start_idx=oof_start,
                oof_end_idx=oof_end,
                oof_start_day=oof_start_d,
                oof_end_day=oof_end_d,
                embargo_sessions=embargo,
            )
        )
    return folds


def _fit_ridge_unpenalized_intercept(
    x_raw: np.ndarray,
    y_mat: np.ndarray,
    ridge_alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit sample-size-normalized FP64 Ridge `((X^T X)/n + alpha*P)^{-1} (X^T Y)/n` (`P_00=0`)."""
    n, d = x_raw.shape
    mu = np.mean(x_raw, axis=0)
    raw_sd = np.std(x_raw, axis=0)
    zero_var_mask = raw_sd <= 1e-12
    sd = np.where(zero_var_mask, 1.0, raw_sd)
    x_std = np.where(zero_var_mask, 0.0, (x_raw - mu) / sd)
    design = np.concatenate([np.ones((n, 1), dtype=np.float64), x_std], axis=1)
    gram = (design.T @ design) / float(n)
    pen = np.eye(d + 1, dtype=np.float64) * float(ridge_alpha)
    pen[0, 0] = 0.0
    a_mat = gram + pen
    cond = float(np.linalg.cond(a_mat))
    if not math.isfinite(cond) or cond > 1e12:
        raise ValueError(f"ILL_CONDITIONED_RIDGE_GRAM: cond={cond:.3e}")
    rhs = (design.T @ y_mat) / float(n)
    try:
        chol = np.linalg.cholesky(a_mat)
        z = np.linalg.solve(chol, rhs)
        beta = np.linalg.solve(chol.T, z)
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(a_mat, rhs, rcond=None)
    if not bool(np.all(np.isfinite(beta))):
        raise ValueError("NON_FINITE_RIDGE_SOLUTION")
    return beta, mu, sd, zero_var_mask, cond


@dataclass
class PairedDiffRiskPenalizedRidgeLCB:
    """Lock `5.4` `21`-param paired-difference Ridge + circular block-bootstrap LCB critic (`M11`).

    Key Guarantees:
      - `3` non-GP actions × `7` params (`6` features + intercept) = `21` total coefficients.
      - Central estimator fit on full sample; `n_boot` circular block resamples are strictly
        independent (NEVER injecting `bi == 0` original sample!) with **per-resample feature
        standardization** (`§3.13`, `M11`).
      - Out-of-support feature guard (`max |z| > support_z_cap` OR constant-feature shift
        `|x[j] - mean[j]| > 1e-9` -> fallback to `a_1_gp`).
      - `enabled = False` -> literal `0-ULP` identity to `a_1_gp` (still validates inputs!).
    """

    family: FamilyCode
    recipe_sha256: str
    ridge_alpha: float = 10.0
    n_boot: int = 99
    block_len: int = 10
    critic_z_score: float = 2.12  # simultaneous 3-arm LCB (strictly decoupled from GATE_Z_FIXED!)
    eps_model: float = 0.0
    eps_continuation: float = 0.0
    support_z_cap: float = 8.0
    min_effective_blocks: int = 4
    seed: int = 1501
    enabled: bool = True
    # Learned parameters (populated by `fit`)
    is_fitted: bool = field(default=False, init=False)
    beta_central: np.ndarray | None = field(default=None, init=False)  # [7, 3]
    x_mean: np.ndarray | None = field(default=None, init=False)  # [6]
    x_std: np.ndarray | None = field(default=None, init=False)  # [6]
    x_zero_var_mask: np.ndarray | None = field(default=None, init=False)  # [6] bool
    x_mahal_inv: np.ndarray | None = field(default=None, init=False)  # [D_act, D_act]
    boot_betas: np.ndarray | None = field(default=None, init=False)  # [B, 7, 3]
    boot_means: np.ndarray | None = field(default=None, init=False)  # [B, 6]
    boot_stds: np.ndarray | None = field(default=None, init=False)  # [B, 6]
    boot_sample_indices: np.ndarray | None = field(default=None, init=False)  # [B, N] int64
    gram_cond: float = field(default=0.0, init=False)
    n_train_samples: int = field(default=0, init=False)
    n_effective_blocks: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.family = validate_standalone_family(self.family)
        if not _is_valid_sha256_hex(self.recipe_sha256):
            raise Wave4IntegrityError(f"INVALID_RECIPE_SHA256: {self.recipe_sha256!r}")
        if _require_strict_real_scalar(self.ridge_alpha, name="ridge_alpha") < 1e-6:
            raise ValueError(f"RIDGE_ALPHA_TOO_SMALL: {self.ridge_alpha} < 1e-6")
        if _require_strict_int_scalar(self.n_boot, name="n_boot") < 8:
            raise ValueError(f"N_BOOT_TOO_SMALL: {self.n_boot}")
        if _require_strict_int_scalar(self.block_len, name="block_len") < 1:
            raise ValueError(f"BLOCK_LEN_MUST_BE_GE_1: {self.block_len}")
        if _require_strict_int_scalar(self.min_effective_blocks, name="min_effective_blocks") < 2:
            raise ValueError(f"MIN_EFFECTIVE_BLOCKS_INVALID: {self.min_effective_blocks}")
        _require_strict_int_scalar(self.seed, name="seed")
        if _require_strict_real_scalar(self.critic_z_score, name="critic_z_score") < 0.0:
            raise ValueError(f"CRITIC_Z_NEGATIVE: {self.critic_z_score}")
        if _require_strict_real_scalar(self.eps_model, name="eps_model") < 0.0:
            raise ValueError(f"EPS_MODEL_INVALID: {self.eps_model}")
        if _require_strict_real_scalar(self.eps_continuation, name="eps_continuation") < 0.0:
            raise ValueError(f"EPS_CONTINUATION_INVALID: {self.eps_continuation}")
        if _require_strict_real_scalar(self.support_z_cap, name="support_z_cap") <= 0.0:
            raise ValueError(f"SUPPORT_Z_CAP_INVALID: {self.support_z_cap}")
        if not isinstance(self.enabled, bool):
            raise TypeError(f"ENABLED_MUST_BE_BOOL: got {type(self.enabled).__name__}")

    def fit(
        self,
        features_6d: np.ndarray,
        advantages_3arm: np.ndarray,
        *,
        recipe_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Fit central Ridge + circular block-bootstrap ensemble (per-resample standardization!)."""
        if recipe_sha256 is not None and recipe_sha256 != self.recipe_sha256:
            raise Wave4IntegrityError(
                f"RECIPE_MISMATCH_ON_FIT: expected={self.recipe_sha256}, got={recipe_sha256}"
            )
        x = validate_strict_fp32_fp64_array(features_6d, name="features_6d", ndim=2)
        y = validate_strict_fp32_fp64_array(advantages_3arm, name="advantages_3arm", ndim=2)
        if x.shape[1] != 6 or y.shape[1] != 3 or x.shape[0] != y.shape[0]:
            raise ValueError(f"CRITIC_FIT_SHAPE_MISMATCH: X={x.shape}, Y={y.shape}")
        n = int(x.shape[0])
        if n < 12:
            raise ValueError(f"INSUFFICIENT_CRITIC_SAMPLES: {n} < 12")
        blen = int(self.block_len)
        if blen >= n:
            raise ValueError(f"BLOCK_LEN_MUST_BE_LT_N (T5-R2-P0-17): block_len={blen} >= n={n}")
        n_eff_blocks = n // blen
        if n_eff_blocks < 2:
            raise ValueError(
                f"INSUFFICIENT_EFFECTIVE_BOOTSTRAP_BLOCKS (T5-R2-P0-17): "
                f"n={n}, block_len={blen}, effective_blocks={n_eff_blocks} < 2"
            )

        beta_c, mu_c, sd_c, zv_c, cond_c = _fit_ridge_unpenalized_intercept(
            x, y, float(self.ridge_alpha)
        )
        # Joint regularized Mahalanobis precision matrix over active features (`P1-02`)
        act_mask = ~zv_c
        d_act = int(np.sum(act_mask))
        if d_act > 0:
            z_act = (x[:, act_mask] - mu_c[act_mask]) / sd_c[act_mask]
            cov_z = (z_act.T @ z_act) / float(n) + 1e-4 * np.eye(d_act, dtype=np.float64)
            mahal_inv = np.linalg.inv(cov_z)
        else:
            mahal_inv = np.zeros((0, 0), dtype=np.float64)

        # Circular block bootstrap (`M11`): exact uniform inclusion probability `1/n` per index!
        rng = np.random.default_rng(int(self.seed))
        n_blocks = (n + blen - 1) // blen
        b_betas = np.zeros((self.n_boot, 7, 3), dtype=np.float64)
        b_means = np.zeros((self.n_boot, 6), dtype=np.float64)
        b_stds = np.ones((self.n_boot, 6), dtype=np.float64)
        b_indices = np.zeros((self.n_boot, n), dtype=np.int64)
        offsets = np.arange(blen, dtype=np.int64)[None, :]
        for bi in range(self.n_boot):
            starts = rng.integers(0, n, size=n_blocks, dtype=np.int64)[:, None]
            idx = ((starts + offsets) % n).reshape(-1)[:n]
            beta_b, mu_b, sd_b, _, _ = _fit_ridge_unpenalized_intercept(
                x[idx], y[idx], float(self.ridge_alpha)
            )
            b_betas[bi] = beta_b
            b_means[bi] = mu_b
            b_stds[bi] = sd_b
            b_indices[bi] = idx

        b_indices.setflags(write=False)
        self.beta_central = beta_c
        self.x_mean = mu_c
        self.x_std = sd_c
        self.x_zero_var_mask = zv_c
        self.x_mahal_inv = mahal_inv
        self.boot_betas = b_betas
        self.boot_means = b_means
        self.boot_stds = b_stds
        self.boot_sample_indices = b_indices
        self.gram_cond = cond_c
        self.n_train_samples = n
        self.n_effective_blocks = n_eff_blocks
        self.is_fitted = True
        return {
            "family": self.family,
            "n_train_samples": n,
            "n_params": 21,
            "gram_cond": cond_c,
            "n_boot": self.n_boot,
            "block_len": blen,
            "n_effective_blocks": n_eff_blocks,
        }

    def predict_action(
        self,
        feature_6d: np.ndarray,
        *,
        recipe_sha256: str | None = None,
        excluded_actions: Sequence[ActionName] | None = None,
    ) -> tuple[ActionName, dict[str, Any]]:
        """Select `argmax_{a != GP} LCB_a` iff `> 0` and in-support, else `a_1_gp` (`0-ULP` OFF)."""
        if recipe_sha256 is not None and recipe_sha256 != self.recipe_sha256:
            raise Wave4IntegrityError(
                f"RECIPE_MISMATCH_ON_PREDICT: expected={self.recipe_sha256}, got={recipe_sha256}"
            )
        x = validate_strict_fp32_fp64_array(feature_6d, name="feature_6d", ndim=1)
        if x.shape[0] != 6:
            raise ValueError(f"EXPECTED_6_FEATURES: got {x.shape[0]}")
        if not self.enabled:
            return "a_1_gp", {
                "mode": "DISABLED_0ULP_GP",
                "in_support": True,
                "lcb_by_action": {},
            }
        if (
            not self.is_fitted
            or self.beta_central is None
            or self.x_mean is None
            or self.x_std is None
            or self.x_zero_var_mask is None
            or self.x_mahal_inv is None
            or self.boot_betas is None
            or self.boot_means is None
            or self.boot_stds is None
        ):
            raise RuntimeError("CRITIC_NOT_FITTED")

        const_ood = bool(
            np.any(self.x_zero_var_mask)
            and np.any(np.abs(x[self.x_zero_var_mask] - self.x_mean[self.x_zero_var_mask]) > 1e-9)
        )
        z_c = np.where(self.x_zero_var_mask, 0.0, (x - self.x_mean) / self.x_std)
        max_abs_z = math.inf if const_ood else float(np.max(np.abs(z_c)))
        act_mask = ~self.x_zero_var_mask
        d_act = int(np.sum(act_mask))
        if d_act > 0 and not const_ood:
            z_act = z_c[act_mask]
            mahal_dist = math.sqrt(max(float(z_act @ (self.x_mahal_inv @ z_act)), 0.0))
            mahal_cap = float(self.support_z_cap) * math.sqrt(float(d_act))
            joint_ood = mahal_dist > mahal_cap
        else:
            mahal_dist = math.inf if const_ood else 0.0
            joint_ood = False
        excl: set[ActionName] = set(excluded_actions) if excluded_actions is not None else set()
        avail_non_gp = [a for a in NON_GP_ACTIONS_A1_PLUS if a not in excl]
        gp_allowed = "a_1_gp" not in excl
        fallback_act: ActionName = (
            "a_1_gp"
            if gp_allowed
            else next(
                (a for a in ("a_0_mand", "a_R_derisk", "a_05_half") if a in avail_non_gp),
                "a_1_gp",
            )
        )
        if const_ood or max_abs_z > float(self.support_z_cap) or joint_ood:
            return fallback_act, {
                "mode": (
                    "OOD_SUPPORT_FALLBACK_GP" if gp_allowed else "OOD_SUPPORT_FALLBACK_FEASIBLE"
                ),
                "in_support": False,
                "constant_feature_ood": const_ood,
                "joint_mahal_ood": joint_ood,
                "mahal_dist": mahal_dist,
                "max_abs_z": max_abs_z,
                "excluded_infeasible_actions": sorted(excl),
                "lcb_by_action": {},
            }

        x_aug = np.concatenate([[1.0], z_c])
        a_hat = x_aug @ self.beta_central  # [3]

        # Vectorized bootstrap predictions using each resample's OWN `(mu_b, sd_b)`!
        z_b = (x[None, :] - self.boot_means) / self.boot_stds  # [B, 6]
        xb_aug = np.concatenate([np.ones((self.n_boot, 1), dtype=np.float64), z_b], axis=1)
        boot_preds = np.einsum("bi,bij->bj", xb_aug, self.boot_betas)  # [B, 3]
        se_hat = np.std(boot_preds, axis=0, ddof=1)  # [3]
        lcb = (
            a_hat
            - float(self.critic_z_score) * se_hat
            - float(self.eps_model)
            - float(self.eps_continuation)
        )

        # Require sufficient effective blocks before activating non-GP RL (`T5-R2-P0-17`)!
        if self.n_effective_blocks < int(self.min_effective_blocks):
            return fallback_act, {
                "mode": (
                    "INSUFFICIENT_BOOTSTRAP_BLOCKS_GP"
                    if gp_allowed
                    else "INSUFFICIENT_BOOTSTRAP_BLOCKS_FEASIBLE"
                ),
                "in_support": True,
                "max_abs_z": max_abs_z,
                "mahal_dist": mahal_dist,
                "n_effective_blocks": self.n_effective_blocks,
                "excluded_infeasible_actions": sorted(excl),
                "a_hat_by_action": {NON_GP_ACTIONS_A1_PLUS[i]: float(a_hat[i]) for i in range(3)},
                "se_by_action": {NON_GP_ACTIONS_A1_PLUS[i]: float(se_hat[i]) for i in range(3)},
                "lcb_by_action": {NON_GP_ACTIONS_A1_PLUS[i]: float(lcb[i]) for i in range(3)},
            }

        raw_best_idx = int(np.argmax(lcb))
        raw_best_act = NON_GP_ACTIONS_A1_PLUS[raw_best_idx]
        raw_best_lcb = float(lcb[raw_best_idx])
        best_lcb = -math.inf
        chosen: ActionName = fallback_act
        if gp_allowed:
            for idx, aname in enumerate(NON_GP_ACTIONS_A1_PLUS):
                if aname in excl:
                    continue
                val = float(lcb[idx])
                if val > 0.0 and val > best_lcb:
                    best_lcb = val
                    chosen = aname
            mode_str = (
                "INFEASIBLE_ACTION_FALLBACK_GP"
                if (chosen == "a_1_gp" and raw_best_lcb > 0.0 and raw_best_act in excl)
                else "ACTIVE_A1_PLUS_LCB"
            )
        elif avail_non_gp:
            for idx, aname in enumerate(NON_GP_ACTIONS_A1_PLUS):
                if aname in excl:
                    continue
                val = float(lcb[idx])
                if val > best_lcb:
                    best_lcb = val
                    chosen = aname
            mode_str = "FEASIBLE_FALLBACK_NON_GP"
        else:
            mode_str = "UNAVOIDABLE_INFEASIBLE_RESIDUAL_FALLBACK"
        return chosen, {
            "mode": mode_str,
            "in_support": True,
            "max_abs_z": max_abs_z,
            "mahal_dist": mahal_dist,
            "excluded_infeasible_actions": sorted(excl),
            "a_hat_by_action": {NON_GP_ACTIONS_A1_PLUS[i]: float(a_hat[i]) for i in range(3)},
            "se_by_action": {NON_GP_ACTIONS_A1_PLUS[i]: float(se_hat[i]) for i in range(3)},
            "lcb_by_action": {NON_GP_ACTIONS_A1_PLUS[i]: float(lcb[i]) for i in range(3)},
        }


class StandaloneFamilyRLAdapter:
    """Strictly standalone per-family `F1..F5` Wave 4 RL adapter (`#419`, `RL-W4-01/05/12`)."""

    def __init__(
        self,
        *,
        spec: Wave4ActionSpecV15,
        critic: PairedDiffRiskPenalizedRidgeLCB,
    ) -> None:
        if spec.family != critic.family:
            raise Wave4IntegrityError(
                f"STANDALONE_FAMILY_MISMATCH (#419): spec={spec.family} != critic={critic.family}"
            )
        if spec.recipe_sha256() != critic.recipe_sha256:
            raise Wave4IntegrityError("SPEC_CRITIC_RECIPE_SHA256_MISMATCH")
        self.spec = spec
        self.critic = critic

    def select_order_qty_micro(
        self,
        *,
        decision_view: DecisionViewV15,
        forecast_bundle: FrozenForecastBundleV15,
        session_idx: int,
    ) -> tuple[ActionName, np.ndarray, A1PlusProposalsV15, dict[str, Any]]:
        """Compute exact `A1+` proposals & return chosen micro-share order vector with `0` syncs."""
        if forecast_bundle.family != self.spec.family:
            raise Wave4IntegrityError(
                f"CROSS_FAMILY_FORECAST_FORBIDDEN (#419): adapter={self.spec.family} "
                f"!= bundle={forecast_bundle.family}"
            )
        if forecast_bundle.horizon_name != self.spec.horizon_name:
            raise Wave4IntegrityError(
                f"FORECAST_HORIZON_MISMATCH (T5-R2-P0-11): adapter={self.spec.horizon_name} "
                f"!= bundle={forecast_bundle.horizon_name}"
            )
        # Digest integrity enforced at the consumption boundary (`T6-A-P0-04`)!
        if compute_7channel_bundle_sha256(forecast_bundle) != forecast_bundle.forecast_sha256:
            raise Wave4IntegrityError("FORECAST_SHA256_STALE_AT_CONSUMPTION (T6-A-P0-04)")
        if isinstance(session_idx, bool | np.bool_) or not isinstance(
            session_idx, int | np.integer
        ):
            raise TypeError(f"SESSION_IDX_MUST_BE_INT: got {type(session_idx).__name__}")
        s_idx = int(session_idx)
        if not (0 <= s_idx < len(forecast_bundle.day_ints)):
            raise IndexError(
                f"SESSION_IDX_OUT_OF_RANGE: {s_idx} not in [0, {len(forecast_bundle.day_ints)})"
            )
        if int(forecast_bundle.day_ints[s_idx]) != int(decision_view.day_int):
            raise Wave4CausalViolationError(
                f"DECISION_DAY_MISMATCH: bundle={forecast_bundle.day_ints[s_idx]} "
                f"!= view={decision_view.day_int}"
            )
        if forecast_bundle.asset_ids_seq is None or not np.array_equal(
            forecast_bundle.asset_ids_seq[s_idx], decision_view.asset_ids
        ):
            raise Wave4IntegrityError(
                "FORECAST_ASSET_ID_ALIGNMENT_MISMATCH (T5-R2-P0-11): "
                "bundle asset_ids do not match decision_view.asset_ids"
            )
        with HiddenSyncGuardV15() as guard:
            proposals = build_a1_plus_action_proposals(
                decision_view=decision_view,
                alpha_t=forecast_bundle.alpha_seq[s_idx],
                sigma_t=forecast_bundle.sigma_seq[s_idx],
                epistemic_t=forecast_bundle.epistemic_score_seq[s_idx],
                fp_up_t=forecast_bundle.fp_up_seq[s_idx],
                fp_down_t=forecast_bundle.fp_down_seq[s_idx],
                spec=self.spec,
            )
            excl_acts: tuple[ActionName, ...] = tuple(
                a for a in ACTION_NAMES_A1_PLUS if not proposals.feasible_by_action.get(a, True)
            )
            action_name, diag = self.critic.predict_action(
                proposals.critic_features_6d,
                recipe_sha256=proposals.recipe_sha256,
                excluded_actions=excl_acts,
            )
            # When ALL 4 arms are mathematically infeasible (and critic is ON), pick the minimum
            # unavoidable residual arm (preserving mandatory PIT exits) and report explicitly!
            if self.critic.enabled and not proposals.feasible_actions:
                tie_order: dict[ActionName, int] = {
                    "a_0_mand": 0,
                    "a_R_derisk": 1,
                    "a_05_half": 2,
                    "a_1_gp": 3,
                }
                action_name = min(
                    ACTION_NAMES_A1_PLUS,
                    key=lambda a: (
                        max(
                            0, proposals.gross_after_femto_by_action[a] - proposals.gross_cap_femto
                        ),
                        abs(proposals.net_residual_femto_by_action[a]),
                        tie_order[a],
                    ),
                )
                diag = dict(diag)
                diag["mode"] = "UNAVOIDABLE_INFEASIBLE_RESIDUAL_FALLBACK"
            diag = dict(diag)
            diag["feasible_actions"] = proposals.feasible_actions
            diag["executable_feasible"] = proposals.feasible_by_action[action_name]
            diag["executable_net_residual_femto"] = proposals.net_residual_femto_by_action[
                action_name
            ]
            diag["executable_gross_after_femto"] = proposals.gross_after_femto_by_action[
                action_name
            ]
        if guard.violations:
            raise Wave4IntegrityError(f"HIDDEN_SYNC_VIOLATION: {guard.violations}")
        return action_name, proposals.qty_by_action[action_name].copy(), proposals, diag


# ---------------------------------------------------------------------------
# 6. Lock 6 Tail Risk, Statistical Certification & Upgraded `11+1` Gate
# ---------------------------------------------------------------------------


def compute_rockafellar_uryasev_es(
    losses: Sequence[float] | np.ndarray, alpha: float = 0.05
) -> float:
    """Exact discrete Rockafellar–Uryasev (`2002`) `ES_alpha` handling point-mass ties (`M06`).

    On `99` zeros and `1` loss of `0.20` (`alpha=0.05`), returns exact `0.04` (`4%`), NOT `0.2%`.
    """
    a_val = _require_strict_real_scalar(alpha, name="alpha")
    if not (0.0 < a_val <= 1.0):
        raise ValueError(f"INVALID_ES_ALPHA: {alpha}")
    x = validate_strict_fp32_fp64_array(losses, name="losses", ndim=1)
    n = int(x.shape[0])
    if n == 0:
        raise ValueError("EMPTY_LOSS_ARRAY")
    xs = np.sort(x)[::-1]  # descending: worst losses first
    tail_mass = a_val * float(n)
    k_full = math.floor(tail_mass)
    frac = tail_mass - float(k_full)
    acc = float(np.sum(xs[:k_full])) if k_full > 0 else 0.0
    if frac > 0.0 and k_full < n:
        acc += frac * float(xs[k_full])
    return float(acc / tail_mass)


def compute_factor_var05_onk(
    weights: np.ndarray,
    factor_loadings_b: np.ndarray,
    factor_cov_f: np.ndarray,
    idio_var: np.ndarray,
    *,
    z_alpha: float = 1.6448536269514722,
) -> float:
    """Exact `O(NK + K^2)` causal factor + idiosyncratic portfolio `VaR05` (`P08`, `M05`)."""
    z_val = _require_strict_real_scalar(z_alpha, name="z_alpha")
    if z_val <= 0.0:
        raise ValueError(f"INVALID_Z_ALPHA: {z_alpha}")
    w = validate_strict_fp32_fp64_array(weights, name="weights", ndim=1)
    b_mat = validate_strict_fp32_fp64_array(factor_loadings_b, name="factor_loadings_b", ndim=2)
    f_cov = validate_strict_fp32_fp64_array(factor_cov_f, name="factor_cov_f", ndim=2)
    d_var = validate_strict_fp32_fp64_array(idio_var, name="idio_var", ndim=1)
    n, k = b_mat.shape
    if w.shape[0] != n or d_var.shape[0] != n or f_cov.shape != (k, k):
        raise ValueError(
            f"FACTOR_VAR_SHAPE_MISMATCH: "
            f"w={w.shape}, B={b_mat.shape}, F={f_cov.shape}, D={d_var.shape}"
        )
    if bool(np.any(d_var < 0.0)):
        raise ValueError("NEGATIVE_IDIO_VARIANCE")
    f_exp = b_mat.T @ w  # O(N*K)
    if k > 0:
        if not np.allclose(f_cov, f_cov.T, rtol=1e-9, atol=1e-12):
            raise ValueError("FACTOR_COV_NOT_SYMMETRIC")
        f_sym = 0.5 * (f_cov + f_cov.T)
        eigvals, eigvecs = np.linalg.eigh(f_sym)
        max_abs_eig = float(np.max(np.abs(eigvals)))
        # Norm-relative PSD guard (`T5-R2-P0-14`): rejects `[-1e-10]` & projects tiny roundoff to 0!
        if float(eigvals[0]) < -1e-10 * max_abs_eig:
            raise ValueError("FACTOR_COV_NOT_PSD")
        eigvals_psd = np.maximum(eigvals, 0.0)
        proj = eigvecs.T @ f_exp
        sys_var = float(np.sum(eigvals_psd * (proj * proj)))
    else:
        sys_var = 0.0
    id_var = float(np.sum(d_var * (w * w)))  # O(N)
    tot_var = max(sys_var + id_var, 0.0)
    return float(z_alpha) * math.sqrt(tot_var)


def compute_ledger_gross_turnover(
    phase_exec_notional_femto: Sequence[Sequence[int] | np.ndarray],
    nav_femto: int,
) -> float:
    """Exact multi-phase `i128` gross ledger turnover (catches intra-bar wash `M10`)."""
    if isinstance(nav_femto, bool) or not isinstance(nav_femto, int) or nav_femto <= 0:
        raise ValueError(f"INVALID_NAV_FEMTO: {nav_femto}")
    total_abs = 0
    for idx, phase in enumerate(phase_exec_notional_femto):
        if isinstance(phase, np.ma.MaskedArray):
            raise Wave4SealViolationError(f"MASKED_ARRAY_FORBIDDEN (phase_notional[{idx}])")
        if isinstance(phase, np.ndarray):
            if phase.ndim != 1:
                raise ValueError(f"NDIM_MISMATCH (phase_notional[{idx}]): {phase.ndim}")
            if phase.dtype == np.bool_ or phase.dtype.kind not in ("i", "u", "O"):
                raise TypeError(f"INTEGER_DTYPE_REQUIRED (phase_notional[{idx}]): {phase.dtype}")
            items = phase.tolist()
        else:
            items = list(phase)
        for v in items:
            if isinstance(v, bool) or not isinstance(v, int | np.integer):
                raise TypeError(f"INTEGER_NOTIONAL_REQUIRED (phase_notional[{idx}]): {type(v)}")
            total_abs += abs(int(v))
    return float(total_abs) / float(nav_femto)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _norm_ppf_approx(p: float) -> float:
    """Acklam rational inverse normal CDF accurate to `< 1.15e-9` across `(1e-15, 1 - 1e-15)`."""
    pv = min(max(float(p), 1e-15), 1.0 - 1e-15)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if pv < p_low:
        q = math.sqrt(-2.0 * math.log(pv))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if pv <= p_high:
        q = pv - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - pv))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def compute_deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    *,
    n_trials: int,
    sr_trial_variance: float | None = None,
    periods_per_year: float = 252.0,
    require_deflation: bool = False,
) -> dict[str, float]:
    """Bailey & López de Prado (`2014`) Deflated Sharpe Ratio (`STAT-01`)."""
    r = validate_strict_fp32_fp64_array(returns, name="returns", ndim=1)
    t = int(r.shape[0])
    if t < 5:
        raise ValueError(f"INSUFFICIENT_RETURNS_FOR_DSR: {t} < 5")
    if isinstance(n_trials, bool | np.bool_) or not isinstance(n_trials, int | np.integer):
        raise TypeError(f"N_TRIALS_MUST_BE_INT: got {type(n_trials).__name__}")
    nt = int(n_trials)
    min_trials = 2 if require_deflation else 1
    if nt < min_trials:
        raise ValueError(f"N_TRIALS_TOO_SMALL: {nt} < {min_trials}")
    ppy_v = _require_strict_real_scalar(periods_per_year, name="periods_per_year")
    if ppy_v <= 0.0:
        raise ValueError(f"INVALID_PERIODS_PER_YEAR: {periods_per_year}")
    if sr_trial_variance is not None:
        sr_tv = _require_strict_real_scalar(sr_trial_variance, name="sr_trial_variance")
        if sr_tv <= 0.0:
            raise ValueError(f"SR_TRIAL_VARIANCE_MUST_BE_POSITIVE: {sr_trial_variance}")
    elif require_deflation and nt >= 2:
        raise ValueError("SR_TRIAL_VARIANCE_REQUIRED_FOR_CERTIFICATION (T5-R2-P0-15)")
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-15:
        return {"sr_step": 0.0, "sr_ann": 0.0, "sr_star": 0.0, "dsr": 0.0}
    sr_step = mu / sd
    sr_ann = sr_step * math.sqrt(ppy_v)
    z = (r - mu) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))  # non-excess kurtosis (3.0 for Gaussian)

    if nt == 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649015329
        var_sr = float(sr_trial_variance) if sr_trial_variance is not None else (1.0 / float(t))
        e_max_z = (1.0 - euler_gamma) * _norm_ppf_approx(1.0 - 1.0 / float(nt)) + (
            euler_gamma * _norm_ppf_approx(1.0 - 1.0 / (float(nt) * math.e))
        )
        sr_star = math.sqrt(var_sr) * max(e_max_z, 0.0)

    denom_sq = max(1.0 - skew * sr_step + 0.25 * (kurt - 1.0) * (sr_step * sr_step), 1e-12)
    z_stat = (sr_step - sr_star) * math.sqrt(float(t - 1)) / math.sqrt(denom_sq)
    return {
        "sr_step": float(sr_step),
        "sr_ann": float(sr_ann),
        "sr_star": float(sr_star),
        "dsr": float(_norm_cdf(z_stat)),
    }


def compute_cpcv_pbo(
    trial_returns_matrix: np.ndarray,
    *,
    n_blocks: int = 8,
    k_test_blocks: int = 2,
    purge_sessions: int = 7,
    require_wave4_purge: bool = True,
) -> dict[str, Any]:
    """`STAT-02`: Order-invariant `8`-block `28`-combo purged CPCV + `70`-split CSCV PBO."""
    mat = validate_strict_fp32_fp64_array(trial_returns_matrix, name="trial_returns_matrix", ndim=2)
    t_len, n_trials = mat.shape
    for nm, iv in (
        ("n_blocks", n_blocks),
        ("k_test_blocks", k_test_blocks),
        ("purge_sessions", purge_sessions),
    ):
        if isinstance(iv, bool | np.bool_) or not isinstance(iv, int | np.integer):
            raise TypeError(f"{nm.upper()}_MUST_BE_INT: got {type(iv).__name__}")
    if not isinstance(require_wave4_purge, bool):
        raise TypeError("REQUIRE_WAVE4_PURGE_MUST_BE_BOOL")
    nb = int(n_blocks)
    kt = int(k_test_blocks)
    ps = int(purge_sessions)
    if nb % 2 != 0 or nb < 4:
        raise ValueError(f"N_BLOCKS_MUST_BE_EVEN_GE_4: {nb}")
    if kt < 1 or kt >= nb:
        raise ValueError(f"INVALID_K_TEST_BLOCKS: {kt} not in [1, {nb - 1}]")
    if ps < 0:
        raise ValueError(f"NEGATIVE_PURGE_SESSIONS: {ps}")
    if require_wave4_purge and ps < 7:
        raise Wave4CausalViolationError(
            f"WAVE4_CERTIFIED_PURGE_MIN_7_REQUIRED (T5-R2-P0-16): got {ps}"
        )
    if n_trials < 2:
        raise ValueError(f"CPCV_PBO_REQUIRES_GE_2_TRIALS: {n_trials}")
    if not bool(np.all(mat > -1.0)):
        raise ValueError("IMPOSSIBLE_TRIAL_RETURNS_LE_MINUS_1")
    blk_len = t_len // nb
    if blk_len < 2 * ps + 4:
        raise ValueError(
            f"BLOCK_LEN_TOO_SHORT: blk_len={blk_len} < 2 * purge_sessions + 4 ({2 * ps + 4})"
        )

    # 1) Purged CPCV (`C(8, 2) = 28` combinations) with uniform tie-averaging (`T5-R2-P0-16`)
    cpcv_combos = list(itertools.combinations(range(nb), kt))
    cpcv_oos_srs: list[float] = []
    for test_blks in cpcv_combos:
        test_set = set(test_blks)
        tr_idx: list[int] = []
        te_idx: list[int] = []
        for b in range(nb):
            s0 = b * blk_len
            s1 = t_len if b == nb - 1 else (b + 1) * blk_len
            if b in test_set:
                te_idx.extend(range(s0, s1))
            else:
                adj_right = (b + 1) in test_set
                adj_left = (b - 1) in test_set
                lo = s0 + (ps if adj_left else 0)
                hi = s1 - (ps if adj_right else 0)
                if hi > lo:
                    tr_idx.extend(range(lo, hi))
        if len(tr_idx) < 4 or len(te_idx) < 4:
            raise ValueError(
                f"INSUFFICIENT_POST_PURGE_CPCV_SLICE: tr={len(tr_idx)}, te={len(te_idx)}"
            )
        tr_m = mat[tr_idx]
        te_m = mat[te_idx]
        tr_sd = np.std(tr_m, axis=0, ddof=1)
        tr_sr = np.divide(
            np.mean(tr_m, axis=0),
            tr_sd,
            out=np.zeros((n_trials,), dtype=np.float64),
            where=tr_sd > 1e-12,
        )
        te_sd_all = np.std(te_m, axis=0, ddof=1)
        te_sr_all = np.divide(
            np.mean(te_m, axis=0),
            te_sd_all,
            out=np.zeros((n_trials,), dtype=np.float64),
            where=te_sd_all > 1e-12,
        )
        max_tr = float(np.max(tr_sr))
        tied_tr = np.flatnonzero(np.abs(tr_sr - max_tr) <= 1e-12 * max(1.0, abs(max_tr)))
        tied_oos_sorted = sorted(float(te_sr_all[j]) for j in tied_tr)
        cpcv_oos_srs.append(math.fsum(tied_oos_sorted) / float(len(tied_oos_sorted)))

    # 2) Symmetric CSCV PBO (`C(8, 4) = 70` oriented half-splits), column-order invariant!
    half = nb // 2
    cscv_combos = list(itertools.combinations(range(nb), half))
    logits: list[float] = []
    under_median_acc = 0.0
    for is_blks in cscv_combos:
        is_set = set(is_blks)
        is_idx: list[int] = []
        oos_idx: list[int] = []
        for b in range(nb):
            s0 = b * blk_len
            s1 = t_len if b == nb - 1 else (b + 1) * blk_len
            if b in is_set:
                adj_r = (b + 1) < nb and (b + 1) not in is_set
                adj_l = (b - 1) >= 0 and (b - 1) not in is_set
                lo = s0 + (ps if adj_l else 0)
                hi = s1 - (ps if adj_r else 0)
                if hi > lo:
                    is_idx.extend(range(lo, hi))
            else:
                oos_idx.extend(range(s0, s1))
        if len(is_idx) < 4 or len(oos_idx) < 4:
            raise ValueError(
                f"INSUFFICIENT_POST_PURGE_CSCV_SLICE: is={len(is_idx)}, oos={len(oos_idx)}"
            )
        is_m = mat[is_idx]
        oos_m = mat[oos_idx]
        is_sd = np.std(is_m, axis=0, ddof=1)
        is_sr = np.divide(
            np.mean(is_m, axis=0),
            is_sd,
            out=np.zeros((n_trials,), dtype=np.float64),
            where=is_sd > 1e-12,
        )
        oos_sd = np.std(oos_m, axis=0, ddof=1)
        oos_sr = np.divide(
            np.mean(oos_m, axis=0),
            oos_sd,
            out=np.zeros((n_trials,), dtype=np.float64),
            where=oos_sd > 1e-12,
        )
        max_is = float(np.max(is_sr))
        tied_js = np.flatnonzero(np.abs(is_sr - max_is) <= 1e-12 * max(1.0, abs(max_is)))
        split_under = 0.0
        w_bars: list[float] = []
        for j in tied_js:
            less = float(np.sum(oos_sr < oos_sr[j]))
            eq = float(np.sum(oos_sr == oos_sr[j]))
            rank_pct = (less + 0.5 * eq) / float(n_trials)
            rank_pct_c = min(
                max(rank_pct, 1.0 / float(n_trials + 1)),
                float(n_trials) / float(n_trials + 1),
            )
            w_bar = math.log(rank_pct_c / (1.0 - rank_pct_c))
            w_bars.append(w_bar)
            if w_bar <= 0.0:
                split_under += 1.0
        n_tied = float(len(w_bars))
        logits.append(math.fsum(sorted(w_bars)) / n_tied)
        under_median_acc += split_under / n_tied

    cert_max_pbo = 0.10
    pbo = float(under_median_acc) / float(len(cscv_combos))
    return {
        "n_cpcv_combos": len(cpcv_combos),
        "n_cscv_splits": len(cscv_combos),
        "purge_sessions": ps,
        "certified_wave4_purge": bool(ps >= 7),
        "cpcv_mean_oos_sr_step": float(np.mean(cpcv_oos_srs)),
        "pbo": pbo,
        "pbo_pass": bool(pbo <= cert_max_pbo),
    }


def evaluate_stress_01_27cell(
    stress_cells: Mapping[tuple[int, int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    """`STRESS-01`: Validate ALL `27` cells (`1/2/3 x 1/2/4 x 1/2/3`) & strict `is True` physics."""
    cert_stress_fees = (1, 2, 3)
    cert_stress_impacts = (1, 2, 4)
    cert_stress_spreads = (1, 2, 3)
    missing: list[tuple[int, int, int]] = []
    physics_fails: list[tuple[int, int, int]] = []
    nonfinite_cells: list[tuple[int, int, int]] = []
    for f_m in cert_stress_fees:
        for i_m in cert_stress_impacts:
            for s_m in cert_stress_spreads:
                key = (f_m, i_m, s_m)
                cell = stress_cells.get(key)
                if cell is None:
                    missing.append(key)
                    continue
                if cell.get("zero_physics_violations", False) is not True:
                    physics_fails.append(key)
                sr_v = cell.get("ann_sharpe")
                if (
                    isinstance(sr_v, bool | np.bool_)
                    or not (
                        isinstance(sr_v, int | np.integer)
                        or type(sr_v) in (float, np.float32, np.float64)
                    )
                    or not math.isfinite(float(sr_v))
                ):
                    nonfinite_cells.append(key)
    ok = (len(missing) == 0) and (len(physics_fails) == 0) and (len(nonfinite_cells) == 0)
    return {
        "stress_01_pass": ok,
        "n_cells_expected": 27,
        "n_cells_present": 27 - len(missing),
        "missing_cells": missing,
        "physics_fail_cells": physics_fails,
        "nonfinite_cells": nonfinite_cells,
    }


def evaluate_entry_01_discretionary(
    gross_exposure_seq: Sequence[float] | np.ndarray,
    discretionary_fill_mask: Sequence[bool] | np.ndarray,
    forced_event_fill_mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    """`ENTRY-01`: Enforce material participation counting DISCRETIONARY fills ONLY!"""
    cert_entry_max_tau_idx = 4
    cert_entry_min_entry_gross = 0.25
    cert_entry_min_mean_gross = 0.50
    cert_entry_min_disc_fill_frac = 76.0 / 756.0
    cert_entry_min_exposed_frac = 152.0 / 756.0
    g = validate_strict_fp32_fp64_array(gross_exposure_seq, name="gross_exposure_seq", ndim=1)
    disc = validate_strict_bool_array(
        discretionary_fill_mask, name="discretionary_fill_mask", ndim=1
    )
    if g.shape[0] != disc.shape[0] or g.shape[0] == 0:
        raise ValueError("ENTRY01_SHAPE_MISMATCH")
    if bool(np.any(g < 0.0)):
        raise ValueError("NEGATIVE_GROSS_EXPOSURE_FORBIDDEN")
    if forced_event_fill_mask is not None:
        forced = validate_strict_bool_array(
            forced_event_fill_mask, name="forced_event_fill_mask", ndim=1
        )
        if forced.shape[0] != g.shape[0]:
            raise ValueError("ENTRY01_FORCED_MASK_MISMATCH")
        # Strictly exclude purely forced recalls/liquidations from discretionary fill count
        disc_only = disc & (~forced)
    else:
        disc_only = disc
    tau_hits = np.flatnonzero(g >= cert_entry_min_entry_gross)
    tau_idx = int(tau_hits[0]) if tau_hits.size > 0 else None
    mean_g = float(np.mean(g))
    disc_fill_frac = float(np.mean(disc_only))
    exposed_frac = float(np.mean(g >= 0.05))
    passed = bool(
        tau_idx is not None
        and tau_idx <= cert_entry_max_tau_idx
        and mean_g >= cert_entry_min_mean_gross
        and disc_fill_frac >= cert_entry_min_disc_fill_frac
        and exposed_frac >= cert_entry_min_exposed_frac
    )
    return {
        "entry_01_pass": passed,
        "tau_entry_idx": tau_idx,
        "mean_gross": mean_g,
        "discretionary_fill_frac": disc_fill_frac,
        "exposed_frac": exposed_frac,
    }


def _paired_hac_lcb(diff_series: np.ndarray, *, z_gate: float = GATE_Z_FIXED) -> float:
    """Newey–West HAC LCB on paired log-wealth difference (uses immutable `z_gate`)."""
    d = validate_strict_fp32_fp64_array(diff_series, name="diff_series", ndim=1)
    t = int(d.shape[0])
    if t < 4:
        return -math.inf
    mu = float(np.mean(d))
    xc = d - mu
    lag = min(max(1, round(4.0 * ((t / 100.0) ** (2.0 / 9.0)))), t - 1)
    gamma0 = float(np.dot(xc, xc)) / float(t)
    lrv = gamma0
    for k in range(1, lag + 1):
        w_k = 1.0 - float(k) / float(lag + 1)
        gk = float(np.dot(xc[k:], xc[:-k])) / float(t)
        lrv += 2.0 * w_k * gk
    se = math.sqrt(max(lrv, 0.0) / float(t))
    return float(mu - float(z_gate) * se)


def compute_annualized_sharpe(
    step_returns: Sequence[float] | np.ndarray, *, periods_per_year: float = 252.0
) -> float:
    """Annualized Sharpe `mean / std(ddof=1) * sqrt(ppy)` from verified returns (`T6-P0-G01`)."""
    r = validate_strict_fp32_fp64_array(step_returns, name="step_returns", ndim=1)
    if r.size < 2:
        raise ValueError(f"INSUFFICIENT_RETURNS_FOR_SHARPE: {r.size} < 2")
    ppy = _require_strict_real_scalar(periods_per_year, name="periods_per_year")
    if ppy <= 0.0:
        raise ValueError(f"INVALID_PERIODS_PER_YEAR: {ppy}")
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-15:
        return 0.0
    return float(np.mean(r)) / sd * math.sqrt(ppy)


def compute_trajectory_risk_summary(
    step_returns: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Recompute exact `max_dd` and Rockafellar–Uryasev `es05_loss` from verified returns."""
    r = validate_strict_fp32_fp64_array(step_returns, name="step_returns", ndim=1)
    if r.size == 0 or not bool(np.all(r > -1.0)):
        raise ValueError("INVALID_OR_BANKRUPT_STEP_RETURNS")
    eq = np.concatenate([np.ones((1,), dtype=np.float64), np.cumprod(1.0 + r)])
    peaks = np.maximum.accumulate(eq)
    dd = (peaks - eq) / np.maximum(peaks, 1e-15)
    max_dd = float(np.max(dd))
    es05_loss = compute_rockafellar_uryasev_es(np.maximum(-r, 0.0), alpha=0.05)
    return {"max_dd": max_dd, "es05_loss": es05_loss}


def evaluate_wave4_v15_promotion_gate(
    *,
    family: FamilyCode,
    rl_1x: Mapping[str, Any],
    rl_2x: Mapping[str, Any],
    rl_3x: Mapping[str, Any],
    gp_2x: Mapping[str, Any],
    gp_3x: Mapping[str, Any],
    det_wait_2x: Mapping[str, Any],
    gp01_v2: Mapping[str, Any],
    forecast_xor: Mapping[str, Any],
    checkpoint_manifest: Mapping[str, Any],
    stat_01_dsr_net: float,
    stat_01_dsr_active: float,
    stat_02_pbo: float,
    stress_01: Mapping[str, Any],
    crash_01: Mapping[str, Any],
    entry_01: Mapping[str, Any],
    state_action_mismatches: int,
    hidden_sync_violations: int,
    step_sha256_verified: bool = False,
    stat_01_n_trials_within: int | None = None,
    stat_01_n_trials_global: int | None = None,
    expected_recipe_sha256: str | None = None,
    stat_01_sr_trial_variance: float | None = None,
    stat_02_trial_returns_matrix: np.ndarray | None = None,
    expected_checkpoint_keys: Sequence[str] | None = None,
    periods_per_year: float = 252.0,
) -> dict[str, Any]:
    """Lock 6 Upgraded `11+1` Hard Kill-Gate emitting Tri-State `ADMIT / REJECT / INCONCLUSIVE`.

    Hard-codes literal immutable `1.96` (`M12` + `P1-01`), requires explicit dual-register trial
    counts (`P0-15`), verifies ALL `7/7` comparator accounting receipts, internal receipt coherence
    (`P0-12`), comparator trajectories + recomputed `MaxDD`/`ES05` (`P0-13`), `7`-ch XOR, `4`-dict
    restore, `STAT-01/02`, `STRESS-01`, `CRASH-01`, `ENTRY-01`, and `step_sha256_verified`.
    Sharpe, DSR and PBO are recomputed from the bound trajectories / trial matrix and every
    reported summary must agree with its evidence (`T6-P0-G01`); comparator family, recipe SHA
    and expected checkpoint keys are mandatory (`T6-P0-G03`).
    """
    fam = validate_standalone_family(family)
    # Local immutable certification threshold literals (`A-T02-P1-03`: immune to global mutation!)
    cert_z_fixed = 1.96
    cert_min_delta_sr_2x = 0.15
    cert_min_delta_sr_3x = 0.0
    cert_max_dd_deterioration = 0.01
    cert_max_es05_ratio = 1.00
    cert_min_dsr = 0.95
    cert_max_pbo = 0.10
    cert_entry_max_tau_idx = 4
    cert_entry_min_mean_gross = 0.50
    cert_entry_min_disc_fill_frac = 76.0 / 756.0
    cert_entry_min_exposed_frac = 152.0 / 756.0
    channel_keys = (
        "alpha",
        "sigma",
        "quantiles",
        "epistemic_score",
        "fp_up",
        "fp_down",
        "fp_survive",
    )

    def _strict_real(v: Any) -> float | None:
        if isinstance(v, bool | np.bool_) or not (
            isinstance(v, int | np.integer) or type(v) in (float, np.float32, np.float64)
        ):
            return None
        fv = float(v)
        return fv if math.isfinite(fv) else None

    def _finite_float(m: Mapping[str, Any], key: str) -> float | None:
        return _strict_real(m.get(key))

    def _strict_int(v: Any) -> int | None:
        if isinstance(v, bool | np.bool_) or not isinstance(v, int | np.integer):
            return None
        return int(v)

    def _is_sha64(v: Any) -> bool:
        return _is_valid_sha256_hex(v)

    # --- 1) Hard Preflight, Accounting Receipts, & Comparator Identity Binding ---
    receipt_map = {
        "rl_1x": rl_1x,
        "rl_2x": rl_2x,
        "rl_3x": rl_3x,
        "gp_2x": gp_2x,
        "gp_3x": gp_3x,
        "det_wait_2x": det_wait_2x,
        "gp01_v2": gp01_v2,
    }
    accounting_checks: dict[str, bool] = {
        f"acct_0femto_{k}": receipt_map[k].get("all_0_femto_verified", False) is True
        for k in REQUIRED_ACCOUNTING_RECEIPT_KEYS
    }
    all_7_acct_ok = all(accounting_checks.values())

    # Bind comparator family & recipe SHA MANDATORILY on all 7 receipts (`T6-P0-G03`)
    ppy = _strict_real(periods_per_year)
    if ppy is None or ppy <= 0.0:
        raise ValueError(f"INVALID_PERIODS_PER_YEAR: {periods_per_year!r}")
    comparator_identity_ok = _is_sha64(expected_recipe_sha256)
    for rec in receipt_map.values():
        if rec.get("family") != fam:
            comparator_identity_ok = False
        if rec.get("recipe_sha256") != expected_recipe_sha256:
            comparator_identity_ok = False

    sr_rl_2x = _finite_float(rl_2x, "ann_sharpe")
    sr_gp_2x = _finite_float(gp_2x, "ann_sharpe")
    sr_wait_2x = _finite_float(det_wait_2x, "ann_sharpe")
    sr_rl_3x = _finite_float(rl_3x, "ann_sharpe")
    sr_gp_3x = _finite_float(gp_3x, "ann_sharpe")
    dd_rl_2x = _finite_float(rl_2x, "max_dd")
    dd_gp_2x = _finite_float(gp_2x, "max_dd")
    es_rl_2x = _finite_float(rl_2x, "es05_loss")
    es_gp_2x = _finite_float(gp_2x, "es05_loss")

    dsr_net_v = _strict_real(stat_01_dsr_net)
    dsr_act_v = _strict_real(stat_01_dsr_active)
    pbo_v = _strict_real(stat_02_pbo)
    n_tw = _strict_int(stat_01_n_trials_within)
    n_tg = _strict_int(stat_01_n_trials_global)
    v_tr = _strict_real(stat_01_sr_trial_variance)
    sam_i = _strict_int(state_action_mismatches)
    hsv_i = _strict_int(hidden_sync_violations)
    extra_bk = _strict_int(crash_01.get("extra_bankruptcies_vs_gp"))

    all_metrics_finite = all(
        v is not None
        for v in (
            sr_rl_2x,
            sr_gp_2x,
            sr_wait_2x,
            sr_rl_3x,
            sr_gp_3x,
            dd_rl_2x,
            dd_gp_2x,
            es_rl_2x,
            es_gp_2x,
            dsr_net_v,
            dsr_act_v,
            pbo_v,
        )
    )
    metric_domains_valid = bool(
        dsr_net_v is not None
        and 0.0 <= dsr_net_v <= 1.0
        and dsr_act_v is not None
        and 0.0 <= dsr_act_v <= 1.0
        and pbo_v is not None
        and 0.0 <= pbo_v <= 1.0
        and dd_rl_2x is not None
        and 0.0 <= dd_rl_2x <= 1.0
        and dd_gp_2x is not None
        and 0.0 <= dd_gp_2x <= 1.0
        and es_rl_2x is not None
        and es_rl_2x >= 0.0
        and es_gp_2x is not None
        and es_gp_2x >= 0.0
    )
    stat_01_trials_valid = bool(
        n_tw is not None
        and n_tg is not None
        and n_tw >= 2
        and n_tg >= max(5, n_tw)
        and v_tr is not None
        and v_tr > 0.0
    )

    # Paired log-wealth HAC LCB using IMMUTABLE local `1.96` (`M12` + `P1-01`)
    # + independent recomputation & consistency verification of `MaxDD` & `ES05` (`T5-R2-P0-13`)
    # + recomputed annualized Sharpe and DSR (net & active) from the trajectories (`T6-P0-G01`)
    # + mandatory aligned comparator trajectories for `rl_3x`, `gp_3x`, `det_wait_2x` (`T6-5.1`)!
    step_returns_valid = False
    trajectory_risk_consistent = False
    paired_lcb_gt_0 = False
    paired_lcb_val = -math.inf
    dd_rl_calc: float | None = None
    dd_gp_calc: float | None = None
    es_rl_calc: float | None = None
    es_gp_calc: float | None = None
    sr_rl_calc: float | None = None
    sr_gp_calc: float | None = None
    sr_rl_3x_calc: float | None = None
    sr_gp_3x_calc: float | None = None
    sr_wait_2x_calc: float | None = None
    dsr_net_calc: float | None = None
    dsr_act_calc: float | None = None
    r_rl_bound: np.ndarray | None = None
    if "step_returns" in rl_2x and "step_returns" in gp_2x:
        try:
            r_rl = validate_strict_fp32_fp64_array(rl_2x["step_returns"], name="rl_2x_rets", ndim=1)
            r_gp = validate_strict_fp32_fp64_array(gp_2x["step_returns"], name="gp_2x_rets", ndim=1)
        except ValueError:
            step_returns_valid = False
        else:
            if (
                r_rl.shape == r_gp.shape
                and r_rl.size >= 4
                and bool(np.all(r_rl > -1.0))
                and bool(np.all(r_gp > -1.0))
            ):
                step_returns_valid = True
                diff_log = np.log1p(r_rl) - np.log1p(r_gp)
                paired_lcb_val = _paired_hac_lcb(diff_log, z_gate=cert_z_fixed)
                paired_lcb_gt_0 = bool(math.isfinite(paired_lcb_val) and paired_lcb_val > 0.0)
                rl_risk = compute_trajectory_risk_summary(r_rl)
                gp_risk = compute_trajectory_risk_summary(r_gp)
                dd_rl_calc = rl_risk["max_dd"]
                dd_gp_calc = gp_risk["max_dd"]
                es_rl_calc = rl_risk["es05_loss"]
                es_gp_calc = gp_risk["es05_loss"]
                trajectory_risk_consistent = bool(
                    dd_rl_2x is not None
                    and dd_gp_2x is not None
                    and es_rl_2x is not None
                    and es_gp_2x is not None
                    and abs(dd_rl_2x - dd_rl_calc) <= 1e-6
                    and abs(dd_gp_2x - dd_gp_calc) <= 1e-6
                    and abs(es_rl_2x - es_rl_calc) <= 1e-6
                    and abs(es_gp_2x - es_gp_calc) <= 1e-6
                )
                r_rl_bound = r_rl
                sr_rl_calc = compute_annualized_sharpe(r_rl, periods_per_year=ppy)
                sr_gp_calc = compute_annualized_sharpe(r_gp, periods_per_year=ppy)
                if stat_01_trials_valid and n_tg is not None and v_tr is not None:
                    try:
                        dsr_net_calc = compute_deflated_sharpe_ratio(
                            r_rl,
                            n_trials=n_tg,
                            sr_trial_variance=v_tr,
                            periods_per_year=ppy,
                            require_deflation=True,
                        )["dsr"]
                        dsr_act_calc = compute_deflated_sharpe_ratio(
                            r_rl - r_gp,
                            n_trials=n_tg,
                            sr_trial_variance=v_tr,
                            periods_per_year=ppy,
                            require_deflation=True,
                        )["dsr"]
                    except ValueError:
                        dsr_net_calc = None
                        dsr_act_calc = None

    # Mandatory aligned trajectories for `rl_3x`, `gp_3x`, `det_wait_2x` + any optional comparator
    # `step_returns` (`T6-5.1`): equal calendar length, `> -1.0`, and recomputed `ann_sharpe`!
    required_other_trajs = ("rl_3x", "gp_3x", "det_wait_2x")
    other_comparator_returns_valid = True
    other_sharpe_consistent = True
    for cname, rec in receipt_map.items():
        if cname in ("rl_2x", "gp_2x"):
            continue
        if "step_returns" not in rec:
            if cname in required_other_trajs:
                other_comparator_returns_valid = False
            continue
        try:
            r_other = validate_strict_fp32_fp64_array(
                rec["step_returns"], name=f"{cname}_rets", ndim=1
            )
        except ValueError:
            other_comparator_returns_valid = False
        else:
            len_ok = r_rl_bound is None or r_other.shape == r_rl_bound.shape
            if r_other.size < 4 or not len_ok or not bool(np.all(r_other > -1.0)):
                other_comparator_returns_valid = False
            else:
                calc_sr = compute_annualized_sharpe(r_other, periods_per_year=ppy)
                if cname == "rl_3x":
                    sr_rl_3x_calc = calc_sr
                elif cname == "gp_3x":
                    sr_gp_3x_calc = calc_sr
                elif cname == "det_wait_2x":
                    sr_wait_2x_calc = calc_sr
                if "ann_sharpe" in rec:
                    rep_sr = _finite_float(rec, "ann_sharpe")
                    if rep_sr is None or abs(rep_sr - calc_sr) > 1e-9:
                        other_sharpe_consistent = False
                elif cname in required_other_trajs:
                    other_sharpe_consistent = False

    # `STAT-02` PBO recomputed from the supplied trial matrix that MUST contain `rl_2x`
    # and have strictly valid returns `> -1.0` (`T6-5.2`)!
    pbo_calc: float | None = None
    if stat_02_trial_returns_matrix is not None and r_rl_bound is not None:
        try:
            mat_ev = validate_strict_fp32_fp64_array(
                stat_02_trial_returns_matrix, name="stat_02_trial_returns_matrix", ndim=2
            )
        except ValueError:
            mat_ev = None
        if (
            mat_ev is not None
            and mat_ev.shape[0] == r_rl_bound.shape[0]
            and bool(np.all(mat_ev > -1.0))
            and any(np.array_equal(mat_ev[:, j], r_rl_bound) for j in range(mat_ev.shape[1]))
        ):
            try:
                pbo_calc = float(
                    compute_cpcv_pbo(mat_ev, n_blocks=8, k_test_blocks=2, purge_sessions=7)["pbo"]
                )
            except ValueError:
                pbo_calc = None
    stat_evidence_consistent = bool(
        sr_rl_calc is not None
        and sr_gp_calc is not None
        and sr_rl_3x_calc is not None
        and sr_gp_3x_calc is not None
        and sr_wait_2x_calc is not None
        and sr_rl_2x is not None
        and sr_gp_2x is not None
        and sr_rl_3x is not None
        and sr_gp_3x is not None
        and sr_wait_2x is not None
        and abs(sr_rl_2x - sr_rl_calc) <= 1e-9
        and abs(sr_gp_2x - sr_gp_calc) <= 1e-9
        and abs(sr_rl_3x - sr_rl_3x_calc) <= 1e-9
        and abs(sr_gp_3x - sr_gp_3x_calc) <= 1e-9
        and abs(sr_wait_2x - sr_wait_2x_calc) <= 1e-9
        and dsr_net_calc is not None
        and dsr_act_calc is not None
        and dsr_net_v is not None
        and dsr_act_v is not None
        and abs(dsr_net_v - dsr_net_calc) <= 1e-9
        and abs(dsr_act_v - dsr_act_calc) <= 1e-9
        and pbo_calc is not None
        and pbo_v is not None
        and abs(pbo_v - pbo_calc) <= 1e-12
        and other_sharpe_consistent
    )

    # Internal receipt coherence checks (`T5-R2-P0-12`)
    per_ch_xor = forecast_xor.get("per_channel_or_xor")
    xor_channels_ok = isinstance(per_ch_xor, Mapping) and all(
        _strict_int(per_ch_xor.get(ck)) == 0 for ck in channel_keys
    )
    xor_b_sha = forecast_xor.get("before_sha256")
    xor_a_sha = forecast_xor.get("after_sha256")
    xor_coherent = bool(
        forecast_xor.get("family") == fam
        and forecast_xor.get("after_family") == fam
        and forecast_xor.get("all_zero", False) is True
        and _strict_int(forecast_xor.get("or_xor_u64")) == 0
        and xor_channels_ok
        and forecast_xor.get("provenance_match", False) is True
        and forecast_xor.get("sha256_match", False) is True
        and _is_sha64(xor_b_sha)
        and xor_b_sha == xor_a_sha
    )

    rest_keys_raw = checkpoint_manifest.get("restored_keys")
    rest_keys_valid_seq = isinstance(rest_keys_raw, list | tuple) and all(
        isinstance(k, str) for k in rest_keys_raw
    )
    rest_keys_set = set(rest_keys_raw) if rest_keys_valid_seq else set()
    exp_ck = (
        {k for k in expected_checkpoint_keys if isinstance(k, str)}
        if isinstance(expected_checkpoint_keys, list | tuple | set | frozenset)
        and all(isinstance(k, str) for k in expected_checkpoint_keys)
        else None
    )
    req_core = {"model_state_dict", "decoupled_head_state_dict"}
    if fam == "F5":
        req_core = req_core | {"f5_tabm_head_state_dict"}
    sd_map = checkpoint_manifest.get("state_digests_sha256")
    sd_valid = (
        isinstance(sd_map, Mapping)
        and set(sd_map.keys()) == rest_keys_set
        and all(_is_sha64(sd_map[k]) for k in rest_keys_set)
    )
    manifest_sha_matches = False
    if sd_valid and rest_keys_set and _is_sha64(checkpoint_manifest.get("manifest_sha256")):
        mh = hashlib.sha256()
        mh.update(f"V15_CKPT_MANIFEST|{fam}|".encode())
        for k in sorted(rest_keys_set):
            mh.update(f"{k}={sd_map[k]}|".encode())
        manifest_sha_matches = checkpoint_manifest.get("manifest_sha256") == mh.hexdigest()
    ckpt_coherent = bool(
        checkpoint_manifest.get("all_present_heads_restored", False) is True
        and checkpoint_manifest.get("family") == fam
        and rest_keys_valid_seq
        and len(rest_keys_raw) == len(rest_keys_set)
        and req_core.issubset(rest_keys_set)
        and exp_ck is not None
        and rest_keys_set == exp_ck
        and sd_valid
        and manifest_sha_matches
    )

    stress_missing = stress_01.get("missing_cells")
    stress_phys = stress_01.get("physics_fail_cells")
    stress_nonfin = stress_01.get("nonfinite_cells")
    stress_coherent = bool(
        stress_01.get("stress_01_pass", False) is True
        and _strict_int(stress_01.get("n_cells_expected")) == 27
        and _strict_int(stress_01.get("n_cells_present")) == 27
        and isinstance(stress_missing, list | tuple)
        and len(stress_missing) == 0
        and isinstance(stress_phys, list | tuple)
        and len(stress_phys) == 0
        and isinstance(stress_nonfin, list | tuple)
        and len(stress_nonfin) == 0
    )

    e_tau = _strict_int(entry_01.get("tau_entry_idx"))
    e_mean_g = _strict_real(entry_01.get("mean_gross"))
    e_disc = _strict_real(entry_01.get("discretionary_fill_frac"))
    e_exp = _strict_real(entry_01.get("exposed_frac"))
    entry_coherent = bool(
        entry_01.get("entry_01_pass", False) is True
        and e_tau is not None
        and 0 <= e_tau <= cert_entry_max_tau_idx
        and e_mean_g is not None
        and e_mean_g >= cert_entry_min_mean_gross
        and e_disc is not None
        and cert_entry_min_disc_fill_frac <= e_disc <= 1.0
        and e_exp is not None
        and cert_entry_min_exposed_frac <= e_exp <= 1.0
    )

    # Hard Safety / Integrity / Physics / Risk Checks (ANY failure -> `REJECT`)
    hard_reject_checks: dict[str, bool] = {
        "preflight_all_metrics_finite": all_metrics_finite,
        "preflight_metric_domains_valid": metric_domains_valid,
        "preflight_stat_01_trial_counts": stat_01_trials_valid,
        "preflight_step_returns_valid": bool(step_returns_valid and other_comparator_returns_valid),
        "preflight_trajectory_risk_consistent": trajectory_risk_consistent,
        "preflight_sharpe_and_stat_evidence_consistent": stat_evidence_consistent,
        "preflight_comparator_identity_bound": comparator_identity_ok,
        "preflight_ckpt_4dict_restored": ckpt_coherent,
        "preflight_step_sha256_verified": step_sha256_verified is True,
        "gate_2_delta_sr_3x_ge_0": bool(
            sr_rl_3x_calc is not None
            and sr_gp_3x_calc is not None
            and (sr_rl_3x_calc - sr_gp_3x_calc) >= cert_min_delta_sr_3x
        ),
        "gate_4_max_dd_deterioration_le_001": bool(
            dd_rl_2x is not None
            and dd_gp_2x is not None
            and dd_rl_calc is not None
            and dd_gp_calc is not None
            and 0.0 <= dd_rl_2x <= 1.0
            and 0.0 <= dd_gp_2x <= 1.0
            and (dd_rl_2x - dd_gp_2x) <= cert_max_dd_deterioration + 1e-12
            and (dd_rl_calc - dd_gp_calc) <= cert_max_dd_deterioration + 1e-12
        ),
        "gate_5_es05_le_gp": bool(
            es_rl_2x is not None
            and es_gp_2x is not None
            and es_rl_calc is not None
            and es_gp_calc is not None
            and es_rl_2x >= 0.0
            and es_gp_2x >= 0.0
            and es_rl_2x <= cert_max_es05_ratio * es_gp_2x + 1e-12
            and es_rl_calc <= cert_max_es05_ratio * es_gp_calc + 1e-12
        ),
        "gate_6_gp01_v2_pass": gp01_v2.get("gp01_v2_pass", False) is True,
        "gate_8_7ch_xor_zero_and_sha": xor_coherent,
        "gate_9_zero_state_action_mismatches": sam_i == 0,
        "gate_10_all_7_comparators_0femto": all_7_acct_ok,
        "gate_11_zero_hidden_syncs": hsv_i == 0,
        "stat_02_pbo_le_010": bool(pbo_calc is not None and 0.0 <= pbo_calc <= cert_max_pbo),
        "stress_01_27cell_pass": stress_coherent,
        "crash_01_no_extra_bankruptcy": bool(
            extra_bk == 0 and crash_01.get("survival_ok", False) is True
        ),
        "entry_01_discretionary_pass": entry_coherent,
    }
    hard_reject_checks.update(accounting_checks)

    # Superiority / Power Checks on RECOMPUTED evidence (`T6-5.1` + `A-T02-P1-03`)
    superiority_checks: dict[str, bool] = {
        "gate_1_delta_sr_2x_ge_015": bool(
            sr_rl_calc is not None
            and sr_gp_calc is not None
            and (sr_rl_calc - sr_gp_calc) >= cert_min_delta_sr_2x - 1e-12
        ),
        "gate_1b_beats_det_wait_2x": bool(
            sr_rl_calc is not None and sr_wait_2x_calc is not None and sr_rl_calc > sr_wait_2x_calc
        ),
        "gate_3_paired_log_wealth_lcb_gt_0": paired_lcb_gt_0,
        "gate_7_h_frozen_lcb_gt_0": gp01_v2.get("material_h_frozen_lcb_gt_0", False) is True,
        "stat_01_dsr_net_ge_095": bool(
            dsr_net_calc is not None and 0.0 <= dsr_net_calc <= 1.0 and dsr_net_calc >= cert_min_dsr
        ),
        "stat_01_dsr_active_ge_095": bool(
            dsr_act_calc is not None and 0.0 <= dsr_act_calc <= 1.0 and dsr_act_calc >= cert_min_dsr
        ),
        "crash_01_sample_sufficient": crash_01.get("sample_sufficient", False) is True,
    }
    if set(hard_reject_checks) != set(REQUIRED_HARD_CHECK_KEYS) or set(superiority_checks) != set(
        REQUIRED_SUPERIORITY_CHECK_KEYS
    ):
        raise Wave4IntegrityError("GATE_CHECK_KEY_SCHEMA_DRIFT")

    failed_hard = [k for k, ok in hard_reject_checks.items() if not ok]
    failed_sup = [k for k, ok in superiority_checks.items() if not ok]

    verdict: GateVerdict
    if failed_hard:
        verdict = "REJECT"
    elif failed_sup:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "ADMIT"

    return {
        "family": fam,
        "verdict": verdict,
        "admitted": verdict == "ADMIT",
        "deployed_controller": f"RL_A1PLUS_{fam}" if verdict == "ADMIT" else f"REPAIRED_GP_{fam}",
        "gate_z_fixed": cert_z_fixed,
        "paired_log_wealth_lcb": paired_lcb_val,
        "failed_hard_checks": failed_hard,
        "failed_superiority_checks": failed_sup,
        "hard_checks": hard_reject_checks,
        "superiority_checks": superiority_checks,
    }


def evaluate_5family_release_decision(
    per_family_gates: Mapping[FamilyCode, Mapping[str, Any]],
) -> dict[str, Any]:
    """Lock 6.2 (`T5-AUD-06` + `P0-12`): Verify coherent gate receipts & decouple `5/5` claim."""
    missing = [f for f in CANONICAL_FAMILIES if f not in per_family_gates]
    if missing:
        raise ValueError(f"INCOMPLETE_5FAMILY_GATE_SET: missing {missing}")
    extra = sorted(set(per_family_gates.keys()) - set(CANONICAL_FAMILIES))
    if extra:
        raise Wave4IntegrityError(f"UNEXPECTED_NON_CANONICAL_FAMILY_KEYS: {extra}")
    verdicts: dict[str, str] = {}
    deployed: dict[str, str] = {}
    admitted_fams: list[str] = []
    for f in CANONICAL_FAMILIES:
        g = per_family_gates[f]
        if g.get("family") != f:
            raise Wave4IntegrityError(f"FAMILY_KEY_MISMATCH: key={f}, payload={g.get('family')}")
        v = g.get("verdict")
        if v not in ("ADMIT", "REJECT", "INCONCLUSIVE"):
            raise Wave4IntegrityError(f"INVALID_GATE_VERDICT ({f}): {v!r}")
        admitted_flag = g.get("admitted")
        if admitted_flag is not (v == "ADMIT"):
            raise Wave4IntegrityError(
                f"INCONSISTENT_ADMITTED_FLAG ({f}): verdict={v!r}, admitted={admitted_flag!r}"
            )
        fh = g.get("failed_hard_checks")
        fs = g.get("failed_superiority_checks")
        hc = g.get("hard_checks")
        sc = g.get("superiority_checks")
        if not isinstance(fh, list) or not isinstance(fs, list):
            raise Wave4IntegrityError(f"MISSING_GATE_CHECK_LISTS ({f})")
        if not isinstance(hc, Mapping) or not isinstance(sc, Mapping) or not hc or not sc:
            raise Wave4IntegrityError(f"MISSING_GATE_CHECK_DICTS ({f})")
        if set(hc.keys()) != set(REQUIRED_HARD_CHECK_KEYS) or set(sc.keys()) != set(
            REQUIRED_SUPERIORITY_CHECK_KEYS
        ):
            raise Wave4IntegrityError(f"INCOMPLETE_GATE_CHECK_KEYS ({f})")
        if not all(isinstance(val, bool) for val in (*hc.values(), *sc.values())):
            raise Wave4IntegrityError(f"NON_BOOL_GATE_CHECK_VALUE ({f})")
        z_val = g.get("gate_z_fixed")
        if (
            isinstance(z_val, bool | np.bool_)
            or not (
                isinstance(z_val, int | np.integer)
                or type(z_val) in (float, np.float32, np.float64)
            )
            or not math.isfinite(float(z_val))
            or float(z_val) != 1.96
        ):
            raise Wave4IntegrityError(f"INVALID_GATE_Z_FIXED ({f}): {z_val!r} != 1.96")
        lcb_val = g.get("paired_log_wealth_lcb")
        if (
            isinstance(lcb_val, bool | np.bool_)
            or not (
                isinstance(lcb_val, int | np.integer)
                or type(lcb_val) in (float, np.float32, np.float64)
            )
            or math.isnan(float(lcb_val))
            or (math.isinf(float(lcb_val)) and float(lcb_val) > 0.0)
        ):
            raise Wave4IntegrityError(f"INVALID_PAIRED_LOG_WEALTH_LCB ({f}): {lcb_val!r}")
        lcb_f = float(lcb_val)
        if (v in ("ADMIT", "INCONCLUSIVE") or hc["preflight_step_returns_valid"] is True) and (
            not math.isfinite(lcb_f)
        ):
            raise Wave4IntegrityError(f"NON_FINITE_PAIRED_LOG_WEALTH_LCB ({f}): {lcb_val!r}")
        lcb_pos = bool(math.isfinite(lcb_f) and lcb_f > 0.0)
        if lcb_pos is not sc["gate_3_paired_log_wealth_lcb_gt_0"]:
            raise Wave4IntegrityError(
                f"INCONSISTENT_PAIRED_LCB ({f}): lcb={lcb_val!r}, "
                f"gate_3={sc['gate_3_paired_log_wealth_lcb_gt_0']!r}"
            )
        expected_fh = {k for k, val in hc.items() if val is not True}
        expected_fs = {k for k, val in sc.items() if val is not True}
        if set(fh) != expected_fh or len(fh) != len(expected_fh):
            raise Wave4IntegrityError(f"INCONSISTENT_FAILED_HARD_CHECKS ({f})")
        if set(fs) != expected_fs or len(fs) != len(expected_fs):
            raise Wave4IntegrityError(f"INCONSISTENT_FAILED_SUPERIORITY_CHECKS ({f})")
        if v == "ADMIT":
            if (
                len(fh) != 0
                or len(fs) != 0
                or not all(val is True for val in hc.values())
                or not all(val is True for val in sc.values())
                or any(
                    hc.get(f"acct_0femto_{k}") is not True for k in REQUIRED_ACCOUNTING_RECEIPT_KEYS
                )
            ):
                raise Wave4IntegrityError(f"CONTRADICTORY_ADMIT_RECEIPT ({f})")
        elif v == "INCONCLUSIVE":
            if len(fh) != 0 or len(fs) == 0:
                raise Wave4IntegrityError(f"CONTRADICTORY_INCONCLUSIVE_RECEIPT ({f})")
        elif len(fh) == 0:
            raise Wave4IntegrityError(f"CONTRADICTORY_REJECT_RECEIPT ({f})")
        expected_ctrl = f"RL_A1PLUS_{f}" if v == "ADMIT" else f"REPAIRED_GP_{f}"
        if "deployed_controller" in g and g["deployed_controller"] != expected_ctrl:
            raise Wave4IntegrityError(
                f"INCONSISTENT_DEPLOYED_CONTROLLER ({f}): {g['deployed_controller']!r}"
            )
        verdicts[f] = str(v)
        deployed[f] = expected_ctrl
        if v == "ADMIT":
            admitted_fams.append(f)
    return {
        "per_family_verdicts": verdicts,
        "standalone_deployed_controllers": deployed,
        "admitted_standalone_families": admitted_fams,
        "global_5of5_universal_rl_claim": len(admitted_fams) == len(CANONICAL_FAMILIES),
    }


def compute_a1_plus_streaming_memory_budget(n_assets: int) -> dict[str, float]:
    """Exact `4`-branch `A1+` streaming RAM budget (`190.20 MiB` basic / `325.70 MiB` L2 @ 15k)."""
    n = _require_strict_int_scalar(n_assets, name="n_assets")
    if n <= 0:
        raise ValueError(f"N_ASSETS_MUST_BE_POSITIVE: {n}")
    # 1 shared V15BarInputV3Ex (208B) + 4 branches * (2*1552B state + 2*56B receipts + 56B aux)
    basic_bytes = n * (208 + 4 * (2 * 1552 + 112 + 56))
    # Add 16 int32 shared factor loadings (64B) + 4 branches * 2*1176B L2 books
    l2_fac_bytes = basic_bytes + n * (64 + 4 * (2 * 1176))
    mib = float(1024 * 1024)
    return {
        "n_assets": float(n),
        "n_branches": 4.0,
        "basic_bytes": float(basic_bytes),
        "basic_mb_decimal": float(basic_bytes) / 1e6,
        "basic_mib_binary": float(basic_bytes) / mib,
        "l2_factors_bytes": float(l2_fac_bytes),
        "l2_factors_mb_decimal": float(l2_fac_bytes) / 1e6,
        "l2_factors_mib_binary": float(l2_fac_bytes) / mib,
    }


# ---------------------------------------------------------------------------
# 7. Exact `0-Femto` Counterfactual Paired-Branch Verification Helper (CPU FP64)
# ---------------------------------------------------------------------------


@dataclass
class SimBranchState:
    """Minimal exact `0-femto` integer state for paired counterfactual testing (`N` assets)."""

    cash_femto: int
    qty_micro: np.ndarray  # [N] int64
    ow_perm_q32: np.ndarray  # [N] int64
    ow_trans_q32: np.ndarray  # [N] int64
    peak_nav_femto: int
    last_valid_mark_px_i64: np.ndarray | None = None  # [N] int64 positive carried marks (`P0-09`)
    last_exec_day_int: int | None = None  # optional monotonic execution day tracker (`P1-04`)

    def _validate_and_canonicalize(self) -> None:
        if isinstance(self.cash_femto, bool | np.bool_) or not isinstance(
            self.cash_femto, int | np.integer
        ):
            raise TypeError(f"CASH_FEMTO_MUST_BE_INT: got {type(self.cash_femto).__name__}")
        if isinstance(self.peak_nav_femto, bool | np.bool_) or not isinstance(
            self.peak_nav_femto, int | np.integer
        ):
            raise TypeError(f"PEAK_NAV_FEMTO_MUST_BE_INT: got {type(self.peak_nav_femto).__name__}")
        self.cash_femto = int(self.cash_femto)
        self.peak_nav_femto = int(self.peak_nav_femto)
        q = validate_strict_int_array(self.qty_micro, name="qty_micro", ndim=1).copy()
        jp = validate_strict_int_array(self.ow_perm_q32, name="ow_perm_q32", ndim=1).copy()
        jt = validate_strict_int_array(self.ow_trans_q32, name="ow_trans_q32", ndim=1).copy()
        if not (q.shape == jp.shape == jt.shape):
            raise ValueError("SIM_BRANCH_STATE_LENGTH_MISMATCH")
        self.qty_micro = q
        self.ow_perm_q32 = jp
        self.ow_trans_q32 = jt
        if self.last_valid_mark_px_i64 is not None:
            lm = validate_strict_int_array(
                self.last_valid_mark_px_i64, name="last_valid_mark_px_i64", ndim=1
            ).copy()
            if lm.shape != q.shape:
                raise ValueError("SIM_BRANCH_STATE_LAST_MARK_LENGTH_MISMATCH")
            if bool(np.any(lm < 0)):
                raise ValueError("SIM_BRANCH_STATE_NEGATIVE_LAST_MARK")
            self.last_valid_mark_px_i64 = lm
        if self.last_exec_day_int is not None:
            self.last_exec_day_int = _validate_strict_scalar_epoch_day(
                self.last_exec_day_int, label="SimBranchState.last_exec_day_int"
            )

    def __post_init__(self) -> None:
        self._validate_and_canonicalize()

    def clone(self) -> SimBranchState:
        self._validate_and_canonicalize()
        return SimBranchState(
            cash_femto=int(self.cash_femto),
            qty_micro=self.qty_micro.copy(),
            ow_perm_q32=self.ow_perm_q32.copy(),
            ow_trans_q32=self.ow_trans_q32.copy(),
            peak_nav_femto=int(self.peak_nav_femto),
            last_valid_mark_px_i64=(
                None if self.last_valid_mark_px_i64 is None else self.last_valid_mark_px_i64.copy()
            ),
            last_exec_day_int=self.last_exec_day_int,
        )


def _adverse_div_int(num: int, den: int, *, buy: bool) -> int:
    """Exact adverse integer division: ceil(num/den) for buys (`q>0`), floor(num/den) for sells."""
    if den <= 0:
        raise ValueError(f"DENOMINATOR_MUST_BE_POSITIVE: {den}")
    if buy:
        return -((-num) // den)
    return num // den


def _require_strict_int_scalar(val: Any, *, name: str) -> int:
    if isinstance(val, bool | np.bool_) or not isinstance(val, int | np.integer):
        raise TypeError(f"STRICT_INT_REQUIRED ({name}): got {type(val).__name__}")
    return int(val)


def _require_strict_int_sequence(seq: Any, *, name: str) -> list[int]:
    if isinstance(seq, np.ma.MaskedArray):
        raise Wave4SealViolationError(f"MASKED_ARRAY_FORBIDDEN ({name})")
    if isinstance(seq, np.ndarray):
        if seq.ndim != 1:
            raise ValueError(f"NDIM_MISMATCH ({name}): expected 1, got {seq.ndim}")
        if seq.dtype == np.bool_ or seq.dtype.kind not in ("i", "u", "O"):
            raise TypeError(f"INTEGER_DTYPE_REQUIRED ({name}): got {seq.dtype}")
        raw = seq.tolist()
    elif isinstance(seq, Sequence) and not isinstance(seq, str | bytes):
        raw = list(seq)
    else:
        raise TypeError(f"INTEGER_SEQUENCE_REQUIRED ({name}): got {type(seq).__name__}")
    out: list[int] = []
    for idx, v in enumerate(raw):
        if isinstance(v, np.ma.MaskedArray):
            raise Wave4SealViolationError(f"MASKED_ARRAY_FORBIDDEN ({name}[{idx}])")
        if isinstance(v, bool | np.bool_) or not isinstance(v, int | np.integer):
            raise TypeError(f"STRICT_INT_REQUIRED ({name}[{idx}]): got {type(v).__name__}")
        out.append(int(v))
    return out


def compute_dual_ledger_0femto_residual(
    *,
    cash_open_femto: int,
    qty_open_micro: Sequence[int],
    open_px_i64: Sequence[int],
    settle_px_i64: Sequence[int],
    qty_exec_micro: Sequence[int],
    exec_px_i64: Sequence[int],
    total_fees_femto: int,
    nav_close_femto: int,
) -> int:
    """Independent balance-sheet vs income-statement exact `0-femto` conservation residual.

    Strictly validates exact integer scalars/sequences & identical lengths (`T5-R2-P0-08`).
    Corrupting `cash`, `fee`, `notional`, or delisting settlement by `1` femto makes residual != 0!
    """
    c0 = _require_strict_int_scalar(cash_open_femto, name="cash_open_femto")
    fees = _require_strict_int_scalar(total_fees_femto, name="total_fees_femto")
    nc = _require_strict_int_scalar(nav_close_femto, name="nav_close_femto")
    q0 = _require_strict_int_sequence(qty_open_micro, name="qty_open_micro")
    op = _require_strict_int_sequence(open_px_i64, name="open_px_i64")
    sp = _require_strict_int_sequence(settle_px_i64, name="settle_px_i64")
    qe = _require_strict_int_sequence(qty_exec_micro, name="qty_exec_micro")
    ep = _require_strict_int_sequence(exec_px_i64, name="exec_px_i64")
    n = len(q0)
    if not (len(op) == len(sp) == len(qe) == len(ep) == n):
        raise ValueError(
            f"DUAL_LEDGER_LENGTH_MISMATCH: ({n}, {len(op)}, {len(sp)}, {len(qe)}, {len(ep)})"
        )
    nav_open_pre = c0 + sum(q0[i] * op[i] for i in range(n))
    hold_pnl = sum(q0[i] * (sp[i] - op[i]) for i in range(n))
    trade_pnl = sum(qe[i] * (sp[i] - ep[i]) for i in range(n))
    expected_nav_close = nav_open_pre + hold_pnl + trade_pnl - fees
    return nc - expected_nav_close


def step_exact_ow2_branch_0femto(
    state: SimBranchState,
    order_dq_micro: np.ndarray,
    exec_view: ExecutionViewV15,
    *,
    edge_half_spread_rel: np.ndarray,
    sigma_q32: np.ndarray,
    spec: Wave4ActionSpecV15,
    fee_ppb: int = 500_000,
    edge_half_spread_ppb: np.ndarray | None = None,
    enforce_exec_pov_cap: float | None = None,
) -> tuple[SimBranchState, int, int, int]:
    """Advance one counterfactual branch with `0-femto` dual-ledger accounting & `OW2` `E1`.

    Enforces `spec.ow_impact_mode == 2`, `0 <= ow_gamma_q32 <= 2^32`, strict `int64` state,
    UNCONDITIONAL strictly-increasing execution chronology and exact integer POV cap at
    `min(spec.max_adv_participation, enforce_exec_pov_cap)` on every non-halted order, long-only
    inventory floor (`T6-A-P0-01`), exact adverse integer spread ticks (`P1-03`), clamp-consistent
    `OW2` pullback + `E1` check, last-valid-mark carry-forward on halted active positions
    (`P0-09`), terminal delist cash settlement, and dual-ledger `0-femto` conservation.
    """
    if spec.ow_impact_mode != 2:
        raise ValueError(f"STEP_EXACT_OW2_REQUIRES_MODE_2: got {spec.ow_impact_mode}")
    if not (0 <= int(spec.ow_gamma_q32) <= Q32_ONE):
        raise ValueError(f"INVALID_OW_GAMMA_Q32: {spec.ow_gamma_q32}")
    if float(spec.cost_mult) <= 0.0 or not math.isfinite(float(spec.cost_mult)):
        raise ValueError(f"INVALID_COST_MULT: {spec.cost_mult}")
    if isinstance(fee_ppb, bool | np.bool_) or not isinstance(fee_ppb, int | np.integer):
        raise TypeError(f"FEE_PPB_MUST_BE_INT: got {type(fee_ppb).__name__}")
    if int(fee_ppb) < 0:
        raise ValueError(f"FEE_PPB_NEGATIVE: {fee_ppb}")
    st = state.clone()
    if st.last_exec_day_int is not None and int(exec_view.exec_day_int) <= int(
        st.last_exec_day_int
    ):
        raise Wave4CausalViolationError(
            f"NON_MONOTONIC_EXEC_DAY: prev={st.last_exec_day_int}, cur={exec_view.exec_day_int}"
        )
    dq_req = validate_strict_int_array(order_dq_micro, name="order_dq_micro", ndim=1)
    spr_arr = validate_strict_fp32_fp64_array(
        edge_half_spread_rel, name="edge_half_spread_rel", ndim=1
    )
    spr_ppb_arr: np.ndarray | None = None
    if edge_half_spread_ppb is not None:
        spr_ppb_arr = validate_strict_int_array(
            edge_half_spread_ppb, name="edge_half_spread_ppb", ndim=1
        )
    sig_arr = validate_strict_int_array(sigma_q32, name="sigma_q32", ndim=1)
    n = int(dq_req.shape[0])
    if not (
        st.qty_micro.shape == (n,)
        and st.ow_perm_q32.shape == (n,)
        and st.ow_trans_q32.shape == (n,)
        and exec_view.open_px_i64.shape == (n,)
        and spr_arr.shape == (n,)
        and sig_arr.shape == (n,)
        and (spr_ppb_arr is None or spr_ppb_arr.shape == (n,))
    ):
        raise ValueError("STEP_EXACT_OW2_SHAPE_MISMATCH")
    if bool(np.any(spr_arr < 0.0)) or bool(np.any(sig_arr < 0)):
        raise ValueError("STEP_EXACT_OW2_NEGATIVE_SPREAD_OR_SIGMA")
    if spr_ppb_arr is not None and bool(np.any(spr_ppb_arr < 0)):
        raise ValueError("STEP_EXACT_OW2_NEGATIVE_SPREAD_PPB")

    _, pov_frac = _canonicalize_pov_rate(
        spec.max_adv_participation, name="max_adv_participation", max_frac=Fraction(1, 20)
    )
    if enforce_exec_pov_cap is not None:
        _, extra_frac = _canonicalize_pov_rate(
            enforce_exec_pov_cap, name="enforce_exec_pov_cap", max_frac=Fraction(1, 1)
        )
        pov_frac = min(pov_frac, extra_frac)
    lot = int(spec.lot_size_micro)
    p_num, p_den = pov_frac.numerator, pov_frac.denominator
    pov_den = p_den * lot
    # Unconditional exact lot-aligned POV & divisibility checks (`A-T02-P0-02`), with ONLY the
    # explicitly permitted full odd-lot exit exception (`q_live != 0 and dq == -q_live`)!
    for i in range(n):
        if bool(exec_view.exec_open_halt_mask[i]):
            continue
        q_req_i = int(dq_req[i])
        if q_req_i == 0:
            continue
        adv_i = max(0, int(exec_view.adv_micro_exec[i]))
        exec_cap_i = lot * ((adv_i * p_num) // pov_den)
        if abs(q_req_i) > exec_cap_i:
            raise Wave4IntegrityError(
                f"EXEC_ORDER_EXCEEDS_ADV_POV_CAP at asset={i}: |{q_req_i}| > {exec_cap_i}"
            )
        if q_req_i % lot != 0:
            q_live_i = int(st.qty_micro[i])
            if not (q_live_i != 0 and q_req_i == -q_live_i):
                raise Wave4IntegrityError(
                    f"EXEC_ORDER_NOT_LOT_ALIGNED at asset={i}: dq={q_req_i}, lot={lot}"
                )

    last_marks = (
        np.zeros((n,), dtype=np.int64)
        if st.last_valid_mark_px_i64 is None
        else st.last_valid_mark_px_i64.copy()
    )
    cash_0 = int(st.cash_femto)
    q_0 = [int(v) for v in st.qty_micro.tolist()]
    open_list = [int(v) for v in exec_view.open_px_i64.tolist()]
    # Strictly causal opening marks (`A-T06-P0-01`): ONLY positive open or carried prior mark!
    open_mark_list = [open_list[i] if open_list[i] > 0 else int(last_marks[i]) for i in range(n)]
    for i in range(n):
        if q_0[i] != 0 and open_mark_list[i] <= 0:
            raise Wave4IntegrityError(f"MISSING_POSITIVE_MARK_ON_ACTIVE_POSITION at asset={i}")
    exec_frozen = [bool(exec_view.exec_open_halt_mask[i]) or open_list[i] <= 0 for i in range(n)]
    dq_pre_gross = [0 if exec_frozen[i] else int(dq_req[i]) for i in range(n)]
    dq_eff = list(dq_pre_gross)
    # Reject illegal long-only short openings BEFORE any execution-time gross/neutrality trim!
    if spec.portfolio_mode == "long_only":
        for i in range(n):
            if dq_eff[i] < 0 and (q_0[i] + dq_eff[i]) < 0:
                raise Wave4IntegrityError(
                    f"LONG_ONLY_SHORT_SALE_FORBIDDEN (T6-A-P0-01) at asset={i}: "
                    f"new_qty={q_0[i] + dq_eff[i]}"
                )
    # Execution-time gross-leverage & dollar-neutrality guard (`T05-P0-01`, `A-T06-P0-02`,
    # `T08-P0-01`, `T08-P1-01`): pin closes, recover fillable hedges & odd-lot full closes!
    nav_open_femto = cash_0 + sum(q_0[i] * open_mark_list[i] for i in range(n))
    gross_cap_frac = Fraction(Decimal(str(float(spec.gross_leverage_cap))))
    exec_gross_cap_femto = (
        max(0, nav_open_femto) * gross_cap_frac.numerator
    ) // gross_cap_frac.denominator
    dq_eff = _enforce_post_lot_gross_cap_py(
        dq_eff,
        q_live_py=q_0,
        px_py=open_mark_list,
        frz_py=exec_frozen,
        ex_py=[False] * n,
        lot=lot,
        gross_cap_femto=exec_gross_cap_femto,
    )
    if spec.portfolio_mode == "dollar_neutral" and (
        any(d != 0 for d in dq_eff) or any(d != 0 for d in dq_pre_gross)
    ):
        dq_eff = _repair_exec_dn_openings_py(
            dq_eff,
            q_live_py=q_0,
            px_py=open_mark_list,
            frz_py=exec_frozen,
            lot=lot,
            dq_pre_gross_py=dq_pre_gross,
            gross_cap_femto=exec_gross_cap_femto,
        )
    q_exec = [0] * n
    exec_px_used = [0] * n
    total_fees_femto = 0

    # Single decay owner (`Lock 1.3`) before execution
    for i in range(n):
        st.ow_trans_q32[i] = trunc0_div_int(
            int(st.ow_trans_q32[i]) * int(spec.ow_gamma_q32), Q32_ONE
        )

    gross_notional_femto = 0
    den_fb = FEMTO_SCALE * Q32_ONE
    v_lim = OW2_MAX_I64 * den_fb
    lam_p, lam_t = compute_effective_ow2_lambdas_q32(spec)
    cost_frac = Fraction(Decimal(str(float(spec.cost_mult))))
    cash = int(st.cash_femto)
    for i in range(n):
        q_i = dq_eff[i]
        op = open_list[i]
        if q_i == 0 or op <= 0:
            continue
        buy = q_i > 0
        adv_m = int(exec_view.adv_micro_exec[i])
        sig_i = int(sig_arr[i])
        ap = compute_ow2_alpha_q64_exact(op, adv_m, sig_i, lam_p)
        at = compute_ow2_alpha_q64_exact(op, adv_m, sig_i, lam_t)
        hp = int(st.ow_perm_q32[i])
        ht = int(st.ow_trans_q32[i])
        pq = op * q_i
        vp = max(-v_lim, min(v_lim, hp * den_fb + ap * pq))
        vt = max(-v_lim, min(v_lim, ht * den_fb + at * pq))
        zp = trunc0_div_int(vp, den_fb)
        zt = trunc0_div_int(vt, den_fb)
        ep = _adverse_div_int(vp, den_fb, buy=buy)
        et = _adverse_div_int(vt, den_fb, buy=buy)
        ow_shift = _adverse_div_int(op * (ap * ep + at * et), Q96_ONE, buy=buy)
        ow_px = max(1, min(OW2_MAX_I64, op + ow_shift))
        ow_work = q_i * (ow_px - op)
        # Clamp-consistent `OW2` pullback (`verify_ow_mode2_commit2_blueprint.py:106-116`)
        old_e = hp * hp + ht * ht
        cap_c = 2 * ow_work * Q64_ONE
        if FEMTO_SCALE * (zp * zp + zt * zt - old_e) > cap_c:
            dx = zp - hp
            dy = zt - ht
            aa = dx * dx + dy * dy
            if aa > 0:
                bb = OW2_PULLBACK_DEN * (dx * hp + dy * ht)
                cc = (cap_c * OW2_PULLBACK_DEN * OW2_PULLBACK_DEN) // FEMTO_SCALE
                disc = bb * bb + aa * cc
                if disc < 0:
                    raise Wave4IntegrityError(f"OW2_E1_INFEASIBLE_DISCRIMINANT at asset={i}")
                m_val = max(0, min(OW2_PULLBACK_DEN, (math.isqrt(disc) - bb) // aa))
                zp = trunc0_div_int(OW2_PULLBACK_DEN * hp + dx * m_val, OW2_PULLBACK_DEN)
                zt = trunc0_div_int(OW2_PULLBACK_DEN * ht + dy * m_val, OW2_PULLBACK_DEN)
        # Unconditional fail-closed `E1` Gatheral energy inequality (`U:386`!)
        new_e = zp * zp + zt * zt
        if FEMTO_SCALE * (new_e - old_e) > cap_c:
            raise Wave4IntegrityError(f"OW2_E1_ENERGY_VIOLATION at asset={i}")
        # Exact rational/ppb adverse integer ceiling spread ticks (`P1-03`: 0 binary bloat!)
        if spr_ppb_arr is not None:
            spr_frac = Fraction(int(spr_ppb_arr[i]), 1_000_000_000) * cost_frac
        else:
            spr_frac = Fraction(Decimal(str(float(spr_arr[i])))) * cost_frac
        spread_ticks = _adverse_div_int(op * spr_frac.numerator, spr_frac.denominator, buy=True)
        exec_px = ow_px + (spread_ticks if buy else -spread_ticks)
        if exec_px < 1:
            raise Wave4IntegrityError(f"EXEC_PX_BELOW_ONE_TICK at asset={i}: {exec_px}")
        notional = q_i * exec_px
        fee = (abs(notional) * round(float(fee_ppb) * float(spec.cost_mult))) // 1_000_000_000
        new_qty = int(st.qty_micro[i]) + q_i
        if spec.portfolio_mode == "long_only" and q_i < 0 and new_qty < 0:
            raise Wave4IntegrityError(
                f"LONG_ONLY_SHORT_SALE_FORBIDDEN (T6-A-P0-01) at asset={i}: new_qty={new_qty}"
            )
        if (
            not (-(1 << 63) <= new_qty <= OW2_MAX_I64)
            or not (-(1 << 63) <= zp <= OW2_MAX_I64)
            or not (-(1 << 63) <= zt <= OW2_MAX_I64)
        ):
            raise OverflowError(f"SIM_STATE_INT64_OVERFLOW at asset={i}")
        cash -= notional + fee
        total_fees_femto += fee
        q_exec[i] = q_i
        exec_px_used[i] = exec_px
        st.qty_micro[i] = new_qty
        st.ow_perm_q32[i] = zp
        st.ow_trans_q32[i] = zt
        gross_notional_femto += abs(notional)

    delist_arr = exec_view.delist_recovery_px_i64
    settle_px = [0] * n
    mtm = 0
    for i in range(n):
        if delist_arr is not None and int(delist_arr[i]) >= 0:
            dpx = int(delist_arr[i])
            settle_px[i] = dpx
            qty_now = int(st.qty_micro[i])
            if qty_now != 0:
                cash += qty_now * dpx
                st.qty_micro[i] = 0
            last_marks[i] = dpx
        else:
            cl = int(exec_view.close_px_i64[i])
            if cl > 0:
                last_marks[i] = cl
            else:
                # Active halted bar (`close==0`): carry forward last positive mark (`T5-R2-P0-09`)!
                carried = int(last_marks[i]) if int(last_marks[i]) > 0 else open_list[i]
                cl = carried
                if cl > 0:
                    last_marks[i] = cl
            settle_px[i] = cl
            mtm += int(st.qty_micro[i]) * cl
    nav_close = cash + mtm
    st.cash_femto = cash
    st.peak_nav_femto = max(st.peak_nav_femto, nav_close)
    st.last_valid_mark_px_i64 = last_marks
    st.last_exec_day_int = int(exec_view.exec_day_int)
    residual = compute_dual_ledger_0femto_residual(
        cash_open_femto=cash_0,
        qty_open_micro=q_0,
        open_px_i64=open_mark_list,
        settle_px_i64=settle_px,
        qty_exec_micro=q_exec,
        exec_px_i64=exec_px_used,
        total_fees_femto=total_fees_femto,
        nav_close_femto=nav_close,
    )
    if residual != 0:
        raise Wave4IntegrityError(f"NONZERO_FEMTO_ACCOUNTING_RESIDUAL: {residual}")
    return st, int(nav_close), int(residual), int(gross_notional_femto)
