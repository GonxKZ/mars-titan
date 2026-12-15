"""Wave 3E Phase-2 SFT Calibration, Zero-Forgetting SSL->SFT->RL & 100%-Universe Abstention.

Implements all four Wave 3E pillars strictly standalone per canonical family (`F1..F5`, `#419`),
strict IEEE-754 FP32/FP64 (`#1934`, zero FP16/BF16/FP8/TF32), strict Mode-A discovery seals
(`TRAIN <= 17149`, `DEV 17150..18627`; zero Mode B `>= 19723`, zero EVAL `> 18627`, zero Reserve
`13149..14609`), and exact `0-ULP` passthrough (`0` params / `0` buffers / `0` RNG draws) when
`enabled=False`:

- **Pillar 3E-1 (`MultiHorizonPythagoreanOrthoLossA3E`, `MultiHorizonCoherentProperLoss3E`,
  `CausalFP2ParamCalibrator3E`):** Multi-horizon (`1, 5, 10, 21` d) FM-8-isolated Kish-weighted
  (`90/10` Core/Tail) Pythagorean orthogonal Channel-A exact MSE (zero rank-1 market-shock trunk
  gradient), exact Gasthaus (2019) analytical piecewise-linear continuous `CRPS_PL` with exact
  `w_pl` mean anchoring (`0.00%` crossing, `0-XOR` detached, optional `0.70` cross-horizon scale
  floor), Kish-weighted right-censored 5-outcome `FP-CAL-V2` competing-risks NLL, and 2-scalar
  `(T_fp, b_surv)` FP64 Newton `cal_stage2` recalibrator with dual NLL+Brier3 acceptance gate.
- **Pillar 3E-2 (`CleanTwoPhaseLPFTDriver3E`, `DiagonalFisherL2SPAnchor3E`,
  `FrozenSFTPredictorGuard3E`):** Clean 2-phase `LP-FT` (`opt_lp` strictly separate from fresh
  synchronized `opt_a`, killing the Epoch-2 ScheduleFree-Muon unfreeze impulse & WSD clock desync),
  exact `AS6-08` `wd_muon = wd / muon_lr_scale`, zero-sync `torch._foreach_norm` split gradient
  clipping (`trunk=2.0 / readout=0.5`), `10%` trunk warmup + `WSD 1-sqrt` cooldown + lag-free
  `BEMA-Tail` iterate averaging, decoupled post-step `torch._foreach_*` Decaying Diagonal-Fisher
  `L2-SP` (`F in [0.1, 10.0]`, `lambda(u) = lambda_0 * (1 - 0.7u)`, unanchored family plasticity
  exemptions), and cryptographic SHA-256 frozen-predictor boundary across Phase-2 -> Phase-3 RL.
- **Pillar 3E-3 (`Lag2DtACIQuantileConformal3E`, `Proper100PctEpistemicAbstention3E`):** Lag-2
  delayed-feedback `K=5` Gibbs-Candes (2024) `DtACI` (`Gamma = (0.005, 0.015, 0.05, 0.12, 0.25)`,
  fading `sigma_fade=0.02`, `SEAL-04` `0-ULP` Core/Tail isolation, strict `np.bool_` guard before
  clock advance, FIFO `lag >= 2` maturity ring, exact single-`eta` parity when `use_dtaci=False`)
  and `100%`-universe vol-orthogonal epistemic abstention (OOF `(1, log_sigma, log_liq, coverage)`
  residualizer + White `t >= 1.96` + chronological split-half + `#842 Law 5` dual `AURC` gate ->
  continuous prior shrinkage & exposure dampener over `100%` eligible universe & calendar days).
- **Pillar 3E-4 (`Wave3EFamilySFTRecipe`, `get_wave3e_family_sft_recipe`,
  `build_wave3e_family_optimizer_groups`):** Standalone per-family (`F1..F5`) Phase-2 SFT
  hyperparameter & explicit `INV-156/157` + `AS6-08` optimizer group builders.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# =============================================================================
# 0. Canonical Constants, Seals, Precision & Shape/Mask/FM-8 Guards
# =============================================================================

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
QUANTILE_LEVELS_9: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
HORIZON_DAYS_4: tuple[int, ...] = (1, 5, 10, 21)
HORIZON_WEIGHTS_DEFAULT_4: tuple[float, ...] = (1.00, 0.35, 0.25, 0.20)
DTACI_GAMMA_GRID_5: tuple[float, ...] = (0.005, 0.015, 0.050, 0.120, 0.250)

MIN_VALID_EPOCH_DAY: int = -16071  # 1926-01-01 UTC (DS1 lower bound)
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14 UTC
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 UTC (strict Mode-A upper bound)
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 UTC (STRICTLY FORBIDDEN)
RESERVE_START_DAY: int = 13149  # 2006-01-01 UTC (STRICTLY FORBIDDEN)
RESERVE_END_DAY: int = 14609  # 2009-12-31 UTC (STRICTLY FORBIDDEN)

FP_OUTCOME_SURVIVE: int = 0
FP_OUTCOME_UP_HIT: int = 1
FP_OUTCOME_DOWN_HIT: int = 2
FP_OUTCOME_AMBIGUOUS: int = 3
FP_OUTCOME_RIGHT_CENSORED: int = 4

_EPOCH_ORIGIN = date(1970, 1, 1)


class SealViolationError(RuntimeError):
    """Raised when Mode-A, Reserve, EVAL, Mode-B, or frozen-predictor immutability seals fail."""


class CausalityViolationError(RuntimeError):
    """Raised when lag >= 2 maturity, monotonicity, or causal feedback invariants are violated."""


def validate_standalone_family(family: str) -> str:
    """Enforce `#419` strict single canonical family (`F1..F5`); reject blends/ensembles."""
    if not isinstance(family, str) or family not in CANONICAL_FAMILIES:
        raise ValueError(
            f"STANDALONE_FAMILY_VIOLATION (#419): expected one of {CANONICAL_FAMILIES}, "
            f"got {family!r}"
        )
    return family


def _validate_discovery_cap(max_allowed_day: int, label: str = "max_allowed_day") -> int:
    """Validate an epoch-day discovery cap (blocks bool/float, pre-DS1, Reserve, EVAL, Mode B)."""
    if isinstance(max_allowed_day, bool) or not isinstance(max_allowed_day, (int, np.integer)):
        raise TypeError(f"{label}: max_allowed_day must be int, got {type(max_allowed_day)}")
    cap = int(max_allowed_day)
    if cap < MIN_VALID_EPOCH_DAY:
        raise SealViolationError(
            f"{label}: PRE_DS1_CAP_VIOLATION max_allowed_day={cap} < {MIN_VALID_EPOCH_DAY}"
        )
    if cap >= MODE_B_EPOCH_DAY or cap > DEV_END_EPOCH_DAY:
        raise SealViolationError(
            f"{label}: INVALID_DISCOVERY_CAP max_allowed_day={cap} > DEV_END={DEV_END_EPOCH_DAY}"
        )
    if RESERVE_START_DAY <= cap <= RESERVE_END_DAY:
        raise SealViolationError(
            f"{label}: RESERVE_CAP_VIOLATION max_allowed_day={cap} in "
            f"[{RESERVE_START_DAY}, {RESERVE_END_DAY}]"
        )
    return cap


def assert_discovery_day_sealed(
    day: int,
    *,
    label: str = "discovery_day",
    max_allowed_day: int = DEV_END_EPOCH_DAY,
) -> int:
    """Enforce strict Mode-A epoch-day seals (blocks Mode B, EVAL, Reserve, and non-ints)."""
    if isinstance(day, bool) or not isinstance(day, (int, np.integer)):
        raise TypeError(f"{label}: expected integer epoch day, got {type(day).__name__}")
    d = int(day)
    cap = _validate_discovery_cap(max_allowed_day, label)
    if d < MIN_VALID_EPOCH_DAY:
        raise SealViolationError(
            f"{label}: PRE_DS1_EPOCH_DAY_VIOLATION day={d} < {MIN_VALID_EPOCH_DAY}"
        )
    if d >= MODE_B_EPOCH_DAY:
        raise SealViolationError(
            f"{label}: MODE_B_VIOLATION day={d} >= {MODE_B_EPOCH_DAY} (2024-01-01 UTC)"
        )
    if d > DEV_END_EPOCH_DAY:
        raise SealViolationError(
            f"{label}: EVAL_SEAL_VIOLATION day={d} > DEV_END={DEV_END_EPOCH_DAY}"
        )
    if RESERVE_START_DAY <= d <= RESERVE_END_DAY:
        raise SealViolationError(
            f"{label}: RESERVE_SEAL_VIOLATION day={d} in [{RESERVE_START_DAY}, {RESERVE_END_DAY}]"
        )
    if d > cap:
        raise SealViolationError(f"{label}: CAP_VIOLATION day={d} > max_allowed_day={cap}")
    return d


def _validate_and_gate_mat_days_h(
    mat_days_h: Sequence[int] | None,
    n_horizons: int,
    actual_train_end_day: int | None,
    label: str,
) -> tuple[bool, ...]:
    """Validate `actual_train_end_day` & per-horizon `mat_days_h` BEFORE any OFF early return."""
    cap_day = (
        DEV_END_EPOCH_DAY
        if actual_train_end_day is None
        else assert_discovery_day_sealed(
            actual_train_end_day, label=f"{label}.actual_train_end_day"
        )
    )
    if mat_days_h is None:
        return (True,) * n_horizons
    if len(mat_days_h) != n_horizons:
        raise ValueError(f"mat_days_h must have length {n_horizons}, got {len(mat_days_h)}")
    mature_flags: list[bool] = []
    for h_idx, raw_m_d in enumerate(mat_days_h):
        if isinstance(raw_m_d, bool) or not isinstance(raw_m_d, (int, np.integer)):
            raise TypeError(f"mat_days_h[{h_idx}] must be int, got {type(raw_m_d).__name__}")
        m_d = int(raw_m_d)
        if m_d < MIN_VALID_EPOCH_DAY:
            raise SealViolationError(f"PRE_DS1_MAT_DAY_VIOLATION: mat_days_h[{h_idx}]={m_d}")
        if m_d >= MODE_B_EPOCH_DAY:
            raise SealViolationError(f"MODE_B_MAT_DAY_VIOLATION: mat_days_h[{h_idx}]={m_d}")
        if RESERVE_START_DAY <= m_d <= RESERVE_END_DAY:
            raise SealViolationError(f"RESERVE_MAT_DAY_VIOLATION: mat_days_h[{h_idx}]={m_d}")
        mature_flags.append(m_d <= cap_day)
    return tuple(mature_flags)


def _validate_and_gate_mat_day(
    mat_day: int | None,
    actual_train_end_day: int | None,
    label: str,
) -> bool:
    """Validate scalar `mat_day` & `actual_train_end_day` BEFORE any OFF early return."""
    cap_day = (
        DEV_END_EPOCH_DAY
        if actual_train_end_day is None
        else assert_discovery_day_sealed(
            actual_train_end_day, label=f"{label}.actual_train_end_day"
        )
    )
    if mat_day is None:
        return True
    if isinstance(mat_day, bool) or not isinstance(mat_day, (int, np.integer)):
        raise TypeError(f"mat_day must be int, got {type(mat_day).__name__}")
    m_d = int(mat_day)
    if m_d < MIN_VALID_EPOCH_DAY:
        raise SealViolationError(f"PRE_DS1_MAT_DAY_VIOLATION: mat_day={m_d}")
    if m_d >= MODE_B_EPOCH_DAY:
        raise SealViolationError(f"MODE_B_MAT_DAY_VIOLATION: mat_day={m_d}")
    if RESERVE_START_DAY <= m_d <= RESERVE_END_DAY:
        raise SealViolationError(f"RESERVE_MAT_DAY_VIOLATION: mat_day={m_d}")
    return m_d <= cap_day


def _validate_np_fm8_pids(
    fm8_partition_ids: np.ndarray | None,
    n: int,
    active_fm8_codes: tuple[int, ...],
) -> np.ndarray | None:
    """Strictly validate optional NumPy `fm8_partition_ids` BEFORE any OFF early return."""
    if fm8_partition_ids is None:
        return None
    pid = _require_safe_np_int64_1d(fm8_partition_ids, n, "fm8_partition_ids")
    legal = np.isin(pid, np.asarray(active_fm8_codes, dtype=np.int64))
    if np.any((pid >= 0) & (~legal)):
        raise ValueError(
            f"ILLEGAL_FM8_PARTITION_CODE: non-negative pids must be in {active_fm8_codes}"
        )
    return pid


def reject_low_precision_dtype(t: Tensor, name: str) -> None:
    """Strict `#1934` IEEE-754 FP32/FP64 gate: rejects FP16, BF16, FP8, complex, int, and bool."""
    if not isinstance(t, Tensor):
        raise TypeError(f"{name}: expected torch.Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"PRECISION_SEAL_VIOLATION (#1934): {name} must be float32 or float64, got {t.dtype}"
        )


def validate_fm8_codes(active_fm8_codes: Sequence[int] | None) -> tuple[int, ...]:
    """Validate non-empty unique subset of canonical 9 FM-8 partition codes."""
    if active_fm8_codes is None:
        return FM8_LEGAL_CODES
    out: list[int] = []
    seen: set[int] = set()
    for raw in active_fm8_codes:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise TypeError(f"FM8_CODE_TYPE_ERROR: expected int, got {type(raw).__name__}")
        c = int(raw)
        if c not in FM8_LEGAL_CODES:
            raise ValueError(f"ILLEGAL_FM8_CODE: {c} not in canonical {FM8_LEGAL_CODES}")
        if c in seen:
            raise ValueError(f"DUPLICATE_FM8_CODE: {c}")
        seen.add(c)
        out.append(c)
    if not out:
        raise ValueError("EMPTY_FM8_CODES: active_fm8_codes must be non-empty")
    return tuple(out)


def _resolve_valid_1d(
    n_rows: int,
    device: torch.device,
    valid_mask: Tensor | None,
    *,
    name: str = "valid_mask",
) -> Tensor:
    """Resolve strict 1-D `(N,)` `torch.bool` mask (rejects float/int/2-D to kill NaN->True)."""
    if valid_mask is None:
        return torch.ones((n_rows,), device=device, dtype=torch.bool)
    if not isinstance(valid_mask, Tensor):
        raise TypeError(f"{name}: expected torch.Tensor, got {type(valid_mask).__name__}")
    if valid_mask.dtype != torch.bool:
        raise TypeError(
            f"{name}: STRICT_BOOL_MASK_VIOLATION expected torch.bool, got {valid_mask.dtype}"
        )
    if valid_mask.ndim != 1 or int(valid_mask.shape[0]) != n_rows:
        raise ValueError(
            f"{name}: SHAPE_MISMATCH expected ({n_rows},), got {tuple(valid_mask.shape)}"
        )
    return valid_mask.to(device=device)


def _resolve_valid_2d_nh(
    n_rows: int,
    n_horizons: int,
    device: torch.device,
    valid_mask: Tensor | None,
    *,
    name: str = "valid_mask",
) -> Tensor:
    """Resolve strict `torch.bool` mask of shape `(N,)` or `(N, H)` into `(N, H)`."""
    if valid_mask is None:
        return torch.ones((n_rows, n_horizons), device=device, dtype=torch.bool)
    if not isinstance(valid_mask, Tensor):
        raise TypeError(f"{name}: expected torch.Tensor, got {type(valid_mask).__name__}")
    if valid_mask.dtype != torch.bool:
        raise TypeError(
            f"{name}: STRICT_BOOL_MASK_VIOLATION expected torch.bool, got {valid_mask.dtype}"
        )
    if valid_mask.ndim == 1 and int(valid_mask.shape[0]) == n_rows:
        return valid_mask.to(device=device).unsqueeze(-1).expand(n_rows, n_horizons)
    if valid_mask.ndim == 2 and tuple(valid_mask.shape) == (n_rows, n_horizons):
        return valid_mask.to(device=device)
    raise ValueError(
        f"{name}: SHAPE_MISMATCH expected ({n_rows},) or ({n_rows}, {n_horizons}), "
        f"got {tuple(valid_mask.shape)}"
    )


_UINT64_DTYPES: tuple[Any, ...] = tuple(
    dt for dt in (getattr(torch, "uint64", None), np.uint64, np.dtype(np.uint64)) if dt is not None
)


def _require_strict_bool_flag(val: Any, name: str) -> bool:
    """Enforce exact Python `bool` flag (`T11-B-P0-03`: blocks `\"False\"`, `np.nan`, ints)."""
    if type(val) is not bool:
        raise TypeError(
            f"{name}: STRICT_BOOL_FLAG_VIOLATION expected bool, got {type(val).__name__}"
        )
    return val


def _normalize_positive_weights_np_fp64(w: np.ndarray) -> np.ndarray:
    """Exact scale-invariant FP64 positive weight normalization (`1e-300..1e307`, `T11-B-P0-05`)."""
    w64 = np.asarray(w, dtype=np.float64)
    if w64.size == 0:
        return np.zeros_like(w64)
    w_pos = np.where(np.isfinite(w64) & (w64 > 0.0), w64, 0.0)
    w_max = float(np.max(w_pos))
    if w_max <= 0.0 or not math.isfinite(w_max):
        return np.zeros_like(w_pos)
    w_s = w_pos / w_max
    return w_s / float(np.sum(w_s))


def _normalize_positive_weights_torch_fp64(w_p: Tensor) -> tuple[Tensor, Tensor]:
    """Zero-sync scale-invariant FP64 partition weight normalization (`T11-B-P0-05`)."""
    if w_p.numel() == 0:
        return torch.zeros_like(w_p), torch.zeros((), device=w_p.device, dtype=torch.bool)
    w_max = w_p.amax()
    has_p = w_max > 0.0
    safe_max = torch.where(has_p, w_max, torch.ones_like(w_max))
    w_s = torch.where(has_p, w_p / safe_max, torch.zeros_like(w_p))
    s_w = w_s.sum()
    w_n = w_s / torch.where(has_p, s_w, torch.ones_like(s_w))
    return w_n, has_p


def _resolve_pid_1d(
    n_rows: int,
    device: torch.device,
    fm8_partition_ids: Tensor | None,
    active_fm8_codes: tuple[int, ...],
) -> tuple[Tensor, tuple[int, ...], Tensor]:
    """Resolve strict integer 1-D `(N,)` FM-8 partition IDs and `legal_pid` (`0` sync in CG)."""
    if fm8_partition_ids is None:
        default_code = int(active_fm8_codes[0])
        return (
            torch.full((n_rows,), default_code, device=device, dtype=torch.int64),
            (default_code,),
            torch.ones((n_rows,), device=device, dtype=torch.bool),
        )
    if not isinstance(fm8_partition_ids, Tensor):
        raise TypeError(
            f"fm8_partition_ids: expected torch.Tensor, got {type(fm8_partition_ids).__name__}"
        )
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != n_rows:
        raise ValueError(
            f"FM8_PID_SHAPE_MISMATCH: expected ({n_rows},), got {tuple(fm8_partition_ids.shape)}"
        )
    if (
        fm8_partition_ids.is_floating_point()
        or fm8_partition_ids.is_complex()
        or fm8_partition_ids.dtype == torch.bool
        or fm8_partition_ids.dtype in _UINT64_DTYPES
    ):
        raise TypeError(
            f"FM8_PID_DTYPE_ERROR: expected signed/small integer tensor (uint64 forbidden), "
            f"got {fm8_partition_ids.dtype}"
        )
    pid = fm8_partition_ids.to(device=device, dtype=torch.int64)
    legal = torch.zeros((n_rows,), device=device, dtype=torch.bool)
    for code in active_fm8_codes:
        legal = legal | (pid == int(code))
    # `#1003 G2`: zero CUDA D2H syncs on both eager CUDA and CUDAGraph capture; fail-closed on CPU.
    if device.type == "cpu":
        illegal_nonneg = (pid >= 0) & (~legal)
        if bool(illegal_nonneg.any()):
            raise ValueError(
                f"ILLEGAL_FM8_PARTITION_CODE: non-negative partition IDs must belong to "
                f"{active_fm8_codes} (use < 0 for masked sentinel rows)"
            )
    return pid, active_fm8_codes, legal


def validate_fm8_partition_ids_strict(
    fm8_partition_ids: Tensor,
    *,
    active_fm8_codes: Sequence[int] | None = None,
) -> Tensor:
    """Explicit segment-boundary fail-closed FM-8 validator (call outside CUDA capture)."""
    codes = validate_fm8_codes(active_fm8_codes)
    if not isinstance(fm8_partition_ids, Tensor):
        raise TypeError("fm8_partition_ids must be a torch.Tensor")
    if fm8_partition_ids.ndim != 1:
        raise ValueError(
            f"FM8_PID_SHAPE_MISMATCH: expected 1-D, got {tuple(fm8_partition_ids.shape)}"
        )
    if (
        fm8_partition_ids.is_floating_point()
        or fm8_partition_ids.is_complex()
        or fm8_partition_ids.dtype == torch.bool
        or fm8_partition_ids.dtype in _UINT64_DTYPES
    ):
        raise TypeError(
            f"FM8_PID_DTYPE_ERROR: expected signed/small integer tensor (uint64 forbidden), "
            f"got {fm8_partition_ids.dtype}"
        )
    pid = fm8_partition_ids.to(dtype=torch.int64)
    legal = torch.zeros_like(pid, dtype=torch.bool)
    for code in codes:
        legal = legal | (pid == int(code))
    if bool(((pid >= 0) & (~legal)).any().cpu()):
        raise ValueError(
            f"ILLEGAL_FM8_PARTITION_CODE: non-negative partition IDs must belong to {codes}"
        )
    return pid


def _canonicalize_closed_tree(
    obj: Any,
    name: str,
    *,
    mode: str = "fp",
    _depth: int = 0,
) -> Any:
    """Closed concrete-type allowlist & single canonical materialization (`T11-B-P0-01`).

    Strictly forbids protocol-discrepancy wrappers (`__array__`, `__array_interface__`,
    `__array_struct__`, `__buffer__`, `memoryview`, `list`/`UserList` subclasses, `array.array`,
    `bytearray`, `ctypes`) so validated values are mathematically identical to `np.asarray` input!
    """
    if _depth > 8:
        raise TypeError(f"{name}: CONTAINER_NESTING_TOO_DEEP")
    if isinstance(obj, np.ma.MaskedArray):
        raise TypeError(f"{name}: MASKED_ARRAY_FORBIDDEN")
    if isinstance(obj, memoryview):
        raise TypeError(f"{name}: MEMORYVIEW_FORBIDDEN")
    obj_t = type(obj)
    if obj_t is np.ndarray:
        if obj.dtype == object:
            if obj.ndim == 0:
                return _canonicalize_closed_tree(obj.item(), name, mode=mode, _depth=_depth + 1)
            return [
                _canonicalize_closed_tree(elem, name, mode=mode, _depth=_depth + 1) for elem in obj
            ]
        if mode == "bool":
            if obj.dtype != np.bool_:
                raise TypeError(
                    f"{name}: STRICT_BOOL_MASK_VIOLATION expected bool, got {obj.dtype}"
                )
        elif mode == "fp":
            if obj.dtype == np.bool_:
                raise TypeError(f"{name}: STRICT_NONBOOL_VIOLATION bool ndarray forbidden")
            if obj.dtype not in (np.float32, np.float64):
                raise TypeError(
                    f"PRECISION_SEAL_VIOLATION (#1934): {name} must be float32/float64, "
                    f"got {obj.dtype}"
                )
        else:
            if obj.dtype == np.bool_:
                raise TypeError(f"{name}: STRICT_NONBOOL_VIOLATION bool ndarray forbidden")
            if obj.dtype.kind not in ("i", "u"):
                raise TypeError(f"{name}: expected integer ndarray, got {obj.dtype}")
        return obj
    if obj_t is torch.Tensor:
        if mode == "bool":
            if obj.dtype != torch.bool:
                raise TypeError(
                    f"{name}: STRICT_BOOL_MASK_VIOLATION expected bool, got {obj.dtype}"
                )
        elif mode == "fp":
            reject_low_precision_dtype(obj, name)
        else:
            if (
                obj.is_floating_point()
                or obj.is_complex()
                or obj.dtype == torch.bool
                or obj.dtype in _UINT64_DTYPES
            ):
                raise TypeError(f"{name}: expected integer tensor, got {obj.dtype}")
        return obj.detach().cpu().numpy()
    if obj_t in (list, tuple, deque):
        return [_canonicalize_closed_tree(elem, name, mode=mode, _depth=_depth + 1) for elem in obj]
    if obj_t is range:
        if mode == "bool":
            raise TypeError(f"{name}: STRICT_BOOL_MASK_VIOLATION range forbidden")
        if mode == "fp":
            raise TypeError(f"PRECISION_SEAL_VIOLATION (#1934): {name} range forbidden")
        return list(obj)
    if mode == "bool":
        if obj_t in (bool, np.bool_):
            return bool(obj)
        raise TypeError(
            f"{name}: STRICT_BOOL_MASK_VIOLATION / UNSUPPORTED_CONTAINER_TYPE ({obj_t.__name__})"
        )
    if obj_t in (bool, np.bool_):
        raise TypeError(f"{name}: STRICT_NONBOOL_VIOLATION bool element forbidden")
    if mode == "fp":
        if obj_t in (float, int, np.float32, np.float64):
            return obj
        if isinstance(obj, np.integer) and obj_t is not np.bool_:
            return obj
        if isinstance(obj, np.floating):
            raise TypeError(
                f"PRECISION_SEAL_VIOLATION (#1934): {name} float leaf must be float32/float64, "
                f"got {obj.dtype}"
            )
        if isinstance(obj, (complex, np.complexfloating)):
            raise TypeError(
                f"PRECISION_SEAL_VIOLATION (#1934): {name} complex leaf ({obj_t.__name__})"
            )
        raise TypeError(
            f"PRECISION_SEAL_VIOLATION (#1934): {name} UNSUPPORTED_CONTAINER_TYPE "
            f"({obj_t.__name__})"
        )
    if obj_t is int or (isinstance(obj, np.integer) and obj_t is not np.bool_):
        return obj
    raise TypeError(f"{name}: UNSUPPORTED_CONTAINER_TYPE expected integer, got {obj_t.__name__}")


def _reject_nested_masked_and_bool(
    obj: Any,
    name: str,
    *,
    mode: str = "fp",
    _depth: int = 0,
) -> None:
    """Validate via closed concrete-type allowlist (`T11-B-P0-01`)."""
    _ = _canonicalize_closed_tree(obj, name, mode=mode, _depth=_depth)


def _reject_python_bool_in_tree(obj: Any, name: str) -> None:
    """Recursively block `MaskedArray`, Python `bool`, `np.bool_`, and custom wrappers."""
    _ = _canonicalize_closed_tree(obj, name, mode="fp")


def _require_nonbool_int(val: Any, name: str) -> int:
    """Enforce scalar non-bool integer (blocks `True`/`False`, floats, and strings)."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name}: expected non-bool integer, got {type(val).__name__}")
    return int(val)


def _require_strict_np_bool_1d(arr: Any, n: int, name: str) -> np.ndarray:
    """Enforce exact 1-D `(n,)` `np.bool_` array via closed concrete-type allowlist."""
    canon = _canonicalize_closed_tree(arr, name, mode="bool")
    raw = np.asarray(canon)
    if raw.dtype != np.bool_:
        raise TypeError(f"{name}: STRICT_BOOL_MASK_VIOLATION expected bool, got {raw.dtype}")
    if raw.ndim != 1 or raw.shape != (n,):
        raise ValueError(f"{name}: SHAPE_MISMATCH expected ({n},), got {raw.shape}")
    return raw


def _require_safe_np_fp_array(arr: Any, name: str) -> np.ndarray:
    """Enforce `#1934` FP32/FP64 NumPy array via closed concrete-type allowlist."""
    canon = _canonicalize_closed_tree(arr, name, mode="fp")
    raw = np.asarray(canon)
    if raw.dtype not in (np.float32, np.float64):
        raise TypeError(
            f"PRECISION_SEAL_VIOLATION (#1934): {name} must be float32/float64, got {raw.dtype}"
        )
    return raw


def _require_safe_np_fp_1d(arr: Any, n: int, name: str) -> np.ndarray:
    """Enforce exact 1-D `(n,)` `#1934` FP32/FP64 array via closed concrete-type allowlist."""
    raw = _require_safe_np_fp_array(arr, name)
    if raw.ndim != 1 or raw.shape != (n,):
        raise ValueError(f"{name}: SHAPE_MISMATCH expected ({n},), got {raw.shape}")
    return raw


def _require_safe_np_int64_1d(arr: Any, n: int, name: str) -> np.ndarray:
    """Enforce 1-D `(n,)` int array (`T6C-H-P0-01` + `T11-B-P0-01` closed allowlist)."""
    canon = _canonicalize_closed_tree(arr, name, mode="int")
    raw = np.asarray(canon)
    if raw.dtype.kind not in ("i", "u"):
        raise TypeError(f"{name}: expected integer array, got {raw.dtype}")
    if raw.ndim != 1 or raw.shape != (n,):
        raise ValueError(f"{name}: SHAPE_MISMATCH expected ({n},), got {raw.shape}")
    if raw.dtype.kind == "u" and raw.size > 0 and int(raw.max()) > (1 << 63) - 1:
        raise ValueError(f"{name}: UNSIGNED_INT64_OVERFLOW value > 2^63 - 1")
    return raw.astype(np.int64, copy=False)


def _require_safe_np_int64_1d_any_len(arr: Any, name: str) -> np.ndarray:
    """Enforce 1-D arbitrary-length int array (`T6C-H-P0-01` + `T11-B-P0-01` closed allowlist)."""
    canon = _canonicalize_closed_tree(arr, name, mode="int")
    raw = np.asarray(canon)
    if raw.dtype.kind not in ("i", "u"):
        raise TypeError(f"{name}: expected integer array, got {raw.dtype}")
    if raw.ndim != 1:
        raise ValueError(f"{name}: SHAPE_MISMATCH expected 1-D, got {raw.shape}")
    if raw.dtype.kind == "u" and raw.size > 0 and int(raw.max()) > (1 << 63) - 1:
        raise ValueError(f"{name}: UNSIGNED_INT64_OVERFLOW value > 2^63 - 1")
    return raw.astype(np.int64, copy=False)


def _require_finite_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name}: expected real float, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name}: NON_FINITE_HYPERPARAM got {val!r}")
    return fv


def _is_weekday_epoch(day: int) -> bool:
    return (_EPOCH_ORIGIN + timedelta(days=int(day))).weekday() < 5


def _count_weekdays_between(origin_day: int, mat_day: int) -> int:
    """Count weekday trading sessions strictly in `(origin_day, mat_day]`."""
    o = int(origin_day)
    m = int(mat_day)
    if m <= o:
        return 0
    span = m - o
    full_weeks, rem = divmod(span, 7)
    cnt = full_weeks * 5
    start_wd = (_EPOCH_ORIGIN + timedelta(days=o)).weekday()
    for step in range(1, rem + 1):
        if (start_wd + step) % 7 < 5:
            cnt += 1
    return cnt


def compute_piecewise_linear_mean_weights_fp64(
    quantile_levels: Sequence[float] = QUANTILE_LEVELS_9,
) -> np.ndarray:
    """Exact FP64 continuous integral weights `w_pl` so `sum_k w_pl[k] * Q_k == int_0^1 Q(u) du`.

    Matches linear extrapolation on `[0, tau_0]` and `[tau_{K-1}, 1]` (Gasthaus et al., 2019),
    summing identically to `1.0` to machine epsilon (`~1e-16`).
    """
    taus = _require_safe_np_fp_array(quantile_levels, "quantile_levels").astype(
        np.float64, copy=False
    )
    if taus.ndim != 1 or taus.size < 2:
        raise ValueError("quantile_levels must be 1-D with length >= 2")
    if (
        not np.all(np.isfinite(taus))
        or float(taus[0]) <= 0.0
        or float(taus[-1]) >= 1.0
        or not np.all(np.diff(taus) > 0.0)
    ):
        raise ValueError("quantile_levels must be strictly increasing in (0, 1)")
    k = int(taus.size)
    w = np.zeros((k,), dtype=np.float64)
    # Interior trapezoidal segments [tau_j, tau_{j+1}]
    for j in range(k - 1):
        dt = float(taus[j + 1] - taus[j])
        w[j] += 0.5 * dt
        w[j + 1] += 0.5 * dt
    # Left tail [0, tau_0]: Q(u) = Q_0 + ((Q_1 - Q_0)/(tau_1 - tau_0)) * (u - tau_0)
    # int_0^{tau_0} Q(u) du = tau_0 * Q_0 - 0.5 * tau_0^2 / (tau_1 - tau_0) * (Q_1 - Q_0)
    t0 = float(taus[0])
    dt_l = float(taus[1] - taus[0])
    c_l = 0.5 * (t0 * t0) / dt_l
    w[0] += t0 + c_l
    w[1] -= c_l
    # Right tail [tau_{K-1}, 1]: Q(u) = Q_{K-1} + ((Q_{K-1} - Q_{K-2})/dt_r) * (u - tau_{K-1})
    # int_{tau_{K-1}}^1 Q(u) du = r * Q_{K-1} + 0.5 * r^2 / dt_r * (Q_{K-1} - Q_{K-2})
    r = 1.0 - float(taus[-1])
    dt_r = float(taus[-1] - taus[-2])
    c_r = 0.5 * (r * r) / dt_r
    w[-1] += r + c_r
    w[-2] -= c_r
    return w


def pava_project_quantiles_2d_fp64(q: np.ndarray) -> np.ndarray:
    """Exact FP64 Pool-Adjacent-Violators isotonic projection along axis=-1 (`0.00%` crossing)."""
    arr = _require_safe_np_fp_array(q, "q").astype(np.float64, copy=False)
    if arr.ndim != 2:
        raise ValueError(f"pava_project_quantiles_2d_fp64: expected 2-D, got {arr.shape}")
    n_rows, k = arr.shape
    out = arr.copy()
    if k <= 1 or n_rows == 0:
        return out
    for i in range(n_rows):
        row = out[i]
        if not np.all(np.isfinite(row)):
            continue
        if np.all(row[:-1] <= row[1:]):
            continue
        vals: list[float] = []
        cnts: list[int] = []
        for j in range(k):
            v = float(row[j])
            c = 1
            while vals and vals[-1] > v:
                v_prev = vals.pop()
                c_prev = cnts.pop()
                c_tot = c_prev + c
                m_abs = max(abs(v_prev), abs(v))
                if m_abs > 1e150:
                    v = m_abs * ((c_prev * (v_prev / m_abs) + c * (v / m_abs)) / float(c_tot))
                else:
                    v = (v_prev * c_prev + v * c) / float(c_tot)
                c = c_tot
            vals.append(v)
            cnts.append(c)
        pos = 0
        for v, c in zip(vals, cnts, strict=True):
            row[pos : pos + c] = v
            pos += c
    return out


def compute_two_stratum_kish_weights_fp64(
    adv_proxy: Tensor,
    *,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    active_fm8_codes: Sequence[int] | None = None,
    core_frac: float = 0.90,
    core_min_k: int = 64,
    core_max_k: int = 500,
    core_ratio: float = 0.25,
) -> Tensor:
    """Exact per-FM-8 Two-Stratum Kish weights (`Core >= 90%`, `Tail <= 10%`, `0` hot syncs!).

    Zero-sync, `O(N log N)` across `<= 9` canonical partitions, `CUDAGraph`-capturable, and
    strictly `0-ULP` isolated across FM-8 partitions. Invalid rows or rows with non-finite
    `adv_proxy` receive exact weight `0.0`. Within every non-empty partition `p`, valid weights
    sum to `1.0`.
    """
    reject_low_precision_dtype(adv_proxy, "adv_proxy")
    if adv_proxy.ndim != 1:
        raise ValueError(f"adv_proxy must be 1-D (N,), got {tuple(adv_proxy.shape)}")
    if not (0.5 <= float(core_frac) <= 1.0):
        raise ValueError(f"core_frac must be in [0.5, 1.0], got {core_frac}")
    if int(core_min_k) < 1 or int(core_max_k) < int(core_min_k):
        raise ValueError(f"invalid core_min_k={core_min_k}, core_max_k={core_max_k}")
    if not (0.0 < float(core_ratio) <= 1.0):
        raise ValueError(f"core_ratio must be in (0, 1], got {core_ratio}")

    n_rows = int(adv_proxy.shape[0])
    dev = adv_proxy.device
    codes = validate_fm8_codes(active_fm8_codes)
    vm = _resolve_valid_1d(n_rows, dev, valid_mask)
    pid, eff_codes, legal_pid = _resolve_pid_1d(n_rows, dev, fm8_partition_ids, codes)
    if n_rows == 0:
        return torch.zeros((0,), device=dev, dtype=torch.float64)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        adv64 = adv_proxy.detach().to(device=dev, dtype=torch.float64)
        adv_fin = torch.isfinite(adv64)
        base_ok = vm & legal_pid & adv_fin
        adv_clamped = torch.where(
            base_ok, adv64.clamp(min=-1e30, max=1e30), torch.zeros_like(adv64)
        )
        neg_inf = torch.full((n_rows,), -math.inf, device=dev, dtype=torch.float64)
        idx_arange = torch.arange(n_rows, device=dev, dtype=torch.int64)
        w_out = torch.zeros((n_rows,), device=dev, dtype=torch.float64)
        cf = float(core_frac)
        tf = 1.0 - cf

        for code in eff_codes:
            m_p = base_ok & (pid == int(code))
            n_p = m_p.to(dtype=torch.int64).sum()
            # k_core = min(n_p, clamp(floor(n_p * core_ratio), core_min_k, core_max_k))
            k_raw = torch.floor(n_p.to(dtype=torch.float64) * float(core_ratio)).to(
                dtype=torch.int64
            )
            k_core = torch.clamp(k_raw, min=int(core_min_k), max=int(core_max_k))
            k_core = torch.minimum(k_core, n_p)

            # Score non-partition rows as -inf so all m_p rows strictly rank in [0, n_p - 1]
            score_p = torch.where(m_p, adv_clamped, neg_inf)
            order = torch.argsort(score_p, descending=True, stable=True)
            ranks = torch.empty_like(order)
            ranks.scatter_(0, order, idx_arange)

            is_core = m_p & (ranks < k_core)
            is_tail = m_p & (~is_core)

            n_core_f = is_core.to(dtype=torch.float64).sum()
            n_tail_f = is_tail.to(dtype=torch.float64).sum()
            has_tail = n_tail_f > 0.0
            eff_cf = torch.where(
                has_tail,
                torch.full_like(n_core_f, cf),
                torch.ones_like(n_core_f),
            )
            eff_tf = torch.where(
                has_tail,
                torch.full_like(n_tail_f, tf),
                torch.zeros_like(n_tail_f),
            )
            w_core_val = eff_cf / n_core_f.clamp_min(1.0)
            w_tail_val = eff_tf / n_tail_f.clamp_min(1.0)
            w_p = torch.where(
                is_core,
                w_core_val,
                torch.where(is_tail, w_tail_val, torch.zeros_like(adv64)),
            )
            w_out = w_out + w_p
    return w_out


# =============================================================================
# 1. Pillar 3E-1 — Multi-Horizon Coherent Proper Scoring (Ch-A, Ch-B, FP-CAL-V2)
# =============================================================================


def crps_piecewise_linear_exact_fp64(
    quantiles: Tensor,
    targets: Tensor,
    quantile_levels: Sequence[float] = QUANTILE_LEVELS_9,
    *,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Exact Gasthaus (2019) analytical continuous `CRPS_PL` in FP64 (`0` syncs, `0*NaN`-safe).

    Computes `2 * int_0^1 rho_u(y - Q(u)) du` for piecewise-linear `Q(u)` matching
    `compute_piecewise_linear_mean_weights_fp64`. Exact to `~1e-15` including degenerate
    point-mass distributions (`CRPS(delta_c, y) == |y - c|`).
    """
    reject_low_precision_dtype(quantiles, "quantiles")
    reject_low_precision_dtype(targets, "targets")
    if quantiles.ndim < 1 or quantiles.shape[:-1] != targets.shape:
        raise ValueError(
            f"CRPS_SHAPE_MISMATCH: quantiles.shape[:-1]={tuple(quantiles.shape[:-1])} != "
            f"targets.shape={tuple(targets.shape)}"
        )
    taus_np = _require_safe_np_fp_array(quantile_levels, "quantile_levels").astype(
        np.float64, copy=False
    )
    if (
        taus_np.ndim != 1
        or taus_np.size < 2
        or float(taus_np[0]) <= 0.0
        or float(taus_np[-1]) >= 1.0
        or not np.all(np.diff(taus_np) > 0.0)
    ):
        raise ValueError("quantile_levels must be strictly increasing in (0, 1) with len >= 2")
    k = int(taus_np.size)
    if int(quantiles.shape[-1]) != k:
        raise ValueError(f"quantiles last dim ({quantiles.shape[-1]}) != len(taus)={k}")

    dev = quantiles.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        taus = torch.tensor(taus_np, device=dev, dtype=torch.float64)
        q64 = quantiles.to(dtype=torch.float64)
        y64 = targets.to(device=dev, dtype=torch.float64)

        ok = torch.isfinite(q64).all(dim=-1) & torch.isfinite(y64)
        if valid_mask is not None:
            if not isinstance(valid_mask, Tensor) or valid_mask.dtype != torch.bool:
                raise TypeError("valid_mask: STRICT_BOOL_MASK_VIOLATION expected torch.bool tensor")
            vm = valid_mask.to(device=dev)
            if vm.shape == y64.shape:
                ok = ok & vm
            elif vm.ndim == y64.ndim - 1 and vm.shape == y64.shape[:-1]:
                ok = ok & vm.unsqueeze(-1).expand_as(y64)
            else:
                raise ValueError(
                    f"valid_mask shape {tuple(vm.shape)} != targets {tuple(y64.shape)}"
                )

        q_fallback = taus.view(*([1] * y64.ndim), k).expand_as(q64)
        q_safe = torch.where(ok.unsqueeze(-1), q64, q_fallback)
        y_safe = torch.where(ok, y64, torch.zeros_like(y64))

        dt_l = taus[1] - taus[0]
        dt_r = taus[-1] - taus[-2]
        m_l = (q_safe[..., 1] - q_safe[..., 0]) / dt_l
        m_r = (q_safe[..., -1] - q_safe[..., -2]) / dt_r
        q_at_0 = q_safe[..., 0] - m_l * taus[0]
        q_at_1 = q_safe[..., -1] + m_r * (1.0 - taus[-1])

        q_ext = torch.cat([q_at_0.unsqueeze(-1), q_safe, q_at_1.unsqueeze(-1)], dim=-1)
        zero_t = torch.zeros((1,), device=dev, dtype=torch.float64)
        one_t = torch.ones((1,), device=dev, dtype=torch.float64)
        u_ext = torch.cat([zero_t, taus, one_t], dim=0)

        u0 = u_ext[:-1]
        u1 = u_ext[1:]
        du = u1 - u0
        q0 = q_ext[..., :-1]
        q1 = q_ext[..., 1:]
        dq_raw = q1 - q0
        dq_safe = dq_raw.clamp_min(1e-15)
        slope_raw = dq_raw / du
        slope_safe = dq_safe / du
        y_col = y_safe.unsqueeze(-1)

        u_star = (u0 + (y_col - q0) / slope_safe).clamp(min=u0, max=u1)

        def _q_at(u_val: Tensor) -> Tensor:
            return q0 + slope_raw * (u_val - u0)

        len_pos = u_star - u0
        u_mid_pos = 0.5 * (u0 + u_star)
        fp_a = 2.0 * u0 * (y_col - _q_at(u0))
        fp_m = 2.0 * u_mid_pos * (y_col - _q_at(u_mid_pos))
        fp_b = 2.0 * u_star * (y_col - _q_at(u_star))
        int_pos = (len_pos / 6.0) * (fp_a + 4.0 * fp_m + fp_b)

        len_neg = u1 - u_star
        u_mid_neg = 0.5 * (u_star + u1)
        fn_a = 2.0 * (1.0 - u_star) * (_q_at(u_star) - y_col)
        fn_m = 2.0 * (1.0 - u_mid_neg) * (_q_at(u_mid_neg) - y_col)
        fn_b = 2.0 * (1.0 - u1) * (_q_at(u1) - y_col)
        int_neg = (len_neg / 6.0) * (fn_a + 4.0 * fn_m + fn_b)

        crps = (int_pos + int_neg).sum(dim=-1).clamp_min(0.0)
        return torch.where(ok, crps, torch.zeros_like(crps))


def compose_location_coherent_quantiles_fp64(
    mu_a: Tensor,
    raw_gaps: Tensor,
    raw_log_sigma: Tensor,
    *,
    valid_mask: Tensor | None = None,
    quantile_levels: Sequence[float] = QUANTILE_LEVELS_9,
    min_gap: float = 1e-4,
    sigma_min: float = 1e-4,
    sigma_max: float = 20.0,
    cross_horizon_scale_floor: float = 0.70,
    detach_mu_a: bool = True,
    enabled: bool = True,
) -> dict[str, Tensor]:
    """Compose strictly non-crossing, exact `w_pl`-mean-coherent quantiles `[N, H, K]`.

    Properties:
      - `Q_{i,h,k+1} - Q_{i,h,k} >= sigma_{i,h} * min_gap > 0` (`0.00%` crossing!).
      - Exact continuous integral `sum_k w_pl[k] * Q_{i,h,k} == mu_a_{i,h}` to `~1e-15`.
      - When `detach_mu_a=True`, strict `0-XOR` gradient isolation from Channel-A trunk.
      - Optional smooth causal dispersion floor `sigma_h >= cross_horizon_scale_floor * sigma_{h-1}`
        (`0.70` default, permitting up to `30%` multi-day mean reversion without rigid `sqrt(h)`).
      - When `enabled=False`, bit-exact `0-ULP` passthrough (preserving `-0.0`).
      - On `valid_mask=False` rows, bit-exact `-0.0` preservation on `mu_a`!
    """
    _ = _require_strict_bool_flag(detach_mu_a, "detach_mu_a")
    _ = _require_strict_bool_flag(enabled, "enabled")
    reject_low_precision_dtype(mu_a, "mu_a")
    reject_low_precision_dtype(raw_gaps, "raw_gaps")
    reject_low_precision_dtype(raw_log_sigma, "raw_log_sigma")
    if mu_a.ndim != 2 or raw_log_sigma.shape != mu_a.shape:
        raise ValueError(
            f"COHERENT_Q_SHAPE_MISMATCH: mu_a={tuple(mu_a.shape)}, "
            f"raw_log_sigma={tuple(raw_log_sigma.shape)}"
        )
    w_pl_np = compute_piecewise_linear_mean_weights_fp64(quantile_levels)
    k = int(w_pl_np.size)
    n_rows, n_h = int(mu_a.shape[0]), int(mu_a.shape[1])
    if raw_gaps.ndim != 3 or tuple(raw_gaps.shape) != (n_rows, n_h, k - 1):
        raise ValueError(
            f"raw_gaps must have shape ({n_rows}, {n_h}, {k - 1}), got {tuple(raw_gaps.shape)}"
        )
    if not (0.0 <= float(cross_horizon_scale_floor) < 1.0):
        raise ValueError(
            f"cross_horizon_scale_floor must be in [0, 1), got {cross_horizon_scale_floor}"
        )
    if float(min_gap) <= 0.0 or float(sigma_min) <= 0.0 or float(sigma_max) <= float(sigma_min):
        raise ValueError("min_gap, sigma_min must be > 0 and sigma_max > sigma_min")

    dev = mu_a.device
    out_dtype = mu_a.dtype
    vm_nh = _resolve_valid_2d_nh(n_rows, n_h, dev, valid_mask)
    if not enabled:
        return {
            "quantiles": mu_a.unsqueeze(-1).expand(n_rows, n_h, k),
            "mu_a_passthrough": mu_a,
            "sigma": torch.ones_like(mu_a),
            "valid_nh": vm_nh,
        }

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        taus_np = _require_safe_np_fp_array(quantile_levels, "quantile_levels").astype(
            np.float64, copy=False
        )
        g_base_np = np.diff(taus_np) * 4.0  # O(1) strictly positive knot-spacing base
        g_base = torch.tensor(g_base_np, device=dev, dtype=torch.float64).view(1, 1, k - 1)
        w_pl = torch.tensor(w_pl_np, device=dev, dtype=torch.float64).view(1, 1, k)

        mu64_raw = (mu_a.detach() if detach_mu_a else mu_a).to(dtype=torch.float64)
        gaps64 = raw_gaps.to(device=dev, dtype=torch.float64)
        ls64 = raw_log_sigma.to(device=dev, dtype=torch.float64)

        ok = (
            vm_nh
            & torch.isfinite(mu64_raw)
            & torch.isfinite(ls64)
            & torch.isfinite(gaps64).all(dim=-1)
        )
        mu_s = torch.where(ok, mu64_raw, torch.zeros_like(mu64_raw))
        gaps_s = torch.where(ok.unsqueeze(-1), gaps64, torch.zeros_like(gaps64))
        ls_s = torch.where(ok, ls64, torch.zeros_like(ls64))

        c0 = math.log(math.expm1(1.0))
        deltas = g_base * F.softplus(gaps_s + c0) + float(min_gap)
        z0 = torch.zeros((n_rows, n_h, 1), device=dev, dtype=torch.float64)
        z_raw = torch.cat([z0, torch.cumsum(deltas, dim=-1)], dim=-1)
        z_mean = (z_raw * w_pl).sum(dim=-1, keepdim=True)
        z_cent = z_raw - z_mean

        lo_ls = math.log(float(sigma_min))
        hi_ls = math.log(float(sigma_max))
        sigma_raw = torch.exp(ls_s.clamp(min=lo_ls, max=hi_ls))

        floor_r = float(cross_horizon_scale_floor)
        if floor_r > 0.0 and n_h > 1:
            sig_cols: list[Tensor] = [sigma_raw[:, 0]]
            sharp = 20.0
            for h_idx in range(1, n_h):
                floor_h = floor_r * sig_cols[-1]
                # Smooth strict lower bound >= floor_h without imposing rigid sqrt(h)
                s_h = floor_h + F.softplus((sigma_raw[:, h_idx] - floor_h) * sharp) / sharp
                sig_cols.append(s_h.clamp(min=float(sigma_min), max=float(sigma_max)))
            sigma = torch.stack(sig_cols, dim=1)
        else:
            sigma = sigma_raw

        q_valid = mu_s.unsqueeze(-1) + sigma.unsqueeze(-1) * z_cent
        # Preserve exact mu_a (including -0.0 sign bit & dtype!) on invalid rows without graph leak
        mu_orig_q = mu64_raw.unsqueeze(-1).expand(n_rows, n_h, k)
        q_f64 = torch.where(ok.unsqueeze(-1), q_valid, mu_orig_q)
        sigma_f64 = torch.where(ok, sigma, torch.zeros_like(sigma))
        q_out = q_f64 if out_dtype == torch.float64 else q_f64.to(dtype=out_dtype)
        sigma_out = sigma_f64 if out_dtype == torch.float64 else sigma_f64.to(dtype=out_dtype)
    return {
        "quantiles": q_out,
        "quantiles_f64": q_f64,
        "mu_a_passthrough": mu_a,
        "sigma": sigma_out,
        "valid_nh": ok,
    }


class MultiHorizonPythagoreanOrthoLossA3E(nn.Module):
    """Per-horizon FM-8-isolated Kish-weighted Pythagorean Orthogonal Channel-A Proper MSE (`D4`).

    Guarantees:
      - `d(L_mkt) / d(h) == 0` identically across ALL `H=4` horizons (market head receives strictly
        `stop_grad(h_bar_p)`!).
      - Exact Pythagorean identity `L_total == L_cs + L_mkt` to `~1e-14` per FM-8 & horizon.
      - Exact quadratic MSE on all `4` horizons (zero Huber conditional-mean bias!).
      - Optional `F5 TabM-mini+` per-member loss (`0.85 * mean_k L_A(mu_k) + 0.15 * L_A(mu_ens)`).
      - `enabled=False`: `0` params, `0` buffers, `0` RNG, `0-ULP` passthrough (preserves `-0.0`).
    """

    def __init__(
        self,
        *,
        family: str,
        d_model: int,
        n_horizons: int = 4,
        d_macro: int = 0,
        horizon_weights: Sequence[float] = HORIZON_WEIGHTS_DEFAULT_4,
        active_fm8_codes: Sequence[int] | None = None,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.family = validate_standalone_family(family)
        self.d_model = int(d_model)
        self.n_horizons = int(n_horizons)
        self.d_macro = int(d_macro)
        self.active_fm8_codes = validate_fm8_codes(active_fm8_codes)
        self.enabled = _require_strict_bool_flag(enabled, "enabled")

        if self.d_model < 1 or self.n_horizons < 1 or self.d_macro < 0:
            raise ValueError("d_model >= 1, n_horizons >= 1, d_macro >= 0 required")
        hw_arr = _require_safe_np_fp_1d(horizon_weights, self.n_horizons, "horizon_weights")
        hw = tuple(float(v) for v in hw_arr)
        if any((not math.isfinite(v) or v <= 0.0) for v in hw):
            raise ValueError(
                f"horizon_weights must have length {self.n_horizons} with finite positive floats"
            )
        self.horizon_weights = hw

        if self.enabled:
            self.cs_head = nn.Linear(self.d_model, self.n_horizons, bias=False)
            self.mkt_head = nn.Linear(self.d_model + self.d_macro, self.n_horizons, bias=True)
            nn.init.normal_(self.cs_head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.mkt_head.weight)
            nn.init.zeros_(self.mkt_head.bias)

    def predict(
        self,
        h: Tensor,
        *,
        weights_kish: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        macro_ctx: Tensor | None = None,
        passthrough_mu: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Produce exact orthogonal decomposition `mu_total = mu_mkt + mu_cs` (`0` syncs)."""
        reject_low_precision_dtype(h, "h")
        if h.ndim != 2 or int(h.shape[1]) != self.d_model:
            raise ValueError(f"h must have shape (N, {self.d_model}), got {tuple(h.shape)}")
        n_rows = int(h.shape[0])
        dev = h.device
        if weights_kish is not None:
            reject_low_precision_dtype(weights_kish, "weights_kish")
            if weights_kish.ndim != 1 or int(weights_kish.shape[0]) != n_rows:
                raise ValueError(
                    f"weights_kish must be ({n_rows},), got {tuple(weights_kish.shape)}"
                )
        if macro_ctx is not None:
            reject_low_precision_dtype(macro_ctx, "macro_ctx")
        if self.d_macro > 0:
            if (
                macro_ctx is None
                or macro_ctx.ndim != 2
                or tuple(macro_ctx.shape)
                != (
                    n_rows,
                    self.d_macro,
                )
            ):
                raise ValueError(
                    f"macro_ctx must have shape ({n_rows}, {self.d_macro}), got "
                    f"{None if macro_ctx is None else tuple(macro_ctx.shape)}"
                )
        elif macro_ctx is not None and (macro_ctx.ndim != 2 or int(macro_ctx.shape[0]) != n_rows):
            raise ValueError(
                f"macro_ctx must have shape ({n_rows}, D_macro), got {tuple(macro_ctx.shape)}"
            )
        if passthrough_mu is not None:
            reject_low_precision_dtype(passthrough_mu, "passthrough_mu")
            if passthrough_mu.ndim != 2 or tuple(passthrough_mu.shape) != (
                n_rows,
                self.n_horizons,
            ):
                raise ValueError(
                    f"passthrough_mu must be ({n_rows}, {self.n_horizons}), "
                    f"got {tuple(passthrough_mu.shape)}"
                )

        vm = _resolve_valid_1d(n_rows, dev, valid_mask)
        pid, eff_codes, legal_pid = _resolve_pid_1d(
            n_rows, dev, fm8_partition_ids, self.active_fm8_codes
        )
        if not self.enabled:
            mu_pass = (
                passthrough_mu
                if passthrough_mu is not None
                else torch.zeros((n_rows, self.n_horizons), device=dev, dtype=h.dtype)
            )
            zeros = torch.zeros((n_rows, self.n_horizons), device=dev, dtype=h.dtype)
            return {
                "mu_total": mu_pass,
                "mu_cs": zeros,
                "mu_mkt": zeros,
                "valid_1d": vm,
            }
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h_fin = torch.isfinite(h).all(dim=-1)
            ok = vm & legal_pid & h_fin
            if macro_ctx is not None and self.d_macro > 0:
                ok = ok & torch.isfinite(macro_ctx).all(dim=-1)
            if weights_kish is not None:
                w64_raw = weights_kish.detach().to(device=dev, dtype=torch.float64)
                ok = ok & torch.isfinite(w64_raw) & (w64_raw > 0.0)
                w_base = torch.where(ok, w64_raw, torch.zeros_like(w64_raw))
            else:
                w_base = ok.to(dtype=torch.float64)

            h_safe = torch.where(ok.unsqueeze(-1), h, torch.zeros_like(h))
            raw_cs = F.linear(
                h_safe.to(dtype=torch.float64),
                self.cs_head.weight.to(dtype=torch.float64),
            )
            h_det64 = h_safe.detach().to(dtype=torch.float64)
            if macro_ctx is not None and self.d_macro > 0:
                mac_s = torch.where(
                    ok.unsqueeze(-1), macro_ctx.detach(), torch.zeros_like(macro_ctx)
                )
                mac_det64 = mac_s.to(dtype=torch.float64)
            else:
                mac_det64 = None

            mu_cs = torch.zeros((n_rows, self.n_horizons), device=dev, dtype=torch.float64)
            mu_mkt = torch.zeros((n_rows, self.n_horizons), device=dev, dtype=torch.float64)

            for code in eff_codes:
                m_p = ok & (pid == int(code))
                w_p = torch.where(m_p, w_base, torch.zeros_like(w_base))
                w_norm, has_p = _normalize_positive_weights_torch_fp64(w_p)

                # Exact Kish-weighted cross-sectional centering per FM-8 partition
                cs_mean_p = (w_norm.unsqueeze(-1) * raw_cs).sum(dim=0, keepdim=True)
                cs_cent_p = raw_cs - cs_mean_p

                # Market head reads STRICTLY detached partition-mean trunk embedding (`0-XOR`)!
                h_bar_p = (w_norm.unsqueeze(-1) * h_det64).sum(dim=0, keepdim=True)
                if mac_det64 is not None:
                    mac_bar_p = (w_norm.unsqueeze(-1) * mac_det64).sum(dim=0, keepdim=True)
                    mkt_in = torch.cat([h_bar_p, mac_bar_p], dim=-1)
                else:
                    mkt_in = h_bar_p
                mkt_val_p = F.linear(
                    mkt_in,
                    self.mkt_head.weight.to(dtype=torch.float64),
                    self.mkt_head.bias.to(dtype=torch.float64),
                )
                mkt_val_p = torch.where(has_p, mkt_val_p, torch.zeros_like(mkt_val_p))

                m_p_2d = m_p.unsqueeze(-1)
                mu_cs = torch.where(m_p_2d, cs_cent_p, mu_cs)
                mu_mkt = torch.where(m_p_2d, mkt_val_p.expand_as(mu_mkt), mu_mkt)

            out_dtype = passthrough_mu.dtype if passthrough_mu is not None else h.dtype
            mu_tot_valid = mu_mkt + mu_cs
            mu_tot_cast = (
                mu_tot_valid if out_dtype == torch.float64 else mu_tot_valid.to(dtype=out_dtype)
            )
            if passthrough_mu is not None:
                mu_tot = torch.where(ok.unsqueeze(-1), mu_tot_cast, passthrough_mu)
            else:
                mu_tot = torch.where(ok.unsqueeze(-1), mu_tot_cast, torch.zeros_like(mu_tot_cast))
            mu_cs_out = mu_cs if out_dtype == torch.float64 else mu_cs.to(dtype=out_dtype)
            mu_mkt_out = mu_mkt if out_dtype == torch.float64 else mu_mkt.to(dtype=out_dtype)
        return {
            "mu_total": mu_tot,
            "mu_cs": mu_cs_out,
            "mu_mkt": mu_mkt_out,
            "mu_cs_f64": mu_cs,
            "mu_mkt_f64": mu_mkt,
            "valid_1d": ok,
        }

    def forward(
        self,
        h: Tensor,
        targets_nh: Tensor,
        *,
        weights_kish: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        macro_ctx: Tensor | None = None,
        mat_days_h: Sequence[int] | None = None,
        actual_train_end_day: int | None = None,
        member_mu_nkh: Tensor | None = None,
        member_loss_weight: float = 0.85,
        passthrough_mu: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute exact multi-horizon FM-8 Pythagorean orthogonal MSE (`L_tot == L_cs + L_mkt`)."""
        reject_low_precision_dtype(h, "h")
        reject_low_precision_dtype(targets_nh, "targets_nh")
        if h.ndim != 2 or int(h.shape[1]) != self.d_model:
            raise ValueError(f"h must have shape (N, {self.d_model}), got {tuple(h.shape)}")
        n_rows = int(h.shape[0])
        dev = h.device
        if weights_kish is not None:
            reject_low_precision_dtype(weights_kish, "weights_kish")
            if weights_kish.ndim != 1 or int(weights_kish.shape[0]) != n_rows:
                raise ValueError(
                    f"weights_kish must be ({n_rows},), got {tuple(weights_kish.shape)}"
                )
        if macro_ctx is not None:
            reject_low_precision_dtype(macro_ctx, "macro_ctx")
        if self.d_macro > 0:
            if (
                macro_ctx is None
                or macro_ctx.ndim != 2
                or tuple(macro_ctx.shape)
                != (
                    n_rows,
                    self.d_macro,
                )
            ):
                raise ValueError(
                    f"macro_ctx must have shape ({n_rows}, {self.d_macro}), got "
                    f"{None if macro_ctx is None else tuple(macro_ctx.shape)}"
                )
        elif macro_ctx is not None and (macro_ctx.ndim != 2 or int(macro_ctx.shape[0]) != n_rows):
            raise ValueError(
                f"macro_ctx must have shape ({n_rows}, D_macro), got {tuple(macro_ctx.shape)}"
            )
        if passthrough_mu is not None:
            reject_low_precision_dtype(passthrough_mu, "passthrough_mu")
        if targets_nh.ndim != 2 or tuple(targets_nh.shape) != (n_rows, self.n_horizons):
            raise ValueError(
                f"targets_nh must be ({n_rows}, {self.n_horizons}), got {tuple(targets_nh.shape)}"
            )
        if passthrough_mu is not None and (
            passthrough_mu.ndim != 2 or tuple(passthrough_mu.shape) != (n_rows, self.n_horizons)
        ):
            raise ValueError(
                f"passthrough_mu must be ({n_rows}, {self.n_horizons}), "
                f"got {tuple(passthrough_mu.shape)}"
            )
        mw = _require_finite_float(member_loss_weight, "member_loss_weight")
        if not (0.0 <= mw <= 1.0):
            raise ValueError(f"member_loss_weight must be in [0, 1], got {mw}")
        if member_mu_nkh is not None:
            reject_low_precision_dtype(member_mu_nkh, "member_mu_nkh")
            if member_mu_nkh.ndim != 3 or (
                int(member_mu_nkh.shape[0]) != n_rows
                or int(member_mu_nkh.shape[1]) < 1
                or int(member_mu_nkh.shape[2]) != self.n_horizons
            ):
                raise ValueError(
                    f"member_mu_nkh must be ({n_rows}, K>=1, {self.n_horizons}), "
                    f"got {tuple(member_mu_nkh.shape)}"
                )

        vm_nh = _resolve_valid_2d_nh(n_rows, self.n_horizons, dev, valid_mask)
        pid, eff_codes, legal_pid = _resolve_pid_1d(
            n_rows, dev, fm8_partition_ids, self.active_fm8_codes
        )
        # Strict causal per-horizon maturity gate (ALWAYS validated before `if not self.enabled:`!)
        h_mature = _validate_and_gate_mat_days_h(
            mat_days_h, self.n_horizons, actual_train_end_day, "OrthoLossA"
        )
        if not self.enabled or n_rows == 0:
            zero = torch.zeros((), device=dev, dtype=torch.float64)
            mu_pass = (
                passthrough_mu
                if passthrough_mu is not None
                else torch.zeros((n_rows, self.n_horizons), device=dev, dtype=h.dtype)
            )
            return {
                "loss_total": zero,
                "loss_cs": zero,
                "loss_mkt": zero,
                "loss_direct_mse": zero,
                "pythagorean_residual": zero,
                "mu_total": mu_pass,
            }

        vm_any_1d = vm_nh.any(dim=-1)
        pred = self.predict(
            h,
            weights_kish=weights_kish,
            valid_mask=vm_any_1d,
            fm8_partition_ids=fm8_partition_ids,
            macro_ctx=macro_ctx,
            passthrough_mu=passthrough_mu,
        )

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            y64 = targets_nh.to(device=dev, dtype=torch.float64)
            ok_nh = (
                vm_nh
                & pred["valid_1d"].unsqueeze(-1)
                & legal_pid.unsqueeze(-1)
                & torch.isfinite(y64)
            )
            if member_mu_nkh is not None:
                ok_nh = ok_nh & torch.isfinite(
                    member_mu_nkh.to(device=dev, dtype=torch.float64)
                ).all(dim=1)
            if weights_kish is not None:
                w64_raw = weights_kish.detach().to(device=dev, dtype=torch.float64)
                w_base = torch.where(
                    torch.isfinite(w64_raw) & (w64_raw > 0.0), w64_raw, torch.zeros_like(w64_raw)
                )
            else:
                w_base = torch.ones((n_rows,), device=dev, dtype=torch.float64)

            y_safe = torch.where(ok_nh, y64, torch.zeros_like(y64))
            mu_cs = pred["mu_cs_f64"]
            mu_mkt = pred["mu_mkt_f64"]
            mu_tot = pred["mu_total"]

            loss_cs_acc = torch.zeros((), device=dev, dtype=torch.float64)
            loss_mkt_acc = torch.zeros((), device=dev, dtype=torch.float64)
            loss_dir_acc = torch.zeros((), device=dev, dtype=torch.float64)
            gamma_denom = torch.zeros((), device=dev, dtype=torch.float64)
            zero_s = torch.zeros((), device=dev, dtype=torch.float64)

            for h_idx in range(self.n_horizons):
                if not h_mature[h_idx]:
                    continue
                ok_h = ok_nh[:, h_idx]
                p_cs_sum = torch.zeros((), device=dev, dtype=torch.float64)
                p_mkt_sum = torch.zeros((), device=dev, dtype=torch.float64)
                p_dir_sum = torch.zeros((), device=dev, dtype=torch.float64)
                p_cnt = torch.zeros((), device=dev, dtype=torch.float64)

                for code in eff_codes:
                    m_ph = ok_h & (pid == int(code))
                    w_ph = torch.where(m_ph, w_base, torch.zeros_like(w_base))
                    w_n, has_ph = _normalize_positive_weights_torch_fp64(w_ph)

                    y_h = y_safe[:, h_idx]
                    y_bar = (w_n * y_h).sum()
                    y_tilde = y_h - y_bar

                    # Exact Pythagorean decomposition of EMITTED forecast (`W3E-P0-07`):
                    #   `mu_emitted = mu_mkt + mu_cs`
                    #   `L_dir = L_cs(cs_tilde, y_tilde) + (mu_mkt + detach(cs_bar) - y_bar)^2`
                    # Preserves exact true MSE under partial NaN masks AND `d(L_mkt)/dh is None`!
                    mu_cs_h = mu_cs[:, h_idx]
                    mu_cs_bar = (w_n * mu_cs_h).sum()
                    mu_cs_tilde = mu_cs_h - mu_cs_bar
                    mu_mkt_h = mu_mkt[:, h_idx]
                    mu_mkt_bar = (w_n * mu_mkt_h).sum()
                    mu_emitted_h = mu_mkt_h + mu_cs_h

                    l_cs_ph = (w_n * (mu_cs_tilde - y_tilde).square()).sum()
                    l_mkt_ph = (mu_mkt_bar + mu_cs_bar.detach() - y_bar).square()
                    l_dir_ph = (w_n * (mu_emitted_h - y_h).square()).sum()

                    # Optional F5 TabM-mini+ per-member objective (blended across all 3 terms!)
                    if member_mu_nkh is not None:
                        mem_h_raw = member_mu_nkh[:, :, h_idx].to(device=dev, dtype=torch.float64)
                        mem_h = torch.where(
                            m_ph.unsqueeze(-1), mem_h_raw, torch.zeros_like(mem_h_raw)
                        )
                        mem_bar = (w_n.unsqueeze(-1) * mem_h).sum(dim=0, keepdim=True)
                        mem_tilde = mem_h - mem_bar
                        l_cs_mem = (
                            (w_n.unsqueeze(-1) * (mem_tilde - y_tilde.unsqueeze(-1)).square())
                            .sum(dim=0)
                            .mean()
                        )
                        l_mkt_mem = (
                            (mu_mkt_bar + mem_bar.squeeze(0).detach() - y_bar).square().mean()
                        )
                        l_dir_mem = (
                            (
                                w_n.unsqueeze(-1)
                                * (mu_mkt_h.unsqueeze(-1) + mem_h - y_h.unsqueeze(-1)).square()
                            )
                            .sum(dim=0)
                            .mean()
                        )
                        l_cs_ph = mw * l_cs_mem + (1.0 - mw) * l_cs_ph
                        l_mkt_ph = mw * l_mkt_mem + (1.0 - mw) * l_mkt_ph
                        l_dir_ph = mw * l_dir_mem + (1.0 - mw) * l_dir_ph

                    p_cs_sum = p_cs_sum + torch.where(has_ph, l_cs_ph, zero_s)
                    p_mkt_sum = p_mkt_sum + torch.where(has_ph, l_mkt_ph, zero_s)
                    p_dir_sum = p_dir_sum + torch.where(has_ph, l_dir_ph, zero_s)
                    p_cnt = p_cnt + has_ph.to(dtype=torch.float64)

                has_h = p_cnt > 0.0
                denom_p = p_cnt.clamp_min(1.0)
                gh = float(self.horizon_weights[h_idx])
                loss_cs_acc = loss_cs_acc + torch.where(has_h, gh * (p_cs_sum / denom_p), zero_s)
                loss_mkt_acc = loss_mkt_acc + torch.where(has_h, gh * (p_mkt_sum / denom_p), zero_s)
                loss_dir_acc = loss_dir_acc + torch.where(has_h, gh * (p_dir_sum / denom_p), zero_s)
                gamma_denom = gamma_denom + torch.where(has_h, torch.full_like(zero_s, gh), zero_s)

            g_eff = gamma_denom.clamp_min(1e-30)
            loss_cs = loss_cs_acc / g_eff
            loss_mkt = loss_mkt_acc / g_eff
            loss_dir = loss_dir_acc / g_eff
            loss_tot = loss_cs + loss_mkt
            pyth_res = (loss_tot - loss_dir).abs()
        return {
            "loss_total": loss_tot,
            "loss_cs": loss_cs,
            "loss_mkt": loss_mkt,
            "loss_direct_mse": loss_dir,
            "pythagorean_residual": pyth_res,
            "mu_total": mu_tot,
        }


def compute_kish_fp_censored_nll_fp64(
    hazard_logits: Tensor,
    fp_outcome: Tensor,
    fp_hit_step: Tensor,
    *,
    weights_kish: Tensor | None = None,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    active_fm8_codes: Sequence[int] | None = None,
    mat_day: int | None = None,
    actual_train_end_day: int | None = None,
    enabled: bool = True,
) -> dict[str, Tensor]:
    """Kish-weighted FM-8-isolated right-censored 5-outcome `FP-CAL-V2` NLL (`D6`, `0` syncs!).

    Logit channel order `[N, J, 3]` matches certified `ChannelBFirstPassageV2`:
    `0 = up_hit_step`, `1 = down_hit_step`, `2 = survive_step`.
    """
    _ = _require_strict_bool_flag(enabled, "enabled")
    reject_low_precision_dtype(hazard_logits, "hazard_logits")
    if hazard_logits.ndim != 3 or int(hazard_logits.shape[2]) != 3:
        raise ValueError(f"hazard_logits must be (N, J, 3), got {tuple(hazard_logits.shape)}")
    n_rows, num_steps = int(hazard_logits.shape[0]), int(hazard_logits.shape[1])
    dev = hazard_logits.device
    if num_steps < 1:
        raise ValueError("hazard_logits num_steps J must be >= 1")
    if (
        fp_outcome.ndim != 1
        or fp_hit_step.ndim != 1
        or int(fp_outcome.shape[0]) != n_rows
        or int(fp_hit_step.shape[0]) != n_rows
    ):
        raise ValueError(
            f"FP_LABEL_SHAPE_MISMATCH: expected ({n_rows},), got "
            f"fp_outcome={tuple(fp_outcome.shape)}, fp_hit_step={tuple(fp_hit_step.shape)}"
        )
    if (
        fp_outcome.is_floating_point()
        or fp_outcome.is_complex()
        or fp_outcome.dtype == torch.bool
        or fp_hit_step.is_floating_point()
        or fp_hit_step.is_complex()
        or fp_hit_step.dtype == torch.bool
    ):
        raise TypeError("fp_outcome and fp_hit_step must be integer tensors")
    if weights_kish is not None:
        reject_low_precision_dtype(weights_kish, "weights_kish")
        if weights_kish.ndim != 1 or int(weights_kish.shape[0]) != n_rows:
            raise ValueError(f"weights_kish must be ({n_rows},), got {tuple(weights_kish.shape)}")

    is_mature = _validate_and_gate_mat_day(mat_day, actual_train_end_day, "FPNLL")
    vm = _resolve_valid_1d(n_rows, dev, valid_mask)
    codes = validate_fm8_codes(active_fm8_codes)
    pid, eff_codes, legal_pid = _resolve_pid_1d(n_rows, dev, fm8_partition_ids, codes)

    if not enabled or n_rows == 0 or not is_mature:
        z = torch.zeros((), device=dev, dtype=torch.float64)
        return {
            "loss_fp_nll": z,
            "nll_per_row": torch.zeros((n_rows,), device=dev, dtype=torch.float64),
        }

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        logits64 = hazard_logits.to(dtype=torch.float64)
        feat_fin = torch.isfinite(logits64).all(dim=(-1, -2))
        logits_safe = torch.where(feat_fin.view(n_rows, 1, 1), logits64, torch.zeros_like(logits64))
        log_q = F.log_softmax(logits_safe, dim=-1)
        log_u_s = log_q[..., 0]
        log_d_s = log_q[..., 1]
        log_s_s = log_q[..., 2]

        zero_col = torch.zeros((n_rows, 1), device=dev, dtype=torch.float64)
        cum_log_s = torch.cumsum(log_s_s, dim=-1)
        prev_log_s = torch.cat([zero_col, cum_log_s[:, :-1]], dim=-1)
        log_p_up = prev_log_s + log_u_s
        log_p_down = prev_log_s + log_d_s
        log_p_hit = torch.logaddexp(log_p_up, log_p_down)
        log_surv_term = cum_log_s[:, -1]

        hs_raw = fp_hit_step.to(device=dev, dtype=torch.int64)
        hs_in_range = (hs_raw >= 0) & (hs_raw < num_steps)
        idx = hs_raw.clamp(0, num_steps - 1).unsqueeze(-1)
        lp_u = torch.gather(log_p_up, dim=-1, index=idx).squeeze(-1)
        lp_d = torch.gather(log_p_down, dim=-1, index=idx).squeeze(-1)
        lp_h = torch.gather(log_p_hit, dim=-1, index=idx).squeeze(-1)
        ls_k = torch.gather(cum_log_s, dim=-1, index=idx).squeeze(-1)

        oc = fp_outcome.to(device=dev, dtype=torch.int64)
        is_s = oc == FP_OUTCOME_SURVIVE
        is_u = oc == FP_OUTCOME_UP_HIT
        is_d = oc == FP_OUTCOME_DOWN_HIT
        is_a = oc == FP_OUTCOME_AMBIGUOUS
        is_c = oc == FP_OUTCOME_RIGHT_CENSORED

        ll = torch.zeros_like(log_surv_term)
        ll = torch.where(is_s, log_surv_term, ll)
        ll = torch.where(is_u, lp_u, ll)
        ll = torch.where(is_d, lp_d, ll)
        ll = torch.where(is_a, lp_h, ll)
        ll = torch.where(is_c, ls_k, ll)

        ok = vm & legal_pid & feat_fin & (is_s | ((is_u | is_d | is_a | is_c) & hs_in_range))
        if weights_kish is not None:
            w_raw = weights_kish.detach().to(device=dev, dtype=torch.float64)
            ok = ok & torch.isfinite(w_raw) & (w_raw > 0.0)
            w_base = torch.where(ok, w_raw, torch.zeros_like(w_raw))
        else:
            w_base = ok.to(dtype=torch.float64)

        nll_row = torch.where(ok, -ll, torch.zeros_like(ll))

        # `T13-B-P0-03` + `T14-B-P0-02`/`03`: Zero-sync detached max scaling, exact gradient
        # preservation (no differentiable clamp!), and fail-closed `inf` on unrepresentable paths!
        fin_nll = torch.isfinite(nll_row)
        clean_row = torch.where(fin_nll, nll_row, torch.zeros_like(nll_row))
        nll_max = (
            clean_row.detach().amax()
            if nll_row.numel() > 0
            else torch.zeros((), device=dev, dtype=torch.float64)
        )
        use_scale = nll_max > 1e150
        scale_t = torch.where(use_scale, nll_max, torch.ones_like(nll_max))
        nll_work = torch.where(use_scale, clean_row / scale_t, clean_row)

        p_loss_sum = torch.zeros((), device=dev, dtype=torch.float64)
        p_cnt = torch.zeros((), device=dev, dtype=torch.float64)
        zero_s = torch.zeros((), device=dev, dtype=torch.float64)
        one_s = torch.ones((), device=dev, dtype=torch.float64)
        for code in eff_codes:
            m_p = ok & (pid == int(code))
            w_p = torch.where(m_p, w_base, torch.zeros_like(w_base))
            w_n, has_p = _normalize_positive_weights_torch_fp64(w_p)
            den = torch.where(use_scale, w_n.sum().clamp_min(1.0), one_s)
            l_p = (w_n * nll_work).sum() / den
            p_loss_sum = p_loss_sum + torch.where(has_p, l_p, zero_s)
            p_cnt = p_cnt + has_p.to(dtype=torch.float64)

        mean_s = p_loss_sum / p_cnt.clamp_min(1.0)
        loss_raw = torch.where(use_scale, mean_s * scale_t, mean_s)
        loss_fp = torch.where(fin_nll.all(), loss_raw, torch.full_like(loss_raw, float("inf")))
    return {"loss_fp_nll": loss_fp, "nll_per_row": nll_row}


class MultiHorizonCoherentProperLoss3E(nn.Module):
    """Pillar `3E-1` unified multi-horizon Kish-weighted `CRPS_PL` + Kish `FP-CAL-V2` NLL (`D5/D6`).

    Computes:
      1. Location-coherent non-crossing quantiles (`0.00%` crossing, exact `w_pl` mean == `mu_a`,
         strict `0-XOR` detached from trunk, optional `0.70` cross-horizon scale floor).
      2. Multi-horizon Kish-weighted continuous `CRPS_PL` across all matured horizons
         `(1, 5, 10, 21)` d with weights `gamma = (1.00, 0.35, 0.25, 0.20)`.
      3. Optional Kish-weighted right-censored 5-outcome `FP-CAL-V2` competing-risks NLL.
    """

    def __init__(
        self,
        *,
        family: str,
        n_horizons: int = 4,
        horizon_weights: Sequence[float] = HORIZON_WEIGHTS_DEFAULT_4,
        quantile_levels: Sequence[float] = QUANTILE_LEVELS_9,
        cross_horizon_scale_floor: float = 0.70,
        active_fm8_codes: Sequence[int] | None = None,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.family = validate_standalone_family(family)
        self.n_horizons = int(n_horizons)
        if self.n_horizons < 1:
            raise ValueError(f"n_horizons must be >= 1, got {self.n_horizons}")
        hw_arr = _require_safe_np_fp_1d(horizon_weights, self.n_horizons, "horizon_weights")
        hw = tuple(float(v) for v in hw_arr)
        if any((not math.isfinite(v) or v <= 0.0) for v in hw):
            raise ValueError(f"horizon_weights must be {self.n_horizons} positive finite floats")
        self.horizon_weights = hw
        ql_arr = _require_safe_np_fp_array(quantile_levels, "quantile_levels")
        if ql_arr.ndim != 1:
            raise ValueError(f"quantile_levels must be 1-D, got {ql_arr.shape}")
        self.quantile_levels = tuple(float(v) for v in ql_arr)
        _ = compute_piecewise_linear_mean_weights_fp64(self.quantile_levels)
        if not (0.0 <= float(cross_horizon_scale_floor) < 1.0):
            raise ValueError("cross_horizon_scale_floor must be in [0, 1)")
        self.cross_horizon_scale_floor = float(cross_horizon_scale_floor)
        self.active_fm8_codes = validate_fm8_codes(active_fm8_codes)
        self.enabled = _require_strict_bool_flag(enabled, "enabled")

    def forward(
        self,
        *,
        mu_a: Tensor,
        raw_gaps: Tensor,
        raw_log_sigma: Tensor,
        targets_nh: Tensor,
        weights_kish: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        mat_days_h: Sequence[int] | None = None,
        actual_train_end_day: int | None = None,
        fp_hazard_logits: Tensor | None = None,
        fp_outcome: Tensor | None = None,
        fp_hit_step: Tensor | None = None,
        fp_valid_mask: Tensor | None = None,
        fp_mat_day: int | None = None,
    ) -> dict[str, Tensor]:
        """Compute multi-horizon Kish `CRPS_PL` + optional Kish `FP-CAL-V2` NLL (`0` syncs)."""
        reject_low_precision_dtype(mu_a, "mu_a")
        reject_low_precision_dtype(raw_gaps, "raw_gaps")
        reject_low_precision_dtype(raw_log_sigma, "raw_log_sigma")
        reject_low_precision_dtype(targets_nh, "targets_nh")
        if weights_kish is not None:
            reject_low_precision_dtype(weights_kish, "weights_kish")
        if fp_hazard_logits is not None:
            reject_low_precision_dtype(fp_hazard_logits, "fp_hazard_logits")

        if mu_a.ndim != 2 or int(mu_a.shape[1]) != self.n_horizons:
            raise ValueError(f"Expected mu_a shape (N, {self.n_horizons}), got {tuple(mu_a.shape)}")
        n_rows = int(mu_a.shape[0])
        dev = mu_a.device
        if tuple(targets_nh.shape) != (n_rows, self.n_horizons):
            raise ValueError(
                f"Expected mu_a & targets_nh shape ({n_rows}, {self.n_horizons}), got "
                f"{tuple(mu_a.shape)} and {tuple(targets_nh.shape)}"
            )
        n_q = len(self.quantile_levels)
        if tuple(raw_gaps.shape) != (n_rows, self.n_horizons, n_q - 1):
            raise ValueError(
                f"Expected raw_gaps shape ({n_rows}, {self.n_horizons}, {n_q - 1}), "
                f"got {tuple(raw_gaps.shape)}"
            )
        if tuple(raw_log_sigma.shape) != (n_rows, self.n_horizons):
            raise ValueError(
                f"Expected raw_log_sigma shape ({n_rows}, {self.n_horizons}), "
                f"got {tuple(raw_log_sigma.shape)}"
            )
        if weights_kish is not None and (
            weights_kish.ndim != 1 or int(weights_kish.shape[0]) != n_rows
        ):
            raise ValueError(f"weights_kish must be ({n_rows},), got {tuple(weights_kish.shape)}")

        # `W3E-P0-08` + `W3E-R4-CARBON-P0-03`: Validate complete FP triple shapes/dtypes BEFORE OFF!
        n_fp_set = sum(x is not None for x in (fp_hazard_logits, fp_outcome, fp_hit_step))
        if 0 < n_fp_set < 3:
            raise ValueError(
                "INCOMPLETE_FP_TRIPLE: fp_hazard_logits, fp_outcome, and fp_hit_step "
                "must be all provided or all None"
            )
        if fp_hazard_logits is not None and fp_outcome is not None and fp_hit_step is not None:
            if (
                fp_hazard_logits.ndim != 3
                or int(fp_hazard_logits.shape[0]) != n_rows
                or int(fp_hazard_logits.shape[1]) < 1
                or int(fp_hazard_logits.shape[2]) != 3
            ):
                raise ValueError(
                    f"fp_hazard_logits must be ({n_rows}, J>=1, 3), "
                    f"got {tuple(fp_hazard_logits.shape)}"
                )
            if (
                fp_outcome.ndim != 1
                or fp_hit_step.ndim != 1
                or int(fp_outcome.shape[0]) != n_rows
                or int(fp_hit_step.shape[0]) != n_rows
            ):
                raise ValueError(
                    f"FP_LABEL_SHAPE_MISMATCH: expected ({n_rows},), got "
                    f"fp_outcome={tuple(fp_outcome.shape)}, fp_hit_step={tuple(fp_hit_step.shape)}"
                )
            if (
                fp_outcome.is_floating_point()
                or fp_outcome.is_complex()
                or fp_outcome.dtype == torch.bool
                or fp_hit_step.is_floating_point()
                or fp_hit_step.is_complex()
                or fp_hit_step.dtype == torch.bool
            ):
                raise TypeError("fp_outcome and fp_hit_step must be integer tensors")
        if fp_valid_mask is not None:
            _ = _resolve_valid_1d(n_rows, dev, fp_valid_mask)
        if n_fp_set == 3 and (mat_days_h is not None or actual_train_end_day is not None):
            if fp_mat_day is None:
                raise CausalityViolationError(
                    "MISSING_FP_MAT_DAY: fp_mat_day is required whenever FP labels are "
                    "combined with temporal metadata (mat_days_h / actual_train_end_day)"
                )

        vm_nh = _resolve_valid_2d_nh(n_rows, self.n_horizons, dev, valid_mask)
        pid, eff_codes, legal_pid = _resolve_pid_1d(
            n_rows, dev, fm8_partition_ids, self.active_fm8_codes
        )
        # Causal horizon & FP maturity gates (ALWAYS validated before `if not self.enabled:`!)
        h_mature = _validate_and_gate_mat_days_h(
            mat_days_h, self.n_horizons, actual_train_end_day, "MultiHorizonCRPS"
        )
        _ = _validate_and_gate_mat_day(fp_mat_day, actual_train_end_day, "MultiHorizonCRPS.fp")

        if not self.enabled or n_rows == 0:
            z = torch.zeros((), device=dev, dtype=torch.float64)
            return {
                "loss_crps": z,
                "loss_fp_nll": z,
                "loss_crps_per_horizon": torch.zeros(
                    (self.n_horizons,), device=dev, dtype=torch.float64
                ),
                "quantiles": mu_a.unsqueeze(-1).expand(
                    n_rows, self.n_horizons, len(self.quantile_levels)
                ),
                "sigma": torch.ones_like(mu_a),
                "mu_a_passthrough": mu_a,
            }

        comp = compose_location_coherent_quantiles_fp64(
            mu_a=mu_a,
            raw_gaps=raw_gaps,
            raw_log_sigma=raw_log_sigma,
            valid_mask=vm_nh,
            quantile_levels=self.quantile_levels,
            cross_horizon_scale_floor=self.cross_horizon_scale_floor,
            detach_mu_a=True,
            enabled=True,
        )
        quantiles = comp["quantiles"]
        quantiles_f64 = comp["quantiles_f64"]

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            y64 = targets_nh.to(device=dev, dtype=torch.float64)
            ok_nh = comp["valid_nh"] & legal_pid.unsqueeze(-1) & torch.isfinite(y64)
            if not all(h_mature):
                ok_nh = ok_nh.clone()
                for h_idx, is_m in enumerate(h_mature):
                    if not is_m:
                        ok_nh[:, h_idx] = False
            crps_nh = crps_piecewise_linear_exact_fp64(
                quantiles_f64, y64, quantile_levels=self.quantile_levels, valid_mask=ok_nh
            )

            if weights_kish is not None:
                w_raw = weights_kish.detach().to(device=dev, dtype=torch.float64)
                w_ok = torch.isfinite(w_raw) & (w_raw > 0.0)
                ok_nh = ok_nh & w_ok.unsqueeze(-1)
                w_base = torch.where(w_ok, w_raw, torch.zeros_like(w_raw))
            else:
                w_base = torch.ones((n_rows,), device=dev, dtype=torch.float64)

            per_h_list: list[Tensor] = []
            crps_acc = torch.zeros((), device=dev, dtype=torch.float64)
            gamma_denom = torch.zeros((), device=dev, dtype=torch.float64)
            zero_s = torch.zeros((), device=dev, dtype=torch.float64)

            for h_idx in range(self.n_horizons):
                if not h_mature[h_idx]:
                    per_h_list.append(zero_s)
                    continue
                ok_h = ok_nh[:, h_idx]
                p_sum = torch.zeros((), device=dev, dtype=torch.float64)
                p_cnt = torch.zeros((), device=dev, dtype=torch.float64)
                for code in eff_codes:
                    m_ph = ok_h & (pid == int(code))
                    w_ph = torch.where(m_ph, w_base, torch.zeros_like(w_base))
                    w_n, has_ph = _normalize_positive_weights_torch_fp64(w_ph)
                    c_ph = (w_n * crps_nh[:, h_idx]).sum()
                    p_sum = p_sum + torch.where(has_ph, c_ph, zero_s)
                    p_cnt = p_cnt + has_ph.to(dtype=torch.float64)
                has_h = p_cnt > 0.0
                c_h = torch.where(has_h, p_sum / p_cnt.clamp_min(1.0), zero_s)
                per_h_list.append(c_h)
                gh = float(self.horizon_weights[h_idx])
                crps_acc = crps_acc + torch.where(has_h, gh * c_h, zero_s)
                gamma_denom = gamma_denom + torch.where(has_h, torch.full_like(zero_s, gh), zero_s)

            loss_crps = crps_acc / gamma_denom.clamp_min(1e-30)
            loss_per_h = torch.stack(per_h_list, dim=0)

        if fp_hazard_logits is not None and fp_outcome is not None and fp_hit_step is not None:
            fp_res = compute_kish_fp_censored_nll_fp64(
                fp_hazard_logits,
                fp_outcome,
                fp_hit_step,
                weights_kish=weights_kish,
                valid_mask=fp_valid_mask,
                fm8_partition_ids=fm8_partition_ids,
                active_fm8_codes=self.active_fm8_codes,
                mat_day=fp_mat_day,
                actual_train_end_day=actual_train_end_day,
                enabled=True,
            )
            loss_fp = fp_res["loss_fp_nll"]
        else:
            loss_fp = torch.zeros((), device=dev, dtype=torch.float64)

        return {
            "loss_crps": loss_crps,
            "loss_fp_nll": loss_fp,
            "loss_crps_per_horizon": loss_per_h,
            "quantiles": quantiles,
            "sigma": comp["sigma"],
            "mu_a_passthrough": mu_a,
        }


def _fp_logits_to_probs_and_nll_np(
    logits: np.ndarray,
    fp_outcome: np.ndarray,
    fp_hit_step: np.ndarray,
    weights: np.ndarray,
    *,
    inv_t: float,
    b_surv: float,
    raise_on_unrepresentable: bool = True,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact unclipped FP64 NumPy censored NLL + definitive Brier3 (`T11-B-P0-04`/`05`)."""
    # logits: [N, J, 3] = (up, down, survive_step); ZERO destructive log-prob clipping!
    row_max = np.max(logits, axis=-1, keepdims=True)
    row_min = np.min(logits, axis=-1, keepdims=True)
    half_span = 0.5 * row_max - 0.5 * row_min
    inv_t_f = float(inv_t)
    b_surv_f = float(b_surv)
    f64_max = float(np.finfo(np.float64).max)
    direct_lim = (0.495 * f64_max) / max(inv_t_f, 1.0)
    direct_ok = (half_span <= 0.495 * f64_max) & (half_span <= direct_lim)

    # Branch 1 (direct exact subtraction, guaranteed overflow-free)
    d_dir = np.where(direct_ok, logits, 0.0) - np.where(direct_ok, row_max, 0.0)
    z_dir = d_dir * inv_t_f
    z_dir[..., 2] = z_dir[..., 2] + b_surv_f
    z_dir_max = np.max(z_dir, axis=-1, keepdims=True)
    s_dir = z_dir - z_dir_max
    lse_dir = np.log(np.sum(np.exp(s_dir), axis=-1, keepdims=True))
    log_q_dir = s_dir - lse_dir

    # Branch 2 (extreme span > 0.495*f64_max: half-scaled differences, ZERO destructive clip!)
    d_half = 0.5 * np.where(direct_ok, 0.0, logits) - 0.5 * np.where(direct_ok, 0.0, row_max)
    # `T12-B-P0-04`: Allow `-inf` on unobserved branches; check representability on selected path!
    with np.errstate(over="ignore"):
        z_half = d_half * inv_t_f
        z_half[..., 2] = np.where(
            np.isfinite(z_half[..., 2]), z_half[..., 2] + 0.5 * b_surv_f, z_half[..., 2]
        )
        z_h_max = np.max(z_half, axis=-1, keepdims=True)
        s_half = np.where(np.isfinite(z_half), z_half - z_h_max, -np.inf)
        ez_half = np.where(s_half >= -375.0, np.exp(2.0 * np.maximum(s_half, -375.0)), 0.0)
        lse_half = np.log(np.sum(ez_half, axis=-1, keepdims=True))
        rep_lp = np.isfinite(s_half) & (s_half >= -0.5 * f64_max)
        log_q_half = np.where(rep_lp, 2.0 * np.where(rep_lp, s_half, 0.0) - lse_half, -np.inf)

        log_q = np.where(direct_ok, log_q_dir, log_q_half)

        log_u = log_q[..., 0]
        log_d = log_q[..., 1]
        log_s = log_q[..., 2]
        cum_log_s = np.cumsum(log_s, axis=-1)
        prev_log_s = np.concatenate(
            [np.zeros((logits.shape[0], 1), dtype=np.float64), cum_log_s[:, :-1]], axis=-1
        )
        log_p_up = prev_log_s + log_u
        log_p_down = prev_log_s + log_d
        log_p_hit = np.logaddexp(log_p_up, log_p_down)
        log_surv_term = cum_log_s[:, -1]

    rows = np.arange(logits.shape[0], dtype=np.int64)
    hs = np.clip(fp_hit_step, 0, logits.shape[1] - 1)
    ll = np.zeros((logits.shape[0],), dtype=np.float64)
    ll = np.where(fp_outcome == FP_OUTCOME_SURVIVE, log_surv_term, ll)
    ll = np.where(fp_outcome == FP_OUTCOME_UP_HIT, log_p_up[rows, hs], ll)
    ll = np.where(fp_outcome == FP_OUTCOME_DOWN_HIT, log_p_down[rows, hs], ll)
    ll = np.where(fp_outcome == FP_OUTCOME_AMBIGUOUS, log_p_hit[rows, hs], ll)
    ll = np.where(fp_outcome == FP_OUTCOME_RIGHT_CENSORED, cum_log_s[rows, hs], ll)

    # `T14-B-P0-01`: Check positive finite support on ORIGINAL weights before `ll` finiteness!
    w_raw64 = np.asarray(weights, dtype=np.float64)
    w_pos = np.isfinite(w_raw64) & (w_raw64 > 0.0)
    w_norm = _normalize_positive_weights_np_fp64(w_raw64)
    f64_tiny = float(np.finfo(np.float64).tiny)
    if np.any(w_pos):
        if not bool(np.all(np.isfinite(ll[w_pos]))):
            if raise_on_unrepresentable:
                raise ValueError(
                    "FP_LOGPROB_UNREPRESENTABLE: observed outcome log-probability overflows FP64"
                )
            nll = float("inf")
        else:
            loss_v = -ll[w_pos]
            wu = w_norm[w_pos]
            if bool(np.all(wu >= f64_tiny)):
                peak = float(np.max(loss_v))
                if peak > 0.5 * f64_max:
                    ratio = float(np.sum(wu * (loss_v / peak)) / np.sum(wu))
                    nll = peak * min(1.0, ratio)
                else:
                    nll = float(np.sum(wu * loss_v))
            else:
                # Exact `frexp`/`ldexp` weighted mean when extreme weight ratios underflow `wu`!
                w_m, w_e = np.frexp(w_raw64[w_pos])
                e_wmax = int(np.max(w_e))
                dw = w_e - e_wmax
                w_rel = np.where(dw >= -1074, np.ldexp(w_m, np.maximum(dw, -1074)), 0.0)
                sum_w_rel = math.fsum(w_rel)
                nz = loss_v > 0.0
                if not bool(np.any(nz)):
                    nll = 0.0
                else:
                    lm_nz, le_nz = np.frexp(loss_v[nz])
                    p_m = w_m[nz] * lm_nz
                    p_e = w_e[nz].astype(np.int64) + le_nz.astype(np.int64)
                    e_pmax = int(np.max(p_e))
                    dp = p_e - e_pmax
                    p_rel = np.where(dp >= -1074, np.ldexp(p_m, np.maximum(dp, -1074)), 0.0)
                    sum_p_rel = math.fsum(p_rel)
                    q_m, q_e = math.frexp(sum_p_rel / sum_w_rel)
                    tot_e = int(q_e) + (e_pmax - e_wmax)
                    lo = float(np.min(loss_v))
                    hi = float(np.max(loss_v))
                    if tot_e > 1024:
                        value = hi
                    elif tot_e < -1075:
                        value = 0.0
                    else:
                        value = math.ldexp(q_m, tot_e)
                    nll = min(hi, max(lo, value))
            if not math.isfinite(nll):
                if raise_on_unrepresentable:
                    raise ValueError("FP_LOGPROB_UNREPRESENTABLE: weighted NLL overflows FP64")
                nll = float("inf")
    else:
        nll = 0.0

    p_up_tot = np.sum(np.exp(log_p_up), axis=-1)
    p_dn_tot = np.sum(np.exp(log_p_down), axis=-1)
    p_sv_tot = np.exp(log_surv_term)

    def_mask = (
        (fp_outcome == FP_OUTCOME_SURVIVE)
        | (fp_outcome == FP_OUTCOME_UP_HIT)
        | (fp_outcome == FP_OUTCOME_DOWN_HIT)
    )
    if np.any(def_mask):
        wd = _normalize_positive_weights_np_fp64(weights[def_mask])
        y_u = (fp_outcome[def_mask] == FP_OUTCOME_UP_HIT).astype(np.float64)
        y_d = (fp_outcome[def_mask] == FP_OUTCOME_DOWN_HIT).astype(np.float64)
        y_s = (fp_outcome[def_mask] == FP_OUTCOME_SURVIVE).astype(np.float64)
        brier3 = float(
            np.sum(
                wd
                * (
                    (p_up_tot[def_mask] - y_u) ** 2
                    + (p_dn_tot[def_mask] - y_d) ** 2
                    + (p_sv_tot[def_mask] - y_s) ** 2
                )
            )
        )
    else:
        brier3 = 0.0
    return nll, brier3, p_up_tot, p_dn_tot, p_sv_tot


class CausalFP2ParamCalibrator3E:
    """Strictly causal `cal_stage2` 2-scalar `(T_fp, b_surv)` FP64 Newton recalibrator (`D6`).

    Fits per-FM-8 partition strictly on Mode-A `cal_stage2` (`fit_end_day <= DEV_END_EPOCH_DAY`),
    with dual strict acceptance gate: accepts `(T_fp, b_surv)` IFF BOTH censored NLL AND
    definitive `Brier3` strictly improve by `> accept_tol` (otherwise exact identity `T=1, b=0`
    -> `0-ULP` passthrough!).
    """

    def __init__(
        self,
        *,
        family: str,
        active_fm8_codes: Sequence[int] | None = None,
        t_min: float = 0.25,
        t_max: float = 4.0,
        b_clip: float = 1.0,
        accept_tol: float = 1e-6,
        max_newton_iters: int = 15,
        ridge_l2: float = 1e-6,
        enabled: bool = True,
    ) -> None:
        self.family = validate_standalone_family(family)
        self.active_fm8_codes = validate_fm8_codes(active_fm8_codes)
        t_lo = _require_finite_float(t_min, "t_min")
        t_hi = _require_finite_float(t_max, "t_max")
        bc = _require_finite_float(b_clip, "b_clip")
        atol = _require_finite_float(accept_tol, "accept_tol")
        rl2 = _require_finite_float(ridge_l2, "ridge_l2")
        max_it = _require_nonbool_int(max_newton_iters, "max_newton_iters")
        if not (0.05 <= t_lo < 1.0 < t_hi <= 20.0):
            raise ValueError(f"invalid temperature bounds t_min={t_lo}, t_max={t_hi}")
        if bc <= 0.0 or max_it < 1:
            raise ValueError("b_clip must be > 0 and max_newton_iters >= 1")
        if atol < 0.0 or rl2 < 0.0:
            raise ValueError(f"accept_tol ({atol}) and ridge_l2 ({rl2}) must be >= 0")
        self.t_min = t_lo
        self.t_max = t_hi
        self.b_clip = bc
        self.accept_tol = atol
        self.max_newton_iters = max_it
        self.ridge_l2 = rl2
        self.enabled = _require_strict_bool_flag(enabled, "enabled")
        self.params_by_partition: dict[int, tuple[float, float]] = {}
        self.fit_diagnostics: dict[int, dict[str, float | bool]] = {}

    @staticmethod
    def _apply_centered_transform(
        raw_logits: np.ndarray,
        *,
        inv_t: float,
        b_surv: float,
        out_dtype: np.dtype[Any],
    ) -> tuple[np.ndarray, bool]:
        """Overflow-safe shift-invariant recentering + `(1/T, b_surv)` cast (`T11-B-P0-04`)."""
        x64 = raw_logits.astype(np.float64, copy=False)
        fin = np.all(np.isfinite(x64), axis=-1, keepdims=True)
        x_safe = np.where(fin, x64, 0.0)
        row_max = np.max(x_safe, axis=-1, keepdims=True)
        row_min = np.min(x_safe, axis=-1, keepdims=True)
        f64_max = float(np.finfo(np.float64).max)
        max_mag = float(np.finfo(out_dtype).max)
        safe_limit = 0.99 * max_mag
        inv_t_f = float(inv_t)
        b_abs = abs(float(b_surv))
        if inv_t_f <= 0.0 or not math.isfinite(inv_t_f) or b_abs >= safe_limit:
            return raw_logits, False
        # `T11-B-P0-04`: `half_span <= 0.495*f64_max` stops FP64 subtract overflow when `inv_t<1`!
        half_span = 0.5 * row_max - 0.5 * row_min
        max_center_ok = (half_span <= 0.495 * f64_max) & (
            half_span <= ((safe_limit - b_abs) / (2.0 * inv_t_f))
        )
        rep_ok = half_span <= ((safe_limit - b_abs) / inv_t_f)
        if not bool(np.all(np.where(fin, rep_ok, True))):
            return raw_logits, False
        mid_center = 0.5 * row_max + 0.5 * row_min
        center = np.where(max_center_ok, row_max, mid_center)
        x_cent = x_safe - center
        out = x_cent * inv_t_f
        out[..., 2] = out[..., 2] + float(b_surv)
        in_range = np.all(np.isfinite(out) & (np.abs(out) <= max_mag), axis=-1, keepdims=True)
        if not bool(np.all(np.where(fin, in_range, True))):
            return raw_logits, False
        out_clean = np.where(fin, out, x64)
        out_cast = out_clean.astype(out_dtype, copy=False)
        # `T12-B-P0-05`: Verify midpoint-centered rows preserve target softmax (no `b_surv` loss!)
        mid_used = fin & (~max_center_ok)
        if bool(np.any(mid_used)):
            m_rows = np.squeeze(mid_used, axis=-1)
            x_m = x_safe[m_rows]
            o_m = out_cast.astype(np.float64, copy=False)[m_rows]
            rm_m = np.max(x_m, axis=-1, keepdims=True)
            dh_m = 0.5 * x_m - 0.5 * rm_m
            with np.errstate(over="ignore"):
                zh_m = dh_m * inv_t_f
                zh_m[..., 2] = np.where(
                    np.isfinite(zh_m[..., 2]), zh_m[..., 2] + 0.5 * float(b_surv), zh_m[..., 2]
                )
                sh_m = np.where(
                    np.isfinite(zh_m), zh_m - np.max(zh_m, axis=-1, keepdims=True), -np.inf
                )
            ez_t = np.where(sh_m >= -375.0, np.exp(2.0 * np.maximum(sh_m, -375.0)), 0.0)
            p_tgt = ez_t / np.sum(ez_t, axis=-1, keepdims=True)
            ro_m = np.max(o_m, axis=-1, keepdims=True)
            so_m = 0.5 * o_m - 0.5 * ro_m
            ez_o = np.where(so_m >= -375.0, np.exp(2.0 * np.maximum(so_m, -375.0)), 0.0)
            p_out = ez_o / np.sum(ez_o, axis=-1, keepdims=True)
            prob_tol = 1e-4 if out_dtype == np.float32 else 1e-9
            if not bool(np.all(np.isfinite(p_out)) and np.max(np.abs(p_out - p_tgt)) <= prob_tol):
                return raw_logits, False
        return out_cast, True

    def fit_cal_stage2(
        self,
        *,
        hazard_logits: np.ndarray,
        fp_outcome: np.ndarray,
        fp_hit_step: np.ndarray,
        fit_end_day: int,
        days: np.ndarray | None = None,
        mat_days: np.ndarray | None = None,
        asset_ids: np.ndarray | None = None,
        weights_kish: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        fm8_partition_ids: np.ndarray | None = None,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
    ) -> dict[int, dict[str, float | bool]]:
        """Fit per-FM-8 `(T_fp, b_surv)` strictly on Mode-A `cal_stage2` with damped Newton."""
        fit_cap = assert_discovery_day_sealed(
            fit_end_day, label="CausalFP2ParamCalibrator3E.fit", max_allowed_day=max_allowed_day
        )
        raw_logits = _require_safe_np_fp_array(hazard_logits, "hazard_logits")
        logits = raw_logits.astype(np.float64, copy=False)
        if logits.ndim != 3 or logits.shape[1] < 1 or logits.shape[2] != 3:
            raise ValueError(f"hazard_logits must be (N, J>=1, 3), got {logits.shape}")
        n, num_steps, _ = logits.shape
        oc = _require_safe_np_int64_1d(fp_outcome, n, "fp_outcome")
        hs = _require_safe_np_int64_1d(fp_hit_step, n, "fp_hit_step")
        d_arr = _require_safe_np_int64_1d(days, n, "days") if days is not None else None
        m_arr = _require_safe_np_int64_1d(mat_days, n, "mat_days") if mat_days is not None else None
        w_all = (
            _require_safe_np_fp_1d(weights_kish, n, "weights_kish").astype(np.float64, copy=False)
            if weights_kish is not None
            else np.ones((n,), dtype=np.float64)
        )
        vm = (
            _require_strict_np_bool_1d(valid_mask, n, "valid_mask")
            if valid_mask is not None
            else np.ones((n,), dtype=np.bool_)
        )
        if fm8_partition_ids is None:
            pid = np.full((n,), int(self.active_fm8_codes[0]), dtype=np.int64)
            codes_to_fit = (int(self.active_fm8_codes[0]),)
        else:
            pid = _require_safe_np_int64_1d(fm8_partition_ids, n, "fm8_partition_ids")
            legal = np.isin(pid, np.asarray(self.active_fm8_codes, dtype=np.int64))
            if np.any((pid >= 0) & (~legal)):
                raise ValueError(
                    f"ILLEGAL_FM8_PARTITION_CODE: pids must be in {self.active_fm8_codes}"
                )
            codes_to_fit = self.active_fm8_codes

        # `T10-B-P0-04`: Explicit maturity dates are MANDATORY for dated cal_stage2 FP fits!
        if m_arr is None:
            raise CausalityViolationError(
                "MISSING_FP_CAL_MAT_DAYS: explicit mat_days is required for "
                "CausalFP2ParamCalibrator3E.fit_cal_stage2"
            )

        # Enforce strict Mode-A, Reserve & cross-Reserve seals on per-row days/mat_days!
        mat_ok = np.ones((n,), dtype=np.bool_)
        if d_arr is not None and n > 0:
            if np.any(d_arr < MIN_VALID_EPOCH_DAY):
                raise SealViolationError("PRE_DS1_EPOCH_DAY_VIOLATION in fp_cal days")
            if np.any(d_arr >= MODE_B_EPOCH_DAY):
                raise SealViolationError("MODE_B_VIOLATION in fp_cal days")
            if np.any(d_arr > DEV_END_EPOCH_DAY) or np.any(d_arr > fit_cap):
                raise SealViolationError(
                    f"FUTURE_OR_EVAL_SEAL_VIOLATION in fp_cal days > fit_end_day={fit_cap}"
                )
            if np.any((d_arr >= RESERVE_START_DAY) & (d_arr <= RESERVE_END_DAY)):
                raise SealViolationError("RESERVE_SEAL_VIOLATION in fp_cal days")
        if n > 0:
            if np.any(m_arr < MIN_VALID_EPOCH_DAY):
                raise SealViolationError("PRE_DS1_EPOCH_DAY_VIOLATION in fp_cal mat_days")
            if np.any(m_arr >= MODE_B_EPOCH_DAY):
                raise SealViolationError("MODE_B_MAT_DAY_VIOLATION in fp_cal mat_days")
            if np.any((m_arr >= RESERVE_START_DAY) & (m_arr <= RESERVE_END_DAY)):
                raise SealViolationError("RESERVE_MAT_DAY_VIOLATION in fp_cal mat_days")
            if d_arr is not None:
                if np.any(m_arr < d_arr):
                    raise CausalityViolationError("FP_CAL_MAT_BEFORE_ORIGIN_DAY")
                if np.any((d_arr <= RESERVE_END_DAY) & (m_arr >= RESERVE_START_DAY)):
                    raise SealViolationError("RESERVE_SPANNING_MAT_DAY_VIOLATION in fp_cal")
            mat_ok = m_arr <= fit_cap

        self.params_by_partition.clear()
        self.fit_diagnostics.clear()
        if not self.enabled or n == 0:
            return {}

        hs_ok = (hs >= 0) & (hs < num_steps)
        oc_ok = (oc == FP_OUTCOME_SURVIVE) | (
            np.isin(
                oc,
                (
                    FP_OUTCOME_UP_HIT,
                    FP_OUTCOME_DOWN_HIT,
                    FP_OUTCOME_AMBIGUOUS,
                    FP_OUTCOME_RIGHT_CENSORED,
                ),
            )
            & hs_ok
        )
        base_ok = (
            vm
            & mat_ok
            & oc_ok
            & np.all(np.isfinite(logits), axis=(1, 2))
            & np.isfinite(w_all)
            & (w_all > 0.0)
        )

        a_lo = math.log(1.0 / self.t_max)
        a_hi = math.log(1.0 / self.t_min)

        for code in codes_to_fit:
            m_p = base_ok & (pid == int(code))
            if int(np.sum(m_p)) < 16:
                self.params_by_partition[int(code)] = (1.0, 0.0)
                self.fit_diagnostics[int(code)] = {
                    "accepted": False,
                    "t_fp": 1.0,
                    "b_surv": 0.0,
                    "n_samples": float(int(np.sum(m_p))),
                }
                continue
            lp = logits[m_p]
            op = oc[m_p]
            hp = hs[m_p]
            wp = w_all[m_p]

            raw_nll, raw_brier3, _, _, _ = _fp_logits_to_probs_and_nll_np(
                lp, op, hp, wp, inv_t=1.0, b_surv=0.0
            )

            def _obj(
                a_v: float,
                b_v: float,
                *,
                _lp: np.ndarray = lp,
                _op: np.ndarray = op,
                _hp: np.ndarray = hp,
                _wp: np.ndarray = wp,
            ) -> float:
                nll_v, _, _, _, _ = _fp_logits_to_probs_and_nll_np(
                    _lp,
                    _op,
                    _hp,
                    _wp,
                    inv_t=math.exp(a_v),
                    b_surv=b_v,
                    raise_on_unrepresentable=False,
                )
                return nll_v + 0.5 * self.ridge_l2 * (a_v * a_v + b_v * b_v)

            a_cur, b_cur = 0.0, 0.0
            f_cur = _obj(a_cur, b_cur)
            eps = 1e-4
            for _ in range(self.max_newton_iters):
                f_ap = _obj(min(a_hi, a_cur + eps), b_cur)
                f_am = _obj(max(a_lo, a_cur - eps), b_cur)
                f_bp = _obj(a_cur, min(self.b_clip, b_cur + eps))
                f_bm = _obj(a_cur, max(-self.b_clip, b_cur - eps))
                da = min(a_hi, a_cur + eps) - max(a_lo, a_cur - eps)
                db = min(self.b_clip, b_cur + eps) - max(-self.b_clip, b_cur - eps)
                ga = (f_ap - f_am) / max(da, 1e-8)
                gb = (f_bp - f_bm) / max(db, 1e-8)

                h_aa = max((f_ap - 2.0 * f_cur + f_am) / (eps * eps), 1e-4)
                h_bb = max((f_bp - 2.0 * f_cur + f_bm) / (eps * eps), 1e-4)
                f_pp = _obj(min(a_hi, a_cur + eps), min(self.b_clip, b_cur + eps))
                f_pm = _obj(min(a_hi, a_cur + eps), max(-self.b_clip, b_cur - eps))
                f_mp = _obj(max(a_lo, a_cur - eps), min(self.b_clip, b_cur + eps))
                f_mm = _obj(max(a_lo, a_cur - eps), max(-self.b_clip, b_cur - eps))
                h_ab = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps * eps)

                # Levenberg-Marquardt damped 2x2 symmetric solve
                damp = 1e-3
                d_aa = h_aa + damp
                d_bb = h_bb + damp
                det = d_aa * d_bb - h_ab * h_ab
                if det <= 1e-10:
                    step_a = -ga / max(d_aa, 1.0)
                    step_b = -gb / max(d_bb, 1.0)
                else:
                    step_a = -(d_bb * ga - h_ab * gb) / det
                    step_b = -(-h_ab * ga + d_aa * gb) / det
                if not (math.isfinite(step_a) and math.isfinite(step_b)):
                    break

                # Backtracking Armijo line search inside box constraints
                improved = False
                alpha = 1.0
                for _ in range(10):
                    a_try = float(np.clip(a_cur + alpha * step_a, a_lo, a_hi))
                    b_try = float(np.clip(b_cur + alpha * step_b, -self.b_clip, self.b_clip))
                    f_try = _obj(a_try, b_try)
                    if f_try < f_cur - 1e-12:
                        a_cur, b_cur, f_cur = a_try, b_try, f_try
                        improved = True
                        break
                    alpha *= 0.5
                if not improved or max(abs(step_a), abs(step_b)) < 1e-7:
                    break

            t_cand = math.exp(-a_cur)
            # `W3E-P0-05` + `T10-B-P0-06`: Score dual-gate strictly AFTER safe recentering & cast!
            deployed_cand, tx_ok = self._apply_centered_transform(
                raw_logits[m_p],
                inv_t=1.0 / t_cand,
                b_surv=b_cur,
                out_dtype=raw_logits.dtype,
            )
            if tx_ok:
                cal_nll, cal_brier3, _, _, _ = _fp_logits_to_probs_and_nll_np(
                    deployed_cand.astype(np.float64, copy=False),
                    op,
                    hp,
                    wp,
                    inv_t=1.0,
                    b_surv=0.0,
                )
                accepted = bool(
                    math.isfinite(cal_nll)
                    and math.isfinite(cal_brier3)
                    and (cal_nll < raw_nll - self.accept_tol)
                    and (cal_brier3 < raw_brier3 - self.accept_tol)
                )
            else:
                cal_nll, cal_brier3, accepted = raw_nll, raw_brier3, False
            if accepted:
                self.params_by_partition[int(code)] = (t_cand, b_cur)
            else:
                self.params_by_partition[int(code)] = (1.0, 0.0)
            self.fit_diagnostics[int(code)] = {
                "accepted": accepted,
                "t_fp": t_cand if accepted else 1.0,
                "b_surv": b_cur if accepted else 0.0,
                "raw_nll": raw_nll,
                "cal_nll": cal_nll if accepted else raw_nll,
                "raw_brier3": raw_brier3,
                "cal_brier3": cal_brier3 if accepted else raw_brier3,
                "n_samples": float(int(np.sum(m_p))),
            }
        return dict(self.fit_diagnostics)

    def transform_logits(
        self,
        hazard_logits: np.ndarray,
        *,
        fm8_partition_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply calibrated `(T_fp, b_surv)` per FM-8 partition (`0-ULP` when OFF or identity!)."""
        arr = _require_safe_np_fp_array(hazard_logits, "hazard_logits")
        if arr.ndim != 3 or arr.shape[1] < 1 or arr.shape[2] != 3:
            raise ValueError(f"hazard_logits must be (N, J>=1, 3), got {arr.shape}")
        n = int(arr.shape[0])
        pid = _validate_np_fm8_pids(fm8_partition_ids, n, self.active_fm8_codes)
        if not self.enabled or not self.params_by_partition or n == 0:
            return arr
        if pid is None:
            default_code = int(self.active_fm8_codes[0])
            t_fp, b_sv = self.params_by_partition.get(default_code, (1.0, 0.0))
            if t_fp == 1.0 and b_sv == 0.0:
                return arr
            tx_out, tx_ok = self._apply_centered_transform(
                arr, inv_t=1.0 / t_fp, b_surv=b_sv, out_dtype=arr.dtype
            )
            if not tx_ok:
                raise ValueError(
                    "FP_CALIBRATION_TRANSFORM_OVERFLOW: calibrated logits exceed finite dtype range"
                )
            return tx_out

        any_non_id = any(
            (t_fp != 1.0 or b_sv != 0.0) for t_fp, b_sv in self.params_by_partition.values()
        )
        if not any_non_id:
            return arr
        out = arr.copy()
        for code, (t_fp, b_sv) in self.params_by_partition.items():
            if t_fp == 1.0 and b_sv == 0.0:
                continue
            m_p = pid == int(code)
            if np.any(m_p):
                tx_sub, tx_ok = self._apply_centered_transform(
                    arr[m_p], inv_t=1.0 / t_fp, b_surv=b_sv, out_dtype=arr.dtype
                )
                if not tx_ok:
                    raise ValueError(
                        "FP_CALIBRATION_TRANSFORM_OVERFLOW: calibrated logits exceed finite "
                        f"dtype range on FM-8 partition {code}"
                    )
                out[m_p] = tx_sub
        return out


# =============================================================================
# 2. Pillar 3E-4 — Standalone Per-Family (`F1..F5`) SFT Recipe & Optimizer Groups
# =============================================================================


@dataclass(frozen=True)
class Wave3EFamilySFTRecipe:
    """Standalone per-family (`F1..F5`, `#419`) Phase-2 SFT hyperparameters & role rules."""

    family: str
    lr_head: float
    lr_trunk: float
    eta_ratio: float
    muon_lr_scale: float
    weight_decay: float
    wd_muon: float  # Exact AS6-08: weight_decay / muon_lr_scale
    lambda_0_fisher_l2sp: float
    max_norm_trunk: float
    max_norm_readout: float
    lp_ft_epochs: int
    warmup_frac: float
    wsd_cooldown_frac: float
    min_lr_ratio: float
    poles_lr_scale: float = 1.0
    router_lr_scale: float = 1.0
    member_loss_weight: float = 0.0
    ensemble_loss_weight: float = 1.0
    unanchored_substrings: tuple[str, ...] = ()
    no_decay_substrings: tuple[str, ...] = ()
    adamw_decay_substrings: tuple[str, ...] = ()


_WAVE3E_FAMILY_RECIPES: dict[str, Wave3EFamilySFTRecipe] = {
    "F1": Wave3EFamilySFTRecipe(
        family="F1",
        lr_head=5.0e-4,
        lr_trunk=2.0e-4,
        eta_ratio=0.40,
        muon_lr_scale=5.0,
        weight_decay=1.0e-2,
        wd_muon=1.0e-2 / 5.0,
        lambda_0_fisher_l2sp=0.08,
        max_norm_trunk=2.0,
        max_norm_readout=0.5,
        lp_ft_epochs=1,
        warmup_frac=0.10,
        wsd_cooldown_frac=0.25,
        min_lr_ratio=0.05,
        unanchored_substrings=(),
        no_decay_substrings=(
            "beta",
            "theta",
            "alpha",
            "lambda",
            "tau_raw",
            "householder_u",
            "norm",
            "bias",
        ),
        adamw_decay_substrings=("zero_init_gate", "head", "readout"),
    ),
    "F2": Wave3EFamilySFTRecipe(
        family="F2",
        lr_head=5.0e-4,
        lr_trunk=1.5e-4,
        eta_ratio=0.30,
        muon_lr_scale=5.0,
        weight_decay=1.0e-2,
        wd_muon=1.0e-2 / 5.0,
        lambda_0_fisher_l2sp=0.12,
        max_norm_trunk=2.0,
        max_norm_readout=0.5,
        lp_ft_epochs=1,
        warmup_frac=0.10,
        wsd_cooldown_frac=0.25,
        min_lr_ratio=0.05,
        poles_lr_scale=0.50,
        unanchored_substrings=("sphere", "edge_queries"),
        no_decay_substrings=(
            "omega",
            "omega_raw",
            "gamma",
            "gamma_raw",
            "sphere",
            "edge_queries",
            "basal_b",
            "norm",
            "bias",
        ),
        adamw_decay_substrings=(
            "w_td",
            "w_h",
            "w_x",
            "w_e",
            "w_o",
            "top_down",
            "sn_h",
            "sn_x0",
            "sn_err",
            "sn_out",
            "st_pc_pred",
            "spectral_linear",
            "pc_cycle",
            "hrr_hopfield",
            "replay_memory",
            "three_factor_plasticity",
            "u_fast",
            "v_fast",
            "area_u",
            "area_v",
            "readback",
            "drift_in_proj",
            "shock_in_proj",
            "mkt_bypass",
            "sec_bypass",
            "so2_phase_proj",
            "st_pc_out",
            "ecd.out_proj",
            "rmt_proj",
            "regime_proj",
            "apical_gate_net",
            "apical_mod_net",
            "polar_alpha_head",
            "decoupled_head",
            "active_inference_pi",
            "zero_init_gate",
            "head",
            "readout",
        ),
    ),
    "F3": Wave3EFamilySFTRecipe(
        family="F3",
        lr_head=5.0e-4,
        lr_trunk=2.0e-4,
        eta_ratio=0.40,
        muon_lr_scale=3.0,
        weight_decay=1.0e-2,
        wd_muon=1.0e-2 / 3.0,
        lambda_0_fisher_l2sp=0.08,
        max_norm_trunk=2.0,
        max_norm_readout=0.5,
        lp_ft_epochs=1,
        warmup_frac=0.10,
        wsd_cooldown_frac=0.25,
        min_lr_ratio=0.05,
        router_lr_scale=0.50,
        unanchored_substrings=("router", "routers", "router_gate"),
        no_decay_substrings=(
            "router",
            "routers",
            "rls.phi_proj",
            "rls.out_proj",
            "landmarks",
            "depth_gate_logits",
            "phase1_val_gate_proj",
            "post_sdpa_gate_proj",
            "norm",
            "bias",
        ),
        adamw_decay_substrings=("head", "readout"),
    ),
    "F4": Wave3EFamilySFTRecipe(
        family="F4",
        lr_head=5.0e-4,
        lr_trunk=1.5e-4,
        eta_ratio=0.30,
        muon_lr_scale=3.0,
        weight_decay=1.0e-2,
        wd_muon=1.0e-2 / 3.0,
        lambda_0_fisher_l2sp=0.10,
        max_norm_trunk=2.0,
        max_norm_readout=0.5,
        lp_ft_epochs=1,
        warmup_frac=0.10,
        wsd_cooldown_frac=0.25,
        min_lr_ratio=0.05,
        unanchored_substrings=(
            "router",
            "routers",
            "var_ctx_proj",
            "var_h_proj",
            ".tool_probe",
            ".tool_bias_in",
            ".tool_sig_emb",
            ".tool_sig_gate",
            ".tool_out_gain",
            "cluster_anchors",
            "sphere",
            "mhc_logits",
        ),
        no_decay_substrings=(
            "router",
            "routers",
            "cluster_anchors",
            "sphere",
            "mhc_logits",
            ".tool_bias_in",
            ".tool_sig_emb",
            ".tool_sig_gate",
            ".tool_out_gain",
            ".tool_probe",
            "var_ctx_proj",
            "var_h_proj",
            "norm",
            "bias",
        ),
        adamw_decay_substrings=(
            "spectral",
            "drive_proj",
            "tau_proj",
            ".tool_basis_in",
            "arsenal_mlp.w_down",
            "arsenal_mlp.w_up",
            "head",
            "readout",
        ),
    ),
    "F5": Wave3EFamilySFTRecipe(
        family="F5",
        lr_head=6.0e-4,
        lr_trunk=2.0e-4,
        eta_ratio=1.0 / 3.0,
        muon_lr_scale=3.0,
        weight_decay=1.0e-2,
        wd_muon=1.0e-2 / 3.0,
        lambda_0_fisher_l2sp=0.06,
        max_norm_trunk=2.0,
        max_norm_readout=0.5,
        lp_ft_epochs=1,
        warmup_frac=0.10,
        wsd_cooldown_frac=0.25,
        min_lr_ratio=0.05,
        member_loss_weight=0.85,
        ensemble_loss_weight=0.15,
        unanchored_substrings=(
            ".r1",
            ".r2",
            ".s1",
            ".s2",
            ".b1",
            ".b2",
            ".r_skip",
            ".r_in",
            ".r_mid",
            ".r_out",
            ".s_in",
            ".s_mid",
            ".s_out",
            ".skip_scale",
            "tabm_adapter",
        ),
        no_decay_substrings=(
            ".r1",
            ".r2",
            ".s1",
            ".s2",
            ".b1",
            ".b2",
            ".r_skip",
            ".r_in",
            ".r_mid",
            ".r_out",
            ".s_in",
            ".s_mid",
            ".s_out",
            ".skip_scale",
            "feature_scale",
            "mhc_logits",
            "norm",
            "bias",
        ),
        adamw_decay_substrings=(
            ".w2",
            "res_linear",
            "g1_gate",
            ".landmarks",
            "router_h",
            "router_reg",
            "router",
            "mem_fast",
            "mem_med",
            "mem_slow",
            "memory_bank",
            "replay_memory",
            "titans",
            "hrr",
            "head",
            "readout",
        ),
    ),
}


def get_wave3e_family_sft_recipe(family: str) -> Wave3EFamilySFTRecipe:
    """Return the exact standalone Table-5.1 Phase-2 SFT recipe for `family in F1..F5`."""
    fam = validate_standalone_family(family)
    return _WAVE3E_FAMILY_RECIPES[fam]


_G5_NON_MUON_SEGMENTS: tuple[str, ...] = (
    "delta_mem",
    "enc_tabm_skip",
    "neuromod_memory",
)


def _matches_any(name_lower: str, patterns: tuple[str, ...]) -> bool:
    """Exact dot-segment/leaf matcher (`NEON-P0-02` / `CARBON-P0-01`: zero bare collisions!)."""
    parts = tuple(name_lower.split("."))
    leaf = parts[-1]
    parents = parts[:-1]
    for pat in patterns:
        if pat.startswith("."):
            # Strict leaf-only match (e.g., `.r1` matches `tabm.r1`/`r1`, NOT `r1_proj.weight`!)
            if leaf == pat[1:]:
                return True
        elif "." in pat:
            # Qualified multi-segment path match (e.g., `rls.out_proj`)
            pat_parts = tuple(pat.split("."))
            p_len = len(pat_parts)
            for idx in range(len(parts) - p_len + 1):
                if parts[idx : idx + p_len] == pat_parts:
                    return True
            # Also match parent segment with prefix + exact next segment (e.g. `rls_head.out_proj`)
            if p_len == 2:
                p0, p1 = pat_parts
                for idx in range(len(parts) - 1):
                    if p0 in parts[idx] and parts[idx + 1] == p1:
                        return True
        elif pat == "bias":
            if leaf == "bias" or leaf.endswith("_bias"):
                return True
        elif pat == "norm":
            if any(
                seg in ("norm", "ln", "rmsnorm", "layernorm")
                or seg.endswith("_norm")
                or seg.endswith("norm")
                or seg.startswith("norm_")
                for seg in parts
            ):
                return True
        elif pat == "router":
            if any(
                seg in ("router", "routers") or seg.endswith("_router") or seg.startswith("router_")
                for seg in parts
            ):
                return True
        elif pat == "head":
            if any(
                seg in ("head", "heads", "head_a", "head_b", "fp_head", "cs_head", "mkt_head")
                or (seg.endswith("_head") and seg != "tabm_head")
                for seg in parts
            ):
                return True
        elif pat == "spectral":
            if any(
                seg == "spectral"
                or seg.startswith("spectral_")
                or seg.endswith("_spectral")
                or seg.startswith("sn_")
                for seg in parts
            ):
                return True
        elif pat == "sphere":
            if any("sphere" in seg or seg == "cluster_anchors" for seg in parts):
                return True
        elif pat in parts or pat in parents or leaf == pat:
            return True
    return False


def _is_g5_backbone_non_muon(name_lower: str) -> bool:
    """Detect `#1003 G5` backbone modules (`delta_mem`, `enc_tabm_skip`, `neuromod_memory`)."""
    parts = name_lower.split(".")
    for seg in parts:
        if seg in _G5_NON_MUON_SEGMENTS or seg.startswith("sn_"):
            return True
    return False


def _is_muon_eligible_shape(p: nn.Parameter, family: str = "F1") -> bool:
    """ScheduleFreeMuonOptimizer shape guard (`F4`/`F5` strictly 2D; `F1..F3` 2D/3D, dims >= 2)."""
    allowed_ndims = (2,) if family in ("F4", "F5") else (2, 3)
    return (p.ndim in allowed_ndims) and (min(int(p.shape[-2]), int(p.shape[-1])) >= 2)


def _classify_explicit_v15_role(role: Any) -> str | None:
    """Normalize exact + Wave 3D `_v15_param_role` strings (`CARBON-P0-01`)."""
    if not isinstance(role, str) or not role:
        return None
    rl = role.lower()
    if rl == "pole" or "pole" in rl:
        return "pole"
    if rl == "router" or "router" in rl:
        return "router"
    if rl == "no_decay" or "no_decay" in rl or "scalar" in rl or "sphere" in rl:
        return "no_decay"
    if rl == "adamw_decay" or "zero_init" in rl or "adamw" in rl or "head" in rl:
        return "adamw_decay"
    if rl == "muon" or "muon" in rl:
        return "muon"
    return None


def build_wave3e_family_optimizer_groups(
    family: str,
    trunk_named_params: Iterable[tuple[str, nn.Parameter]],
    readout_named_params: Iterable[tuple[str, nn.Parameter]],
    *,
    weight_decay_override: float | None = None,
) -> list[dict[str, Any]]:
    """Build exact `INV-156/157` + `AS6-08` single-owner optimizer param groups (`D2` cured!).

    Guarantees:
      - Exact single ownership (zero duplicate `id(p)` across trunk/readout/groups).
      - Exact `AS6-08` decay equivalence: for every `use_muon=True` group,
        `lr_muon * wd_muon == lr_trunk * wd` (kills `D2`'s `3x-5x` excess SSL trunk decay!).
      - Differential trunk (`lr_trunk`) vs readout (`lr_head`), `F2` pole LR (`0.5x`),
        and `F3` router LR (`0.5x`).
      - Respects explicit `param._v15_param_role` tags when attached, with deterministic fallback.
    """
    recipe = get_wave3e_family_sft_recipe(family)
    wd = recipe.weight_decay if weight_decay_override is None else float(weight_decay_override)
    if not math.isfinite(wd) or wd < 0.0:
        raise ValueError(f"weight_decay must be finite >= 0, got {wd}")
    wd_muon = wd / recipe.muon_lr_scale

    seen_ids: set[int] = set()
    trunk_muon: list[nn.Parameter] = []
    trunk_adamw_decay: list[nn.Parameter] = []
    trunk_adamw_nodecay: list[nn.Parameter] = []
    trunk_poles_nodecay: list[nn.Parameter] = []
    trunk_router_nodecay: list[nn.Parameter] = []
    readout_decay: list[nn.Parameter] = []
    readout_nodecay: list[nn.Parameter] = []

    for name, p in trunk_named_params:
        if not p.requires_grad:
            continue
        reject_low_precision_dtype(p, f"trunk.{name}")
        pid = id(p)
        if pid in seen_ids:
            raise ValueError(f"INV156_DUPLICATE_PARAM: {name}")
        seen_ids.add(pid)

        role = _classify_explicit_v15_role(getattr(p, "_v15_param_role", None))
        is_sphere = bool(getattr(p, "_v15_sphere_manifold", False))
        is_zero_init = bool(
            getattr(p, "_v15_zero_init", False) or getattr(p, "_f2_zero_init_gate", False)
        )
        is_f2_spectral = bool(getattr(p, "_f2_spectral_exempt", False))
        muon_ok = _is_muon_eligible_shape(p, recipe.family)
        nl = name.lower()
        if role == "pole" or (
            recipe.family == "F2" and _matches_any(nl, ("omega", "omega_raw", "gamma", "gamma_raw"))
        ):
            trunk_poles_nodecay.append(p)
        elif role == "router" or (recipe.family == "F3" and _matches_any(nl, ("router",))):
            if recipe.family == "F3":
                trunk_router_nodecay.append(p)
            else:
                trunk_adamw_nodecay.append(p)
        elif (
            role == "no_decay"
            or is_sphere
            or p.ndim < 2
            or _matches_any(nl, recipe.no_decay_substrings)
        ):
            trunk_adamw_nodecay.append(p)
        elif (
            role == "adamw_decay"
            or is_zero_init
            or is_f2_spectral
            or _is_g5_backbone_non_muon(nl)
            or _matches_any(nl, recipe.adamw_decay_substrings)
        ):
            trunk_adamw_decay.append(p)
        elif (role == "muon" or p.ndim in (2, 3)) and muon_ok:
            trunk_muon.append(p)
        else:
            trunk_adamw_decay.append(p)

    for name, p in readout_named_params:
        if not p.requires_grad:
            continue
        reject_low_precision_dtype(p, f"readout.{name}")
        pid = id(p)
        if pid in seen_ids:
            raise ValueError(f"INV156_OVERLAPPING_TRUNK_READOUT_PARAM: {name}")
        seen_ids.add(pid)
        role = _classify_explicit_v15_role(getattr(p, "_v15_param_role", None))
        nl = name.lower()
        if role == "no_decay" or p.ndim < 2 or _matches_any(nl, ("norm", "bias")):
            readout_nodecay.append(p)
        else:
            readout_decay.append(p)

    groups: list[dict[str, Any]] = []
    if trunk_muon:
        groups.append(
            {
                "name": f"{recipe.family}_trunk_muon",
                "role": "trunk",
                "params": trunk_muon,
                "lr": recipe.lr_trunk * recipe.muon_lr_scale,
                "base_lr": recipe.lr_trunk * recipe.muon_lr_scale,
                "weight_decay": wd_muon,
                "use_muon": True,
                "muon_lr_scale": recipe.muon_lr_scale,
            }
        )
    if trunk_adamw_decay:
        groups.append(
            {
                "name": f"{recipe.family}_trunk_adamw_decay",
                "role": "trunk",
                "params": trunk_adamw_decay,
                "lr": recipe.lr_trunk,
                "base_lr": recipe.lr_trunk,
                "weight_decay": wd,
                "use_muon": False,
                "muon_lr_scale": 1.0,
            }
        )
    if trunk_adamw_nodecay:
        groups.append(
            {
                "name": f"{recipe.family}_trunk_adamw_nodecay",
                "role": "trunk",
                "params": trunk_adamw_nodecay,
                "lr": recipe.lr_trunk,
                "base_lr": recipe.lr_trunk,
                "weight_decay": 0.0,
                "use_muon": False,
                "muon_lr_scale": 1.0,
            }
        )
    if trunk_poles_nodecay:
        lr_poles = recipe.lr_trunk * recipe.poles_lr_scale
        groups.append(
            {
                "name": f"{recipe.family}_trunk_poles_nodecay",
                "role": "trunk",
                "params": trunk_poles_nodecay,
                "lr": lr_poles,
                "base_lr": lr_poles,
                "weight_decay": 0.0,
                "use_muon": False,
                "muon_lr_scale": 1.0,
            }
        )
    if trunk_router_nodecay:
        lr_router = recipe.lr_trunk * recipe.router_lr_scale
        groups.append(
            {
                "name": f"{recipe.family}_trunk_router_nodecay",
                "role": "trunk",
                "params": trunk_router_nodecay,
                "lr": lr_router,
                "base_lr": lr_router,
                "weight_decay": 0.0,
                "use_muon": False,
                "muon_lr_scale": 1.0,
            }
        )
    if readout_decay:
        groups.append(
            {
                "name": f"{recipe.family}_readout_decay",
                "role": "readout",
                "params": readout_decay,
                "lr": recipe.lr_head,
                "base_lr": recipe.lr_head,
                "weight_decay": wd,
                "use_muon": False,
                "muon_lr_scale": 1.0,
            }
        )
    if readout_nodecay:
        groups.append(
            {
                "name": f"{recipe.family}_readout_nodecay",
                "role": "readout",
                "params": readout_nodecay,
                "lr": recipe.lr_head,
                "base_lr": recipe.lr_head,
                "weight_decay": 0.0,
                "use_muon": False,
                "muon_lr_scale": 1.0,
            }
        )
    return groups


# =============================================================================
# 3. Pillar 3E-2 — Clean Two-Phase LP-FT, Split Clip, Fisher-L2-SP & Frozen RL
# =============================================================================


def _foreach_clip_group_no_sync_(
    params: Iterable[nn.Parameter],
    *,
    max_norm: float,
    eps: float = 1e-12,
) -> Tensor:
    """Zero-sync `torch._foreach_norm` L2 grad clipping (fail-safe zeroes non-finite norms)."""
    param_tuple = tuple(params)
    grads = [p.grad for p in param_tuple if p.grad is not None]
    if not grads:
        dev = param_tuple[0].device if param_tuple else torch.device("cpu")
        return torch.zeros((), device=dev, dtype=torch.float64)
    for g in grads:
        reject_low_precision_dtype(g, "grad")
    dev = grads[0].device
    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
        per_norms = torch._foreach_norm(grads, ord=2.0)
        total_norm = torch.linalg.vector_norm(
            torch.stack([n.to(dtype=torch.float64) for n in per_norms]), ord=2.0
        )
        is_fin = torch.isfinite(total_norm)
        safe_norm = torch.where(is_fin, total_norm, torch.ones_like(total_norm))
        coef = (float(max_norm) / (safe_norm + float(eps))).clamp(max=1.0)
        coef = torch.where(is_fin, coef, torch.zeros_like(coef))
        # `W3E-P0-09`: Zero non-finite grads via on-device mask BEFORE scaling (`0 * NaN = NaN`!).
        not_fin = ~is_fin
        for g in grads:
            g.masked_fill_(not_fin, 0.0)
        # Apply scalar tensor scale without any host sync!
        coef_f32 = coef.to(dtype=torch.float32)
        f32_grads = [g for g in grads if g.dtype == torch.float32]
        f64_grads = [g for g in grads if g.dtype == torch.float64]
        if f32_grads:
            torch._foreach_mul_(f32_grads, coef_f32)
        if f64_grads:
            torch._foreach_mul_(f64_grads, coef)
    return total_norm


def clip_trunk_and_readout_grads_split_(
    trunk_params: Iterable[nn.Parameter],
    readout_params: Iterable[nn.Parameter],
    *,
    max_norm_trunk: float = 2.0,
    max_norm_readout: float = 0.5,
    eps: float = 1e-12,
) -> tuple[Tensor, Tensor]:
    """Zero-sync split gradient clipping (`D8`: readout spikes NEVER crush trunk updates!)."""
    if _require_finite_float(max_norm_trunk, "max_norm_trunk") <= 0.0 or (
        _require_finite_float(max_norm_readout, "max_norm_readout") <= 0.0
    ):
        raise ValueError("max_norm_trunk and max_norm_readout must be strictly positive")
    t_norm = _foreach_clip_group_no_sync_(trunk_params, max_norm=max_norm_trunk, eps=eps)
    r_norm = _foreach_clip_group_no_sync_(readout_params, max_norm=max_norm_readout, eps=eps)
    return t_norm, r_norm


class CleanTwoPhaseLPFTDriver3E:
    """Clean 2-phase `LP-FT` driver + `WSD 1-sqrt` + `BEMA-Tail` (`D1` & `D8` cured!).

    Lifecycle:
      1. `start_phase2a_lp`: freezes trunk (`requires_grad=False`, `grad=None`), creates dedicated
         readout-only `opt_lp` (`opt_a is None`, `wsd_clock == 0`).
      2. `transition_to_phase2b_ft`: destroys `opt_lp`, unfreezes trunk, constructs a **fresh
         synchronized `opt_a`** with `AS6-08` `wd_muon = wd / muon_lr_scale` and differential
         `lr_trunk / lr_head` so `weight_sum == 0` simultaneously on trunk & readout (eliminating
         the `10x` Epoch-2 ScheduleFree-Muon unfreeze impulse!).
      3. `apply_ft_step_schedule_`: applies `10%` linear trunk warmup + constant plateau + `25%`
         `WSD 1-sqrt` cooldown + optional lag-free `BEMA-Tail` (`Block & Zhang, 2025`).
    """

    def __init__(
        self,
        *,
        family: str,
        bema_kappa: float = 0.5,
        bema_eta: float = 0.5,
        bema_lag_scale: float = 1.0,
        enabled: bool = True,
    ) -> None:
        self.family = validate_standalone_family(family)
        self.recipe = get_wave3e_family_sft_recipe(self.family)
        self.bema_kappa = float(bema_kappa)
        self.bema_eta = float(bema_eta)
        self.bema_lag_scale = float(bema_lag_scale)
        self.enabled = _require_strict_bool_flag(enabled, "enabled")

        self.phase: str = "idle"
        self.opt_lp: torch.optim.Optimizer | None = None
        self.opt_a: torch.optim.Optimizer | None = None
        self.ft_step: int = 0
        self.total_ft_steps: int = 0
        self.in_wsd_cooldown: bool = False
        self._bema_entered: bool = False
        self._bema_step: int = 0
        self._bema_anchor: dict[int, Tensor] = {}
        self._bema_ema: dict[int, Tensor] = {}
        self._bema_eval: dict[int, Tensor] = {}

    def start_phase2a_lp(
        self,
        trunk_modules: Iterable[nn.Module],
        readout_modules: Iterable[nn.Module],
        *,
        lr_head_lp: float | None = None,
        weight_decay: float | None = None,
    ) -> torch.optim.Optimizer | None:
        """Start Phase 2a Linear Probe: freeze trunk (`0` trunk state), train readouts only."""
        t_mods = tuple(trunk_modules)
        r_mods = tuple(readout_modules)
        if not self.enabled:
            return None
        for mod in t_mods:
            for p in mod.parameters():
                reject_low_precision_dtype(p, "trunk_param")
                p.requires_grad_(False)
                p.grad = None
        readout_decay: list[nn.Parameter] = []
        readout_nodecay: list[nn.Parameter] = []
        seen: set[int] = set()
        for mod in r_mods:
            for name, p in mod.named_parameters():
                reject_low_precision_dtype(p, f"readout.{name}")
                if id(p) in seen:
                    continue
                seen.add(id(p))
                p.requires_grad_(True)
                nl = name.lower()
                if p.ndim < 2 or _matches_any(nl, ("norm", "bias")):
                    readout_nodecay.append(p)
                else:
                    readout_decay.append(p)
        lr_lp = self.recipe.lr_head if lr_head_lp is None else float(lr_head_lp)
        wd = self.recipe.weight_decay if weight_decay is None else float(weight_decay)
        groups: list[dict[str, Any]] = []
        if readout_decay:
            groups.append({"params": readout_decay, "lr": lr_lp, "weight_decay": wd})
        if readout_nodecay:
            groups.append({"params": readout_nodecay, "lr": lr_lp, "weight_decay": 0.0})
        if not groups:
            raise ValueError("Phase 2a LP requires at least one trainable readout parameter")
        self.opt_a = None
        self.opt_lp = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
        self.phase = "phase2a_lp"
        self.ft_step = 0
        self.in_wsd_cooldown = False
        self._bema_entered = False
        self._bema_step = 0
        self._bema_anchor.clear()
        self._bema_ema.clear()
        self._bema_eval.clear()
        return self.opt_lp

    def transition_to_phase2b_ft(
        self,
        trunk_modules: Iterable[nn.Module],
        readout_modules: Iterable[nn.Module],
        *,
        total_ft_steps: int,
        weight_decay_override: float | None = None,
        optimizer_factory: Callable[[list[dict[str, Any]]], torch.optim.Optimizer] | None = None,
    ) -> torch.optim.Optimizer | None:
        """Destroy `opt_lp`, unfreeze trunk, and spawn fresh synced `opt_a` (`weight_sum=0`)."""
        t_mods = tuple(trunk_modules)
        r_mods = tuple(readout_modules)
        if int(total_ft_steps) < 1:
            raise ValueError(f"total_ft_steps must be >= 1, got {total_ft_steps}")
        if not self.enabled:
            return None

        # 1. Destroy Phase-2a LP optimizer completely (0 stale buffers carried into Phase 2b!)
        self.opt_lp = None

        # 2. Unfreeze trunk & collect named params
        trunk_named: list[tuple[str, nn.Parameter]] = []
        readout_named: list[tuple[str, nn.Parameter]] = []
        for idx, mod in enumerate(t_mods):
            for name, p in mod.named_parameters():
                p.requires_grad_(True)
                p.grad = None
                trunk_named.append((f"t{idx}.{name}", p))
        for idx, mod in enumerate(r_mods):
            for name, p in mod.named_parameters():
                p.requires_grad_(True)
                p.grad = None
                readout_named.append((f"r{idx}.{name}", p))

        groups = build_wave3e_family_optimizer_groups(
            self.family,
            trunk_named,
            readout_named,
            weight_decay_override=weight_decay_override,
        )
        if not groups:
            raise ValueError("Phase 2b FT requires at least one trainable parameter")

        if optimizer_factory is not None:
            self.opt_a = optimizer_factory(groups)
        else:
            # Clean decoupled AdamW fallback when ScheduleFreeMuonOptimizer factory is not supplied
            self.opt_a = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
        for g in self.opt_a.param_groups:
            g.setdefault("base_lr", float(g["lr"]))

        self.phase = "phase2b_ft"
        self.ft_step = 0
        self.total_ft_steps = int(total_ft_steps)
        self.in_wsd_cooldown = False
        self._bema_entered = False
        self._bema_step = 0
        self._bema_anchor.clear()
        self._bema_ema.clear()
        self._bema_eval.clear()
        return self.opt_a

    def compute_ft_lr_multipliers(
        self, ft_step: int, total_ft_steps: int
    ) -> tuple[float, float, bool]:
        """Return `(trunk_mult, head_mult, in_wsd_cooldown)` for `10%` warmup + `25%` WSD."""
        tot = max(1, int(total_ft_steps))
        step = max(0, min(int(ft_step), tot - 1))

        # Trunk warmup: 10% of FT steps, capped [20, 50] on full runs (scaled on tiny runs)
        raw_w = int(round(self.recipe.warmup_frac * tot))
        if tot >= 200:
            w_trunk = max(20, min(50, raw_w))
        else:
            w_trunk = max(1, raw_w)
        warmup_mult = min(1.0, float(step + 1) / float(w_trunk))

        # WSD 1-sqrt cooldown over final 25% of FT steps
        t_cool = max(1, int(round(self.recipe.wsd_cooldown_frac * tot)))
        cool_start = max(w_trunk, tot - t_cool)
        in_cool = step >= cool_start
        if in_cool:
            denom = max(1, tot - cool_start)
            p_cool = min(1.0, max(0.0, float(step - cool_start + 1) / float(denom)))
            r_min = self.recipe.min_lr_ratio
            wsd_mult = r_min + (1.0 - r_min) * (1.0 - math.sqrt(p_cool))
        else:
            wsd_mult = 1.0

        return warmup_mult * wsd_mult, wsd_mult, in_cool

    def apply_ft_step_schedule_(self, ft_step: int | None = None) -> tuple[float, float, bool]:
        """Update `opt_a` group LRs (`trunk` warmup + `WSD 1-sqrt`) and enter cooldown/BEMA once."""
        if not self.enabled or self.opt_a is None:
            return 1.0, 1.0, False
        step = self.ft_step if ft_step is None else int(ft_step)
        t_mult, h_mult, in_cool = self.compute_ft_lr_multipliers(step, self.total_ft_steps)
        for group in self.opt_a.param_groups:
            base_lr = float(group.setdefault("base_lr", float(group["lr"])))
            role = group.get("role", "trunk")
            group["lr"] = base_lr * (t_mult if role == "trunk" else h_mult)
        if in_cool and not self.in_wsd_cooldown:
            self.in_wsd_cooldown = True
            if hasattr(self.opt_a, "enter_wsd_cooldown") and callable(
                self.opt_a.enter_wsd_cooldown
            ):
                self.opt_a.enter_wsd_cooldown()
        self.ft_step = step + 1
        return t_mult, h_mult, in_cool

    def _opt_has_native_bema(self) -> bool:
        return bool(
            self.opt_a is not None
            and (
                getattr(self.opt_a, "use_wsd_bema_tail", False)
                or getattr(self.opt_a, "_bema_active", False)
            )
        )

    def update_bema_tail_(self, params: Iterable[nn.Parameter]) -> None:
        """Standalone lag-free Tail `BEMA` update (`Block & Zhang, 2025`, `0` host syncs!)."""
        param_tuple = tuple(params)
        if not self.enabled or not self.in_wsd_cooldown or self._opt_has_native_bema():
            return
        with torch.no_grad():
            if not self._bema_entered:
                for p in param_tuple:
                    reject_low_precision_dtype(p, "bema_param")
                self._bema_entered = True
                self._bema_step = 0
                for p in param_tuple:
                    snap = p.detach().clone()
                    self._bema_anchor[id(p)] = snap
                    self._bema_ema[id(p)] = snap.clone()
                    self._bema_eval[id(p)] = snap.clone()
                return
            self._bema_step += 1
            t_f = float(self._bema_step)
            beta_t = (1.0 + self.bema_lag_scale * t_f) ** (-self.bema_kappa)
            alpha_t = (1.0 + self.bema_lag_scale * t_f) ** (-self.bema_eta)
            for p in param_tuple:
                pid = id(p)
                ema = self._bema_ema.get(pid)
                anc = self._bema_anchor.get(pid)
                ev = self._bema_eval.get(pid)
                if ema is not None and anc is not None and ev is not None:
                    cur = p.detach()
                    ema.mul_(1.0 - beta_t).add_(cur, alpha=beta_t)
                    ev.copy_(ema).add_(cur - anc, alpha=alpha_t)

    def commit_bema_eval_(self, params: Iterable[nn.Parameter]) -> bool:
        """Idempotently materialize `theta_BEMA = alpha_t * (theta_t - theta_0) + theta_EMA_t`."""
        param_tuple = tuple(params)
        if (
            not self.enabled
            or self._opt_has_native_bema()
            or not self._bema_entered
            or self._bema_step <= 0
        ):
            return False
        with torch.no_grad():
            for p in param_tuple:
                ev = self._bema_eval.get(id(p))
                if ev is not None:
                    p.copy_(ev)
        return True


def extract_anchor_lrs_from_optimizer(opt: torch.optim.Optimizer) -> dict[int, float]:
    """Extract `AS6-08`-normalized LRs (`lr / muon_lr_scale`) per `id(p)` for Fisher `L2-SP`."""
    out: dict[int, float] = {}
    for group in opt.param_groups:
        lr_g = float(group["lr"])
        scale = float(group.get("muon_lr_scale", 1.0)) if group.get("use_muon", False) else 1.0
        eff_lr = lr_g / max(scale, 1e-12)
        for p in group["params"]:
            out[id(p)] = eff_lr
    return out


class DiagonalFisherL2SPAnchor3E:
    """Decoupled post-step Decaying Diagonal-Fisher `L2-SP` anchor (`D2/D3`, `0` Muon clash!).

    Applies post-orthogonalization decoupled proximal updates via `torch._foreach_*`:
      `theta_i <- theta_i - lr_eff * lambda_0 * (1 - 0.70 * u) * F_i * (theta_i - theta_ssl_i)`
    with `F_i in [0.1, 10.0]` while keeping family-specific plasticity weights (`F3/F4` routers,
    `F5` `TabM` `.r1/.r2/.s1/.s2`, biases, norms, and fresh SFT heads) 100% UNANCHORED!
    """

    _ALWAYS_EXEMPT_SUBSTRINGS: tuple[str, ...] = (
        "norm",
        "bias",
        "head_a",
        "head_b",
        "fp_head",
        "cs_head",
        "mkt_head",
        "readout",
    )

    def __init__(
        self,
        *,
        family: str,
        lambda_0: float | None = None,
        decay_end_frac: float = 0.30,
        fisher_min: float = 0.1,
        fisher_max: float = 10.0,
        cautious_anchor: bool = False,
        extra_exempt_substrings: Sequence[str] = (),
        enabled: bool = True,
    ) -> None:
        self.family = validate_standalone_family(family)
        self.recipe = get_wave3e_family_sft_recipe(self.family)
        self.lambda_0 = self.recipe.lambda_0_fisher_l2sp if lambda_0 is None else float(lambda_0)
        if not math.isfinite(self.lambda_0) or self.lambda_0 < 0.0:
            raise ValueError(f"lambda_0 must be finite >= 0, got {self.lambda_0}")
        if not (0.0 <= float(decay_end_frac) <= 1.0):
            raise ValueError(f"decay_end_frac must be in [0, 1], got {decay_end_frac}")
        if not (0.0 < float(fisher_min) <= 1.0 <= float(fisher_max)):
            raise ValueError(f"invalid fisher bounds [{fisher_min}, {fisher_max}]")
        self.decay_end_frac = float(decay_end_frac)
        self.fisher_min = float(fisher_min)
        self.fisher_max = float(fisher_max)
        self.cautious_anchor = _require_strict_bool_flag(cautious_anchor, "cautious_anchor")
        self.exempt_substrings: tuple[str, ...] = (
            self._ALWAYS_EXEMPT_SUBSTRINGS
            + self.recipe.unanchored_substrings
            + tuple(str(s).lower() for s in extra_exempt_substrings)
        )
        self.enabled = _require_strict_bool_flag(enabled, "enabled")

        self._theta_ssl: dict[int, Tensor] = {}
        self._fisher_norm: dict[int, Tensor] = {}
        self._anchored_names: dict[int, str] = {}

    def is_param_exempt(self, name: str, param: nn.Parameter) -> bool:
        """Return True iff `param` must stay unanchored for plasticity or non-decay hygiene."""
        if getattr(param, "_v15_anchor_exempt", False) or getattr(
            param, "_v15_sphere_manifold", False
        ):
            return True
        if param.ndim < 2:
            return True
        return _matches_any(name.lower(), self.exempt_substrings)

    @property
    def anchored_param_names(self) -> tuple[str, ...]:
        return tuple(self._anchored_names.values())

    def snapshot_ssl_fisher(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        grad_sq_accum: Mapping[int, Tensor],
        *,
        n_batches: int,
    ) -> int:
        """Transactionally snapshot immutable `(theta_SSL, F_SSL)` buffers (`W3E-P0-10`)."""
        nb = _require_nonbool_int(n_batches, "n_batches")
        if nb < 1:
            raise ValueError(f"n_batches must be >= 1, got {nb}")
        if not self.enabled or self.lambda_0 == 0.0:
            self._theta_ssl.clear()
            self._fisher_norm.clear()
            self._anchored_names.clear()
            return 0

        inv_m = 1.0 / float(nb)
        next_theta: dict[int, Tensor] = {}
        next_fisher: dict[int, Tensor] = {}
        next_names: dict[int, str] = {}
        with torch.no_grad():
            for name, p in named_params:
                reject_low_precision_dtype(p, f"ssl.{name}")
                if self.is_param_exempt(name, p):
                    continue
                g2 = grad_sq_accum.get(id(p))
                if g2 is None:
                    f_norm = torch.ones_like(p.detach())
                else:
                    reject_low_precision_dtype(g2, f"grad_sq.{name}")
                    if tuple(g2.shape) != tuple(p.shape):
                        raise ValueError(
                            f"FISHER_SHAPE_MISMATCH {name}: {tuple(g2.shape)} != {tuple(p.shape)}"
                        )
                    f_raw = g2.detach().to(device=p.device, dtype=torch.float64) * inv_m
                    fin_f = torch.isfinite(f_raw)
                    f_clean = torch.where(fin_f, f_raw.clamp_min(0.0), torch.zeros_like(f_raw))
                    f_mean = f_clean.sum() / fin_f.to(dtype=torch.float64).sum().clamp_min(1.0)
                    f_scaled = torch.where(
                        fin_f,
                        f_clean / (f_mean + 1e-12),
                        torch.ones_like(f_clean),
                    )
                    f_norm = f_scaled.clamp(min=self.fisher_min, max=self.fisher_max).to(
                        dtype=p.dtype
                    )
                next_theta[id(p)] = p.detach().clone()
                next_fisher[id(p)] = f_norm
                next_names[id(p)] = name
        self._theta_ssl = next_theta
        self._fisher_norm = next_fisher
        self._anchored_names = next_names
        return len(self._theta_ssl)

    def current_lambda(self, progress_u: float) -> float:
        """Linearly decaying anchor strength `lambda_0 * (1 - (1 - decay_end_frac) * u)`."""
        u = min(1.0, max(0.0, _require_finite_float(progress_u, "progress_u")))
        return self.lambda_0 * (1.0 - (1.0 - self.decay_end_frac) * u)

    def apply_decoupled_proximal_step_(
        self,
        params: Iterable[nn.Parameter],
        *,
        anchor_lr_by_param_id: Mapping[int, float],
        progress_u: float,
        grad_by_param_id: Mapping[int, Tensor] | None = None,
    ) -> float:
        """Apply post-step decoupled `torch._foreach_*` Fisher `L2-SP` pull (`0` host syncs!)."""
        param_tuple = tuple(params)
        _ = _require_finite_float(progress_u, "progress_u")
        if not self.enabled or self.lambda_0 == 0.0 or not self._theta_ssl:
            return 0.0
        lam_t = self.current_lambda(progress_u)
        if lam_t <= 0.0:
            return 0.0

        # Atomic pre-validation of every anchored param dtype & LR BEFORE mutating ANY tensor!
        validated: list[tuple[nn.Parameter, int, float]] = []
        for p in param_tuple:
            pid = id(p)
            if pid not in self._theta_ssl:
                continue
            reject_low_precision_dtype(p, "anchor_param")
            lr_raw = anchor_lr_by_param_id.get(pid, 0.0)
            lr_i = _require_finite_float(lr_raw, "anchor_lr")
            if lr_i < 0.0:
                raise ValueError(f"NEGATIVE_ANCHOR_LR: got {lr_i}")
            if lr_i > 0.0:
                validated.append((p, pid, lr_i))

        with torch.no_grad():
            # Group by (device, dtype) for fused zero-sync foreach vector math
            buckets: dict[
                tuple[torch.device, torch.dtype],
                tuple[list[Tensor], list[Tensor], list[Tensor], list[float], list[Tensor | None]],
            ] = {}
            for p, pid, lr_i in validated:
                key = (p.device, p.dtype)
                if key not in buckets:
                    buckets[key] = ([], [], [], [], [])
                b = buckets[key]
                b[0].append(p)
                b[1].append(self._theta_ssl[pid])
                b[2].append(self._fisher_norm[pid])
                b[3].append(lr_i * lam_t)
                b[4].append(grad_by_param_id.get(pid) if grad_by_param_id is not None else None)

            for p_list, ssl_list, f_list, step_list, g_list in buckets.values():
                diffs = torch._foreach_sub(p_list, ssl_list)
                pulls = torch._foreach_mul(diffs, f_list)
                if self.cautious_anchor and any(g is not None for g in g_list):
                    masked_pulls: list[Tensor] = []
                    for diff_t, pull_t, g_t in zip(diffs, pulls, g_list, strict=True):
                        if g_t is not None:
                            # Pull when drifting away against task descent: diff * g >= 0
                            keep = (diff_t * g_t.detach()) >= 0.0
                            masked_pulls.append(torch.where(keep, pull_t, torch.zeros_like(pull_t)))
                        else:
                            masked_pulls.append(pull_t)
                    pulls = masked_pulls
                # Scale each pull by -(lr_i * lam_t) and add in-place via foreach
                neg_scales = [-s for s in step_list]
                scaled_pulls = torch._foreach_mul(pulls, neg_scales)
                torch._foreach_add_(p_list, scaled_pulls)
        return lam_t


class FrozenSFTPredictorGuard3E:
    """Cryptographic SHA-256 weight-immutability boundary across Phase-2 SFT -> Phase-3 RL (`D9`).

    Freezes Phase-2 predictor modules (`requires_grad=False`, `eval()`), hashes exact IEEE-754
    raw bytes of every parameter and buffer, and fails closed on even a 1-ULP post-RL mutation!
    """

    def __init__(self, *, family: str, enabled: bool = True) -> None:
        self.family = validate_standalone_family(family)
        self.enabled = _require_strict_bool_flag(enabled, "enabled")
        self._sealed_digest: str | None = None
        self._sealed_count: int = 0

    @staticmethod
    def _compute_modules_digest(modules: Sequence[nn.Module]) -> tuple[str, int]:
        h = hashlib.sha256()
        count = 0
        for idx, mod in enumerate(modules):
            for name, p in mod.named_parameters():
                reject_low_precision_dtype(p, f"frozen.{idx}.{name}")
                raw = p.detach().cpu().contiguous().numpy().tobytes()
                h.update(f"P:{idx}:{name}:{p.dtype}:{tuple(p.shape)}:".encode())
                h.update(raw)
                count += 1
            for name, b in mod.named_buffers():
                if b.is_floating_point() or b.is_complex():
                    reject_low_precision_dtype(b, f"frozen_buf.{idx}.{name}")
                raw = b.detach().cpu().contiguous().numpy().tobytes()
                h.update(f"B:{idx}:{name}:{b.dtype}:{tuple(b.shape)}:".encode())
                h.update(raw)
                count += 1
        return h.hexdigest(), count

    def freeze_and_seal(self, modules: Iterable[nn.Module]) -> str:
        """Freeze predictor modules and seal their exact IEEE-754 SHA-256 digest (`W3E-P0-10`)."""
        mods = tuple(modules)
        for mod in mods:
            if not isinstance(mod, nn.Module):
                raise TypeError(f"Expected nn.Module in freeze_and_seal, got {type(mod).__name__}")
        if not self.enabled:
            return ""
        for mod in mods:
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
                p.grad = None
        digest, count = self._compute_modules_digest(mods)
        if count == 0:
            raise SealViolationError(
                f"EMPTY_SFT_PREDICTOR_SEAL ({self.family}): cannot seal 0 parameters/buffers"
            )
        self._sealed_digest = digest
        self._sealed_count = count
        return digest

    def verify_unmodified(
        self,
        modules: Iterable[nn.Module],
        *,
        raise_on_tamper: bool = True,
    ) -> dict[str, Any]:
        """Verify literal `0-ULP` predictor immutability post-Phase-3 RL (catches 1-ULP edits!)."""
        _ = _require_strict_bool_flag(raise_on_tamper, "raise_on_tamper")
        mods = tuple(modules)
        for mod in mods:
            if not isinstance(mod, nn.Module):
                raise TypeError(
                    f"Expected nn.Module in verify_unmodified, got {type(mod).__name__}"
                )
        if not self.enabled:
            return {"enabled": False, "unmodified": True, "sealed_digest": "", "current_digest": ""}
        if self._sealed_digest is None or self._sealed_count <= 0:
            raise SealViolationError("FrozenSFTPredictorGuard3E: freeze_and_seal() was not called")

        any_trainable = any(p.requires_grad for m in mods for p in m.parameters())
        any_training_mode = any(sub.training for m in mods for sub in m.modules())
        cur_digest, cur_count = self._compute_modules_digest(mods)
        unmodified = (
            (cur_digest == self._sealed_digest)
            and (cur_count == self._sealed_count)
            and (not any_trainable)
            and (not any_training_mode)
        )
        res = {
            "enabled": True,
            "family": self.family,
            "unmodified": unmodified,
            "sealed_digest": self._sealed_digest,
            "current_digest": cur_digest,
            "any_trainable": any_trainable,
            "any_training_mode": any_training_mode,
        }
        if not unmodified and raise_on_tamper:
            raise SealViolationError(
                f"SFT_TO_RL_PREDICTOR_MUTATED ({self.family}): "
                f"sealed={self._sealed_digest[:16]} cur={cur_digest[:16]} "
                f"trainable={any_trainable} training_mode={any_training_mode}"
            )
        return res


def evaluate_pillar2_dfl_sft_dual_gate(
    base_metrics: Mapping[str, float],
    cand_metrics: Mapping[str, float],
    *,
    max_mse_rel_degradation: float = 0.005,
    max_crps_rel_degradation: float = 0.005,
    min_composite_gain: float = 0.0,
) -> dict[str, Any]:
    """Dual acceptance gate guarding optional Pillar-2 DFL-SFT (`D9`: never regress MSE/CRPS!)."""
    req = ("composite_score", "mse", "crps")
    for k in req:
        if k not in base_metrics or k not in cand_metrics:
            raise KeyError(f"Missing required dual-gate metric {k!r}")
        if not math.isfinite(float(base_metrics[k])) or not math.isfinite(float(cand_metrics[k])):
            raise ValueError(f"Non-finite dual-gate metric {k!r}")
    b_comp, c_comp = float(base_metrics["composite_score"]), float(cand_metrics["composite_score"])
    b_mse, c_mse = float(base_metrics["mse"]), float(cand_metrics["mse"])
    b_crps, c_crps = float(base_metrics["crps"]), float(cand_metrics["crps"])

    mse_rel = (c_mse - b_mse) / max(abs(b_mse), 1e-12)
    crps_rel = (c_crps - b_crps) / max(abs(b_crps), 1e-12)
    comp_gain = c_comp - b_comp
    accepted = bool(
        (comp_gain > float(min_composite_gain))
        and (mse_rel <= float(max_mse_rel_degradation))
        and (crps_rel <= float(max_crps_rel_degradation))
    )
    return {
        "accepted": accepted,
        "composite_gain": comp_gain,
        "mse_rel_change": mse_rel,
        "crps_rel_change": crps_rel,
    }


# =============================================================================
# 4. Pillar 3E-3 — Lag-2 DtACI & 100%-Universe Vol-Orthogonal Abstention
# =============================================================================


@dataclass
class _PendingDtACIRecord:
    origin_day: int
    mat_day: int
    origin_session_idx: int
    mat_session_idx: int
    asset_ids: np.ndarray
    is_core: np.ndarray
    group_ids: np.ndarray
    q_base_9: np.ndarray
    scale_eff: np.ndarray
    weights: np.ndarray
    # Lightweight per-expert offset snapshots `[K, G, 9]` (~23 KiB!)
    b_core_experts_snap: np.ndarray
    b_core_mix_snap: np.ndarray
    delta_b_tail_experts_snap: np.ndarray


class Lag2DtACIQuantileConformal3E:
    """Lag-2 delayed-feedback `K=5` Gibbs-Candes (2024) `DtACI` (`D10a` cured!).

    Preserves 100% of certified Wave 3C invariants:
      - `SEAL-04` exact `0-ULP` Core/Tail isolation (`Tail` NEVER edits `b_core_experts`/`w_core`).
      - Strict `np.bool_` `(n,)` validation on `is_core` BEFORE clock advance (`T04-P0-01`).
      - Strict `lag >= 2` days & sessions (with weekday check) + peek-before-pop FIFO ring.
      - Mode-A discovery seals (`assert_discovery_day_sealed`; zero Mode B / EVAL / Reserve).
      - Exact single-`eta` collapse (`0-ULP` parity with `OnlineLag2QuantileConformalV2`) when
        `use_dtaci=False`.
      - Exact `0-ULP` bit-exact passthrough (preserving `-0.0`!) when `enabled=False`.
    """

    def __init__(
        self,
        *,
        family: str,
        n_groups: int = 32,
        gamma_grid: Sequence[float] = DTACI_GAMMA_GRID_5,
        fixed_eta: float = 0.05,
        eta_meta: float = 2.0,
        sigma_fade: float = 0.02,
        b_clip: float = 4.0,
        s_floor: float = 1e-4,
        min_maturity_lag_days: int = 2,
        min_maturity_lag_sessions: int = 2,
        gap_reset_days: int = 30,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
        use_dtaci: bool = True,
        enabled: bool = True,
    ) -> None:
        self.family = validate_standalone_family(family)
        lag_d = _require_nonbool_int(min_maturity_lag_days, "min_maturity_lag_days")
        lag_s = _require_nonbool_int(min_maturity_lag_sessions, "min_maturity_lag_sessions")
        if lag_d < 2:
            raise ValueError(f"H_O2O_REQUIRES_LAG_2: min_maturity_lag_days={lag_d} < 2")
        if lag_s < 2:
            raise ValueError(f"H_O2O_REQUIRES_LAG_2: min_maturity_lag_sessions={lag_s} < 2")
        cap = _validate_discovery_cap(max_allowed_day, "Lag2DtACIQuantileConformal3E.__init__")
        self.n_groups = max(1, _require_nonbool_int(n_groups, "n_groups"))
        self.use_dtaci = _require_strict_bool_flag(use_dtaci, "use_dtaci")
        self.enabled = _require_strict_bool_flag(enabled, "enabled")

        if self.use_dtaci:
            gammas = tuple(_require_finite_float(g, "gamma") for g in gamma_grid)
            if not gammas or any(g <= 0.0 for g in gammas):
                raise ValueError(
                    f"gamma_grid must contain positive finite floats, got {gamma_grid}"
                )
            self.gamma_grid = np.asarray(gammas, dtype=np.float64)
            self.eta_meta = _require_finite_float(eta_meta, "eta_meta")
            self.sigma_fade = _require_finite_float(sigma_fade, "sigma_fade")
            if not (0.0 <= self.sigma_fade < 1.0) or self.eta_meta <= 0.0:
                raise ValueError("eta_meta must be > 0 and sigma_fade in [0, 1)")
        else:
            f_eta = _require_finite_float(fixed_eta, "fixed_eta")
            if f_eta <= 0.0:
                raise ValueError(f"fixed_eta must be positive finite, got {fixed_eta}")
            self.gamma_grid = np.asarray((f_eta,), dtype=np.float64)
            self.eta_meta = 0.0
            self.sigma_fade = 0.0

        self.n_experts = int(self.gamma_grid.size)
        self.b_clip = max(_require_finite_float(b_clip, "b_clip"), 0.1)
        self.s_floor = max(_require_finite_float(s_floor, "s_floor"), 1e-6)
        self.min_maturity_lag_days = lag_d
        self.min_maturity_lag_sessions = lag_s
        self.gap_reset_days = max(1, _require_nonbool_int(gap_reset_days, "gap_reset_days"))
        self.max_allowed_day = cap

        # SEAL-04 strictly isolated per-cohort expert banks & simplex weights
        self.b_core_experts = np.zeros((self.n_experts, self.n_groups, 9), dtype=np.float64)
        self.delta_b_tail_experts = np.zeros((self.n_experts, self.n_groups, 9), dtype=np.float64)
        self.w_core = np.full((self.n_experts,), 1.0 / float(self.n_experts), dtype=np.float64)
        self.w_tail = np.full((self.n_experts,), 1.0 / float(self.n_experts), dtype=np.float64)

        self._w_pl = compute_piecewise_linear_mean_weights_fp64(QUANTILE_LEVELS_9)
        self._w_crps = np.clip(self._w_pl, 0.0, None)
        self._w_crps = self._w_crps / float(np.sum(self._w_crps))
        self._ring: deque[_PendingDtACIRecord] = deque()
        self._seen_origin_days: set[int] = set()
        self._last_day: int | None = None
        self._session_idx: int = -1
        self._segment_start_day: int | None = None

        self.cum_clip_residual_frob: float = 0.0
        self.n_updates_core: int = 0
        self.n_updates_tail: int = 0
        self.n_registered: int = 0
        self.n_updated: int = 0
        self.n_final_missing: int = 0
        self.n_flushed: int = 0

    def reset_ring_on_gap(self) -> int:
        """Flush ring, reset session counter, zero offsets, and restore uniform simplex weights."""
        n = len(self._ring)
        self._ring.clear()
        self._seen_origin_days.clear()
        self._session_idx = -1
        self.b_core_experts.fill(0.0)
        self.delta_b_tail_experts.fill(0.0)
        self.w_core.fill(1.0 / float(self.n_experts))
        self.w_tail.fill(1.0 / float(self.n_experts))
        self.n_flushed += n
        return n

    def _preview_advance_day(
        self,
        d: int,
        *,
        is_segment_start: bool,
        explicit_session_idx: int | None = None,
    ) -> tuple[bool, int]:
        """Validate & compute prospective `(will_gap, next_session_idx)` without state mutation."""
        seg_flag = _require_strict_bool_flag(is_segment_start, "is_segment_start")
        if self._last_day is not None and d < self._last_day:
            raise CausalityViolationError(
                f"NON_MONOTONIC_CONFORMAL_DAY: cur_day={d} < last_day={self._last_day}"
            )
        same_boundary_already_reset = bool(
            seg_flag and self._segment_start_day == d and self._last_day == d
        )
        gap = bool(
            (seg_flag and not same_boundary_already_reset)
            or (self._last_day is not None and (d - self._last_day) > self.gap_reset_days)
        )
        base_sess = -1 if gap else self._session_idx
        if explicit_session_idx is not None:
            s_i = int(explicit_session_idx)
            if s_i < 0:
                raise CausalityViolationError(f"NEGATIVE_CONFORMAL_SESSION_IDX: {s_i}")
            if not gap and self._session_idx >= 0 and self._last_day is not None:
                if s_i < self._session_idx:
                    raise CausalityViolationError(
                        f"NON_MONOTONIC_CONFORMAL_SESSION_IDX: {s_i} < {self._session_idx}"
                    )
                if d > self._last_day and s_i <= self._session_idx:
                    raise CausalityViolationError(
                        f"NON_INCREASING_CONFORMAL_SESSION_IDX: d={d} > last_day={self._last_day} "
                        f"requires session_idx > {self._session_idx}, got {s_i}"
                    )
                if d == self._last_day and s_i != self._session_idx:
                    raise CausalityViolationError(
                        f"CONFORMAL_SAME_DAY_SESSION_MISMATCH: d={d} == last_day requires "
                        f"session_idx == {self._session_idx}, got {s_i}"
                    )
                if (s_i - self._session_idx) > (d - self._last_day):
                    raise CausalityViolationError(
                        f"CONFORMAL_SESSION_DAY_INCOHERENT: d_sess={s_i - self._session_idx} "
                        f"> d_days={d - self._last_day}"
                    )
            next_s = s_i
        elif gap or self._last_day is None or d > self._last_day:
            next_s = base_sess + 1
        else:
            next_s = self._session_idx
        return gap, next_s

    def _advance_day(
        self,
        d: int,
        *,
        is_segment_start: bool,
        explicit_session_idx: int | None = None,
    ) -> bool:
        gap, next_s = self._preview_advance_day(
            d, is_segment_start=is_segment_start, explicit_session_idx=explicit_session_idx
        )
        if gap:
            self.reset_ring_on_gap()
            self._segment_start_day = d
        self._session_idx = next_s
        self._last_day = d
        return gap

    def _mixture_offsets(self) -> tuple[np.ndarray, np.ndarray]:
        b_core_mix = np.tensordot(self.w_core, self.b_core_experts, axes=(0, 0))  # [G, 9]
        db_tail_mix = np.tensordot(self.w_tail, self.delta_b_tail_experts, axes=(0, 0))  # [G, 9]
        return b_core_mix, db_tail_mix

    def issue_and_register(
        self,
        *,
        cur_day: int,
        mat_day: int,
        q_base_9: np.ndarray,
        mu_a: np.ndarray,
        scale_s: np.ndarray,
        asset_ids: np.ndarray,
        is_core: np.ndarray,
        group_ids: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        origin_session_idx: int | None = None,
        mat_session_idx: int | None = None,
        is_segment_start: bool = False,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
    ) -> dict[str, Any]:
        """Issue causal `DtACI` calibrated 9-quantiles (PAVA-monotone) & enqueue lag-2 record."""
        req_cap = _validate_discovery_cap(
            max_allowed_day, "Lag2DtACIQuantileConformal3E.issue_and_register"
        )
        eff_cap = min(req_cap, self.max_allowed_day)
        d = assert_discovery_day_sealed(
            cur_day, label="Lag2DtACIQuantileConformal3E.issue", max_allowed_day=eff_cap
        )
        m_d = _require_nonbool_int(mat_day, "mat_day")
        if m_d < MIN_VALID_EPOCH_DAY:
            raise SealViolationError(f"PRE_DS1_MAT_DAY_VIOLATION: mat_day={m_d}")
        if m_d >= MODE_B_EPOCH_DAY:
            raise SealViolationError(f"MODE_B_MAT_DAY_VIOLATION: mat_day={m_d}")
        if RESERVE_START_DAY <= m_d <= RESERVE_END_DAY:
            raise SealViolationError(f"RESERVE_MAT_DAY_VIOLATION: mat_day={m_d}")
        if d <= RESERVE_END_DAY and m_d >= RESERVE_START_DAY:
            raise SealViolationError(
                f"RESERVE_SPANNING_MAT_DAY_VIOLATION: cur_day={d} -> mat_day={m_d}"
            )
        if (m_d - d) < max(self.min_maturity_lag_days, self.min_maturity_lag_sessions):
            raise CausalityViolationError(
                f"CONFORMAL_LAG_VIOLATION: mat={m_d} - cur={d} < "
                f"{max(self.min_maturity_lag_days, self.min_maturity_lag_sessions)}"
            )
        o_sess_opt = (
            _require_nonbool_int(origin_session_idx, "origin_session_idx")
            if origin_session_idx is not None
            else None
        )
        m_sess_opt = (
            _require_nonbool_int(mat_session_idx, "mat_session_idx")
            if mat_session_idx is not None
            else None
        )
        if o_sess_opt is not None and o_sess_opt < 0:
            raise CausalityViolationError(f"NEGATIVE_CONFORMAL_SESSION_IDX: {o_sess_opt}")
        if m_sess_opt is not None and m_sess_opt < 0:
            raise CausalityViolationError(f"NEGATIVE_CONFORMAL_SESSION_IDX: {m_sess_opt}")

        # `W3E-P0-04` + `T10-B-P0-03`: Compute single prospective `(will_gap, o_s_chk)` pre-commit!
        will_gap, o_s_chk = self._preview_advance_day(
            d, is_segment_start=is_segment_start, explicit_session_idx=o_sess_opt
        )
        if m_sess_opt is not None:
            sess_span = m_sess_opt - o_s_chk
            if sess_span < self.min_maturity_lag_sessions:
                raise CausalityViolationError(
                    f"CONFORMAL_SESSION_LAG_VIOLATION: {m_sess_opt} - {o_s_chk} < "
                    f"{self.min_maturity_lag_sessions}"
                )
            if sess_span > (m_d - d):
                raise CausalityViolationError(
                    f"CONFORMAL_SESSION_DAY_INCOHERENT: mat_sess - origin_sess = {sess_span} "
                    f"> mat_day - cur_day = {m_d - d}"
                )
        else:
            # Implicit weekday calendar applies unconditionally (including weekend endpoints!)
            wd_lag = _count_weekdays_between(d, m_d)
            if wd_lag < self.min_maturity_lag_sessions:
                raise CausalityViolationError(
                    f"CONFORMAL_WEEKEND_LAG_VIOLATION: cur_day={d} -> mat_day={m_d} has "
                    f"{wd_lag} weekday(s) < {self.min_maturity_lag_sessions}"
                )

        # Validate ALL inputs (`#1934`, `MaskedArray`, strict bool, 1-D) BEFORE `enabled=False`!
        q_in = _require_safe_np_fp_array(q_base_9, "q_base_9")
        if q_in.ndim != 2 or q_in.shape[1] != 9:
            raise ValueError(f"q_base_9 must be (N, 9), got {q_in.shape}")
        n = int(q_in.shape[0])
        mu_raw = _require_safe_np_fp_1d(mu_a, n, "mu_a")
        s_raw = _require_safe_np_fp_1d(scale_s, n, "scale_s")
        core_m = _require_strict_np_bool_1d(is_core, n, "is_core")
        aids = _require_safe_np_int64_1d(asset_ids, n, "asset_ids")
        if np.unique(aids).size != aids.size:
            raise ValueError(f"DUPLICATE_ASSET_IDS in Lag2DtACIQuantileConformal3E at day={d}")
        if group_ids is not None:
            g_ids = _require_safe_np_int64_1d(group_ids, n, "group_ids")
            if n > 0 and (int(np.min(g_ids)) < 0 or int(np.max(g_ids)) >= self.n_groups):
                raise ValueError(
                    f"GROUP_ID_OUT_OF_RANGE: expected [0, {self.n_groups - 1}], "
                    f"got [{int(np.min(g_ids))}, {int(np.max(g_ids))}]"
                )
        else:
            g_ids = np.zeros((n,), dtype=np.int64)
        w_arr = (
            _require_safe_np_fp_1d(weights, n, "weights").astype(np.float64, copy=False)
            if weights is not None
            else np.ones((n,), dtype=np.float64)
        )

        if not self.enabled or n == 0:
            return {
                "quantiles_9": q_in,
                "mean_shift_cal": 0.0,
                "w_core": self.w_core.copy(),
                "w_tail": self.w_tail.copy(),
                "enabled": False,
                "registered": False,
                "tail_unmatured_skipped": False,
            }

        q0 = q_in.astype(np.float64, copy=False)
        mu = mu_raw.astype(np.float64, copy=False)
        s_arr = s_raw.astype(np.float64, copy=False)
        s_fin = np.where(np.isfinite(s_arr), s_arr, self.s_floor)
        s_eff = np.maximum(np.where(s_fin > 0.0, s_fin, self.s_floor), self.s_floor)

        # Reject duplicate origin days UNCONDITIONALLY within the active segment!
        if not will_gap and d in self._seen_origin_days:
            raise CausalityViolationError(f"DUPLICATE_CONFORMAL_ORIGIN_DAY: origin_day={d}")
        if not will_gap and m_d <= eff_cap and self._ring and m_d < self._ring[-1].mat_day:
            raise CausalityViolationError(
                f"NON_MONOTONIC_CONFORMAL_MAT_DAY: {m_d} < tail={self._ring[-1].mat_day}"
            )

        # `T11-B-P0-02`: Compute ALL emission arithmetic BEFORE mutating clock/ring/counters!
        o_s_eff = o_s_chk
        m_s_eff = (
            m_sess_opt if m_sess_opt is not None else (o_s_eff + self.min_maturity_lag_sessions)
        )

        if will_gap:
            b_core_mix = np.zeros((self.n_groups, 9), dtype=np.float64)
            db_tail_mix = np.zeros((self.n_groups, 9), dtype=np.float64)
            b_core_snap = np.zeros_like(self.b_core_experts)
            db_tail_snap = np.zeros_like(self.delta_b_tail_experts)
        else:
            b_core_mix, db_tail_mix = self._mixture_offsets()
            b_core_snap = self.b_core_experts.copy()
            db_tail_snap = self.delta_b_tail_experts.copy()
        b_c_rows = b_core_mix[g_ids]
        b_t_rows = b_c_rows + db_tail_mix[g_ids]
        b_eff = np.where(core_m[:, None], b_c_rows, b_t_rows)
        q0_fin = np.all(np.isfinite(q0), axis=1)
        q_issued = pava_project_quantiles_2d_fp64(q0 + s_eff[:, None] * b_eff)
        q_issued_out = q_issued.astype(q_in.dtype, copy=False)
        if bool(np.any(q0_fin & (~np.all(np.isfinite(q_issued_out), axis=1)))):
            raise FloatingPointError(
                "DTACI_EMISSION_OVERFLOW: issued quantiles overflowed target dtype"
            )

        q_fin = np.all(np.isfinite(q_issued), axis=1) & np.isfinite(mu)
        if np.any(q_fin):
            q_sub = q_issued[q_fin]
            m_q = float(np.max(np.abs(q_sub)))
            q_mean_row = m_q * ((q_sub / m_q) @ self._w_pl) if m_q > 1e150 else (q_sub @ self._w_pl)
            diffs_ms = q_mean_row - mu[q_fin]
            m_d_ms = float(np.max(np.abs(diffs_ms)))
            mean_shift = (
                m_d_ms * float(np.mean(diffs_ms / m_d_ms))
                if m_d_ms > 1e150
                else float(np.mean(diffs_ms))
            )
            if not math.isfinite(mean_shift):
                raise FloatingPointError("DTACI_MEAN_SHIFT_OVERFLOW: non-finite mean_shift_cal")
        else:
            mean_shift = 0.0

        # Commit clock & ring strictly AFTER all emission arithmetic succeeded!
        self._advance_day(d, is_segment_start=is_segment_start, explicit_session_idx=o_sess_opt)
        self._seen_origin_days.add(d)
        if m_d > eff_cap:
            return {
                "quantiles_9": q_issued_out,
                "mean_shift_cal": mean_shift,
                "w_core": self.w_core.copy(),
                "w_tail": self.w_tail.copy(),
                "enabled": True,
                "registered": False,
                "tail_unmatured_skipped": True,
            }

        self._ring.append(
            _PendingDtACIRecord(
                origin_day=d,
                mat_day=m_d,
                origin_session_idx=o_s_eff,
                mat_session_idx=m_s_eff,
                asset_ids=aids.copy(),
                is_core=core_m.copy(),
                group_ids=g_ids.copy(),
                q_base_9=q0.copy(),
                scale_eff=s_eff.copy(),
                weights=w_arr.copy(),
                b_core_experts_snap=b_core_snap,
                b_core_mix_snap=b_core_mix.copy(),
                delta_b_tail_experts_snap=db_tail_snap,
            )
        )
        self.n_registered += 1
        return {
            "quantiles_9": q_issued_out,
            "mean_shift_cal": mean_shift,
            "w_core": self.w_core.copy(),
            "w_tail": self.w_tail.copy(),
            "enabled": True,
            "registered": True,
            "tail_unmatured_skipped": False,
        }

    def _update_cohort_experts(
        self,
        *,
        y_coh: np.ndarray,
        q0_coh: np.ndarray,
        s_coh: np.ndarray,
        w_coh: np.ndarray,
        g_coh: np.ndarray,
        experts_state: np.ndarray,
        experts_snap: np.ndarray,
        weights_simplex: np.ndarray,
        prior_snap: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Pure cohort update (`SEAL-04` isolated, scale-invariant weights, zero side-effects!)."""
        taus = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)[None, :]
        w_n = _normalize_positive_weights_np_fp64(w_coh)
        losses = np.zeros((self.n_experts,), dtype=np.float64)
        next_experts = experts_state.copy()
        delta_clip_frob = 0.0

        for m in range(self.n_experts):
            b_m = experts_snap[m, g_coh]
            if prior_snap is not None:
                b_m = prior_snap[g_coh] + b_m
            q_m = pava_project_quantiles_2d_fp64(q0_coh + s_coh[:, None] * b_m)

            # Exact pinball subgradient `1{Y < Q^(m)_k} - tau_k`
            u_m = (y_coh[:, None] < q_m).astype(np.float64) - taus
            grad_m = np.zeros((self.n_groups, 9), dtype=np.float64)
            np.add.at(grad_m, g_coh, w_n[:, None] * u_m)
            b_raw = experts_state[m] - float(self.gamma_grid[m]) * grad_m
            b_clipped = np.clip(b_raw, -self.b_clip, self.b_clip)
            delta_clip_frob += float(np.linalg.norm(b_clipped - b_raw))
            next_experts[m] = b_clipped

            # Scale-normalized dimensionless weighted pinball meta-loss (Gibbs & Candes 2024)
            diff = y_coh[:, None] - q_m
            pinball = np.where(diff >= 0.0, taus * diff, (taus - 1.0) * diff) / s_coh[:, None]
            if not bool(np.all(np.isfinite(pinball))):
                raise FloatingPointError("DTACI_PINBALL_OVERFLOW: non-finite pinball loss")
            loss_m = float(np.sum(w_n * (pinball @ self._w_crps)))
            if not math.isfinite(loss_m):
                raise FloatingPointError("DTACI_LOSS_OVERFLOW: non-finite weighted meta-loss")
            losses[m] = loss_m

        if self.n_experts > 1 and self.use_dtaci:
            l_shift = losses - float(np.min(losses))
            w_tilde = weights_simplex * np.exp(-self.eta_meta * l_shift)
            w_sum = float(np.sum(w_tilde))
            if w_sum <= 0.0 or not math.isfinite(w_sum):
                w_norm = np.full((self.n_experts,), 1.0 / float(self.n_experts), dtype=np.float64)
            else:
                w_norm = w_tilde / w_sum
            next_w = (1.0 - self.sigma_fade) * w_norm + (self.sigma_fade / float(self.n_experts))
            next_w = next_w / float(np.sum(next_w))
        else:
            next_w = weights_simplex.copy()
        return next_experts, next_w, delta_clip_frob

    def update_matured(
        self,
        *,
        cur_day: int,
        realized_by_origin_day: Mapping[int, tuple[np.ndarray, np.ndarray]],
        cur_session_idx: int | None = None,
        feedback_finalized_through: int | None = None,
        is_segment_start: bool = False,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
    ) -> dict[str, Any]:
        """Pop matured `lag >= 2` records safely and update isolated Core/Tail `DtACI` experts."""
        req_cap = _validate_discovery_cap(
            max_allowed_day, "Lag2DtACIQuantileConformal3E.update_matured"
        )
        eff_cap = min(req_cap, self.max_allowed_day)
        d = assert_discovery_day_sealed(
            cur_day, label="Lag2DtACIQuantileConformal3E.update", max_allowed_day=eff_cap
        )
        cur_s_opt = (
            _require_nonbool_int(cur_session_idx, "cur_session_idx")
            if cur_session_idx is not None
            else None
        )
        if cur_s_opt is not None and cur_s_opt < 0:
            raise CausalityViolationError(f"NEGATIVE_CONFORMAL_SESSION_IDX: {cur_s_opt}")
        fin_through = (
            assert_discovery_day_sealed(
                feedback_finalized_through,
                label="Lag2DtACIQuantileConformal3E.feedback_finalized_through",
                max_allowed_day=eff_cap,
            )
            if feedback_finalized_through is not None
            else None
        )
        seg_flag = _require_strict_bool_flag(is_segment_start, "is_segment_start")
        if not self.enabled:
            return {
                "n_matured_popped": 0,
                "n_registered": self.n_registered,
                "n_updated": self.n_updated,
                "n_final_missing": self.n_final_missing,
                "n_flushed": self.n_flushed,
                "n_pending": len(self._ring),
                "w_core": self.w_core.copy(),
                "w_tail": self.w_tail.copy(),
            }
        # `T11-B-P0-02`: Strictly transactional batch update on temporary state copies!
        will_gap, next_s = self._preview_advance_day(
            d, is_segment_start=seg_flag, explicit_session_idx=cur_s_opt
        )
        if will_gap:
            self._advance_day(d, is_segment_start=seg_flag, explicit_session_idx=cur_s_opt)
            return {
                "n_matured_popped": 0,
                "n_registered": self.n_registered,
                "n_updated": self.n_updated,
                "n_final_missing": self.n_final_missing,
                "n_flushed": self.n_flushed,
                "n_pending": len(self._ring),
                "w_core": self.w_core.copy(),
                "w_tail": self.w_tail.copy(),
            }

        planned: list[tuple[str, _PendingDtACIRecord, np.ndarray | None, np.ndarray | None]] = []
        for rec in self._ring:
            if rec.mat_day > d or next_s < rec.mat_session_idx:
                break
            hit = realized_by_origin_day.get(rec.origin_day)
            if hit is None:
                if fin_through is not None and fin_through >= rec.mat_day:
                    planned.append(("missing", rec, None, None))
                    continue
                break
            if not isinstance(hit, tuple) or len(hit) != 2:
                raise TypeError(
                    f"realized_by_origin_day[{rec.origin_day}] must be a 2-tuple (asset_ids, y)"
                )
            y_aids_raw, y_vals_raw = hit
            ya = _require_safe_np_int64_1d_any_len(y_aids_raw, "realized_asset_ids")
            yv = _require_safe_np_fp_1d(y_vals_raw, int(ya.size), "realized_y_vals").astype(
                np.float64, copy=False
            )
            if np.unique(ya).size != ya.size:
                raise ValueError(f"DUPLICATE_REALIZED_ASSET_IDS at origin_day={rec.origin_day}")
            planned.append(("update", rec, ya, yv))

        # Execute ALL cohort arithmetic on temporary copies BEFORE committing clock/deque/banks!
        b_core_tmp = self.b_core_experts.copy()
        db_tail_tmp = self.delta_b_tail_experts.copy()
        w_core_tmp = self.w_core.copy()
        w_tail_tmp = self.w_tail.copy()
        n_upd_tmp = self.n_updated
        n_miss_tmp = self.n_final_missing
        n_uc_tmp = self.n_updates_core
        n_ut_tmp = self.n_updates_tail
        clip_frob_tmp = self.cum_clip_residual_frob

        for kind, rec, ya_opt, yv_opt in planned:
            if kind == "missing" or ya_opt is None or yv_opt is None:
                n_miss_tmp += 1
                continue
            ya = ya_opt
            yv = yv_opt
            n = rec.asset_ids.size
            y_aligned = np.full((n,), np.nan, dtype=np.float64)
            if ya.size > 0 and n > 0:
                ord_y = np.argsort(ya, kind="mergesort")
                ya_s = ya[ord_y]
                yv_s = yv[ord_y]
                pos = np.searchsorted(ya_s, rec.asset_ids)
                in_b = pos < ya_s.size
                matched = np.zeros((n,), dtype=np.bool_)
                matched[in_b] = ya_s[pos[in_b]] == rec.asset_ids[in_b]
                y_aligned[matched] = yv_s[pos[matched]]

            ok = (
                np.isfinite(y_aligned)
                & np.isfinite(rec.weights)
                & (rec.weights > 0.0)
                & np.all(np.isfinite(rec.q_base_9), axis=1)
            )
            if not np.any(ok):
                n_miss_tmp += 1
                continue
            n_upd_tmp += 1

            # 1) STRICTLY ISOLATED Core update (`SEAL-04`: Tail NEVER touches Core experts!)
            m_core = ok & rec.is_core
            if np.any(m_core):
                b_core_tmp, w_core_tmp, d_frob_c = self._update_cohort_experts(
                    y_coh=y_aligned[m_core],
                    q0_coh=rec.q_base_9[m_core],
                    s_coh=rec.scale_eff[m_core],
                    w_coh=rec.weights[m_core],
                    g_coh=rec.group_ids[m_core],
                    experts_state=b_core_tmp,
                    experts_snap=rec.b_core_experts_snap,
                    weights_simplex=w_core_tmp,
                    prior_snap=None,
                )
                clip_frob_tmp += d_frob_c
                n_uc_tmp += 1

            # 2) STRICTLY ISOLATED Tail residual update (reads frozen `b_core_mix_snap` only!)
            m_tail = ok & (~rec.is_core)
            if np.any(m_tail):
                db_tail_tmp, w_tail_tmp, d_frob_t = self._update_cohort_experts(
                    y_coh=y_aligned[m_tail],
                    q0_coh=rec.q_base_9[m_tail],
                    s_coh=rec.scale_eff[m_tail],
                    w_coh=rec.weights[m_tail],
                    g_coh=rec.group_ids[m_tail],
                    experts_state=db_tail_tmp,
                    experts_snap=rec.delta_b_tail_experts_snap,
                    weights_simplex=w_tail_tmp,
                    prior_snap=rec.b_core_mix_snap,
                )
                clip_frob_tmp += d_frob_t
                n_ut_tmp += 1

        # Atomic swap ONLY after 100% of validation AND arithmetic completed without exception!
        self._advance_day(d, is_segment_start=False, explicit_session_idx=cur_s_opt)
        n_popped = len(planned)
        for _ in range(n_popped):
            self._ring.popleft()
        self.b_core_experts = b_core_tmp
        self.delta_b_tail_experts = db_tail_tmp
        self.w_core = w_core_tmp
        self.w_tail = w_tail_tmp
        self.n_updated = n_upd_tmp
        self.n_final_missing = n_miss_tmp
        self.n_updates_core = n_uc_tmp
        self.n_updates_tail = n_ut_tmp
        self.cum_clip_residual_frob = clip_frob_tmp

        return {
            "n_matured_popped": n_popped,
            "n_registered": self.n_registered,
            "n_updated": self.n_updated,
            "n_final_missing": self.n_final_missing,
            "n_flushed": self.n_flushed,
            "n_pending": len(self._ring),
            "n_updates_core": self.n_updates_core,
            "n_updates_tail": self.n_updates_tail,
            "w_core": self.w_core.copy(),
            "w_tail": self.w_tail.copy(),
            "cum_clip_residual_frob": self.cum_clip_residual_frob,
        }


def _compute_aurc_metrics_fp64(
    losses: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    """Exact FP64 selective-prediction diagnostics (`AURC`, `E-AURC`, `AUGRC`, `risk@70/80/90`)."""
    n = int(losses.size)
    if n < 2:
        m = float(np.mean(losses)) if n == 1 else 0.0
        return {
            "aurc": m,
            "aurc_random": m,
            "delta_aurc": 0.0,
            "augrc": 0.5 * m,
            "risk_at_70": m,
            "risk_at_80": m,
            "risk_at_90": m,
        }
    # Sort ascending by uncertainty score (most certain first) with exact tie-group averaging!
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    l_sorted = losses[order]
    l_tie_avg = l_sorted.copy()
    start = 0
    while start < n:
        end = start + 1
        while end < n and s_sorted[end] == s_sorted[start]:
            end += 1
        if end - start > 1:
            l_tie_avg[start:end] = float(np.mean(l_sorted[start:end]))
        start = end
    cum_loss = np.cumsum(l_tie_avg)
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_loss / ks
    aurc = float(np.mean(risks))
    aurc_rand = float(np.mean(losses))
    augrc = float(np.mean(cum_loss / float(n)))

    def _risk_at(cov: float) -> float:
        idx = max(0, min(n - 1, int(math.ceil(cov * n)) - 1))
        return float(risks[idx])

    return {
        "aurc": aurc,
        "aurc_random": aurc_rand,
        "delta_aurc": aurc - aurc_rand,
        "augrc": augrc,
        "risk_at_70": _risk_at(0.70),
        "risk_at_80": _risk_at(0.80),
        "risk_at_90": _risk_at(0.90),
    }


def _crps_pl_np_fp64(
    quantiles: np.ndarray,
    targets: np.ndarray,
    taus: np.ndarray,
) -> np.ndarray:
    """Exact FP64 NumPy continuous `CRPS_PL` matching `crps_piecewise_linear_exact_fp64`."""
    dt_l = float(taus[1] - taus[0])
    dt_r = float(taus[-1] - taus[-2])
    q_at_0 = quantiles[:, 0] - ((quantiles[:, 1] - quantiles[:, 0]) / dt_l) * float(taus[0])
    q_at_1 = quantiles[:, -1] + ((quantiles[:, -1] - quantiles[:, -2]) / dt_r) * (
        1.0 - float(taus[-1])
    )
    q_ext = np.concatenate([q_at_0[:, None], quantiles, q_at_1[:, None]], axis=1)
    u_ext = np.concatenate([[0.0], taus, [1.0]])

    u0 = u_ext[:-1][None, :]
    u1 = u_ext[1:][None, :]
    du = u1 - u0
    q0 = q_ext[:, :-1]
    q1 = q_ext[:, 1:]
    dq_raw = q1 - q0
    dq_safe = np.maximum(dq_raw, 1e-15)
    slope_raw = dq_raw / du
    slope_safe = dq_safe / du
    y_col = targets[:, None]

    u_star = np.clip(u0 + (y_col - q0) / slope_safe, u0, u1)

    def _q_at(u_v: np.ndarray) -> np.ndarray:
        return q0 + slope_raw * (u_v - u0)

    lp = u_star - u0
    um_p = 0.5 * (u0 + u_star)
    int_p = (lp / 6.0) * (
        2.0 * u0 * (y_col - _q_at(u0))
        + 8.0 * um_p * (y_col - _q_at(um_p))
        + 2.0 * u_star * (y_col - _q_at(u_star))
    )

    ln = u1 - u_star
    um_n = 0.5 * (u_star + u1)
    int_n = (ln / 6.0) * (
        2.0 * (1.0 - u_star) * (_q_at(u_star) - y_col)
        + 8.0 * (1.0 - um_n) * (_q_at(um_n) - y_col)
        + 2.0 * (1.0 - u1) * (_q_at(u1) - y_col)
    )
    return np.maximum(np.sum(int_p + int_n, axis=1), 0.0)


@dataclass
class _PartitionAbstentionParams:
    admitted: bool
    beta_u: np.ndarray
    ctrl_mean: np.ndarray
    ctrl_std: np.ndarray
    s_u: float
    kappa_epi: float
    kappa_exec: float
    diagnostics: dict[str, float | bool]


class Proper100PctEpistemicAbstention3E:
    """`100%`-universe vol-orthogonal epistemic abstention (`D10b` & `#842 Law 5` cured!).

    Step A (`fit_cal_stage2` per FM-8 partition):
      1. OOF residualization of raw epistemic score `u` on `[1, log_sigma, log(1+liq), coverage]`
         in FP64 (`u_orth` orthogonal to volatility/liquidity/coverage to `< 1e-10`).
      2. Strict 3-gate admission:
         (i) Heteroskedastic White `t_stat >= 1.96` on vol-residualized excess squared error,
         (ii) Chronological split-half covariance agreement (`cov_h1 > 0 and cov_h2 > 0`),
         (iii) Dual `#842 Law 5` AURC gate (`delta_aurc_total < -tol` AND
               `delta_aurc_within_vol < -tol` across `5` volatility strata).
      3. If ANY gate fails -> `admitted = False, kappa_epi = 0, kappa_exec = 0` (`0-ULP` no-op!).
      4. If ALL pass -> 1-D golden-section fit of `kappa_epi in [0, 2]` minimizing **100%-universe**
         Kish-weighted `MSE + crps_weight * CRPS_PL` (ZERO denominator cherry-picking!).

    Step B (`apply_forecast_shrinkage` & `compute_exposure_dampener`):
      - Evaluates over **100% of eligible assets & 100% of calendar days** (`n_dropped == 0`!).
      - Exact `w_pl` mean coherence & `0.00%` crossing preserved by construction!
    """

    def __init__(
        self,
        *,
        family: str,
        active_fm8_codes: Sequence[int] | None = None,
        white_t_min: float = 1.96,
        n_vol_strata: int = 5,
        aurc_tol: float = 1e-6,
        min_samples: int = 80,
        kappa_max: float = 2.0,
        e_clip: float = 6.0,
        crps_weight: float = 0.5,
        accept_tol: float = 1e-7,
        enabled: bool = True,
    ) -> None:
        self.family = validate_standalone_family(family)
        self.active_fm8_codes = validate_fm8_codes(active_fm8_codes)
        n_vs = _require_nonbool_int(n_vol_strata, "n_vol_strata")
        min_s = _require_nonbool_int(min_samples, "min_samples")
        wt_min = _require_finite_float(white_t_min, "white_t_min")
        a_tol = _require_finite_float(aurc_tol, "aurc_tol")
        k_max = _require_finite_float(kappa_max, "kappa_max")
        ec = _require_finite_float(e_clip, "e_clip")
        cw = _require_finite_float(crps_weight, "crps_weight")
        acc_t = _require_finite_float(accept_tol, "accept_tol")
        if n_vs < 2:
            raise ValueError(f"n_vol_strata must be >= 2, got {n_vs}")
        if k_max <= 0.0 or ec <= 0.0:
            raise ValueError("kappa_max and e_clip must be > 0")
        if wt_min < 0.0 or a_tol < 0.0 or cw < 0.0 or acc_t < 0.0:
            raise ValueError("white_t_min, aurc_tol, crps_weight, and accept_tol must be >= 0")
        self.white_t_min = wt_min
        self.n_vol_strata = n_vs
        self.aurc_tol = a_tol
        self.min_samples = max(20, min_s)
        self.kappa_max = k_max
        self.e_clip = ec
        self.crps_weight = cw
        self.accept_tol = acc_t
        self.enabled = _require_strict_bool_flag(enabled, "enabled")
        self._taus = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)
        self.partition_params: dict[int, _PartitionAbstentionParams] = {}

    @staticmethod
    def _build_control_features(
        sigma: np.ndarray,
        liq: np.ndarray,
        coverage: np.ndarray,
    ) -> np.ndarray:
        sig_s = np.where(np.isfinite(sigma), sigma, 1e-6)
        liq_s = np.where(np.isfinite(liq), liq, 0.0)
        cov_s = np.where(np.isfinite(coverage), coverage, 0.0)
        c1 = np.log(np.maximum(sig_s, 1e-6))
        c2 = np.log1p(np.maximum(liq_s, 0.0))
        c3 = cov_s
        return np.stack([c1, c2, c3], axis=1)

    @staticmethod
    def _white_t_stat_ols_1d(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """Exact FP64 slope and heteroskedastic White (HC0) t-statistic for `y ~ 1 + x`."""
        n = int(x.size)
        if n < 6:
            return 0.0, 0.0
        xm = float(np.mean(x))
        ym = float(np.mean(y))
        dx = x - xm
        dy = y - ym
        sxx = float(np.sum(dx * dx))
        if sxx <= 1e-24:
            return 0.0, 0.0
        beta = float(np.sum(dx * dy)) / sxx
        resid = dy - beta * dx
        # HC0 White variance of slope: sum(dx_i^2 * e_i^2) / sxx^2
        hc0_var = float(np.sum((dx * dx) * (resid * resid))) / (sxx * sxx)
        se = math.sqrt(max(hc0_var, 1e-30))
        return beta, beta / se

    @staticmethod
    def _fit_and_eval_oof_pair(
        ctrl_tr: np.ndarray,
        u_tr: np.ndarray,
        sq_tr: np.ndarray,
        ctrl_ev: np.ndarray,
        u_ev: np.ndarray,
        sq_ev: np.ndarray,
        ev_score_ok: np.ndarray,
        ev_sig_ok: np.ndarray,
        e_clip: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Fit `(beta_u, beta_vol, s_u)` strictly on past `tr` & evaluate forward OOF on `ev`."""
        c_mean = np.mean(ctrl_tr, axis=0)
        c_std = np.maximum(np.std(ctrl_tr, axis=0), 1e-8)
        tr_z = (ctrl_tr - c_mean[None, :]) / c_std[None, :]
        ev_z = (ctrl_ev - c_mean[None, :]) / c_std[None, :]

        x_tr = np.concatenate([np.ones((int(u_tr.size), 1), dtype=np.float64), tr_z], axis=1)
        x_ev = np.concatenate([np.ones((int(u_ev.size), 1), dtype=np.float64), ev_z], axis=1)
        n_tr_f = float(max(int(u_tr.size), 1))
        gram = x_tr.T @ x_tr
        scale_g = max(n_tr_f, float(np.max(np.diag(gram[1:, 1:]))))
        gram[1:, 1:] += (1e-10 * scale_g) * np.eye(3, dtype=np.float64)
        beta_u = np.linalg.solve(gram, x_tr.T @ u_tr)
        u_orth_tr = u_tr - x_tr @ beta_u
        s_u_tr = float(np.std(u_orth_tr))

        u_ev_safe = np.where(ev_score_ok, u_ev, 0.0)
        x_ev_safe = np.where(ev_score_ok[:, None], x_ev, 0.0)
        u_orth_raw = u_ev_safe - x_ev_safe @ beta_u
        u_orth_ev = np.where(ev_score_ok, u_orth_raw, 0.0)
        if s_u_tr > 1e-10:
            e_ev = np.where(
                ev_score_ok,
                np.clip(np.maximum(0.0, u_orth_ev / s_u_tr), 0.0, e_clip),
                0.0,
            )
        else:
            e_ev = np.zeros((int(u_ev.size),), dtype=np.float64)

        ls_tr = tr_z[:, 0]
        ls_ev = np.where(ev_sig_ok, ev_z[:, 0], 0.0)
        xv_tr = np.stack(
            [np.ones((int(u_tr.size),), dtype=np.float64), ls_tr, ls_tr * ls_tr], axis=1
        )
        xv_ev = np.stack(
            [np.ones((int(u_ev.size),), dtype=np.float64), ls_ev, ls_ev * ls_ev], axis=1
        )
        g_vol = xv_tr.T @ xv_tr
        scale_v = max(n_tr_f, float(np.max(np.diag(g_vol[1:, 1:]))))
        g_vol[1:, 1:] += (1e-10 * scale_v) * np.eye(2, dtype=np.float64)
        beta_vol = np.linalg.solve(g_vol, xv_tr.T @ sq_tr)
        sq_tr_mean = float(np.mean(sq_tr))
        exc_ev = np.where(ev_sig_ok, sq_ev - xv_ev @ beta_vol, sq_ev - sq_tr_mean)
        return u_orth_ev, exc_ev, e_ev, s_u_tr

    def fit_cal_stage2(
        self,
        *,
        days: np.ndarray,
        raw_epistemic: np.ndarray,
        mu_a: np.ndarray,
        mu_mkt: np.ndarray,
        quantiles_9: np.ndarray,
        targets: np.ndarray,
        sigma_ref: np.ndarray,
        liq_adv: np.ndarray,
        coverage: np.ndarray,
        fit_end_day: int,
        mat_days: np.ndarray | None = None,
        asset_ids: np.ndarray | None = None,
        weights_kish: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        fm8_partition_ids: np.ndarray | None = None,
        max_allowed_day: int = DEV_END_EPOCH_DAY,
    ) -> dict[int, dict[str, float | bool]]:
        """Fit per-FM-8 vol-orthogonal residualizer, `#842 Law 5` gate, and `100%`-univ `kappa`."""
        fit_cap = assert_discovery_day_sealed(
            fit_end_day,
            label="Proper100PctEpistemicAbstention3E.fit",
            max_allowed_day=max_allowed_day,
        )
        u_all = _require_safe_np_fp_array(raw_epistemic, "raw_epistemic").astype(
            np.float64, copy=False
        )
        if u_all.ndim != 1:
            raise ValueError(f"raw_epistemic must be 1-D, got {u_all.shape}")
        n = int(u_all.shape[0])
        mu_all = _require_safe_np_fp_1d(mu_a, n, "mu_a").astype(np.float64, copy=False)
        mkt_all = _require_safe_np_fp_1d(mu_mkt, n, "mu_mkt").astype(np.float64, copy=False)
        q_all = _require_safe_np_fp_array(quantiles_9, "quantiles_9").astype(np.float64, copy=False)
        if q_all.shape != (n, 9):
            raise ValueError(f"quantiles_9 must have shape ({n}, 9), got {q_all.shape}")
        y_all = _require_safe_np_fp_1d(targets, n, "targets").astype(np.float64, copy=False)
        sig_all = _require_safe_np_fp_1d(sigma_ref, n, "sigma_ref").astype(np.float64, copy=False)
        liq_all = _require_safe_np_fp_1d(liq_adv, n, "liq_adv").astype(np.float64, copy=False)
        cov_all = _require_safe_np_fp_1d(coverage, n, "coverage").astype(np.float64, copy=False)
        d_all = _require_safe_np_int64_1d(days, n, "days")
        m_all = _require_safe_np_int64_1d(mat_days, n, "mat_days") if mat_days is not None else None
        aid_all = (
            _require_safe_np_int64_1d(asset_ids, n, "asset_ids") if asset_ids is not None else None
        )
        w_all = (
            _require_safe_np_fp_1d(weights_kish, n, "weights_kish").astype(np.float64, copy=False)
            if weights_kish is not None
            else np.ones((n,), dtype=np.float64)
        )
        vm = (
            _require_strict_np_bool_1d(valid_mask, n, "valid_mask")
            if valid_mask is not None
            else np.ones((n,), dtype=np.bool_)
        )
        if fm8_partition_ids is None:
            pid = np.full((n,), int(self.active_fm8_codes[0]), dtype=np.int64)
            codes_to_fit = (int(self.active_fm8_codes[0]),)
        else:
            pid = _require_safe_np_int64_1d(fm8_partition_ids, n, "fm8_partition_ids")
            legal = np.isin(pid, np.asarray(self.active_fm8_codes, dtype=np.int64))
            if np.any((pid >= 0) & (~legal)):
                raise ValueError(
                    f"ILLEGAL_FM8_PARTITION_CODE: pids must be in {self.active_fm8_codes}"
                )
            codes_to_fit = self.active_fm8_codes

        # `T10-B-P0-04`: Explicit maturity dates are MANDATORY for dated cal_stage2 abstention fits!
        if m_all is None:
            raise CausalityViolationError(
                "MISSING_ABSTENTION_MAT_DAYS: explicit mat_days is required for "
                "Proper100PctEpistemicAbstention3E.fit_cal_stage2"
            )

        # Enforce Mode-A / Reserve / Future-leak / Cross-Reserve seals on EVERY cal_stage2 row!
        mat_ok = np.ones((n,), dtype=np.bool_)
        if n > 0:
            if np.any(d_all < MIN_VALID_EPOCH_DAY):
                raise SealViolationError("PRE_DS1_EPOCH_DAY_VIOLATION in cal_stage2 days")
            if np.any(d_all >= MODE_B_EPOCH_DAY):
                raise SealViolationError("MODE_B_VIOLATION in cal_stage2 days")
            if np.any(d_all > DEV_END_EPOCH_DAY) or np.any(d_all > fit_cap):
                raise SealViolationError(
                    f"FUTURE_OR_EVAL_SEAL_VIOLATION in cal_stage2 days > fit_end_day={fit_cap}"
                )
            if np.any((d_all >= RESERVE_START_DAY) & (d_all <= RESERVE_END_DAY)):
                raise SealViolationError("RESERVE_SEAL_VIOLATION in cal_stage2 days")
            if np.any(m_all < MIN_VALID_EPOCH_DAY):
                raise SealViolationError("PRE_DS1_EPOCH_DAY_VIOLATION in cal_stage2 mat_days")
            if np.any(m_all >= MODE_B_EPOCH_DAY):
                raise SealViolationError("MODE_B_MAT_DAY_VIOLATION in cal_stage2 mat_days")
            if np.any((m_all >= RESERVE_START_DAY) & (m_all <= RESERVE_END_DAY)):
                raise SealViolationError("RESERVE_MAT_DAY_VIOLATION in cal_stage2 mat_days")
            if np.any(m_all < d_all):
                raise CausalityViolationError("ABSTENTION_MAT_BEFORE_ORIGIN_DAY")
            if np.any((d_all <= RESERVE_END_DAY) & (m_all >= RESERVE_START_DAY)):
                raise SealViolationError("RESERVE_SPANNING_MAT_DAY_VIOLATION in cal_stage2")
            mat_ok = m_all <= fit_cap

        self.partition_params.clear()
        if not self.enabled or n == 0:
            return {}

        # `W3E-P0-02` + `W3E-P0-03`: Separate 100%-universe evaluation eligibility from epistemic
        # score availability, and fix whole-date chronological blocks BEFORE any NaN filtering!
        mandatory_ok = (
            np.isfinite(mu_all)
            & np.isfinite(mkt_all)
            & np.all(np.isfinite(q_all), axis=1)
            & np.isfinite(y_all)
            & np.isfinite(w_all)
            & (w_all > 0.0)
        )
        sig_ok_all = np.isfinite(sig_all) & (sig_all > 0.0)
        score_ok_all = np.isfinite(u_all) & sig_ok_all & np.isfinite(liq_all) & np.isfinite(cov_all)

        out_diag: dict[int, dict[str, float | bool]] = {}
        for code in codes_to_fit:
            part_elig = vm & mat_ok & (pid == int(code))
            n_elig = int(np.sum(part_elig))
            d_p = d_all[part_elig]
            part_dates = np.unique(d_p) if n_elig > 0 else np.empty((0,), dtype=np.int64)
            n_dates = int(part_dates.size)
            mand_p = mandatory_ok[part_elig]
            score_p = score_ok_all[part_elig]
            sig_ok_p = sig_ok_all[part_elig]
            missing_mandatory_cnt = int(np.sum(~mand_p))
            has_missing_mandatory = missing_mandatory_cnt > 0
            n_scored = int(np.sum(mand_p & score_p))

            def _store_rejected(
                *,
                beta_v: np.ndarray,
                cm_v: np.ndarray,
                cs_v: np.ndarray,
                diag_d: dict[str, float | bool],
                _code: int = int(code),
            ) -> None:
                self.partition_params[_code] = _PartitionAbstentionParams(
                    admitted=False,
                    beta_u=beta_v,
                    ctrl_mean=cm_v,
                    ctrl_std=cs_v,
                    s_u=1.0,
                    kappa_epi=0.0,
                    kappa_exec=0.0,
                    diagnostics=diag_d,
                )
                out_diag[_code] = diag_d

            if n_elig < self.min_samples or n_dates < 3:
                _store_rejected(
                    beta_v=np.zeros((4,), dtype=np.float64),
                    cm_v=np.zeros((3,), dtype=np.float64),
                    cs_v=np.ones((3,), dtype=np.float64),
                    diag_d={
                        "admitted": False,
                        "kappa_epi": 0.0,
                        "kappa_exec": 0.0,
                        "n_samples": float(n_elig),
                        "n_scored": float(n_scored),
                        "n_dates": float(n_dates),
                        "missing_mandatory": float(missing_mandatory_cnt),
                    },
                )
                continue

            # `T12-B-P0-06`: Canonical bit-exact sort by `(day, asset_uid)` (or row values)
            u_raw_p = u_all[part_elig]
            mu_raw_p = mu_all[part_elig]
            mkt_raw_p = mkt_all[part_elig]
            q_raw_p = q_all[part_elig]
            y_raw_p = y_all[part_elig]
            sig_raw_p = sig_all[part_elig]
            liq_raw_p = liq_all[part_elig]
            cov_raw_p = cov_all[part_elig]
            w_raw_p = w_all[part_elig]
            m_raw_p = m_all[part_elig]
            if aid_all is not None:
                ord_t = np.lexsort((aid_all[part_elig], d_p))
            else:

                def _k_fin(v: np.ndarray) -> np.ndarray:
                    return np.where(np.isnan(v), np.inf, v)

                ord_t = np.lexsort(
                    (
                        _k_fin(w_raw_p),
                        _k_fin(y_raw_p),
                        _k_fin(mkt_raw_p),
                        _k_fin(mu_raw_p),
                        _k_fin(u_raw_p),
                        _k_fin(cov_raw_p),
                        _k_fin(liq_raw_p),
                        _k_fin(sig_raw_p),
                        m_raw_p,
                        d_p,
                    )
                )
            d_p = d_p[ord_t]
            mand_p = mand_p[ord_t]
            score_p = score_p[ord_t]
            sig_ok_p = sig_ok_p[ord_t]
            u_p = u_raw_p[ord_t]
            mu_p = mu_raw_p[ord_t]
            mkt_p = mkt_raw_p[ord_t]
            q_p = q_raw_p[ord_t]
            y_p = y_raw_p[ord_t]
            sig_p = sig_raw_p[ord_t]
            liq_p = liq_raw_p[ord_t]
            cov_p = cov_raw_p[ord_t]
            w_p = w_raw_p[ord_t]
            m_eff_p = m_raw_p[ord_t]
            ctrl_raw = self._build_control_features(sig_p, liq_p, cov_p)

            # 1. Whole-date strictly chronological 3-block partition fixed BEFORE target filtering:
            #    b0 = initial causal fit block, b1 = forward OOF half 1, b2 = forward OOF half 2!
            d_cut0 = max(1, n_dates // 3)
            rem_d = n_dates - d_cut0
            d_cut1 = d_cut0 + max(1, rem_d // 2)
            b0_dates = part_dates[:d_cut0]
            b1_dates = part_dates[d_cut0:d_cut1]
            b2_dates = part_dates[d_cut1:]
            first_b1 = int(b1_dates[0])
            first_b2 = int(b2_dates[0])

            in_b0 = np.isin(d_p, b0_dates)
            in_b1 = np.isin(d_p, b1_dates)
            in_b2 = np.isin(d_p, b2_dates)

            # Strictly forward, maturity-gated training sets (`mat_train < first_eval_day`)!
            tr_for_b1 = in_b0 & (m_eff_p < first_b1) & mand_p & score_p
            tr_for_b2 = (in_b0 | in_b1) & (m_eff_p < first_b2) & mand_p & score_p
            ev_b1 = in_b1 & mand_p
            ev_b2 = in_b2 & mand_p

            # Full-cal_stage2 residualizer persisted strictly for OOS deployment (scored rows only)
            full_fit_m = mand_p & score_p
            if int(np.sum(full_fit_m)) >= 6:
                cf = ctrl_raw[full_fit_m]
                uf = u_p[full_fit_m]
                c_mean = np.mean(cf, axis=0)
                c_std = np.maximum(np.std(cf, axis=0), 1e-8)
                c_stdz = (cf - c_mean[None, :]) / c_std[None, :]
                x_ctrl_f = np.concatenate(
                    [np.ones((int(uf.size), 1), dtype=np.float64), c_stdz], axis=1
                )
                gram_f = x_ctrl_f.T @ x_ctrl_f
                scale_f = max(float(len(cf)), float(np.max(np.diag(gram_f[1:, 1:]))))
                gram_f[1:, 1:] += (1e-12 * scale_f) * np.eye(3, dtype=np.float64)
                beta_u = np.linalg.solve(gram_f, x_ctrl_f.T @ uf)
                s_u = float(np.std(uf - x_ctrl_f @ beta_u))
            else:
                c_mean = np.zeros((3,), dtype=np.float64)
                c_std = np.ones((3,), dtype=np.float64)
                beta_u = np.zeros((4,), dtype=np.float64)
                s_u = 0.0

            if (
                int(np.sum(tr_for_b1)) < 6
                or int(np.sum(tr_for_b2)) < 6
                or int(np.sum(ev_b1)) < 4
                or int(np.sum(ev_b2)) < 4
            ):
                _store_rejected(
                    beta_v=beta_u,
                    cm_v=c_mean,
                    cs_v=c_std,
                    diag_d={
                        "admitted": False,
                        "kappa_epi": 0.0,
                        "kappa_exec": 0.0,
                        "n_samples": float(n_elig),
                        "n_scored": float(n_scored),
                        "n_dates": float(n_dates),
                        "missing_mandatory": float(missing_mandatory_cnt),
                    },
                )
                continue

            # 2. Strictly forward OOF evaluation (ZERO backward fit, ZERO immature leakage!)
            sq_err = np.where(mand_p, (y_p - mu_p) ** 2, 0.0)
            u_orth_oof = np.zeros((n_elig,), dtype=np.float64)
            exc_err_oof = np.zeros((n_elig,), dtype=np.float64)
            e_full = np.zeros((n_elig,), dtype=np.float64)

            u_b1, exc_b1, e_b1, s_u_b0 = self._fit_and_eval_oof_pair(
                ctrl_raw[tr_for_b1],
                u_p[tr_for_b1],
                sq_err[tr_for_b1],
                ctrl_raw[ev_b1],
                u_p[ev_b1],
                sq_err[ev_b1],
                score_p[ev_b1],
                sig_ok_p[ev_b1],
                self.e_clip,
            )
            u_orth_oof[ev_b1] = u_b1
            exc_err_oof[ev_b1] = exc_b1
            e_full[ev_b1] = e_b1

            u_b2, exc_b2, e_b2, s_u_b01 = self._fit_and_eval_oof_pair(
                ctrl_raw[tr_for_b2],
                u_p[tr_for_b2],
                sq_err[tr_for_b2],
                ctrl_raw[ev_b2],
                u_p[ev_b2],
                sq_err[ev_b2],
                score_p[ev_b2],
                sig_ok_p[ev_b2],
                self.e_clip,
            )
            u_orth_oof[ev_b2] = u_b2
            exc_err_oof[ev_b2] = exc_b2
            e_full[ev_b2] = e_b2

            ev_all = ev_b1 | ev_b2
            u_ev_all = u_orth_oof[ev_all]
            exc_ev_all = exc_err_oof[ev_all]
            sq_ev_all = sq_err[ev_all]
            s_u_oof = float(np.std(u_ev_all))

            # Gate 2 `cov_h1` / `cov_h2` computed on fixed whole-date blocks (`h1` 0-ULP vs `h2`!)
            cov_h1 = float(np.mean((u_b1 - np.mean(u_b1)) * (exc_b1 - np.mean(exc_b1))))
            cov_h2 = float(np.mean((u_b2 - np.mean(u_b2)) * (exc_b2 - np.mean(exc_b2))))

            # True 100%-universe base objective across ALL `n_elig` eligible rows (when complete)
            base_obj = 0.0
            best_obj = 0.0
            if not has_missing_mandatory:
                w_n = _normalize_positive_weights_np_fp64(w_p)
                mu_cs_p = mu_p - mkt_p
                q_cent_p = q_p - mu_p[:, None]

                def _eval_100pct_obj(
                    k_val: float,
                    *,
                    _e: np.ndarray = e_full,
                    _mkt: np.ndarray = mkt_p,
                    _mcs: np.ndarray = mu_cs_p,
                    _qc: np.ndarray = q_cent_p,
                    _wn: np.ndarray = w_n,
                    _yp: np.ndarray = y_p,
                ) -> float:
                    denom = 1.0 + k_val * _e
                    mu_a_k = _mkt + _mcs / denom
                    q_a_k = mu_a_k[:, None] + np.sqrt(denom)[:, None] * _qc
                    mse_k = float(np.sum(_wn * ((mu_a_k - _yp) ** 2)))
                    crps_k = float(np.sum(_wn * _crps_pl_np_fp64(q_a_k, _yp, self._taus)))
                    return mse_k + self.crps_weight * crps_k

                base_obj = _eval_100pct_obj(0.0)
                best_obj = base_obj

            if (
                has_missing_mandatory
                or s_u <= 1e-10
                or s_u_oof <= 1e-10
                or s_u_b0 <= 1e-10
                or s_u_b01 <= 1e-10
            ):
                _store_rejected(
                    beta_v=beta_u,
                    cm_v=c_mean,
                    cs_v=c_std,
                    diag_d={
                        "admitted": False,
                        "kappa_epi": 0.0,
                        "kappa_exec": 0.0,
                        "white_t": 0.0,
                        "cov_h1": cov_h1,
                        "cov_h2": cov_h2,
                        "delta_aurc_total": 0.0,
                        "delta_aurc_within_vol": 0.0,
                        "base_100pct_obj": base_obj,
                        "best_100pct_obj": best_obj,
                        "n_samples": float(n_elig),
                        "n_scored": float(n_scored),
                        "n_dates": float(n_dates),
                        "missing_mandatory": float(missing_mandatory_cnt),
                    },
                )
                continue

            # Gate 1: Heteroskedastic White t-stat >= 1.96 on strict forward OOF residuals
            _, white_t = self._white_t_stat_ols_1d(u_ev_all, exc_ev_all)
            split_half_ok = bool(cov_h1 > 0.0 and cov_h2 > 0.0)

            # Gate 3: Dual #842 Law 5 tie-averaged AURC gate (total & rank-stratified 5-vol)
            tot_aurc = _compute_aurc_metrics_fp64(sq_ev_all, u_ev_all)
            sig_ev_raw = sig_p[ev_all]
            sig_ev_fin = sig_ev_raw[sig_ok_p[ev_all]]
            sig_med = float(np.median(sig_ev_fin)) if sig_ev_fin.size > 0 else 1.0
            sig_ev_ord = np.where(sig_ok_p[ev_all], sig_ev_raw, sig_med)
            sig_order = np.argsort(sig_ev_ord, kind="mergesort")
            sig_sorted = sig_ev_ord[sig_order]
            n_ev_s = int(sig_sorted.size)
            # `T12-B-P0-06`: Snap every stratum boundary to the end of its vol tie group!
            snapped_cuts: list[int] = []
            prev_c = 0
            for j in range(1, self.n_vol_strata):
                rc = (n_ev_s * j) // self.n_vol_strata
                if rc <= 0 or rc >= n_ev_s:
                    continue
                c_end = int(np.searchsorted(sig_sorted, sig_sorted[rc - 1], side="right"))
                if prev_c < c_end < n_ev_s:
                    snapped_cuts.append(c_end)
                    prev_c = c_end
            bounds = [0, *snapped_cuts, n_ev_s]
            strata_indices = [sig_order[bounds[j] : bounds[j + 1]] for j in range(len(bounds) - 1)]
            within_deltas: list[float] = []
            within_ws: list[float] = []
            for s_idx_arr in strata_indices:
                cnt_s = int(s_idx_arr.size)
                if cnt_s >= 4:
                    st_m = _compute_aurc_metrics_fp64(sq_ev_all[s_idx_arr], u_ev_all[s_idx_arr])
                    within_deltas.append(st_m["delta_aurc"])
                    within_ws.append(float(cnt_s))
            delta_within = (
                float(np.average(within_deltas, weights=within_ws)) if within_deltas else 0.0
            )
            aurc_gate_ok = bool(
                (tot_aurc["delta_aurc"] < -self.aurc_tol) and (delta_within < -self.aurc_tol)
            )
            gates_passed = bool((white_t >= self.white_t_min) and split_half_ok and aurc_gate_ok)

            # 3. 1-D Golden-section fit of kappa_epi minimizing true 100%-universe MSE + w*CRPS
            kappa_epi = 0.0
            kappa_exec = 0.0
            if gates_passed:
                lo_k, hi_k = 0.0, self.kappa_max
                gr = (math.sqrt(5.0) - 1.0) * 0.5
                x1 = hi_k - gr * (hi_k - lo_k)
                x2 = lo_k + gr * (hi_k - lo_k)
                f1 = _eval_100pct_obj(x1)
                f2 = _eval_100pct_obj(x2)
                for _ in range(36):
                    if f1 < f2:
                        hi_k = x2
                        x2, f2 = x1, f1
                        x1 = hi_k - gr * (hi_k - lo_k)
                        f1 = _eval_100pct_obj(x1)
                    else:
                        lo_k = x1
                        x1, f1 = x2, f2
                        x2 = lo_k + gr * (hi_k - lo_k)
                        f2 = _eval_100pct_obj(x2)
                k_cand = 0.5 * (lo_k + hi_k)
                cand_obj = _eval_100pct_obj(k_cand)
                if cand_obj < base_obj - self.accept_tol and k_cand > 1e-6:
                    kappa_epi = k_cand
                    kappa_exec = k_cand
                    best_obj = cand_obj
                else:
                    gates_passed = False
                    best_obj = base_obj

            diag = {
                "admitted": gates_passed,
                "kappa_epi": kappa_epi,
                "kappa_exec": kappa_exec,
                "white_t": white_t,
                "cov_h1": cov_h1,
                "cov_h2": cov_h2,
                "aurc_total": tot_aurc["aurc"],
                "delta_aurc_total": tot_aurc["delta_aurc"],
                "delta_aurc_within_vol": delta_within,
                "augrc": tot_aurc["augrc"],
                "risk_at_70": tot_aurc["risk_at_70"],
                "risk_at_80": tot_aurc["risk_at_80"],
                "risk_at_90": tot_aurc["risk_at_90"],
                "base_100pct_obj": base_obj,
                "best_100pct_obj": best_obj,
                "n_samples": float(n_elig),
                "n_scored": float(n_scored),
                "n_dates": float(n_dates),
                "missing_mandatory": float(missing_mandatory_cnt),
            }
            self.partition_params[int(code)] = _PartitionAbstentionParams(
                admitted=gates_passed,
                beta_u=beta_u,
                ctrl_mean=c_mean,
                ctrl_std=c_std,
                s_u=s_u,
                kappa_epi=kappa_epi,
                kappa_exec=kappa_exec,
                diagnostics=diag,
            )
            out_diag[int(code)] = diag
        return out_diag

    def _compute_excess_e_by_partition(
        self,
        raw_epistemic: np.ndarray,
        sigma_ref: np.ndarray,
        liq_adv: np.ndarray,
        coverage: np.ndarray,
        fm8_partition_ids: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        u = _require_safe_np_fp_array(raw_epistemic, "raw_epistemic").astype(np.float64, copy=False)
        if u.ndim != 1:
            raise ValueError(f"raw_epistemic must be 1-D, got {u.shape}")
        n = int(u.shape[0])
        sig = _require_safe_np_fp_1d(sigma_ref, n, "sigma_ref").astype(np.float64, copy=False)
        liq = _require_safe_np_fp_1d(liq_adv, n, "liq_adv").astype(np.float64, copy=False)
        cov = _require_safe_np_fp_1d(coverage, n, "coverage").astype(np.float64, copy=False)

        pid_opt = _validate_np_fm8_pids(fm8_partition_ids, n, self.active_fm8_codes)
        pid = (
            np.full((n,), int(self.active_fm8_codes[0]), dtype=np.int64)
            if pid_opt is None
            else pid_opt
        )

        e_out = np.zeros((n,), dtype=np.float64)
        k_epi_out = np.zeros((n,), dtype=np.float64)
        k_exec_out = np.zeros((n,), dtype=np.float64)
        any_active = False

        for code, p_cfg in self.partition_params.items():
            if not p_cfg.admitted or p_cfg.kappa_epi <= 0.0:
                continue
            m_p = pid == int(code)
            if not np.any(m_p):
                continue
            ctrl_raw = self._build_control_features(sig[m_p], liq[m_p], cov[m_p])
            c_stdz = (ctrl_raw - p_cfg.ctrl_mean[None, :]) / p_cfg.ctrl_std[None, :]
            x_ctrl = np.concatenate(
                [np.ones((int(np.sum(m_p)), 1), dtype=np.float64), c_stdz], axis=1
            )
            u_m = u[m_p]
            u_fin = (
                np.isfinite(u_m)
                & np.isfinite(sig[m_p])
                & (sig[m_p] > 0.0)
                & np.isfinite(liq[m_p])
                & np.isfinite(cov[m_p])
            )
            u_safe = np.where(u_fin, u_m, 0.0)
            u_orth = u_safe - x_ctrl @ p_cfg.beta_u
            e_p = np.where(
                u_fin, np.clip(np.maximum(0.0, u_orth / p_cfg.s_u), 0.0, self.e_clip), 0.0
            )
            e_out[m_p] = e_p
            k_epi_out[m_p] = p_cfg.kappa_epi
            k_exec_out[m_p] = p_cfg.kappa_exec
            any_active = True
        return e_out, k_epi_out, k_exec_out, any_active

    def apply_forecast_shrinkage(
        self,
        *,
        mu_a: np.ndarray,
        mu_mkt: np.ndarray,
        quantiles_9: np.ndarray,
        raw_epistemic: np.ndarray,
        sigma_ref: np.ndarray,
        liq_adv: np.ndarray,
        coverage: np.ndarray,
        valid_mask: np.ndarray | None = None,
        fm8_partition_ids: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Apply continuous `100%`-universe prior shrinkage (`0-ULP` when OFF or un-admitted!)."""
        mu_in = _require_safe_np_fp_array(mu_a, "mu_a")
        q_in = _require_safe_np_fp_array(quantiles_9, "quantiles_9")
        if mu_in.ndim != 1:
            raise ValueError(f"mu_a must be 1-D, got {mu_in.shape}")
        n = int(mu_in.shape[0])
        if q_in.shape != (n, 9):
            raise ValueError(f"Expected quantiles_9 ({n}, 9), got {q_in.shape}")
        # Validate ALL secondary inputs BEFORE `if not self.enabled:` (`NEON-P0-01`/`CARBON-P0-04`)!
        mkt64 = _require_safe_np_fp_1d(mu_mkt, n, "mu_mkt").astype(np.float64, copy=False)
        _ = _require_safe_np_fp_1d(raw_epistemic, n, "raw_epistemic")
        _ = _require_safe_np_fp_1d(sigma_ref, n, "sigma_ref")
        _ = _require_safe_np_fp_1d(liq_adv, n, "liq_adv")
        _ = _require_safe_np_fp_1d(coverage, n, "coverage")
        vm = (
            _require_strict_np_bool_1d(valid_mask, n, "valid_mask")
            if valid_mask is not None
            else np.ones((n,), dtype=np.bool_)
        )
        _ = _validate_np_fm8_pids(fm8_partition_ids, n, self.active_fm8_codes)
        mu64 = mu_in.astype(np.float64, copy=False)
        q64 = q_in.astype(np.float64, copy=False)
        fin_row = np.isfinite(mu64) & np.isfinite(mkt64) & np.all(np.isfinite(q64), axis=1)
        n_elig_i = int(np.sum(vm))
        n_eval_i = int(np.sum(vm & fin_row))
        if not self.enabled or n == 0 or not self.partition_params:
            return {
                "mu_abst": mu_in,
                "quantiles_abst_9": q_in,
                "excess_epistemic": np.zeros((n,), dtype=np.float64),
                "shrink_factor": np.ones((n,), dtype=np.float64),
                "n_eligible": n_elig_i,
                "n_evaluated": n_eval_i,
                "active": False,
            }

        e_vec, k_epi, _, any_active = self._compute_excess_e_by_partition(
            raw_epistemic, sigma_ref, liq_adv, coverage, fm8_partition_ids
        )
        if not any_active:
            return {
                "mu_abst": mu_in,
                "quantiles_abst_9": q_in,
                "excess_epistemic": e_vec,
                "shrink_factor": np.ones((n,), dtype=np.float64),
                "n_eligible": n_elig_i,
                "n_evaluated": n_eval_i,
                "active": False,
            }

        act = vm & fin_row & (k_epi > 0.0) & (e_vec > 0.0)

        denom = 1.0 + k_epi * e_vec
        shrink = np.where(act, 1.0 / denom, 1.0)
        widen = np.where(act, np.sqrt(denom), 1.0)

        mu64_s = np.where(act, mu64, 0.0)
        mkt64_s = np.where(act, mkt64, 0.0)
        q64_s = np.where(act[:, None], q64, 0.0)

        mu_abst_64 = mkt64_s + shrink * (mu64_s - mkt64_s)
        q_abst_64 = mu_abst_64[:, None] + widen[:, None] * (q64_s - mu64_s[:, None])

        # Preserve exact input bits (including -0.0!) on invalid, non-finite, or inactive rows!
        mu_out = np.where(act, mu_abst_64.astype(mu_in.dtype, copy=False), mu_in)
        q_out = np.where(act[:, None], q_abst_64.astype(q_in.dtype, copy=False), q_in)
        return {
            "mu_abst": mu_out,
            "quantiles_abst_9": q_out,
            "excess_epistemic": e_vec,
            "shrink_factor": shrink,
            "n_eligible": n_elig_i,
            "n_evaluated": n_eval_i,
            "active": True,
        }

    def compute_exposure_dampener(
        self,
        *,
        raw_epistemic: np.ndarray,
        sigma_ref: np.ndarray,
        liq_adv: np.ndarray,
        coverage: np.ndarray,
        valid_mask: np.ndarray | None = None,
        fm8_partition_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute `100%`-universe exposure dampener `g_abst = 1 / (1 + kappa_exec * e)`."""
        u = _require_safe_np_fp_array(raw_epistemic, "raw_epistemic").astype(np.float64, copy=False)
        if u.ndim != 1:
            raise ValueError(f"raw_epistemic must be 1-D, got {u.shape}")
        n = int(u.shape[0])
        _ = _require_safe_np_fp_1d(sigma_ref, n, "sigma_ref")
        _ = _require_safe_np_fp_1d(liq_adv, n, "liq_adv")
        _ = _require_safe_np_fp_1d(coverage, n, "coverage")
        vm = (
            _require_strict_np_bool_1d(valid_mask, n, "valid_mask")
            if valid_mask is not None
            else np.ones((n,), dtype=np.bool_)
        )
        _ = _validate_np_fm8_pids(fm8_partition_ids, n, self.active_fm8_codes)
        if not self.enabled or n == 0 or not self.partition_params:
            return np.ones((n,), dtype=np.float64)
        e_vec, _, k_exec, any_active = self._compute_excess_e_by_partition(
            raw_epistemic, sigma_ref, liq_adv, coverage, fm8_partition_ids
        )
        if not any_active:
            return np.ones((n,), dtype=np.float64)
        return np.where(vm, 1.0 / (1.0 + k_exec * e_vec), 1.0)


__all__ = [
    "CANONICAL_FAMILIES",
    "DEV_END_EPOCH_DAY",
    "DTACI_GAMMA_GRID_5",
    "FM8_LEGAL_CODES",
    "FP_OUTCOME_AMBIGUOUS",
    "FP_OUTCOME_DOWN_HIT",
    "FP_OUTCOME_RIGHT_CENSORED",
    "FP_OUTCOME_SURVIVE",
    "FP_OUTCOME_UP_HIT",
    "HORIZON_DAYS_4",
    "HORIZON_WEIGHTS_DEFAULT_4",
    "MIN_VALID_EPOCH_DAY",
    "MODE_B_EPOCH_DAY",
    "QUANTILE_LEVELS_9",
    "RESERVE_END_DAY",
    "RESERVE_START_DAY",
    "TRAIN_END_EPOCH_DAY",
    "CausalFP2ParamCalibrator3E",
    "CausalityViolationError",
    "CleanTwoPhaseLPFTDriver3E",
    "DiagonalFisherL2SPAnchor3E",
    "FrozenSFTPredictorGuard3E",
    "Lag2DtACIQuantileConformal3E",
    "MultiHorizonCoherentProperLoss3E",
    "MultiHorizonPythagoreanOrthoLossA3E",
    "Proper100PctEpistemicAbstention3E",
    "SealViolationError",
    "Wave3EFamilySFTRecipe",
    "assert_discovery_day_sealed",
    "build_wave3e_family_optimizer_groups",
    "clip_trunk_and_readout_grads_split_",
    "compose_location_coherent_quantiles_fp64",
    "compute_kish_fp_censored_nll_fp64",
    "compute_piecewise_linear_mean_weights_fp64",
    "compute_two_stratum_kish_weights_fp64",
    "crps_piecewise_linear_exact_fp64",
    "evaluate_pillar2_dfl_sft_dual_gate",
    "extract_anchor_lrs_from_optimizer",
    "get_wave3e_family_sft_recipe",
    "pava_project_quantiles_2d_fp64",
    "reject_low_precision_dtype",
    "validate_fm8_codes",
    "validate_fm8_partition_ids_strict",
    "validate_standalone_family",
]
