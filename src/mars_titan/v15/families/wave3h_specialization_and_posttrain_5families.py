#!/usr/bin/env python3
"""
Wave 3H Production Module: Supervised Specialization (EWC/Fisher + WiSE-FT) &
Strictly Causal Stock-Level Post-Training (EWC-TTT, Online CRC + DtACI,
Composed Epistemic Abstention + Honest F1 Scorecard, Bounded SPO+ + CAL-EB)
for Standalone MARS-TITAN V15 Families (F1..F5).

First-Principles Architectural & Safety Guarantees:
  - Strictly standalone per family (F1..F5); ZERO cross-family imports or mixing (#419).
  - Strictly IEEE-754 float32 / float64 (#1934); ZERO half-precision dtypes, TF32, or
    non-deterministic scatter accumulation.
  - Strict Mode-A temporal seal [-16071..13148] U [14610..18627]: blocks pre-1926,
    Reserve [13149..14609], Reserve-spanning (origin < 13149 & mat > 14609),
    EVAL [18628..19722], and Mode-B (>= 19723) BEFORE enabled=False and BEFORE masking.
  - Reversible enabled=False bit-exact 0-ULP passthrough (preserving -0.0 signbits,
    zero state/buffer/RNG mutations, zero extra registered parameters).
  - Zero bare assert statements, zero hot-path host-device syncs in PyTorch forward(),
    ambient autocast(enabled=False), and pre-layer NaN/Inf-pad sanitization.
"""

from __future__ import annotations

import copy
import math
import re
import unicodedata
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import torch
from torch import Tensor, nn

__all__ = [
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "MODE_A_MAX_EPOCH_DAY",
    "MODE_A_MIN_EPOCH_DAY",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "VALID_PROTOCOL_MODES_3H",
    "STANDALONE_FAMILIES",
    "BoundedSPOPlusCalEB3H",
    "BoundedSPOPlusConfig3H",
    "BoundedSPOPlusHybridLoss3H",
    "CausalEWCResidualTTT3H",
    "CausalEWCResidualTTTConfig3H",
    "ComposedEpistemicAbstentionConfig3H",
    "ComposedEpistemicAbstentionGate3H",
    "EWCWiSEFTConfig3H",
    "EWCWiSEFTSpecializer3H",
    "OnlineCRCConfig3H",
    "OnlineCRCDownsideRiskController3H",
    "Wave3HAttachError",
    "Wave3HContractError",
    "Wave3HSealError",
    "Wave3HSpecPostTrainAttachConfig",
    "Wave3HSpecPostTrainHandle",
    "Wave3HStandaloneFamilyResidualModule",
    "attach_wave3h_spec_posttrain_upgrade",
    "compute_bounded_spo_plus_loss_and_subgrad_fp64",
    "compute_diagonal_empirical_fisher_fp64",
    "compute_honest_f1_scorecard_fp64",
    "fit_causal_f1_threshold_exact_fp64",
    "solve_dollar_neutral_box_oracle_fp64",
    "validate_mode_a_epoch_days",
    "validate_mode_a_source_path",
    "validate_strict_fp_numpy",
    "validate_strict_fp_torch",
]

# ---------------------------------------------------------------------------
# Canonical Constants & Typed Exceptions
# ---------------------------------------------------------------------------

MODE_A_MIN_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31
MODE_A_MAX_EPOCH_DAY: int = 18627  # 2020-12-31
MODE_B_MIN_EPOCH_DAY: int = 19723  # 2024-01-01
PROTOCOL_MODE_RESERVE_SEALED: str = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: str = "continuous_expanding"
VALID_PROTOCOL_MODES_3H: tuple[str, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)

FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
FM8_PADDING_CODE: int = -1
STANDALONE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")

SPO_PLUS_MAX_ETA: float = 0.05  # Empirically proven hard cap (eta > 0.05 overfits 1d decile noise)
SCHEDULE_FREE_PRIMAL_KEYS: tuple[str, ...] = ("z", "x", "x_polyak", "y_train_backup")

_FORBIDDEN_PATH_SUBSTRINGS: tuple[str, ...] = (
    "mode_b",
    "mode-b",
    "modeb",
    "reserve_2006",
    "2006_2009",
    "holdout",
    "scaler_train",
    "scaler-train",
    "preds_eval",
    "preds-eval",
    "omni_",
    "post_2020",
    "post-2020",
    "intraday_10tf",
    "intraday-10tf",
    "finra",
    "price_raw",
    "quantmind",
    "static_gics",
    "static_sic",
    "rescued_fp32",
    "per_asset_session_rescued",
    "2024plus",
    "live_t0",
)
_FORBIDDEN_SINGLE_TOKENS: frozenset[str] = frozenset({"eval", "reserve", "holdout", "modeb"})
_FORBIDDEN_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mode", "b"),
        ("scaler", "train"),
        ("post", "2020"),
        ("preds", "eval"),
        ("intraday", "10"),
        ("10", "tf"),
        ("live", "t0"),
        ("2006", "2009"),
        ("price", "raw"),
        ("static", "gics"),
        ("static", "sic"),
        ("rescued", "fp"),
        ("rescued", "fp32"),
        ("session", "rescued"),
    }
)
_PCT_ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_ALPHA_DIGIT_RE = re.compile(r"[a-z]+|[0-9]+")


class Wave3HSealError(ValueError):
    """Raised on any Mode-A / Reserve / EVAL / Mode-B / temporal-leak / path-firewall breach."""


class Wave3HContractError(ValueError):
    """Raised on #1934 precision, shape, finite-value, FM-8, or math invariant violations."""


class Wave3HAttachError(ValueError):
    """Raised on illegal family mixing (#419) or double-attach / invalid detach."""


# ---------------------------------------------------------------------------
# Fail-Closed Validators (Always Run BEFORE enabled=False and BEFORE Masking)
# ---------------------------------------------------------------------------


def _reject_bool_scalar(val: Any, name: str) -> None:
    if isinstance(val, (bool, np.bool_)):
        raise Wave3HContractError(f"{name} must not be bool/np.bool_, got {type(val).__name__}")


def _validate_finite_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    _reject_bool_scalar(val, name)
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise Wave3HContractError(f"{name} must be real scalar, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise Wave3HContractError(f"{name} must be finite, got {fval!r}")
    if min_val is not None:
        if strict_min and not (fval > min_val):
            raise Wave3HContractError(f"{name} must satisfy > {min_val}, got {fval}")
        if not strict_min and not (fval >= min_val):
            raise Wave3HContractError(f"{name} must satisfy >= {min_val}, got {fval}")
    if max_val is not None:
        if strict_max and not (fval < max_val):
            raise Wave3HContractError(f"{name} must satisfy < {max_val}, got {fval}")
        if not strict_max and not (fval <= max_val):
            raise Wave3HContractError(f"{name} must satisfy <= {max_val}, got {fval}")
    return fval


def _validate_int_scalar(
    val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None
) -> int:
    _reject_bool_scalar(val, name)
    if not isinstance(val, (int, np.integer)):
        raise Wave3HContractError(f"{name} must be integer, got {type(val).__name__}")
    ival = int(val)
    if min_val is not None and ival < min_val:
        raise Wave3HContractError(f"{name} must be >= {min_val}, got {ival}")
    if max_val is not None and ival > max_val:
        raise Wave3HContractError(f"{name} must be <= {max_val}, got {ival}")
    return ival


def _validate_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise Wave3HContractError(f"{name} must be Python bool, got {type(val).__name__}")
    return val


def validate_strict_fp_numpy(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
    require_finite: bool = True,
) -> np.ndarray:
    """Enforces #1934 strict float32/float64 plain np.ndarray (no MaskedArray/subclass)."""
    if type(arr) is not np.ndarray:
        raise Wave3HContractError(f"{name} must be exact np.ndarray, got {type(arr).__name__}")
    if arr.dtype not in (np.float32, np.float64):
        raise Wave3HContractError(f"{name} must be float32 or float64 (#1934), got {arr.dtype}")
    if ndim is not None and arr.ndim != ndim:
        raise Wave3HContractError(f"{name} must have ndim={ndim}, got shape={arr.shape}")
    if require_finite and arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise Wave3HContractError(f"{name} contains non-finite (NaN/Inf) entries")
    return arr


def validate_strict_bool_mask_numpy(
    arr: Any, name: str, *, expected_shape: tuple[int, ...]
) -> np.ndarray:
    if type(arr) is not np.ndarray:
        raise Wave3HContractError(f"{name} must be exact np.ndarray, got {type(arr).__name__}")
    if arr.dtype != np.bool_:
        raise Wave3HContractError(f"{name} must have dtype bool, got {arr.dtype}")
    if arr.shape != expected_shape:
        raise Wave3HContractError(
            f"{name} shape mismatch: expected {expected_shape}, got {arr.shape}"
        )
    return arr


def validate_strict_int_numpy(arr: Any, name: str, *, ndim: int | None = None) -> np.ndarray:
    if type(arr) is not np.ndarray:
        raise Wave3HContractError(f"{name} must be exact np.ndarray, got {type(arr).__name__}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise Wave3HContractError(
            f"{name} must be integer np.ndarray (never bool/float), got {arr.dtype}"
        )
    if ndim is not None and arr.ndim != ndim:
        raise Wave3HContractError(f"{name} must have ndim={ndim}, got shape={arr.shape}")
    return arr


def validate_strict_fp_torch(
    t: Any,
    name: str,
    *,
    ndim: int | None = None,
    require_finite: bool = False,
) -> Tensor:
    """Enforces #1934 strict IEEE-754 torch.float32 / torch.float64."""
    if not isinstance(t, Tensor):
        raise Wave3HContractError(f"{name} must be torch.Tensor, got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise Wave3HContractError(f"{name} must be float32 or float64 (#1934), got {t.dtype}")
    if ndim is not None and t.ndim != ndim:
        raise Wave3HContractError(f"{name} must have ndim={ndim}, got shape={tuple(t.shape)}")
    if require_finite and t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
        raise Wave3HContractError(f"{name} contains non-finite (NaN/Inf) entries")
    return t


def validate_fm8_numpy(
    fm8: np.ndarray | None, n_rows: int, *, active_codes: tuple[int, ...] = FM8_LEGAL_CODES
) -> np.ndarray:
    if fm8 is None:
        return np.full(n_rows, active_codes[0], dtype=np.int64)
    arr = validate_strict_int_numpy(fm8, "fm8_partition_ids", ndim=1)
    if arr.shape[0] != n_rows:
        raise Wave3HContractError(f"fm8_partition_ids length {arr.shape[0]} != n_rows {n_rows}")
    if arr.size > 0:
        uniq = {int(v) for v in np.unique(arr)}
        illegal = uniq - FM8_LEGAL_SET - {FM8_PADDING_CODE}
        if illegal:
            raise Wave3HContractError(
                f"Illegal FM-8 partition code(s) {sorted(illegal)}; legal={FM8_LEGAL_CODES}"
            )
    return arr.astype(np.int64, copy=False)


def validate_mode_a_source_path(path_like: Any) -> str:
    """
    Adversarial path firewall: 32-iter NFKC-inside-unquote fixed point failing closed
    on unconverged/remaining %XX, NUL, path traversal, sealed substrings, alpha-digit
    split tokens, and sealed consecutive token pairs.
    """
    if isinstance(path_like, Path):
        raw = str(path_like)
    elif isinstance(path_like, str):
        raw = path_like
    else:
        raise Wave3HSealError(f"source path must be str or Path, got {type(path_like).__name__}")
    if not raw or not raw.strip():
        raise Wave3HSealError("source path must be non-empty")

    cur = raw
    converged = False
    for _ in range(32):
        if "\x00" in cur:
            raise Wave3HSealError("source path contains NUL byte")
        nxt = unicodedata.normalize("NFKC", urllib.parse.unquote(cur))
        if "\x00" in nxt:
            raise Wave3HSealError("decoded source path contains NUL byte")
        if nxt == cur:
            converged = True
            break
        cur = nxt

    if not converged or _PCT_ENCODED_RE.search(cur):
        raise Wave3HSealError(f"unconverged or residual percent-encoding in source path: {raw!r}")

    for ch in cur:
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf", "Cs", "Co", "Cn", "Mn", "Mc", "Me") or ord(ch) > 127:
            raise Wave3HSealError(
                f"forbidden control/format/non-ASCII char U+{ord(ch):04X} ({cat}) in {raw!r}"
            )

    norm = cur.replace("\\", "/").lower()
    segments = [seg for seg in norm.split("/") if seg]
    if any(seg == ".." for seg in segments):
        raise Wave3HSealError(f"path traversal ('..') forbidden in source path: {raw!r}")

    for bad_sub in _FORBIDDEN_PATH_SUBSTRINGS:
        if bad_sub in norm:
            raise Wave3HSealError(f"sealed substring {bad_sub!r} forbidden in source path: {raw!r}")

    all_tokens: list[str] = []
    for seg in segments:
        raw_parts = [p for p in _NON_ALNUM_RE.split(seg) if p]
        for part in raw_parts:
            if part in _FORBIDDEN_SINGLE_TOKENS:
                raise Wave3HSealError(f"sealed token {part!r} forbidden in source path: {raw!r}")
            sub_toks = _ALPHA_DIGIT_RE.findall(part)
            for st in sub_toks:
                if st in _FORBIDDEN_SINGLE_TOKENS:
                    raise Wave3HSealError(
                        f"sealed alpha-digit token {st!r} forbidden in source path: {raw!r}"
                    )
            all_tokens.extend(sub_toks)

    for idx in range(len(all_tokens) - 1):
        pair = (all_tokens[idx], all_tokens[idx + 1])
        if pair in _FORBIDDEN_TOKEN_PAIRS:
            raise Wave3HSealError(f"sealed token pair {pair!r} forbidden in source path: {raw!r}")

    return raw


def _validate_protocol_mode_3h(protocol_mode: Any) -> str:
    if not isinstance(protocol_mode, str) or protocol_mode not in VALID_PROTOCOL_MODES_3H:
        raise Wave3HSealError(
            f"INVALID_PROTOCOL_MODE: got {protocol_mode!r}; expected {VALID_PROTOCOL_MODES_3H}"
        )
    return protocol_mode


def _factor_spd_cholesky_fp64(mat: np.ndarray, *, base_jitter: float = 1e-12) -> np.ndarray:
    """Symmetrized FP64 Cholesky factorization with bounded diagonal jitter fallback."""
    sym = 0.5 * (mat + mat.T)
    n = sym.shape[0]
    eye = np.eye(n, dtype=np.float64)
    scale = max(float(np.max(np.abs(np.diag(sym)))), 1.0)
    jitter = 0.0
    for attempt in range(8):
        try:
            return np.linalg.cholesky(sym if jitter == 0.0 else sym + jitter * eye)
        except np.linalg.LinAlgError:
            jitter = base_jitter * scale if attempt == 0 else jitter * 10.0
    raise Wave3HContractError("SPD Cholesky factorization failed after bounded jitter retries")


def _solve_spd_cholesky_fp64(
    mat: np.ndarray, rhs: np.ndarray, *, base_jitter: float = 1e-12
) -> np.ndarray:
    """Solve symmetric positive-definite linear system M x = b via FP64 Cholesky."""
    chol = _factor_spd_cholesky_fp64(mat, base_jitter=base_jitter)
    y = scipy.linalg.solve_triangular(chol, rhs, lower=True, check_finite=False)
    return scipy.linalg.solve_triangular(chol.T, y, lower=False, check_finite=False)


def _check_single_mode_a_day(
    day_val: int,
    name: str,
    *,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> None:
    pm = _validate_protocol_mode_3h(protocol_mode)
    if day_val < MODE_A_MIN_EPOCH_DAY:
        raise Wave3HSealError(
            f"{name}={day_val} precedes Mode-A floor {MODE_A_MIN_EPOCH_DAY} (1926-01-01)"
        )
    if (
        pm == PROTOCOL_MODE_RESERVE_SEALED
        and RESERVE_START_EPOCH_DAY <= day_val <= RESERVE_END_EPOCH_DAY
    ):
        raise Wave3HSealError(
            f"{name}={day_val} violates sealed Reserve 2006-2009 "
            f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}]"
        )
    if day_val >= MODE_B_MIN_EPOCH_DAY:
        raise Wave3HSealError(
            f"{name}={day_val} violates sealed Mode-B holdout >= {MODE_B_MIN_EPOCH_DAY}"
        )
    if day_val > MODE_A_MAX_EPOCH_DAY:
        raise Wave3HSealError(f"{name}={day_val} violates sealed EVAL > {MODE_A_MAX_EPOCH_DAY}")


def validate_mode_a_epoch_days(
    origin_days: Any,
    *,
    mat_days: Any = None,
    max_allowed_day: int | None = None,
    min_required_day: int | None = None,
    name: str = "epoch_days",
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Validates ALL epoch days BEFORE any valid_mask filtering or enabled=False short-circuit.
    Under default ``mode_a_reserve_sealed`` enforces [-16071..13148] U [14610..18627] and no
    Reserve spans; under ``continuous_expanding`` admits Window-2 GFC [13149..14609] while
    unconditionally blocking < -16071, EVAL (> 18627), Mode-B (>= 19723), and mat_day < origin_day.
    """
    pm = _validate_protocol_mode_3h(protocol_mode)
    reserve_sealed = pm == PROTOCOL_MODE_RESERVE_SEALED
    if isinstance(origin_days, (int, np.integer)) and not isinstance(origin_days, (bool, np.bool_)):
        od = np.array([int(origin_days)], dtype=np.int64)
    else:
        od = validate_strict_int_numpy(origin_days, name).astype(np.int64, copy=False)

    if od.size > 0:
        if bool(np.any(od < MODE_A_MIN_EPOCH_DAY)):
            raise Wave3HSealError(f"{name} contains pre-1926 day < {MODE_A_MIN_EPOCH_DAY}")
        if reserve_sealed and bool(
            np.any((od >= RESERVE_START_EPOCH_DAY) & (od <= RESERVE_END_EPOCH_DAY))
        ):
            raise Wave3HSealError(f"{name} contains sealed Reserve 2006-2009 day")
        if bool(np.any(od >= MODE_B_MIN_EPOCH_DAY)):
            raise Wave3HSealError(f"{name} contains sealed Mode-B day >= {MODE_B_MIN_EPOCH_DAY}")
        if bool(np.any(od > MODE_A_MAX_EPOCH_DAY)):
            raise Wave3HSealError(f"{name} contains sealed EVAL day > {MODE_A_MAX_EPOCH_DAY}")
        if max_allowed_day is not None and bool(np.any(od > max_allowed_day)):
            raise Wave3HSealError(f"{name} max {int(od.max())} exceeds cutoff {max_allowed_day}")
        if min_required_day is not None and bool(np.any(od < min_required_day)):
            raise Wave3HSealError(
                f"{name} min {int(od.min())} precedes minimum day {min_required_day}"
            )

    md_out: np.ndarray | None = None
    if mat_days is not None:
        if isinstance(mat_days, (int, np.integer)) and not isinstance(mat_days, (bool, np.bool_)):
            md = np.full_like(od, int(mat_days), dtype=np.int64)
        else:
            md = validate_strict_int_numpy(mat_days, f"{name}_mat_days").astype(
                np.int64, copy=False
            )
        if md.shape != od.shape:
            raise Wave3HContractError(f"mat_days shape {md.shape} != {name} shape {od.shape}")
        if md.size > 0:
            if bool(np.any(md < MODE_A_MIN_EPOCH_DAY)):
                raise Wave3HSealError(f"{name}_mat_days contains pre-1926 day")
            if reserve_sealed and bool(
                np.any((md >= RESERVE_START_EPOCH_DAY) & (md <= RESERVE_END_EPOCH_DAY))
            ):
                raise Wave3HSealError(f"{name}_mat_days contains sealed Reserve 2006-2009 day")
            if bool(np.any(md >= MODE_B_MIN_EPOCH_DAY)):
                raise Wave3HSealError(f"{name}_mat_days contains sealed Mode-B day")
            if bool(np.any(md > MODE_A_MAX_EPOCH_DAY)):
                raise Wave3HSealError(f"{name}_mat_days contains sealed EVAL day")
            if bool(np.any(md < od)):
                raise Wave3HSealError(
                    f"{name}_mat_days contains mat_day < origin_day (causal violation)"
                )
            if reserve_sealed and bool(
                np.any((od < RESERVE_START_EPOCH_DAY) & (md > RESERVE_END_EPOCH_DAY))
            ):
                raise Wave3HSealError(
                    f"{name} contains Reserve-spanning pair (origin < 13149 & mat > 14609)"
                )
            if max_allowed_day is not None and bool(np.any(md > max_allowed_day)):
                raise Wave3HSealError(
                    f"{name}_mat_days max {int(md.max())} exceeds cutoff {max_allowed_day}"
                )
        md_out = md
    return od, md_out


def _crosses_gap_or_reserve(
    prev_day: int | None,
    cur_day: int,
    gap_reset_days: int,
    *,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> bool:
    pm = _validate_protocol_mode_3h(protocol_mode)
    if prev_day is None:
        return False
    if cur_day < prev_day:
        raise Wave3HSealError(
            f"Non-monotonic chronological stream: cur_day={cur_day} < prev_day={prev_day}"
        )
    if (cur_day - prev_day) > gap_reset_days:
        return True
    return (
        pm == PROTOCOL_MODE_RESERVE_SEALED
        and prev_day < RESERVE_START_EPOCH_DAY
        and cur_day > RESERVE_END_EPOCH_DAY
    )


# ---------------------------------------------------------------------------
# Component 1: Supervised Specialization — EWC/Fisher + WiSE-FT
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EWCWiSEFTConfig3H:
    enabled: bool = True
    ewc_lambda: float = 10.0
    alpha_grid: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    min_rel_cal_improvement: float = 1e-4
    train_cutoff_day: int = 17149
    cal_cutoff_day: int = 17531
    sync_schedule_free_keys: tuple[str, ...] = SCHEDULE_FREE_PRIMAL_KEYS
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _validate_strict_bool(self.enabled, "enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        _validate_finite_float(self.ewc_lambda, "ewc_lambda", min_val=0.0)
        _validate_finite_float(self.min_rel_cal_improvement, "min_rel_cal_improvement", min_val=0.0)
        _check_single_mode_a_day(
            _validate_int_scalar(self.train_cutoff_day, "train_cutoff_day"),
            "train_cutoff_day",
            protocol_mode=pm,
        )
        _check_single_mode_a_day(
            _validate_int_scalar(self.cal_cutoff_day, "cal_cutoff_day"),
            "cal_cutoff_day",
            protocol_mode=pm,
        )
        if self.cal_cutoff_day <= self.train_cutoff_day:
            raise Wave3HSealError("cal_cutoff_day must be strictly > train_cutoff_day")
        if len(self.alpha_grid) == 0:
            raise Wave3HContractError("alpha_grid must be non-empty")
        for a in self.alpha_grid:
            _validate_finite_float(a, "alpha_grid_item", min_val=0.0, max_val=1.0)
        if 0.0 not in self.alpha_grid:
            raise Wave3HContractError("alpha_grid must include 0.0 (generalist OOD safety valve)")


def compute_diagonal_empirical_fisher_fp64(
    model: nn.Module,
    batch_iter: Iterable[tuple[Tensor, Tensor, Tensor | None]],
    loss_fn: Callable[[Tensor, Tensor, Tensor | None], Tensor],
    *,
    train_origin_days: np.ndarray | None = None,
    train_mat_days: np.ndarray | None = None,
    train_cutoff_day: int = 17149,
    normalize_mean_unit: bool = True,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> dict[str, Tensor]:
    """
    Computes exact FP64 diagonal Empirical Fisher F_i = E[(d L / d theta_i)^2] strictly
    on Mode-A TRAIN batches (mat_day <= train_cutoff_day), leaving model gradients cleared.
    """
    pm = _validate_protocol_mode_3h(protocol_mode)
    _check_single_mode_a_day(
        _validate_int_scalar(train_cutoff_day, "train_cutoff_day"),
        "train_cutoff_day",
        protocol_mode=pm,
    )
    _validate_strict_bool(normalize_mean_unit, "normalize_mean_unit")
    if train_origin_days is not None:
        validate_mode_a_epoch_days(
            train_origin_days,
            mat_days=train_mat_days,
            max_allowed_day=train_cutoff_day,
            name="fisher_train_days",
            protocol_mode=pm,
        )

    was_training = model.training
    model.eval()
    fisher: dict[str, Tensor] = {}
    for name, p in model.named_parameters():
        validate_strict_fp_torch(p, f"param[{name}]", require_finite=True)
        if p.requires_grad:
            fisher[name] = torch.zeros_like(p.detach(), dtype=torch.float64)

    n_batches = 0
    try:
        for xb, yb, wb in batch_iter:
            validate_strict_fp_torch(xb, "fisher_x", require_finite=True)
            validate_strict_fp_torch(yb, "fisher_y", require_finite=True)
            if wb is not None:
                validate_strict_fp_torch(wb, "fisher_w", require_finite=True)
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=xb.device.type, enabled=False):
                pred = model(xb)
                validate_strict_fp_torch(pred, "fisher_pred", require_finite=True)
                loss = loss_fn(pred, yb, wb)
            if (
                not isinstance(loss, Tensor)
                or loss.ndim != 0
                or not bool(torch.isfinite(loss).item())
            ):
                raise Wave3HContractError("Fisher loss must be finite scalar Tensor")
            loss.backward()
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in fisher and p.grad is not None:
                        g = p.grad.detach().to(torch.float64)
                        if not bool(torch.isfinite(g).all().item()):
                            raise Wave3HContractError(f"Non-finite gradient in Fisher param {name}")
                        fisher[name].add_(g * g)
            n_batches += 1
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    if n_batches == 0:
        raise Wave3HContractError("batch_iter produced 0 batches for Fisher computation")

    for v in fisher.values():
        v.div_(float(n_batches))

    if normalize_mean_unit:
        total_sum = sum(float(v.sum().item()) for v in fisher.values())
        total_cnt = sum(int(v.numel()) for v in fisher.values())
        mean_f = total_sum / max(1, total_cnt)
        if mean_f > 1e-18:
            inv_s = 1.0 / mean_f
            for v in fisher.values():
                v.mul_(inv_s)

    return fisher


class EWCWiSEFTSpecializer3H:
    """
    Supervised Specialization engine combining diagonal Empirical Fisher EWC penalty,
    strictly CAL-only WiSE-FT alpha* selection (with automatic alpha*=0.0 OOD circuit breaker),
    and 2-phase atomic weight interpolation with Schedule-Free primal sync.
    """

    def __init__(self, cfg: EWCWiSEFTConfig3H | None = None) -> None:
        self.cfg = cfg if cfg is not None else EWCWiSEFTConfig3H()
        self.last_selected_alpha: float | None = None
        self.last_cal_curve: dict[str, float] = {}

    def compute_ewc_penalty(
        self,
        model: nn.Module,
        anchor_state: Mapping[str, Tensor],
        fisher_diag: Mapping[str, Tensor],
        *,
        exclude_name_tokens: tuple[str, ...] = ("head", "readout", "w_skip", "norm", "bias"),
        strict_sync_check: bool | None = None,
    ) -> Tensor:
        """
        Computes EWC quadratic penalty (lambda / 2) * sum_i F_i * (theta_i - theta_{0,i})^2
        in FP64 with 0 hot-path host syncs when enabled=True (validating dtypes/shapes always,
        and full finite/non-negative checks when enabled=False or strict_sync_check=True).
        """
        check_vals = (not self.cfg.enabled) if strict_sync_check is None else strict_sync_check
        if type(check_vals) is not bool:
            raise Wave3HContractError("strict_sync_check must be bool or None")
        ref_param: Tensor | None = None
        validated_pairs: list[tuple[Tensor, Tensor, Tensor]] = []
        for name, p in model.named_parameters():
            validate_strict_fp_torch(p, f"model.param[{name}]", require_finite=check_vals)
            if ref_param is None:
                ref_param = p
            if not p.requires_grad:
                continue
            lname = name.lower()
            if any(tok in lname for tok in exclude_name_tokens):
                continue
            if name not in anchor_state or name not in fisher_diag:
                raise Wave3HContractError(f"Missing anchor or Fisher entry for parameter {name!r}")
            a_t = validate_strict_fp_torch(
                anchor_state[name], f"anchor[{name}]", require_finite=check_vals
            )
            f_t = validate_strict_fp_torch(
                fisher_diag[name], f"fisher[{name}]", require_finite=check_vals
            )
            if a_t.shape != p.shape or f_t.shape != p.shape:
                raise Wave3HContractError(
                    f"Shape mismatch on {name}: p={p.shape}, a={a_t.shape}, f={f_t.shape}"
                )
            if check_vals and bool((f_t < 0.0).any().item()):
                raise Wave3HContractError(f"Fisher diagonal for {name} must be non-negative")
            validated_pairs.append((p, a_t, f_t))

        dev = ref_param.device if ref_param is not None else torch.device("cpu")
        if not self.cfg.enabled or self.cfg.ewc_lambda == 0.0 or not validated_pairs:
            return torch.zeros((), device=dev, dtype=torch.float64)

        total = torch.zeros((), device=dev, dtype=torch.float64)
        for p, a_t, f_t in validated_pairs:
            diff = p.to(torch.float64) - a_t.to(device=p.device, dtype=torch.float64)
            total = total + torch.mean(f_t.to(device=p.device, dtype=torch.float64) * diff * diff)
        return 0.5 * float(self.cfg.ewc_lambda) * total

    def apply_wise_ft_interpolation_atomic_(
        self,
        model: nn.Module,
        generalist_state: Mapping[str, Tensor],
        specialist_state: Mapping[str, Tensor],
        alpha: float,
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> dict[str, Any]:
        """
        2-Phase atomic WiSE-FT interpolation theta_new = (1 - alpha) * theta_0 + alpha * theta_1.
        Phase 1 validates 100% of parameter shapes/dtypes/finiteness BEFORE any write.
        Phase 2 copies interpolated weights and syncs Schedule-Free primal keys
        ("z", "x", "x_polyak", "y_train_backup").
        When enabled=False, performs Phase 1 validation and mutates ZERO weights/optimizer slots.
        """
        a = _validate_finite_float(alpha, "alpha", min_val=0.0, max_val=1.0)
        staged: list[tuple[str, nn.Parameter, Tensor]] = []
        for name, p in model.named_parameters():
            validate_strict_fp_torch(p, f"model.param[{name}]", require_finite=True)
            if name not in generalist_state or name not in specialist_state:
                raise Wave3HContractError(
                    f"Missing generalist/specialist state for parameter {name!r}"
                )
            g_t = validate_strict_fp_torch(
                generalist_state[name], f"gen[{name}]", require_finite=True
            )
            s_t = validate_strict_fp_torch(
                specialist_state[name], f"spec[{name}]", require_finite=True
            )
            if g_t.shape != p.shape or s_t.shape != p.shape:
                raise Wave3HContractError(
                    f"Shape mismatch on {name}: p={p.shape}, g={g_t.shape}, s={s_t.shape}"
                )
            interp = (
                (1.0 - a) * g_t.to(device=p.device, dtype=torch.float64)
                + a * s_t.to(device=p.device, dtype=torch.float64)
            ).to(dtype=p.dtype)
            if not bool(torch.isfinite(interp).all().item()):
                raise Wave3HContractError(f"Non-finite interpolated weight for {name}")
            staged.append((name, p, interp))

        if optimizer is not None:
            for _, p, _ in staged:
                st = optimizer.state.get(p)
                if isinstance(st, dict):
                    for key in self.cfg.sync_schedule_free_keys:
                        if key in st and isinstance(st[key], Tensor):
                            validate_strict_fp_torch(
                                st[key], f"opt.state[{key}]", require_finite=True
                            )
                            if st[key].shape != p.shape:
                                raise Wave3HContractError(
                                    f"Optimizer state {key} shape mismatch: "
                                    f"{st[key].shape} != {p.shape}"
                                )

        if not self.cfg.enabled:
            return {"applied": False, "alpha": 0.0, "n_params_updated": 0, "n_sf_slots_synced": 0}

        n_sf = 0
        with torch.no_grad():
            for _, p, interp in staged:
                p.copy_(interp)
                if optimizer is not None:
                    st = optimizer.state.get(p)
                    if isinstance(st, dict):
                        for key in self.cfg.sync_schedule_free_keys:
                            if key in st and isinstance(st[key], Tensor):
                                st[key].copy_(interp.to(device=st[key].device, dtype=st[key].dtype))
                                n_sf += 1

        return {
            "applied": True,
            "alpha": a,
            "n_params_updated": len(staged),
            "n_sf_slots_synced": n_sf,
        }

    def select_wise_ft_alpha_causal(
        self,
        model: nn.Module,
        generalist_state: Mapping[str, Tensor],
        specialist_state: Mapping[str, Tensor],
        X_cal: Tensor,
        y_cal: Tensor,
        cal_origin_days: np.ndarray,
        cal_mat_days: np.ndarray,
        *,
        sig_cal: Tensor | None = None,
        eval_min_day: int | None = None,
    ) -> tuple[float, dict[str, float]]:
        """
        Strictly CAL-only WiSE-FT alpha* selection with automatic alpha*=0.0 OOD safety valve.
        Restores original model weights cleanly before returning (caller applies alpha*).
        """
        validate_strict_fp_torch(X_cal, "X_cal", ndim=2, require_finite=True)
        validate_strict_fp_torch(y_cal, "y_cal", ndim=1, require_finite=True)
        if X_cal.shape[0] != y_cal.shape[0] or X_cal.shape[0] == 0:
            raise Wave3HContractError("X_cal and y_cal must be non-empty with equal rows")
        if sig_cal is not None:
            validate_strict_fp_torch(sig_cal, "sig_cal", ndim=1, require_finite=True)
            if sig_cal.shape != y_cal.shape or bool((sig_cal <= 0.0).any().item()):
                raise Wave3HContractError("sig_cal must be strictly positive and match y_cal shape")

        od, md = validate_mode_a_epoch_days(
            cal_origin_days,
            mat_days=cal_mat_days,
            max_allowed_day=self.cfg.cal_cutoff_day,
            min_required_day=self.cfg.train_cutoff_day + 1,
            name="wise_cal_days",
            protocol_mode=self.cfg.protocol_mode,
        )
        if od.shape[0] != X_cal.shape[0]:
            raise Wave3HContractError("cal_origin_days length mismatch with X_cal")
        if eval_min_day is not None:
            e_day = _validate_int_scalar(eval_min_day, "eval_min_day")
            _check_single_mode_a_day(e_day, "eval_min_day", protocol_mode=self.cfg.protocol_mode)
            if md is not None and int(md.max()) >= e_day:
                raise Wave3HSealError(f"CAL mat_day {int(md.max())} >= eval_min_day {e_day}")

        # Validate state dicts upfront (even when enabled=False)
        for name, p in model.named_parameters():
            validate_strict_fp_torch(p, f"model.param[{name}]", require_finite=True)
            if name not in generalist_state or name not in specialist_state:
                raise Wave3HContractError(f"Missing generalist/specialist key {name!r}")
            g_t = validate_strict_fp_torch(
                generalist_state[name], f"gen[{name}]", require_finite=True
            )
            s_t = validate_strict_fp_torch(
                specialist_state[name], f"spec[{name}]", require_finite=True
            )
            if g_t.shape != p.shape or s_t.shape != p.shape:
                raise Wave3HContractError(f"Parameter shape mismatch on {name}")

        if not self.cfg.enabled:
            return 0.0, {"0.0": 0.0}

        orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        was_training = model.training
        model.eval()

        y64 = y_cal.detach().to(torch.float64)
        if sig_cal is not None:
            w64 = 1.0 / torch.clamp(sig_cal.detach().to(torch.float64), min=1e-4).square()
            w64 = w64 / torch.mean(w64)
        else:
            w64 = torch.ones_like(y64)

        curve_by_val: dict[float, float] = {}
        curve: dict[str, float] = {}
        try:
            with torch.no_grad(), torch.amp.autocast(device_type=X_cal.device.type, enabled=False):
                for a in self.cfg.alpha_grid:
                    self.apply_wise_ft_interpolation_atomic_(
                        model, generalist_state, specialist_state, a
                    )
                    raw_pred = model(X_cal)
                    validate_strict_fp_torch(raw_pred, "wise_cal_pred", require_finite=True)
                    pred = raw_pred.reshape(-1).to(torch.float64)
                    if pred.shape != y64.shape:
                        raise Wave3HContractError(
                            f"wise_cal_pred shape {tuple(pred.shape)} != "
                            f"y_cal shape {tuple(y64.shape)}"
                        )
                    mse_w = float(torch.mean(w64 * (y64 - pred).square()).item())
                    curve_by_val[float(a)] = mse_w
                    curve[f"{a:.6g}"] = mse_w
        finally:
            model.load_state_dict(orig_state)
            model.train(was_training)

        loss_gen = curve_by_val[0.0]
        best_a = 0.0
        best_loss = loss_gen
        for a in self.cfg.alpha_grid:
            af = float(a)
            if af == 0.0:
                continue
            la = curve_by_val[af]
            rel_gain = (loss_gen - la) / max(loss_gen, 1e-18)
            if la < best_loss and rel_gain >= self.cfg.min_rel_cal_improvement:
                best_loss = la
                best_a = af

        self.last_selected_alpha = best_a
        self.last_cal_curve = dict(curve)
        return best_a, curve


# ---------------------------------------------------------------------------
# Component 2: Strictly Causal EWC-Anchored Residual TTT (mat_day < cur_day)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalEWCResidualTTTConfig3H:
    enabled: bool = True
    mode: str = "ewc_residual"  # "ewc_residual" | "rls"
    forgetting_gamma: float = 0.985
    ewc_lambda: float = 100.0
    fisher_scale_n: float = 250.0
    ridge_eps: float = 1e-4
    enable_adacov: bool = False
    adacov_ema_alpha: float = 0.05
    gap_reset_days: int = 30
    train_cutoff_day: int = 17149
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    use_huber_irls: bool = True
    huber_delta: float = 3.0
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _validate_strict_bool(self.enabled, "enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        if self.mode not in ("ewc_residual", "rls"):
            raise Wave3HContractError(f"mode must be 'ewc_residual' or 'rls', got {self.mode!r}")
        _validate_finite_float(self.forgetting_gamma, "forgetting_gamma", min_val=0.5, max_val=1.0)
        _validate_finite_float(self.ewc_lambda, "ewc_lambda", min_val=0.0)
        _validate_finite_float(self.fisher_scale_n, "fisher_scale_n", min_val=1.0)
        _validate_finite_float(self.ridge_eps, "ridge_eps", min_val=0.0, strict_min=True)
        _validate_strict_bool(self.enable_adacov, "enable_adacov")
        _validate_strict_bool(self.use_huber_irls, "use_huber_irls")
        _validate_finite_float(self.huber_delta, "huber_delta", min_val=0.0, strict_min=True)
        _validate_finite_float(
            self.adacov_ema_alpha, "adacov_ema_alpha", min_val=0.0, max_val=1.0, strict_min=True
        )
        _validate_int_scalar(self.gap_reset_days, "gap_reset_days", min_val=1)
        _check_single_mode_a_day(
            _validate_int_scalar(self.train_cutoff_day, "train_cutoff_day"),
            "train_cutoff_day",
            protocol_mode=pm,
        )
        if not self.active_fm8_codes or any(c not in FM8_LEGAL_SET for c in self.active_fm8_codes):
            raise Wave3HContractError(f"Invalid active_fm8_codes: {self.active_fm8_codes}")


@dataclass
class _TTTPartitionState:
    A_res: np.ndarray
    b_res: np.ndarray
    delta: np.ndarray
    run_var: np.ndarray
    last_day: int | None = None
    n_matured_consumed: int = 0
    pending: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = field(
        default_factory=dict
    )


class CausalEWCResidualTTT3H:
    """
    Strictly causal mat_day < cur_day Test-Time Training residual adapter per FM-8 partition.
    Solves exact closed-form FP64 Fisher-anchored residual updates back to frozen generalist
    predictions y0_hat:
        delta_t = (A_res + lam * F_gen + eps*I)^(-1) b_res,   y_hat = y0_hat + X_aug @ delta_t.
    Features unconditional Reserve-bridge reset, FM-8 0-ULP isolation, and atomic rollback on error.
    """

    def __init__(self, cfg: CausalEWCResidualTTTConfig3H | None = None) -> None:
        self.cfg = cfg if cfg is not None else CausalEWCResidualTTTConfig3H()
        self._fitted: bool = False
        self._dim: int = 0
        self._fisher_diag_by_fm8: dict[int, np.ndarray] = {}
        self._tr_feat_std_by_fm8: dict[int, np.ndarray] = {}
        self._s_ref_by_fm8: dict[int, float] = {}
        self._state_by_fm8: dict[int, _TTTPartitionState] = {}

    def _new_part_state(self, code: int) -> _TTTPartitionState:
        d_aug = self._dim + 1
        return _TTTPartitionState(
            A_res=np.zeros((d_aug, d_aug), dtype=np.float64),
            b_res=np.zeros(d_aug, dtype=np.float64),
            delta=np.zeros(d_aug, dtype=np.float64),
            run_var=(self._tr_feat_std_by_fm8[code] ** 2).copy(),
            last_day=None,
            n_matured_consumed=0,
            pending={},
        )

    def fit_generalist_anchor(
        self,
        X_train: np.ndarray,
        sig_train: np.ndarray,
        train_origin_days: np.ndarray,
        train_mat_days: np.ndarray,
        *,
        fm8_partition_ids: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Fits diagonal TRAIN Fisher curvature and scales per FM-8 strictly <= train_cutoff_day."""
        X = validate_strict_fp_numpy(X_train, "X_train", ndim=2, require_finite=False)
        sig = validate_strict_fp_numpy(sig_train, "sig_train", ndim=1, require_finite=False)
        n, d = X.shape
        if sig.shape[0] != n or n == 0 or d == 0:
            raise Wave3HContractError("X_train and sig_train must be non-empty with matching rows")

        od, _ = validate_mode_a_epoch_days(
            train_origin_days,
            mat_days=train_mat_days,
            max_allowed_day=self.cfg.train_cutoff_day,
            name="ttt_train_days",
            protocol_mode=self.cfg.protocol_mode,
        )
        if od.shape[0] != n:
            raise Wave3HContractError("train_origin_days length mismatch with X_train")
        pids = validate_fm8_numpy(fm8_partition_ids, n, active_codes=self.cfg.active_fm8_codes)
        vm = (
            np.ones(n, dtype=np.bool_)
            if valid_mask is None
            else validate_strict_bool_mask_numpy(valid_mask, "valid_mask", expected_shape=(n,))
        )

        if not self.cfg.enabled:
            return {"fitted": False, "n_partitions": 0}

        d_aug = d + 1
        self._dim = d
        self._fisher_diag_by_fm8.clear()
        self._tr_feat_std_by_fm8.clear()
        self._s_ref_by_fm8.clear()
        self._state_by_fm8.clear()

        for code in self.cfg.active_fm8_codes:
            m = (
                vm
                & (pids == code)
                & np.all(np.isfinite(X), axis=1)
                & np.isfinite(sig)
                & (sig > 0.0)
            )
            if not bool(m.any()):
                self._fisher_diag_by_fm8[code] = np.ones(d_aug, dtype=np.float64)
                self._tr_feat_std_by_fm8[code] = np.ones(d, dtype=np.float64)
                self._s_ref_by_fm8[code] = 0.02
            else:
                Xc = X[m].astype(np.float64)
                sc = np.maximum(sig[m].astype(np.float64), 1e-30)
                s_ref = float(np.median(sc))
                wc = np.clip(s_ref / sc, 0.25, 4.0) ** 2
                Xaug = np.hstack([Xc, np.ones((Xc.shape[0], 1), dtype=np.float64)])
                f_diag = np.sum((Xaug * Xaug) * wc[:, None], axis=0) / max(1, Xc.shape[0])
                f_diag[-1] = max(f_diag[-1] * 0.25, 1e-4)
                self._fisher_diag_by_fm8[code] = np.maximum(f_diag, 1e-4)
                self._tr_feat_std_by_fm8[code] = np.maximum(np.std(Xc, axis=0), 1e-4)
                self._s_ref_by_fm8[code] = s_ref
            self._state_by_fm8[code] = self._new_part_state(code)

        self._fitted = True
        return {"fitted": True, "dim": d, "n_partitions": len(self.cfg.active_fm8_codes)}

    def reset_partition(self, fm8_code: int | None = None) -> None:
        if not self._fitted:
            return
        if fm8_code is None:
            for c in self.cfg.active_fm8_codes:
                self._state_by_fm8[c] = self._new_part_state(c)
        elif fm8_code in self._state_by_fm8:
            self._state_by_fm8[fm8_code] = self._new_part_state(fm8_code)

    def predict_and_enqueue_session(
        self,
        cur_day: int,
        X_day: np.ndarray,
        base_pred_day: np.ndarray,
        sig_day: np.ndarray,
        *,
        y_day_for_future_maturation: np.ndarray | None = None,
        mat_day: int | None = None,
        fm8_partition_ids: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        1. Validates ALL inputs/seals BEFORE enabled=False and BEFORE masking.
        2. Consumes strictly matured pending records (pending_mat_day < cur_day) per FM-8 partition.
        3. Emits adapted prediction base_pred_day + X_aug @ delta_t
           (0-ULP passthrough on OFF / masked / -1).
        4. Enqueues (X_aug, y - base_pred, w) into pending[mat_day]
           ONLY for future sessions (> mat_day).
        Atomic transactional rollback: any validation error leaves state 100% unchanged!
        """
        pm = self.cfg.protocol_mode
        c_day = _validate_int_scalar(cur_day, "cur_day")
        _check_single_mode_a_day(c_day, "cur_day", protocol_mode=pm)
        X = validate_strict_fp_numpy(X_day, "X_day", ndim=2, require_finite=False)
        bp = validate_strict_fp_numpy(base_pred_day, "base_pred_day", ndim=1, require_finite=False)
        sig = validate_strict_fp_numpy(sig_day, "sig_day", ndim=1, require_finite=False)
        n, d = X.shape
        if bp.shape[0] != n or sig.shape[0] != n:
            raise Wave3HContractError("X_day, base_pred_day, and sig_day row count mismatch")
        if y_day_for_future_maturation is not None:
            y_arr = validate_strict_fp_numpy(
                y_day_for_future_maturation,
                "y_day_for_future_maturation",
                ndim=1,
                require_finite=False,
            )
            if y_arr.shape[0] != n:
                raise Wave3HContractError("y_day_for_future_maturation length mismatch")
            if mat_day is None:
                raise Wave3HContractError(
                    "mat_day is required when y_day_for_future_maturation is provided"
                )
            m_day = _validate_int_scalar(mat_day, "mat_day")
            validate_mode_a_epoch_days(
                c_day, mat_days=m_day, name="ttt_session_day", protocol_mode=pm
            )
        elif mat_day is not None:
            m_day = _validate_int_scalar(mat_day, "mat_day")
            validate_mode_a_epoch_days(
                c_day, mat_days=m_day, name="ttt_session_day", protocol_mode=pm
            )
            y_arr = None
        else:
            m_day = None
            y_arr = None

        pids = validate_fm8_numpy(fm8_partition_ids, n, active_codes=self.cfg.active_fm8_codes)
        vm = (
            np.ones(n, dtype=np.bool_)
            if valid_mask is None
            else validate_strict_bool_mask_numpy(valid_mask, "valid_mask", expected_shape=(n,))
        )

        if not self.cfg.enabled:
            return bp.copy()

        if not self._fitted or d != self._dim:
            raise Wave3HContractError(
                f"TTT must be fitted on dim={d} before predict_and_enqueue_session "
                f"(fitted={self._fitted}, dim={self._dim})"
            )

        # Snapshot for atomic rollback if non-monotonic day or solver failure occurs mid-batch
        backup = copy.deepcopy(self._state_by_fm8)
        out = bp.copy()
        try:
            active_present = sorted(
                {int(c) for c in np.unique(pids) if int(c) in self._state_by_fm8}
            )
            for code in active_present:
                st = self._state_by_fm8[code]
                if _crosses_gap_or_reserve(
                    st.last_day, c_day, self.cfg.gap_reset_days, protocol_mode=pm
                ):
                    st = self._new_part_state(code)
                    self._state_by_fm8[code] = st

                # Step 1: Consume strictly matured pending records (md < c_day!)
                matured_keys = sorted(k for k in st.pending if k < c_day)
                updated = False
                for md in matured_keys:
                    for Xm, resm, wm, sigm in st.pending.pop(md):
                        if self.cfg.use_huber_irls:
                            u_std = (resm - Xm @ st.delta) / np.maximum(sigm, 1e-30)
                            huber_w = np.minimum(
                                1.0, self.cfg.huber_delta / np.maximum(np.abs(u_std), 1e-12)
                            )
                            wm_eff = wm * huber_w
                        else:
                            wm_eff = wm
                        st.A_res = (
                            self.cfg.forgetting_gamma * st.A_res + (Xm * wm_eff[:, None]).T @ Xm
                        )
                        st.b_res = (
                            self.cfg.forgetting_gamma * st.b_res + (Xm * wm_eff[:, None]).T @ resm
                        )
                        st.n_matured_consumed += int(Xm.shape[0])
                        updated = True

                if updated:
                    d_aug = self._dim + 1
                    if self.cfg.mode == "ewc_residual":
                        reg_mat = np.diag(
                            self.cfg.ewc_lambda
                            * self._fisher_diag_by_fm8[code]
                            * self.cfg.fisher_scale_n
                            + self.cfg.ridge_eps
                        )
                    else:
                        reg_mat = np.eye(d_aug, dtype=np.float64) * max(self.cfg.ridge_eps, 1.0)
                        reg_mat[-1, -1] = self.cfg.ridge_eps
                    st.delta = _solve_spd_cholesky_fp64(st.A_res + reg_mat, st.b_res)

                # Step 2: Predict on valid active rows of this partition ONLY (0-ULP elsewhere!)
                m = (
                    vm
                    & (pids == code)
                    & np.all(np.isfinite(X), axis=1)
                    & np.isfinite(bp)
                    & np.isfinite(sig)
                    & (sig > 0.0)
                )
                if bool(m.any()):
                    Xc = X[m].astype(np.float64)
                    if self.cfg.enable_adacov:
                        dv = np.var(Xc, axis=0)
                        st.run_var = (
                            1.0 - self.cfg.adacov_ema_alpha
                        ) * st.run_var + self.cfg.adacov_ema_alpha * np.where(
                            np.isfinite(dv) & (dv > 1e-8), dv, st.run_var
                        )
                        ratio = np.clip(
                            self._tr_feat_std_by_fm8[code] / np.sqrt(np.maximum(st.run_var, 1e-6)),
                            0.5,
                            2.0,
                        )
                        Xc = Xc * ratio[None, :]
                    Xaug = np.hstack([Xc, np.ones((Xc.shape[0], 1), dtype=np.float64)])
                    corr = Xaug @ st.delta
                    # Preserve bit-exact -0.0 signbit on valid rows when delta/corr == 0.0!
                    out[m] = np.where(
                        corr == 0.0, bp[m], (bp[m].astype(np.float64) + corr).astype(out.dtype)
                    )

                    # Step 3: Enqueue matured-in-future supervision strictly into pending[m_day]
                    if y_arr is not None and m_day is not None:
                        m_y = m & np.isfinite(y_arr)
                        if bool(m_y.any()):
                            Xy = X[m_y].astype(np.float64)
                            if self.cfg.enable_adacov:
                                ratio = np.clip(
                                    self._tr_feat_std_by_fm8[code]
                                    / np.sqrt(np.maximum(st.run_var, 1e-6)),
                                    0.5,
                                    2.0,
                                )
                                Xy = Xy * ratio[None, :]
                            Xaug_y = np.hstack([Xy, np.ones((Xy.shape[0], 1), dtype=np.float64)])
                            res_y = y_arr[m_y].astype(np.float64) - bp[m_y].astype(np.float64)
                            sc_y = np.maximum(sig[m_y].astype(np.float64), 1e-30)
                            w_y = np.clip(self._s_ref_by_fm8[code] / sc_y, 0.25, 4.0) ** 2
                            st.pending.setdefault(m_day, []).append((Xaug_y, res_y, w_y, sc_y))
                st.last_day = c_day
        except Exception:
            self._state_by_fm8 = backup
            raise

        return out

    def get_partition_diagnostics(self, fm8_code: int) -> dict[str, Any]:
        if fm8_code not in self._state_by_fm8:
            raise Wave3HContractError(f"Unknown partition {fm8_code}")
        st = self._state_by_fm8[fm8_code]
        return {
            "last_day": st.last_day,
            "n_matured_consumed": st.n_matured_consumed,
            "n_pending_mat_days": len(st.pending),
            "delta_l2_norm": float(np.linalg.norm(st.delta)),
        }


# ---------------------------------------------------------------------------
# Component 3: Online Conformal Risk Control (CRC) + Multi-Gamma DtACI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OnlineCRCConfig3H:
    enabled: bool = True
    alpha_miscov: float = 0.10
    target_downside_risk: float = 0.05
    shortfall_cap_mult: float = 3.0
    dtaci_gammas: tuple[float, ...] = (0.002, 0.008, 0.025, 0.075)
    dtaci_eta: float = 0.25
    dtaci_fixed_share: float = 0.01
    crc_step_size: float = 0.80
    max_score_buffer: int = 25000
    gap_reset_days: int = 30
    cal_cutoff_day: int = 17531
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _validate_strict_bool(self.enabled, "enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        _validate_finite_float(
            self.alpha_miscov, "alpha_miscov", min_val=0.0, max_val=0.5, strict_min=True
        )
        _validate_finite_float(
            self.target_downside_risk,
            "target_downside_risk",
            min_val=0.0,
            max_val=0.5,
            strict_min=True,
        )
        _validate_finite_float(self.shortfall_cap_mult, "shortfall_cap_mult", min_val=0.5)
        if not self.dtaci_gammas:
            raise Wave3HContractError("dtaci_gammas must be non-empty")
        for g in self.dtaci_gammas:
            _validate_finite_float(g, "dtaci_gamma", min_val=0.0, max_val=0.5, strict_min=True)
        _validate_finite_float(self.dtaci_eta, "dtaci_eta", min_val=0.0, strict_min=True)
        _validate_finite_float(
            self.dtaci_fixed_share, "dtaci_fixed_share", min_val=0.0, max_val=0.5
        )
        _validate_finite_float(self.crc_step_size, "crc_step_size", min_val=0.0)
        _validate_int_scalar(self.max_score_buffer, "max_score_buffer", min_val=64)
        _validate_int_scalar(self.gap_reset_days, "gap_reset_days", min_val=1)
        _check_single_mode_a_day(
            _validate_int_scalar(self.cal_cutoff_day, "cal_cutoff_day"),
            "cal_cutoff_day",
            protocol_mode=pm,
        )
        if not self.active_fm8_codes or any(c not in FM8_LEGAL_SET for c in self.active_fm8_codes):
            raise Wave3HContractError("Invalid active_fm8_codes")


@dataclass
class _CRCPartitionState:
    recent_scores: np.ndarray
    a_experts: np.ndarray
    w_experts: np.ndarray
    lam_crc: float
    last_day: int | None = None
    pending: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = field(
        default_factory=dict
    )
    # pending[mat_day] stores (q_vec_used, norm_abs_res, norm_downside)


class OnlineCRCDownsideRiskController3H:
    """
    Strictly causal mat_day < cur_day Dual Conformal Controller:
      1. Multi-gamma DtACI (Gibbs & Candes JMLR 2024) emitting INV-85-R2 scale-equivariant
         intervals [mu - q_t * sigma, mu + q_t * sigma].
      2. Conformal Risk Control (Angelopoulos et al. ICLR 2024) + Online CRC controlling
         bounded monotone normalized downside tail shortfall <= target_downside_risk.
    Exact 0-ULP FM-8 isolation, unconditional Reserve-bridge reset, and atomic rollback.
    """

    def __init__(self, cfg: OnlineCRCConfig3H | None = None) -> None:
        self.cfg = cfg if cfg is not None else OnlineCRCConfig3H()
        self._fitted: bool = False
        self._cal_init_scores: dict[int, np.ndarray] = {}
        self._cal_init_lam: dict[int, float] = {}
        self._state_by_fm8: dict[int, _CRCPartitionState] = {}

    def _new_part_state(self, code: int) -> _CRCPartitionState:
        k = len(self.cfg.dtaci_gammas)
        return _CRCPartitionState(
            recent_scores=self._cal_init_scores[code].copy(),
            a_experts=np.full(k, self.cfg.alpha_miscov, dtype=np.float64),
            w_experts=np.full(k, 1.0 / k, dtype=np.float64),
            lam_crc=self._cal_init_lam[code],
            last_day=None,
            pending={},
        )

    def fit_calibration(
        self,
        y_cal: np.ndarray,
        mu_cal: np.ndarray,
        sig_cal: np.ndarray,
        cal_origin_days: np.ndarray,
        cal_mat_days: np.ndarray,
        *,
        fm8_partition_ids: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        y = validate_strict_fp_numpy(y_cal, "y_cal", ndim=1, require_finite=False)
        mu = validate_strict_fp_numpy(mu_cal, "mu_cal", ndim=1, require_finite=False)
        sig = validate_strict_fp_numpy(sig_cal, "sig_cal", ndim=1, require_finite=False)
        n = y.shape[0]
        if mu.shape[0] != n or sig.shape[0] != n or n == 0:
            raise Wave3HContractError(
                "y_cal, mu_cal, sig_cal must be non-empty 1D arrays of equal length"
            )
        od, _ = validate_mode_a_epoch_days(
            cal_origin_days,
            mat_days=cal_mat_days,
            max_allowed_day=self.cfg.cal_cutoff_day,
            name="crc_cal_days",
            protocol_mode=self.cfg.protocol_mode,
        )
        if od.shape[0] != n:
            raise Wave3HContractError("cal_origin_days length mismatch")
        pids = validate_fm8_numpy(fm8_partition_ids, n, active_codes=self.cfg.active_fm8_codes)
        vm = (
            np.ones(n, dtype=np.bool_)
            if valid_mask is None
            else validate_strict_bool_mask_numpy(valid_mask, "valid_mask", expected_shape=(n,))
        )

        if not self.cfg.enabled:
            return {"fitted": False}

        self._cal_init_scores.clear()
        self._cal_init_lam.clear()
        self._state_by_fm8.clear()
        lam_grid = np.linspace(0.2, 6.0, 291)
        cap = float(self.cfg.shortfall_cap_mult)
        tgt = float(self.cfg.target_downside_risk)

        for code in self.cfg.active_fm8_codes:
            m = (
                vm
                & (pids == code)
                & np.isfinite(y)
                & np.isfinite(mu)
                & np.isfinite(sig)
                & (sig > 0.0)
            )
            if not bool(m.any()):
                self._cal_init_scores[code] = np.full(64, 1.645, dtype=np.float64)
                self._cal_init_lam[code] = 1.645
            else:
                ym = y[m].astype(np.float64)
                mm = mu[m].astype(np.float64)
                sm = sig[m].astype(np.float64)
                norm_abs = np.abs(ym - mm) / sm
                norm_down = np.maximum(0.0, (mm - ym) / sm)
                self._cal_init_scores[code] = norm_abs[-self.cfg.max_score_buffer :].copy()
                nc = len(norm_down)
                lam_star = 6.0
                for lam in lam_grid:
                    emp_r = float(
                        np.mean(np.minimum(1.0, np.maximum(0.0, (norm_down - lam) / cap)))
                    )
                    if (nc / (nc + 1.0)) * emp_r + 1.0 / (nc + 1.0) <= tgt:
                        lam_star = float(lam)
                        break
                self._cal_init_lam[code] = lam_star
            self._state_by_fm8[code] = self._new_part_state(code)

        self._fitted = True
        return {"fitted": True, "init_lam_by_fm8": dict(self._cal_init_lam)}

    def predict_intervals_and_enqueue(
        self,
        cur_day: int,
        mu_day: np.ndarray,
        sig_day: np.ndarray,
        *,
        y_day_for_future_maturation: np.ndarray | None = None,
        mat_day: int | None = None,
        fm8_partition_ids: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Returns strictly causal conformal intervals:
          - lower_dtaci, upper_dtaci (INV-85-R2 scale-equivariant DtACI bounds)
          - lower_crc (Online CRC downside-risk-controlled floor)
        When enabled=False, returns bit-exact passthrough lower=mu, upper=mu (-0.0 preserved).
        """
        pm = self.cfg.protocol_mode
        c_day = _validate_int_scalar(cur_day, "cur_day")
        _check_single_mode_a_day(c_day, "cur_day", protocol_mode=pm)
        mu = validate_strict_fp_numpy(mu_day, "mu_day", ndim=1, require_finite=False)
        sig = validate_strict_fp_numpy(sig_day, "sig_day", ndim=1, require_finite=False)
        n = mu.shape[0]
        if sig.shape[0] != n:
            raise Wave3HContractError("mu_day and sig_day length mismatch")

        if y_day_for_future_maturation is not None:
            y_arr = validate_strict_fp_numpy(
                y_day_for_future_maturation,
                "y_day_for_future_maturation",
                ndim=1,
                require_finite=False,
            )
            if y_arr.shape[0] != n:
                raise Wave3HContractError("y_day_for_future_maturation length mismatch")
            if mat_day is None:
                raise Wave3HContractError(
                    "mat_day is required when y_day_for_future_maturation is provided"
                )
            m_day = _validate_int_scalar(mat_day, "mat_day")
            validate_mode_a_epoch_days(
                c_day, mat_days=m_day, name="crc_session_day", protocol_mode=pm
            )
        elif mat_day is not None:
            m_day = _validate_int_scalar(mat_day, "mat_day")
            validate_mode_a_epoch_days(
                c_day, mat_days=m_day, name="crc_session_day", protocol_mode=pm
            )
            y_arr = None
        else:
            m_day = None
            y_arr = None

        pids = validate_fm8_numpy(fm8_partition_ids, n, active_codes=self.cfg.active_fm8_codes)
        vm = (
            np.ones(n, dtype=np.bool_)
            if valid_mask is None
            else validate_strict_bool_mask_numpy(valid_mask, "valid_mask", expected_shape=(n,))
        )

        if not self.cfg.enabled:
            return {"lower_dtaci": mu.copy(), "upper_dtaci": mu.copy(), "lower_crc": mu.copy()}
        if not self._fitted:
            raise Wave3HContractError(
                "OnlineCRCDownsideRiskController3H must be fitted before prediction"
            )

        backup = copy.deepcopy(self._state_by_fm8)
        lo_dt = mu.copy()
        hi_dt = mu.copy()
        lo_crc = mu.copy()
        alpha = float(self.cfg.alpha_miscov)
        cap = float(self.cfg.shortfall_cap_mult)
        tgt = float(self.cfg.target_downside_risk)
        k_exp = len(self.cfg.dtaci_gammas)

        try:
            active_present = sorted(
                {int(c) for c in np.unique(pids) if int(c) in self._state_by_fm8}
            )
            for code in active_present:
                st = self._state_by_fm8[code]
                if _crosses_gap_or_reserve(
                    st.last_day, c_day, self.cfg.gap_reset_days, protocol_mode=pm
                ):
                    st = self._new_part_state(code)
                    self._state_by_fm8[code] = st

                # Consume strictly matured pending days (md < c_day!)
                matured_keys = sorted(k for k in st.pending if k < c_day)
                for md in matured_keys:
                    items = st.pending.pop(md)
                    new_scores = []
                    for q_vec_used, norm_abs, norm_down in items:
                        # DtACI expert pinball losses & Fixed-Share Exponential Weights update
                        losses = np.empty(k_exp, dtype=np.float64)
                        errs = np.empty(k_exp, dtype=np.float64)
                        for ki in range(k_exp):
                            diff = norm_abs - q_vec_used[ki]
                            losses[ki] = float(
                                np.mean(np.where(diff >= 0.0, (1.0 - alpha) * diff, -alpha * diff))
                            )
                            errs[ki] = float(np.mean(norm_abs > q_vec_used[ki]))
                        l_norm = losses / max(float(np.mean(losses)), 1e-12)
                        st.w_experts = st.w_experts * np.exp(
                            -self.cfg.dtaci_eta * (l_norm - float(np.min(l_norm)))
                        )
                        st.w_experts /= float(np.sum(st.w_experts))
                        st.w_experts = (
                            1.0 - self.cfg.dtaci_fixed_share
                        ) * st.w_experts + self.cfg.dtaci_fixed_share / k_exp
                        for ki, gk in enumerate(self.cfg.dtaci_gammas):
                            st.a_experts[ki] = float(
                                np.clip(st.a_experts[ki] + gk * (alpha - errs[ki]), 0.001, 0.50)
                            )

                        # Online CRC update on bounded normalized downside shortfall
                        r_obs = float(
                            np.mean(
                                np.minimum(1.0, np.maximum(0.0, (norm_down - st.lam_crc) / cap))
                            )
                        )
                        st.lam_crc = float(
                            np.clip(st.lam_crc + self.cfg.crc_step_size * (r_obs - tgt), 0.2, 8.0)
                        )
                        new_scores.append(norm_abs)
                    if new_scores:
                        st.recent_scores = np.concatenate(
                            [st.recent_scores, np.concatenate(new_scores)]
                        )[-self.cfg.max_score_buffer :]

                q_vec = np.array(
                    [
                        float(np.quantile(st.recent_scores, np.clip(1.0 - ak, 0.50, 0.9995)))
                        for ak in st.a_experts
                    ],
                    dtype=np.float64,
                )
                a_eff = float(np.dot(st.w_experts, st.a_experts))
                q_cur = float(np.quantile(st.recent_scores, np.clip(1.0 - a_eff, 0.50, 0.9995)))

                m = vm & (pids == code) & np.isfinite(mu) & np.isfinite(sig) & (sig > 0.0)
                if bool(m.any()):
                    mm = mu[m].astype(np.float64)
                    sm = sig[m].astype(np.float64)
                    lo_dt[m] = (mm - q_cur * sm).astype(mu.dtype)
                    hi_dt[m] = (mm + q_cur * sm).astype(mu.dtype)
                    lo_crc[m] = (mm - st.lam_crc * sm).astype(mu.dtype)

                    if y_arr is not None and m_day is not None:
                        m_y = m & np.isfinite(y_arr)
                        if bool(m_y.any()):
                            ym = y_arr[m_y].astype(np.float64)
                            mmy = mu[m_y].astype(np.float64)
                            smy = sig[m_y].astype(np.float64)
                            st.pending.setdefault(m_day, []).append(
                                (
                                    q_vec.copy(),
                                    np.abs(ym - mmy) / smy,
                                    np.maximum(0.0, (mmy - ym) / smy),
                                )
                            )
                st.last_day = c_day
        except Exception:
            self._state_by_fm8 = backup
            raise

        return {"lower_dtaci": lo_dt, "upper_dtaci": hi_dt, "lower_crc": lo_crc}


# ---------------------------------------------------------------------------
# Component 4: Composed Epistemic Selective Abstention + Honest F1 Scorecard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComposedEpistemicAbstentionConfig3H:
    enabled: bool = True
    target_epi_keep_frac: float = 0.85
    target_ood_keep_frac: float = 0.90
    target_snr_keep_frac: float = 0.60
    aleatoric_weight: float = 0.05
    mahal_ridge: float = 1e-3
    train_cutoff_day: int = 17149
    cal_cutoff_day: int = 17531
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _validate_strict_bool(self.enabled, "enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        _validate_finite_float(
            self.target_epi_keep_frac,
            "target_epi_keep_frac",
            min_val=0.0,
            max_val=1.0,
            strict_min=True,
        )
        _validate_finite_float(
            self.target_ood_keep_frac,
            "target_ood_keep_frac",
            min_val=0.0,
            max_val=1.0,
            strict_min=True,
        )
        _validate_finite_float(
            self.target_snr_keep_frac,
            "target_snr_keep_frac",
            min_val=0.0,
            max_val=1.0,
            strict_min=True,
        )
        _validate_finite_float(self.aleatoric_weight, "aleatoric_weight", min_val=0.0)
        _validate_finite_float(self.mahal_ridge, "mahal_ridge", min_val=0.0, strict_min=True)
        _check_single_mode_a_day(
            _validate_int_scalar(self.train_cutoff_day, "train_cutoff_day"),
            "train_cutoff_day",
            protocol_mode=pm,
        )
        _check_single_mode_a_day(
            _validate_int_scalar(self.cal_cutoff_day, "cal_cutoff_day"),
            "cal_cutoff_day",
            protocol_mode=pm,
        )
        if self.cal_cutoff_day <= self.train_cutoff_day:
            raise Wave3HSealError("cal_cutoff_day must be strictly > train_cutoff_day")


def fit_causal_f1_threshold_exact_fp64(
    prob_cal: np.ndarray,
    y_bin_cal: np.ndarray,
    cal_origin_days: np.ndarray,
    cal_mat_days: np.ndarray,
    *,
    eval_min_day: int | None = None,
    min_precision: float = 0.0,
    valid_mask: np.ndarray | None = None,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> dict[str, float]:
    """
    Exact FP64 tie-grouped causal F1 threshold optimizer with IEEE-754 1-ULP adjacent-float
    midpoint safeguard (p_hi >= tau* > p_lo holds strictly in FP64) and fail-closed infeasible
    min_precision guard. Enforces Mode-A & cal_mat_day < eval_min_day BEFORE masking.
    """
    p = validate_strict_fp_numpy(prob_cal, "prob_cal", ndim=1, require_finite=False)
    y = validate_strict_int_numpy(y_bin_cal, "y_bin_cal", ndim=1)
    n = p.shape[0]
    if y.shape[0] != n or n == 0:
        raise Wave3HContractError(
            "prob_cal and y_bin_cal must be non-empty 1D arrays of equal length"
        )
    min_prec = _validate_finite_float(min_precision, "min_precision", min_val=0.0, max_val=1.0)

    pm = _validate_protocol_mode_3h(protocol_mode)
    od, md = validate_mode_a_epoch_days(
        cal_origin_days, mat_days=cal_mat_days, name="f1_cal_days", protocol_mode=pm
    )
    if od.shape[0] != n:
        raise Wave3HContractError("cal_origin_days length mismatch")
    if eval_min_day is not None:
        e_day = _validate_int_scalar(eval_min_day, "eval_min_day")
        _check_single_mode_a_day(e_day, "eval_min_day", protocol_mode=pm)
        if md is not None and int(md.max()) >= e_day:
            raise Wave3HSealError(f"CAL mat_day {int(md.max())} >= eval_min_day {e_day}")

    vm = (
        np.ones(n, dtype=np.bool_)
        if valid_mask is None
        else validate_strict_bool_mask_numpy(valid_mask, "valid_mask", expected_shape=(n,))
    )
    p_v = p[vm].astype(np.float64)
    y_v = y[vm].astype(np.int64)
    if p_v.size == 0:
        raise Wave3HContractError("No valid rows in fit_causal_f1_threshold_exact_fp64")
    if not bool(np.all(np.isfinite(p_v))) or bool(np.any((p_v < 0.0) | (p_v > 1.0))):
        raise Wave3HContractError("Unmasked prob_cal must be finite and within [0.0, 1.0]")
    if bool(np.any((y_v != 0) & (y_v != 1))):
        raise Wave3HContractError("Unmasked y_bin_cal must contain only {0, 1}")

    total_pos = int(np.sum(y_v == 1))
    if total_pos == 0:
        if min_precision > 0.0:
            raise Wave3HContractError(
                f"Infeasible min_precision={min_precision} when total_pos == 0"
            )
        # Abstain strictly above 1.0 so (p >= tau*) is always False
        return {
            "tau_star": float(np.nextafter(1.0, 2.0)),
            "cal_f1": 0.0,
            "cal_precision": 0.0,
            "cal_recall": 0.0,
        }

    order = np.argsort(-p_v, kind="mergesort")
    ps = p_v[order]
    ys = y_v[order]
    m = len(ps)
    tp_cum = np.cumsum(ys == 1, dtype=np.int64)

    # Evaluate ONLY at tie-group end indices so equal probabilities share the exact same decision
    group_ends = np.where(np.concatenate([ps[:-1] != ps[1:], [True]]))[0]
    best_f1 = -1.0
    best_tau = 0.5
    best_prec = 0.0
    best_rec = 0.0
    feasible = False

    for idx in group_ends:
        tp = int(tp_cum[idx])
        pred_pos = int(idx + 1)
        prec = tp / pred_pos
        if prec + 1e-15 < min_prec:
            continue
        rec = tp / total_pos
        f1 = (2.0 * tp) / (pred_pos + total_pos)
        if idx + 1 < m:
            mid = 0.5 * (ps[idx] + ps[idx + 1])
            # IEEE-754 RNE 1-ULP safeguard: ensure ps[idx] >= tau > ps[idx + 1] strictly in FP64!
            tau = float(ps[idx]) if mid <= ps[idx + 1] else float(mid)
        else:
            tau = float(ps[idx])
        if (not feasible) or (f1 > best_f1 + 1e-15):
            feasible = True
            best_f1 = float(f1)
            best_tau = tau
            best_prec = float(prec)
            best_rec = float(rec)

    if not feasible:
        raise Wave3HContractError(f"min_precision={min_prec} is infeasible on calibration set")

    return {
        "tau_star": best_tau,
        "cal_f1": best_f1,
        "cal_precision": best_prec,
        "cal_recall": best_rec,
    }


def compute_honest_f1_scorecard_fp64(
    y_true: np.ndarray,
    mu_pred: np.ndarray,
    prob_up: np.ndarray,
    sig_scale: np.ndarray,
    tau_star: float,
    *,
    deadzone_sigma: float = 0.25,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Full Gonzalo #1491 (R2) Anti-Cheat Scorecard in exact FP64 (zero cherry-picking:
    fails closed if any unmasked row is non-finite or prob_up outside [0, 1]).
    """
    y = validate_strict_fp_numpy(y_true, "y_true", ndim=1, require_finite=False)
    mu = validate_strict_fp_numpy(mu_pred, "mu_pred", ndim=1, require_finite=False)
    prob = validate_strict_fp_numpy(prob_up, "prob_up", ndim=1, require_finite=False)
    sig = validate_strict_fp_numpy(sig_scale, "sig_scale", ndim=1, require_finite=False)
    n = y.shape[0]
    if not (mu.shape[0] == prob.shape[0] == sig.shape[0] == n) or n == 0:
        raise Wave3HContractError("Scorecard inputs must be non-empty 1D arrays of equal length")
    tau = _validate_finite_float(tau_star, "tau_star")
    dz = _validate_finite_float(deadzone_sigma, "deadzone_sigma", min_val=0.0)
    vm = (
        np.ones(n, dtype=np.bool_)
        if valid_mask is None
        else validate_strict_bool_mask_numpy(valid_mask, "valid_mask", expected_shape=(n,))
    )

    yv = y[vm].astype(np.float64)
    mv = mu[vm].astype(np.float64)
    pv = prob[vm].astype(np.float64)
    sv = sig[vm].astype(np.float64)
    if yv.size == 0:
        raise Wave3HContractError("No valid rows in scorecard")
    if not (
        bool(np.all(np.isfinite(yv)))
        and bool(np.all(np.isfinite(mv)))
        and bool(np.all(np.isfinite(pv)))
        and bool(np.all(np.isfinite(sv)))
    ):
        raise Wave3HContractError(
            "Unmasked scorecard rows contain NaN/Inf (cherry-picking forbidden)"
        )
    if bool(np.any((pv < 0.0) | (pv > 1.0))) or bool(np.any(sv <= 0.0)):
        raise Wave3HContractError("Unmasked prob_up must lie in [0, 1] and sig_scale > 0")

    yb = (yv > 0.0).astype(np.int64)
    pred_b = (pv >= tau).astype(np.int64)
    tp = int(np.sum((pred_b == 1) & (yb == 1)))
    fp = int(np.sum((pred_b == 1) & (yb == 0)))
    tn = int(np.sum((pred_b == 0) & (yb == 0)))
    fn = int(np.sum((pred_b == 0) & (yb == 1)))

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
    pos_rate = float(np.mean(yb))
    f1_maj = 2.0 * pos_rate / (1.0 + pos_rate) if pos_rate > 0.0 else 0.0
    mcc_den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float((tp * tn - fp * fn) / mcc_den) if mcc_den > 0.0 else 0.0
    bal_acc = 0.5 * ((tp / max(tp + fn, 1)) + (tn / max(tn + fp, 1)))

    # 3-class (Down / Noise / Up) Macro-F1
    cls_t = np.where(yv > dz * sv, 2, np.where(yv < -dz * sv, 0, 1))
    cls_p = np.where(mv > dz * sv * 0.25, 2, np.where(mv < -dz * sv * 0.25, 0, 1))
    f1_classes = []
    for k in (0, 1, 2):
        tpk = int(np.sum((cls_p == k) & (cls_t == k)))
        fpk = int(np.sum((cls_p == k) & (cls_t != k)))
        fnk = int(np.sum((cls_p != k) & (cls_t == k)))
        f1_classes.append(2.0 * tpk / max(2 * tpk + fpk + fnk, 1))
    macro_f1 = float(np.mean(f1_classes))

    # Exact closed-form Gaussian CRPS (subnormal-safe, parity < 1e-15 with scoringrules 0.11.0!)
    diff = yv - mv
    abs_diff = np.abs(diff)
    normal_mask = abs_diff <= (1e8 * sv)
    crps_arr = abs_diff - sv / math.sqrt(math.pi)
    if bool(normal_mask.any()):
        z_m = diff[normal_mask] / sv[normal_mask]
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        phi_m = np.exp(-0.5 * z_m * z_m) / math.sqrt(2.0 * math.pi)
        Phi_m = 0.5 * (
            1.0
            + np.fromiter(
                (math.erf(float(zi) * inv_sqrt2) for zi in z_m),
                dtype=np.float64,
                count=len(z_m),
            )
        )
        crps_arr[normal_mask] = sv[normal_mask] * (
            z_m * (2.0 * Phi_m - 1.0) + 2.0 * phi_m - 1.0 / math.sqrt(math.pi)
        )
    crps = float(np.mean(crps_arr))
    brier = float(np.mean((pv - yb.astype(np.float64)) ** 2))

    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for bi in range(10):
        bm = (pv >= bins[bi]) & (pv < bins[bi + 1] if bi < 9 else pv <= 1.0)
        if bool(bm.any()):
            ece += (float(np.sum(bm)) / len(pv)) * abs(
                float(np.mean(yb[bm])) - float(np.mean(pv[bm]))
            )

    # Exact tie-grouped ROC-AUC & PR-AUC (order-invariant under heavy ties!)
    order = np.argsort(-pv, kind="mergesort")
    ps_o = pv[order]
    ys = yb[order].astype(np.float64)
    n_pos = float(np.sum(ys))
    n_neg = float(len(ys) - n_pos)
    if n_pos > 0.0 and n_neg > 0.0:
        ge = np.where(np.concatenate([ps_o[:-1] != ps_o[1:], [True]]))[0]
        tp_g = np.cumsum(ys)[ge]
        fp_g = np.cumsum(1.0 - ys)[ge]
        tpr = np.concatenate([[0.0], tp_g / n_pos])
        fpr = np.concatenate([[0.0], fp_g / n_neg])
        roc_auc = float(np.trapezoid(tpr, fpr))
        rec_g = tp_g / n_pos
        prec_g = tp_g / np.maximum(tp_g + fp_g, 1.0)
        rec_prev = np.concatenate([[0.0], rec_g[:-1]])
        pr_auc = float(np.sum((rec_g - rec_prev) * prec_g))
    else:
        roc_auc, pr_auc = 0.5, pos_rate

    mse = float(np.mean((yv - mv) ** 2))
    r2_0 = 1.0 - mse / max(float(np.mean(yv * yv)), 1e-18)

    return {
        "n_obs": float(len(yv)),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "f1_majority": float(f1_maj),
        "macro_f1_3class": macro_f1,
        "mcc": mcc,
        "bal_acc": float(bal_acc),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "ece_10bin": float(ece),
        "crps_normal": crps,
        "mse": mse,
        "r2_0": r2_0,
    }


class ComposedEpistemicAbstentionGate3H:
    """
    Strictly causal Composed Epistemic Safety + Conviction Selective Gate:
        keep = (sigma_epi <= tau_epi) & (d_M(x) <= tau_ood) & (|mu_hat|/sigma_tot >= tau_snr).
    Prevents slow-horizon |mu|-only OOD overshoot while multiplying active precision & R^2.
    """

    def __init__(self, cfg: ComposedEpistemicAbstentionConfig3H | None = None) -> None:
        self.cfg = cfg if cfg is not None else ComposedEpistemicAbstentionConfig3H()
        self._fitted: bool = False
        self._mu_x: np.ndarray | None = None
        self._chol_cov_x: np.ndarray | None = None
        self._tau_epi: float = math.inf
        self._tau_ood: float = math.inf
        self._tau_snr: float = 0.0
        self._cal_max_mat_day: int | None = None

    def _mahalanobis(self, X: np.ndarray) -> np.ndarray:
        if self._mu_x is None or self._chol_cov_x is None:
            raise Wave3HContractError("Mahalanobis covariance not fitted")
        xc = X.astype(np.float64) - self._mu_x[None, :]
        z = scipy.linalg.solve_triangular(self._chol_cov_x, xc.T, lower=True, check_finite=False)
        return np.sqrt(np.sum(z * z, axis=0))

    def _snr_score(self, mu: np.ndarray, sig_epi: np.ndarray, sig_ale: np.ndarray) -> np.ndarray:
        denom = np.sqrt(
            sig_epi.astype(np.float64) ** 2
            + (self.cfg.aleatoric_weight * sig_ale.astype(np.float64)) ** 2
            + 1e-12
        )
        return np.abs(mu.astype(np.float64)) / denom

    def fit_train_and_cal(
        self,
        X_train: np.ndarray,
        train_origin_days: np.ndarray,
        train_mat_days: np.ndarray,
        X_cal: np.ndarray,
        mu_cal: np.ndarray,
        sig_epi_cal: np.ndarray,
        sig_ale_cal: np.ndarray,
        cal_origin_days: np.ndarray,
        cal_mat_days: np.ndarray,
    ) -> dict[str, float]:
        Xtr = validate_strict_fp_numpy(X_train, "X_train", ndim=2, require_finite=True)
        Xca = validate_strict_fp_numpy(X_cal, "X_cal", ndim=2, require_finite=True)
        mc = validate_strict_fp_numpy(mu_cal, "mu_cal", ndim=1, require_finite=True)
        ec = validate_strict_fp_numpy(sig_epi_cal, "sig_epi_cal", ndim=1, require_finite=True)
        ac = validate_strict_fp_numpy(sig_ale_cal, "sig_ale_cal", ndim=1, require_finite=True)
        if Xtr.shape[0] < 4 or Xca.shape[0] < 4 or Xtr.shape[1] != Xca.shape[1]:
            raise Wave3HContractError(
                "X_train and X_cal must have >= 4 rows and matching feature dims"
            )
        if not (mc.shape[0] == ec.shape[0] == ac.shape[0] == Xca.shape[0]):
            raise Wave3HContractError("CAL prediction/uncertainty array length mismatch")
        if bool(np.any(ec < 0.0)) or bool(np.any(ac <= 0.0)):
            raise Wave3HContractError("sig_epi_cal must be >= 0 and sig_ale_cal > 0")

        od_tr, _ = validate_mode_a_epoch_days(
            train_origin_days,
            mat_days=train_mat_days,
            max_allowed_day=self.cfg.train_cutoff_day,
            name="abstain_tr_days",
            protocol_mode=self.cfg.protocol_mode,
        )
        od_ca, md_ca = validate_mode_a_epoch_days(
            cal_origin_days,
            mat_days=cal_mat_days,
            max_allowed_day=self.cfg.cal_cutoff_day,
            min_required_day=self.cfg.train_cutoff_day + 1,
            name="abstain_cal_days",
            protocol_mode=self.cfg.protocol_mode,
        )
        if od_tr.shape[0] != Xtr.shape[0] or od_ca.shape[0] != Xca.shape[0]:
            raise Wave3HContractError("Day array length mismatch")

        if not self.cfg.enabled:
            return {"fitted": 0.0}

        Xtr64 = Xtr.astype(np.float64)
        self._mu_x = np.mean(Xtr64, axis=0)
        xc = Xtr64 - self._mu_x[None, :]
        cov = (xc.T @ xc) / max(1, Xtr64.shape[0] - 1) + self.cfg.mahal_ridge * np.eye(
            Xtr64.shape[1], dtype=np.float64
        )
        self._chol_cov_x = _factor_spd_cholesky_fp64(cov)

        dm_ca = self._mahalanobis(Xca)
        snr_ca = self._snr_score(mc, ec, ac)
        self._tau_epi = float(np.quantile(ec.astype(np.float64), self.cfg.target_epi_keep_frac))
        self._tau_ood = float(np.quantile(dm_ca, self.cfg.target_ood_keep_frac))
        self._tau_snr = float(np.quantile(snr_ca, 1.0 - self.cfg.target_snr_keep_frac))
        self._cal_max_mat_day = int(md_ca.max()) if md_ca is not None else self.cfg.cal_cutoff_day
        self._fitted = True
        return {
            "fitted": 1.0,
            "tau_epi": self._tau_epi,
            "tau_ood": self._tau_ood,
            "tau_snr": self._tau_snr,
        }

    def gate(
        self,
        X_eval: np.ndarray,
        mu_eval: np.ndarray,
        sig_epi_eval: np.ndarray,
        sig_ale_eval: np.ndarray,
        eval_origin_days: np.ndarray,
    ) -> dict[str, np.ndarray]:
        Xe = validate_strict_fp_numpy(X_eval, "X_eval", ndim=2, require_finite=True)
        me = validate_strict_fp_numpy(mu_eval, "mu_eval", ndim=1, require_finite=True)
        ee = validate_strict_fp_numpy(sig_epi_eval, "sig_epi_eval", ndim=1, require_finite=True)
        ae = validate_strict_fp_numpy(sig_ale_eval, "sig_ale_eval", ndim=1, require_finite=True)
        n = Xe.shape[0]
        if not (me.shape[0] == ee.shape[0] == ae.shape[0] == n):
            raise Wave3HContractError("Eval array length mismatch")
        if bool(np.any(ee < 0.0)) or bool(np.any(ae <= 0.0)):
            raise Wave3HContractError("sig_epi_eval must be >= 0 and sig_ale_eval > 0")
        od_ev, _ = validate_mode_a_epoch_days(
            eval_origin_days, name="abstain_eval_days", protocol_mode=self.cfg.protocol_mode
        )
        if od_ev.shape[0] != n:
            raise Wave3HContractError("eval_origin_days length mismatch")

        if not self.cfg.enabled:
            return {"keep_mask": np.ones(n, dtype=np.bool_), "mu_gated": me.copy()}
        if not self._fitted:
            raise Wave3HContractError(
                "ComposedEpistemicAbstentionGate3H must be fitted before gate()"
            )
        if (
            self._cal_max_mat_day is not None
            and n > 0
            and int(od_ev.min()) <= self._cal_max_mat_day
        ):
            raise Wave3HSealError(
                f"Eval origin day {int(od_ev.min())} <= CAL max mat day {self._cal_max_mat_day}"
            )

        dm = self._mahalanobis(Xe)
        snr = self._snr_score(me, ee, ae)
        keep = (
            (ee.astype(np.float64) <= self._tau_epi)
            & (dm <= self._tau_ood)
            & (snr >= self._tau_snr)
        )
        mu_gated = np.where(keep, me, np.zeros_like(me))
        return {"keep_mask": keep, "mu_gated": mu_gated, "mahal_dist": dm, "snr_score": snr}


# ---------------------------------------------------------------------------
# Component 5: Bounded SPO+ (Hard Cap eta <= 0.05) + Positive-Affine CAL-EB
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoundedSPOPlusConfig3H:
    enabled: bool = True
    eta_spo: float = 0.05
    k_frac: float = 0.10
    eb_min_slope: float = 1e-4
    train_cutoff_day: int = 17167
    cal_cutoff_day: int = 17531
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        _validate_strict_bool(self.enabled, "enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        _validate_finite_float(self.eta_spo, "eta_spo", min_val=0.0, max_val=SPO_PLUS_MAX_ETA)
        _validate_finite_float(self.k_frac, "k_frac", min_val=0.01, max_val=0.50)
        _validate_finite_float(self.eb_min_slope, "eb_min_slope", min_val=0.0, strict_min=True)
        tr_c = _validate_int_scalar(self.train_cutoff_day, "train_cutoff_day")
        cal_c = _validate_int_scalar(self.cal_cutoff_day, "cal_cutoff_day")
        _check_single_mode_a_day(tr_c, "train_cutoff_day", protocol_mode=pm)
        _check_single_mode_a_day(cal_c, "cal_cutoff_day", protocol_mode=pm)
        if tr_c >= cal_c:
            raise Wave3HSealError(
                f"train_cutoff_day={tr_c} must be strictly < cal_cutoff_day={cal_c}"
            )


def solve_dollar_neutral_box_oracle_fp64(scores: np.ndarray, k_frac: float = 0.10) -> np.ndarray:
    """
    Exact O(N log N) closed-form LP solver for dollar-neutral box-constrained decile portfolio:
        max_w scores^T w   s.t. sum(w)=0, ||w||_1 <= 1, |w_i| <= 1/(2K).
    """
    s = validate_strict_fp_numpy(scores, "scores", ndim=1, require_finite=True).astype(np.float64)
    kf = _validate_finite_float(k_frac, "k_frac", min_val=0.01, max_val=0.50)
    n = s.shape[0]
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    k = max(1, min(n // 2, round(n * kf)))
    w = np.zeros(n, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    w[order[-k:]] = 0.5 / k
    w[order[:k]] = -0.5 / k
    return w


def compute_bounded_spo_plus_loss_and_subgrad_fp64(
    c_hat: np.ndarray,
    c_true: np.ndarray,
    *,
    eta_spo: float = 0.05,
    k_frac: float = 0.10,
) -> dict[str, Any]:
    """
    Computes exact Elmachtoub-Grigas (2022) SPO+ upper-bound surrogate, true SPO regret,
    and hybrid (1 - eta)*MSE + eta*SPO+ loss & subgradient (hard-capped eta <= 0.05).
    """
    ch = validate_strict_fp_numpy(c_hat, "c_hat", ndim=1, require_finite=True).astype(np.float64)
    ct = validate_strict_fp_numpy(c_true, "c_true", ndim=1, require_finite=True).astype(np.float64)
    if ch.shape != ct.shape or ch.shape[0] < 2:
        raise Wave3HContractError("c_hat and c_true must match and have >= 2 assets")
    eta = _validate_finite_float(eta_spo, "eta_spo", min_val=0.0, max_val=SPO_PLUS_MAX_ETA)
    kf = _validate_finite_float(k_frac, "k_frac", min_val=0.01, max_val=0.50)

    w_true = solve_dollar_neutral_box_oracle_fp64(ct, kf)
    w_hat = solve_dollar_neutral_box_oracle_fp64(ch, kf)
    spo_vec = 2.0 * ch - ct
    w_spo = solve_dollar_neutral_box_oracle_fp64(spo_vec, kf)

    spo_regret = float(np.dot(ct, w_true) - np.dot(ct, w_hat))
    spo_plus = float(np.dot(spo_vec, w_spo) - 2.0 * np.dot(ch, w_true) + np.dot(ct, w_true))
    mse = float(np.mean((ch - ct) ** 2))
    grad_mse = (2.0 / len(ch)) * (ch - ct)
    grad_spo = 2.0 * (w_spo - w_true)  # d l_SPO+ / d c_hat = 2*(w*(2*c_hat-c) - w*(c))!
    return {
        "hybrid_loss": (1.0 - eta) * mse + eta * spo_plus,
        "mse": mse,
        "spo_plus": spo_plus,
        "spo_regret": spo_regret,
        "subgrad": (1.0 - eta) * grad_mse + eta * grad_spo,
    }


class _SPOPlusTorchFn(torch.autograd.Function):
    """Exact FP64 Elmachtoub-Grigas SPO+ autograd Function (0 hot syncs, partial-mask safe)."""

    @staticmethod
    def forward(ctx: Any, c_hat: Tensor, c_true: Tensor, ok: Tensor, k_frac: float) -> Tensor:
        with torch.no_grad():
            ch = c_hat.detach().to(torch.float64)
            ct = c_true.detach().to(torch.float64)
            n = ch.shape[0]
            if n < 2:
                ctx.save_for_backward(torch.zeros_like(c_hat))
                return torch.zeros((), device=c_hat.device, dtype=torch.float64)

            n_ok = ok.to(torch.long).sum()
            half_ok = torch.div(n_ok, 2, rounding_mode="floor")
            k_raw = torch.round(n_ok.to(torch.float64) * float(k_frac)).to(torch.long)
            k_eff = torch.clamp(k_raw, min=1)
            k_eff = torch.minimum(k_eff, torch.clamp(half_ok, min=1))
            has_pair = (n_ok >= 2).to(torch.float64)
            inv_2k = (0.5 / k_eff.to(torch.float64)) * has_pair

            big = torch.tensor(1e30, device=c_hat.device, dtype=torch.float64)

            def _oracle_masked(v: Tensor) -> Tensor:
                v_top = torch.where(ok, v, -big)
                v_bot = torch.where(ok, v, big)
                ord_desc = torch.argsort(v_top, descending=True, stable=True)
                rank_desc = torch.empty_like(ord_desc)
                rank_desc[ord_desc] = torch.arange(n, device=c_hat.device, dtype=torch.long)
                ord_asc = torch.argsort(v_bot, descending=False, stable=True)
                rank_asc = torch.empty_like(ord_asc)
                rank_asc[ord_asc] = torch.arange(n, device=c_hat.device, dtype=torch.long)
                is_top = ok & (rank_desc < k_eff)
                is_bot = ok & (rank_asc < k_eff)
                return is_top.to(torch.float64) * inv_2k - is_bot.to(torch.float64) * inv_2k

            w_true = _oracle_masked(ct)
            spo_vec = 2.0 * ch - ct
            w_spo = _oracle_masked(spo_vec)
            loss = (
                torch.dot(spo_vec, w_spo) - 2.0 * torch.dot(ch, w_true) + torch.dot(ct, w_true)
            ) * has_pair
            subg = torch.where(ok, 2.0 * (w_spo - w_true), torch.zeros_like(ch)) * has_pair
            ctx.save_for_backward(subg.to(dtype=c_hat.dtype))
            return loss

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None, None, None]:
        (subg,) = ctx.saved_tensors
        return grad_output.to(dtype=subg.dtype) * subg, None, None, None


class BoundedSPOPlusHybridLoss3H(nn.Module):
    """
    PyTorch loss module computing (1 - eta)*MSE + eta*SPO+ (hard-capped eta <= 0.05)
    with autocast(enabled=False), pre-layer NaN-pad sanitization, and zero hot syncs.
    """

    def __init__(self, cfg: BoundedSPOPlusConfig3H | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else BoundedSPOPlusConfig3H()

    def forward(
        self,
        c_hat: Tensor,
        c_true: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        validate_strict_fp_torch(c_hat, "c_hat", ndim=1)
        validate_strict_fp_torch(c_true, "c_true", ndim=1)
        if c_hat.shape != c_true.shape:
            raise Wave3HContractError("c_hat and c_true shape mismatch")
        if valid_mask is not None and (
            not isinstance(valid_mask, Tensor)
            or valid_mask.dtype != torch.bool
            or valid_mask.shape != c_hat.shape
        ):
            raise Wave3HContractError("valid_mask must be bool Tensor matching c_hat shape")

        with torch.amp.autocast(device_type=c_hat.device.type, enabled=False):
            if c_hat.numel() == 0:
                return c_hat.sum().to(torch.float64) * 0.0

            if valid_mask is None:
                ok = torch.isfinite(c_hat) & torch.isfinite(c_true)
            else:
                ok = valid_mask & torch.isfinite(c_hat) & torch.isfinite(c_true)

            z0 = torch.zeros_like(c_hat)
            ch_s = torch.where(ok, c_hat, z0)
            ct_s = torch.where(ok, c_true, z0)

            n_ok = ok.to(torch.float64).sum().clamp(min=1.0)
            mse = (
                (ch_s.to(torch.float64) - ct_s.to(torch.float64)).square() * ok.to(torch.float64)
            ).sum() / n_ok
            if not self.cfg.enabled or self.cfg.eta_spo == 0.0:
                return mse

            spo_val = _SPOPlusTorchFn.apply(ch_s, ct_s, ok, float(self.cfg.k_frac))
            eta = float(self.cfg.eta_spo)
            return (1.0 - eta) * mse + eta * spo_val


class BoundedSPOPlusCalEB3H:
    """
    Strictly CAL-only positive-affine Empirical Bayes recalibrator paired with Bounded SPO+.
    By Theorem Z3_W3H_SPO_T4, positive affine c_tilde = a + b * c_hat (b > 0) preserves 100.0%
    of dollar-neutral optimal portfolios while eliminating SPO+ MSE scale inflation.
    """

    def __init__(self, cfg: BoundedSPOPlusConfig3H | None = None) -> None:
        self.cfg = cfg if cfg is not None else BoundedSPOPlusConfig3H()
        self._fitted: bool = False
        self.a_eb: float = 0.0
        self.b_eb: float = 1.0
        self._cal_max_mat_day: int | None = None

    def fit_cal_eb(
        self,
        pred_cal: np.ndarray,
        y_cal: np.ndarray,
        cal_origin_days: np.ndarray,
        cal_mat_days: np.ndarray,
    ) -> dict[str, float]:
        p = validate_strict_fp_numpy(pred_cal, "pred_cal", ndim=1, require_finite=True)
        y = validate_strict_fp_numpy(y_cal, "y_cal", ndim=1, require_finite=True)
        if p.shape != y.shape or p.shape[0] < 4:
            raise Wave3HContractError("pred_cal and y_cal must match and have >= 4 obs")
        od, md = validate_mode_a_epoch_days(
            cal_origin_days,
            mat_days=cal_mat_days,
            max_allowed_day=self.cfg.cal_cutoff_day,
            name="spo_eb_cal_days",
            protocol_mode=self.cfg.protocol_mode,
        )
        if od.shape[0] != p.shape[0]:
            raise Wave3HContractError("cal_origin_days length mismatch")
        if int(od.min()) <= self.cfg.train_cutoff_day:
            raise Wave3HSealError(
                f"CAL_EB_IN_SAMPLE_TRAIN_LEAK: cal_origin_days.min()={int(od.min())} "
                f"<= train_cutoff_day={self.cfg.train_cutoff_day}"
            )

        if not self.cfg.enabled:
            return {"fitted": 0.0, "a_eb": 0.0, "b_eb": 1.0}

        p64 = p.astype(np.float64)
        y64 = y.astype(np.float64)
        X = np.column_stack([np.ones(len(p64), dtype=np.float64), p64])
        coef = _solve_spd_cholesky_fp64(X.T @ X + np.diag([1e-6, 1e-4]), X.T @ y64)
        self.a_eb = float(coef[0])
        # Enforce strictly positive slope b_eb >= eb_min_slope -> Theorem Z3-T4 rank invariance!
        self.b_eb = float(max(coef[1], self.cfg.eb_min_slope))
        self._cal_max_mat_day = int(md.max()) if md is not None else self.cfg.cal_cutoff_day
        self._fitted = True
        return {"fitted": 1.0, "a_eb": self.a_eb, "b_eb": self.b_eb}

    def transform(self, pred_eval: np.ndarray, eval_origin_days: np.ndarray) -> np.ndarray:
        p = validate_strict_fp_numpy(pred_eval, "pred_eval", ndim=1, require_finite=True)
        od, _ = validate_mode_a_epoch_days(
            eval_origin_days, name="spo_eb_eval_days", protocol_mode=self.cfg.protocol_mode
        )
        if od.shape[0] != p.shape[0]:
            raise Wave3HContractError("eval_origin_days length mismatch")
        if not self.cfg.enabled:
            return p.copy()
        if not self._fitted:
            raise Wave3HContractError("BoundedSPOPlusCalEB3H must be fitted before transform()")
        if (
            self._cal_max_mat_day is not None
            and p.shape[0] > 0
            and int(od.min()) <= self._cal_max_mat_day
        ):
            raise Wave3HSealError(
                f"Eval origin day {int(od.min())} <= CAL max mat day {self._cal_max_mat_day}"
            )
        return (self.a_eb + self.b_eb * p.astype(np.float64)).astype(p.dtype)


# ---------------------------------------------------------------------------
# Component 6: Standalone F1..F5 Reversible PyTorch Hook (#419 Zero Mixing)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3HSpecPostTrainAttachConfig:
    enabled: bool = True
    family: str = "F1"
    d_model: int = 64
    lora_rank: int = 4
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    ewc_cfg: EWCWiSEFTConfig3H = field(default_factory=EWCWiSEFTConfig3H)
    ttt_cfg: CausalEWCResidualTTTConfig3H = field(default_factory=CausalEWCResidualTTTConfig3H)
    crc_cfg: OnlineCRCConfig3H = field(default_factory=OnlineCRCConfig3H)
    abstain_cfg: ComposedEpistemicAbstentionConfig3H = field(
        default_factory=ComposedEpistemicAbstentionConfig3H
    )
    spo_cfg: BoundedSPOPlusConfig3H = field(default_factory=BoundedSPOPlusConfig3H)

    def __post_init__(self) -> None:
        _validate_strict_bool(self.enabled, "enabled")
        if self.family not in STANDALONE_FAMILIES:
            raise Wave3HAttachError(
                f"Illegal family {self.family!r}; must be in {STANDALONE_FAMILIES} (#419)"
            )
        _validate_int_scalar(self.d_model, "d_model", min_val=2)
        _validate_int_scalar(self.lora_rank, "lora_rank", min_val=1)
        if not self.active_fm8_codes or any(c not in FM8_LEGAL_SET for c in self.active_fm8_codes):
            raise Wave3HContractError("Invalid active_fm8_codes")
        if not isinstance(self.ewc_cfg, EWCWiSEFTConfig3H):
            raise Wave3HContractError("ewc_cfg must be EWCWiSEFTConfig3H")
        if not isinstance(self.ttt_cfg, CausalEWCResidualTTTConfig3H):
            raise Wave3HContractError("ttt_cfg must be CausalEWCResidualTTTConfig3H")
        if not isinstance(self.crc_cfg, OnlineCRCConfig3H):
            raise Wave3HContractError("crc_cfg must be OnlineCRCConfig3H")
        if not isinstance(self.abstain_cfg, ComposedEpistemicAbstentionConfig3H):
            raise Wave3HContractError("abstain_cfg must be ComposedEpistemicAbstentionConfig3H")
        if not isinstance(self.spo_cfg, BoundedSPOPlusConfig3H):
            raise Wave3HContractError("spo_cfg must be BoundedSPOPlusConfig3H")
        if not self.enabled:
            object.__setattr__(self, "ewc_cfg", replace(self.ewc_cfg, enabled=False))
            object.__setattr__(self, "ttt_cfg", replace(self.ttt_cfg, enabled=False))
            object.__setattr__(self, "crc_cfg", replace(self.crc_cfg, enabled=False))
            object.__setattr__(self, "abstain_cfg", replace(self.abstain_cfg, enabled=False))
            object.__setattr__(self, "spo_cfg", replace(self.spo_cfg, enabled=False))


class Wave3HStandaloneFamilyResidualModule(nn.Module):
    """
    Zero-initialized per-FM-8 private specialist rank-r residual adapter strictly
    isolated per standalone family (F1..F5):
      - Step-0 exact 0-ULP identity (lora_b = 0.0, res_gate = 0.1 -> non-zero step-1 grad!)
      - Ambient autocast(enabled=False) & native float32 / float64 support
      - Pre-layer NaN/Inf-pad sanitization -> 0 NaN/Inf gradients on ALL params & inputs
      - Zero hot-path host-device syncs (.item() / .tolist() / bool() strictly absent!)
      - Unconfigured FM-8 partitions & fm8==-1 rows untouched 0-ULP (preserving -0.0)!
    """

    def __init__(
        self, cfg: Wave3HSpecPostTrainAttachConfig, *, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        if dtype not in (torch.float32, torch.float64):
            raise Wave3HContractError(f"Unsupported dtype {dtype} (#1934)")
        self.cfg = cfg
        self.family = cfg.family
        n_parts = len(cfg.active_fm8_codes)
        d = cfg.d_model
        r = cfg.lora_rank

        # Lookup table mapping FM-8 code -> [0..n_parts-1], else -1 (unconfigured/padding)
        max_code = max(FM8_LEGAL_CODES) + 1
        lut = torch.full((max_code,), -1, dtype=torch.long)
        for slot, code in enumerate(cfg.active_fm8_codes):
            lut[code] = slot
        self.register_buffer("_fm8_slot_lut", lut, persistent=False)
        self.register_buffer(
            "_active_calls_train", torch.zeros((), dtype=torch.int64), persistent=False
        )

        # Private per-FM-8 rank-r LoRA weights: B zero-initialized -> exact 0-ULP step-0 identity,
        # while non-zero res_gate (0.1) guarantees non-zero step-1 gradient on lora_b (no saddle!).
        self.lora_a = nn.Parameter(torch.empty((n_parts, d, r), dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros((n_parts, r, d), dtype=dtype))
        self.res_gate = nn.Parameter(torch.full((n_parts, 1), 0.1, dtype=dtype))
        nn.init.normal_(self.lora_a, std=1.0 / math.sqrt(float(d)))

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        validate_strict_fp_torch(h, "h", ndim=2)
        n, d = h.shape
        if d != self.cfg.d_model:
            raise Wave3HContractError(f"h dim {d} != d_model {self.cfg.d_model}")
        if fm8_partition_ids is not None:
            if (
                not isinstance(fm8_partition_ids, Tensor)
                or fm8_partition_ids.dtype == torch.bool
                or fm8_partition_ids.is_floating_point()
                or fm8_partition_ids.is_complex()
            ):
                raise Wave3HContractError("fm8_partition_ids must be integer Tensor")
            if fm8_partition_ids.ndim != 1 or fm8_partition_ids.shape[0] != n:
                raise Wave3HContractError("fm8_partition_ids shape mismatch")
        if valid_mask is not None and (
            not isinstance(valid_mask, Tensor)
            or valid_mask.dtype != torch.bool
            or valid_mask.shape != (n,)
        ):
            raise Wave3HContractError("valid_mask must be 1D bool Tensor matching batch size")

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            if not self.cfg.enabled or n == 0:
                return h

            # Resolve FM-8 slots purely via vectorized tensor indexing (0 hot host syncs!)
            lut = self._fm8_slot_lut
            max_code = lut.shape[0]
            if fm8_partition_ids is None:
                slot = torch.zeros((n,), device=h.device, dtype=torch.long)
                in_cfg = torch.ones((n,), device=h.device, dtype=torch.bool)
            else:
                pids = fm8_partition_ids.to(device=h.device, dtype=torch.long)
                in_range = (pids >= 0) & (pids < max_code)
                safe_pid = torch.where(in_range, pids, torch.zeros_like(pids))
                raw_slot = lut[safe_pid]
                in_cfg = in_range & (raw_slot >= 0)
                slot = torch.where(in_cfg, raw_slot, torch.zeros_like(raw_slot))

            h_finite = torch.isfinite(h).all(dim=-1)
            row_ok = (
                in_cfg & h_finite
                if valid_mask is None
                else (valid_mask.to(device=h.device) & in_cfg & h_finite)
            )

            # Pre-layer NaN/Inf sanitization (eliminates 0 * NaN autograd poisoning!)
            h_safe = torch.where(row_ok.unsqueeze(-1), h, torch.zeros_like(h))

            # Match parameter dtype cleanly (supports native torch.float64 without downcasting!)
            a_w = self.lora_a.to(dtype=h.dtype)[slot]  # [N, D, R]
            b_w = self.lora_b.to(dtype=h.dtype)[slot]  # [N, R, D]
            g_w = torch.tanh(self.res_gate.to(dtype=h.dtype)[slot])  # [N, 1]

            mid = torch.bmm(h_safe.unsqueeze(1), a_w).squeeze(1)  # [N, R]
            mid = torch.nn.functional.silu(mid)
            delta = torch.bmm(mid.unsqueeze(1), b_w).squeeze(1) * g_w  # [N, D]

            # Only increment train counter during .train() (0-ULP .eval() buffer immutability!)
            if self.training:
                self._active_calls_train.add_(1)

            # Preserve exact -0.0 signbits on BOTH valid (when delta==0) and invalid/padding rows!
            h_valid_out = h_safe + (-((-delta) + 0.0))
            return torch.where(row_ok.unsqueeze(-1), h_valid_out, h)


class Wave3HSpecPostTrainHandle:
    """Lifecycle handle for standalone F1..F5 Wave 3H attachment with clean .remove() teardown."""

    def __init__(
        self,
        model: nn.Module,
        cfg: Wave3HSpecPostTrainAttachConfig,
        adapter: Wave3HStandaloneFamilyResidualModule | None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.adapter = adapter
        self.specializer = EWCWiSEFTSpecializer3H(cfg.ewc_cfg)
        self.ttt = CausalEWCResidualTTT3H(cfg.ttt_cfg)
        self.crc = OnlineCRCDownsideRiskController3H(cfg.crc_cfg)
        self.abstainer = ComposedEpistemicAbstentionGate3H(cfg.abstain_cfg)
        self.spo_eb = BoundedSPOPlusCalEB3H(cfg.spo_cfg)
        self.spo_loss = BoundedSPOPlusHybridLoss3H(cfg.spo_cfg)
        self._removed: bool = False

    def apply_adapter(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        validate_fm8_values: bool = True,
    ) -> Tensor:
        validate_strict_fp_torch(h, "h", ndim=2)
        if h.shape[1] != self.cfg.d_model:
            raise Wave3HContractError(f"h dim {h.shape[1]} != d_model {self.cfg.d_model}")
        if fm8_partition_ids is not None:
            if (
                not isinstance(fm8_partition_ids, Tensor)
                or fm8_partition_ids.dtype == torch.bool
                or fm8_partition_ids.is_floating_point()
                or fm8_partition_ids.is_complex()
                or fm8_partition_ids.shape != (h.shape[0],)
            ):
                raise Wave3HContractError(
                    "fm8_partition_ids must be 1D integer Tensor matching batch size"
                )
            if validate_fm8_values and fm8_partition_ids.numel() > 0:
                legal_t = torch.tensor(
                    (FM8_PADDING_CODE, *FM8_LEGAL_CODES),
                    dtype=torch.int64,
                    device=fm8_partition_ids.device,
                )
                is_legal = (fm8_partition_ids.to(dtype=torch.int64).unsqueeze(-1) == legal_t).any(
                    dim=-1
                )
                if not bool(is_legal.all().item()):
                    raise Wave3HContractError(
                        f"Illegal FM-8 partition code(s) outside {{-1}} | {FM8_LEGAL_CODES}"
                    )
        if valid_mask is not None and (
            not isinstance(valid_mask, Tensor)
            or valid_mask.dtype != torch.bool
            or valid_mask.shape != (h.shape[0],)
        ):
            raise Wave3HContractError("valid_mask must be 1D bool Tensor matching batch size")
        if self._removed or not self.cfg.enabled or self.adapter is None:
            return h
        return self.adapter(h, fm8_partition_ids=fm8_partition_ids, valid_mask=valid_mask)

    def remove(self) -> None:
        if self._removed:
            return
        if hasattr(self.model, "_wave3h_spec_posttrain_attached"):
            delattr(self.model, "_wave3h_spec_posttrain_attached")
        if hasattr(self.model, "wave3h_spec_adapter"):
            delattr(self.model, "wave3h_spec_adapter")
        self._removed = True


def attach_wave3h_spec_posttrain_upgrade(
    model: nn.Module,
    cfg: Wave3HSpecPostTrainAttachConfig,
) -> Wave3HSpecPostTrainHandle:
    """
    Attaches Wave 3H Specialization & Post-Training cleanly to ONE standalone family (F1..F5).
    Enforces #419 family match, double-attach guard, #1934 validation BEFORE enabled=False,
    and registers ZERO parameters when enabled=False!
    """
    if not isinstance(model, nn.Module):
        raise Wave3HContractError("model must be nn.Module")
    if not isinstance(cfg, Wave3HSpecPostTrainAttachConfig):
        raise Wave3HContractError("cfg must be Wave3HSpecPostTrainAttachConfig")
    if getattr(model, "_wave3h_spec_posttrain_attached", False):
        raise Wave3HAttachError("W3H_DOUBLE_ATTACH_FORBIDDEN: model already has Wave 3H attached")

    model_fam = getattr(model, "family", None)
    if model_fam is not None and str(model_fam) != cfg.family:
        raise Wave3HAttachError(
            f"W3H_MODEL_FAMILY_MISMATCH (#419): "
            f"model.family={model_fam!r} != cfg.family={cfg.family!r}"
        )

    # Validate #1934 parameter AND float buffer dtypes BEFORE enabled=False short-circuit
    ref_dtype = torch.float32
    ref_device = torch.device("cpu")
    for name, p in model.named_parameters():
        validate_strict_fp_torch(p, f"model.param[{name}]")
        ref_dtype = p.dtype
        ref_device = p.device
    for name, b in model.named_buffers():
        if b.is_floating_point():
            validate_strict_fp_torch(b, f"model.buffer[{name}]")

    if not cfg.enabled:
        return Wave3HSpecPostTrainHandle(model, cfg, adapter=None)

    adapter = Wave3HStandaloneFamilyResidualModule(cfg, dtype=ref_dtype).to(
        device=ref_device, dtype=ref_dtype
    )
    model.add_module("wave3h_spec_adapter", adapter)
    model._wave3h_spec_posttrain_attached = True
    return Wave3HSpecPostTrainHandle(model, cfg, adapter=adapter)
