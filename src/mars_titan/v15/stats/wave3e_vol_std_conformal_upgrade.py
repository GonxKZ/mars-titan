#!/usr/bin/env python3
"""MARS-TITAN V15 — Reversible Causal Volatility-Standardized Conformal & Decision Upgrade.

Strictly additive, `0-ULP` reversible production module packaging the `#1523` First-Principles
cure for `#1502` `DtACI` regime-lag & zero-padding collapse alongside anti-collapse `CAL`-only
`F1` / `Macro-F1` / `MCC` decision calibration (`#1491 (R2)`):

1. `CausalHARVolScale3E`:
   - Strictly causal `<= t-1` 1-homogeneous `HAR-L1` log-volatility estimator combining `1d/5d/21d`
     realized OHLC variance, fast EWMA (`0.72`), per-FM-8 cross-sectional market EWMA (`0.75`),
     neural `sigma`, and neural `90%` quantile width with convex simplex weights (`sum(w) = 1`)
     fitted strictly on matured `CAL` rows (`day <= cal_end_day & mat_day <= cal_end_day`).
   - Exact IEEE-754 `0-ULP` `INV-85-R2` scale homogeneity (`s(2^k * r) == 2^k * s(r)`) via
     max-anchor ratio parameterization (`u_j = f_j / g`) in BOTH `fit()` and `predict()`, exact
     `0-ULP` OHLC price-scale invariance, exact `0-ULP` FM-8 partition isolation, and unconditional
     Reserve (`13149..14609`) / gap resets (`> gap_reset_days`).

2. `VolStdMultiplicativeDtACI3E`:
   - Strictly valid-only (`valid_mask & (fm8 != -1) & isfinite`) `SEAL-04` Core/Tail isolated &
     FM-8 isolated multiplicative log-scale Gibbs-Candes (`K=5`) `Lag-2 DtACI` conformalizer.
   - Zero lag-2 location jitter (centered at `mu_hat` on `CAL`-fitted standardized quantile grid
     with `CAL`-only locally-adaptive blend), strict `q_0 <= q_1 <= ... <= q_8` monotonicity,
     transactional atomicity (all validation/math on temporary copies before commit), and strict
     `lag >= 2` days & sessions FIFO queue.

3. `CausalF1DecisionCalibrator3E`:
   - Tie-safe exact FP64 `CAL`-only threshold optimization (`f1`, `mcc`, `balanced_accuracy`) with
     exact 1-ULP adjacent-float safeguard (`p_hi >= tau > p_lo`), fail-closed infeasible
     `min_precision`, deterministic 3-class `Macro-F1` Bayes multipliers, and strict
     `cal_end_day < eval_min_day` temporal non-overlap seal.

STRICT CONTRACTS:
  - `enabled=False` preserves exact `-0.0` `0-ULP` passthrough with ZERO state mutations AFTER
    enforcing all Mode-A / Reserve / `#1934` FP32/FP64 / FM-8 / causality seals!
  - Pure NumPy/SciPy (ZERO `torch` imports anywhere; safe whether or not caller loaded `torch`).
  - ZERO bare `assert` statements; ZERO edits to repo or frozen certified modules.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any
from urllib.parse import unquote

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, softmax
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Constants & Typed Fail-Closed Exceptions
# ---------------------------------------------------------------------------

MIN_VALID_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_START_DAY: int = 13149  # 2006-01-01
RESERVE_END_DAY: int = 14609  # 2009-12-31
MODE_A_DEV_MAX_DAY: int = 18627  # 2020-12-31
EVAL_START_DAY: int = 18628  # 2021-01-01
MODE_B_START_DAY: int = 19723  # 2024-01-01

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
FM8_PADDING_CODE: int = -1

QUANTILE_LEVELS_9: tuple[float, ...] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
)
QUANTILE_LEVELS_9_NP: np.ndarray = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)
DTACI_GAMMA_GRID_VS_5: tuple[float, ...] = (0.002, 0.006, 0.012, 0.025, 0.050)
Z95_NORM: float = 1.6448536269514722

_FORBIDDEN_PATH_SUBSTRINGS: tuple[str, ...] = (
    "mode_b",
    "mode-b",
    "holdout",
    "scaler_train",
    "scaler-train",
    "preds_eval",
    "preds-eval",
    "omni_",
    "finra",
    "price_raw",
    "quantmind",
    "static_gics",
    "static_sic",
    "rescued_fp32",
    "per_asset_session_rescued",
    "2024",
)
_FORBIDDEN_PATH_TOKENS: frozenset[str] = frozenset(
    {"eval", "reserve", "holdout", "mode_b", "modeb", "omni", "2024"}
)
_FORBIDDEN_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("mode", "b"),
        ("scaler", "train"),
        ("post", "2020"),
        ("preds", "eval"),
        ("intraday", "10"),
        ("10", "tf"),
        ("price", "raw"),
        ("static", "gics"),
        ("static", "sic"),
        ("rescued", "fp"),
        ("rescued", "fp32"),
        ("session", "rescued"),
    }
)
_PCT_ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")


class Wave3EVolStdError(RuntimeError):
    """Base error for `wave3e_vol_std_conformal_upgrade`."""


class Wave3EVolStdSealError(Wave3EVolStdError):
    """Raised fail-closed on Mode-A / Reserve / EVAL / Mode-B / firewall seal violations."""


class Wave3EVolStdCausalityError(Wave3EVolStdError):
    """Raised fail-closed on temporal lookahead, lag<2, or split-overlap violations."""


class Wave3EVolStdContractError(Wave3EVolStdError):
    """Raised fail-closed on `#1934` dtype, FM-8, shape, or parameter contract violations."""


# ---------------------------------------------------------------------------
# Strict `#1934` Validation, Temporal Seals & Adversarial Path Firewall
# ---------------------------------------------------------------------------


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise Wave3EVolStdContractError(
            f"STRICT_BOOL_VIOLATION ({name}): expected bool, got {type(val).__name__}"
        )
    return val


def _require_strict_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise Wave3EVolStdContractError(
            f"STRICT_INT_VIOLATION ({name}): expected non-bool int, got {type(val).__name__}"
        )
    return int(val)


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise Wave3EVolStdContractError(
            f"STRICT_FLOAT_VIOLATION ({name}): expected numeric scalar, got {type(val).__name__}"
        )
    if isinstance(val, np.floating) and val.dtype not in (np.float32, np.float64):
        raise Wave3EVolStdContractError(
            f"LOW_PRECISION_SCALAR_FORBIDDEN ({name}): dtype={val.dtype}"
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise Wave3EVolStdContractError(f"NON_FINITE_SCALAR ({name}): {fv}")
    return fv


def validate_standalone_family(family: str) -> str:
    """Enforce `#419` standalone family membership (`F1..F5`)."""
    if not isinstance(family, str) or family not in CANONICAL_FAMILIES:
        raise Wave3EVolStdContractError(
            f"INVALID_STANDALONE_FAMILY: expected one of {CANONICAL_FAMILIES}, got {family!r}"
        )
    return family


def validate_mode_a_source_path(source: str, label: str = "source") -> str:
    """Fail-closed adversarial path/identifier firewall (`NFKC`-inside-`unquote` fixed point)."""
    if not isinstance(source, str) or not source.strip():
        raise Wave3EVolStdSealError(f"EMPTY_SOURCE_IDENTIFIER ({label})")
    if "\x00" in source:
        raise Wave3EVolStdSealError(f"NUL_BYTE_IN_SOURCE ({label})")
    cur = source
    converged = False
    for _ in range(32):
        nxt = unquote(unicodedata.normalize("NFKC", cur))
        if "\x00" in nxt:
            raise Wave3EVolStdSealError(f"DECODED_NUL_BYTE_IN_SOURCE ({label})")
        if nxt == cur:
            converged = True
            break
        cur = nxt
    if not converged or _PCT_ENCODED_RE.search(cur) is not None or "%" in cur:
        raise Wave3EVolStdSealError(f"UNCONVERGED_OR_OBFUSCATED_ENCODING ({label}): {source!r}")
    for ch in cur:
        if ord(ch) > 127 or unicodedata.category(ch) in ("Cc", "Cf", "Mn", "Mc", "Me"):
            raise Wave3EVolStdSealError(
                f"NON_ASCII_OR_CONTROL_CHAR_IN_SOURCE ({label}): {source!r}"
            )
    norm_s = cur.replace("\\", "/").lower()
    if ".." in norm_s.split("/"):
        raise Wave3EVolStdSealError(f"PATH_TRAVERSAL_FORBIDDEN ({label}): {source!r}")
    for sub in _FORBIDDEN_PATH_SUBSTRINGS:
        if sub in norm_s:
            raise Wave3EVolStdSealError(f"FORBIDDEN_SOURCE_SUBSTRING ({label}): {sub!r}")
    for seg in norm_s.split("/"):
        toks = [tok for tok in _TOKEN_SPLIT_RE.split(seg) if tok]
        for tok in toks:
            if tok in _FORBIDDEN_PATH_TOKENS:
                raise Wave3EVolStdSealError(f"FORBIDDEN_SOURCE_TOKEN ({label}): {tok!r}")
        for left, right in pairwise(toks):
            if (left, right) in _FORBIDDEN_TOKEN_PAIRS:
                raise Wave3EVolStdSealError(
                    f"FORBIDDEN_SOURCE_TOKEN_PAIR ({label}): {(left, right)!r}"
                )
    return source


def validate_mode_a_day_scalar(
    day: Any,
    *,
    label: str = "day",
    max_allowed_day: int = MODE_A_DEV_MAX_DAY,
) -> int:
    """Enforce Mode-A discovery bounds (`[-16071, 18627]`, `0` Reserve/EVAL/Mode-B)."""
    d = _require_strict_int(day, label)
    cap = _require_strict_int(max_allowed_day, "max_allowed_day")
    if cap > MODE_A_DEV_MAX_DAY or cap < MIN_VALID_EPOCH_DAY:
        raise Wave3EVolStdSealError(f"INVALID_MODE_A_CAP: {cap}")
    if RESERVE_START_DAY <= cap <= RESERVE_END_DAY:
        raise Wave3EVolStdSealError(f"RESERVE_MODE_A_CAP_FORBIDDEN: {cap}")
    if d < MIN_VALID_EPOCH_DAY:
        raise Wave3EVolStdSealError(f"PRE_DS1_DAY_FORBIDDEN ({label}): {d} < {MIN_VALID_EPOCH_DAY}")
    if RESERVE_START_DAY <= d <= RESERVE_END_DAY:
        raise Wave3EVolStdSealError(f"RESERVE_2006_2009_DAY_FORBIDDEN ({label}): {d}")
    if d >= MODE_B_START_DAY:
        raise Wave3EVolStdSealError(f"MODE_B_DAY_FORBIDDEN ({label}): {d} >= {MODE_B_START_DAY}")
    if d >= EVAL_START_DAY or d > cap:
        raise Wave3EVolStdSealError(f"EVAL_OR_CAP_DAY_FORBIDDEN ({label}): {d} > {cap}")
    return d


def validate_strict_fp_array(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
) -> np.ndarray:
    """Enforce strict IEEE-754 FP32/FP64 `#1934` contract BEFORE any `np.asarray` coercion."""
    if isinstance(arr, (np.ma.MaskedArray, memoryview)):
        raise Wave3EVolStdContractError(f"UNSAFE_BUFFER_FORBIDDEN ({name}): {type(arr).__name__}")
    if isinstance(arr, np.ndarray):
        if type(arr) is not np.ndarray:
            raise Wave3EVolStdContractError(
                f"NDARRAY_SUBCLASS_FORBIDDEN ({name}): {type(arr).__name__}"
            )
        if arr.dtype not in (np.float32, np.float64):
            raise Wave3EVolStdContractError(
                f"PRECISION_1934_VIOLATION ({name}): expected float32/float64, got {arr.dtype}"
            )
        out = arr
    else:
        raise Wave3EVolStdContractError(
            f"STRICT_NDARRAY_REQUIRED ({name}): expected np.ndarray float32/float64, "
            f"got {type(arr).__name__}"
        )
    if ndim is not None and out.ndim != ndim:
        raise Wave3EVolStdContractError(
            f"SHAPE_NDIM_MISMATCH ({name}): expected ndim={ndim}, got {out.ndim}"
        )
    return out


def validate_strict_int64_array(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
) -> np.ndarray:
    """Enforce strict integer `np.ndarray` contract (no bool, float, MaskedArray, subclasses)."""
    if isinstance(arr, (np.ma.MaskedArray, memoryview)):
        raise Wave3EVolStdContractError(f"UNSAFE_BUFFER_FORBIDDEN ({name}): {type(arr).__name__}")
    if not isinstance(arr, np.ndarray) or type(arr) is not np.ndarray:
        raise Wave3EVolStdContractError(
            f"STRICT_INT_NDARRAY_REQUIRED ({name}): got {type(arr).__name__}"
        )
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise Wave3EVolStdContractError(f"NON_INTEGER_ARRAY_FORBIDDEN ({name}): dtype={arr.dtype}")
    if ndim is not None and arr.ndim != ndim:
        raise Wave3EVolStdContractError(
            f"SHAPE_NDIM_MISMATCH ({name}): expected ndim={ndim}, got {arr.ndim}"
        )
    return arr.astype(np.int64, copy=False)


def validate_strict_bool_array(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
) -> np.ndarray:
    """Enforce strict `np.bool_` `np.ndarray` contract (no int/float coercion or subclasses)."""
    if isinstance(arr, (np.ma.MaskedArray, memoryview)):
        raise Wave3EVolStdContractError(f"UNSAFE_BUFFER_FORBIDDEN ({name}): {type(arr).__name__}")
    if not isinstance(arr, np.ndarray) or type(arr) is not np.ndarray:
        raise Wave3EVolStdContractError(
            f"STRICT_BOOL_NDARRAY_REQUIRED ({name}): got {type(arr).__name__}"
        )
    if arr.dtype != np.bool_:
        raise Wave3EVolStdContractError(
            f"STRICT_BOOL_DTYPE_REQUIRED ({name}): expected bool, got {arr.dtype}"
        )
    if ndim is not None and arr.ndim != ndim:
        raise Wave3EVolStdContractError(
            f"SHAPE_NDIM_MISMATCH ({name}): expected ndim={ndim}, got {arr.ndim}"
        )
    return arr


def validate_mode_a_days_1d(
    days: Any,
    name: str = "days",
    *,
    max_allowed_day: int = MODE_A_DEV_MAX_DAY,
    require_monotonic: bool = False,
) -> np.ndarray:
    """Validate 1D epoch-day array against all Mode-A / Reserve / EVAL / Mode-B seals."""
    d_arr = validate_strict_int64_array(days, name, ndim=1)
    cap = _require_strict_int(max_allowed_day, "max_allowed_day")
    if cap > MODE_A_DEV_MAX_DAY or cap < MIN_VALID_EPOCH_DAY:
        raise Wave3EVolStdSealError(f"INVALID_MODE_A_CAP: {cap}")
    if RESERVE_START_DAY <= cap <= RESERVE_END_DAY:
        raise Wave3EVolStdSealError(f"RESERVE_MODE_A_CAP_FORBIDDEN: {cap}")
    if d_arr.size == 0:
        return d_arr
    if bool(np.any(d_arr < MIN_VALID_EPOCH_DAY)):
        raise Wave3EVolStdSealError(f"PRE_DS1_DAY_FORBIDDEN ({name})")
    if bool(np.any((d_arr >= RESERVE_START_DAY) & (d_arr <= RESERVE_END_DAY))):
        raise Wave3EVolStdSealError(f"RESERVE_2006_2009_DAY_FORBIDDEN ({name})")
    if bool(np.any(d_arr >= MODE_B_START_DAY)):
        raise Wave3EVolStdSealError(f"MODE_B_DAY_FORBIDDEN ({name})")
    if bool(np.any((d_arr >= EVAL_START_DAY) | (d_arr > cap))):
        raise Wave3EVolStdSealError(f"EVAL_OR_CAP_DAY_FORBIDDEN ({name}): cap={cap}")
    if require_monotonic and d_arr.size >= 2 and bool(np.any(np.diff(d_arr) < 0)):
        raise Wave3EVolStdCausalityError(f"NON_MONOTONIC_DAYS ({name})")
    return d_arr


def validate_fm8_partition_ids_1d(
    fm8_ids: Any,
    *,
    expected_n: int,
    name: str = "fm8_partition_ids",
) -> tuple[np.ndarray, np.ndarray]:
    """Validate 1D FM-8 partition codes (`-1` padding or legal `FM8_LEGAL_CODES` ONLY)."""
    pids = validate_strict_int64_array(fm8_ids, name, ndim=1)
    if int(pids.shape[0]) != int(expected_n):
        raise Wave3EVolStdContractError(
            f"FM8_SHAPE_MISMATCH ({name}): expected ({expected_n},), got {pids.shape}"
        )
    if pids.size > 0:
        uniq = np.unique(pids)
        for u in uniq.tolist():
            if u != FM8_PADDING_CODE and u not in FM8_LEGAL_SET:
                raise Wave3EVolStdContractError(
                    f"ILLEGAL_FM8_PARTITION_CODE ({name}): code={u} not in {FM8_LEGAL_CODES}"
                )
    legal_m = pids != FM8_PADDING_CODE
    return pids, legal_m


def _is_segment_or_reserve_gap(d_prev: int, d_cur: int, gap_reset_days: int) -> bool:
    """Unconditional gap OR Reserve (`2006..2009`) crossing check."""
    return bool(
        (d_cur - d_prev) > gap_reset_days
        or (d_prev < RESERVE_START_DAY and d_cur > RESERVE_END_DAY)
    )


def _check_origin_mat_pair_sealed(
    orig_day: int,
    mat_day: int,
    *,
    min_lag_days: int = 2,
    max_allowed_day: int = MODE_A_DEV_MAX_DAY,
) -> tuple[int, int]:
    od = validate_mode_a_day_scalar(orig_day, label="origin_day", max_allowed_day=max_allowed_day)
    md = validate_mode_a_day_scalar(mat_day, label="mat_day", max_allowed_day=max_allowed_day)
    if od < RESERVE_START_DAY and md > RESERVE_END_DAY:
        raise Wave3EVolStdSealError(f"RESERVE_SPANNING_PAIR_FORBIDDEN: {od} -> {md}")
    if (md - od) < min_lag_days:
        raise Wave3EVolStdCausalityError(
            f"MATURITY_LAG_VIOLATION: mat_day({md}) - origin_day({od}) < {min_lag_days}"
        )
    return od, md


# ---------------------------------------------------------------------------
# Exact FP64 PAVA Monotonicity & Gasthaus Continuous `CRPS_PL`
# ---------------------------------------------------------------------------


def pava_monotone_1d_fp64(row: np.ndarray) -> np.ndarray:
    """Exact Pool-Adjacent-Violators non-crossing projection on a 1D FP64 quantile vector."""
    arr = validate_strict_fp_array(row, "row", ndim=1).astype(np.float64, copy=True)
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise Wave3EVolStdContractError("NONFINITE_PAVA_1D_INPUT")
    if arr.size <= 1 or not bool(np.any(np.diff(arr) < 0.0)):
        return arr
    vals: list[float] = []
    wts: list[int] = []
    for v in arr:
        vals.append(float(v))
        wts.append(1)
        while len(vals) >= 2 and vals[-2] > vals[-1]:
            w_tot = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / float(w_tot)
            wts[-2] = w_tot
            vals.pop()
            wts.pop()
    pos = 0
    for v, w in zip(vals, wts, strict=True):
        arr[pos : pos + w] = v
        pos += w
    return arr


def pava_monotone_2d_fp64(q: np.ndarray) -> np.ndarray:
    """Exact Pool-Adjacent-Violators non-crossing projection on `(M, K)` FP64 quantiles."""
    out = validate_strict_fp_array(q, "q", ndim=2).astype(np.float64, copy=True)
    if out.size > 0 and not bool(np.all(np.isfinite(out))):
        raise Wave3EVolStdContractError("NONFINITE_PAVA_2D_INPUT")
    if out.shape[0] == 0 or out.shape[1] <= 1:
        return out
    cross = np.any(np.diff(out, axis=1) < 0.0, axis=1)
    if not bool(np.any(cross)):
        return out
    for idx in np.flatnonzero(cross):
        out[idx] = pava_monotone_1d_fp64(out[idx])
    return out


def crps_pl_exact_fp64(
    quantiles: np.ndarray,
    targets: np.ndarray,
    taus: Sequence[float] = QUANTILE_LEVELS_9,
) -> np.ndarray:
    """Exact Gasthaus (2019) continuous `CRPS_PL` (`SHARED.CRPS.PL9.V1`, `0.0` vs Wave 3E/3F)."""
    q_in = validate_strict_fp_array(quantiles, "quantiles", ndim=2)
    y_in = validate_strict_fp_array(targets, "targets", ndim=1)
    if q_in.shape[0] != y_in.shape[0]:
        raise Wave3EVolStdContractError(
            f"CRPS_SHAPE_MISMATCH: quantiles={q_in.shape}, targets={y_in.shape}"
        )
    t_arr = np.asarray(taus, dtype=np.float64)
    if (
        t_arr.ndim != 1
        or t_arr.size < 2
        or int(q_in.shape[1]) != int(t_arr.size)
        or float(t_arr[0]) <= 0.0
        or float(t_arr[-1]) >= 1.0
        or not bool(np.all(np.diff(t_arr) > 0.0))
    ):
        raise Wave3EVolStdContractError("INVALID_QUANTILE_LEVELS")
    if q_in.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)

    q = q_in.astype(np.float64, copy=False)
    y = y_in.astype(np.float64, copy=False)
    if not (bool(np.all(np.isfinite(q))) and bool(np.all(np.isfinite(y)))):
        raise Wave3EVolStdContractError("NONFINITE_CRPS_PL_INPUT")
    dt_l = float(t_arr[1] - t_arr[0])
    dt_r = float(t_arr[-1] - t_arr[-2])
    q_at_0 = q[:, 0] - ((q[:, 1] - q[:, 0]) / dt_l) * float(t_arr[0])
    q_at_1 = q[:, -1] + ((q[:, -1] - q[:, -2]) / dt_r) * (1.0 - float(t_arr[-1]))
    q_ext = np.concatenate([q_at_0[:, None], q, q_at_1[:, None]], axis=1)
    u_ext = np.concatenate([[0.0], t_arr, [1.0]])

    u0 = u_ext[:-1][None, :]
    u1 = u_ext[1:][None, :]
    du = u1 - u0
    q0 = q_ext[:, :-1]
    q1 = q_ext[:, 1:]
    dq_raw = q1 - q0
    dq_safe = np.where(dq_raw > 0.0, dq_raw, 1e-15)
    slope_raw = dq_raw / du
    slope_safe = dq_safe / du
    y_col = y[:, None]

    u_star = np.clip(u0 + (y_col - q0) / slope_safe, u0, u1)
    q_ustar = q0 + slope_raw * (u_star - u0)
    um_p = 0.5 * (u0 + u_star)
    q_ump = q0 + slope_raw * (um_p - u0)
    int_p = ((u_star - u0) / 6.0) * (
        2.0 * u0 * (y_col - q0) + 8.0 * um_p * (y_col - q_ump) + 2.0 * u_star * (y_col - q_ustar)
    )
    q_u1 = q0 + slope_raw * (u1 - u0)
    um_n = 0.5 * (u_star + u1)
    q_umn = q0 + slope_raw * (um_n - u0)
    int_n = ((u1 - u_star) / 6.0) * (
        2.0 * (1.0 - u_star) * (q_ustar - y_col)
        + 8.0 * (1.0 - um_n) * (q_umn - y_col)
        + 2.0 * (1.0 - u1) * (q_u1 - y_col)
    )
    return np.maximum(np.sum(int_p + int_n, axis=1), 0.0)


def crps_gaussian_exact_fp64(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form analytical Gaussian CRPS in FP64 (`< 1e-12` vs `scoringrules.crps_normal`)."""
    yv = validate_strict_fp_array(y, "y", ndim=1).astype(np.float64, copy=False)
    mv = validate_strict_fp_array(mu, "mu", ndim=1).astype(np.float64, copy=False)
    sv = validate_strict_fp_array(sigma, "sigma", ndim=1).astype(np.float64, copy=False)
    if not (yv.shape == mv.shape == sv.shape):
        raise Wave3EVolStdContractError("CRPS_GAUSS_SHAPE_MISMATCH")
    if bool(np.any(sv <= 0.0)) or not bool(
        np.all(np.isfinite(yv)) and np.all(np.isfinite(mv)) and np.all(np.isfinite(sv))
    ):
        raise Wave3EVolStdContractError("CRPS_GAUSS_NONFINITE_OR_NONPOSITIVE_SIGMA")
    diff = yv - mv
    abs_diff = np.abs(diff)
    tiny = (sv < 1e-300) | (abs_diff > 1e150 * sv)
    s_safe = np.where(tiny, 1.0, sv)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        z = np.where(tiny, 0.0, diff / s_safe)
        phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        cdf = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
        crps_reg = s_safe * (z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))
    return np.where(tiny, abs_diff, crps_reg)


def pl9_cdf_at_value_fp64(q9: np.ndarray, x_val: float | np.ndarray) -> np.ndarray:
    """Evaluate exact piecewise-linear CDF `F_PL9(x)` from `(M, 9)` FP64 quantiles."""
    q = validate_strict_fp_array(q9, "q9", ndim=2).astype(np.float64, copy=False)
    if q.shape[1] != 9:
        raise Wave3EVolStdContractError(f"PL9_CDF_EXPECTED_9_COLS: got {q.shape}")
    if not bool(np.all(np.isfinite(q))):
        raise Wave3EVolStdContractError("PL9_CDF_NONFINITE_QUANTILES")
    dt_l = float(QUANTILE_LEVELS_9[1] - QUANTILE_LEVELS_9[0])
    dt_r = float(QUANTILE_LEVELS_9[-1] - QUANTILE_LEVELS_9[-2])
    q_at_0 = q[:, 0] - ((q[:, 1] - q[:, 0]) / dt_l) * float(QUANTILE_LEVELS_9[0])
    q_at_1 = q[:, -1] + ((q[:, -1] - q[:, -2]) / dt_r) * (1.0 - float(QUANTILE_LEVELS_9[-1]))
    q_ext = np.concatenate([q_at_0[:, None], q, q_at_1[:, None]], axis=1)
    u_ext = np.concatenate([[0.0], QUANTILE_LEVELS_9_NP, [1.0]])

    xv = np.broadcast_to(np.asarray(x_val, dtype=np.float64), (q.shape[0],))
    if not bool(np.all(np.isfinite(xv))):
        raise Wave3EVolStdContractError("PL9_CDF_NONFINITE_XVAL")
    cdf = np.where(xv >= q_ext[:, -1], 1.0, 0.0)
    for k in range(10):
        q_lo = q_ext[:, k]
        q_hi = q_ext[:, k + 1]
        in_seg = (xv >= q_lo) & (xv < q_hi)
        dq_safe = np.where(q_hi > q_lo, q_hi - q_lo, 1.0)
        frac = np.clip((xv - q_lo) / dq_safe, 0.0, 1.0)
        cdf = np.where(in_seg, u_ext[k] + frac * (u_ext[k + 1] - u_ext[k]), cdf)
    return np.clip(cdf, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 1. `CausalHARVolScale3E`: `<= t-1` 1-Homogeneous (`0-ULP` INV-85-R2) & FM-8 Isolated
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HARVolPartitionFit3E:
    """Immutable fitted 1-homogeneous `HAR-L1` log-vol parameters for one FM-8 partition."""

    fm8_code: int
    weights_7: tuple[float, ...]
    c0_intercept: float
    n_cal_obs: int


class CausalHARVolScale3E:
    """Strictly causal `<= t-1` 1-homogeneous `HAR-L1` volatility scale estimator.

    Guarantees:
      - Literal `0-ULP` `INV-85-R2` scale homogeneity: `s(2^k * r) == 2^k * s(r)` in BOTH `fit()`
        and `predict()` via max-anchor ratio normalization (`u_j = f_j / g`).
      - Literal `0-ULP` OHLC price-scale invariance (`OHLC -> 2^k * OHLC`).
      - Literal `0-ULP` FM-8 partition isolation (independent market EWMA & independent fit per
        legal FM-8 code; foreign-partition `NaN`/`+1e9` leaves other partitions bitwise identical).
      - Unconditional Reserve (`13149..14609`) & gap resets (`> gap_reset_days`), never bridging
        `13148 -> 14610` even if `gap_reset_days` is large.
      - Strict `enabled=False` `0-ULP` passthrough returning exact `sig_arm` (preserving `-0.0`!)
        with ZERO state mutation after running all seals.
    """

    def __init__(
        self,
        *,
        family: str,
        ewma_fast_lam: float = 0.72,
        ewma_mkt_lam: float = 0.75,
        ratio_clip: float = 10.0,
        l2_reg: float = 1e-3,
        s_floor: float = 1e-6,
        gap_reset_days: int = 30,
        min_maturity_lag_days: int = 2,
        max_allowed_day: int = MODE_A_DEV_MAX_DAY,
        enabled: bool = True,
    ) -> None:
        self.family = validate_standalone_family(family)
        self.ewma_fast_lam = _require_finite_float(ewma_fast_lam, "ewma_fast_lam")
        self.ewma_mkt_lam = _require_finite_float(ewma_mkt_lam, "ewma_mkt_lam")
        if not (0.0 < self.ewma_fast_lam < 1.0) or not (0.0 < self.ewma_mkt_lam < 1.0):
            raise Wave3EVolStdContractError("EWMA_LAMBDA_OUT_OF_0_1")
        self.ratio_clip = _require_finite_float(ratio_clip, "ratio_clip")
        if self.ratio_clip <= 1.0:
            raise Wave3EVolStdContractError("RATIO_CLIP_MUST_EXCEED_1")
        self.l2_reg = _require_finite_float(l2_reg, "l2_reg")
        if self.l2_reg < 0.0:
            raise Wave3EVolStdContractError("NEGATIVE_L2_REG")
        self.s_floor = _require_finite_float(s_floor, "s_floor")
        if self.s_floor <= 0.0:
            raise Wave3EVolStdContractError("NONPOSITIVE_S_FLOOR")
        self.gap_reset_days = max(1, _require_strict_int(gap_reset_days, "gap_reset_days"))
        self.min_maturity_lag_days = _require_strict_int(
            min_maturity_lag_days, "min_maturity_lag_days"
        )
        if self.min_maturity_lag_days < 2:
            raise Wave3EVolStdCausalityError("H_O2O_REQUIRES_MIN_LAG_2")
        cap = _require_strict_int(max_allowed_day, "max_allowed_day")
        if cap > MODE_A_DEV_MAX_DAY or cap < MIN_VALID_EPOCH_DAY:
            raise Wave3EVolStdSealError(f"INVALID_MODE_A_CAP: {cap}")
        if RESERVE_START_DAY <= cap <= RESERVE_END_DAY:
            raise Wave3EVolStdSealError(f"RESERVE_MODE_A_CAP_FORBIDDEN: {cap}")
        self.max_allowed_day = cap
        self.enabled = _require_strict_bool(enabled, "enabled")

        self._fits_by_fm8: dict[int, HARVolPartitionFit3E] = {}
        self._cal_end_day: int | None = None

    @property
    def is_fitted(self) -> bool:
        return bool(self._fits_by_fm8)

    @property
    def cal_end_day(self) -> int | None:
        return self._cal_end_day

    @property
    def fits_by_fm8(self) -> dict[int, HARVolPartitionFit3E]:
        return dict(self._fits_by_fm8)

    @staticmethod
    def compute_daily_ohlc_return_var_fp64(
        *,
        open_px: np.ndarray,
        high_px: np.ndarray,
        low_px: np.ndarray,
        close_px: np.ndarray,
        days: np.ndarray,
        valid_mask: np.ndarray,
        fm8_partition_ids: np.ndarray,
        gap_reset_days: int = 30,
        max_allowed_day: int = MODE_A_DEV_MAX_DAY,
    ) -> np.ndarray:
        """Compute price-scale-invariant (`0-ULP`) daily OHLC variance proxy (Reserve-resetting)."""
        gap_d = _require_strict_int(gap_reset_days, "gap_reset_days")
        if gap_d < 1:
            raise Wave3EVolStdContractError("GAP_RESET_DAYS_MUST_BE_POSITIVE")
        op = validate_strict_fp_array(open_px, "open_px", ndim=2).astype(np.float64, copy=False)
        hi = validate_strict_fp_array(high_px, "high_px", ndim=2).astype(np.float64, copy=False)
        lo = validate_strict_fp_array(low_px, "low_px", ndim=2).astype(np.float64, copy=False)
        cl = validate_strict_fp_array(close_px, "close_px", ndim=2).astype(np.float64, copy=False)
        if not (op.shape == hi.shape == lo.shape == cl.shape):
            raise Wave3EVolStdContractError("OHLC_SHAPE_MISMATCH")
        t_len, n_assets = cl.shape
        d_arr = validate_mode_a_days_1d(
            days, "days", max_allowed_day=max_allowed_day, require_monotonic=True
        )
        if int(d_arr.shape[0]) != t_len:
            raise Wave3EVolStdContractError("OHLC_DAYS_LEN_MISMATCH")
        vm = validate_strict_bool_array(valid_mask, "valid_mask", ndim=2)
        if vm.shape != (t_len, n_assets):
            raise Wave3EVolStdContractError("OHLC_VALID_MASK_SHAPE_MISMATCH")
        _, legal_m = validate_fm8_partition_ids_1d(fm8_partition_ids, expected_n=n_assets)

        ok = vm & legal_m[None, :]
        bad_ohlc = ok & (
            (~np.isfinite(op))
            | (op <= 0.0)
            | (~np.isfinite(hi))
            | (hi <= 0.0)
            | (~np.isfinite(lo))
            | (lo <= 0.0)
            | (~np.isfinite(cl))
            | (cl <= 0.0)
            | (hi < lo)
        )
        if bool(np.any(bad_ohlc)):
            raise Wave3EVolStdContractError("NONFINITE_OR_INVALID_ACTIVE_OHLC")
        # Sanitize inactive/padding cells BEFORE log so masked NaN/<=0 never leaks!
        op_s = np.where(ok, op, 1.0)
        hi_s = np.where(ok, hi, 1.0)
        lo_s = np.where(ok, lo, 1.0)
        cl_s = np.where(ok, cl, 1.0)

        # Pure quotients hi/lo, cl/op, op[t]/cl[t-1], cl[t]/cl[t-1] are exact 0-ULP under P->2^k*P!
        log_hl = np.log(hi_s / lo_s)
        log_co = np.log(cl_s / op_s)
        gk_var = np.maximum(
            0.5 * (log_hl * log_hl) - (2.0 * math.log(2.0) - 1.0) * (log_co * log_co),
            0.0,
        )

        log_oc = np.zeros((t_len, n_assets), dtype=np.float64)
        log_cc = np.zeros((t_len, n_assets), dtype=np.float64)
        for t in range(1, t_len):
            if _is_segment_or_reserve_gap(int(d_arr[t - 1]), int(d_arr[t]), gap_d):
                continue
            both_ok = ok[t] & ok[t - 1]
            log_oc[t] = np.where(both_ok, np.log(op_s[t] / cl_s[t - 1]), 0.0)
            log_cc[t] = np.where(both_ok, np.log(cl_s[t] / cl_s[t - 1]), 0.0)

        var_raw = 0.5 * (log_oc * log_oc + gk_var) + 0.5 * (log_cc * log_cc)
        return np.where(ok, np.maximum(var_raw, 0.0), 0.0)

    def _build_causal_7scale_features(
        self,
        *,
        days: np.ndarray,
        daily_var: np.ndarray,
        sig_arm: np.ndarray,
        q_raw: np.ndarray,
        valid_mask: np.ndarray,
        fm8_ids: np.ndarray,
        legal_m: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct strictly `<= t-1` 7-scale features & `0-ULP` max-anchor ratios (FM-8)."""
        t_len, n_assets = daily_var.shape
        ok = valid_mask & legal_m[None, :]

        # Strictly sanitized positive return-scale inputs (`0.0` on masked/padding cells)
        # Causal scale-homogeneous winsorization (`dv <= (ratio_clip * sa)^2`, exact `0-ULP` 2^k!)
        sa = np.where(ok & np.isfinite(sig_arm) & (sig_arm > 0.0), sig_arm, 0.0)
        max_var = (self.ratio_clip * sa) * (self.ratio_clip * sa)
        dv_raw = np.where(ok & np.isfinite(daily_var) & (daily_var >= 0.0), daily_var, 0.0)
        dv = np.where(max_var > 0.0, np.minimum(dv_raw, max_var), dv_raw)
        q_hi = np.where(ok & np.isfinite(q_raw[:, :, 7]), q_raw[:, :, 7], 0.0)
        q_lo = np.where(ok & np.isfinite(q_raw[:, :, 1]), q_raw[:, :, 1], 0.0)
        sq = np.where(ok, np.maximum((q_hi - q_lo) / (2.0 * Z95_NORM), 0.0), 0.0)

        rv1 = np.zeros((t_len, n_assets), dtype=np.float64)
        rv5 = np.zeros((t_len, n_assets), dtype=np.float64)
        rv21 = np.zeros((t_len, n_assets), dtype=np.float64)
        ew_f = np.zeros((t_len, n_assets), dtype=np.float64)
        mkt_ew = np.zeros((t_len, n_assets), dtype=np.float64)

        lam_f = self.ewma_fast_lam
        lam_m = self.ewma_mkt_lam
        uniq_codes = sorted({int(c) for c in np.unique(fm8_ids).tolist() if c != FM8_PADDING_CODE})

        # Track segment start so 5d/21d windows & EWMAs NEVER cross Reserve or >gap_reset_days!
        seg_start = 0
        mkt_state: dict[int, float] = {c: 0.0 for c in uniq_codes}

        for t in range(t_len):
            is_gap = t == 0 or _is_segment_or_reserve_gap(
                int(days[t - 1]), int(days[t]), self.gap_reset_days
            )
            if is_gap:
                seg_start = t
                # At segment start t (no valid t-1 in segment), causal lagged OHLC is unavailable;
                # fall back strictly to causal `sa[t]^2` (preserving exact 0-ULP homogeneity!).
                v_init = sa[t] * sa[t]
                rv1[t] = v_init
                rv5[t] = v_init
                rv21[t] = v_init
                ew_f[t] = v_init
                for c in uniq_codes:
                    cm = ok[t] & (fm8_ids == c)
                    mv_c = float(np.median(v_init[cm])) if bool(np.any(cm)) else 0.0
                    mkt_state[c] = mv_c
                    mkt_ew[t, fm8_ids == c] = mv_c
            else:
                v_prev = dv[t - 1]
                # Carry forward per-asset last active variance if asset was inactive on t-1
                v_eff_prev = np.where(ok[t - 1] & (v_prev > 0.0), v_prev, ew_f[t - 1])
                rv1[t] = v_eff_prev
                s5 = max(seg_start, t - 5)
                s21 = max(seg_start, t - 21)
                w5_ok = ok[s5:t] & (dv[s5:t] > 0.0)
                cnt5 = np.sum(w5_ok, axis=0)
                sum5 = np.sum(np.where(w5_ok, dv[s5:t], 0.0), axis=0)
                rv5[t] = np.where(cnt5 > 0, sum5 / np.maximum(cnt5, 1), v_eff_prev)

                w21_ok = ok[s21:t] & (dv[s21:t] > 0.0)
                cnt21 = np.sum(w21_ok, axis=0)
                sum21 = np.sum(np.where(w21_ok, dv[s21:t], 0.0), axis=0)
                rv21[t] = np.where(cnt21 > 0, sum21 / np.maximum(cnt21, 1), v_eff_prev)

                ew_f[t] = lam_f * ew_f[t - 1] + (1.0 - lam_f) * v_eff_prev

                # Per-FM-8 strictly isolated cross-sectional market EWMA (`<= t-1` ONLY!)
                for c in uniq_codes:
                    cm_prev = ok[t - 1] & (fm8_ids == c) & (dv[t - 1] > 0.0)
                    if bool(np.any(cm_prev)):
                        m_prev = float(np.median(dv[t - 1, cm_prev]))
                        mkt_state[c] = (
                            m_prev
                            if mkt_state[c] <= 0.0
                            else (lam_m * mkt_state[c] + (1.0 - lam_m) * m_prev)
                        )
                    mkt_ew[t, fm8_ids == c] = mkt_state[c]

        # 7 positive causal return scales `[T, N, 7]` — all 1-homogeneous (`0-ULP` under 2^k!)
        scales_7 = np.stack(
            [
                np.sqrt(np.maximum(rv1, 0.0)),
                np.sqrt(np.maximum(rv5, 0.0)),
                np.sqrt(np.maximum(rv21, 0.0)),
                np.sqrt(np.maximum(ew_f, 0.0)),
                np.sqrt(np.maximum(mkt_ew, 0.0)),
                sa,
                sq,
            ],
            axis=-1,
        )
        # Exact `0-ULP` max-anchor reference scale `g[t, i] = max_j scales_7[t, i, j]`
        g_anchor = np.max(scales_7, axis=-1)  # [T, N]
        g_safe = np.where(g_anchor > 0.0, g_anchor, 1.0)
        # Dimensionless ratios `u_j = scales_7 / g_anchor` in `(0, 1]` -> BIT-IDENTICAL under 2^k!
        u_raw = scales_7 / g_safe[:, :, None]
        inv_clip = 1.0 / self.ratio_clip
        u_clipped = np.where(u_raw > 0.0, np.clip(u_raw, inv_clip, self.ratio_clip), inv_clip)
        log_u = np.log(u_clipped)
        return g_anchor, log_u

    def fit(
        self,
        *,
        days: np.ndarray,
        mat_days: np.ndarray,
        cal_end_day: int,
        daily_var: np.ndarray,
        sig_arm: np.ndarray,
        q_raw: np.ndarray,
        y: np.ndarray,
        mu: np.ndarray,
        valid_mask: np.ndarray,
        fm8_partition_ids: np.ndarray,
    ) -> dict[int, HARVolPartitionFit3E]:
        """Fit per-FM-8 1-homogeneous `HAR-L1` weights strictly on matured `CAL <= cal_end_day`."""
        d_arr = validate_mode_a_days_1d(
            days, "days", max_allowed_day=self.max_allowed_day, require_monotonic=True
        )
        m_arr = validate_mode_a_days_1d(
            mat_days,
            "mat_days",
            max_allowed_day=self.max_allowed_day,
            require_monotonic=False,
        )
        if d_arr.shape != m_arr.shape:
            raise Wave3EVolStdContractError("DAYS_MAT_DAYS_SHAPE_MISMATCH")
        c_end = validate_mode_a_day_scalar(
            cal_end_day, label="cal_end_day", max_allowed_day=self.max_allowed_day
        )
        for t in range(int(d_arr.size)):
            dt, md_t = int(d_arr[t]), int(m_arr[t])
            if dt < RESERVE_START_DAY and md_t > RESERVE_END_DAY:
                raise Wave3EVolStdSealError(f"RESERVE_SPANNING_PAIR_FORBIDDEN: {dt} -> {md_t}")
            if md_t < dt:
                raise Wave3EVolStdCausalityError(f"MAT_DAY_BEFORE_ORIGIN_DAY: {md_t} < {dt}")
            if dt <= c_end:
                _check_origin_mat_pair_sealed(
                    dt,
                    md_t,
                    min_lag_days=self.min_maturity_lag_days,
                    max_allowed_day=self.max_allowed_day,
                )

        dv_in = validate_strict_fp_array(daily_var, "daily_var", ndim=2)
        sa_in = validate_strict_fp_array(sig_arm, "sig_arm", ndim=2)
        qr_in = validate_strict_fp_array(q_raw, "q_raw", ndim=3)
        y_in = validate_strict_fp_array(y, "y", ndim=2)
        mu_in = validate_strict_fp_array(mu, "mu", ndim=2)
        t_len, n_assets = dv_in.shape
        if not (
            sa_in.shape == (t_len, n_assets)
            and y_in.shape == (t_len, n_assets)
            and mu_in.shape == (t_len, n_assets)
            and qr_in.shape == (t_len, n_assets, 9)
            and int(d_arr.shape[0]) == t_len
        ):
            raise Wave3EVolStdContractError("HAR_VOL_FIT_SHAPE_MISMATCH")
        vm = validate_strict_bool_array(valid_mask, "valid_mask", ndim=2)
        if vm.shape != (t_len, n_assets):
            raise Wave3EVolStdContractError("HAR_VOL_VALID_MASK_SHAPE_MISMATCH")
        pids, legal_m = validate_fm8_partition_ids_1d(fm8_partition_ids, expected_n=n_assets)

        ok_all = vm & legal_m[None, :]
        if bool(
            np.any(
                ok_all
                & (
                    (~np.isfinite(dv_in))
                    | (dv_in < 0.0)
                    | (~np.isfinite(sa_in))
                    | (sa_in <= 0.0)
                    | (~np.isfinite(mu_in))
                    | (~np.all(np.isfinite(qr_in), axis=-1))
                )
            )
        ):
            raise Wave3EVolStdContractError("NONFINITE_OR_INVALID_ACTIVE_INPUT_IN_HAR_FIT")

        cal_row_m = (d_arr <= c_end) & (m_arr <= c_end)
        cal_ok = cal_row_m[:, None] & ok_all
        if bool(np.any(cal_ok & (~np.isfinite(y_in)))):
            raise Wave3EVolStdContractError("NONFINITE_ACTIVE_CAL_TARGET_IN_HAR_FIT")

        if not self.enabled:
            return {}

        g_anchor, log_u = self._build_causal_7scale_features(
            days=d_arr,
            daily_var=dv_in.astype(np.float64, copy=False),
            sig_arm=sa_in.astype(np.float64, copy=False),
            q_raw=qr_in.astype(np.float64, copy=False),
            valid_mask=vm,
            fm8_ids=pids,
            legal_m=legal_m,
        )
        y64 = y_in.astype(np.float64, copy=False)
        mu64 = mu_in.astype(np.float64, copy=False)

        new_fits: dict[int, HARVolPartitionFit3E] = {}
        uniq_codes = sorted({int(c) for c in np.unique(pids).tolist() if c != FM8_PADDING_CODE})
        for code in uniq_codes:
            pm = cal_ok & (pids == code)[None, :] & (g_anchor > 0.0)
            n_obs = int(np.sum(pm))
            if n_obs < 16:
                new_fits[code] = HARVolPartitionFit3E(
                    fm8_code=code,
                    weights_7=(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
                    c0_intercept=0.0,
                    n_cal_obs=n_obs,
                )
                continue

            x_p = log_u[pm]  # [M, 7] dimensionless, bit-identical under 2^k!
            # Dimensionless residual `|y - mu| / g_anchor` -> BIT-IDENTICAL under 2^k!
            ae_norm = np.abs(y64[pm] - mu64[pm]) / g_anchor[pm]
            n_f = float(n_obs)
            l2_r = self.l2_reg

            def _obj_grad(
                params: np.ndarray,
                *,
                _x: np.ndarray = x_p,
                _ae: np.ndarray = ae_norm,
                _nf: float = n_f,
                _l2: float = l2_r,
            ) -> tuple[float, np.ndarray]:
                rw = params[:7]
                c0 = float(params[7])
                ex = np.exp(rw - float(np.max(rw)))
                w = ex / float(np.sum(ex))
                # Dimensionless log multiplier `ell = c0 + x @ w` (no log(g) constant -> 0-ULP!)
                ell = np.clip(c0 + _x @ w, -8.0, 4.0)
                mult = np.exp(ell)
                ratio = _ae / mult
                val = float(np.mean(ell + ratio) + _l2 * float(np.sum(rw * rw)))
                d_ell = (1.0 - ratio) / _nf
                g_c0 = float(np.sum(d_ell))
                g_w = _x.T @ d_ell
                g_rw = w * (g_w - float(np.dot(w, g_w))) + 2.0 * _l2 * rw
                return val, np.concatenate([g_rw, np.array([g_c0], dtype=np.float64)])

            res = minimize(_obj_grad, np.zeros(8, dtype=np.float64), jac=True, method="BFGS")
            rw_opt = res.x[:7]
            w_opt = np.exp(rw_opt - float(np.max(rw_opt)))
            w_opt = w_opt / float(np.sum(w_opt))
            c0_opt = float(np.clip(res.x[7], -6.0, 3.0))
            new_fits[code] = HARVolPartitionFit3E(
                fm8_code=code,
                weights_7=tuple(float(v) for v in w_opt),
                c0_intercept=c0_opt,
                n_cal_obs=n_obs,
            )

        self._fits_by_fm8 = new_fits
        self._cal_end_day = c_end
        return dict(self._fits_by_fm8)

    def predict(
        self,
        *,
        days: np.ndarray,
        daily_var: np.ndarray,
        sig_arm: np.ndarray,
        q_raw: np.ndarray,
        valid_mask: np.ndarray,
        fm8_partition_ids: np.ndarray,
    ) -> np.ndarray:
        """Emit strictly causal `<= t-1` 1-homogeneous vol scale (or `0-ULP` passthrough OFF)."""
        d_arr = validate_mode_a_days_1d(
            days, "days", max_allowed_day=self.max_allowed_day, require_monotonic=True
        )
        dv_in = validate_strict_fp_array(daily_var, "daily_var", ndim=2)
        sa_in = validate_strict_fp_array(sig_arm, "sig_arm", ndim=2)
        qr_in = validate_strict_fp_array(q_raw, "q_raw", ndim=3)
        t_len, n_assets = dv_in.shape
        if not (
            sa_in.shape == (t_len, n_assets)
            and qr_in.shape == (t_len, n_assets, 9)
            and int(d_arr.shape[0]) == t_len
        ):
            raise Wave3EVolStdContractError("HAR_VOL_PREDICT_SHAPE_MISMATCH")
        vm = validate_strict_bool_array(valid_mask, "valid_mask", ndim=2)
        if vm.shape != (t_len, n_assets):
            raise Wave3EVolStdContractError("HAR_VOL_VALID_MASK_SHAPE_MISMATCH")
        pids, legal_m = validate_fm8_partition_ids_1d(fm8_partition_ids, expected_n=n_assets)

        ok_all = vm & legal_m[None, :]
        if bool(
            np.any(
                ok_all
                & (
                    (~np.isfinite(dv_in))
                    | (dv_in < 0.0)
                    | (~np.isfinite(sa_in))
                    | (sa_in <= 0.0)
                    | (~np.all(np.isfinite(qr_in), axis=-1))
                )
            )
        ):
            raise Wave3EVolStdContractError("NONFINITE_OR_INVALID_ACTIVE_INPUT_IN_HAR_PREDICT")

        if not self.enabled:
            return sa_in.copy()
        if not self._fits_by_fm8:
            raise Wave3EVolStdContractError("HAR_VOL_PREDICT_BEFORE_FIT")

        g_anchor, log_u = self._build_causal_7scale_features(
            days=d_arr,
            daily_var=dv_in.astype(np.float64, copy=False),
            sig_arm=sa_in.astype(np.float64, copy=False),
            q_raw=qr_in.astype(np.float64, copy=False),
            valid_mask=vm,
            fm8_ids=pids,
            legal_m=legal_m,
        )
        out = sa_in.astype(np.float64, copy=True)
        uniq_codes = sorted({int(c) for c in np.unique(pids).tolist() if c != FM8_PADDING_CODE})
        for code in uniq_codes:
            col_m = pids == code
            fit_p = self._fits_by_fm8.get(code)
            if fit_p is None:
                continue
            w_vec = np.asarray(fit_p.weights_7, dtype=np.float64)
            ell = np.clip(
                fit_p.c0_intercept + np.tensordot(log_u[:, col_m, :], w_vec, axes=([-1], [0])),
                -8.0,
                4.0,
            )
            mult = np.exp(ell)
            g_sub = g_anchor[:, col_m]
            # Exact `0-ULP` exponent shift under `g_sub -> 2^k * g_sub`!
            pred_sub = np.where(g_sub > 0.0, g_sub * mult, self.s_floor)
            ok_sub = vm[:, col_m]
            out[:, col_m] = np.where(ok_sub, pred_sub, sa_in[:, col_m])
        with np.errstate(over="ignore", invalid="ignore"):
            out_typed = out.astype(sa_in.dtype, copy=False)
        if bool(np.any(ok_all & ((~np.isfinite(out_typed)) | (out_typed <= 0.0)))):
            raise FloatingPointError("HAR_VOL_PREDICT_DTYPE_OVERFLOW_OR_UNDERFLOW")
        return out_typed


# ---------------------------------------------------------------------------
# 2. `VolStdMultiplicativeDtACI3E`: Valid-Only, SEAL-04 & FM-8 Isolated Lag-2 DtACI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalStandardizedGridFit3E:
    """Immutable `CAL`-fitted standardized quantile grid for one FM-8 partition."""

    fm8_code: int
    qz_core_9: tuple[float, ...]
    qz_tail_9: tuple[float, ...]
    best_cal_w_hyb: float
    n_cal_core: int
    n_cal_tail: int


@dataclass
class _PendingVolStdRecord:
    origin_day: int
    mat_day: int
    origin_session_idx: int
    mat_session_idx: int
    asset_ids: np.ndarray
    valid_mask: np.ndarray
    is_core: np.ndarray
    fm8_ids: np.ndarray
    mu_a: np.ndarray
    scale_eff: np.ndarray
    z_local_9: np.ndarray
    d_core_snap: dict[int, np.ndarray]
    d_core_mix_snap: dict[int, float]
    d_tail_snap: dict[int, np.ndarray]


class VolStdMultiplicativeDtACI3E:
    """Valid-only, `SEAL-04` & `FM-8` isolated multiplicative log-scale `Lag-2 DtACI`.

    Directly cures BOTH `#1502` failure modes:
      1. Strictly filters updates by `valid_mask & (fm8 != -1) & isfinite` (`0` zero-padding
         contamination on Tail/Core cohorts!).
      2. Eliminates lag-2 market-factor location chasing (`q_50` anchored to `mu_a`, updating a
         single multiplicative log-scale `kappa = exp(delta)` per cohort via Gibbs-Candes `K=5`
         `DtACI` on exact 90% central miscoverage and scale-normalized `CRPS_PL / scale_s`).
    """

    def __init__(
        self,
        *,
        family: str,
        gamma_grid: Sequence[float] = DTACI_GAMMA_GRID_VS_5,
        eta_meta: float = 6.0,
        sigma_fade: float = 0.02,
        alpha_target: float = 0.10,
        delta_lo: float = -0.35,
        delta_hi: float = 0.45,
        eb_tail_prior_n: float = 500.0,
        s_floor: float = 1e-6,
        min_maturity_lag_days: int = 2,
        min_maturity_lag_sessions: int = 2,
        gap_reset_days: int = 30,
        max_allowed_day: int = MODE_A_DEV_MAX_DAY,
        enabled: bool = True,
    ) -> None:
        self.family = validate_standalone_family(family)
        gammas = tuple(_require_finite_float(g, "gamma") for g in gamma_grid)
        if not gammas or any(g <= 0.0 for g in gammas):
            raise Wave3EVolStdContractError("GAMMA_GRID_MUST_BE_POSITIVE_FINITE")
        self.gamma_grid = np.asarray(gammas, dtype=np.float64)
        self.n_experts = int(self.gamma_grid.size)
        self.eta_meta = _require_finite_float(eta_meta, "eta_meta")
        self.sigma_fade = _require_finite_float(sigma_fade, "sigma_fade")
        self.alpha_target = _require_finite_float(alpha_target, "alpha_target")
        self.delta_lo = _require_finite_float(delta_lo, "delta_lo")
        self.delta_hi = _require_finite_float(delta_hi, "delta_hi")
        self.eb_tail_prior_n = _require_finite_float(eb_tail_prior_n, "eb_tail_prior_n")
        self.s_floor = _require_finite_float(s_floor, "s_floor")
        if (
            self.eta_meta <= 0.0
            or not (0.0 <= self.sigma_fade < 1.0)
            or not (0.0 < self.alpha_target < 1.0)
            or self.delta_lo >= self.delta_hi
            or self.eb_tail_prior_n < 0.0
            or self.s_floor <= 0.0
        ):
            raise Wave3EVolStdContractError("INVALID_VOL_STD_DTACI_HYPERPARAMS")

        lag_d = _require_strict_int(min_maturity_lag_days, "min_maturity_lag_days")
        lag_s = _require_strict_int(min_maturity_lag_sessions, "min_maturity_lag_sessions")
        if lag_d < 2 or lag_s < 2:
            raise Wave3EVolStdCausalityError("H_O2O_REQUIRES_LAG_2_DAYS_AND_SESSIONS")
        self.min_maturity_lag_days = lag_d
        self.min_maturity_lag_sessions = lag_s
        self.gap_reset_days = max(1, _require_strict_int(gap_reset_days, "gap_reset_days"))
        cap = _require_strict_int(max_allowed_day, "max_allowed_day")
        if cap > MODE_A_DEV_MAX_DAY or cap < MIN_VALID_EPOCH_DAY:
            raise Wave3EVolStdSealError(f"INVALID_MODE_A_CAP: {cap}")
        if RESERVE_START_DAY <= cap <= RESERVE_END_DAY:
            raise Wave3EVolStdSealError(f"RESERVE_MODE_A_CAP_FORBIDDEN: {cap}")
        self.max_allowed_day = cap
        self.enabled = _require_strict_bool(enabled, "enabled")

        # Per-FM-8 `CAL`-fitted base quantile shapes & blend weights
        self._grid_by_fm8: dict[int, CalStandardizedGridFit3E] = {}
        self._cal_end_day: int | None = None

        # Per-FM-8 & `SEAL-04` Core/Tail isolated online expert states
        self._d_core: dict[int, np.ndarray] = {}
        self._d_tail: dict[int, np.ndarray] = {}
        self._w_core: dict[int, np.ndarray] = {}
        self._w_tail: dict[int, np.ndarray] = {}

        self._ring: deque[_PendingVolStdRecord] = deque()
        self._seen_origin_days: set[int] = set()
        self._last_day: int | None = None
        self._session_idx: int = -1

        self.n_registered: int = 0
        self.n_updated: int = 0
        self.n_updates_core: int = 0
        self.n_updates_tail: int = 0
        self.n_flushed: int = 0

    def _ensure_partition_state(
        self,
        code: int,
        d_c: dict[int, np.ndarray],
        d_t: dict[int, np.ndarray],
        w_c: dict[int, np.ndarray],
        w_t: dict[int, np.ndarray],
    ) -> None:
        if code not in d_c:
            d_c[code] = np.zeros((self.n_experts,), dtype=np.float64)
            d_t[code] = np.zeros((self.n_experts,), dtype=np.float64)
            w_c[code] = np.full((self.n_experts,), 1.0 / float(self.n_experts), dtype=np.float64)
            w_t[code] = np.full((self.n_experts,), 1.0 / float(self.n_experts), dtype=np.float64)

    def reset_stream_state(self) -> int:
        """Flush pending ring and reset all online log-scale experts & simplex weights."""
        flushed = len(self._ring)
        self._ring.clear()
        self._seen_origin_days.clear()
        self._session_idx = -1
        for code in list(self._d_core.keys()):
            self._d_core[code].fill(0.0)
            self._d_tail[code].fill(0.0)
            self._w_core[code].fill(1.0 / float(self.n_experts))
            self._w_tail[code].fill(1.0 / float(self.n_experts))
        self.n_flushed += flushed
        return flushed

    def fit_cal_standardized_grid(
        self,
        *,
        days: np.ndarray,
        mat_days: np.ndarray,
        cal_end_day: int,
        y: np.ndarray,
        mu: np.ndarray,
        q_raw: np.ndarray,
        scale_s: np.ndarray,
        valid_mask: np.ndarray,
        is_core: np.ndarray,
        fm8_partition_ids: np.ndarray,
    ) -> dict[int, CalStandardizedGridFit3E]:
        """Fit per-FM-8 centered standardized quantile shapes & `w_hyb` strictly on `CAL`."""
        d_arr = validate_mode_a_days_1d(
            days, "days", max_allowed_day=self.max_allowed_day, require_monotonic=True
        )
        m_arr = validate_mode_a_days_1d(
            mat_days,
            "mat_days",
            max_allowed_day=self.max_allowed_day,
            require_monotonic=False,
        )
        if d_arr.shape != m_arr.shape:
            raise Wave3EVolStdContractError("DAYS_MAT_DAYS_SHAPE_MISMATCH")
        c_end = validate_mode_a_day_scalar(
            cal_end_day, label="cal_end_day", max_allowed_day=self.max_allowed_day
        )
        for t in range(int(d_arr.size)):
            dt, md_t = int(d_arr[t]), int(m_arr[t])
            if dt < RESERVE_START_DAY and md_t > RESERVE_END_DAY:
                raise Wave3EVolStdSealError(f"RESERVE_SPANNING_PAIR_FORBIDDEN: {dt} -> {md_t}")
            if md_t < dt:
                raise Wave3EVolStdCausalityError(f"MAT_DAY_BEFORE_ORIGIN_DAY: {md_t} < {dt}")
            if dt <= c_end:
                _check_origin_mat_pair_sealed(
                    dt,
                    md_t,
                    min_lag_days=self.min_maturity_lag_days,
                    max_allowed_day=self.max_allowed_day,
                )

        y_in = validate_strict_fp_array(y, "y", ndim=2)
        mu_in = validate_strict_fp_array(mu, "mu", ndim=2)
        qr_in = validate_strict_fp_array(q_raw, "q_raw", ndim=3)
        s_in = validate_strict_fp_array(scale_s, "scale_s", ndim=2)
        t_len, n_assets = y_in.shape
        if not (
            mu_in.shape == (t_len, n_assets)
            and s_in.shape == (t_len, n_assets)
            and qr_in.shape == (t_len, n_assets, 9)
            and int(d_arr.shape[0]) == t_len
        ):
            raise Wave3EVolStdContractError("CAL_GRID_FIT_SHAPE_MISMATCH")
        vm = validate_strict_bool_array(valid_mask, "valid_mask", ndim=2)
        if vm.shape != (t_len, n_assets):
            raise Wave3EVolStdContractError("CAL_GRID_VALID_MASK_SHAPE_MISMATCH")
        core_m = validate_strict_bool_array(is_core, "is_core", ndim=1)
        if int(core_m.shape[0]) != n_assets:
            raise Wave3EVolStdContractError("CAL_GRID_IS_CORE_SHAPE_MISMATCH")
        pids, legal_m = validate_fm8_partition_ids_1d(fm8_partition_ids, expected_n=n_assets)

        cal_rows = (d_arr <= c_end) & (m_arr <= c_end)
        cal_ok = cal_rows[:, None] & vm & legal_m[None, :]
        if bool(
            np.any(
                cal_ok
                & (
                    (~np.isfinite(y_in))
                    | (~np.isfinite(mu_in))
                    | (~np.isfinite(s_in))
                    | (s_in <= 0.0)
                    | (~np.all(np.isfinite(qr_in), axis=-1))
                )
            )
        ):
            raise Wave3EVolStdContractError("NONFINITE_ACTIVE_CAL_INPUT_IN_GRID_FIT")

        if not self.enabled:
            return {}

        y64 = y_in.astype(np.float64, copy=False)
        mu64 = mu_in.astype(np.float64, copy=False)
        qr64 = qr_in.astype(np.float64, copy=False)
        s64 = s_in.astype(np.float64, copy=False)
        std_norm_q9 = norm.ppf(QUANTILE_LEVELS_9_NP)

        new_grids: dict[int, CalStandardizedGridFit3E] = {}
        uniq_codes = sorted({int(c) for c in np.unique(pids).tolist() if c != FM8_PADDING_CODE})
        for code in uniq_codes:
            pm = cal_ok & (pids == code)[None, :]
            mc = pm & core_m[None, :]
            mt = pm & (~core_m[None, :])
            n_c = int(np.sum(mc))
            n_t = int(np.sum(mt))

            # Strictly SEAL-04 isolated: Core shape uses ONLY Core rows!
            if n_c >= 20:
                z_c = (y64[mc] - mu64[mc]) / s64[mc]
                qz_c = np.quantile(z_c, QUANTILE_LEVELS_9_NP)
                qz_c = pava_monotone_1d_fp64(qz_c - qz_c[4])
            else:
                qz_c = std_norm_q9.copy()

            # Tail shape shrinks empirically toward Core prior (never modifies Core!)
            if n_t >= 50:
                z_t = (y64[mt] - mu64[mt]) / s64[mt]
                qz_t_emp = np.quantile(z_t, QUANTILE_LEVELS_9_NP)
                qz_t_emp = pava_monotone_1d_fp64(qz_t_emp - qz_t_emp[4])
                a_sh = float(n_t) / float(n_t + self.eb_tail_prior_n)
                qz_t = pava_monotone_1d_fp64(a_sh * qz_t_emp + (1.0 - a_sh) * qz_c)
            else:
                qz_t = qz_c.copy()

            # Select `w_hyb` strictly on `CAL Core` in dimensionless `z`-space (`0-ULP` INV-85-R2!)
            best_w = 0.0
            if n_c >= 20:
                s_cv = s64[mc]
                qr_cv = qr64[mc]
                z90_h = 0.5 * (float(qz_c[7]) - float(qz_c[1]))
                raw_h_raw = 0.5 * (qr_cv[:, 7:8] - qr_cv[:, 1:2])
                raw_h = np.where(raw_h_raw > 0.0, raw_h_raw, s_cv[:, None])
                z_sh_cv = (qr_cv - qr_cv[:, 4:5]) / raw_h
                z_loc_cv = z90_h * z_sh_cv
                s_sum = float(np.sum(s_cv))
                best_crps = float("inf")
                for w_try in (0.0, 0.25, 0.50, 0.75):
                    z_try = pava_monotone_2d_fp64((1.0 - w_try) * qz_c[None, :] + w_try * z_loc_cv)
                    z_try = z_try - z_try[:, 4:5]
                    c_try = float(np.sum(s_cv * crps_pl_exact_fp64(z_try, z_c)) / s_sum)
                    if c_try < best_crps - 1e-15:
                        best_crps = c_try
                        best_w = w_try

            new_grids[code] = CalStandardizedGridFit3E(
                fm8_code=code,
                qz_core_9=tuple(float(v) for v in qz_c),
                qz_tail_9=tuple(float(v) for v in qz_t),
                best_cal_w_hyb=best_w,
                n_cal_core=n_c,
                n_cal_tail=n_t,
            )

        self._grid_by_fm8 = new_grids
        self._cal_end_day = c_end
        return dict(self._grid_by_fm8)

    def _compute_z_local_row(
        self,
        *,
        q_raw_row: np.ndarray,
        scale_row: np.ndarray,
        is_core: np.ndarray,
        fm8_ids: np.ndarray,
        valid_ok: np.ndarray,
    ) -> np.ndarray:
        """Compute centered, strictly monotone standardized quantile shape `[N, 9]`."""
        n_assets = int(q_raw_row.shape[0])
        std_norm_q9 = norm.ppf(QUANTILE_LEVELS_9_NP)
        z_local = np.broadcast_to(std_norm_q9[None, :], (n_assets, 9)).copy()

        uniq_codes = sorted({int(c) for c in np.unique(fm8_ids).tolist() if c != FM8_PADDING_CODE})
        for code in uniq_codes:
            pm = valid_ok & (fm8_ids == code)
            if not bool(np.any(pm)):
                continue
            gf = self._grid_by_fm8.get(code)
            if gf is None:
                qz_c = std_norm_q9
                qz_t = std_norm_q9
                w_hyb = 0.0
            else:
                qz_c = np.asarray(gf.qz_core_9, dtype=np.float64)
                qz_t = np.asarray(gf.qz_tail_9, dtype=np.float64)
                w_hyb = gf.best_cal_w_hyb

            idx_p = np.flatnonzero(pm)
            qz_emp = np.where(is_core[idx_p, None], qz_c[None, :], qz_t[None, :])
            if w_hyb > 0.0:
                qr_p = q_raw_row[idx_p]
                z90_h = 0.5 * (qz_emp[:, 7:8] - qz_emp[:, 1:2])
                raw_h_raw = 0.5 * (qr_p[:, 7:8] - qr_p[:, 1:2])
                raw_h = np.where(raw_h_raw > 0.0, raw_h_raw, scale_row[idx_p, None])
                z_raw = z90_h * ((qr_p - qr_p[:, 4:5]) / raw_h)
                z_blend = pava_monotone_2d_fp64((1.0 - w_hyb) * qz_emp + w_hyb * z_raw)
                z_local[idx_p] = z_blend - z_blend[:, 4:5]
            else:
                z_local[idx_p] = qz_emp
        return z_local

    def _preview_advance_day(
        self,
        d: int,
        *,
        is_segment_start: bool,
        explicit_session_idx: int | None,
    ) -> tuple[bool, int]:
        seg = _require_strict_bool(is_segment_start, "is_segment_start")
        if self._last_day is not None and d < self._last_day:
            raise Wave3EVolStdCausalityError(
                f"NON_MONOTONIC_STREAM_DAY: cur={d} < last={self._last_day}"
            )
        gap = bool(
            seg
            or (
                self._last_day is not None
                and _is_segment_or_reserve_gap(self._last_day, d, self.gap_reset_days)
            )
        )
        base_s = -1 if gap else self._session_idx
        if explicit_session_idx is not None:
            s_i = _require_strict_int(explicit_session_idx, "session_idx")
            if s_i < 0:
                raise Wave3EVolStdCausalityError(f"NEGATIVE_SESSION_IDX: {s_i}")
            if not gap and self._session_idx >= 0 and self._last_day is not None:
                if d > self._last_day and s_i <= self._session_idx:
                    raise Wave3EVolStdCausalityError("NON_INCREASING_SESSION_IDX")
                if d == self._last_day and s_i != self._session_idx:
                    raise Wave3EVolStdCausalityError("SAME_DAY_SESSION_IDX_MISMATCH")
                if (s_i - self._session_idx) > (d - self._last_day):
                    raise Wave3EVolStdCausalityError("SESSION_DAY_INCOHERENT")
            nxt_s = s_i
        elif gap or self._last_day is None or d > self._last_day:
            nxt_s = base_s + 1
        else:
            nxt_s = self._session_idx
        return gap, nxt_s

    def issue_and_register(
        self,
        *,
        cur_day: int,
        mat_day: int,
        q_base_9: np.ndarray,
        mu_a: np.ndarray,
        scale_s: np.ndarray,
        asset_ids: np.ndarray,
        valid_mask: np.ndarray,
        is_core: np.ndarray,
        fm8_partition_ids: np.ndarray,
        origin_session_idx: int | None = None,
        mat_session_idx: int | None = None,
        is_segment_start: bool = False,
    ) -> dict[str, Any]:
        """Issue causal calibrated 9-quantiles (or `-0.0` `0-ULP` OFF passthrough) & register."""
        d, md = _check_origin_mat_pair_sealed(
            cur_day,
            mat_day,
            min_lag_days=self.min_maturity_lag_days,
            max_allowed_day=self.max_allowed_day,
        )
        will_gap, o_s = self._preview_advance_day(
            d,
            is_segment_start=is_segment_start,
            explicit_session_idx=origin_session_idx,
        )
        m_s = (
            _require_strict_int(mat_session_idx, "mat_session_idx")
            if mat_session_idx is not None
            else (o_s + self.min_maturity_lag_sessions)
        )
        if (m_s - o_s) < self.min_maturity_lag_sessions:
            raise Wave3EVolStdCausalityError(
                f"SESSION_LAG_VIOLATION: {m_s} - {o_s} < {self.min_maturity_lag_sessions}"
            )
        if (m_s - o_s) > (md - d):
            raise Wave3EVolStdCausalityError("MAT_SESSION_EXCEEDS_CALENDAR_SPAN")

        q_in = validate_strict_fp_array(q_base_9, "q_base_9", ndim=2)
        if int(q_in.shape[1]) != 9:
            raise Wave3EVolStdContractError(f"EXPECTED_9_QUANTILES: got {q_in.shape}")
        n = int(q_in.shape[0])
        mu_in = validate_strict_fp_array(mu_a, "mu_a", ndim=1)
        s_in = validate_strict_fp_array(scale_s, "scale_s", ndim=1)
        aids = validate_strict_int64_array(asset_ids, "asset_ids", ndim=1)
        vm = validate_strict_bool_array(valid_mask, "valid_mask", ndim=1)
        core_m = validate_strict_bool_array(is_core, "is_core", ndim=1)
        pids, legal_m = validate_fm8_partition_ids_1d(fm8_partition_ids, expected_n=n)
        if not (
            mu_in.shape == (n,)
            and s_in.shape == (n,)
            and aids.shape == (n,)
            and vm.shape == (n,)
            and core_m.shape == (n,)
        ):
            raise Wave3EVolStdContractError("ISSUE_INPUT_SHAPE_MISMATCH")
        if np.unique(aids).size != aids.size:
            raise Wave3EVolStdContractError(f"DUPLICATE_ASSET_IDS at day={d}")

        ok = vm & legal_m
        if bool(
            np.any(
                ok
                & (
                    (~np.isfinite(mu_in))
                    | (~np.isfinite(s_in))
                    | (s_in <= 0.0)
                    | (~np.all(np.isfinite(q_in), axis=-1))
                )
            )
        ):
            raise Wave3EVolStdContractError("NONFINITE_ACTIVE_ROW_IN_ISSUE")

        if not self.enabled:
            return {
                "quantiles_9": q_in.copy(),
                "enabled": False,
                "registered": False,
                "kappa_by_fm8": {},
            }
        if n == 0:
            return {
                "quantiles_9": q_in.copy(),
                "enabled": True,
                "registered": False,
                "kappa_by_fm8": {},
            }

        if not will_gap and d in self._seen_origin_days:
            raise Wave3EVolStdCausalityError(f"DUPLICATE_ORIGIN_DAY: {d}")
        if not will_gap and self._ring and md < self._ring[-1].mat_day:
            raise Wave3EVolStdCausalityError("NON_MONOTONIC_MAT_DAY")

        # Pure computation on snapshots BEFORE mutating state (transactional atomicity!)
        mu64 = np.where(ok, mu_in.astype(np.float64, copy=False), 0.0)
        s64 = np.where(
            ok,
            np.where(
                s_in.astype(np.float64, copy=False) > 0.0,
                s_in.astype(np.float64, copy=False),
                self.s_floor,
            ),
            1.0,
        )
        q64 = np.where(ok[:, None], q_in.astype(np.float64, copy=False), 0.0)
        z_local = self._compute_z_local_row(
            q_raw_row=q64, scale_row=s64, is_core=core_m, fm8_ids=pids, valid_ok=ok
        )

        uniq_codes = sorted({int(c) for c in np.unique(pids[ok]).tolist()})
        d_c_tmp = {} if will_gap else {k: v.copy() for k, v in self._d_core.items()}
        d_t_tmp = {} if will_gap else {k: v.copy() for k, v in self._d_tail.items()}
        w_c_tmp = {} if will_gap else {k: v.copy() for k, v in self._w_core.items()}
        w_t_tmp = {} if will_gap else {k: v.copy() for k, v in self._w_tail.items()}
        for code in uniq_codes:
            self._ensure_partition_state(code, d_c_tmp, d_t_tmp, w_c_tmp, w_t_tmp)

        d_c_mix: dict[int, float] = {}
        kappa_diag: dict[int, dict[str, float]] = {}
        q_out = q_in.astype(np.float64, copy=True)

        for code in uniq_codes:
            dc_m = float(np.dot(w_c_tmp[code], d_c_tmp[code]))
            dt_m = float(np.dot(w_t_tmp[code], d_t_tmp[code]))
            d_c_mix[code] = dc_m
            k_c = math.exp(dc_m)
            k_t = math.exp(dc_m + dt_m)
            kappa_diag[code] = {"core": k_c, "tail": k_t}

            pm = ok & (pids == code)
            idx_p = np.flatnonzero(pm)
            kap_p = np.where(core_m[idx_p], k_c, k_t)
            q_cal_p = pava_monotone_2d_fp64(
                mu64[idx_p, None] + (kap_p * s64[idx_p])[:, None] * z_local[idx_p]
            )
            q_out[idx_p] = q_cal_p

        with np.errstate(over="ignore", invalid="ignore"):
            q_out_typed = q_out.astype(q_in.dtype, copy=False)
        if bool(np.any(ok & (~np.all(np.isfinite(q_out_typed), axis=-1)))):
            raise FloatingPointError("VOL_STD_DTACI_EMISSION_OVERFLOW")

        # Commit clock, state & ring ONLY after all checks & math succeeded!
        if will_gap:
            self.reset_stream_state()
        self._last_day = d
        self._session_idx = o_s
        self._seen_origin_days.add(d)
        self._d_core = d_c_tmp
        self._d_tail = d_t_tmp
        self._w_core = w_c_tmp
        self._w_tail = w_t_tmp
        self._ring.append(
            _PendingVolStdRecord(
                origin_day=d,
                mat_day=md,
                origin_session_idx=o_s,
                mat_session_idx=m_s,
                asset_ids=aids.copy(),
                valid_mask=vm.copy(),
                is_core=core_m.copy(),
                fm8_ids=pids.copy(),
                mu_a=mu64.copy(),
                scale_eff=s64.copy(),
                z_local_9=z_local.copy(),
                d_core_snap={c: d_c_tmp[c].copy() for c in uniq_codes},
                d_core_mix_snap=dict(d_c_mix),
                d_tail_snap={c: d_t_tmp[c].copy() for c in uniq_codes},
            )
        )
        self.n_registered += 1
        return {
            "quantiles_9": q_out_typed,
            "enabled": True,
            "registered": True,
            "kappa_by_fm8": kappa_diag,
        }

    def update_matured(
        self,
        *,
        cur_day: int,
        realized_by_origin_day: Mapping[int, tuple[np.ndarray, np.ndarray]],
        cur_session_idx: int | None = None,
        is_segment_start: bool = False,
    ) -> dict[str, Any]:
        """Transactionally pop strictly matured (`mat_day <= cur_day - 1`) records & update."""
        d = validate_mode_a_day_scalar(
            cur_day, label="cur_day", max_allowed_day=self.max_allowed_day
        )
        if not isinstance(realized_by_origin_day, Mapping):
            raise Wave3EVolStdContractError("REALIZED_BY_ORIGIN_DAY_MUST_BE_MAPPING")
        validated_realized: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for orig_k, hit in realized_by_origin_day.items():
            ok_day = validate_mode_a_day_scalar(
                orig_k,
                label="realized_origin_day",
                max_allowed_day=self.max_allowed_day,
            )
            if not isinstance(hit, tuple) or len(hit) != 2:
                raise Wave3EVolStdContractError("REALIZED_ENTRY_MUST_BE_2_TUPLE")
            ya = validate_strict_int64_array(hit[0], "realized_asset_ids", ndim=1)
            yv = validate_strict_fp_array(hit[1], "realized_y", ndim=1).astype(
                np.float64, copy=False
            )
            if ya.shape != yv.shape:
                raise Wave3EVolStdContractError("REALIZED_ASSET_Y_SHAPE_MISMATCH")
            if np.unique(ya).size != ya.size:
                raise Wave3EVolStdContractError("DUPLICATE_REALIZED_ASSET_IDS")
            if bool(np.any(np.isinf(yv))):
                raise Wave3EVolStdContractError("INFINITE_REALIZED_Y_FORBIDDEN")
            validated_realized[ok_day] = (ya, yv)

        will_gap, next_s = self._preview_advance_day(
            d, is_segment_start=is_segment_start, explicit_session_idx=cur_session_idx
        )
        if not self.enabled:
            return {
                "n_matured_popped": 0,
                "n_updated": self.n_updated,
                "enabled": False,
            }
        if will_gap:
            self.reset_stream_state()
            self._last_day = d
            self._session_idx = next_s
            return {"n_matured_popped": 0, "n_updated": self.n_updated, "enabled": True}

        planned: list[tuple[_PendingVolStdRecord, np.ndarray, np.ndarray]] = []
        for rec in self._ring:
            # Strict lag causality: mat_day <= cur_day - 1 AND session_idx >= mat_session_idx!
            if rec.mat_day > d - 1 or next_s < rec.mat_session_idx:
                break
            hit = validated_realized.get(rec.origin_day)
            if hit is None:
                break
            planned.append((rec, hit[0], hit[1]))

        # Transactional temporary copies (atomic rollback on any exception!)
        d_c_tmp = {k: v.copy() for k, v in self._d_core.items()}
        d_t_tmp = {k: v.copy() for k, v in self._d_tail.items()}
        w_c_tmp = {k: v.copy() for k, v in self._w_core.items()}
        w_t_tmp = {k: v.copy() for k, v in self._w_tail.items()}
        n_upd_tmp = self.n_updated
        n_uc_tmp = self.n_updates_core
        n_ut_tmp = self.n_updates_tail

        for rec, ya, yv in planned:
            n = int(rec.asset_ids.size)
            y_al = np.full((n,), np.nan, dtype=np.float64)
            if ya.size > 0 and n > 0:
                ord_y = np.argsort(ya, kind="mergesort")
                ya_s = ya[ord_y]
                yv_s = yv[ord_y]
                pos = np.searchsorted(ya_s, rec.asset_ids)
                in_b = pos < ya_s.size
                matched = np.zeros((n,), dtype=np.bool_)
                matched[in_b] = ya_s[pos[in_b]] == rec.asset_ids[in_b]
                y_al[matched] = yv_s[pos[matched]]

            ok = rec.valid_mask & (rec.fm8_ids != FM8_PADDING_CODE) & np.isfinite(y_al)
            if not bool(np.any(ok)):
                continue
            n_upd_tmp += 1

            uniq_codes = sorted({int(c) for c in np.unique(rec.fm8_ids[ok]).tolist()})
            for code in uniq_codes:
                self._ensure_partition_state(code, d_c_tmp, d_t_tmp, w_c_tmp, w_t_tmp)
                pm = ok & (rec.fm8_ids == code)

                # 1) STRICTLY ISOLATED Core update (`SEAL-04`: valid Core rows ONLY!)
                mc = pm & rec.is_core
                if bool(np.any(mc)):
                    dc_snap = rec.d_core_snap.get(
                        code, np.zeros((self.n_experts,), dtype=np.float64)
                    )
                    losses_c = np.zeros((self.n_experts,), dtype=np.float64)
                    mu_c = rec.mu_a[mc]
                    s_c = rec.scale_eff[mc]
                    z_c = rec.z_local_9[mc]
                    y_c = y_al[mc]
                    for m in range(self.n_experts):
                        kap = math.exp(float(dc_snap[m]))
                        qm = pava_monotone_2d_fp64(mu_c[:, None] + (kap * s_c)[:, None] * z_c)
                        miscov = float(np.mean((y_c < qm[:, 1]) | (y_c > qm[:, 7])))
                        d_c_tmp[code][m] = float(
                            np.clip(
                                d_c_tmp[code][m]
                                + float(self.gamma_grid[m]) * (miscov - self.alpha_target),
                                self.delta_lo,
                                self.delta_hi,
                            )
                        )
                        losses_c[m] = float(np.mean(crps_pl_exact_fp64(qm, y_c) / s_c))
                    ls = losses_c - float(np.min(losses_c))
                    wt = w_c_tmp[code] * np.exp(-self.eta_meta * ls)
                    ws = float(np.sum(wt))
                    wn = (
                        wt / ws
                        if (ws > 0.0 and math.isfinite(ws))
                        else np.full((self.n_experts,), 1.0 / float(self.n_experts))
                    )
                    w_nxt = (1.0 - self.sigma_fade) * wn + self.sigma_fade / float(self.n_experts)
                    w_c_tmp[code] = w_nxt / float(np.sum(w_nxt))
                    n_uc_tmp += 1

                # 2) STRICTLY ISOLATED Tail residual update (`SEAL-04`: reads frozen Core mix!)
                mt = pm & (~rec.is_core)
                if bool(np.any(mt)):
                    dc_m = float(rec.d_core_mix_snap.get(code, 0.0))
                    dt_snap = rec.d_tail_snap.get(
                        code, np.zeros((self.n_experts,), dtype=np.float64)
                    )
                    losses_t = np.zeros((self.n_experts,), dtype=np.float64)
                    mu_t = rec.mu_a[mt]
                    s_t = rec.scale_eff[mt]
                    z_t = rec.z_local_9[mt]
                    y_t = y_al[mt]
                    for m in range(self.n_experts):
                        kap = math.exp(dc_m + float(dt_snap[m]))
                        qm = pava_monotone_2d_fp64(mu_t[:, None] + (kap * s_t)[:, None] * z_t)
                        miscov = float(np.mean((y_t < qm[:, 1]) | (y_t > qm[:, 7])))
                        d_t_tmp[code][m] = float(
                            np.clip(
                                d_t_tmp[code][m]
                                + float(self.gamma_grid[m]) * (miscov - self.alpha_target),
                                self.delta_lo,
                                self.delta_hi,
                            )
                        )
                        losses_t[m] = float(np.mean(crps_pl_exact_fp64(qm, y_t) / s_t))
                    ls = losses_t - float(np.min(losses_t))
                    wt = w_t_tmp[code] * np.exp(-self.eta_meta * ls)
                    ws = float(np.sum(wt))
                    wn = (
                        wt / ws
                        if (ws > 0.0 and math.isfinite(ws))
                        else np.full((self.n_experts,), 1.0 / float(self.n_experts))
                    )
                    w_nxt = (1.0 - self.sigma_fade) * wn + self.sigma_fade / float(self.n_experts)
                    w_t_tmp[code] = w_nxt / float(np.sum(w_nxt))
                    n_ut_tmp += 1

        # Atomic commit
        for _ in range(len(planned)):
            self._ring.popleft()
        self._last_day = d
        self._session_idx = next_s
        self._d_core = d_c_tmp
        self._d_tail = d_t_tmp
        self._w_core = w_c_tmp
        self._w_tail = w_t_tmp
        self.n_updated = n_upd_tmp
        self.n_updates_core = n_uc_tmp
        self.n_updates_tail = n_ut_tmp
        return {
            "n_matured_popped": len(planned),
            "n_updated": self.n_updated,
            "n_updates_core": self.n_updates_core,
            "n_updates_tail": self.n_updates_tail,
            "enabled": True,
        }

    def run_causal_cal_dev_stream(
        self,
        *,
        days: np.ndarray,
        mat_days: np.ndarray,
        cal_end_day: int,
        y: np.ndarray,
        mu: np.ndarray,
        q_raw: np.ndarray,
        scale_s: np.ndarray,
        asset_ids: np.ndarray,
        valid_mask: np.ndarray,
        is_core: np.ndarray,
        fm8_partition_ids: np.ndarray,
    ) -> dict[str, Any]:
        """End-to-end strictly causal `CAL` fit + `CAL` warmup -> `DEV` online conformal stream."""
        d_arr = validate_mode_a_days_1d(
            days, "days", max_allowed_day=self.max_allowed_day, require_monotonic=True
        )
        m_arr = validate_mode_a_days_1d(
            mat_days,
            "mat_days",
            max_allowed_day=self.max_allowed_day,
            require_monotonic=False,
        )
        c_end = validate_mode_a_day_scalar(
            cal_end_day, label="cal_end_day", max_allowed_day=self.max_allowed_day
        )
        qr_in = validate_strict_fp_array(q_raw, "q_raw", ndim=3)
        y_in = validate_strict_fp_array(y, "y", ndim=2)
        mu_in = validate_strict_fp_array(mu, "mu", ndim=2)
        s_in = validate_strict_fp_array(scale_s, "scale_s", ndim=2)
        aids = validate_strict_int64_array(asset_ids, "asset_ids", ndim=1)
        vm = validate_strict_bool_array(valid_mask, "valid_mask", ndim=2)
        core_m = validate_strict_bool_array(is_core, "is_core", ndim=1)
        pids, legal_m = validate_fm8_partition_ids_1d(
            fm8_partition_ids, expected_n=int(qr_in.shape[1])
        )
        t_len, n_assets = y_in.shape
        if (
            mu_in.shape != (t_len, n_assets)
            or s_in.shape != (t_len, n_assets)
            or qr_in.shape != (t_len, n_assets, 9)
            or d_arr.shape != (t_len,)
            or m_arr.shape != (t_len,)
            or aids.shape != (n_assets,)
            or np.unique(aids).size != aids.size
            or vm.shape != (t_len, n_assets)
            or core_m.shape != (n_assets,)
        ):
            raise Wave3EVolStdContractError("STREAM_ASSET_OR_MASK_CONTRACT_VIOLATION")
        ok_all = vm & legal_m[None, :]
        if bool(
            np.any(
                ok_all
                & (
                    (~np.isfinite(mu_in))
                    | (~np.isfinite(s_in))
                    | (s_in <= 0.0)
                    | (~np.all(np.isfinite(qr_in), axis=-1))
                )
            )
        ):
            raise Wave3EVolStdContractError("NONFINITE_ACTIVE_INPUT_IN_STREAM")

        # Fit CAL grid (validates seals/dtypes even when `enabled=False`!)
        grid_fits = self.fit_cal_standardized_grid(
            days=d_arr,
            mat_days=m_arr,
            cal_end_day=c_end,
            y=y_in,
            mu=mu_in,
            q_raw=qr_in,
            scale_s=s_in,
            valid_mask=vm,
            is_core=core_m,
            fm8_partition_ids=pids,
        )
        if not self.enabled:
            return {
                "quantiles_9": qr_in.copy(),
                "enabled": False,
                "cal_grid_fits": {},
                "n_updated": 0,
            }

        self.reset_stream_state()
        self._last_day = None
        q_out = qr_in.copy()
        cal_idx = np.flatnonzero((d_arr <= c_end) & (m_arr <= c_end))
        dev_idx = np.flatnonzero(d_arr > c_end)
        stream_idx = np.concatenate([cal_idx, dev_idx])

        realized: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        reg_log: list[tuple[int, int, int]] = []  # (orig_day, eff_mat, global_idx)
        last_mat = -(10**9)
        started = False

        for pos_s, ig_np in enumerate(stream_idx):
            ig = int(ig_np)
            cur_d = int(d_arr[ig])
            is_cal = cur_d <= c_end
            for po, pm, pi in reg_log:
                if pm <= cur_d - 1 and po not in realized:
                    mv_o = vm[pi] & (pids != FM8_PADDING_CODE)
                    realized[po] = (aids[mv_o].copy(), y_in[pi, mv_o].copy())
            if self._last_day is not None and _is_segment_or_reserve_gap(
                self._last_day, cur_d, self.gap_reset_days
            ):
                last_mat = -(10**9)
            self.update_matured(
                cur_day=cur_d,
                realized_by_origin_day=realized,
                cur_session_idx=pos_s,
                is_segment_start=(not started),
            )
            cap_d = c_end if is_cal else self.max_allowed_day
            eff_mat = min(max(int(m_arr[ig]), cur_d + self.min_maturity_lag_days, last_mat), cap_d)
            spans_res = cur_d < RESERVE_START_DAY and eff_mat > RESERVE_END_DAY
            if eff_mat < cur_d + self.min_maturity_lag_days or spans_res:
                # Final boundary sessions: issue causally using current online state without enqueue
                ok_row = vm[ig] & (pids != FM8_PADDING_CODE)
                mu64 = np.where(ok_row, mu_in[ig].astype(np.float64, copy=False), 0.0)
                s64 = np.where(
                    ok_row,
                    np.where(
                        s_in[ig].astype(np.float64, copy=False) > 0.0,
                        s_in[ig].astype(np.float64, copy=False),
                        self.s_floor,
                    ),
                    1.0,
                )
                q64 = np.where(ok_row[:, None], qr_in[ig].astype(np.float64, copy=False), 0.0)
                zl = self._compute_z_local_row(
                    q_raw_row=q64,
                    scale_row=s64,
                    is_core=core_m,
                    fm8_ids=pids,
                    valid_ok=ok_row,
                )
                row_out = qr_in[ig].astype(np.float64, copy=True)
                for code in sorted({int(c) for c in np.unique(pids[ok_row]).tolist()}):
                    dc_m = (
                        float(np.dot(self._w_core[code], self._d_core[code]))
                        if code in self._d_core
                        else 0.0
                    )
                    dt_m = (
                        float(np.dot(self._w_tail[code], self._d_tail[code]))
                        if code in self._d_tail
                        else 0.0
                    )
                    idx_p = np.flatnonzero(ok_row & (pids == code))
                    kap_p = np.where(core_m[idx_p], math.exp(dc_m), math.exp(dc_m + dt_m))
                    row_out[idx_p] = pava_monotone_2d_fp64(
                        mu64[idx_p, None] + (kap_p * s64[idx_p])[:, None] * zl[idx_p]
                    )
                with np.errstate(over="ignore", invalid="ignore"):
                    row_typed = row_out.astype(qr_in.dtype, copy=False)
                if bool(np.any(ok_row & (~np.all(np.isfinite(row_typed), axis=-1)))):
                    raise FloatingPointError("VOL_STD_DTACI_BOUNDARY_EMISSION_OVERFLOW")
                q_out[ig] = row_typed
                continue

            mat_s = min(pos_s + (eff_mat - cur_d), pos_s + self.min_maturity_lag_sessions)
            res = self.issue_and_register(
                cur_day=cur_d,
                mat_day=eff_mat,
                q_base_9=qr_in[ig],
                mu_a=mu_in[ig],
                scale_s=s_in[ig],
                asset_ids=aids,
                valid_mask=vm[ig],
                is_core=core_m,
                fm8_partition_ids=pids,
                origin_session_idx=pos_s,
                mat_session_idx=mat_s,
                is_segment_start=(not started),
            )
            q_out[ig] = res["quantiles_9"]
            last_mat = eff_mat
            started = True
            reg_log.append((cur_d, eff_mat, ig))

        return {
            "quantiles_9": q_out,
            "enabled": True,
            "cal_grid_fits": grid_fits,
            "n_updated": self.n_updated,
            "n_updates_core": self.n_updates_core,
            "n_updates_tail": self.n_updates_tail,
        }


# ---------------------------------------------------------------------------
# 3. `CausalF1DecisionCalibrator3E`: Tie-Safe `CAL`-Only `F1`/`Macro-F1`/`MCC`
# ---------------------------------------------------------------------------


def compute_binary_decision_metrics_fp64(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tau: float,
) -> dict[str, float]:
    """Exact tie-safe binary `F1`, `Prec`, `Rec`, `MCC`, `BalAcc`, `PR/ROC-AUC`, `Brier`, `ECE`."""
    yt = validate_strict_int64_array(y_true, "y_true", ndim=1)
    yp = validate_strict_fp_array(y_prob, "y_prob", ndim=1).astype(np.float64, copy=False)
    if yt.shape != yp.shape or yt.size == 0:
        raise Wave3EVolStdContractError("BINARY_METRICS_EMPTY_OR_SHAPE_MISMATCH")
    if bool(np.any((yt != 0) & (yt != 1))):
        raise Wave3EVolStdContractError("BINARY_LABELS_MUST_BE_0_OR_1")
    if not bool(np.all(np.isfinite(yp))) or bool(np.any((yp < 0.0) | (yp > 1.0))):
        raise Wave3EVolStdContractError("BINARY_PROBS_OUT_OF_0_1")
    if isinstance(tau, (bool, np.bool_)) or not isinstance(tau, (int, float, np.number)):
        raise Wave3EVolStdContractError("INVALID_TAU_TYPE")
    tau_f = float(tau)
    if math.isnan(tau_f):
        raise Wave3EVolStdContractError("TAU_IS_NAN")

    pred = (yp >= tau_f).astype(np.int64)
    tp = int(np.sum((pred == 1) & (yt == 1)))
    fp = int(np.sum((pred == 1) & (yt == 0)))
    fn = int(np.sum((pred == 0) & (yt == 1)))
    tn = int(np.sum((pred == 0) & (yt == 0)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bal_acc = 0.5 * (rec + tnr)
    denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float(tp * tn - fp * fn) / denom if denom > 0.0 else 0.0

    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos > 0 and n_neg > 0:
        ord_asc = np.argsort(yp, kind="mergesort")
        s_asc = yp[ord_asc]
        ranks = np.empty(yt.size, dtype=np.float64)
        i = 0
        n_all = int(yt.size)
        while i < n_all:
            j = i + 1
            while j < n_all and s_asc[j] == s_asc[i]:
                j += 1
            ranks[ord_asc[i:j]] = 0.5 * (i + 1 + j)
            i = j
        roc_auc = float((np.sum(ranks[yt == 1]) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))
        # Tie-safe step-level Average Precision (group ties cleanly!)
        ord_desc = ord_asc[::-1]
        s_desc = yp[ord_desc]
        y_desc = yt[ord_desc]
        tp_cum = 0
        pr_auc = 0.0
        prev_rec = 0.0
        i = 0
        while i < n_all:
            j = i + 1
            while j < n_all and s_desc[j] == s_desc[i]:
                j += 1
            tp_cum += int(np.sum(y_desc[i:j] == 1))
            rec_j = float(tp_cum) / float(n_pos)
            prec_j = float(tp_cum) / float(j)
            pr_auc += prec_j * (rec_j - prev_rec)
            prev_rec = rec_j
            i = j
    else:
        roc_auc = 0.5
        pr_auc = float(n_pos) / float(yt.size)

    brier = float(np.mean(np.square(yp - yt.astype(np.float64))))
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n_f = float(yt.size)
    for b in range(10):
        lo_b, hi_b = float(bins[b]), float(bins[b + 1])
        in_b = (yp >= lo_b) & (yp <= hi_b if b == 9 else yp < hi_b)
        cnt = int(np.sum(in_b))
        if cnt > 0:
            ece += (float(cnt) / n_f) * abs(float(np.mean(yt[in_b])) - float(np.mean(yp[in_b])))

    return {
        "tau": tau_f,
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "mcc": float(mcc),
        "bal_acc": float(bal_acc),
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "brier": float(brier),
        "ece": float(ece),
        "pos_pred_rate": float(np.mean(pred)),
        "pos_true_rate": float(np.mean(yt)),
    }


def compute_3class_decision_metrics_fp64(
    y_true: np.ndarray,
    probs_3: np.ndarray,
    pred: np.ndarray,
) -> dict[str, Any]:
    """Exact 3-class `Macro-F1`, Gorodkin `MCC`, `BalAcc`, `Brier3`, and 10-bin top-label `ECE`."""
    yt = validate_strict_int64_array(y_true, "y_true", ndim=1)
    pr = validate_strict_int64_array(pred, "pred", ndim=1)
    pm = validate_strict_fp_array(probs_3, "probs_3", ndim=2).astype(np.float64, copy=False)
    if yt.size == 0 or yt.shape != pr.shape or pm.shape != (yt.size, 3):
        raise Wave3EVolStdContractError("THREE_CLASS_SHAPE_MISMATCH")
    if bool(np.any((yt < 0) | (yt > 2))) or bool(np.any((pr < 0) | (pr > 2))):
        raise Wave3EVolStdContractError("THREE_CLASS_LABEL_OUT_OF_0_2")
    if not bool(np.all(np.isfinite(pm))) or bool(np.any((pm < -1e-12) | (pm > 1.0 + 1e-12))):
        raise Wave3EVolStdContractError("THREE_CLASS_PROBS_INVALID")
    if bool(np.any(np.abs(np.sum(pm, axis=1) - 1.0) > 1e-5)):
        raise Wave3EVolStdContractError("THREE_CLASS_PROBS_NOT_SIMPLEX")

    cm = np.zeros((3, 3), dtype=np.float64)
    for ct in range(3):
        for cp in range(3):
            cm[ct, cp] = float(np.sum((yt == ct) & (pr == cp)))
    f1s: list[float] = []
    recs: list[float] = []
    for c in range(3):
        tp = cm[c, c]
        fp = float(np.sum(cm[:, c]) - tp)
        fn = float(np.sum(cm[c, :]) - tp)
        p_c = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
        r_c = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
        f1s.append((2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0.0 else 0.0)
        recs.append(r_c)

    s_tot = float(np.sum(cm))
    c_corr = float(np.trace(cm))
    t_k = np.sum(cm, axis=1)
    p_k = np.sum(cm, axis=0)
    num = c_corr * s_tot - float(np.dot(p_k, t_k))
    d1 = max(s_tot * s_tot - float(np.dot(p_k, p_k)), 0.0)
    d2 = max(s_tot * s_tot - float(np.dot(t_k, t_k)), 0.0)
    mcc = num / math.sqrt(d1 * d2) if (d1 * d2) > 0.0 else 0.0

    onehot = np.eye(3, dtype=np.float64)[yt]
    brier3 = float(np.mean(np.sum(np.square(pm - onehot), axis=1)))
    conf = np.max(pm, axis=1)
    acc_top = (np.argmax(pm, axis=1) == yt).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b in range(10):
        lo_b, hi_b = float(bins[b]), float(bins[b + 1])
        in_b = (conf >= lo_b) & (conf <= hi_b if b == 9 else conf < hi_b)
        cnt = int(np.sum(in_b))
        if cnt > 0:
            ece += (float(cnt) / s_tot) * abs(
                float(np.mean(acc_top[in_b])) - float(np.mean(conf[in_b]))
            )

    return {
        "macro_f1": float(np.mean(f1s)),
        "f1_per_class": [float(x) for x in f1s],
        "mcc": float(mcc),
        "bal_acc": float(np.mean(recs)),
        "brier3": brier3,
        "ece": float(ece),
    }


def fp_probs_from_hazard_logits_fp64(logits_mh3: np.ndarray) -> np.ndarray:
    """Exact survival-hazard recursion `[M, H, 3] -> [M, 3]` `(p_surv, p_up, p_down)`."""
    lg = validate_strict_fp_array(logits_mh3, "fp_hazard_logits", ndim=3).astype(
        np.float64, copy=False
    )
    if int(lg.shape[2]) != 3 or int(lg.shape[1]) < 1:
        raise Wave3EVolStdContractError(f"INVALID_FP_LOGITS_SHAPE: {lg.shape}")
    if not bool(np.all(np.isfinite(lg))):
        raise Wave3EVolStdContractError("NONFINITE_FP_LOGITS")
    ps = softmax(lg, axis=-1)
    m_len, n_steps, _ = ps.shape
    p_up = np.zeros(m_len, dtype=np.float64)
    p_dn = np.zeros(m_len, dtype=np.float64)
    surv = np.ones(m_len, dtype=np.float64)
    for h in range(n_steps):
        p_up += surv * ps[:, h, 0]
        p_dn += surv * ps[:, h, 1]
        surv = surv * ps[:, h, 2]
    out = np.column_stack([surv, p_up, p_dn])
    out = np.clip(out, 0.0, 1.0)
    out /= np.sum(out, axis=1, keepdims=True)
    return out


class CausalF1DecisionCalibrator3E:
    """Anti-collapse `CAL`-only tie-safe binary & 3-class decision threshold calibrator."""

    def __init__(
        self,
        *,
        family: str,
        max_allowed_day: int = MODE_A_DEV_MAX_DAY,
        enabled: bool = True,
    ) -> None:
        self.family = validate_standalone_family(family)
        cap = _require_strict_int(max_allowed_day, "max_allowed_day")
        if cap > MODE_A_DEV_MAX_DAY or cap < MIN_VALID_EPOCH_DAY:
            raise Wave3EVolStdSealError(f"INVALID_MODE_A_CAP: {cap}")
        if RESERVE_START_DAY <= cap <= RESERVE_END_DAY:
            raise Wave3EVolStdSealError(f"RESERVE_MODE_A_CAP_FORBIDDEN: {cap}")
        self.max_allowed_day = cap
        self.enabled = _require_strict_bool(enabled, "enabled")

        self._cal_end_day: int | None = None
        self._tau_star_binary: float = 0.50
        self._objective_binary: str = "mcc"
        self._multipliers_3class: np.ndarray = np.ones((3,), dtype=np.float64)

    @property
    def cal_end_day(self) -> int | None:
        return self._cal_end_day

    @property
    def tau_star_binary(self) -> float:
        return float(self._tau_star_binary)

    @property
    def multipliers_3class(self) -> tuple[float, float, float]:
        return (
            float(self._multipliers_3class[0]),
            float(self._multipliers_3class[1]),
            float(self._multipliers_3class[2]),
        )

    def fit_binary_threshold(
        self,
        *,
        y_cal: np.ndarray,
        p_cal: np.ndarray,
        cal_days: np.ndarray,
        cal_mat_days: np.ndarray,
        cal_end_day: int,
        objective: str = "mcc",
        min_precision: float | None = None,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Fit exact tie-safe 1-ULP-proof binary threshold strictly on `CAL <= cal_end_day`."""
        if objective not in ("f1", "mcc", "balanced_accuracy"):
            raise Wave3EVolStdContractError(f"UNKNOWN_OBJECTIVE: {objective!r}")
        min_prec = (
            _require_finite_float(min_precision, "min_precision")
            if min_precision is not None
            else None
        )
        if min_prec is not None and not (0.0 <= min_prec <= 1.0):
            raise Wave3EVolStdContractError(f"MIN_PRECISION_OUT_OF_0_1: {min_prec}")

        c_end = validate_mode_a_day_scalar(
            cal_end_day, label="cal_end_day", max_allowed_day=self.max_allowed_day
        )
        # Validate ALL day seals BEFORE masking (closing `#1516 P0-03`!)
        d_all = validate_mode_a_days_1d(cal_days, "cal_days", max_allowed_day=self.max_allowed_day)
        m_all = validate_mode_a_days_1d(
            cal_mat_days, "cal_mat_days", max_allowed_day=self.max_allowed_day
        )
        yt_raw = validate_strict_int64_array(y_cal, "y_cal", ndim=1)
        yp_raw = validate_strict_fp_array(p_cal, "p_cal", ndim=1).astype(np.float64, copy=False)
        n = int(yt_raw.size)
        if n == 0 or not (yp_raw.shape == (n,) and d_all.shape == (n,) and m_all.shape == (n,)):
            raise Wave3EVolStdContractError("FIT_BINARY_SHAPE_MISMATCH")
        if bool(np.any(d_all > c_end)) or bool(np.any(m_all > c_end)):
            raise Wave3EVolStdCausalityError("CAL_THRESHOLD_FIT_CONTAINS_POST_CAL_ROWS")
        if bool(np.any((d_all < RESERVE_START_DAY) & (m_all > RESERVE_END_DAY))):
            raise Wave3EVolStdSealError("RESERVE_SPANNING_CAL_ROW_FORBIDDEN")
        if bool(np.any(m_all < d_all)):
            raise Wave3EVolStdCausalityError("CAL_MAT_DAY_BEFORE_ORIGIN_DAY")

        vm = (
            validate_strict_bool_array(valid_mask, "valid_mask", ndim=1)
            if valid_mask is not None
            else np.ones((n,), dtype=np.bool_)
        )
        if vm.shape != (n,):
            raise Wave3EVolStdContractError("FIT_BINARY_VALID_MASK_SHAPE_MISMATCH")
        if not bool(np.any(vm)):
            raise Wave3EVolStdContractError("FIT_BINARY_NO_VALID_ROWS")

        yt = yt_raw[vm]
        yp = yp_raw[vm]
        if bool(np.any((yt != 0) & (yt != 1))):
            raise Wave3EVolStdContractError("BINARY_CAL_LABELS_NOT_0_1")
        if not bool(np.all(np.isfinite(yp))) or bool(np.any((yp < 0.0) | (yp > 1.0))):
            raise Wave3EVolStdContractError("BINARY_CAL_PROBS_INVALID")

        if not self.enabled:
            m_off = compute_binary_decision_metrics_fp64(yt, yp, 0.50)
            return {
                "enabled": False,
                "tau_star": 0.50,
                "cal_metrics": m_off,
                "majority_collapse_warning": False,
            }

        total_pos = int(np.sum(yt == 1))
        total_neg = int(yt.size) - total_pos
        if total_pos == 0:
            if min_prec is not None and min_prec > 0.0:
                raise Wave3EVolStdContractError("MIN_PRECISION_INFEASIBLE_ZERO_POSITIVES")
            tau_abstain = math.inf
            self._tau_star_binary = tau_abstain
            self._cal_end_day = c_end
            self._objective_binary = objective
            return {
                "enabled": True,
                "tau_star": tau_abstain,
                "cal_metrics": compute_binary_decision_metrics_fp64(yt, yp, tau_abstain),
                "majority_collapse_warning": False,
            }

        # Exact tie-grouped descending scan with 1-ULP adjacent-float safeguard (`#1516 P0-04`)
        order = np.argsort(-yp, kind="mergesort")
        p_s = yp[order]
        y_s = yt[order]
        n_v = int(p_s.size)

        # Build exact unique-score group boundaries
        cand_taus: list[float] = []
        tp_c = 0
        fp_c = 0
        best_score = -2.0
        best_tau: float | None = None
        i = 0
        while i < n_v:
            j = i + 1
            while j < n_v and p_s[j] == p_s[i]:
                j += 1
            pos_g = int(np.sum(y_s[i:j] == 1))
            neg_g = (j - i) - pos_g
            tp_c += pos_g
            fp_c += neg_g
            fn_c = total_pos - tp_c
            tn_c = total_neg - fp_c

            if j < n_v:
                p_hi = float(p_s[i])
                p_lo = float(p_s[j])
                mid = 0.5 * (p_hi + p_lo)
                # 1-ULP IEEE-754 safeguard: guarantee `p_hi >= tau_cand > p_lo` strictly!
                tau_cand = mid if (p_lo < mid <= p_hi) else p_hi
            else:
                tau_cand = 0.0

            prec_c = float(tp_c) / float(tp_c + fp_c) if (tp_c + fp_c) > 0 else 0.0
            rec_c = float(tp_c) / float(total_pos)
            tnr_c = float(tn_c) / float(total_neg) if total_neg > 0 else 0.0
            if min_prec is None or prec_c >= min_prec:
                if objective == "f1":
                    sc = (
                        (2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0.0 else 0.0
                    )
                elif objective == "balanced_accuracy":
                    sc = 0.5 * (rec_c + tnr_c)
                else:
                    den = math.sqrt(float((tp_c + fp_c) * total_pos * total_neg * (tn_c + fn_c)))
                    sc = float(tp_c * tn_c - fp_c * fn_c) / den if den > 0.0 else 0.0
                cand_taus.append(tau_cand)
                if best_tau is None or sc > best_score + 1e-15:
                    best_score = sc
                    best_tau = tau_cand
            i = j

        if best_tau is None:
            raise Wave3EVolStdContractError(
                f"MIN_PRECISION_INFEASIBLE: no threshold achieves precision >= {min_prec}"
            )

        cal_m = compute_binary_decision_metrics_fp64(yt, yp, best_tau)
        collapse_warn = bool(cal_m["recall"] >= 0.999 and cal_m["mcc"] <= 1e-12)
        self._tau_star_binary = float(best_tau)
        self._cal_end_day = c_end
        self._objective_binary = objective
        return {
            "enabled": True,
            "tau_star": float(best_tau),
            "objective": objective,
            "cal_metrics": cal_m,
            "majority_collapse_warning": collapse_warn,
            "n_candidates_evaluated": len(cand_taus),
        }

    def fit_3class_multipliers(
        self,
        *,
        y_cal: np.ndarray,
        probs_cal: np.ndarray,
        cal_days: np.ndarray,
        cal_mat_days: np.ndarray,
        cal_end_day: int,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Fit deterministic `CAL`-only 3-class Bayes multipliers `m=(1, m1, m2)` for `Macro-F1`."""
        c_end = validate_mode_a_day_scalar(
            cal_end_day, label="cal_end_day", max_allowed_day=self.max_allowed_day
        )
        d_all = validate_mode_a_days_1d(cal_days, "cal_days", max_allowed_day=self.max_allowed_day)
        m_all = validate_mode_a_days_1d(
            cal_mat_days, "cal_mat_days", max_allowed_day=self.max_allowed_day
        )
        yt_raw = validate_strict_int64_array(y_cal, "y_cal", ndim=1)
        pm_raw = validate_strict_fp_array(probs_cal, "probs_cal", ndim=2).astype(
            np.float64, copy=False
        )
        n = int(yt_raw.size)
        if n == 0 or not (pm_raw.shape == (n, 3) and d_all.shape == (n,) and m_all.shape == (n,)):
            raise Wave3EVolStdContractError("FIT_3CLASS_SHAPE_MISMATCH")
        if bool(np.any(d_all > c_end)) or bool(np.any(m_all > c_end)):
            raise Wave3EVolStdCausalityError("CAL_3CLASS_CONTAINS_POST_CAL_ROWS")
        if bool(np.any((d_all < RESERVE_START_DAY) & (m_all > RESERVE_END_DAY))):
            raise Wave3EVolStdSealError("RESERVE_SPANNING_CAL_ROW_FORBIDDEN")
        if bool(np.any(m_all < d_all)):
            raise Wave3EVolStdCausalityError("CAL_MAT_DAY_BEFORE_ORIGIN_DAY")

        vm = (
            validate_strict_bool_array(valid_mask, "valid_mask", ndim=1)
            if valid_mask is not None
            else np.ones((n,), dtype=np.bool_)
        )
        if vm.shape != (n,) or not bool(np.any(vm)):
            raise Wave3EVolStdContractError("FIT_3CLASS_VALID_MASK_INVALID")

        yt = yt_raw[vm]
        pm = pm_raw[vm]
        base_m = compute_3class_decision_metrics_fp64(yt, pm, np.argmax(pm, axis=1))
        if not self.enabled:
            return {
                "enabled": False,
                "multipliers": (1.0, 1.0, 1.0),
                "cal_metrics": base_m,
            }

        best_mult = np.ones((3,), dtype=np.float64)
        best_mf1 = float(base_m["macro_f1"])
        for m1 in np.linspace(0.4, 4.0, 19):
            for m2 in np.linspace(0.4, 4.0, 19):
                mult = np.array([1.0, float(m1), float(m2)], dtype=np.float64)
                mf1 = compute_3class_decision_metrics_fp64(
                    yt, pm, np.argmax(pm * mult[None, :], axis=1)
                )["macro_f1"]
                if mf1 > best_mf1 + 1e-12:
                    best_mf1 = mf1
                    best_mult = mult
        c1, c2 = float(best_mult[1]), float(best_mult[2])
        for m1 in np.linspace(max(0.2, c1 - 0.3), c1 + 0.3, 13):
            for m2 in np.linspace(max(0.2, c2 - 0.3), c2 + 0.3, 13):
                mult = np.array([1.0, float(m1), float(m2)], dtype=np.float64)
                mf1 = compute_3class_decision_metrics_fp64(
                    yt, pm, np.argmax(pm * mult[None, :], axis=1)
                )["macro_f1"]
                if mf1 > best_mf1 + 1e-12:
                    best_mf1 = mf1
                    best_mult = mult

        self._multipliers_3class = best_mult.copy()
        self._cal_end_day = c_end
        final_m = compute_3class_decision_metrics_fp64(
            yt, pm, np.argmax(pm * best_mult[None, :], axis=1)
        )
        return {
            "enabled": True,
            "multipliers": self.multipliers_3class,
            "cal_metrics": final_m,
        }

    def evaluate_oos_suite(
        self,
        *,
        eval_days: np.ndarray,
        y_cont: np.ndarray,
        mu_pred: np.ndarray,
        q9_pred: np.ndarray,
        y_bin_true: np.ndarray,
        p_bin_pred: np.ndarray,
        cal_pos_rate: float,
        p_bin_persistence: np.ndarray,
        cal_end_day: int | None = None,
        y_3cls_true: np.ndarray | None = None,
        probs_3cls_pred: np.ndarray | None = None,
        cal_3cls_prior: np.ndarray | None = None,
        pred_3cls_persistence: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Evaluate OOS decision & error suite enforcing strict `cal_end_day < min(eval_days)`."""
        e_days = validate_mode_a_days_1d(
            eval_days, "eval_days", max_allowed_day=self.max_allowed_day
        )
        if e_days.size == 0:
            raise Wave3EVolStdContractError("EMPTY_EVAL_DAYS")
        eff_cal_end: int | None = self._cal_end_day
        if cal_end_day is not None:
            c_arg = validate_mode_a_day_scalar(
                cal_end_day, label="cal_end_day", max_allowed_day=self.max_allowed_day
            )
            if self._cal_end_day is not None and c_arg != self._cal_end_day:
                raise Wave3EVolStdCausalityError(
                    f"CAL_END_DAY_MISMATCH: arg={c_arg} != fitted={self._cal_end_day}"
                )
            eff_cal_end = c_arg
        if eff_cal_end is not None and int(np.min(e_days)) <= eff_cal_end:
            raise Wave3EVolStdCausalityError(
                f"CAL_EVAL_OVERLAP_BREACH: min(eval_days)={int(np.min(e_days))} "
                f"<= cal_end_day={eff_cal_end}"
            )

        yc = validate_strict_fp_array(y_cont, "y_cont", ndim=1).astype(np.float64, copy=False)
        mp = validate_strict_fp_array(mu_pred, "mu_pred", ndim=1).astype(np.float64, copy=False)
        qp = validate_strict_fp_array(q9_pred, "q9_pred", ndim=2).astype(np.float64, copy=False)
        n = int(yc.size)
        if not (e_days.shape == (n,) and mp.shape == (n,) and qp.shape == (n, 9)):
            raise Wave3EVolStdContractError("EVAL_SUITE_SHAPE_MISMATCH")
        if not bool(
            np.all(np.isfinite(yc)) and np.all(np.isfinite(mp)) and np.all(np.isfinite(qp))
        ):
            raise Wave3EVolStdContractError("NONFINITE_CONTINUOUS_EVAL_INPUT")

        c_rate = _require_finite_float(cal_pos_rate, "cal_pos_rate")
        if not (0.0 <= c_rate <= 1.0):
            raise Wave3EVolStdContractError("CAL_POS_RATE_OUT_OF_0_1")

        tau_use = self._tau_star_binary if self.enabled else 0.50
        bin_naive = compute_binary_decision_metrics_fp64(y_bin_true, p_bin_pred, 0.50)
        bin_cal = compute_binary_decision_metrics_fp64(y_bin_true, p_bin_pred, tau_use)
        maj_tau = 0.0 if c_rate >= 0.5 else math.inf
        bin_maj = compute_binary_decision_metrics_fp64(
            y_bin_true, np.full((n,), c_rate, dtype=np.float64), maj_tau
        )
        bin_pers = compute_binary_decision_metrics_fp64(y_bin_true, p_bin_persistence, 0.50)

        err = yc - mp
        mse = float(np.mean(np.square(err)))
        mae = float(np.mean(np.abs(err)))
        crps_pl = float(np.mean(crps_pl_exact_fp64(qp, yc)))
        cov90 = float(np.mean((yc >= qp[:, 1]) & (yc <= qp[:, 7])))

        out: dict[str, Any] = {
            "enabled": self.enabled,
            "cal_end_day": eff_cal_end,
            "eval_min_day": int(np.min(e_days)),
            "eval_max_day": int(np.max(e_days)),
            "binary_naive_05": bin_naive,
            "binary_calibrated": bin_cal,
            "binary_majority": bin_maj,
            "binary_persistence": bin_pers,
            "continuous": {
                "mse": mse,
                "mae": mae,
                "crps_pl": crps_pl,
                "cov90": cov90,
            },
        }

        if (y_3cls_true is None) != (probs_3cls_pred is None):
            raise Wave3EVolStdContractError("THREE_CLASS_INPUTS_MUST_BOTH_BE_PROVIDED")
        if y_3cls_true is not None and probs_3cls_pred is not None:
            p3 = validate_strict_fp_array(probs_3cls_pred, "probs_3cls_pred", ndim=2).astype(
                np.float64, copy=False
            )
            if p3.shape != (n, 3):
                raise Wave3EVolStdContractError("THREE_CLASS_PROBS_SHAPE_MISMATCH")
            mult = self._multipliers_3class if self.enabled else np.ones((3,), dtype=np.float64)
            out["three_class_argmax"] = compute_3class_decision_metrics_fp64(
                y_3cls_true, p3, np.argmax(p3, axis=1)
            )
            out["three_class_calibrated"] = compute_3class_decision_metrics_fp64(
                y_3cls_true, p3, np.argmax(p3 * mult[None, :], axis=1)
            )
            if cal_3cls_prior is not None:
                pr_c = validate_strict_fp_array(cal_3cls_prior, "cal_3cls_prior", ndim=1).astype(
                    np.float64, copy=False
                )
                if (
                    pr_c.shape != (3,)
                    or not bool(np.all(np.isfinite(pr_c)))
                    or bool(np.any(pr_c < 0.0))
                    or abs(float(np.sum(pr_c)) - 1.0) > 1e-5
                ):
                    raise Wave3EVolStdContractError("INVALID_CAL_3CLS_PRIOR")
                maj_c = int(np.argmax(pr_c))
                out["three_class_majority"] = compute_3class_decision_metrics_fp64(
                    y_3cls_true,
                    np.broadcast_to(pr_c[None, :], (n, 3)),
                    np.full((n,), maj_c, dtype=np.int64),
                )
            if pred_3cls_persistence is not None:
                p_idx = validate_strict_int64_array(
                    pred_3cls_persistence, "pred_3cls_persistence", ndim=1
                )
                if p_idx.shape != (n,) or bool(np.any((p_idx < 0) | (p_idx > 2))):
                    raise Wave3EVolStdContractError("INVALID_PRED_3CLS_PERSISTENCE")
                out["three_class_persistence"] = compute_3class_decision_metrics_fp64(
                    y_3cls_true, np.eye(3, dtype=np.float64)[p_idx], p_idx
                )
        return out


__all__ = [
    "CANONICAL_FAMILIES",
    "DTACI_GAMMA_GRID_VS_5",
    "EVAL_START_DAY",
    "FM8_LEGAL_CODES",
    "FM8_LEGAL_SET",
    "FM8_PADDING_CODE",
    "MIN_VALID_EPOCH_DAY",
    "MODE_A_DEV_MAX_DAY",
    "MODE_B_START_DAY",
    "QUANTILE_LEVELS_9",
    "QUANTILE_LEVELS_9_NP",
    "RESERVE_END_DAY",
    "RESERVE_START_DAY",
    "Z95_NORM",
    "CalStandardizedGridFit3E",
    "CausalF1DecisionCalibrator3E",
    "CausalHARVolScale3E",
    "HARVolPartitionFit3E",
    "VolStdMultiplicativeDtACI3E",
    "Wave3EVolStdCausalityError",
    "Wave3EVolStdContractError",
    "Wave3EVolStdError",
    "Wave3EVolStdSealError",
    "compute_3class_decision_metrics_fp64",
    "compute_binary_decision_metrics_fp64",
    "crps_gaussian_exact_fp64",
    "crps_pl_exact_fp64",
    "fp_probs_from_hazard_logits_fp64",
    "pava_monotone_1d_fp64",
    "pava_monotone_2d_fp64",
    "pl9_cdf_at_value_fp64",
    "validate_fm8_partition_ids_1d",
    "validate_mode_a_day_scalar",
    "validate_mode_a_days_1d",
    "validate_mode_a_source_path",
    "validate_standalone_family",
    "validate_strict_bool_array",
    "validate_strict_fp_array",
    "validate_strict_int64_array",
]
