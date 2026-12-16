#!/usr/bin/env python3
"""Per-Family Standalone CPCV + PBO, Deflated Sharpe Ratio (DSR), Causal 6-Regime
Audit, and Fail-Closed Zero Cross-Family Leakage Assertion Engine.

STRICT GOVERNANCE & SCIENTIFIC MANDATES:
1. ZERO CROSS-FAMILY MIXING (`CROSS_FAMILY_MIXING_FORBIDDEN`):
   The 5 canonical standalone families (`F1`, `F2`, `F3`, `F4`, `F5`) are NEVER
   blended, mixed, stacked, averaged, or ensembled with one another. Every
   CPCV split/path, PBO estimate, DSR/PSR/MinTRL test, 6-regime error &
   calibration audit, and checkpoint/state/RL policy check is executed strictly
   independently for ONE family at a time.
2. STRICT MODE-A SEAL (`epoch_day < 19723`, `ts_ns < 1704067200000000000`):
   Fail-closed rejection of any timestamp on or after `2024-01-01T00:00:00Z` UTC.
3. STRICT IEEE FP32/FP64 DISCIPLINE:
   Rejects `float16`, `bfloat16`, and `float8` (`STRICT_FP32_POLICY_VIOLATION`).
   All internal statistics run in IEEE FP64 with scale-invariant moment and
   volatility estimators (immune to `1e200` overflow / `1e-200` underflow) and
   safe float-mask coercion (`isfinite(m) & (m > 0.5)` so `NaN` never turns `True`).
4. STRICT CAUSALITY (`0-ULP` FUTURE-PERTURBATION INVARIANCE):
   All 6 regime indicators (`calm`, `stress`, `high_vol`, `crash`, `trending`,
   `mean_reverting`) and continuous risk scalars use strictly backward-looking
   information (`<= t` for regime labeling; `<= t-1` for bar-`t` risk scaling).
5. ZERO BARE `assert` STATEMENTS & STRICT RFC-8259 JSON (`allow_nan=False`).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import itertools
import json
import math
import re
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Canonical Constants & Policy Seals
# ---------------------------------------------------------------------------

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")

CANONICAL_FAMILY_DESCRIPTIONS: dict[str, str] = {
    "F1": "Titans 3-Mem (MarsTitanThreeMemoryV3)",
    "F2": "Dendritic SO(2) SSM",
    "F3": "Looped MoE / TRM",
    "F4": "Liquid Neural ODE + 32-Tool Cognitive Core",
    "F5": "APEX TabM-mini",
}

CANONICAL_REGIMES: tuple[str, ...] = (
    "calm",
    "stress",
    "high_vol",
    "crash",
    "trending",
    "mean_reverting",
)

MODE_A_EPOCH_DAY_CUTOFF: int = 19723  # 2024-01-01T00:00:00Z UTC
MODE_A_TS_NS_CUTOFF: int = 1_704_067_200_000_000_000  # 2024-01-01T00:00:00Z UTC
EULER_MASCHERONI: float = 0.5772156649015329
TRIAL_REGISTER_GENESIS_HASH: str = "0" * 64
CROSS_FAMILY_POLICY_TAG: str = "FORBIDDEN_STRICT_PER_FAMILY_STANDALONE"

_STD_NORMAL = statistics.NormalDist(mu=0.0, sigma=1.0)
_SQRT_2: float = math.sqrt(2.0)
_SQRT_2PI: float = math.sqrt(2.0 * math.pi)
_INV_SQRT_PI: float = 1.0 / math.sqrt(math.pi)
_Z_95_ONE_SIDED: float = _STD_NORMAL.inv_cdf(0.95)  # 1.6448536269514722

_FORBIDDEN_MIXING_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|[^a-z0-9])cross[_-]?family(?:$|[^a-z0-9])", re.IGNORECASE),
    re.compile(
        r"(?:^|[^a-z0-9])family[_-]?(?:weights?|blend|mix|mixer|ensemble|router|gate|combiner|bridge|fusion)(?:$|[^a-z0-9])",
        re.IGNORECASE,
    ),
    re.compile(r"(?:^|[^a-z0-9])multi[_-]?family(?:$|[^a-z0-9])", re.IGNORECASE),
    re.compile(
        r"(?:^|[^a-z0-9])(?:omni|5family|five[_-]?family)[_-]?(?:ensemble|blend|combiner|mixer|bridge)(?:$|[^a-z0-9])",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[^a-z0-9])ensemble[_-]?(?:weights?|combiner|mixer)(?:$|[^a-z0-9])",
        re.IGNORECASE,
    ),
)

_FOREIGN_FAMILY_TOKEN_PATTERNS: dict[str, re.Pattern[str]] = {
    fam: re.compile(
        rf"(?:^|[^A-Za-z0-9])(?:[Ff][Aa][Mm][Ii][Ll][Yy][_-]?)?[Ff]{fam[1:]}(?=$|[^a-z0-9]|[A-Z])"
    )
    for fam in CANONICAL_FAMILIES
}


# ---------------------------------------------------------------------------
# Fail-Closed Domain Exceptions
# ---------------------------------------------------------------------------


class CrossFamilyMixingError(ValueError):
    """Raised whenever any caller attempts cross-family mixing or non-canonical family usage."""


class CrossFamilyLeakageError(RuntimeError):
    """Raised when shared memory pointers, checkpoint contamination, or >0-ULP coupling is found."""


class ModeBLeakageError(RuntimeError):
    """Raised when timestamps breach the strict Mode-A pre-2024 UTC boundary."""


class TrialRegisterIntegrityError(RuntimeError):
    """Raised when SHA-256 chain verification on `trial_register.jsonl` fails."""


# ---------------------------------------------------------------------------
# Strict Validation, FP64 Numerics & RFC-8259 JSON Helpers
# ---------------------------------------------------------------------------


def validate_canonical_family(family: Any) -> str:
    """Validate that `family` is strictly ONE canonical standalone family in `F1..F5`."""
    if not isinstance(family, str):
        raise CrossFamilyMixingError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN: family must be a single canonical string in "
            f"{CANONICAL_FAMILIES}, got type {type(family).__name__}"
        )
    norm = family.strip().upper()
    if norm not in CANONICAL_FAMILIES:
        raise CrossFamilyMixingError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN: invalid or composite family {family!r}; "
            f"strictly one of {CANONICAL_FAMILIES} is allowed (NEVER mix or add a 6th family)"
        )
    return norm


def assert_no_cross_family_mixing(
    family_or_families: str | Sequence[str],
    *,
    context: str = "standalone_audit",
) -> str:
    """Fail-closed guard guaranteeing an operation targets strictly ONE canonical family."""
    if isinstance(family_or_families, str):
        return validate_canonical_family(family_or_families)
    if isinstance(family_or_families, Sequence):
        unique = [validate_canonical_family(f) for f in family_or_families]
        distinct = sorted(set(unique))
        if len(distinct) != 1:
            raise CrossFamilyMixingError(
                f"CROSS_FAMILY_MIXING_FORBIDDEN in {context}: attempted to combine multiple "
                f"families {distinct}; every family must be evaluated strictly standalone"
            )
        return distinct[0]
    raise CrossFamilyMixingError(
        f"CROSS_FAMILY_MIXING_FORBIDDEN in {context}: unsupported family specifier "
        f"{type(family_or_families).__name__}"
    )


def _reject_low_precision_dtype(arr: Any, name: str) -> None:
    """Enforce strict IEEE FP32/FP64 numeric discipline (`STRICT_FP32_POLICY_VIOLATION`)."""
    dtype = getattr(arr, "dtype", None)
    if dtype is None:
        return
    dtype_str = str(dtype).lower()
    if (
        "float16" in dtype_str
        or "bfloat16" in dtype_str
        or "float8" in dtype_str
        or "fp8" in dtype_str
        or dtype_str in {"f2", "<f2", ">f2", "e", "half"}
    ):
        raise ValueError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} has forbidden low-precision "
            f"dtype={dtype_str!r}; only IEEE FP32/FP64 (or integer/bool indices) are permitted"
        )


def _as_strict_fp64(
    values: Any, name: str, *, ndim: int | tuple[int, ...] | None = None
) -> np.ndarray:
    """Convert input to contiguous float64 after rejecting sub-FP32 dtypes."""
    _reject_low_precision_dtype(values, name)
    arr = np.asarray(values)
    _reject_low_precision_dtype(arr, name)
    if arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.object_):
        raise ValueError(f"{name} must be numeric FP32/FP64/int, got dtype={arr.dtype}")
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if ndim is not None:
        allowed = (ndim,) if isinstance(ndim, int) else tuple(ndim)
        if out.ndim not in allowed:
            raise ValueError(f"{name} must have ndim in {allowed}, got shape={out.shape}")
    return out


def _coerce_bool_mask(
    mask: Any | None,
    expected_shape: tuple[int, ...],
    name: str = "valid_mask",
) -> np.ndarray:
    """Safely convert bool/int/float mask to bool without turning `NaN` into `True`."""
    if mask is None:
        return np.ones(expected_shape, dtype=np.bool_)
    _reject_low_precision_dtype(mask, name)
    raw = np.asarray(mask)
    _reject_low_precision_dtype(raw, name)
    if raw.shape != expected_shape:
        raise ValueError(f"{name} shape mismatch: expected {expected_shape}, got {raw.shape}")
    if raw.dtype == np.bool_:
        return np.ascontiguousarray(raw, dtype=np.bool_)
    if np.issubdtype(raw.dtype, np.floating):
        return np.ascontiguousarray(np.isfinite(raw) & (raw > 0.5), dtype=np.bool_)
    if np.issubdtype(raw.dtype, np.integer):
        return np.ascontiguousarray(raw > 0, dtype=np.bool_)
    raise ValueError(f"{name} has unsupported dtype={raw.dtype}")


def validate_mode_a_timestamps(
    *,
    epoch_days: Any | None = None,
    ts_ns: Any | None = None,
    context: str = "audit",
) -> None:
    """Fail-closed Mode-A seal enforcing `< 2024-01-01T00:00:00Z` UTC."""
    if epoch_days is not None:
        _reject_low_precision_dtype(epoch_days, "epoch_days")
        arr = np.asarray(epoch_days)
        if arr.dtype == np.bool_:
            raise ValueError(f"epoch_days in {context} must be numeric, not bool")
        if arr.size > 0:
            if np.issubdtype(arr.dtype, np.floating):
                if not np.all(np.isfinite(arr)):
                    raise ModeBLeakageError(
                        f"MODE_A_SEAL_VIOLATION in {context}: non-finite epoch_days detected"
                    )
                max_day = float(np.max(arr))
                if max_day >= float(MODE_A_EPOCH_DAY_CUTOFF):
                    raise ModeBLeakageError(
                        f"MODE_A_SEAL_VIOLATION in {context}: max epoch_day={max_day} >= "
                        f"{MODE_A_EPOCH_DAY_CUTOFF} (Mode B forbidden)"
                    )
            else:
                max_day_i = int(np.max(arr))
                if max_day_i >= MODE_A_EPOCH_DAY_CUTOFF:
                    raise ModeBLeakageError(
                        f"MODE_A_SEAL_VIOLATION in {context}: max epoch_day={max_day_i} >= "
                        f"{MODE_A_EPOCH_DAY_CUTOFF} (Mode B forbidden)"
                    )
    if ts_ns is not None:
        _reject_low_precision_dtype(ts_ns, "ts_ns")
        arr_ns = np.asarray(ts_ns)
        if arr_ns.dtype == np.bool_:
            raise ValueError(f"ts_ns in {context} must be numeric, not bool")
        if arr_ns.size > 0:
            if np.issubdtype(arr_ns.dtype, np.floating):
                if not np.all(np.isfinite(arr_ns)):
                    raise ModeBLeakageError(
                        f"MODE_A_SEAL_VIOLATION in {context}: non-finite ts_ns detected"
                    )
                max_ns_f = float(np.max(arr_ns))
                if max_ns_f >= float(MODE_A_TS_NS_CUTOFF):
                    raise ModeBLeakageError(
                        f"MODE_A_SEAL_VIOLATION in {context}: max ts_ns={max_ns_f} >= "
                        f"{MODE_A_TS_NS_CUTOFF} (Mode B forbidden)"
                    )
            else:
                max_ns_i = int(np.max(arr_ns))
                if max_ns_i >= MODE_A_TS_NS_CUTOFF:
                    raise ModeBLeakageError(
                        f"MODE_A_SEAL_VIOLATION in {context}: max ts_ns={max_ns_i} >= "
                        f"{MODE_A_TS_NS_CUTOFF} (Mode B forbidden)"
                    )


def _scale_invariant_mean(x: np.ndarray) -> float:
    """Compute mean immune to sum overflow even at `1e305` scale."""
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return 0.0
    scale = float(np.max(np.abs(finite)))
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0
    val = scale * float(np.mean(finite / scale))
    return val if math.isfinite(val) else 0.0


def _scale_invariant_rms(x: np.ndarray) -> float:
    """Compute root-mean-square immune to `(1e200)^2 = +Inf` overflow."""
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return 0.0
    scale = float(np.max(np.abs(finite)))
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0
    u = finite / scale
    val = scale * math.sqrt(float(np.mean(u * u)))
    return val if math.isfinite(val) else 0.0


def _scale_invariant_std(x: np.ndarray, *, ddof: int = 1) -> float:
    """Compute std immune to `(1e200)^2 = +Inf` overflow and `(1e-200)^2 = 0` underflow."""
    finite = x[np.isfinite(x)]
    n = int(finite.size)
    if n <= ddof:
        return 0.0
    mu = _scale_invariant_mean(finite)
    centered = finite - mu
    scale = float(np.max(np.abs(centered)))
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0
    scaled = centered / scale
    val = scale * math.sqrt(float(np.sum(scaled * scaled)) / float(n - ddof))
    return val if math.isfinite(val) else 0.0


def _scale_invariant_moments(x: np.ndarray) -> tuple[float, float, float, float, int]:
    """Return `(mean, sample_std, skewness, non_excess_kurtosis, n_finite)` safely."""
    finite = x[np.isfinite(x)]
    n = int(finite.size)
    if n == 0:
        return 0.0, 0.0, 0.0, 3.0, 0
    mu = _scale_invariant_mean(finite)
    if n < 2:
        return mu, 0.0, 0.0, 3.0, n
    centered = finite - mu
    scale = float(np.max(np.abs(centered)))
    if not math.isfinite(scale) or scale == 0.0:
        return mu, 0.0, 0.0, 3.0, n
    u = centered / scale
    m2_u = float(np.mean(u * u))
    if m2_u <= 0.0 or not math.isfinite(m2_u):
        return mu, 0.0, 0.0, 3.0, n
    std_pop_u = math.sqrt(m2_u)
    std_sample = scale * math.sqrt(float(np.sum(u * u)) / float(n - 1))
    z = u / std_pop_u
    skew = float(np.mean(z * z * z))
    kurt_non_excess = float(np.mean(z * z * z * z))
    if not math.isfinite(skew):
        skew = 0.0
    if not math.isfinite(kurt_non_excess) or kurt_non_excess < 1.0:
        kurt_non_excess = 3.0
    return mu, std_sample, skew, kurt_non_excess, n


def _per_period_sharpe(returns: np.ndarray, *, risk_free_per_period: float = 0.0) -> float:
    """Overflow-safe per-period sample Sharpe ratio (`mean(r - rf) / std(r, ddof=1)`)."""
    finite = returns[np.isfinite(returns)]
    if finite.size < 2:
        return 0.0
    excess = finite - float(risk_free_per_period)
    sigma = _scale_invariant_std(excess, ddof=1)
    if sigma <= 0.0:
        return 0.0
    mu = _scale_invariant_mean(excess)
    sr = mu / sigma
    return sr if math.isfinite(sr) else 0.0


def _norm_cdf(z: float) -> float:
    """Exact IEEE FP64 standard normal CDF using `math.erfc`."""
    if not math.isfinite(z):
        return 1.0 if z > 0 else 0.0
    return 0.5 * math.erfc(-z / _SQRT_2)


def _norm_pdf(z: float) -> float:
    """Exact IEEE FP64 standard normal PDF."""
    if not math.isfinite(z):
        return 0.0
    return math.exp(-0.5 * z * z) / _SQRT_2PI


def _norm_ppf(p: float) -> float:
    """Exact IEEE FP64 standard normal inverse CDF via stdlib `statistics.NormalDist`."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be strictly in (0, 1), got {p}")
    return float(_STD_NORMAL.inv_cdf(p))


def _rankdata_average(x: np.ndarray) -> np.ndarray:
    """Exact 1-indexed tie-averaged ranks (`scipy.stats.rankdata(..., method='average')`)."""
    n = int(x.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * float(i + 1 + j)
        ranks_sorted[i:j] = avg_rank
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks_sorted
    return out


def _spearman_rank_ic(pred: np.ndarray, target: np.ndarray) -> float | None:
    """Scale-invariant Spearman rank correlation with exact tie averaging."""
    mask = np.isfinite(pred) & np.isfinite(target)
    n = int(np.sum(mask))
    if n < 3:
        return None
    rx = _rankdata_average(pred[mask])
    ry = _rankdata_average(target[mask])
    sx = _scale_invariant_std(rx, ddof=0)
    sy = _scale_invariant_std(ry, ddof=0)
    if sx <= 0.0 or sy <= 0.0:
        return None
    cx = (rx - float(np.mean(rx))) / sx
    cy = (ry - float(np.mean(ry))) / sy
    corr = float(np.mean(cx * cy))
    if not math.isfinite(corr):
        return None
    return float(max(-1.0, min(1.0, corr)))


def _distribution_summary(values: Sequence[float] | np.ndarray) -> dict[str, float | int | None]:
    """Summarize a numeric distribution cleanly for strict JSON reporting."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    n = int(finite.size)
    if n == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p05": None,
            "median": None,
            "p95": None,
            "max": None,
            "frac_positive": None,
        }
    return {
        "count": n,
        "mean": float(np.mean(finite)),
        "std": _scale_invariant_std(finite, ddof=1) if n >= 2 else 0.0,
        "min": float(np.min(finite)),
        "p05": float(np.percentile(finite, 5.0)),
        "median": float(np.percentile(finite, 50.0)),
        "p95": float(np.percentile(finite, 95.0)),
        "max": float(np.max(finite)),
        "frac_positive": float(np.mean(finite > 0.0)),
    }


def sanitize_json_strict(obj: Any) -> Any:
    """Recursively sanitize structures to strict RFC-8259 JSON-compatible values."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return sanitize_json_strict(dataclasses.asdict(obj))
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return sanitize_json_strict(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json_strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_json_strict(v) for v in obj]
    return str(obj)


def dumps_strict_json(obj: Any, *, indent: int | None = None) -> str:
    """Serialize object to strict RFC-8259 JSON (`allow_nan=False`)."""
    sanitized = sanitize_json_strict(obj)
    if indent is None:
        return json.dumps(sanitized, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(sanitized, sort_keys=True, indent=indent, allow_nan=False)


# ---------------------------------------------------------------------------
# Component 1: Exact Purged & Embargoed CPCV (`ml4t-cpcv`, Per-Family Standalone)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CPCVFoldSpec:
    fold_id: int
    test_group_ids: tuple[int, ...]
    train_indices: np.ndarray
    test_indices: np.ndarray
    purged_indices: np.ndarray
    embargoed_indices: np.ndarray
    train_retention_frac: float


@dataclass(frozen=True)
class CPCVPathSpec:
    path_id: int
    group_to_fold_id: tuple[int, ...]
    test_indices_ordered: np.ndarray


@dataclass(frozen=True)
class FamilyCPCVPBOReport:
    family: str
    family_description: str
    cross_family_mixing_policy: str
    n_samples: int
    n_groups: int
    n_test_groups: int
    n_splits: int
    n_paths: int
    horizon_bars: int
    embargo_bars: int
    n_candidates: int
    periods_per_year: float
    min_train_retention_frac: float
    mean_train_retention_frac: float
    retention_warning: bool
    pbo: float | None
    pbo_weak: float | None
    logit_summary: dict[str, float | int | None]
    path_sharpe_per_period_summary: dict[str, float | int | None]
    path_sharpe_annualized_summary: dict[str, float | int | None]
    selected_candidate_counts: dict[str, int]
    zero_leakage_verified: bool
    status: str


class CombinatorialPurgedCV:
    """Exact Purged & Embargoed Combinatorial Cross-Validation (`ml4t-cpcv`).

    Features:
    - Exact full-coverage `np.array_split(np.arange(n_samples), n_groups)` with
      ZERO dropped remainder observations (works identically on prime `T=101`).
    - Symmetric label-interval purging: removes every non-test sample `j` whose
      label span `[j, maturity[j]]` overlaps any test sample's label span
      `[t, maturity[t]]` (eliminating BOTH pre-test and post-test label leakage).
    - Exact post-test embargo (`embargo_bars` after each contiguous test block's
      maximum label maturity) to prevent serial-correlation spillover.
    - Deterministic exact assembly of `phi(N, k) = C(N - 1, k - 1)` complete
      out-of-sample backtest paths covering `0..n_samples-1` exactly once each.
    """

    def __init__(
        self,
        *,
        n_groups: int = 6,
        n_test_groups: int = 2,
        horizon_bars: int = 1,
        embargo_bars: int = 0,
        purge_post_test_overlap: bool = True,
        verify_zero_leakage: bool = True,
    ) -> None:
        if int(n_groups) < 3:
            raise ValueError(f"n_groups must be >= 3, got {n_groups}")
        if not (1 <= int(n_test_groups) < int(n_groups)):
            raise ValueError(
                f"n_test_groups must satisfy 1 <= k < n_groups ({n_groups}), got {n_test_groups}"
            )
        if int(horizon_bars) < 1:
            raise ValueError(f"horizon_bars must be >= 1, got {horizon_bars}")
        if int(embargo_bars) < 0:
            raise ValueError(f"embargo_bars must be >= 0, got {embargo_bars}")

        self.n_groups = int(n_groups)
        self.n_test_groups = int(n_test_groups)
        self.horizon_bars = int(horizon_bars)
        self.embargo_bars = int(embargo_bars)
        self.purge_post_test_overlap = bool(purge_post_test_overlap)
        self.verify_zero_leakage = bool(verify_zero_leakage)

    @property
    def n_splits(self) -> int:
        return math.comb(self.n_groups, self.n_test_groups)

    @property
    def n_paths(self) -> int:
        return math.comb(self.n_groups - 1, self.n_test_groups - 1)

    def _resolve_maturity_indices(
        self,
        n_samples: int,
        maturity_indices: Sequence[int] | np.ndarray | None,
    ) -> np.ndarray:
        idx = np.arange(n_samples, dtype=np.int64)
        if maturity_indices is None:
            return np.minimum(n_samples - 1, idx + (self.horizon_bars - 1))
        _reject_low_precision_dtype(maturity_indices, "maturity_indices")
        raw_mat = np.asarray(maturity_indices)
        if raw_mat.dtype == np.bool_ or not np.issubdtype(raw_mat.dtype, np.integer):
            raise ValueError(f"maturity_indices must contain integer indices (not {raw_mat.dtype})")
        mat = raw_mat.astype(np.int64, copy=False)
        if mat.shape != (n_samples,):
            raise ValueError(f"maturity_indices must have shape ({n_samples},), got {mat.shape}")
        if np.any(mat < idx):
            raise ValueError("maturity_indices must satisfy maturity_indices[t] >= t for all t")
        return np.minimum(n_samples - 1, mat)

    def split(
        self,
        n_samples: int,
        *,
        maturity_indices: Sequence[int] | np.ndarray | None = None,
    ) -> list[CPCVFoldSpec]:
        """Generate all `C(N, k)` purged and embargoed CPCV folds."""
        n = int(n_samples)
        if n < self.n_groups:
            raise ValueError(f"n_samples ({n}) must be >= n_groups ({self.n_groups}) for CPCV")
        mat = self._resolve_maturity_indices(n, maturity_indices)
        all_idx = np.arange(n, dtype=np.int64)
        groups = [np.asarray(g, dtype=np.int64) for g in np.array_split(all_idx, self.n_groups)]

        folds: list[CPCVFoldSpec] = []
        combos = list(itertools.combinations(range(self.n_groups), self.n_test_groups))

        for fold_id, test_group_ids in enumerate(combos):
            is_test = np.zeros(n, dtype=np.bool_)
            for g in test_group_ids:
                is_test[groups[g]] = True

            # Merge adjacent test groups into contiguous blocks [b_start, b_end]
            contiguous_blocks: list[tuple[int, int]] = []
            run_start = int(groups[test_group_ids[0]][0])
            run_end = int(groups[test_group_ids[0]][-1])
            for g in test_group_ids[1:]:
                g_start = int(groups[g][0])
                g_end = int(groups[g][-1])
                if g_start == run_end + 1:
                    run_end = g_end
                else:
                    contiguous_blocks.append((run_start, run_end))
                    run_start, run_end = g_start, g_end
            contiguous_blocks.append((run_start, run_end))

            is_purged = np.zeros(n, dtype=np.bool_)
            is_embargoed = np.zeros(n, dtype=np.bool_)

            for b_start, b_end in contiguous_blocks:
                max_test_mat = int(np.max(mat[b_start : b_end + 1]))
                # Pre-test overlap: j < b_start whose label [j, mat[j]] touches b_start
                pre_overlap = (~is_test) & (all_idx < b_start) & (mat >= b_start)
                is_purged |= pre_overlap

                if self.purge_post_test_overlap:
                    # Post-test overlap: j > b_end starting inside test horizon <= max_test_mat
                    post_overlap = (~is_test) & (all_idx > b_end) & (all_idx <= max_test_mat)
                    is_purged |= post_overlap
                    embargo_anchor = max_test_mat
                else:
                    embargo_anchor = b_end

                if self.embargo_bars > 0:
                    emb_hi = min(n - 1, embargo_anchor + self.embargo_bars)
                    emb_mask = (~is_test) & (all_idx > embargo_anchor) & (all_idx <= emb_hi)
                    is_embargoed |= emb_mask

            # Guarantee strict pairwise disjointness: purged takes precedence over embargoed
            is_embargoed &= (~is_purged) & (~is_test)
            is_train = (~is_test) & (~is_purged) & (~is_embargoed)
            train_idx = all_idx[is_train]
            test_idx = all_idx[is_test]
            purged_idx = all_idx[is_purged]
            embargoed_idx = all_idx[is_embargoed]
            non_test_count = int(n - test_idx.size)
            retention = float(train_idx.size / non_test_count) if non_test_count > 0 else 0.0

            if self.verify_zero_leakage:
                self._verify_fold_zero_leakage(
                    fold_id=fold_id,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    contiguous_blocks=contiguous_blocks,
                    mat=mat,
                )

            folds.append(
                CPCVFoldSpec(
                    fold_id=fold_id,
                    test_group_ids=tuple(int(g) for g in test_group_ids),
                    train_indices=train_idx,
                    test_indices=test_idx,
                    purged_indices=purged_idx,
                    embargoed_indices=embargoed_idx,
                    train_retention_frac=retention,
                )
            )

        return folds

    def _verify_fold_zero_leakage(
        self,
        *,
        fold_id: int,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
        contiguous_blocks: list[tuple[int, int]],
        mat: np.ndarray,
    ) -> None:
        if np.intersect1d(train_idx, test_idx).size > 0:
            raise RuntimeError(f"CPCV_LEAKAGE in fold {fold_id}: train/test overlap detected")
        if train_idx.size == 0:
            return
        train_mats = mat[train_idx]
        for b_start, b_end in contiguous_blocks:
            max_test_mat = int(np.max(mat[b_start : b_end + 1]))
            # No training label can reach into [b_start, b_end]
            bad_pre = (train_idx < b_start) & (train_mats >= b_start)
            if np.any(bad_pre):
                raise RuntimeError(
                    f"CPCV_PURGE_VIOLATION in fold {fold_id}: pre-test label overlap"
                )
            if self.purge_post_test_overlap:
                bad_post = (train_idx > b_end) & (train_idx <= max_test_mat)
                if np.any(bad_post):
                    raise RuntimeError(
                        f"CPCV_PURGE_VIOLATION in fold {fold_id}: post-test label overlap"
                    )
                emb_anchor = max_test_mat
            else:
                emb_anchor = b_end
            if self.embargo_bars > 0:
                bad_emb = (train_idx > emb_anchor) & (train_idx <= emb_anchor + self.embargo_bars)
                if np.any(bad_emb):
                    raise RuntimeError(
                        f"CPCV_EMBARGO_VIOLATION in fold {fold_id}: embargo zone breached"
                    )

    def assemble_backtest_paths(
        self,
        n_samples: int,
        folds: Sequence[CPCVFoldSpec] | None = None,
    ) -> list[CPCVPathSpec]:
        """Deterministically assemble all `phi(N, k) = C(N-1, k-1)` complete OOS paths."""
        n = int(n_samples)
        fold_list = list(folds) if folds is not None else self.split(n)
        if len(fold_list) != self.n_splits:
            raise ValueError(f"Expected {self.n_splits} folds, got {len(fold_list)}")
        groups = [
            np.asarray(g, dtype=np.int64)
            for g in np.array_split(np.arange(n, dtype=np.int64), self.n_groups)
        ]

        # Each group g appears in test set of exactly phi = C(N-1, k-1) folds.
        group_fold_queues: list[list[int]] = [[] for _ in range(self.n_groups)]
        for f in sorted(fold_list, key=lambda x: x.fold_id):
            for g in f.test_group_ids:
                group_fold_queues[g].append(f.fold_id)

        expected_phi = self.n_paths
        for g, q in enumerate(group_fold_queues):
            if len(q) != expected_phi:
                raise RuntimeError(
                    f"CPCV_PATH_INVARIANT_VIOLATION: group {g} appeared in {len(q)} folds, "
                    f"expected phi={expected_phi}"
                )

        paths: list[CPCVPathSpec] = []
        expected_full = np.arange(n, dtype=np.int64)
        for path_id in range(expected_phi):
            g_to_fold = tuple(int(group_fold_queues[g][path_id]) for g in range(self.n_groups))
            ordered = np.concatenate([groups[g] for g in range(self.n_groups)])
            if ordered.size != n or not np.array_equal(ordered, expected_full):
                raise RuntimeError(
                    f"CPCV_PATH_COVERAGE_VIOLATION on path {path_id}: incomplete index coverage"
                )
            paths.append(
                CPCVPathSpec(
                    path_id=path_id,
                    group_to_fold_id=g_to_fold,
                    test_indices_ordered=ordered,
                )
            )
        return paths


def evaluate_family_cpcv_pbo(
    family: str,
    candidate_returns: Any,
    *,
    n_groups: int = 6,
    n_test_groups: int = 2,
    horizon_bars: int = 1,
    embargo_bars: int = 0,
    maturity_indices: Sequence[int] | np.ndarray | None = None,
    periods_per_year: float = 252.0,
    risk_free_per_period: float = 0.0,
    candidate_names: Sequence[str] | None = None,
    epoch_days: Any | None = None,
    ts_ns: Any | None = None,
) -> FamilyCPCVPBOReport:
    """Compute standalone per-family CPCV OOS paths and Bailey et al. (2015) PBO.

    STRICT STANDALONE RULE:
    All `M` columns of `candidate_returns` MUST be hyperparameter/seed/trajectory
    candidates belonging strictly to the SINGLE canonical `family`. Passing candidates
    from multiple families is forbidden.
    """
    fam = validate_canonical_family(family)
    validate_mode_a_timestamps(epoch_days=epoch_days, ts_ns=ts_ns, context=f"cpcv_{fam}")

    ret = _as_strict_fp64(candidate_returns, "candidate_returns", ndim=(1, 2))
    if ret.ndim == 1:
        ret = ret[:, None]
    n_samples, n_candidates = int(ret.shape[0]), int(ret.shape[1])
    if n_candidates < 1:
        raise ValueError("candidate_returns must contain at least 1 candidate column")
    if candidate_names is not None:
        if len(candidate_names) != n_candidates:
            raise ValueError(
                f"candidate_names length {len(candidate_names)} != n_candidates {n_candidates}"
            )
        # Fail-closed guard: reject candidate names referencing a DIFFERENT canonical family
        for cname in candidate_names:
            for other in CANONICAL_FAMILIES:
                if other != fam and _FOREIGN_FAMILY_TOKEN_PATTERNS[other].search(str(cname)):
                    raise CrossFamilyMixingError(
                        f"CROSS_FAMILY_MIXING_FORBIDDEN: candidate_name {cname!r} references "
                        f"foreign family {other} inside standalone {fam} CPCV evaluation"
                    )
        names = [str(c) for c in candidate_names]
    else:
        names = [f"{fam}_cand_{i}" for i in range(n_candidates)]

    if epoch_days is not None and len(np.asarray(epoch_days)) != n_samples:
        raise ValueError("epoch_days length must match candidate_returns.shape[0]")
    if ts_ns is not None and len(np.asarray(ts_ns)) != n_samples:
        raise ValueError("ts_ns length must match candidate_returns.shape[0]")

    if n_samples < int(n_groups) * 2:
        return FamilyCPCVPBOReport(
            family=fam,
            family_description=CANONICAL_FAMILY_DESCRIPTIONS[fam],
            cross_family_mixing_policy=CROSS_FAMILY_POLICY_TAG,
            n_samples=n_samples,
            n_groups=int(n_groups),
            n_test_groups=int(n_test_groups),
            n_splits=math.comb(int(n_groups), int(n_test_groups)),
            n_paths=math.comb(int(n_groups) - 1, int(n_test_groups) - 1),
            horizon_bars=int(horizon_bars),
            embargo_bars=int(embargo_bars),
            n_candidates=n_candidates,
            periods_per_year=float(periods_per_year),
            min_train_retention_frac=0.0,
            mean_train_retention_frac=0.0,
            retention_warning=True,
            pbo=None,
            pbo_weak=None,
            logit_summary=_distribution_summary([]),
            path_sharpe_per_period_summary=_distribution_summary([]),
            path_sharpe_annualized_summary=_distribution_summary([]),
            selected_candidate_counts={},
            zero_leakage_verified=True,
            status="DEGENERATE_INSUFFICIENT_SAMPLES",
        )

    cpcv = CombinatorialPurgedCV(
        n_groups=n_groups,
        n_test_groups=n_test_groups,
        horizon_bars=horizon_bars,
        embargo_bars=embargo_bars,
        purge_post_test_overlap=True,
        verify_zero_leakage=True,
    )
    folds = cpcv.split(n_samples, maturity_indices=maturity_indices)
    paths = cpcv.assemble_backtest_paths(n_samples, folds=folds)
    groups = [
        np.asarray(g, dtype=np.int64)
        for g in np.array_split(np.arange(n_samples, dtype=np.int64), cpcv.n_groups)
    ]

    retentions = [f.train_retention_frac for f in folds]
    min_retention = float(min(retentions)) if retentions else 0.0
    mean_retention = float(np.mean(retentions)) if retentions else 0.0
    retention_warning = min_retention < 0.60

    if any(f.train_indices.size < 2 for f in folds):
        return FamilyCPCVPBOReport(
            family=fam,
            family_description=CANONICAL_FAMILY_DESCRIPTIONS[fam],
            cross_family_mixing_policy=CROSS_FAMILY_POLICY_TAG,
            n_samples=n_samples,
            n_groups=cpcv.n_groups,
            n_test_groups=cpcv.n_test_groups,
            n_splits=cpcv.n_splits,
            n_paths=cpcv.n_paths,
            horizon_bars=cpcv.horizon_bars,
            embargo_bars=cpcv.embargo_bars,
            n_candidates=n_candidates,
            periods_per_year=float(periods_per_year),
            min_train_retention_frac=min_retention,
            mean_train_retention_frac=mean_retention,
            retention_warning=True,
            pbo=None,
            pbo_weak=None,
            logit_summary=_distribution_summary([]),
            path_sharpe_per_period_summary=_distribution_summary([]),
            path_sharpe_annualized_summary=_distribution_summary([]),
            selected_candidate_counts={},
            zero_leakage_verified=True,
            status="DEGENERATE_EMPTY_TRAIN_FOLD",
        )

    fold_best_cand: dict[int, int] = {}
    selected_counts: dict[str, int] = {nm: 0 for nm in names}
    logits: list[float] = []

    for f in folds:
        is_scores = np.array(
            [
                _per_period_sharpe(
                    ret[f.train_indices, m], risk_free_per_period=risk_free_per_period
                )
                for m in range(n_candidates)
            ],
            dtype=np.float64,
        )
        oos_scores = np.array(
            [
                _per_period_sharpe(
                    ret[f.test_indices, m], risk_free_per_period=risk_free_per_period
                )
                for m in range(n_candidates)
            ],
            dtype=np.float64,
        )
        best_m = int(np.argmax(is_scores))  # deterministic tie-break on smallest index
        fold_best_cand[f.fold_id] = best_m
        selected_counts[names[best_m]] += 1

        if n_candidates >= 2:
            ranks_1_to_m = _rankdata_average(oos_scores)
            # Symmetric mid-rank quantile in (0, 1): median maps cleanly to 0.5 -> logit 0.0
            w_bar = float(ranks_1_to_m[best_m] / float(n_candidates + 1))
            w_bar = max(1e-12, min(1.0 - 1e-12, w_bar))
            logits.append(math.log(w_bar / (1.0 - w_bar)))

    # Assemble all phi(N, k) complete OOS backtest return paths
    ann_scale = math.sqrt(float(periods_per_year))
    path_sr_per_period: list[float] = []
    path_sr_ann: list[float] = []
    for path in paths:
        path_ret = np.empty(n_samples, dtype=np.float64)
        for g_idx, fold_id in enumerate(path.group_to_fold_id):
            best_m = fold_best_cand[fold_id]
            g_bars = groups[g_idx]
            path_ret[g_bars] = ret[g_bars, best_m]
        sr_p = _per_period_sharpe(path_ret, risk_free_per_period=risk_free_per_period)
        path_sr_per_period.append(sr_p)
        path_sr_ann.append(sr_p * ann_scale)

    if n_candidates >= 2:
        logit_arr = np.asarray(logits, dtype=np.float64)
        pbo = float(np.mean(logit_arr < 0.0))
        pbo_weak = float(np.mean(logit_arr <= 0.0))
        status = "OK"
    else:
        pbo = None
        pbo_weak = None
        status = "SINGLE_CANDIDATE_NO_SELECTION_PBO_NA"

    return FamilyCPCVPBOReport(
        family=fam,
        family_description=CANONICAL_FAMILY_DESCRIPTIONS[fam],
        cross_family_mixing_policy=CROSS_FAMILY_POLICY_TAG,
        n_samples=n_samples,
        n_groups=cpcv.n_groups,
        n_test_groups=cpcv.n_test_groups,
        n_splits=cpcv.n_splits,
        n_paths=cpcv.n_paths,
        horizon_bars=cpcv.horizon_bars,
        embargo_bars=cpcv.embargo_bars,
        n_candidates=n_candidates,
        periods_per_year=float(periods_per_year),
        min_train_retention_frac=min_retention,
        mean_train_retention_frac=mean_retention,
        retention_warning=retention_warning,
        pbo=pbo,
        pbo_weak=pbo_weak,
        logit_summary=_distribution_summary(logits),
        path_sharpe_per_period_summary=_distribution_summary(path_sr_per_period),
        path_sharpe_annualized_summary=_distribution_summary(path_sr_ann),
        selected_candidate_counts=selected_counts,
        zero_leakage_verified=True,
        status=status,
    )


# ---------------------------------------------------------------------------
# Component 2: Cryptographic `trial_register.jsonl` Verifier & Per-Period DSR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrialRegisterAudit:
    verified: bool
    files_verified: int
    total_entries: int
    global_dsr_counted: int
    per_family_dsr_counted: dict[str, int]
    per_family_market_dsr_counted: dict[str, dict[str, int]]
    unknown_family_entries: int
    head_sha256s: dict[str, str]


def _strict_json_loads(raw_line: str, *, context: str) -> dict[str, Any]:
    def _reject_const(tok: str) -> Any:
        raise TrialRegisterIntegrityError(
            f"TRIAL_REGISTER_NON_FINITE_JSON in {context}: forbidden JSON constant {tok!r}"
        )

    try:
        parsed = json.loads(raw_line, parse_constant=_reject_const)
    except TrialRegisterIntegrityError:
        raise
    except Exception as exc:
        raise TrialRegisterIntegrityError(
            f"TRIAL_REGISTER_MALFORMED_JSON in {context}: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise TrialRegisterIntegrityError(
            f"TRIAL_REGISTER_SCHEMA_ERROR in {context}: line must be a JSON object"
        )
    return parsed


def verify_and_load_trial_register(
    paths: str | Path | Sequence[str | Path],
    *,
    market: str | None = None,
) -> TrialRegisterAudit:
    """Cryptographically verify SHA-256-chained `trial_register.jsonl` file(s).

    Matches `AppendOnlyTrialRegister` contract byte-for-byte:
    - Genesis `prev_entry_sha256 == "0"*64` per register file.
    - `entry_sha256 == sha256(json.dumps(payload_without_entry_sha256, sort_keys=True,
      separators=(",", ":"), allow_nan=False))`.
    - Global unique `trial_id` across all verified register files.
    - Monotonic `seq` (`1, 2, ...`) within each register file when `seq` is present.
    - Strict RFC-8259 JSON (rejects `NaN` / `Infinity`).
    """
    path_list: list[Path]
    if isinstance(paths, (str, Path)):
        path_list = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]
    if not path_list:
        raise TrialRegisterIntegrityError("TRIAL_REGISTER_EMPTY_PATH_LIST: no files supplied")

    m_filter = None if market is None else str(market).strip().upper()
    seen_ids: set[str] = set()
    total_entries = 0
    global_dsr = 0
    per_family: dict[str, int] = {f: 0 for f in CANONICAL_FAMILIES}
    per_family_market: dict[str, dict[str, int]] = {f: {} for f in CANONICAL_FAMILIES}
    unknown_family_entries = 0
    head_sha256s: dict[str, str] = {}

    for reg_path in path_list:
        if not reg_path.is_file():
            raise TrialRegisterIntegrityError(f"TRIAL_REGISTER_NOT_FOUND: {reg_path}")
        prev_hash = TRIAL_REGISTER_GENESIS_HASH
        expected_seq = 1
        lines = reg_path.read_text(encoding="utf-8").splitlines()
        for lineno, raw in enumerate(lines, start=1):
            if not raw.strip():
                continue
            ctx = f"{reg_path.name}:{lineno}"
            rec = _strict_json_loads(raw, context=ctx)
            if rec.get("prev_entry_sha256") != prev_hash:
                raise TrialRegisterIntegrityError(
                    f"TRIAL_REGISTER_CHAIN_TAMPER at {ctx}: "
                    f"expected prev={prev_hash}, got {rec.get('prev_entry_sha256')}"
                )
            claimed = rec.get("entry_sha256")
            if not isinstance(claimed, str) or len(claimed) != 64:
                raise TrialRegisterIntegrityError(
                    f"TRIAL_REGISTER_INVALID_DIGEST at {ctx}: {claimed!r}"
                )
            payload = {k: v for k, v in rec.items() if k != "entry_sha256"}
            recomputed = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
                    "utf-8"
                )
            ).hexdigest()
            if claimed != recomputed:
                raise TrialRegisterIntegrityError(
                    f"TRIAL_REGISTER_DIGEST_TAMPER at {ctx}: {claimed} != {recomputed}"
                )
            if "trial_id" not in rec or not str(rec["trial_id"]).strip():
                raise TrialRegisterIntegrityError(f"TRIAL_REGISTER_MISSING_ID at {ctx}")
            tid = str(rec["trial_id"])
            if tid in seen_ids:
                raise TrialRegisterIntegrityError(f"TRIAL_REGISTER_DUPLICATE_ID at {ctx}: {tid}")
            seen_ids.add(tid)

            if "seq" in rec:
                if int(rec["seq"]) != expected_seq:
                    raise TrialRegisterIntegrityError(
                        f"TRIAL_REGISTER_SEQ_GAP at {ctx}: expected seq={expected_seq}, "
                        f"got {rec['seq']}"
                    )
            expected_seq += 1
            prev_hash = claimed
            total_entries += 1

            rec_market = str(rec.get("market", "UNKNOWN")).strip().upper()
            if m_filter is not None and rec_market != m_filter:
                continue
            if bool(rec.get("dsr_counted", True)):
                global_dsr += 1
                fam_raw = str(rec.get("family", "")).strip().upper()
                if fam_raw in per_family:
                    per_family[fam_raw] += 1
                    per_family_market[fam_raw][rec_market] = (
                        per_family_market[fam_raw].get(rec_market, 0) + 1
                    )
                else:
                    unknown_family_entries += 1

        head_sha256s[str(reg_path)] = prev_hash

    return TrialRegisterAudit(
        verified=True,
        files_verified=len(path_list),
        total_entries=total_entries,
        global_dsr_counted=global_dsr,
        per_family_dsr_counted=per_family,
        per_family_market_dsr_counted=per_family_market,
        unknown_family_entries=unknown_family_entries,
        head_sha256s=head_sha256s,
    )


def lo2002_effective_sample_size(
    returns: np.ndarray,
    *,
    max_lag: int | None = None,
) -> tuple[float, float, int]:
    """Compute Lo (2002) Bartlett-weighted autocorrelation-adjusted `T_eff`.

    Conservative clamp: `lrv_ratio = max(1.0, 1 + 2 * sum_{k=1..q} (1 - k/(q+1)) * rho_k)`
    so positive autocorrelation shrinks `T_eff`, while noisy negative autocorrelation
    never artificially inflates `T_eff > T`.
    Returns `(t_eff, lrv_ratio, lags_used)`.
    """
    finite = returns[np.isfinite(returns)]
    t_raw = int(finite.size)
    if t_raw < 4:
        return float(t_raw), 1.0, 0
    q = (
        int(max_lag)
        if max_lag is not None
        else min(10, max(1, int(math.floor(t_raw ** (1.0 / 3.0)))))
    )
    q = max(0, min(q, t_raw - 2))
    if q == 0:
        return float(t_raw), 1.0, 0

    scale0 = float(np.max(np.abs(finite)))
    if not math.isfinite(scale0) or scale0 == 0.0:
        return float(t_raw), 1.0, 0
    u0 = finite / scale0
    centered = u0 - float(np.mean(u0))
    scale = float(np.max(np.abs(centered)))
    if not math.isfinite(scale) or scale == 0.0:
        return float(t_raw), 1.0, 0
    u = centered / scale
    denom = float(np.dot(u, u))
    if denom <= 0.0 or not math.isfinite(denom):
        return float(t_raw), 1.0, 0

    weighted_sum = 0.0
    for k in range(1, q + 1):
        rho_k = float(np.dot(u[:-k], u[k:]) / denom)
        weight = 1.0 - float(k) / float(q + 1)
        weighted_sum += weight * rho_k

    lrv_ratio = max(1.0, 1.0 + 2.0 * weighted_sum)
    t_eff = max(2.0, float(t_raw) / lrv_ratio)
    return t_eff, lrv_ratio, q


def probabilistic_sharpe_ratio(
    sr_hat_per_period: float,
    sr_benchmark_per_period: float,
    n_obs: float,
    skewness: float,
    non_excess_kurtosis: float,
) -> tuple[float | None, float | None, float | None, str]:
    """Exact Bailey & López de Prado (2012/2014) Probabilistic Sharpe Ratio in PER-PERIOD units.

    CRITICAL: `non_excess_kurtosis` is `3.0` for Gaussian returns so `(kurt - 1) / 4 = 0.5`.
    Returns `(psr, z_score, sr_se, status)`.
    """
    if (
        not math.isfinite(sr_hat_per_period)
        or not math.isfinite(sr_benchmark_per_period)
        or not math.isfinite(n_obs)
        or not math.isfinite(skewness)
        or not math.isfinite(non_excess_kurtosis)
    ):
        return None, None, None, "DEGENERATE_NON_FINITE_INPUT"
    if n_obs < 4.0:
        return None, None, None, "DEGENERATE_INSUFFICIENT_OBS"

    var_num = (
        1.0
        - skewness * sr_hat_per_period
        + ((non_excess_kurtosis - 1.0) / 4.0) * (sr_hat_per_period**2)
    )
    if not math.isfinite(var_num) or var_num <= 0.0:
        return None, None, None, "DEGENERATE_NON_POSITIVE_VARIANCE"

    sr_se = math.sqrt(var_num / (n_obs - 1.0))
    if not math.isfinite(sr_se) or sr_se <= 0.0:
        return None, None, None, "DEGENERATE_ZERO_SE"

    z_score = (sr_hat_per_period - sr_benchmark_per_period) / sr_se
    psr = _norm_cdf(z_score)
    return psr, z_score, sr_se, "OK"


def expected_max_sharpe_ratio(
    n_trials: float,
    *,
    sr_std_across_trials: float,
) -> float:
    """Exact Bailey & López de Prado (2014) `E[max_{k=1..N} SR_k]` in per-period units."""
    if not math.isfinite(n_trials) or n_trials <= 1.0:
        return 0.0
    if not math.isfinite(sr_std_across_trials) or sr_std_across_trials <= 0.0:
        return 0.0
    p1 = max(1e-15, min(1.0 - 1e-15, 1.0 - 1.0 / float(n_trials)))
    p2 = max(1e-15, min(1.0 - 1e-15, 1.0 - 1.0 / (float(n_trials) * math.e)))
    z1 = _norm_ppf(p1)
    z2 = _norm_ppf(p2)
    return float(sr_std_across_trials) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)


def minimum_track_record_length(
    sr_hat_per_period: float,
    sr_benchmark_per_period: float,
    skewness: float,
    non_excess_kurtosis: float,
    *,
    confidence_level: float = 0.95,
) -> float | None:
    """Exact Bailey & López de Prado (2012) `MinTRL` in periods (returns `None` if unreachable)."""
    if not (0.5 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0.5, 1.0), got {confidence_level}")
    if (
        not math.isfinite(sr_hat_per_period)
        or not math.isfinite(sr_benchmark_per_period)
        or sr_hat_per_period <= sr_benchmark_per_period
    ):
        return None
    var_num = (
        1.0
        - skewness * sr_hat_per_period
        + ((non_excess_kurtosis - 1.0) / 4.0) * (sr_hat_per_period**2)
    )
    if not math.isfinite(var_num) or var_num <= 0.0:
        return None
    z_alpha = _norm_ppf(confidence_level)
    diff = sr_hat_per_period - sr_benchmark_per_period
    min_trl = 1.0 + var_num * ((z_alpha / diff) ** 2)
    return float(min_trl) if math.isfinite(min_trl) else None


def estimate_effective_independent_trials(
    family: str,
    candidate_returns: Any,
) -> dict[str, float | int | str]:
    """Estimate `N_eff` among a SINGLE family's correlated candidate trials."""
    fam = validate_canonical_family(family)
    mat = _as_strict_fp64(candidate_returns, "candidate_returns", ndim=(1, 2))
    if mat.ndim == 1:
        mat = mat[:, None]
    m = int(mat.shape[1])
    if m <= 1:
        return {
            "family": fam,
            "n_raw_candidates": m,
            "mean_offdiag_corr": 0.0,
            "n_eff_corr": float(m),
            "n_eff_entropy": float(m),
        }

    # Build finite pairwise standardized matrix cleanly
    cols = []
    for j in range(m):
        col = mat[:, j]
        fin = np.isfinite(col)
        if int(np.sum(fin)) < 3:
            continue
        s = _scale_invariant_std(col[fin], ddof=1)
        if s <= 0.0:
            continue
        cols.append(j)

    if len(cols) <= 1:
        return {
            "family": fam,
            "n_raw_candidates": m,
            "mean_offdiag_corr": 0.0,
            "n_eff_corr": 1.0,
            "n_eff_entropy": 1.0,
        }

    sub = mat[:, cols]
    row_ok = np.all(np.isfinite(sub), axis=1)
    sub = sub[row_ok]
    if sub.shape[0] < 3:
        return {
            "family": fam,
            "n_raw_candidates": m,
            "mean_offdiag_corr": 0.0,
            "n_eff_corr": float(len(cols)),
            "n_eff_entropy": float(len(cols)),
        }

    # Scale-invariant standardization per column (overflow-safe up to 1e308)
    z = np.empty_like(sub)
    for j in range(sub.shape[1]):
        col = sub[:, j]
        col_scale = float(np.max(np.abs(col)))
        u0 = col / col_scale
        u_c = u0 - float(np.mean(u0))
        sd_u = float(np.sqrt(float(np.mean(u_c * u_c))))
        z[:, j] = u_c / sd_u

    corr = np.clip((z.T @ z) / float(sub.shape[0]), -1.0, 1.0)
    k = int(corr.shape[0])
    off_mask = ~np.eye(k, dtype=np.bool_)
    rho_bar = float(np.clip(np.mean(corr[off_mask]), 0.0, 0.9999))
    n_eff_corr = 1.0 + float(k - 1) * (1.0 - rho_bar)

    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    eig_sum = float(np.sum(eigvals))
    if eig_sum > 0.0:
        p = eigvals / eig_sum
        p_pos = p[p > 1e-15]
        n_eff_entropy = float(math.exp(-float(np.sum(p_pos * np.log(p_pos)))))
    else:
        n_eff_entropy = 1.0

    return {
        "family": fam,
        "n_raw_candidates": m,
        "mean_offdiag_corr": rho_bar,
        "n_eff_corr": float(n_eff_corr),
        "n_eff_entropy": float(n_eff_entropy),
    }


def _classify_dsr(dsr: float | None) -> str:
    if dsr is None or not math.isfinite(dsr):
        return "DEGENERATE"
    if dsr > 0.95:
        return "STRONG"
    if dsr >= 0.80:
        return "MODERATE"
    return "NOISE"


@dataclass(frozen=True)
class FamilyDSRReport:
    family: str
    family_description: str
    cross_family_mixing_policy: str
    t_raw: int
    t_eff_lo2002: float
    lo2002_lrv_ratio: float
    lo2002_lags_used: int
    periods_per_year: float
    sr_hat_per_period: float | None
    sr_hat_annualized: float | None
    skewness: float
    non_excess_kurtosis: float
    psr_vs_zero: float | None
    n_trials_family: int
    n_trials_global: int
    trial_register_verified: bool
    sr_std_across_trials_used: float | None
    sr_std_source: str
    sr_benchmark_family_per_period: float | None
    sr_benchmark_global_per_period: float | None
    dsr_family: float | None
    dsr_global: float | None
    dsr_family_z: float | None
    dsr_global_z: float | None
    verdict_family: str
    verdict_global: str
    min_trl_vs_zero_periods: float | None
    min_trl_vs_zero_years: float | None
    min_trl_vs_family_sr0_periods: float | None
    min_trl_vs_global_sr0_periods: float | None
    status: str


def evaluate_family_dsr(
    family: str,
    returns: Any,
    *,
    n_trials_family: int | None = None,
    n_trials_global: int | None = None,
    trial_register_paths: str | Path | Sequence[str | Path] | None = None,
    trial_register_market: str | None = None,
    trial_sharpes_per_period: Sequence[float] | np.ndarray | None = None,
    sr_std_across_trials: float | None = None,
    periods_per_year: float = 252.0,
    risk_free_per_period: float = 0.0,
    use_lo2002_teff: bool = True,
    max_autocorr_lag: int | None = None,
    confidence_level: float = 0.95,
    epoch_days: Any | None = None,
    ts_ns: Any | None = None,
) -> FamilyDSRReport:
    """Compute standalone per-family PSR, DSR (`N_family` + conservative `N_global`), and MinTRL.

    All Sharpe ratios and benchmarks are computed strictly in PER-PERIOD units (NEVER
    substituting annualized Sharpe into the non-Normal standard error formula!).
    """
    fam = validate_canonical_family(family)
    validate_mode_a_timestamps(epoch_days=epoch_days, ts_ns=ts_ns, context=f"dsr_{fam}")

    reg_audit: TrialRegisterAudit | None = None
    if trial_register_paths is not None:
        reg_audit = verify_and_load_trial_register(
            trial_register_paths, market=trial_register_market
        )

    n_fam = (
        int(n_trials_family)
        if n_trials_family is not None
        else (
            max(1, int(reg_audit.per_family_dsr_counted.get(fam, 0)))
            if reg_audit is not None
            else 1
        )
    )
    n_glob = (
        int(n_trials_global)
        if n_trials_global is not None
        else (max(n_fam, int(reg_audit.global_dsr_counted)) if reg_audit is not None else n_fam)
    )
    if n_fam < 1 or n_glob < 1:
        raise ValueError(f"Trial counts must be >= 1, got family={n_fam}, global={n_glob}")
    if n_glob < n_fam:
        n_glob = n_fam

    arr = _as_strict_fp64(returns, "returns", ndim=1)
    if epoch_days is not None and len(np.asarray(epoch_days)) != arr.size:
        raise ValueError("epoch_days length must match returns length")
    if ts_ns is not None and len(np.asarray(ts_ns)) != arr.size:
        raise ValueError("ts_ns length must match returns length")

    finite = arr[np.isfinite(arr)] - float(risk_free_per_period)
    mu, sigma, skew, kurt_ne, t_raw = _scale_invariant_moments(finite)
    t_eff, lrv_ratio, lags_used = (
        lo2002_effective_sample_size(finite, max_lag=max_autocorr_lag)
        if use_lo2002_teff
        else (float(t_raw), 1.0, 0)
    )
    n_eff_for_test = t_eff if use_lo2002_teff else float(t_raw)

    if t_raw < 4 or sigma <= 0.0:
        return FamilyDSRReport(
            family=fam,
            family_description=CANONICAL_FAMILY_DESCRIPTIONS[fam],
            cross_family_mixing_policy=CROSS_FAMILY_POLICY_TAG,
            t_raw=t_raw,
            t_eff_lo2002=float(t_eff),
            lo2002_lrv_ratio=float(lrv_ratio),
            lo2002_lags_used=int(lags_used),
            periods_per_year=float(periods_per_year),
            sr_hat_per_period=None,
            sr_hat_annualized=None,
            skewness=float(skew),
            non_excess_kurtosis=float(kurt_ne),
            psr_vs_zero=None,
            n_trials_family=n_fam,
            n_trials_global=n_glob,
            trial_register_verified=reg_audit is not None,
            sr_std_across_trials_used=None,
            sr_std_source="degenerate",
            sr_benchmark_family_per_period=None,
            sr_benchmark_global_per_period=None,
            dsr_family=None,
            dsr_global=None,
            dsr_family_z=None,
            dsr_global_z=None,
            verdict_family="DEGENERATE",
            verdict_global="DEGENERATE",
            min_trl_vs_zero_periods=None,
            min_trl_vs_zero_years=None,
            min_trl_vs_family_sr0_periods=None,
            min_trl_vs_global_sr0_periods=None,
            status="DEGENERATE_ZERO_STD_OR_SHORT_SERIES",
        )

    sr_hat = mu / sigma
    sr_ann = sr_hat * math.sqrt(float(periods_per_year))

    # Cross-trial SR standard deviation (exact null scale 1/sqrt(T_eff - 1) unless specified)
    null_sr_std = 1.0 / math.sqrt(max(1.0, n_eff_for_test - 1.0))
    if sr_std_across_trials is not None:
        sr_std_used = float(sr_std_across_trials)
        if not math.isfinite(sr_std_used) or sr_std_used <= 0.0:
            raise ValueError(f"sr_std_across_trials must be finite > 0, got {sr_std_across_trials}")
        sr_std_source = "explicit"
    elif trial_sharpes_per_period is not None:
        ts_arr = _as_strict_fp64(trial_sharpes_per_period, "trial_sharpes_per_period", ndim=1)
        emp_std = _scale_invariant_std(ts_arr, ddof=1)
        sr_std_used = max(emp_std, null_sr_std)
        sr_std_source = "empirical_trials_floor_null"
    else:
        sr_std_used = null_sr_std
        sr_std_source = "null_1_over_sqrt_teff_minus_1"

    psr_zero, _, _, st_zero = probabilistic_sharpe_ratio(sr_hat, 0.0, n_eff_for_test, skew, kurt_ne)
    sr0_fam = expected_max_sharpe_ratio(n_fam, sr_std_across_trials=sr_std_used)
    sr0_glob = expected_max_sharpe_ratio(n_glob, sr_std_across_trials=sr_std_used)

    dsr_fam, dsr_fam_z, _, st_fam = probabilistic_sharpe_ratio(
        sr_hat, sr0_fam, n_eff_for_test, skew, kurt_ne
    )
    dsr_glob, dsr_glob_z, _, st_glob = probabilistic_sharpe_ratio(
        sr_hat, sr0_glob, n_eff_for_test, skew, kurt_ne
    )

    lrv_scale = float(lrv_ratio) if use_lo2002_teff else 1.0
    min_trl_zero_eff = minimum_track_record_length(
        sr_hat, 0.0, skew, kurt_ne, confidence_level=confidence_level
    )
    min_trl_fam_eff = minimum_track_record_length(
        sr_hat, sr0_fam, skew, kurt_ne, confidence_level=confidence_level
    )
    min_trl_glob_eff = minimum_track_record_length(
        sr_hat, sr0_glob, skew, kurt_ne, confidence_level=confidence_level
    )
    min_trl_zero = (
        None
        if min_trl_zero_eff is None
        else (
            float(min_trl_zero_eff * lrv_scale)
            if math.isfinite(min_trl_zero_eff * lrv_scale)
            else None
        )
    )
    min_trl_fam = (
        None
        if min_trl_fam_eff is None
        else (
            float(min_trl_fam_eff * lrv_scale)
            if math.isfinite(min_trl_fam_eff * lrv_scale)
            else None
        )
    )
    min_trl_glob = (
        None
        if min_trl_glob_eff is None
        else (
            float(min_trl_glob_eff * lrv_scale)
            if math.isfinite(min_trl_glob_eff * lrv_scale)
            else None
        )
    )

    status = "OK"
    for st in (st_zero, st_fam, st_glob):
        if st != "OK":
            status = st
            break

    return FamilyDSRReport(
        family=fam,
        family_description=CANONICAL_FAMILY_DESCRIPTIONS[fam],
        cross_family_mixing_policy=CROSS_FAMILY_POLICY_TAG,
        t_raw=t_raw,
        t_eff_lo2002=float(t_eff),
        lo2002_lrv_ratio=float(lrv_ratio),
        lo2002_lags_used=int(lags_used),
        periods_per_year=float(periods_per_year),
        sr_hat_per_period=float(sr_hat),
        sr_hat_annualized=float(sr_ann),
        skewness=float(skew),
        non_excess_kurtosis=float(kurt_ne),
        psr_vs_zero=psr_zero,
        n_trials_family=n_fam,
        n_trials_global=n_glob,
        trial_register_verified=reg_audit is not None,
        sr_std_across_trials_used=float(sr_std_used),
        sr_std_source=sr_std_source,
        sr_benchmark_family_per_period=float(sr0_fam),
        sr_benchmark_global_per_period=float(sr0_glob),
        dsr_family=dsr_fam,
        dsr_global=dsr_glob,
        dsr_family_z=dsr_fam_z,
        dsr_global_z=dsr_glob_z,
        verdict_family=_classify_dsr(dsr_fam),
        verdict_global=_classify_dsr(dsr_glob),
        min_trl_vs_zero_periods=min_trl_zero,
        min_trl_vs_zero_years=(
            None if min_trl_zero is None else float(min_trl_zero / float(periods_per_year))
        ),
        min_trl_vs_family_sr0_periods=min_trl_fam,
        min_trl_vs_global_sr0_periods=min_trl_glob,
        status=status,
    )


# ---------------------------------------------------------------------------
# Component 3: Strictly Causal 6-Regime Labeler & Per-Family Regime Audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalRegimeConfig:
    vol_window: int = 21
    min_vol_periods: int = 5
    rank_window: int = 252
    dd_window: int = 63
    trend_window: int = 21
    burn_in: int = 21
    calm_vol_pct_thresh: float = 0.33
    high_vol_pct_thresh: float = 0.67
    stress_vol_pct_thresh: float = 0.85
    stress_dd_thresh: float = 0.075
    crash_dd_thresh: float = 0.15
    crash_shock_z_thresh: float = 3.0
    trend_er_thresh: float = 0.35
    min_risk_scale: float = 0.25
    max_risk_scale: float = 1.0


@dataclass(frozen=True)
class CausalRegimeSeries:
    n_sessions: int
    valid_mask: np.ndarray
    realized_vol: np.ndarray
    vol_pct_rank: np.ndarray
    rolling_drawdown: np.ndarray
    shock_z: np.ndarray
    efficiency_ratio: np.ndarray
    regime_masks: dict[str, np.ndarray]
    causal_risk_scale: np.ndarray


class CausalMultiRegimeLabeler:
    """Strictly backward-looking (`<= t`, `0-ULP` future-perturbation invariant) 6-regime labeler.

    Classifies every post-burn-in session across 6 canonical market regimes:
    - `calm`, `stress`, `high_vol`, `crash` (volatility & drawdown stress spectrum)
    - `trending`, `mean_reverting` (directional efficiency / structural partition)

    Also computes a continuous causal risk scalar `causal_risk_scale[t] in [min_scale, 1.0]`
    driven strictly by `<= t - 1` market state (NEVER binary cash-timing, zero bar-`t` lookahead).
    """

    def __init__(self, config: CausalRegimeConfig | None = None) -> None:
        self.cfg = config if config is not None else CausalRegimeConfig()
        if self.cfg.vol_window < 2 or self.cfg.min_vol_periods < 2:
            raise ValueError("vol_window and min_vol_periods must be >= 2")
        if self.cfg.dd_window < 2 or self.cfg.trend_window < 2 or self.cfg.rank_window < 2:
            raise ValueError("dd_window, trend_window, and rank_window must be >= 2")
        if not (0.0 < self.cfg.min_risk_scale <= self.cfg.max_risk_scale):
            raise ValueError("min_risk_scale must satisfy 0 < min_risk_scale <= max_risk_scale")

    def label(
        self,
        market_returns: Any,
        *,
        epoch_days: Any | None = None,
        ts_ns: Any | None = None,
    ) -> CausalRegimeSeries:
        validate_mode_a_timestamps(epoch_days=epoch_days, ts_ns=ts_ns, context="causal_regimes")
        r_raw = _as_strict_fp64(market_returns, "market_returns", ndim=1)
        t_len = int(r_raw.size)
        if epoch_days is not None and len(np.asarray(epoch_days)) != t_len:
            raise ValueError("epoch_days length must match market_returns length")
        if ts_ns is not None and len(np.asarray(ts_ns)) != t_len:
            raise ValueError("ts_ns length must match market_returns length")

        # Replace non-finite bars with 0.0 for state carry while excluding them from valid_mask
        finite_bar = np.isfinite(r_raw)
        r = np.where(finite_bar, r_raw, 0.0)

        vol = np.full(t_len, np.nan, dtype=np.float64)
        vol_pct = np.full(t_len, np.nan, dtype=np.float64)
        dd = np.zeros(t_len, dtype=np.float64)
        shock_z = np.zeros(t_len, dtype=np.float64)
        eff_ratio = np.full(t_len, np.nan, dtype=np.float64)
        risk_scale = np.ones(t_len, dtype=np.float64)

        # Strictly causal equity curve using safe clipped returns (> -0.999999)
        eq = np.ones(t_len, dtype=np.float64)
        cur_eq = 1.0
        for t in range(t_len):
            step_r = max(-0.999999, float(r[t])) if finite_bar[t] else 0.0
            step_r_clamped = min(step_r, 1.0e6)
            cur_eq *= 1.0 + step_r_clamped
            if not math.isfinite(cur_eq):
                cur_eq = 1.0e300 if step_r_clamped >= 0.0 else 1.0e-300
            else:
                cur_eq = min(1.0e300, max(1.0e-300, cur_eq))
            eq[t] = cur_eq

            # 1. Strictly backward rolling realized volatility over [max(0, t-w+1) .. t]
            v_lo = max(0, t - self.cfg.vol_window + 1)
            v_slice = r_raw[v_lo : t + 1]
            v_fin = v_slice[np.isfinite(v_slice)]
            if v_fin.size >= self.cfg.min_vol_periods:
                vol[t] = _scale_invariant_std(v_fin, ddof=1)

            # 2. Strictly backward shock z-score using vol[t-1] (strictly < t)
            if t > 0 and finite_bar[t] and math.isfinite(vol[t - 1]) and vol[t - 1] > 0.0:
                shock_z[t] = float(r_raw[t] / vol[t - 1])

            # 3. Strictly backward rolling peak-to-trough drawdown over [max(0, t-dd_w+1) .. t]
            d_lo = max(0, t - self.cfg.dd_window + 1)
            peak_eq = float(np.max(eq[d_lo : t + 1]))
            dd[t] = max(0.0, 1.0 - eq[t] / peak_eq) if peak_eq > 0.0 else 0.0

            # 4. Strictly backward percentile rank of vol[t] over [max(0, t-rank_w+1) .. t]
            if math.isfinite(vol[t]):
                rk_lo = max(0, t - self.cfg.rank_window + 1)
                hist = vol[rk_lo : t + 1]
                hist_fin = hist[np.isfinite(hist)]
                if hist_fin.size > 0:
                    less = float(np.sum(hist_fin < vol[t]))
                    equal = float(np.sum(hist_fin == vol[t]))
                    vol_pct[t] = (less + 0.5 * equal) / float(hist_fin.size)

            # 5. Strictly backward Kaufman Efficiency Ratio over [max(0, t-tr_w+1) .. t]
            tr_lo = max(0, t - self.cfg.trend_window + 1)
            tr_slice = r_raw[tr_lo : t + 1]
            tr_fin = tr_slice[np.isfinite(tr_slice)]
            if tr_fin.size >= self.cfg.min_vol_periods:
                abs_scale = float(np.max(np.abs(tr_fin)))
                if abs_scale > 0.0 and math.isfinite(abs_scale):
                    u_tr = tr_fin / abs_scale
                    denom_tr = float(np.sum(np.abs(u_tr)))
                    eff_ratio[t] = abs(float(np.sum(u_tr))) / denom_tr if denom_tr > 0.0 else 0.0
                else:
                    eff_ratio[t] = 0.0

            # 6. Continuous causal risk scale for bar t using strictly <= t-1 state (never binary)
            if t > 0 and math.isfinite(vol_pct[t - 1]):
                vp_prev = float(vol_pct[t - 1])
                dd_prev = float(dd[t - 1])
                # Smoothly attenuate risk as lagged vol percentile and drawdown rise
                vol_atten = 1.0 - 0.55 * max(0.0, (vp_prev - 0.50) / 0.50)
                dd_atten = 1.0 / (1.0 + 4.0 * dd_prev)
                raw_sc = self.cfg.max_risk_scale * vol_atten * dd_atten
                risk_scale[t] = float(
                    max(self.cfg.min_risk_scale, min(self.cfg.max_risk_scale, raw_sc))
                )

        burn = min(t_len, max(0, int(self.cfg.burn_in)))
        valid = finite_bar & np.isfinite(vol_pct) & np.isfinite(eff_ratio)
        if burn > 0:
            valid[:burn] = False

        crash = valid & (
            (dd >= self.cfg.crash_dd_thresh) | (shock_z <= -self.cfg.crash_shock_z_thresh)
        )
        stress = (
            valid
            & (~crash)
            & ((dd >= self.cfg.stress_dd_thresh) | (vol_pct >= self.cfg.stress_vol_pct_thresh))
        )
        high_vol = valid & (vol_pct >= self.cfg.high_vol_pct_thresh)
        calm = (
            valid
            & (~crash)
            & (dd < self.cfg.stress_dd_thresh)
            & (vol_pct < self.cfg.calm_vol_pct_thresh)
        )
        trending = valid & (eff_ratio >= self.cfg.trend_er_thresh)
        mean_reverting = valid & (eff_ratio < self.cfg.trend_er_thresh)

        masks = {
            "calm": calm,
            "stress": stress,
            "high_vol": high_vol,
            "crash": crash,
            "trending": trending,
            "mean_reverting": mean_reverting,
        }
        return CausalRegimeSeries(
            n_sessions=t_len,
            valid_mask=valid,
            realized_vol=vol,
            vol_pct_rank=vol_pct,
            rolling_drawdown=dd,
            shock_z=shock_z,
            efficiency_ratio=eff_ratio,
            regime_masks=masks,
            causal_risk_scale=risk_scale,
        )


def _gaussian_crps(y_true: np.ndarray, y_pred: np.ndarray, sigma: np.ndarray) -> float | None:
    """Exact closed-form Gaussian CRPS averaged over finite valid entries."""
    ok = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(sigma) & (sigma > 0.0)
    if not np.any(ok):
        return None
    yt = y_true[ok]
    yp = y_pred[ok]
    sg = sigma[ok]
    z = (yt - yp) / sg
    # Vectorized exact normal CDF/PDF via erfc approximation-free loop/vector
    cdf_z = np.array([_norm_cdf(float(v)) for v in z], dtype=np.float64)
    pdf_z = np.exp(-0.5 * np.minimum(z * z, 700.0)) / _SQRT_2PI
    crps_vals = sg * (z * (2.0 * cdf_z - 1.0) + 2.0 * pdf_z - _INV_SQRT_PI)
    val = float(np.mean(crps_vals))
    return val if math.isfinite(val) else None


def _pinball_crps_from_quantiles(
    y_true: np.ndarray,
    quantiles_map: Mapping[float, np.ndarray],
) -> float | None:
    """Proper scoring rule quantile-integrated CRPS (`2 * integral_0^1 pinball(tau) dtau`).

    Uses exact trapezoidal integration over `[0, 1]` with zero boundary endpoints
    `(tau=0.0, loss=0.0)` and `(tau=1.0, loss=0.0)`, aligned with `MEM-AUD-1`.
    """
    taus = sorted(float(t) for t in quantiles_map)
    if not taus:
        return None
    if any(not (0.0 < t < 1.0) for t in taus):
        raise ValueError(f"Quantile levels must lie strictly in (0, 1), got {taus}")
    ok = np.isfinite(y_true)
    for t in taus:
        ok = ok & np.isfinite(quantiles_map[t])
    if not np.any(ok):
        return None
    yt = y_true[ok]
    losses: list[float] = []
    for t in taus:
        err = yt - quantiles_map[t][ok]
        pb = np.maximum(t * err, (t - 1.0) * err)
        losses.append(_scale_invariant_mean(pb))
    if len(taus) == 1:
        val = 2.0 * losses[0]
    else:
        t_ext = np.concatenate([[0.0], np.asarray(taus, dtype=np.float64), [1.0]])
        p_ext = np.concatenate([[0.0], np.asarray(losses, dtype=np.float64), [0.0]])
        val = float(2.0 * np.trapezoid(p_ext, t_ext))
    return val if math.isfinite(val) else None


def _p08_daily_clustered_var_hac_test(
    daily_breach_rates: np.ndarray,
    *,
    nominal_alpha: float = 0.05,
) -> tuple[float | None, float | None]:
    """P0-8 Daily-Clustered Newey-West Bartlett HAC two-sided test of VaR breach rate vs `alpha`."""
    finite = daily_breach_rates[np.isfinite(daily_breach_rates)]
    n = int(finite.size)
    if n < 5:
        return None, None
    diff = finite - float(nominal_alpha)
    mean_diff = float(np.mean(diff))
    centered = diff - mean_diff
    gamma0 = float(np.dot(centered, centered) / float(n))
    q = min(10, max(1, int(math.floor(n ** (1.0 / 3.0)))))
    lrv = gamma0
    for k in range(1, min(q, n - 1) + 1):
        w_k = 1.0 - float(k) / float(q + 1)
        gamma_k = float(np.dot(centered[:-k], centered[k:]) / float(n))
        lrv += 2.0 * w_k * gamma_k
    if lrv <= 1e-18 or not math.isfinite(lrv):
        if abs(mean_diff) <= 1e-15:
            return 0.0, 1.0
        # Deterministic constant mismatch (e.g., 100% or 0% daily breach vs 5% nominal):
        # exact rejection p = 0.0 with finite RFC-8259-safe signed z-sentinel.
        return float(math.copysign(1.0e6, mean_diff)), 0.0
    se = math.sqrt(lrv / float(n))
    z_stat = mean_diff / se
    p_val = float(2.0 * (1.0 - _norm_cdf(abs(z_stat))))
    return float(z_stat), p_val


def _max_drawdown(returns: np.ndarray) -> float | None:
    """Compute positive peak-to-trough max drawdown on a 1D return stream."""
    finite = returns[np.isfinite(returns)]
    if finite.size == 0:
        return None
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    for r in finite:
        eq *= 1.0 + max(-0.999999, float(r))
        if eq > peak:
            peak = eq
        dd = 1.0 - eq / peak if peak > 0.0 else 0.0
        if dd > max_dd:
            max_dd = dd
    return float(max_dd)


@dataclass(frozen=True)
class RegimeSliceMetrics:
    regime: str
    n_sessions: int
    n_valid_obs: int
    rank_ic_mean: float | None
    rank_ic_std: float | None
    rank_ic_ir: float | None
    crps: float | None
    crps_mode: str
    oos_r2: float | None
    mse: float | None
    mae: float | None
    calibration_bias: float | None
    var05_breach_rate: float | None
    var05_p08_hac_z: float | None
    var05_p08_hac_pvalue: float | None
    picp90: float | None
    picp90_calibration_error: float | None
    real_sr_2x_per_period: float | None
    real_sr_2x_annualized: float | None
    max_dd: float | None


@dataclass(frozen=True)
class PerFamilyRegimeAuditReport:
    family: str
    family_description: str
    market: str
    cross_family_mixing_policy: str
    n_sessions_total: int
    n_sessions_valid_regime: int
    periods_per_year: float
    overall: RegimeSliceMetrics
    per_regime: dict[str, RegimeSliceMetrics]
    best_regime_by_rank_ic: str | None
    worst_regime_by_rank_ic: str | None
    rank_ic_spread_across_regimes: float | None
    regime_fragility_flag: bool
    failure_modes: list[str]
    causal_risk_scaling_diagnostic: dict[str, float | None]


def _compute_slice_metrics(
    *,
    regime_name: str,
    sess_mask: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    valid_mask: np.ndarray,
    pred_sigma: np.ndarray | None,
    q05: np.ndarray | None,
    q50: np.ndarray | None,
    q95: np.ndarray | None,
    strategy_returns_2x: np.ndarray | None,
    periods_per_year: float,
) -> RegimeSliceMetrics:
    sess_idx = np.flatnonzero(sess_mask)
    n_sessions = int(sess_idx.size)
    if n_sessions == 0:
        return RegimeSliceMetrics(
            regime=regime_name,
            n_sessions=0,
            n_valid_obs=0,
            rank_ic_mean=None,
            rank_ic_std=None,
            rank_ic_ir=None,
            crps=None,
            crps_mode="none",
            oos_r2=None,
            mse=None,
            mae=None,
            calibration_bias=None,
            var05_breach_rate=None,
            var05_p08_hac_z=None,
            var05_p08_hac_pvalue=None,
            picp90=None,
            picp90_calibration_error=None,
            real_sr_2x_per_period=None,
            real_sr_2x_annualized=None,
            max_dd=None,
        )

    yp_sub = y_pred[sess_idx]
    yt_sub = y_true[sess_idx]
    vm_sub = valid_mask[sess_idx] & np.isfinite(yp_sub) & np.isfinite(yt_sub)
    n_obs = int(np.sum(vm_sub))

    # RankIC: cross-sectional per session if panel (N >= 3), else time-series across sessions
    if yp_sub.ndim == 2 and yp_sub.shape[1] >= 3:
        daily_ics: list[float] = []
        for i in range(n_sessions):
            m_row = vm_sub[i]
            if int(np.sum(m_row)) >= 3:
                ic = _spearman_rank_ic(yp_sub[i, m_row], yt_sub[i, m_row])
                if ic is not None:
                    daily_ics.append(ic)
        if daily_ics:
            ic_arr = np.asarray(daily_ics, dtype=np.float64)
            rank_ic_mean: float | None = float(np.mean(ic_arr))
            rank_ic_std: float | None = (
                _scale_invariant_std(ic_arr, ddof=1) if ic_arr.size >= 2 else 0.0
            )
            rank_ic_ir: float | None = (
                float(rank_ic_mean / rank_ic_std)
                if rank_ic_std is not None and rank_ic_std > 0.0
                else None
            )
        else:
            rank_ic_mean, rank_ic_std, rank_ic_ir = None, None, None
    else:
        flat_p = yp_sub[vm_sub]
        flat_y = yt_sub[vm_sub]
        rank_ic_mean = _spearman_rank_ic(flat_p, flat_y)
        rank_ic_std = None
        rank_ic_ir = None

    if n_obs > 0:
        vp = yp_sub[vm_sub]
        vy = yt_sub[vm_sub]
        err = vp - vy
        # Scale-invariant MSE, MAE & R^2 immune to 1e200 overflow
        err_rms = _scale_invariant_rms(err)
        if err_rms == 0.0:
            mse: float | None = 0.0
            mae: float | None = 0.0
        elif math.isfinite(err_rms):
            mse_val = err_rms * err_rms
            mse = mse_val if math.isfinite(mse_val) else None
            mae = _scale_invariant_mean(np.abs(err))
        else:
            mse, mae = None, None

        cal_bias: float | None = _scale_invariant_mean(err)
        if not math.isfinite(cal_bias):
            cal_bias = None

        y_std = _scale_invariant_std(vy, ddof=0)
        if y_std > 0.0 and math.isfinite(y_std) and math.isfinite(err_rms):
            ratio = err_rms / y_std
            r2_val = 1.0 - ratio * ratio
            oos_r2: float | None = float(r2_val) if math.isfinite(r2_val) else None
        else:
            oos_r2 = None
    else:
        mse, mae, cal_bias, oos_r2 = None, None, None, None

    # CRPS, VaR05 (+ P0-8 daily-clustered HAC), and PICP90
    q05_eff = q05[sess_idx] if q05 is not None else None
    q50_eff = q50[sess_idx] if q50 is not None else None
    q95_eff = q95[sess_idx] if q95 is not None else None
    sg_sub = pred_sigma[sess_idx] if pred_sigma is not None else None

    if sg_sub is not None:
        crps = _gaussian_crps(yt_sub[vm_sub], yp_sub[vm_sub], sg_sub[vm_sub]) if n_obs > 0 else None
        crps_mode = "gaussian_exact"
        if q05_eff is None:
            q05_eff = yp_sub - _Z_95_ONE_SIDED * sg_sub
        if q95_eff is None:
            q95_eff = yp_sub + _Z_95_ONE_SIDED * sg_sub
    elif q05_eff is not None and q95_eff is not None:
        q_map: dict[float, np.ndarray] = {0.05: q05_eff[vm_sub], 0.95: q95_eff[vm_sub]}
        if q50_eff is not None:
            q_map[0.50] = q50_eff[vm_sub]
        else:
            q_map[0.50] = yp_sub[vm_sub]
        crps = _pinball_crps_from_quantiles(yt_sub[vm_sub], q_map) if n_obs > 0 else None
        crps_mode = "quantile_pinball"
    else:
        crps = mae
        crps_mode = "mae_fallback_point_only"

    var05_rate: float | None = None
    var05_z: float | None = None
    var05_p: float | None = None
    if q05_eff is not None and n_obs > 0:
        q05_ok = vm_sub & np.isfinite(q05_eff)
        if np.any(q05_ok):
            breach_mat = yt_sub < q05_eff
            var05_rate = float(np.mean(breach_mat[q05_ok]))
            daily_breaches: list[float] = []
            for i in range(n_sessions):
                m_row = q05_ok[i] if q05_ok.ndim == 2 else np.asarray([q05_ok[i]])
                if np.any(m_row):
                    b_row = breach_mat[i] if breach_mat.ndim == 2 else np.asarray([breach_mat[i]])
                    daily_breaches.append(float(np.mean(b_row[m_row])))
            if daily_breaches:
                var05_z, var05_p = _p08_daily_clustered_var_hac_test(
                    np.asarray(daily_breaches, dtype=np.float64), nominal_alpha=0.05
                )

    picp90: float | None = None
    picp90_err: float | None = None
    if q05_eff is not None and q95_eff is not None and n_obs > 0:
        q90_ok = vm_sub & np.isfinite(q05_eff) & np.isfinite(q95_eff)
        if np.any(q90_ok):
            inside = (yt_sub >= q05_eff) & (yt_sub <= q95_eff)
            picp90 = float(np.mean(inside[q90_ok]))
            picp90_err = float(picp90 - 0.90)

    sr_p: float | None = None
    sr_a: float | None = None
    mdd: float | None = None
    if strategy_returns_2x is not None:
        r_sub = strategy_returns_2x[sess_idx]
        r_fin = r_sub[np.isfinite(r_sub)]
        if r_fin.size >= 2:
            sd_r = _scale_invariant_std(r_fin, ddof=1)
            if sd_r > 0.0:
                sr_p = float(_scale_invariant_mean(r_fin) / sd_r)
                sr_a = float(sr_p * math.sqrt(float(periods_per_year)))
            else:
                sr_p = 0.0
                sr_a = 0.0
        mdd = _max_drawdown(r_fin)

    return RegimeSliceMetrics(
        regime=regime_name,
        n_sessions=n_sessions,
        n_valid_obs=n_obs,
        rank_ic_mean=rank_ic_mean,
        rank_ic_std=rank_ic_std,
        rank_ic_ir=rank_ic_ir,
        crps=crps,
        crps_mode=crps_mode,
        oos_r2=oos_r2,
        mse=mse,
        mae=mae,
        calibration_bias=cal_bias,
        var05_breach_rate=var05_rate,
        var05_p08_hac_z=var05_z,
        var05_p08_hac_pvalue=var05_p,
        picp90=picp90,
        picp90_calibration_error=picp90_err,
        real_sr_2x_per_period=sr_p,
        real_sr_2x_annualized=sr_a,
        max_dd=mdd,
    )


def audit_family_by_regime(
    family: str,
    *,
    market: str,
    market_returns: Any,
    y_pred: Any,
    y_true: Any,
    valid_mask: Any | None = None,
    pred_sigma: Any | None = None,
    q05: Any | None = None,
    q50: Any | None = None,
    q95: Any | None = None,
    strategy_returns_2x: Any | None = None,
    regime_config: CausalRegimeConfig | None = None,
    periods_per_year: float = 252.0,
    epoch_days: Any | None = None,
    ts_ns: Any | None = None,
) -> PerFamilyRegimeAuditReport:
    """Audit ONE standalone family independently across all 6 causal market regimes.

    FM-8 Partition Discipline: evaluates strictly ONE `(family, market)` partition at a time.
    """
    fam = validate_canonical_family(family)
    mkt = str(market).strip().upper()
    if not mkt:
        raise ValueError("market must be a non-empty string (e.g. 'US', 'CN', 'CRYPTO')")
    validate_mode_a_timestamps(epoch_days=epoch_days, ts_ns=ts_ns, context=f"regime_{fam}_{mkt}")

    yp = _as_strict_fp64(y_pred, "y_pred", ndim=(1, 2))
    yt = _as_strict_fp64(y_true, "y_true", ndim=(1, 2))
    if yp.shape != yt.shape:
        raise ValueError(f"y_pred shape {yp.shape} != y_true shape {yt.shape}")
    t_len = int(yp.shape[0])

    mkt_ret = _as_strict_fp64(market_returns, "market_returns", ndim=1)
    if mkt_ret.size != t_len:
        raise ValueError(f"market_returns len {mkt_ret.size} != y_pred T={t_len}")

    vm = _coerce_bool_mask(valid_mask, yp.shape, name="valid_mask")

    def _opt_arr(val: Any | None, nm: str) -> np.ndarray | None:
        if val is None:
            return None
        a = _as_strict_fp64(val, nm, ndim=yp.ndim)
        if a.shape != yp.shape:
            raise ValueError(f"{nm} shape {a.shape} != y_pred shape {yp.shape}")
        return a

    sg = _opt_arr(pred_sigma, "pred_sigma")
    q05_a = _opt_arr(q05, "q05")
    q50_a = _opt_arr(q50, "q50")
    q95_a = _opt_arr(q95, "q95")

    strat_r: np.ndarray | None = None
    if strategy_returns_2x is not None:
        strat_r = _as_strict_fp64(strategy_returns_2x, "strategy_returns_2x", ndim=1)
        if strat_r.size != t_len:
            raise ValueError(f"strategy_returns_2x len {strat_r.size} != T={t_len}")

    labeler = CausalMultiRegimeLabeler(config=regime_config)
    regimes = labeler.label(mkt_ret, epoch_days=epoch_days, ts_ns=ts_ns)

    overall = _compute_slice_metrics(
        regime_name="overall",
        sess_mask=regimes.valid_mask,
        y_pred=yp,
        y_true=yt,
        valid_mask=vm,
        pred_sigma=sg,
        q05=q05_a,
        q50=q50_a,
        q95=q95_a,
        strategy_returns_2x=strat_r,
        periods_per_year=periods_per_year,
    )

    per_regime: dict[str, RegimeSliceMetrics] = {}
    for rname in CANONICAL_REGIMES:
        per_regime[rname] = _compute_slice_metrics(
            regime_name=rname,
            sess_mask=regimes.regime_masks[rname],
            y_pred=yp,
            y_true=yt,
            valid_mask=vm,
            pred_sigma=sg,
            q05=q05_a,
            q50=q50_a,
            q95=q95_a,
            strategy_returns_2x=strat_r,
            periods_per_year=periods_per_year,
        )

    # Identify per-family standalone strengths & failure modes
    ics_by_reg = {
        rname: m.rank_ic_mean
        for rname, m in per_regime.items()
        if m.rank_ic_mean is not None and m.n_sessions >= 3
    }
    if ics_by_reg:
        best_reg: str | None = max(ics_by_reg, key=lambda k: ics_by_reg[k])
        worst_reg: str | None = min(ics_by_reg, key=lambda k: ics_by_reg[k])
        ic_spread: float | None = float(ics_by_reg[best_reg] - ics_by_reg[worst_reg])
    else:
        best_reg, worst_reg, ic_spread = None, None, None

    failure_modes: list[str] = []
    for rname, m in per_regime.items():
        if m.n_sessions < 3:
            continue
        tag = rname.upper()
        if m.rank_ic_mean is not None and m.rank_ic_mean < 0.0:
            failure_modes.append(f"{tag}_NEGATIVE_RANK_IC")
        if m.var05_breach_rate is not None and m.var05_breach_rate > 0.08:
            failure_modes.append(f"{tag}_VAR05_TAIL_UNDERCOVERAGE")
        if m.picp90 is not None and abs(m.picp90 - 0.90) > 0.08:
            failure_modes.append(f"{tag}_PICP90_MISCALIBRATED")
        if m.real_sr_2x_annualized is not None and m.real_sr_2x_annualized < 0.0:
            failure_modes.append(f"{tag}_NEGATIVE_REAL_SR_2X")

    pos_ic_regs = sum(1 for v in ics_by_reg.values() if v > 0.0)
    neg_stress_or_crash = any(
        per_regime[r].rank_ic_mean is not None and per_regime[r].rank_ic_mean < 0.0
        for r in ("stress", "crash")
        if per_regime[r].n_sessions >= 3
    )
    fragile = bool(
        (len(ics_by_reg) >= 3 and pos_ic_regs <= 2 and neg_stress_or_crash)
        or (ic_spread is not None and ic_spread > 0.15 and neg_stress_or_crash)
    )

    # Continuous causal risk-scaling diagnostic (strictly lagged <= t-1, NEVER binary cash timing)
    risk_diag: dict[str, float | None] = {
        "mean_causal_risk_scale": (
            float(np.mean(regimes.causal_risk_scale[regimes.valid_mask]))
            if np.any(regimes.valid_mask)
            else None
        ),
        "min_causal_risk_scale": (
            float(np.min(regimes.causal_risk_scale[regimes.valid_mask]))
            if np.any(regimes.valid_mask)
            else None
        ),
        "unscaled_sr_2x_ann": overall.real_sr_2x_annualized,
        "causal_scaled_sr_2x_ann": None,
        "unscaled_max_dd": overall.max_dd,
        "causal_scaled_max_dd": None,
    }
    if strat_r is not None and np.any(regimes.valid_mask):
        scaled_r = strat_r[regimes.valid_mask] * regimes.causal_risk_scale[regimes.valid_mask]
        scaled_fin = scaled_r[np.isfinite(scaled_r)]
        if scaled_fin.size >= 2:
            sd_sc = _scale_invariant_std(scaled_fin, ddof=1)
            risk_diag["causal_scaled_sr_2x_ann"] = (
                float((np.mean(scaled_fin) / sd_sc) * math.sqrt(float(periods_per_year)))
                if sd_sc > 0.0
                else 0.0
            )
        risk_diag["causal_scaled_max_dd"] = _max_drawdown(scaled_fin)

    return PerFamilyRegimeAuditReport(
        family=fam,
        family_description=CANONICAL_FAMILY_DESCRIPTIONS[fam],
        market=mkt,
        cross_family_mixing_policy=CROSS_FAMILY_POLICY_TAG,
        n_sessions_total=t_len,
        n_sessions_valid_regime=int(np.sum(regimes.valid_mask)),
        periods_per_year=float(periods_per_year),
        overall=overall,
        per_regime=per_regime,
        best_regime_by_rank_ic=best_reg,
        worst_regime_by_rank_ic=worst_reg,
        rank_ic_spread_across_regimes=ic_spread,
        regime_fragility_flag=fragile,
        failure_modes=failure_modes,
        causal_risk_scaling_diagnostic=risk_diag,
    )


def compare_standalone_families_side_by_side(
    per_family_reports: Mapping[str, PerFamilyRegimeAuditReport],
) -> dict[str, Any]:
    """Tabulate independent standalone family regime profiles WITHOUT ANY cross-family blending.

    Explicitly enforces `cross_family_blending_performed = False`.
    """
    validated: dict[str, PerFamilyRegimeAuditReport] = {}
    for key, rep in per_family_reports.items():
        fam = validate_canonical_family(key)
        if not isinstance(rep, PerFamilyRegimeAuditReport):
            raise TypeError(f"Expected PerFamilyRegimeAuditReport for {fam}")
        if rep.family != fam:
            raise CrossFamilyMixingError(
                f"CROSS_FAMILY_MIXING_FORBIDDEN: dict key {fam!r} "
                f"mismatches report.family={rep.family!r}"
            )
        validated[fam] = rep

    markets = sorted({rep.market for rep in validated.values()})
    if len(markets) > 1:
        raise ValueError(
            f"FM8_MARKET_PARTITION_VIOLATION: cannot mix markets {markets} "
            "in one side-by-side table"
        )

    regime_table: dict[str, dict[str, Any]] = {}
    for rname in ("overall", *CANONICAL_REGIMES):
        per_fam_row: dict[str, dict[str, float | int | str | None]] = {}
        leader_rank_ic: str | None = None
        best_ic = -math.inf
        leader_sr_2x: str | None = None
        best_sr = -math.inf

        for fam in CANONICAL_FAMILIES:
            if fam not in validated:
                continue
            rep = validated[fam]
            sl = rep.overall if rname == "overall" else rep.per_regime[rname]
            per_fam_row[fam] = {
                "n_sessions": sl.n_sessions,
                "rank_ic_mean": sl.rank_ic_mean,
                "crps": sl.crps,
                "crps_mode": sl.crps_mode,
                "oos_r2": sl.oos_r2,
                "var05_breach_rate": sl.var05_breach_rate,
                "picp90": sl.picp90,
                "real_sr_2x_annualized": sl.real_sr_2x_annualized,
                "max_dd": sl.max_dd,
            }
            if sl.rank_ic_mean is not None and sl.rank_ic_mean > best_ic:
                best_ic = sl.rank_ic_mean
                leader_rank_ic = fam
            if sl.real_sr_2x_annualized is not None and sl.real_sr_2x_annualized > best_sr:
                best_sr = sl.real_sr_2x_annualized
                leader_sr_2x = fam

        crps_modes_present = sorted(
            {
                str(row["crps_mode"])
                for row in per_fam_row.values()
                if row.get("crps_mode") is not None
            }
        )
        regime_table[rname] = {
            "standalone_families": per_fam_row,
            "standalone_leader_by_rank_ic": leader_rank_ic,
            "standalone_leader_by_real_sr_2x": leader_sr_2x,
            "crps_modes_present": crps_modes_present,
            "crps_modes_uniform": len(crps_modes_present) <= 1,
            "crps_comparison_warning": (
                None
                if len(crps_modes_present) <= 1
                else "NON_UNIFORM_CRPS_MODES_DO_NOT_COMPARE_NUMERICALLY"
            ),
        }

    return {
        "market": markets[0] if markets else None,
        "families_audited": sorted(validated.keys()),
        "cross_family_mixing_policy": CROSS_FAMILY_POLICY_TAG,
        "cross_family_blending_performed": False,
        "regime_comparison": regime_table,
    }


# ---------------------------------------------------------------------------
# Component 4: Fail-Closed Zero Cross-Family Leakage / Independence Auditor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BufferSpan:
    family: str
    key: str
    backend: str
    lo: int
    hi: int


def _numpy_byte_bounds(arr: np.ndarray) -> tuple[int, int]:
    """Compute exact tight `[low, high)` byte bounds for any NumPy view (NumPy 1.x & 2.x)."""
    array_utils = getattr(np.lib, "array_utils", None)
    if array_utils is not None and hasattr(array_utils, "byte_bounds"):
        lo, hi = array_utils.byte_bounds(arr)
        return int(lo), int(hi)
    ptr = int(arr.__array_interface__["data"][0])
    if ptr == 0 or arr.size == 0:
        return 0, 0
    low = ptr
    high = ptr
    for dim, stride in zip(arr.shape, arr.strides, strict=True):
        if dim > 1:
            span = (int(dim) - 1) * int(stride)
            if span < 0:
                low += span
            else:
                high += span
    return low, high + int(arr.itemsize)


def _extract_buffer_spans(
    family: str,
    container: Any,
    prefix: str = "",
    *,
    _seen_ids: set[int] | None = None,
) -> list[BufferSpan]:
    """Recursively extract exact memory spans `[lo, hi)` from NumPy, Torch, and Modules.

    Supports `np.ndarray`, `torch.Tensor`, `torch.nn.Module` (`named_parameters` +
    `named_buffers`), nested mappings/sequences, and custom state containers with cycle guard.
    """
    spans: list[BufferSpan] = []
    seen = _seen_ids if _seen_ids is not None else set()

    if isinstance(container, np.ndarray):
        if container.size > 0 and container.nbytes > 0:
            lo_i, hi_i = _numpy_byte_bounds(container)
            if lo_i != 0 and hi_i > lo_i:
                spans.append(
                    BufferSpan(
                        family=family,
                        key=prefix or "<ndarray>",
                        backend="numpy",
                        lo=lo_i,
                        hi=hi_i,
                    )
                )
        return spans

    # Support torch.Tensor cleanly without making torch a hard import dependency
    if hasattr(container, "untyped_storage") and hasattr(container, "data_ptr"):
        try:
            numel = int(container.numel())
            if numel > 0:
                storage = container.untyped_storage()
                s_ptr = int(storage.data_ptr())
                s_nbytes = int(storage.nbytes())
                if s_ptr != 0 and s_nbytes > 0:
                    spans.append(
                        BufferSpan(
                            family=family,
                            key=prefix or "<tensor>",
                            backend="torch",
                            lo=s_ptr,
                            hi=s_ptr + s_nbytes,
                        )
                    )
                return spans
        except Exception:
            pass

    obj_id = id(container)
    if obj_id in seen:
        return spans
    seen.add(obj_id)

    # Support torch.nn.Module via named_parameters + named_buffers
    if callable(getattr(container, "named_parameters", None)) and callable(
        getattr(container, "named_buffers", None)
    ):
        for pname, param in container.named_parameters():
            sub_k = f"{prefix}.param.{pname}" if prefix else f"param.{pname}"
            spans.extend(_extract_buffer_spans(family, param, sub_k, _seen_ids=seen))
        for bname, buf in container.named_buffers():
            sub_k = f"{prefix}.buf.{bname}" if prefix else f"buf.{bname}"
            spans.extend(_extract_buffer_spans(family, buf, sub_k, _seen_ids=seen))
        return spans

    if isinstance(container, Mapping):
        for k, v in container.items():
            sub_k = f"{prefix}.{k}" if prefix else str(k)
            spans.extend(_extract_buffer_spans(family, v, sub_k, _seen_ids=seen))
    elif isinstance(container, (list, tuple, set)):
        for i, v in enumerate(container):
            sub_k = f"{prefix}[{i}]"
            spans.extend(_extract_buffer_spans(family, v, sub_k, _seen_ids=seen))
    elif hasattr(container, "__dict__"):
        for k, v in vars(container).items():
            if not str(k).startswith("__"):
                sub_k = f"{prefix}.{k}" if prefix else str(k)
                spans.extend(_extract_buffer_spans(family, v, sub_k, _seen_ids=seen))
    return spans


def _collect_all_mapping_keys(obj: Any, prefix: str = "", *, max_depth: int = 8) -> list[str]:
    """Recursively collect all nested mapping keys inside a checkpoint dictionary."""
    if max_depth <= 0 or not isinstance(obj, Mapping):
        return []
    keys: list[str] = []
    for k, v in obj.items():
        ks = str(k)
        full = f"{prefix}.{ks}" if prefix else ks
        keys.append(ks)
        if prefix:
            keys.append(full)
        if isinstance(v, Mapping):
            keys.extend(_collect_all_mapping_keys(v, full, max_depth=max_depth - 1))
    return keys


def _hash_state_dict_payload(state_dict: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over sorted tensor/array payloads in a checkpoint state dict."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys(), key=str):
        val = state_dict[key]
        h.update(str(key).encode("utf-8"))
        h.update(b"\x00")
        if isinstance(val, np.ndarray):
            arr = np.ascontiguousarray(val)
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(str(arr.shape).encode("utf-8"))
            h.update(arr.tobytes())
        elif hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
            arr = np.ascontiguousarray(val.detach().cpu().numpy())
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(str(arr.shape).encode("utf-8"))
            h.update(arr.tobytes())
        else:
            h.update(dumps_strict_json(val).encode("utf-8"))
        h.update(b"\xff")
    return h.hexdigest()


def _flatten_numeric_leaves(obj: Any, prefix: str = "") -> dict[str, float]:
    """Extract all finite/non-finite numeric scalars for exact `0-ULP` diffing."""
    out: dict[str, float] = {}
    sanitized = sanitize_json_strict(obj)
    if isinstance(sanitized, bool) or sanitized is None or isinstance(sanitized, str):
        return out
    if isinstance(sanitized, (int, float)):
        out[prefix or "<root>"] = float(sanitized)
        return out
    if isinstance(sanitized, Mapping):
        for k, v in sanitized.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_numeric_leaves(v, sub))
    elif isinstance(sanitized, list):
        for i, v in enumerate(sanitized):
            sub = f"{prefix}[{i}]"
            out.update(_flatten_numeric_leaves(v, sub))
    return out


def _poison_value_adversarially(val: Any, *, inplace_arrays: bool = False) -> Any:
    """Adversarially corrupt another family's predictions, states, scalars, or RL policies.

    Handles non-contiguous Torch tensors cleanly via `.contiguous()` / `.reshape(-1)`,
    poisons scalar `int`/`bool`/`float`, and supports in-place array/tensor mutation so
    shared-memory aliases across families are exposed immediately during perturbation probes.
    """
    if isinstance(val, np.ndarray):
        arr = val if (inplace_arrays and val.flags.writeable) else np.array(val, copy=True)
        if np.issubdtype(arr.dtype, np.floating):
            poisoned = -1.0e4 * np.nan_to_num(arr, nan=1.0, posinf=1.0, neginf=-1.0) + 9999.0
            if poisoned.size > 0:
                poisoned.flat[0] = np.nan
            if inplace_arrays and val.flags.writeable:
                arr[...] = poisoned
                return arr
            return poisoned
        if np.issubdtype(arr.dtype, np.integer):
            poisoned_i = -arr + 1337
            if inplace_arrays and val.flags.writeable:
                arr[...] = poisoned_i
                return arr
            return poisoned_i
        if arr.dtype == np.bool_:
            poisoned_b = ~arr
            if inplace_arrays and val.flags.writeable:
                arr[...] = poisoned_b
                return arr
            return poisoned_b
        return arr
    if hasattr(val, "clone") and hasattr(val, "is_floating_point"):
        if inplace_arrays:
            try:
                t_ref = val.detach()
                if t_ref.is_floating_point():
                    t_ref.mul_(-1.0e4).add_(9999.0)
                    if t_ref.numel() > 0:
                        t_ref.reshape(-1)[0] = float("nan")
                elif t_ref.dtype.name == "bool" or str(t_ref.dtype).endswith("bool"):
                    t_ref.logical_not_()
                else:
                    t_ref.neg_().add_(1337)
                return val
            except Exception:
                pass
        t = val.detach().clone().contiguous()
        if t.is_floating_point():
            t = -1.0e4 * t + 9999.0
            if t.numel() > 0:
                t.reshape(-1)[0] = float("nan")
        elif str(t.dtype).endswith("bool"):
            t = ~t
        else:
            t = -t + 1337
        return t
    if isinstance(val, Mapping):
        return {
            k: _poison_value_adversarially(v, inplace_arrays=inplace_arrays) for k, v in val.items()
        }
    if isinstance(val, list):
        return [_poison_value_adversarially(v, inplace_arrays=inplace_arrays) for v in val]
    if isinstance(val, tuple):
        return tuple(_poison_value_adversarially(v, inplace_arrays=inplace_arrays) for v in val)
    if isinstance(val, bool):
        return not val
    if isinstance(val, int):
        return -val + 1337
    if isinstance(val, float):
        return -1.0e4 * val + 9999.0
    return val


@dataclass(frozen=True)
class CrossFamilyIndependenceAuditReport:
    verified: bool
    families_audited: tuple[str, ...]
    shared_pointer_violations: int
    checkpoint_violations: int
    zero_ulp_perturbation_violations: int
    max_abs_cross_family_diff: float
    details: dict[str, Any]


class ZeroCrossFamilyIndependenceAuditor:
    """Fail-closed isolation verifier proving `100%` self-contained standalone families.

    Checks:
    1. Zero shared parameter / buffer / persistent-memory / RL-policy memory pointers
       across any pair `(family_a, family_b)` (`family_a != family_b`).
    2. Checkpoint metadata provenance (`family` matches strictly), zero forbidden
       cross-family mixing keys, zero foreign-family parameter keys, and zero
       duplicate weight digests across distinct families.
    3. Live `0-ULP` cross-family perturbation independence: adversarially corrupting
       all companion families produces literal `0.0` (`0-ULP`) change to `target_family`.
    """

    def audit_zero_shared_memory_pointers(
        self,
        family_state_maps: Mapping[str, Any],
        *,
        fail_closed: bool = True,
        allow_empty_family_buffers: bool = False,
    ) -> dict[str, Any]:
        validated_families: list[str] = []
        all_spans: list[BufferSpan] = []
        empty_families: list[str] = []
        for raw_fam, state_obj in family_state_maps.items():
            fam = validate_canonical_family(raw_fam)
            validated_families.append(fam)
            fam_spans = _extract_buffer_spans(fam, state_obj)
            if len(fam_spans) == 0:
                empty_families.append(fam)
            all_spans.extend(fam_spans)

        violations: list[dict[str, Any]] = []
        if empty_families and not allow_empty_family_buffers:
            for ef in empty_families:
                violations.append(
                    {
                        "family_a": ef,
                        "key_a": "<empty>",
                        "family_b": ef,
                        "key_b": "<empty>",
                        "backend": "none",
                        "overlap_bytes": 0,
                        "reason": "ZERO_BUFFERS_INSPECTED_FAIL_CLOSED",
                    }
                )

        n_spans = len(all_spans)
        for i in range(n_spans):
            a = all_spans[i]
            for j in range(i + 1, n_spans):
                b = all_spans[j]
                if a.family == b.family:
                    continue
                if a.lo < b.hi and b.lo < a.hi:
                    violations.append(
                        {
                            "family_a": a.family,
                            "key_a": a.key,
                            "family_b": b.family,
                            "key_b": b.key,
                            "backend": f"{a.backend}/{b.backend}",
                            "overlap_bytes": int(min(a.hi, b.hi) - max(a.lo, b.lo)),
                        }
                    )

        report = {
            "verified": len(violations) == 0,
            "families_checked": sorted(validated_families),
            "total_buffers_inspected": n_spans,
            "empty_families": sorted(empty_families),
            "violation_count": len(violations),
            "violations": violations,
        }
        if fail_closed and violations:
            raise CrossFamilyLeakageError(
                f"CROSS_FAMILY_SHARED_MEMORY_VIOLATION: found {len(violations)} isolation "
                f"violations across distinct families: {violations[0]}"
            )
        return report

    def audit_checkpoint_isolation(
        self,
        family_checkpoints: Mapping[str, Mapping[str, Any] | Path | str],
        *,
        require_explicit_family_tag: bool = True,
        fail_closed: bool = True,
    ) -> dict[str, Any]:
        violations: list[str] = []
        payload_hashes: dict[str, dict[str, str]] = {}
        families_checked: list[str] = []

        for raw_fam, ckpt_in in family_checkpoints.items():
            fam = validate_canonical_family(raw_fam)
            families_checked.append(fam)

            ckpt_obj: Mapping[str, Any]
            if isinstance(ckpt_in, (str, Path)):
                ckpt_path = Path(ckpt_in)
                if not ckpt_path.is_file():
                    violations.append(f"{fam}: checkpoint file missing ({ckpt_path})")
                    continue
                import torch  # local import keeps module usable without torch

                try:
                    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                except Exception as exc:
                    msg = (
                        f"{fam}: UNSAFE_OR_UNLOADABLE_CHECKPOINT({ckpt_path.name}): "
                        f"weights_only=True rejected payload ({type(exc).__name__}: {exc})"
                    )
                    if fail_closed:
                        raise CrossFamilyLeakageError(msg) from exc
                    violations.append(msg)
                    continue
                if not isinstance(loaded, Mapping):
                    violations.append(f"{fam}: checkpoint root is not a mapping")
                    continue
                ckpt_obj = loaded
                # Also validate filename provenance if another canonical family appears in stem
                stem = ckpt_path.stem
                for other in CANONICAL_FAMILIES:
                    if other != fam and _FOREIGN_FAMILY_TOKEN_PATTERNS[other].search(stem):
                        violations.append(
                            f"{fam}: checkpoint filename {ckpt_path.name!r} "
                            f"references foreign family {other}"
                        )
            elif isinstance(ckpt_in, Mapping):
                ckpt_obj = ckpt_in
            else:
                violations.append(f"{fam}: unsupported checkpoint type {type(ckpt_in).__name__}")
                continue

            # 1. Explicit provenance metadata check
            claimed = ckpt_obj.get("family")
            if claimed is None and isinstance(ckpt_obj.get("metadata"), Mapping):
                claimed = ckpt_obj["metadata"].get("family")
            if claimed is None and isinstance(ckpt_obj.get("config"), Mapping):
                claimed = ckpt_obj["config"].get("family")

            if claimed is None:
                if require_explicit_family_tag:
                    violations.append(f"{fam}: missing explicit single-family provenance tag")
            else:
                try:
                    norm_claimed = validate_canonical_family(claimed)
                    if norm_claimed != fam:
                        violations.append(
                            f"{fam}: checkpoint provenance mismatch "
                            f"(expected {fam}, got {norm_claimed})"
                        )
                except CrossFamilyMixingError as exc:
                    violations.append(f"{fam}: invalid provenance tag ({exc})")

            # 2. Recursively scan all checkpoint & nested state_dict/memory/RL keys
            state_dict = ckpt_obj.get("model_state_dict", ckpt_obj.get("state_dict", ckpt_obj))
            keys_to_scan = _collect_all_mapping_keys(ckpt_obj)

            seen_violations_here: set[str] = set()
            for k_str in keys_to_scan:
                for pat in _FORBIDDEN_MIXING_KEY_PATTERNS:
                    if pat.search(k_str):
                        msg = f"{fam}: CROSS_FAMILY_MIXING_FORBIDDEN key detected ({k_str!r})"
                        if msg not in seen_violations_here:
                            seen_violations_here.add(msg)
                            violations.append(msg)
                for other in CANONICAL_FAMILIES:
                    if other != fam and _FOREIGN_FAMILY_TOKEN_PATTERNS[other].search(k_str):
                        msg = (
                            f"{fam}: foreign family {other} token found in checkpoint key {k_str!r}"
                        )
                        if msg not in seen_violations_here:
                            seen_violations_here.add(msg)
                            violations.append(msg)

            # 3. Payload SHA-256 uniqueness across ALL array/tensor payload sections
            # (covers model_state_dict, rl_policy, memory_state, etc.)
            payload_sections: dict[str, Mapping[str, Any]] = {}
            for sec_key in (
                "model_state_dict",
                "state_dict",
                "rl_policy",
                "rl_policy_state_dict",
                "memory_state",
                "memory_bank",
            ):
                sec_val = ckpt_obj.get(sec_key)
                if isinstance(sec_val, Mapping) and len(sec_val) > 0:
                    payload_sections[sec_key] = sec_val
            if not payload_sections and isinstance(state_dict, Mapping) and len(state_dict) > 0:
                payload_sections["root"] = state_dict

            fam_sec_hashes: dict[str, str] = {}
            for sec_name, sec_map in payload_sections.items():
                sec_hash = _hash_state_dict_payload(sec_map)
                fam_sec_hashes[sec_name] = sec_hash
                for prev_fam, prev_map in payload_hashes.items():
                    for prev_sec, prev_h in prev_map.items():
                        if prev_h == sec_hash:
                            violations.append(
                                f"{fam}: identical weight payload SHA-256 ({sec_hash[:16]}...) "
                                f"in section {sec_name!r} duplicated with distinct family "
                                f"{prev_fam} ({prev_sec!r})"
                            )
            if fam_sec_hashes:
                payload_hashes[fam] = fam_sec_hashes

        primary_hashes = {
            f: (hmap.get("model_state_dict") or hmap.get("state_dict") or next(iter(hmap.values())))
            for f, hmap in payload_hashes.items()
            if hmap
        }
        report = {
            "verified": len(violations) == 0,
            "families_checked": sorted(families_checked),
            "payload_sha256s": primary_hashes,
            "section_payload_sha256s": payload_hashes,
            "violation_count": len(violations),
            "violations": violations,
        }
        if fail_closed and violations:
            raise CrossFamilyLeakageError(
                f"CROSS_FAMILY_CHECKPOINT_ISOLATION_VIOLATION: {violations[0]} "
                f"(total={len(violations)})"
            )
        return report

    def audit_zero_ulp_cross_family_independence(
        self,
        *,
        target_family: str,
        family_bundles: Mapping[str, Any],
        evaluate_single_family_fn: Callable[[str, Mapping[str, Any]], Any],
        fail_closed: bool = True,
    ) -> dict[str, Any]:
        """Prove `0-ULP` independence of `target_family` when companion families are poisoned."""
        fam = validate_canonical_family(target_family)
        validated_keys = [validate_canonical_family(k) for k in family_bundles]
        if fam not in validated_keys:
            raise ValueError(f"target_family {fam!r} not present in family_bundles")
        if len(validated_keys) < 2:
            raise ValueError(
                "Need at least 2 distinct families in family_bundles "
                "for cross-family perturbation probe"
            )

        # First check whether companion bundles share live memory pointers with target_family!
        raw_norm = {validate_canonical_family(k): v for k, v in family_bundles.items()}
        ptr_check = self.audit_zero_shared_memory_pointers(
            raw_norm, fail_closed=False, allow_empty_family_buffers=True
        )
        if not ptr_check["verified"] and fail_closed:
            raise CrossFamilyLeakageError(
                f"CROSS_FAMILY_SHARED_MEMORY_VIOLATION in perturbation probe for {fam}: "
                f"{ptr_check['violations'][0]}"
            )

        # Single atomic deepcopy preserves any intra-bundle shared-memory aliases while
        # isolating caller inputs; companion families are poisoned in-place!
        base_bundles = copy.deepcopy(raw_norm)
        poisoned_bundles = copy.deepcopy(raw_norm)
        for k in list(poisoned_bundles.keys()):
            if k != fam:
                poisoned_bundles[k] = _poison_value_adversarially(
                    poisoned_bundles[k], inplace_arrays=True
                )

        out_base = evaluate_single_family_fn(fam, base_bundles)
        out_poison = evaluate_single_family_fn(fam, poisoned_bundles)

        json_base = dumps_strict_json(out_base)
        json_poison = dumps_strict_json(out_poison)
        sha_base = hashlib.sha256(json_base.encode("utf-8")).hexdigest()
        sha_poison = hashlib.sha256(json_poison.encode("utf-8")).hexdigest()

        leaves_base = _flatten_numeric_leaves(out_base)
        leaves_poison = _flatten_numeric_leaves(out_poison)
        all_keys = sorted(set(leaves_base.keys()) | set(leaves_poison.keys()))

        max_abs_diff = 0.0
        drifted_keys: list[str] = []
        for k in all_keys:
            if k not in leaves_base or k not in leaves_poison:
                drifted_keys.append(k)
                max_abs_diff = math.inf
                continue
            diff = abs(leaves_base[k] - leaves_poison[k])
            if diff != 0.0 or not math.isfinite(diff):
                drifted_keys.append(k)
                if diff > max_abs_diff:
                    max_abs_diff = diff

        exact_zero_ulp = (
            (sha_base == sha_poison)
            and (len(drifted_keys) == 0)
            and (max_abs_diff == 0.0)
            and bool(ptr_check["verified"])
        )
        report = {
            "verified": exact_zero_ulp,
            "target_family": fam,
            "poisoned_companion_families": sorted(k for k in base_bundles if k != fam),
            "shared_memory_violation_count": int(ptr_check["violation_count"]),
            "baseline_sha256": sha_base,
            "poisoned_sha256": sha_poison,
            "max_abs_diff": max_abs_diff if math.isfinite(max_abs_diff) else None,
            "drifted_keys": drifted_keys[:20],
        }
        if fail_closed and not exact_zero_ulp:
            raise CrossFamilyLeakageError(
                f"CROSS_FAMILY_NON_ZERO_ULP_LEAKAGE for {fam}: max_abs_diff={max_abs_diff}, "
                f"drifted_keys={drifted_keys[:5]}"
            )
        return report


# ---------------------------------------------------------------------------
# Unified Standalone Per-Family Audit Orchestrator & CLI
# ---------------------------------------------------------------------------


def run_complete_per_family_audit(
    family: str,
    *,
    market: str,
    market_returns: Any,
    y_pred: Any,
    y_true: Any,
    strategy_returns_2x: Any,
    candidate_returns: Any | None = None,
    candidate_names: Sequence[str] | None = None,
    valid_mask: Any | None = None,
    pred_sigma: Any | None = None,
    q05: Any | None = None,
    q50: Any | None = None,
    q95: Any | None = None,
    trial_register_paths: str | Path | Sequence[str | Path] | None = None,
    n_trials_family: int | None = None,
    n_trials_global: int | None = None,
    n_groups: int = 6,
    n_test_groups: int = 2,
    horizon_bars: int = 1,
    embargo_bars: int = 0,
    periods_per_year: float = 252.0,
    epoch_days: Any | None = None,
    ts_ns: Any | None = None,
) -> dict[str, Any]:
    """Run the complete standalone CPCV + PBO + DSR + Causal 6-Regime audit for ONE family."""
    fam = validate_canonical_family(family)
    validate_mode_a_timestamps(epoch_days=epoch_days, ts_ns=ts_ns, context=f"complete_{fam}")

    strat_r = _as_strict_fp64(strategy_returns_2x, "strategy_returns_2x", ndim=1)
    cand_mat = (
        _as_strict_fp64(candidate_returns, "candidate_returns", ndim=(1, 2))
        if candidate_returns is not None
        else strat_r[:, None]
    )

    cpcv_rep = evaluate_family_cpcv_pbo(
        fam,
        cand_mat,
        n_groups=n_groups,
        n_test_groups=n_test_groups,
        horizon_bars=horizon_bars,
        embargo_bars=embargo_bars,
        periods_per_year=periods_per_year,
        candidate_names=candidate_names,
        epoch_days=epoch_days,
        ts_ns=ts_ns,
    )
    eff_trials = estimate_effective_independent_trials(fam, cand_mat)
    dsr_rep = evaluate_family_dsr(
        fam,
        strat_r,
        n_trials_family=n_trials_family,
        n_trials_global=n_trials_global,
        trial_register_paths=trial_register_paths,
        trial_register_market=market,
        periods_per_year=periods_per_year,
        epoch_days=epoch_days,
        ts_ns=ts_ns,
    )
    regime_rep = audit_family_by_regime(
        fam,
        market=market,
        market_returns=market_returns,
        y_pred=y_pred,
        y_true=y_true,
        valid_mask=valid_mask,
        pred_sigma=pred_sigma,
        q05=q05,
        q50=q50,
        q95=q95,
        strategy_returns_2x=strat_r,
        periods_per_year=periods_per_year,
        epoch_days=epoch_days,
        ts_ns=ts_ns,
    )

    return sanitize_json_strict(
        {
            "family": fam,
            "family_description": CANONICAL_FAMILY_DESCRIPTIONS[fam],
            "market": str(market).strip().upper(),
            "cross_family_mixing_policy": CROSS_FAMILY_POLICY_TAG,
            "cross_family_blending_performed": False,
            "cpcv_pbo": cpcv_rep,
            "effective_independent_trials": eff_trials,
            "deflated_sharpe": dsr_rep,
            "regime_audit": regime_rep,
        }
    )


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 trial_register.jsonl and run per-family standalone audits."
    )
    parser.add_argument(
        "--trial-register",
        nargs="+",
        required=True,
        help="Path(s) to SHA-256-chained trial_register.jsonl",
    )
    parser.add_argument(
        "--market",
        default=None,
        help="Optional market filter (e.g. US, CN, CRYPTO)",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write strict RFC-8259 JSON summary",
    )
    args = parser.parse_args(argv)
    audit = verify_and_load_trial_register(args.trial_register, market=args.market)
    payload = {
        "cross_family_mixing_policy": CROSS_FAMILY_POLICY_TAG,
        "trial_register_audit": sanitize_json_strict(audit),
    }
    text = dumps_strict_json(payload, indent=2)
    if args.out_json is not None:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
