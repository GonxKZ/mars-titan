"""V15 Zero-Noise Causal Signal Purification & Exhaustive Pattern-Coverage Gate.

Pure IEEE FP64, strictly causal (literal ``0.000e+00`` future-mutation drift), clean-room
denoising and anti-noise feature hygiene engine for BOTH ``dataset_1926`` (1926-2023 US
multi-era with honest ``[ERA_ABSENT]=-1`` pre-1992) and ``dataset_2000`` (2000-2023 US + CN +
CRYPTO with strict ``FM-8`` isolation) across ALL 12 canonical horizons:
``1m, 5m, 15m, 30m, 1h, 4h, 1d, O2O, 7d, 1mth, 3mth, 1y``.

Core components (zero ``statsmodels`` and zero ``arch`` dependencies):
1. ``rmt_mp_denoise_causal_fp64``: Strictly trailing-window Marchenko-Pastur Random Matrix
   Theory covariance/correlation denoiser supporting Laloux-Potters-Bouchaud constant-residual
   bulk shrinkage, Bun-Bouchaud-Potters (2017) Rotational Invariant Estimator (RIE) with PAVA
   isotonic ordering, and hybrid RIE with exact ``lambda_+ = sigma^2 * (1 + sqrt(N / T))^2``,
   strictly trace-preserving PSD guarantee, and ZERO future observations.
2. ``fracdiff_ffd_causal_fp64`` & ``find_min_d_purged_fp64``: Lopez de Prado Fixed-Width Window
   Fractional Differentiation with anchor-subtracted cancellation-free FP64 FIR convolution and
   purged train-only minimum ``d* in [0, 1]`` selection via clean-room FP64 QR-based Augmented
   Dickey-Fuller (ADF) t-statistics and MacKinnon (2010) response-surface critical values (plus
   clean-room KPSS diagnostic).
3. ``causal_hampel_mad_filter_fp64``, ``detect_stale_quotes_and_flatlines_causal_fp64``, and
   ``estimate_roll_bid_ask_bounce_causal_fp64``: Strictly one-sided trailing-window median/MAD
   bad-tick detector with soft quarantine (plus a clearly labeled centered positive-control
   reference to prove two-sided leakage failure), causal stale-quote/flatline run detector, and
   Roll (1984) lag-1 autocovariance bid-ask bounce noise estimator.
4. ``FeaturePurityGateV15``: Purged-train-only Rank-IC, IC-IR, Newey-West HAC significance with
   Benjamini-Hochberg FDR control, 5-era stability (``1926-1950``, ``1950-1980``, ``1980-2000``,
   ``2000-2012``, ``2012-2023``), ``|z| >= 8`` saturation & zero-variance/NaN/Inf hygiene,
   pairwise Spearman redundancy clustering (keeping higher purged IC-IR), and adversarial
   future-mutation (``0.000e+00`` drift) & white-noise placebo rejection.
5. ``DualDatasetPatternCoverageMatrix``: Fail-closed auditable schema contract enforcing
   complete orthogonal coverage across ALL 7 alpha domains x ALL 12 horizons x BOTH
   ``dataset_1926`` (``[ERA_ABSENT]=-1`` pre-1992) and ``dataset_2000`` (US+CN+CRYPTO) under
   strict ``MODE_A_PRE2024`` (``< 2024-01-01T00:00:00Z``) seal enforcement.
6. ``ZeroNoisePurifierPipelineV15``: Composable strictly causal end-to-end purification stage
   feeding directly into ``PurgedScalerV15``.
"""

from __future__ import annotations

import array
import datetime as dt
import hashlib
import hmac
import json
import math
import secrets
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, optimize, stats

from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_12_HORIZON_CODES,
    NS_PER_DAY,
    HorizonSlot12,
    is_intraday_horizon,
    normalize_horizon_code_12,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_PRE_1926_TS_NS,
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MIN,
    INTRADAY_ERA_START_TS_NS,
    PADDING_ASSET_UID,
    PADDING_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    HorizonId,
    MarketId,
    SealViolationError,
    assert_utc_ns_int64,
)
from mars_titan.v15.kernels.exact_numerics import neumaier_sum_fp64

__all__ = [
    "ALL_7_ALPHA_DOMAINS",
    "CANONICAL_5_HISTORICAL_ERAS",
    "IQR_TO_SIGMA",
    "MAD_TO_SIGMA",
    "MODERN_2000_START_TS_NS",
    "SHILLER_CAPE_MIN_LAG_NS",
    "ADFTestResult",
    "AlphaDomain",
    "CausalHampelResult",
    "CellEmpiricalEvidence",
    "ChannelPurityReport",
    "CoverageEvidenceStatus",
    "DualDatasetPatternCoverageMatrix",
    "EraDefinition",
    "FeaturePurityGateConfig",
    "FeaturePurityGateResult",
    "FeaturePurityGateV15",
    "KPSSTestResult",
    "MinDSelectionResult",
    "PatternCoverageAuditReport",
    "PatternCoverageEntry",
    "RMTDenoiseResult",
    "RollBounceNoiseResult",
    "StaleQuoteResult",
    "ZeroNoisePurifierPipelineV15",
    "adf_test_fp64",
    "causal_hampel_mad_filter_fp64",
    "centered_hampel_positive_control_leaky_fp64",
    "compute_empirical_evidence_from_arrays",
    "compute_ffd_weights_fp64",
    "detect_stale_quotes_and_flatlines_causal_fp64",
    "estimate_roll_bid_ask_bounce_causal_fp64",
    "find_min_d_purged_fp64",
    "fracdiff_ffd_causal_fp64",
    "kpss_test_fp64",
    "marchenko_pastur_support_fp64",
    "newey_west_hac_mean_test_fp64",
    "rmt_denoise_feature_matrix_causal_fp64",
    "rmt_mp_denoise_causal_fp64",
    "rmt_mp_denoise_rolling_causal_fp64",
    "verify_empirical_coverage",
]

# ---------------------------------------------------------------------------
# Canonical Constants & Era Definitions
# ---------------------------------------------------------------------------

IQR_TO_SIGMA: float = 1.3489795003921634
MAD_TO_SIGMA: float = 1.482602218505602

# 2000-01-01T00:00:00Z in signed int64 UTC nanoseconds
MODERN_2000_START_TS_NS: int = 946_684_800_000_000_000
# 2006-01-01T00:00:00Z (CN intraday tape availability)
CN_INTRADAY_START_TS_NS: int = 1_136_073_600_000_000_000
# 2017-01-01T00:00:00Z (CRYPTO 24x7 tape availability)
CRYPTO_START_TS_NS: int = 1_483_228_800_000_000_000
# Shiller CAPE minimum +4M PIT publication lag (120 calendar days in ns)
SHILLER_CAPE_MIN_LAG_NS: int = 120 * NS_PER_DAY


def _utc_date_ns(year: int, month: int, day: int) -> int:
    delta = dt.datetime(year, month, day, tzinfo=dt.UTC) - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    return int(delta.days) * NS_PER_DAY


@dataclass(frozen=True, slots=True)
class EraDefinition:
    """Half-open UTC nanosecond historical era interval ``[start_ts_ns, end_ts_ns)``."""

    name: str
    start_year: int
    end_year_inclusive: int
    start_ts_ns: int
    end_ts_ns: int


CANONICAL_5_HISTORICAL_ERAS: tuple[EraDefinition, ...] = (
    EraDefinition("1926-1950", 1926, 1950, _utc_date_ns(1926, 1, 1), _utc_date_ns(1950, 1, 1)),
    EraDefinition("1950-1980", 1950, 1980, _utc_date_ns(1950, 1, 1), _utc_date_ns(1980, 1, 1)),
    EraDefinition("1980-2000", 1980, 2000, _utc_date_ns(1980, 1, 1), _utc_date_ns(2000, 1, 1)),
    EraDefinition("2000-2012", 2000, 2012, _utc_date_ns(2000, 1, 1), _utc_date_ns(2012, 1, 1)),
    EraDefinition("2012-2023", 2012, 2023, _utc_date_ns(2012, 1, 1), SEAL_CUTOFF_TS_NS),
)

_CANONICAL_ERA_DATASETS: frozenset[str] = frozenset({"dataset_1926", "dataset_2000"})

# MacKinnon (2010) Queen's Economics WP 1227 Table 1 asymptotic & finite-sample response surface
# coefficients: cv(T) = beta_inf + beta_1 / T + beta_2 / T^2 + beta_3 / T^3 (N = 1).
_MACKINNON_CV_COEFFS: dict[str, dict[float, tuple[float, float, float, float]]] = {
    "n": {
        0.01: (-2.56574, -2.2358, -3.627, 0.0),
        0.05: (-1.94100, -0.2686, -3.365, 31.223),
        0.10: (-1.61682, 0.2656, -2.714, 25.364),
    },
    "c": {
        0.01: (-3.43035, -6.5393, -16.786, -79.433),
        0.05: (-2.86154, -2.8903, -4.234, -40.040),
        0.10: (-2.56677, -1.5384, -2.809, 0.0),
    },
    "ct": {
        0.01: (-3.95877, -9.0531, -28.428, -134.155),
        0.05: (-3.41049, -4.3904, -9.036, -45.374),
        0.10: (-3.12705, -2.5856, -3.925, -22.380),
    },
}

# Kwiatkowski-Phillips-Schmidt-Shin (1992) Table 1 asymptotic critical values
_KPSS_CRITICAL_VALUES: dict[str, dict[float, float]] = {
    "c": {0.10: 0.347, 0.05: 0.463, 0.025: 0.574, 0.01: 0.739},
    "ct": {0.10: 0.119, 0.05: 0.146, 0.025: 0.176, 0.01: 0.216},
}


# ---------------------------------------------------------------------------
# Internal FP64 Compensated & Spectral Primitives
# ---------------------------------------------------------------------------


def _as_strict_float64_np(values: Any, name: str = "values") -> np.ndarray:
    """Convert to FP64 ndarray while rejecting ``np.ma.MaskedArray`` (S1-P1-13)."""
    if isinstance(values, np.ma.MaskedArray):
        raise TypeError(
            f"{name} cannot be a numpy MaskedArray (silent mask stripping is forbidden)"
        )
    return np.asarray(values, dtype=np.float64)


def _neumaier_mean_var_1d_fp64(values: np.ndarray, *, ddof: int = 1) -> tuple[int, float, float]:
    """Cancellation-free FP64 mean and variance via Neumaier two-pass centering."""
    arr = _as_strict_float64_np(values, "values").ravel()
    fin = arr[np.isfinite(arr)]
    n = int(fin.size)
    if n == 0:
        return 0, float("nan"), float("nan")
    mu = float(neumaier_sum_fp64(fin)) / float(n)
    if n <= ddof:
        return n, mu, float("nan")
    diff = fin - mu
    ss = float(neumaier_sum_fp64(diff * diff))
    return n, mu, max(0.0, ss / float(n - ddof))


def _project_eigenvalues_simplex_floor_fp64(eigvals: np.ndarray, eps: float) -> np.ndarray:
    """Exact Euclidean projection onto ``{d_i >= eps, sum(d_i) == tr}`` in FP64."""
    lam = _as_strict_float64_np(eigvals, "eigvals")
    k = int(lam.size)
    if k == 0:
        return lam.copy()
    tr = float(neumaier_sum_fp64(lam))
    if tr <= float(k) * eps:
        return np.full(k, float(eps), dtype=np.float64)
    order = np.argsort(lam)[::-1]
    u = lam[order] - float(eps)
    target = tr - float(k) * float(eps)
    cssv = np.cumsum(u, dtype=np.float64)
    idx = np.arange(1, k + 1, dtype=np.float64)
    cond = (u - (cssv - target) / idx) > 0.0
    if not bool(np.any(cond)):
        return np.full(k, tr / float(k), dtype=np.float64)
    rho = int(np.flatnonzero(cond)[-1])
    tau = (float(cssv[rho]) - target) / float(rho + 1)
    proj_sorted = np.maximum(u - tau, 0.0) + float(eps)
    out = np.empty_like(lam)
    out[order] = proj_sorted
    return out


def _pava_nonincreasing_fp64(values: np.ndarray) -> np.ndarray:
    """Exact Pool-Adjacent-Violators Algorithm (PAVA) enforcing non-increasing order."""
    arr = _as_strict_float64_np(values, "values").ravel()
    n = int(arr.size)
    if n <= 1:
        return arr.copy()
    # Non-increasing on values == negated non-decreasing PAVA
    neg = -arr
    block_sum: list[float] = []
    block_cnt: list[int] = []
    for val in neg:
        block_sum.append(float(val))
        block_cnt.append(1)
        while len(block_sum) >= 2 and (
            block_sum[-2] / float(block_cnt[-2]) > block_sum[-1] / float(block_cnt[-1])
        ):
            s_last = block_sum.pop()
            c_last = block_cnt.pop()
            block_sum[-1] += s_last
            block_cnt[-1] += c_last
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s_val, c_val in zip(block_sum, block_cnt, strict=True):
        mean_val = -(s_val / float(c_val))
        out[pos : pos + c_val] = mean_val
        pos += c_val
    return out


def _spearman_corr_1d_fp64(x: np.ndarray, y: np.ndarray) -> float:
    """Fast tie-aware Spearman rank correlation in FP64 on finite pairs."""
    a = _as_strict_float64_np(x, "x").ravel()
    b = _as_strict_float64_np(y, "y").ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(np.sum(ok))
    if n < 3:
        return float("nan")
    ax = a[ok]
    by = b[ok]
    if float(np.ptp(ax)) <= 0.0 or float(np.ptp(by)) <= 0.0:
        return float("nan")
    rx = stats.rankdata(ax, method="average").astype(np.float64)
    ry = stats.rankdata(by, method="average").astype(np.float64)
    mx = float(neumaier_sum_fp64(rx)) / float(n)
    my = float(neumaier_sum_fp64(ry)) / float(n)
    dx = rx - mx
    dy = ry - my
    sx = float(neumaier_sum_fp64(dx * dx))
    sy = float(neumaier_sum_fp64(dy * dy))
    if sx <= 1e-18 or sy <= 1e-18:
        return float("nan")
    num = float(neumaier_sum_fp64(dx * dy))
    return float(np.clip(num / math.sqrt(sx * sy), -1.0, 1.0))


def _pearson_corr_1d_fp64(x: np.ndarray, y: np.ndarray) -> float:
    """Cancellation-free Pearson correlation in FP64 on finite pairs."""
    a = _as_strict_float64_np(x, "x").ravel()
    b = _as_strict_float64_np(y, "y").ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(np.sum(ok))
    if n < 3:
        return float("nan")
    ax = a[ok]
    by = b[ok]
    mx = float(neumaier_sum_fp64(ax)) / float(n)
    my = float(neumaier_sum_fp64(by)) / float(n)
    dx = ax - mx
    dy = by - my
    sx = float(neumaier_sum_fp64(dx * dx))
    sy = float(neumaier_sum_fp64(dy * dy))
    if sx <= 1e-18 or sy <= 1e-18:
        return float("nan")
    num = float(neumaier_sum_fp64(dx * dy))
    return float(np.clip(num / math.sqrt(sx * sy), -1.0, 1.0))


def _parse_dataset_era_name(dataset_era: str) -> str:
    raw = str(dataset_era).strip().lower()
    aliases = {
        "dataset_1926": "dataset_1926",
        "1926": "dataset_1926",
        "century_1926": "dataset_1926",
        "dataset_2000": "dataset_2000",
        "2000": "dataset_2000",
        "modern_2000": "dataset_2000",
    }
    if raw not in aliases:
        raise ValueError(
            f"Unsupported dataset_era={dataset_era!r}; expected 'dataset_1926' or 'dataset_2000'"
        )
    return aliases[raw]


def _is_non_buffer_int_container(obj: object) -> bool:
    return isinstance(obj, (Sequence, deque)) and not isinstance(
        obj, (str, bytes, bytearray, memoryview, range, array.array)
    )


def _check_signed_int_seq_elems(obj: object, name: str, _seen: set[int] | None = None) -> None:
    """Reject bool/unsigned/float/overflowing elements before ``np.asarray`` coerces them."""
    if _is_non_buffer_int_container(obj):
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic self-referential sequence")
        seen.add(oid)
        try:
            for item in obj:
                if _is_non_buffer_int_container(item):
                    _check_signed_int_seq_elems(item, name, seen)
                elif isinstance(item, (bool, np.bool_, np.timedelta64, np.datetime64)):
                    raise TypeError(
                        f"{name} cannot contain {type(item).__name__} element ({item!r})"
                    )
                elif isinstance(item, np.unsignedinteger):
                    raise TypeError(
                        f"{name} must have signed integer dtype (rejecting unsigned "
                        f"{type(item).__name__} wraparound)"
                    )
                elif isinstance(item, (int, np.signedinteger)):
                    iv = int(item)
                    if iv < INT64_MIN or iv >= (1 << 63):
                        raise OverflowError(f"{name} element {iv} exceeds signed int64 bounds")
                else:
                    raise TypeError(
                        f"{name} must contain signed integers (not {type(item).__name__}), "
                        f"got {item!r}"
                    )
        finally:
            seen.remove(oid)


def _as_strict_signed_int64_np(values: object, name: str) -> np.ndarray:
    """Convert to signed ``int64`` ndarray rejecting unsigned/bool/float/NaT/MaskedArray."""
    if isinstance(values, np.ma.MaskedArray):
        raise TypeError(
            f"{name} cannot be a numpy MaskedArray (silent mask stripping is forbidden)"
        )
    if not isinstance(values, np.ndarray):
        _check_signed_int_seq_elems(values, name)
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or raw.dtype.kind in ("m", "M"):
        raise TypeError(f"{name} cannot have boolean/timedelta/datetime dtype: {raw.dtype}")
    if raw.dtype.kind == "u":
        if raw.size > 0 and bool(np.any(raw > np.uint64((1 << 63) - 1))):
            raise OverflowError(
                f"{name} contains unsigned {raw.dtype} value > INT64_MAX "
                "(silent two's-complement wraparound is forbidden)"
            )
        raise TypeError(
            f"{name} must have signed integer dtype (rejecting unsigned {raw.dtype} wraparound)"
        )
    if raw.dtype.kind != "i":
        raise TypeError(
            f"{name} must have signed integer dtype (not float/object), got {raw.dtype}"
        )
    return raw.astype(np.int64, copy=False)


def _enforce_mode_a_timestamps_np(
    timestamps_ns: np.ndarray,
    *,
    data_mode: DataMode,
    name: str = "timestamps_ns",
    allow_pre_1926: bool = False,
) -> np.ndarray:
    if type(allow_pre_1926) is not bool:
        raise TypeError(f"allow_pre_1926 must be strict bool, got {type(allow_pre_1926).__name__}")
    if not isinstance(data_mode, DataMode):
        raise TypeError(f"data_mode must be DataMode, got {type(data_mode).__name__}")
    arr = _as_strict_signed_int64_np(timestamps_ns, name)
    if arr.size == 0:
        return arr
    if bool(np.any((arr == INT64_MIN) | (arr == PADDING_TS_NS))):
        raise ValueError(f"{name} contains forbidden INT64_MIN / PADDING_TS_NS sentinel")
    min_ts = int(np.min(arr))
    max_ts = int(np.max(arr))
    floor_ts = EARLIEST_PRE_1926_TS_NS if allow_pre_1926 else EARLIEST_VALID_TS_NS
    floor_label = "1850-01-01Z" if allow_pre_1926 else "1926-01-01Z"
    if min_ts < floor_ts:
        raise ValueError(f"{name} contains timestamp {min_ts} < {floor_label} ({floor_ts})")
    if data_mode == DataMode.MODE_A_PRE2024 and max_ts >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"MODE_A_PRE2024 seal violation in {name}: max_ts={max_ts} >= "
            f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
        )
    return arr


# ---------------------------------------------------------------------------
# 1. Strictly Causal Marchenko-Pastur RMT Covariance / Correlation Denoiser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RMTDenoiseResult:
    """Audit receipt and denoised spectral matrices from ``rmt_mp_denoise_causal_fp64``."""

    cov_denoised: np.ndarray
    corr_denoised: np.ndarray
    corr_spectral_denoised: np.ndarray
    cov_raw: np.ndarray
    corr_raw: np.ndarray
    raw_eigenvalues: np.ndarray
    denoised_eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    lambda_plus: float
    lambda_minus: float
    mp_zero_atom_mass: float
    sigma_sq: float
    q_ratio: float
    n_signal_factors: int
    n_active_assets: int
    active_subspace_rank: int
    is_full_active_rank: bool
    trace_corr_raw: float
    trace_corr_denoised: float
    trace_cov_raw: float
    trace_cov_denoised: float
    trace_corr_abs_error: float
    trace_cov_abs_error: float
    min_corr_eigenvalue: float
    min_cov_eigenvalue: float
    window_start_idx: int
    window_end_idx: int
    method: str
    is_psd: bool


def marchenko_pastur_support_fp64(
    q_ratio: float,
    *,
    sigma_sq: float = 1.0,
) -> tuple[float, float, float]:
    """Return exact Marchenko-Pastur ``(lambda_minus, lambda_plus, zero_atom_mass)`` in FP64.

    For ALL ``q = N / T > 0``:
    - Continuous bulk support is ``[sigma^2 * (1 - sqrt(q))^2, sigma^2 * (1 + sqrt(q))^2]``
      (for ``q = 4, sigma^2 = 1``: ``[1.0, 9.0]``, NEVER ``[0.0, 9.0]``!).
    - Separate zero-eigenvalue point mass (atom at 0) is ``max(0.0, 1.0 - 1.0 / q)``
      (for ``q = 4``: ``0.75``, while continuous bulk integrates to ``1.0 / q = 0.25``).
    """
    q_f = float(q_ratio)
    s2 = float(sigma_sq)
    if not math.isfinite(q_f) or q_f <= 0.0:
        raise ValueError(f"q_ratio must be positive finite, got {q_ratio!r}")
    if not math.isfinite(s2) or s2 < 0.0:
        raise ValueError(f"sigma_sq must be non-negative finite, got {sigma_sq!r}")
    root_q = math.sqrt(q_f)
    lam_minus = s2 * ((1.0 - root_q) ** 2)
    lam_plus = s2 * ((1.0 + root_q) ** 2)
    zero_atom = max(0.0, 1.0 - 1.0 / q_f)
    return lam_minus, lam_plus, zero_atom


def _mp_theoretical_pdf_fp64(
    sigma_sq: float,
    q_ratio: float,
    *,
    n_grid: int = 250,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact Marchenko-Pastur continuous density on ``[lambda_-, lambda_+]`` in FP64.

    For ``q <= 1``, integrates to ``1.0``. For ``q > 1``, integrates to ``1.0 / q`` on the
    strictly positive continuous support ``[sigma^2*(1-sqrt(q))^2, sigma^2*(1+sqrt(q))^2]``,
    separate from the zero-eigenvalue point mass ``1 - 1 / q``.
    """
    e_min, e_max, _ = marchenko_pastur_support_fp64(q_ratio, sigma_sq=sigma_sq)
    x = np.linspace(e_min, e_max, n_grid, dtype=np.float64)
    rad = np.maximum((e_max - x) * (x - e_min), 0.0)
    denom = 2.0 * math.pi * q_ratio * sigma_sq * np.where(x > 1e-15, x, 1.0)
    pdf = np.where(x > 1e-15, np.sqrt(rad) / denom, 0.0)
    return x, pdf


def _fit_mp_bulk_sigma_sq_fp64(
    eigvals_desc: np.ndarray,
    q_ratio: float,
    *,
    sigma2_mode: str = "fit_bulk",
) -> tuple[float, float, float, float, np.ndarray]:
    """Determine Marchenko-Pastur bulk variance ``sigma^2``, edges ``lambda_+/-`` & zero atom.

    Uses exact Marchenko-Pastur continuous PDF-vs-Gaussian-KDE least-squares fitting over
    ``sigma^2 in [1e-3, 1.0]`` (Laloux-Potters-Bouchaud / Lopez de Prado Ch. 2.4).
    For ``q > 1``, separates the structural zero-eigenvalue point mass ``1 - 1/q`` from the
    positive continuous spectrum on ``[sigma^2*(1-sqrt(q))^2, sigma^2*(1+sqrt(q))^2]``.
    """
    lam = _as_strict_float64_np(eigvals_desc, "eigvals_desc")
    n = int(lam.size)
    if q_ratio <= 1e-12:
        return 1.0, 1.0, 1.0, 0.0, lam > 1.0

    edge_factor_minus, edge_factor_plus, zero_atom = marchenko_pastur_support_fp64(
        q_ratio, sigma_sq=1.0
    )

    if sigma2_mode == "unit" or n < 4:
        sigma_sq = 1.0
        lam_minus, lam_plus, zero_atom = marchenko_pastur_support_fp64(q_ratio, sigma_sq=sigma_sq)
        return sigma_sq, lam_plus, lam_minus, zero_atom, lam > lam_plus

    if sigma2_mode not in {"fit_bulk", "fit"}:
        raise ValueError(
            f"Unsupported sigma2_mode={sigma2_mode!r}; use 'fit_bulk', 'fit', or 'unit'"
        )

    # Separate positive continuous eigenvalues from structural zero atom (when q > 1)
    pos = lam[lam > 1e-12]
    if pos.size < 4:
        sigma_sq = 1.0
        lam_minus, lam_plus, zero_atom = marchenko_pastur_support_fp64(q_ratio, sigma_sq=sigma_sq)
        return sigma_sq, lam_plus, lam_minus, zero_atom, lam > lam_plus

    # Silverman bandwidth anchored strictly on the pre-edge positive bulk
    bulk_ref = pos[(pos >= edge_factor_minus * 0.25) & (pos <= edge_factor_plus)]
    ref = bulk_ref if bulk_ref.size >= 4 else pos
    _, _, ref_var = _neumaier_mean_var_1d_fp64(ref, ddof=1)
    ref_std = math.sqrt(ref_var) if (math.isfinite(ref_var) and ref_var > 0.0) else 0.05
    bw = max(0.02, 1.06 * ref_std * (float(ref.size) ** (-0.2)))
    inv_bw_norm = 1.0 / (bw * math.sqrt(2.0 * math.pi))

    def _sse_objective(var: float) -> float:
        x_grid, pdf_th = _mp_theoretical_pdf_fp64(var, q_ratio, n_grid=200)
        # With q_ratio = N_active / (T - 1) for mean-centered covariance, continuous MP mass
        # min(1, 1/q_ratio) = min(1, (T - 1)/N_active) matches empirical positive KDE mass
        # pos.size / N_active identically at finite T!
        z_diff = (x_grid[:, None] - pos[None, :]) / bw
        pdf_emp = (np.sum(np.exp(-0.5 * z_diff * z_diff), axis=1) / float(n)) * inv_bw_norm
        err = pdf_th - pdf_emp
        return float(neumaier_sum_fp64(err * err)) / float(x_grid.size)

    opt = optimize.minimize_scalar(_sse_objective, bounds=(1e-3, 1.0), method="bounded")
    sigma_sq = float(np.clip(opt.x, 1e-3, 1.0)) if opt.success and math.isfinite(opt.x) else 1.0
    lam_minus, lam_plus, zero_atom = marchenko_pastur_support_fp64(q_ratio, sigma_sq=sigma_sq)
    return sigma_sq, lam_plus, lam_minus, zero_atom, lam > lam_plus


def _bbp_rie_eigenvalues_fp64(
    eigvals_desc: np.ndarray,
    q_ratio: float,
    sigma_sq: float,
    *,
    eig_floor: float = 1e-10,
) -> np.ndarray:
    """Bun-Bouchaud-Potters (2017) leave-one-out Stieltjes-transform RIE eigenvalues in FP64."""
    lam = _as_strict_float64_np(eigvals_desc, "eigvals_desc")
    n = int(lam.size)
    if n == 0:
        return lam.copy()
    if n == 1:
        return np.maximum(lam, eig_floor)

    # BBP smoothing scale eta = sigma^2 / sqrt(N); leave-one-out excludes j == k self-pole bias!
    eta = max(sigma_sq / math.sqrt(float(n)), 1e-6)
    xi = np.empty(n, dtype=np.float64)
    for k in range(n):
        lk = float(lam[k])
        if lk <= 1e-14:
            xi[k] = max(eig_floor, sigma_sq * 0.25)
            continue
        zk = complex(lk, -eta)
        # Exclude j == k to eliminate spurious O(q * lam_k / sqrt(N)) self-pole spike distortion
        loo_terms = 1.0 / (zk - np.delete(lam, k))
        g_z = complex(np.sum(loo_terms) / float(n))
        denom = abs(1.0 - q_ratio + q_ratio * zk * g_z) ** 2
        if not math.isfinite(denom) or denom <= 1e-18:
            xi[k] = lk
        else:
            xi[k] = lk / denom

    # Enforce exact monotonicity via PAVA and trace-preserving PSD projection
    xi_mono = _pava_nonincreasing_fp64(xi)
    raw_tr = float(neumaier_sum_fp64(lam))
    xi_sum = float(neumaier_sum_fp64(xi_mono))
    if xi_sum > 1e-18:
        xi_mono = xi_mono * (raw_tr / xi_sum)
    return _project_eigenvalues_simplex_floor_fp64(xi_mono, eig_floor)


def rmt_mp_denoise_causal_fp64(
    returns: np.ndarray,
    *,
    end_idx: int | None = None,
    window: int | None = None,
    exclude_current: bool = False,
    method: str = "constant_residual",
    sigma2_mode: str = "fit_bulk",
    preserve_unit_diagonal: bool = True,
    eig_floor: float = 1e-10,
    ddof: int = 1,
) -> RMTDenoiseResult:
    """Strictly causal trailing-window Marchenko-Pastur RMT covariance/correlation denoiser.

    Guarantees:
    - **Zero lookahead (``0.000e+00`` future-mutation drift):** slices ONLY trailing rows
      ``[start_idx, stop_idx)`` prior to any computation, where ``stop_idx = end_idx`` when
      ``exclude_current=True`` or ``end_idx + 1`` when ``exclude_current=False``.
    - **Exact Marchenko-Pastur upper edge:** ``lambda_+ = sigma^2 * (1 + sqrt(N / T))^2``.
    - **Trace-preserving PSD:** denoised eigenvalues are projected onto
      ``{lambda_i >= eig_floor, sum(lambda_i) == tr}``, yielding symmetric PSD correlation and
      covariance matrices with trace preservation ``<= 1e-12``.

    Parameters
    ----------
    returns : np.ndarray
        2D array ``[T_total, N]`` of observations (returns or standardized features).
    end_idx : int | None
        Decision time index (default ``T_total - 1``). No row ``> end_idx`` (or ``>= end_idx``
        if ``exclude_current=True``) is ever accessed.
    window : int | None
        Trailing window length ``T_w``. If ``None``, uses all available prefix rows up to stop.
    exclude_current : bool
        If ``True``, uses strictly lagged window ``[..., end_idx - 1]``.
    method : str
        ``"constant_residual"`` (Laloux-Potters-Bouchaud bulk average shrinkage),
        ``"rie"`` (Bun-Bouchaud-Potters Stieltjes RIE + PAVA), or
        ``"hybrid_rie"`` (BBP RIE on signal spikes + constant residual on bulk ``<= lambda_+``).
    sigma2_mode : str
        ``"fit_bulk"`` (iterative bulk variance ``sigma^2``) or ``"unit"`` (``sigma^2 = 1.0``).
    preserve_unit_diagonal : bool
        If ``True`` (default), normalizes ``corr_denoised`` to exact unit diagonal so
        ``diag(corr_denoised) == 1.0`` and ``diag(cov_denoised) == diag(cov_raw)`` (preserving
        both correlation and covariance trace to ``<= 1e-12``).
    eig_floor : float
        Strict positive eigenvalue floor guaranteeing PSD matrices.
    ddof : int
        Degrees of freedom for sample covariance (default ``1``).
    """
    arr = _as_strict_float64_np(returns, "returns")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [T, N], got shape {arr.shape}")
    t_total, n_assets = arr.shape
    if t_total < 2 or n_assets < 1:
        raise ValueError(f"returns must have T >= 2 and N >= 1, got shape {arr.shape}")
    if eig_floor <= 0.0 or not math.isfinite(eig_floor):
        raise ValueError(f"eig_floor must be positive finite, got {eig_floor}")
    if method not in {"constant_residual", "rie", "hybrid_rie"}:
        raise ValueError(
            f"Unsupported method={method!r}; expected 'constant_residual', 'rie', or 'hybrid_rie'"
        )

    eff_end = (t_total - 1) if end_idx is None else int(end_idx)
    if eff_end < 0 or eff_end >= t_total:
        raise ValueError(f"end_idx={eff_end} out of range [0, {t_total - 1}]")
    stop_idx = eff_end if exclude_current else (eff_end + 1)
    if window is None:
        start_idx = 0
    else:
        if window < 2:
            raise ValueError(f"window must be >= 2, got {window}")
        start_idx = max(0, stop_idx - int(window))

    # Strict causal extraction: future rows >= stop_idx NEVER enter memory below this line!
    sub = np.array(arr[start_idx:stop_idx], dtype=np.float64, copy=True)
    # Filter to complete finite rows within the trailing window
    finite_rows = np.all(np.isfinite(sub), axis=1)
    sub_clean = sub[finite_rows]
    t_w = int(sub_clean.shape[0])
    if t_w <= max(int(ddof), 1) + 1:
        raise ValueError(
            f"Insufficient complete trailing observations ({t_w}) for ddof={ddof} "
            f"in slice [{start_idx}, {stop_idx})"
        )

    # Cancellation-free anchor-shifted two-pass FP64 mean subtraction & sample covariance
    centered = np.empty_like(sub_clean, dtype=np.float64)
    for j in range(n_assets):
        col = sub_clean[:, j]
        anchor = float(col[0])
        shifted = col - anchor
        mu_s = float(neumaier_sum_fp64(shifted)) / float(t_w)
        c_col = shifted - mu_s
        c_col = c_col - float(neumaier_sum_fp64(c_col)) / float(t_w)
        centered[:, j] = c_col
    cov_raw = (centered.T @ centered) / float(t_w - ddof)
    cov_raw = 0.5 * (cov_raw + cov_raw.T)

    diag_var = np.maximum(np.diag(cov_raw), 0.0)
    stds = np.sqrt(diag_var)
    active = stds > 1e-15
    n_active = int(np.sum(active))

    corr_raw = np.zeros((n_assets, n_assets), dtype=np.float64)
    if n_active > 0:
        act_idx = np.flatnonzero(active)
        inv_s = 1.0 / stds[act_idx]
        c_act = cov_raw[np.ix_(act_idx, act_idx)] * np.outer(inv_s, inv_s)
        c_act = np.clip(0.5 * (c_act + c_act.T), -1.0, 1.0)
        np.fill_diagonal(c_act, 1.0)
        corr_raw[np.ix_(act_idx, act_idx)] = c_act
    else:
        return RMTDenoiseResult(
            cov_denoised=np.zeros((n_assets, n_assets), dtype=np.float64),
            corr_denoised=np.zeros((n_assets, n_assets), dtype=np.float64),
            corr_spectral_denoised=np.zeros((n_assets, n_assets), dtype=np.float64),
            cov_raw=cov_raw,
            corr_raw=corr_raw,
            raw_eigenvalues=np.zeros(n_assets, dtype=np.float64),
            denoised_eigenvalues=np.zeros(n_assets, dtype=np.float64),
            eigenvectors=np.eye(n_assets, dtype=np.float64),
            lambda_plus=0.0,
            lambda_minus=0.0,
            mp_zero_atom_mass=0.0,
            sigma_sq=0.0,
            q_ratio=0.0,
            n_signal_factors=0,
            n_active_assets=0,
            active_subspace_rank=0,
            is_full_active_rank=True,
            trace_corr_raw=0.0,
            trace_corr_denoised=0.0,
            trace_cov_raw=0.0,
            trace_cov_denoised=0.0,
            trace_corr_abs_error=0.0,
            trace_cov_abs_error=0.0,
            min_corr_eigenvalue=0.0,
            min_cov_eigenvalue=0.0,
            window_start_idx=start_idx,
            window_end_idx=stop_idx - 1,
            method=method,
            is_psd=True,
        )

    # Eigendecomposition of active correlation matrix (symmetric -> real orthogonal V)
    act_idx = np.flatnonzero(active)
    c_act = corr_raw[np.ix_(act_idx, act_idx)]
    eigvals_asc, eigvecs_asc = np.linalg.eigh(c_act)
    eigvals_desc = np.maximum(eigvals_asc[::-1], 0.0)
    eigvecs_desc = eigvecs_asc[:, ::-1]

    # Mean-centered sample covariance/correlation of T observations has Wishart df = T - 1,
    # so rank(centered) <= min(N_active, T - 1) and exact effective aspect ratio is N / (T - 1).
    df_eff = t_w - 1
    q_ratio = float(n_active) / float(df_eff)
    sigma_sq, lam_plus, lam_minus, zero_atom_mass, sig_mask = _fit_mp_bulk_sigma_sq_fp64(
        eigvals_desc, q_ratio, sigma2_mode=sigma2_mode
    )
    n_signal = int(np.sum(sig_mask))

    # Apply requested spectral denoising rule (all trace-preserving!)
    if method == "constant_residual":
        lam_clean = eigvals_desc.copy()
        bulk_mask = ~sig_mask
        n_bulk = int(np.sum(bulk_mask))
        if n_bulk > 0:
            bulk_avg = float(neumaier_sum_fp64(eigvals_desc[bulk_mask])) / float(n_bulk)
            lam_clean[bulk_mask] = bulk_avg
        lam_clean = _project_eigenvalues_simplex_floor_fp64(lam_clean, eig_floor)
    elif method == "rie":
        lam_clean = _bbp_rie_eigenvalues_fp64(eigvals_desc, q_ratio, sigma_sq, eig_floor=eig_floor)
    else:  # hybrid_rie
        lam_rie = _bbp_rie_eigenvalues_fp64(eigvals_desc, q_ratio, sigma_sq, eig_floor=eig_floor)
        lam_clean = lam_rie.copy()
        bulk_mask = ~sig_mask
        n_bulk = int(np.sum(bulk_mask))
        if n_bulk > 0:
            # Preserve total trace of correlation matrix (= n_active)
            sig_sum = float(neumaier_sum_fp64(lam_clean[sig_mask])) if n_signal > 0 else 0.0
            rem_tr = max(float(n_active) - sig_sum, float(n_bulk) * eig_floor)
            lam_clean[bulk_mask] = rem_tr / float(n_bulk)
        lam_clean = _project_eigenvalues_simplex_floor_fp64(lam_clean, eig_floor)

    # Reconstruct spectral denoised correlation matrix
    c_spec_act = (eigvecs_desc * lam_clean[None, :]) @ eigvecs_desc.T
    c_spec_act = 0.5 * (c_spec_act + c_spec_act.T)

    if preserve_unit_diagonal:
        d_spec = np.sqrt(np.maximum(np.diag(c_spec_act), 1e-18))
        inv_d = 1.0 / d_spec
        c_den_act = c_spec_act * np.outer(inv_d, inv_d)
        c_den_act = np.clip(0.5 * (c_den_act + c_den_act.T), -1.0, 1.0)
        np.fill_diagonal(c_den_act, 1.0)
        # Verify strict PSD floor after unit-diagonal scaling
        e_check, v_check = np.linalg.eigh(c_den_act)
        if float(e_check[0]) < eig_floor:
            e_proj = _project_eigenvalues_simplex_floor_fp64(e_check, eig_floor)
            c_den_act = (v_check * e_proj[None, :]) @ v_check.T
            c_den_act = 0.5 * (c_den_act + c_den_act.T)
            d2 = np.sqrt(np.maximum(np.diag(c_den_act), 1e-18))
            c_den_act = c_den_act / np.outer(d2, d2)
            c_den_act = np.clip(0.5 * (c_den_act + c_den_act.T), -1.0, 1.0)
            np.fill_diagonal(c_den_act, 1.0)
    else:
        c_den_act = c_spec_act

    corr_spec_full = np.zeros((n_assets, n_assets), dtype=np.float64)
    corr_den_full = np.zeros((n_assets, n_assets), dtype=np.float64)
    corr_spec_full[np.ix_(act_idx, act_idx)] = c_spec_act
    corr_den_full[np.ix_(act_idx, act_idx)] = c_den_act

    # Rescale back to covariance units using trailing-window standard deviations
    cov_den_full = corr_den_full * np.outer(stds, stds)
    cov_den_full = 0.5 * (cov_den_full + cov_den_full.T)
    if not preserve_unit_diagonal:
        tr_cov_raw_tmp = float(neumaier_sum_fp64(np.diag(cov_raw)))
        tr_cov_den_tmp = float(neumaier_sum_fp64(np.diag(cov_den_full)))
        if tr_cov_den_tmp > 1e-18 and tr_cov_raw_tmp > 0.0:
            cov_den_full = cov_den_full * (tr_cov_raw_tmp / tr_cov_den_tmp)

    # Embed active spectrum & compute exact audit metrics
    den_eig_act = np.linalg.eigvalsh(c_den_act)[::-1]
    active_rank = int(np.linalg.matrix_rank(c_den_act))
    raw_eig_full = np.zeros(n_assets, dtype=np.float64)
    den_eig_full = np.zeros(n_assets, dtype=np.float64)
    raw_eig_full[:n_active] = eigvals_desc
    den_eig_full[:n_active] = den_eig_act

    eigvecs_full = np.zeros((n_assets, n_assets), dtype=np.float64)
    eigvecs_full[np.ix_(act_idx, np.arange(n_active))] = eigvecs_desc

    tr_corr_raw = float(neumaier_sum_fp64(np.diag(corr_raw)))
    tr_corr_den = float(neumaier_sum_fp64(np.diag(corr_den_full)))
    tr_cov_raw = float(neumaier_sum_fp64(np.diag(cov_raw)))
    tr_cov_den = float(neumaier_sum_fp64(np.diag(cov_den_full)))

    min_corr_eig = float(np.min(np.linalg.eigvalsh(corr_den_full)))
    min_cov_eig = float(np.min(np.linalg.eigvalsh(cov_den_full)))
    is_psd = bool(min_corr_eig >= -1e-12 and min_cov_eig >= -1e-12)

    return RMTDenoiseResult(
        cov_denoised=cov_den_full,
        corr_denoised=corr_den_full,
        corr_spectral_denoised=corr_spec_full,
        cov_raw=cov_raw,
        corr_raw=corr_raw,
        raw_eigenvalues=raw_eig_full,
        denoised_eigenvalues=den_eig_full,
        eigenvectors=eigvecs_full,
        lambda_plus=lam_plus,
        lambda_minus=lam_minus,
        mp_zero_atom_mass=zero_atom_mass,
        sigma_sq=sigma_sq,
        q_ratio=q_ratio,
        n_signal_factors=n_signal,
        n_active_assets=n_active,
        active_subspace_rank=active_rank,
        is_full_active_rank=bool(active_rank == n_active),
        trace_corr_raw=tr_corr_raw,
        trace_corr_denoised=tr_corr_den,
        trace_cov_raw=tr_cov_raw,
        trace_cov_denoised=tr_cov_den,
        trace_corr_abs_error=abs(tr_corr_den - tr_corr_raw),
        trace_cov_abs_error=abs(tr_cov_den - tr_cov_raw),
        min_corr_eigenvalue=min_corr_eig,
        min_cov_eigenvalue=min_cov_eig,
        window_start_idx=start_idx,
        window_end_idx=stop_idx - 1,
        method=method,
        is_psd=is_psd,
    )


def rmt_mp_denoise_rolling_causal_fp64(
    returns: np.ndarray,
    *,
    window: int,
    step: int = 1,
    exclude_current: bool = True,
    method: str = "constant_residual",
    sigma2_mode: str = "fit_bulk",
    preserve_unit_diagonal: bool = True,
    eig_floor: float = 1e-10,
) -> dict[int, RMTDenoiseResult]:
    """Run strictly causal trailing-window RMT denoising across rolling decision indices."""
    arr = _as_strict_float64_np(returns, "returns")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [T, N], got {arr.shape}")
    if window < 4 or step < 1:
        raise ValueError(f"window must be >= 4 and step >= 1, got window={window}, step={step}")
    t_total = arr.shape[0]
    first_t = window if exclude_current else (window - 1)
    out: dict[int, RMTDenoiseResult] = {}
    for t in range(first_t, t_total, step):
        out[t] = rmt_mp_denoise_causal_fp64(
            arr,
            end_idx=t,
            window=window,
            exclude_current=exclude_current,
            method=method,
            sigma2_mode=sigma2_mode,
            preserve_unit_diagonal=preserve_unit_diagonal,
            eig_floor=eig_floor,
        )
    return out


def rmt_denoise_feature_matrix_causal_fp64(
    x: np.ndarray,
    *,
    window: int = 120,
    min_obs: int | None = None,
    method: str = "constant_residual",
    eig_floor: float = 1e-10,
) -> np.ndarray:
    """Strictly causal, 100% NON-DESTRUCTIVE full-rank RMT spectral denoiser on ``[T, F]``.

    Preserves 100% of rows, 100% of feature dimensions ``F``, and full ``F x F`` rank (NO
    destructive PCA truncation!). At each time ``t``, fits the Marchenko-Pastur spectrum
    strictly on lagged history ``[max(0, t - window), t)`` (ZERO dependence on ``t`` or ``> t``)
    and applies the full-rank spectral shrinkage operator
        ``W_den = V @ diag(sqrt(lambda_clean / lambda_raw)) @ V^T``
    which passes signal factors (``lambda_i > lambda_+``) intact while shrinking ONLY the
    Marchenko-Pastur noise bulk eigenvalues.
    """
    arr = _as_strict_float64_np(x, "x")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [T, F], got shape {arr.shape}")
    t_len, n_feat = arr.shape
    req = max(n_feat + 4, window // 2) if min_obs is None else int(min_obs)
    out = arr.copy()
    if n_feat < 2 or t_len <= req:
        return out

    for t in range(req, t_len):
        if not bool(np.all(np.isfinite(arr[t]))):
            continue
        lo = max(0, t - window)
        hist = arr[lo:t]
        fin_hist = hist[np.all(np.isfinite(hist), axis=1)]
        if fin_hist.shape[0] < req:
            continue
        mu = np.array(
            [
                float(neumaier_sum_fp64(fin_hist[:, j])) / float(fin_hist.shape[0])
                for j in range(n_feat)
            ],
            dtype=np.float64,
        )
        diff_h = fin_hist - mu[None, :]
        sd = np.sqrt(
            np.maximum(
                np.array(
                    [
                        float(neumaier_sum_fp64(diff_h[:, j] * diff_h[:, j]))
                        / float(fin_hist.shape[0] - 1)
                        for j in range(n_feat)
                    ],
                    dtype=np.float64,
                ),
                0.0,
            )
        )
        active = sd > 1e-12
        n_act = int(np.sum(active))
        if n_act < 2:
            continue
        res = rmt_mp_denoise_causal_fp64(
            fin_hist,
            end_idx=fin_hist.shape[0] - 1,
            window=None,
            exclude_current=False,
            method=method,
            preserve_unit_diagonal=False,
            eig_floor=eig_floor,
        )
        act_idx = np.flatnonzero(active)
        v_act = res.eigenvectors[np.ix_(act_idx, np.arange(n_act))]
        lam_raw = np.maximum(res.raw_eigenvalues[:n_act], eig_floor)
        lam_den = np.maximum(res.denoised_eigenvalues[:n_act], eig_floor)
        # Full-rank spectral gain: 1.0 on signal spikes, smooth shrinkage on MP noise bulk
        gain = np.sqrt(lam_den / lam_raw)
        z_t = (arr[t, act_idx] - mu[act_idx]) / sd[act_idx]
        z_clean = v_act @ (gain * (v_act.T @ z_t))
        out[t, act_idx] = mu[act_idx] + sd[act_idx] * z_clean
    return out


# ---------------------------------------------------------------------------
# 2. Causal FFD Fractional Differentiation & Clean-Room FP64 ADF / KPSS
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ADFTestResult:
    """Clean-room IEEE FP64 Augmented Dickey-Fuller stationarity test receipt."""

    t_stat: float
    p_value_approx: float
    critical_1pct: float
    critical_5pct: float
    critical_10pct: float
    lags_used: int
    n_obs: int
    regression: str
    is_stationary_5pct: bool
    is_stationary_1pct: bool


@dataclass(frozen=True, slots=True)
class KPSSTestResult:
    """Clean-room IEEE FP64 KPSS stationarity test receipt (H0: stationary)."""

    stat: float
    critical_10pct: float
    critical_5pct: float
    critical_1pct: float
    lags_used: int
    n_obs: int
    regression: str
    is_stationary_5pct: bool


@dataclass(frozen=True)
class MinDSelectionResult:
    """Purged-train-only minimum fractional differentiation order ``d*`` receipt.

    ``achieved_stationarity`` explicitly tracks ``stationarity_criterion`` (``"adf_only"`` by
    default, or ``"adf_and_kpss"`` when ``require_kpss_confirmation=True``), alongside the
    separate ``achieved_adf_stationarity`` and ``achieved_kpss_stationarity`` booleans.
    """

    d_star: float
    achieved_stationarity: bool
    achieved_adf_stationarity: bool
    achieved_kpss_stationarity: bool
    stationarity_criterion: str
    adf_result: ADFTestResult
    kpss_result: KPSSTestResult
    corr_with_original: float
    window_width: int
    weights: np.ndarray
    train_end_idx: int
    train_effective_end_idx: int
    purge_gap: int
    embargo: int
    n_train_valid: int
    search_table: tuple[dict[str, float | int | bool], ...]


def compute_ffd_weights_fp64(
    d: float,
    *,
    thresh: float = 1e-5,
    max_width: int | None = None,
) -> np.ndarray:
    """Compute Lopez de Prado Fixed-Width Window Fractional Differentiation weights in FP64.

    Recurrence: ``w_0 = 1.0``, ``w_k = -w_{k-1} * (d - k + 1) / k``, truncated as soon as
    ``|w_k| < thresh`` (or when ``len(w) == max_width`` if specified).
    Returned in lag order ``[w_0, w_1, ..., w_{L-1}]`` so ``x_ffd[t] = sum_{k=0}^{L-1} w_k x[t-k]``.
    """
    d_f = float(d)
    if not math.isfinite(d_f) or d_f < 0.0 or d_f > 2.0:
        raise ValueError(f"Fractional order d must lie in [0.0, 2.0], got {d!r}")
    if not math.isfinite(thresh) or thresh <= 0.0:
        raise ValueError(f"thresh must be positive finite, got {thresh!r}")
    cap = 100_000 if max_width is None else int(max_width)
    if cap < 1:
        raise ValueError(f"max_width must be >= 1, got {max_width!r}")

    weights: list[float] = [1.0]
    k = 1
    while k < cap:
        w_next = -weights[-1] * ((d_f - float(k) + 1.0) / float(k))
        if abs(w_next) < thresh:
            break
        weights.append(w_next)
        k += 1
    return np.asarray(weights, dtype=np.float64)


def fracdiff_ffd_causal_fp64(
    series: np.ndarray,
    d: float,
    *,
    thresh: float = 1e-5,
    max_width: int | None = None,
) -> np.ndarray:
    """Strictly causal Lopez de Prado FFD fractional differentiation in IEEE FP64.

    Uses the exact anchor-subtracted identity to eliminate catastrophic cancellation on large
    price levels:
        ``sum_{k=0}^{L-1} w_k x_{t-k} = W_sum * x_t + sum_{k=1}^{L-1} w_k (x_{t-k} - x_t)``
    where ``W_sum = sum_{k=0}^{L-1} w_k`` is Neumaier-compensated.
    Evaluated directly over causal trailing slices ``[t - L + 1, t]`` (ZERO FFT, ZERO future
    element access -> guaranteed literal ``0.000e+00`` future-mutation invariance!).
    Supports 1D ``[T]`` or 2D ``[T, N]`` arrays along axis 0.
    """
    arr = _as_strict_float64_np(series, "series")
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D [T] or 2D [T, N] array, got shape {arr.shape}")
    squeeze = arr.ndim == 1
    x2d = arr[:, None] if squeeze else arr
    t_len, n_cols = x2d.shape

    w = compute_ffd_weights_fp64(d, thresh=thresh, max_width=max_width)
    width = int(w.size)
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    if width == 0 or t_len < width:
        return out[:, 0] if squeeze else out

    if width == 1:
        # d == 0.0 -> identity on finite values
        out = np.where(np.isfinite(x2d), w[0] * x2d, np.nan)
        return out[:, 0] if squeeze else out

    w_sum = float(neumaier_sum_fp64(w))
    # Reverse tail weights w[1:] so per-row lag reduction executes identically independent of t_len!
    w_tail_rev = np.ascontiguousarray(w[:0:-1], dtype=np.float64)
    m_tail = width - 1

    # Vectorized chunked causal sliding-window reduction (row-independent => 0.000e+00 drift!)
    # Process in moderate row chunks to keep peak memory tiny (< 4 MiB) even for long 1m tapes.
    chunk_rows = max(1, min(256, 262_144 // max(1, m_tail)))
    for c in range(n_cols):
        col = x2d[:, c]
        views = np.lib.stride_tricks.sliding_window_view(col, window_shape=width)
        n_win = views.shape[0]
        for r0 in range(0, n_win, chunk_rows):
            r1 = min(n_win, r0 + chunk_rows)
            seg = views[r0:r1]  # shape (B, width): row i is col[r0+i : r0+i+width]
            ok_row = np.all(np.isfinite(seg), axis=1)
            if not bool(np.any(ok_row)):
                continue
            seg_ok = seg[ok_row]
            anchor = seg_ok[:, -1]
            diffs = seg_ok[:, :-1] - anchor[:, None]
            # Row-independent elementwise sum along lag axis (never cross-row BLAS GEMM!)
            val = w_sum * anchor + np.sum(diffs * w_tail_rev[None, :], axis=1, dtype=np.float64)
            out_slice = out[m_tail + r0 : m_tail + r1, c]
            out_slice[ok_row] = val

    return out[:, 0] if squeeze else out


def _mackinnon_critical_value(regression: str, alpha: float, n_obs: int) -> float:
    b_inf, b1, b2, b3 = _MACKINNON_CV_COEFFS[regression][alpha]
    inv_t = 1.0 / float(max(n_obs, 1))
    return float(b_inf + b1 * inv_t + b2 * (inv_t**2) + b3 * (inv_t**3))


def _adf_approx_pvalue(
    t_stat: float,
    cv_1: float,
    cv_5: float,
    cv_10: float,
) -> float:
    """Monotone log-linear interpolation of ADF p-value anchored at MacKinnon 1%/5%/10%."""
    if not math.isfinite(t_stat):
        return 1.0
    # Upper-tail Gaussian approximation when clearly non-stationary (t_stat > cv_10)
    if t_stat >= cv_10:
        # Smoothly connect p(cv_10)=0.10 to p(0)=0.95+ via standard normal CDF shift
        shift = cv_10 - float(stats.norm.ppf(0.10))
        return float(np.clip(stats.norm.cdf(t_stat - shift), 0.10, 1.0))
    if t_stat >= cv_5:
        frac = (t_stat - cv_5) / max(cv_10 - cv_5, 1e-12)
        return float(math.exp(math.log(0.05) + frac * (math.log(0.10) - math.log(0.05))))
    if t_stat >= cv_1:
        frac = (t_stat - cv_1) / max(cv_5 - cv_1, 1e-12)
        return float(math.exp(math.log(0.01) + frac * (math.log(0.05) - math.log(0.01))))
    # Extrapolate smoothly into deep stationary tail (< 1%)
    slope = (math.log(0.05) - math.log(0.01)) / max(cv_5 - cv_1, 1e-12)
    log_p = math.log(0.01) + (t_stat - cv_1) * slope
    return float(max(1e-15, math.exp(max(log_p, -35.0))))


def _adf_ols_qr_fp64(
    y: np.ndarray,
    lags: int,
    regression: str,
) -> tuple[float, float, int]:
    """Fit ADF regression for fixed ``lags`` using FP64 thin QR (fallback SVD).

    Returns ``(t_stat, aic, n_eff)``.
    """
    n = int(y.size)
    dy = np.diff(y)  # length n - 1: dy[i] = y[i+1] - y[i]
    m = (n - 1) - lags
    if m < lags + 5:
        return float("nan"), float("inf"), m

    target = dy[lags:]  # dy_t for t = lags+1 .. n-1
    y_lag1 = y[lags : n - 1]

    cols: list[np.ndarray] = [y_lag1]
    if regression in ("c", "ct"):
        cols.append(np.ones(m, dtype=np.float64))
    if regression == "ct":
        cols.append(np.arange(1, m + 1, dtype=np.float64) / float(m))
    for j in range(1, lags + 1):
        cols.append(dy[lags - j : n - 1 - j])

    x_mat = np.column_stack(cols)
    k = int(x_mat.shape[1])
    if m <= k + 1:
        return float("nan"), float("inf"), m

    # Reduced QR solve (immune to X^T X condition squaring!)
    q_mat, r_mat = np.linalg.qr(x_mat, mode="reduced")
    diag_r = np.abs(np.diag(r_mat))
    cond_bad = bool(np.min(diag_r) <= 1e-12 * max(float(np.max(diag_r)), 1.0))

    if not cond_bad:
        qty = q_mat.T @ target
        beta = np.linalg.solve(r_mat, qty)
        resid = target - x_mat @ beta
        rss = float(neumaier_sum_fp64(resid * resid))
        sigma2 = max(rss / float(m - k), 0.0)
        # Var(beta_0) = sigma2 * ||(R^{-1})_{0, :}||_2^2
        r_inv = np.linalg.solve(r_mat, np.eye(k, dtype=np.float64))
        var_gamma = sigma2 * float(neumaier_sum_fp64(r_inv[0] * r_inv[0]))
    else:
        u_mat, s_vals, vt_mat = np.linalg.svd(x_mat, full_matrices=False)
        tol = 1e-12 * max(float(s_vals[0]), 1.0)
        inv_s = np.where(s_vals > tol, 1.0 / np.where(s_vals > tol, s_vals, 1.0), 0.0)
        beta = vt_mat.T @ (inv_s * (u_mat.T @ target))
        resid = target - x_mat @ beta
        rss = float(neumaier_sum_fp64(resid * resid))
        eff_rank = int(np.sum(s_vals > tol))
        if m <= eff_rank:
            return float("nan"), float("inf"), m
        sigma2 = max(rss / float(m - eff_rank), 0.0)
        v_row0 = vt_mat[:, 0] * inv_s
        var_gamma = sigma2 * float(neumaier_sum_fp64(v_row0 * v_row0))

    if var_gamma <= 1e-30:
        # Degenerate zero-residual case: deterministic contraction or constant
        t_stat = -1e6 if float(beta[0]) < -1e-12 else 0.0
    else:
        t_stat = float(beta[0]) / math.sqrt(var_gamma)

    # AIC evaluated on identical sample length using log(RSS / m)
    aic = float(m) * math.log(max(rss / float(m), 1e-300)) + 2.0 * float(k)
    return t_stat, aic, m


def _rescale_power_of_two_fp64(arr: np.ndarray, exp_shift: int) -> np.ndarray:
    """Apply exact IEEE-754 power-of-2 scaling ``arr * 2**exp_shift`` safely for ALL subnormals.

    Splits shifts with ``|exp_shift| > 512`` into exact power-of-2 steps via ``np.ldexp`` so even
    the smallest binary64 subnormal ``2**-1074`` (requiring ``exp_shift = +1074 > 1023``) scales
    to ``O(1)`` with 0 ULP mantissa distortion and ZERO intermediate overflow.
    """
    out = _as_strict_float64_np(arr, "arr")
    rem = int(exp_shift)
    while rem != 0:
        step = max(-512, min(512, rem))
        out = np.ldexp(out, step)
        rem -= step
    return out


def _center_and_normalize_shift_scale_invariant_fp64(
    y_raw: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Subtract exact two-pass/anchor-shifted sample mean BEFORE measuring scale in FP64.

    Guarantees both exact additive shift invariance (e.g. ``(0, 2, ..., 126) + 2**53``) and exact
    multiplicative scale invariance down to binary64 subnormals (e.g. ``(0, 2, ..., 126)*2**-1074``)
    and near ``DBL_MAX`` with ZERO catastrophic cancellation and ZERO overflow/underflow.
    """
    y_min = float(np.min(y_raw))
    y_max = float(np.max(y_raw))
    if y_min == y_max:
        return np.zeros_like(y_raw, dtype=np.float64), 0.0

    y_max_abs = max(abs(y_min), abs(y_max))
    if y_max_abs > 1e150 or y_max_abs < 1e-150:
        # Multi-step exact IEEE power-of-2 shift -> 0 ULP mantissa distortion, safe for 2**-1074!
        _, exp = math.frexp(y_max_abs)
        y_work = _rescale_power_of_two_fp64(y_raw, -exp)
    else:
        y_work = y_raw

    # Anchor subtraction prior to Neumaier two-pass demeaning eliminates cancellation at 2**53+
    n = int(y_work.size)
    anchor = float(y_work[0])
    shifted = y_work - anchor
    mu_shift = float(neumaier_sum_fp64(shifted)) / float(n)
    y_centered = shifted - mu_shift
    # Second compensated pass removes any residual FP rounding drift in the sample mean
    mu_corr = float(neumaier_sum_fp64(y_centered)) / float(n)
    y_centered = y_centered - mu_corr

    c_scale = float(np.max(np.abs(y_centered)))
    if not math.isfinite(c_scale) or c_scale == 0.0:
        return np.zeros_like(y_raw, dtype=np.float64), 0.0
    return y_centered / c_scale, c_scale


def adf_test_fp64(
    series: np.ndarray,
    *,
    max_lag: int | None = None,
    fixed_lag: int | None = None,
    regression: str = "c",
) -> ADFTestResult:
    """Clean-room IEEE FP64 Augmented Dickey-Fuller test (ZERO ``statsmodels`` dependency!).

    Selects optimal lag ``p in [0, max_lag]`` by AIC on a common effective sample window (when
    ``fixed_lag is None``) and evaluates MacKinnon (2010) finite-sample critical values.
    For ``regression in ("c", "ct")``, performs exact anchor-shifted two-pass demeaning BEFORE
    measuring scale so results are invariant to both large additive shifts (e.g. ``+ 2**53``) and
    multiplicative unit rescaling (e.g. ``1e-12 * x``).
    """
    if regression not in _MACKINNON_CV_COEFFS:
        raise ValueError(f"Unsupported regression={regression!r}; expected 'n', 'c', or 'ct'")
    raw = _as_strict_float64_np(series, "series").ravel()
    y_raw = raw[np.isfinite(raw)]
    n = int(y_raw.size)
    if n < 12:
        raise ValueError(f"ADF test requires at least 12 finite observations, got {n}")

    if regression in ("c", "ct"):
        y, c_scale = _center_and_normalize_shift_scale_invariant_fp64(y_raw)
        is_constant = c_scale == 0.0
    else:
        # No-constant regression ("n") is scale-invariant (not shift-invariant); subnormal-safe!
        y_min = float(np.min(y_raw))
        y_max = float(np.max(y_raw))
        y_max_abs = max(abs(y_min), abs(y_max))
        is_constant = y_min == y_max or y_max_abs == 0.0
        if is_constant:
            y = np.zeros_like(y_raw, dtype=np.float64)
        else:
            if y_max_abs > 1e150 or y_max_abs < 1e-150:
                _, exp = math.frexp(y_max_abs)
                y_work = _rescale_power_of_two_fp64(y_raw, -exp)
                y = y_work / float(np.max(np.abs(y_work)))
            else:
                y = y_raw / y_max_abs

    if is_constant:
        cv1 = _mackinnon_critical_value(regression, 0.01, n - 1)
        cv5 = _mackinnon_critical_value(regression, 0.05, n - 1)
        cv10 = _mackinnon_critical_value(regression, 0.10, n - 1)
        return ADFTestResult(
            t_stat=0.0,
            p_value_approx=1.0,
            critical_1pct=cv1,
            critical_5pct=cv5,
            critical_10pct=cv10,
            lags_used=0,
            n_obs=n - 1,
            regression=regression,
            is_stationary_5pct=False,
            is_stationary_1pct=False,
        )

    if fixed_lag is not None:
        if fixed_lag < 0:
            raise ValueError(f"fixed_lag must be >= 0, got {fixed_lag}")
        best_lag = min(int(fixed_lag), max(0, (n - 6) // 3))
    else:
        default_max = int(math.floor(12.0 * ((float(n) / 100.0) ** 0.25)))
        cap_lag = max(0, min(default_max if max_lag is None else int(max_lag), (n - 8) // 3))
        # Compare AIC across lags on the exact common effective sample [cap_lag:]
        best_lag = 0
        best_aic = float("inf")
        dy = np.diff(y)
        m_common = (n - 1) - cap_lag
        if m_common >= cap_lag + 5:
            target_c = dy[cap_lag:]
            y_lag1_c = y[cap_lag : n - 1]
            for p in range(cap_lag + 1):
                cols: list[np.ndarray] = [y_lag1_c]
                if regression in ("c", "ct"):
                    cols.append(np.ones(m_common, dtype=np.float64))
                if regression == "ct":
                    cols.append(np.arange(1, m_common + 1, dtype=np.float64) / float(m_common))
                for j in range(1, p + 1):
                    cols.append(dy[cap_lag - j : n - 1 - j])
                x_c = np.column_stack(cols)
                q_c, r_c = np.linalg.qr(x_c, mode="reduced")
                diag_r = np.abs(np.diag(r_c))
                if float(np.min(diag_r)) <= 1e-12 * max(float(np.max(diag_r)), 1.0):
                    beta_c, *_ = np.linalg.lstsq(x_c, target_c, rcond=None)
                else:
                    beta_c = np.linalg.solve(r_c, q_c.T @ target_c)
                res_c = target_c - x_c @ beta_c
                rss_c = float(neumaier_sum_fp64(res_c * res_c))
                aic_c = float(m_common) * math.log(
                    max(rss_c / float(m_common), 1e-300)
                ) + 2.0 * float(x_c.shape[1])
                if aic_c < best_aic:
                    best_aic = aic_c
                    best_lag = p

    t_stat, _, n_eff = _adf_ols_qr_fp64(y, best_lag, regression)
    cv1 = _mackinnon_critical_value(regression, 0.01, n_eff)
    cv5 = _mackinnon_critical_value(regression, 0.05, n_eff)
    cv10 = _mackinnon_critical_value(regression, 0.10, n_eff)
    pval = _adf_approx_pvalue(t_stat, cv1, cv5, cv10)

    return ADFTestResult(
        t_stat=float(t_stat),
        p_value_approx=pval,
        critical_1pct=cv1,
        critical_5pct=cv5,
        critical_10pct=cv10,
        lags_used=int(best_lag),
        n_obs=int(n_eff),
        regression=regression,
        is_stationary_5pct=bool(math.isfinite(t_stat) and t_stat < cv5),
        is_stationary_1pct=bool(math.isfinite(t_stat) and t_stat < cv1),
    )


def kpss_test_fp64(
    series: np.ndarray,
    *,
    regression: str = "c",
    nlags: int | None = None,
) -> KPSSTestResult:
    """Clean-room, 100% scale-invariant IEEE FP64 KPSS test (H0: level/trend stationary)."""
    if regression not in _KPSS_CRITICAL_VALUES:
        raise ValueError(f"Unsupported regression={regression!r}; expected 'c' or 'ct'")
    raw = _as_strict_float64_np(series, "series").ravel()
    y_raw = raw[np.isfinite(raw)]
    n = int(y_raw.size)
    if n < 12:
        raise ValueError(f"KPSS test requires at least 12 finite observations, got {n}")

    # Schwert / Hobijn-Franses-Ooms Bartlett bandwidth
    lags = int(math.ceil(4.0 * ((float(n) / 100.0) ** 0.25))) if nlags is None else int(nlags)
    lags = max(0, min(lags, n - 2))
    cvs = _KPSS_CRITICAL_VALUES[regression]

    # Subtract exact two-pass/anchor-shifted sample mean BEFORE measuring scale!
    # Preserves exact KPSS statistic under both additive shifts (e.g. + 2**53) and unit rescaling.
    y, c_scale = _center_and_normalize_shift_scale_invariant_fp64(y_raw)
    if c_scale == 0.0:
        return KPSSTestResult(
            stat=0.0,
            critical_10pct=cvs[0.10],
            critical_5pct=cvs[0.05],
            critical_1pct=cvs[0.01],
            lags_used=lags,
            n_obs=n,
            regression=regression,
            is_stationary_5pct=True,
        )

    if regression == "c":
        # y is already exact two-pass zero-mean with unit max-norm (max(|y|) == 1.0)!
        mu_chk = float(neumaier_sum_fp64(y)) / float(n)
        resid = y - mu_chk
        resid_scale = float(np.max(np.abs(resid)))
        if not math.isfinite(resid_scale) or resid_scale == 0.0:
            return KPSSTestResult(
                stat=0.0,
                critical_10pct=cvs[0.10],
                critical_5pct=cvs[0.05],
                critical_1pct=cvs[0.01],
                lags_used=lags,
                n_obs=n,
                regression=regression,
                is_stationary_5pct=True,
            )
    else:
        t_grid = np.arange(1, n + 1, dtype=np.float64) / float(n)
        x_mat = np.column_stack([np.ones(n, dtype=np.float64), t_grid])
        q_mat, r_mat = np.linalg.qr(x_mat, mode="reduced")
        beta = np.linalg.solve(r_mat, q_mat.T @ y)
        resid = y - x_mat @ beta
        # Measured strictly relative to centered unit variation (NEVER relative to DC offset!)
        resid_scale = float(np.max(np.abs(resid)))
        if not math.isfinite(resid_scale) or resid_scale <= 1e-13:
            return KPSSTestResult(
                stat=0.0,
                critical_10pct=cvs[0.10],
                critical_5pct=cvs[0.05],
                critical_1pct=cvs[0.01],
                lags_used=lags,
                n_obs=n,
                regression=regression,
                is_stationary_5pct=True,
            )

    # Rescale residuals to O(1) unit max-norm (exact ratio eta/lrv is homogeneous of degree 0!)
    u = resid / resid_scale
    s_proc = np.cumsum(u, dtype=np.float64)
    eta = float(neumaier_sum_fp64(s_proc * s_proc)) / (float(n) ** 2)

    gamma0 = float(neumaier_sum_fp64(u * u)) / float(n)
    lrv = gamma0
    for lag in range(1, lags + 1):
        w_bartlett = 1.0 - float(lag) / float(lags + 1)
        gamma_l = float(neumaier_sum_fp64(u[lag:] * u[:-lag])) / float(n)
        lrv += 2.0 * w_bartlett * gamma_l

    if lrv <= 1e-30:
        stat = 0.0 if eta <= 1e-30 else float("inf")
    else:
        stat = float(eta / lrv)
    return KPSSTestResult(
        stat=stat,
        critical_10pct=cvs[0.10],
        critical_5pct=cvs[0.05],
        critical_1pct=cvs[0.01],
        lags_used=lags,
        n_obs=n,
        regression=regression,
        is_stationary_5pct=bool(math.isfinite(stat) and stat < cvs[0.05]),
    )


def find_min_d_purged_fp64(
    series: np.ndarray,
    *,
    train_end_idx: int,
    purge_gap: int = 0,
    embargo: int = 0,
    d_grid: Sequence[float] | np.ndarray | None = None,
    thresh: float = 1e-5,
    max_width: int | None = None,
    alpha_level: float = 0.05,
    max_lag: int | None = None,
    regression: str = "c",
    min_valid_obs: int = 64,
    require_kpss_confirmation: bool = False,
) -> MinDSelectionResult:
    """Select minimum fractional differentiation order ``d* in [0, 1]`` strictly on purged train.

    Guarantees:
    - Slices ``series[:train_end_idx - purge_gap - embargo]`` BEFORE any weight or ADF evaluation:
      mutating any observation ``>= train_end_idx`` (or within the purged/embargoed zone) yields
      literal ``0.000e+00`` identical ``d_star``, ADF t-stat, correlation, and FIR weights.
    - Uses clean-room FP64 QR-ADF with MacKinnon (2010) critical values (zero ``statsmodels``).
    - Explicitly distinguishes ``stationarity_criterion="adf_only"`` (default) from
      ``stationarity_criterion="adf_and_kpss"`` (when ``require_kpss_confirmation=True``).
    """
    arr = _as_strict_float64_np(series, "series").ravel()
    t_total = int(arr.size)
    if train_end_idx <= 0 or train_end_idx > t_total:
        raise ValueError(f"train_end_idx={train_end_idx} out of range (0, {t_total}]")
    if purge_gap < 0 or embargo < 0:
        raise ValueError(f"purge_gap and embargo must be >= 0, got {purge_gap}, {embargo}")
    if alpha_level not in (0.01, 0.05, 0.10):
        raise ValueError(f"alpha_level must be one of (0.01, 0.05, 0.10), got {alpha_level}")

    eff_end = int(train_end_idx) - int(purge_gap) - int(embargo)
    if eff_end < min_valid_obs:
        raise ValueError(
            f"Purged training length {eff_end} < min_valid_obs={min_valid_obs} "
            f"(train_end_idx={train_end_idx}, purge_gap={purge_gap}, embargo={embargo})"
        )

    # Strict purged train-only slice: future rows NEVER enter memory!
    train_slice = np.array(arr[:eff_end], dtype=np.float64, copy=True)
    grid = (
        np.round(np.linspace(0.0, 1.0, 21), 4)
        if d_grid is None
        else np.sort(_as_strict_float64_np(d_grid, "d_grid").ravel())
    )
    if grid.size == 0 or float(grid[0]) < 0.0 or float(grid[-1]) > 2.0:
        raise ValueError("d_grid must be non-empty with values in [0.0, 2.0]")

    criterion_name = "adf_and_kpss" if require_kpss_confirmation else "adf_only"
    search_rows: list[dict[str, float | int | bool]] = []
    chosen: (
        tuple[float, bool, bool, bool, ADFTestResult, KPSSTestResult, float, np.ndarray, int] | None
    ) = None
    last_valid: (
        tuple[float, bool, bool, bool, ADFTestResult, KPSSTestResult, float, np.ndarray, int] | None
    ) = None

    for d_val in grid:
        d_f = float(d_val)
        w = compute_ffd_weights_fp64(d_f, thresh=thresh, max_width=max_width)
        ffd = fracdiff_ffd_causal_fp64(train_slice, d_f, thresh=thresh, max_width=max_width)
        ok = np.isfinite(ffd) & np.isfinite(train_slice)
        n_ok = int(np.sum(ok))
        if n_ok < min_valid_obs:
            search_rows.append(
                {
                    "d": d_f,
                    "window_width": int(w.size),
                    "n_valid": n_ok,
                    "adf_t_stat": float("nan"),
                    "critical_value": float("nan"),
                    "adf_stationary": False,
                    "kpss_stat": float("nan"),
                    "kpss_stationary": False,
                    "stationary": False,
                    "corr_with_original": float("nan"),
                }
            )
            continue

        adf_res = adf_test_fp64(ffd[ok], max_lag=max_lag, regression=regression)
        kpss_res = kpss_test_fp64(ffd[ok], regression="c" if regression == "n" else regression)
        cv = (
            adf_res.critical_1pct
            if alpha_level == 0.01
            else (adf_res.critical_5pct if alpha_level == 0.05 else adf_res.critical_10pct)
        )
        adf_stat_ok = bool(math.isfinite(adf_res.t_stat) and adf_res.t_stat < cv)
        kpss_cv = (
            kpss_res.critical_1pct
            if alpha_level == 0.01
            else (kpss_res.critical_5pct if alpha_level == 0.05 else kpss_res.critical_10pct)
        )
        kpss_stat_ok = bool(math.isfinite(kpss_res.stat) and kpss_res.stat < kpss_cv)
        is_stat = (adf_stat_ok and kpss_stat_ok) if require_kpss_confirmation else adf_stat_ok
        corr_orig = _pearson_corr_1d_fp64(ffd[ok], train_slice[ok])

        search_rows.append(
            {
                "d": d_f,
                "window_width": int(w.size),
                "n_valid": n_ok,
                "adf_t_stat": adf_res.t_stat,
                "critical_value": cv,
                "adf_stationary": adf_stat_ok,
                "kpss_stat": kpss_res.stat,
                "kpss_stationary": kpss_stat_ok,
                "stationary": is_stat,
                "corr_with_original": corr_orig,
            }
        )
        candidate = (
            d_f,
            is_stat,
            adf_stat_ok,
            kpss_stat_ok,
            adf_res,
            kpss_res,
            corr_orig,
            w,
            n_ok,
        )
        last_valid = candidate
        if is_stat and chosen is None:
            chosen = candidate

    if chosen is None:
        if last_valid is None:
            raise ValueError(
                f"No d in d_grid yielded >= {min_valid_obs} valid observations for "
                f"eff_end={eff_end}, thresh={thresh}, max_width={max_width}"
            )
        chosen = last_valid

    (
        d_star,
        achieved,
        achieved_adf,
        achieved_kpss,
        adf_final,
        kpss_final,
        corr_final,
        w_final,
        n_ok_final,
    ) = chosen
    return MinDSelectionResult(
        d_star=d_star,
        achieved_stationarity=achieved,
        achieved_adf_stationarity=achieved_adf,
        achieved_kpss_stationarity=achieved_kpss,
        stationarity_criterion=criterion_name,
        adf_result=adf_final,
        kpss_result=kpss_final,
        corr_with_original=corr_final,
        window_width=int(w_final.size),
        weights=w_final,
        train_end_idx=int(train_end_idx),
        train_effective_end_idx=eff_end,
        purge_gap=int(purge_gap),
        embargo=int(embargo),
        n_train_valid=n_ok_final,
        search_table=tuple(search_rows),
    )


# ---------------------------------------------------------------------------
# 3. Causal One-Sided Hampel/MAD Filter, Stale-Quote Detector & Roll Bounce
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalHampelResult:
    """Output of strictly one-sided causal Hampel/MAD outlier & bad-tick filter."""

    filtered: np.ndarray
    rolling_median: np.ndarray
    rolling_scale: np.ndarray
    robust_z: np.ndarray
    outlier_mask: np.ndarray
    outlier_rate: float
    quarantine_mode: str


@dataclass(frozen=True)
class StaleQuoteResult:
    """Output of strictly causal stale-quote / flatline run-length detector."""

    flatline_run_length: np.ndarray
    is_stale: np.ndarray
    max_run_length: int
    stale_fraction: float


@dataclass(frozen=True)
class RollBounceNoiseResult:
    """Output of strictly causal Roll (1984) bid-ask bounce microstructure noise estimator."""

    effective_spread: np.ndarray
    bounce_half_spread: np.ndarray
    lag1_autocov: np.ndarray
    noise_variance_share: np.ndarray
    is_bounce_regime: np.ndarray


_HAMPEL_UNIT_DUST_FLOOR: float = math.ldexp(1.0, -50)
_HAMPEL_SMALL_SORT_THRESHOLD: int = 32
_HAMPEL_CHUNK_ELEMS: int = 131_072
_SMALLEST_SUBNORMAL_F64: float = float(np.finfo(np.float64).smallest_subnormal)


def _ldexp_scalar_safe_fp64(val: float, exp_shift: int) -> float:
    """Apply exact IEEE-754 power-of-2 scaling ``val * 2**exp_shift`` safely for subnormals."""
    out = float(val)
    rem = int(exp_shift)
    while rem != 0 and out != 0.0:
        step = max(-512, min(512, rem))
        try:
            out = math.ldexp(out, step)
        except OverflowError:
            return math.copysign(math.inf, out)
        rem -= step
    return out


def _dyadic_scale_floor_in_unit_frame(exp: int, scale_floor: float) -> float:
    """Scale ``scale_floor`` into the ``2**(-exp)`` dyadically normalized window frame (CX-W2-07).

    For small physical scales (``exp < 0``, i.e. ``max(|win|) < 0.5``), keeps ``scale_floor`` in
    the normalized frame so the effective floor ``scale_floor * 2**exp`` preserves exact positive
    scale homogeneity down to binary64 subnormals (e.g. ``1e-12 * [1,-1,2,-2,1.5,-1.5,50]``).
    For ``O(1)+`` scales (``exp >= 0``), preserves explicit absolute ``scale_floor`` on
    affine-shifted inputs while staying above FP64 rounding dust (``2**-50`` in unit frame).
    """
    if exp < 0:
        return scale_floor
    return min(
        scale_floor, max(_ldexp_scalar_safe_fp64(scale_floor, -exp), _HAMPEL_UNIT_DUST_FLOOR)
    )


def _fast_sorted_median_list(s: list[float]) -> float:
    n = len(s)
    mid = n >> 1
    if n & 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _robust_scale_1d_scaled_fp64(
    vals: np.ndarray, *, scale_floor: float
) -> tuple[float, float, int]:
    """Return ``(med_s, sigma_s, exp)`` with exact 0-ULP dyadic ``frexp``/``ldexp`` prescaling.

    Caller recovers unscaled values via ``_ldexp_scalar_safe_fp64(med_s, exp)`` and
    ``_ldexp_scalar_safe_fp64(sigma_s, exp)``, and computes ``z`` inside the normalized frame to
    avoid overflow/underflow near ``DBL_MAX`` or binary64 subnormals.
    """
    n = int(vals.size)
    if n <= _HAMPEL_SMALL_SORT_THRESHOLD:
        raw_list = vals.tolist()
        max_abs = max((abs(v) for v in raw_list), default=0.0)
        if max_abs == 0.0:
            return 0.0, scale_floor, 0
        _, exp = math.frexp(max_abs)
        if abs(exp) <= 512:
            inv_pow = math.ldexp(1.0, -exp)
            scaled_list = [v * inv_pow for v in raw_list]
        else:
            scaled_list = [_ldexp_scalar_safe_fp64(v, -exp) for v in raw_list]
        scaled_list.sort()
        med_s = _fast_sorted_median_list(scaled_list)
        devs = [abs(v - med_s) for v in scaled_list]
        devs.sort()
        mad_sigma_s = _fast_sorted_median_list(devs) * MAD_TO_SIGMA
        floor_s = _dyadic_scale_floor_in_unit_frame(exp, scale_floor)
        if mad_sigma_s > floor_s:
            return med_s, mad_sigma_s, exp
        vals_s = np.asarray(scaled_list, dtype=np.float64)
    else:
        max_abs = float(np.max(np.abs(vals)))
        if max_abs == 0.0:
            return 0.0, scale_floor, 0
        _, exp = math.frexp(max_abs)
        vals_s = _rescale_power_of_two_fp64(vals, -exp)
        med_s = float(np.median(vals_s))
        mad_sigma_s = float(np.median(np.abs(vals_s - med_s))) * MAD_TO_SIGMA
        floor_s = _dyadic_scale_floor_in_unit_frame(exp, scale_floor)
        if mad_sigma_s > floor_s:
            return med_s, mad_sigma_s, exp

    q25_s, q75_s = np.quantile(vals_s, [0.25, 0.75])
    iqr_sigma_s = float(q75_s - q25_s) / IQR_TO_SIGMA
    if iqr_sigma_s > floor_s:
        return med_s, iqr_sigma_s, exp

    centered = vals_s - med_s
    c_max = float(np.max(np.abs(centered)))
    if c_max > 0.0:
        _, c_exp = math.frexp(c_max)
        c_norm = _rescale_power_of_two_fp64(centered, -c_exp)
        _, _, var_n = _neumaier_mean_var_1d_fp64(c_norm, ddof=1)
        sd_s = (
            _ldexp_scalar_safe_fp64(math.sqrt(var_n), c_exp)
            if (math.isfinite(var_n) and var_n > 0.0)
            else 0.0
        )
        if sd_s > floor_s:
            return med_s, sd_s, exp
    return med_s, floor_s, exp


def _robust_scale_1d_fp64(vals: np.ndarray, *, scale_floor: float) -> tuple[float, float]:
    """Return ``(median, robust_sigma)`` with dyadic ``frexp``/``ldexp`` MAD->IQR->std->floor."""
    med_s, sig_s, exp = _robust_scale_1d_scaled_fp64(vals, scale_floor=scale_floor)
    med = _ldexp_scalar_safe_fp64(med_s, exp)
    sig = max(_ldexp_scalar_safe_fp64(sig_s, exp), _SMALLEST_SUBNORMAL_F64)
    return med, sig


def _rolling_med_mad_all_finite_1d(src: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact bit-identical FP64 rolling median & MAD-sigma on an all-finite 1D array.

    Requires ``src.ndim == 1``, ``src.size >= window >= 2``, all elements finite, and
    ``max(|src|) <= 1e150`` so neither ``0.5*(a+b)`` nor ``|x - med| * MAD_TO_SIGMA`` overflows.
    Uses ``scipy.ndimage`` 1D C rank/median filter + L2-chunked in-place ``np.partition``.
    """
    n_win = int(src.size) - int(window) + 1
    mid = int(window) >> 1
    if window & 1:
        med = ndimage.median_filter(src, size=window, mode="nearest")[mid : src.size - mid]
        kth: int | tuple[int, int] = mid
    else:
        lo_r = ndimage.rank_filter(src, rank=mid - 1, size=window, mode="nearest")[
            mid : src.size - mid + 1
        ]
        hi_r = ndimage.rank_filter(src, rank=mid, size=window, mode="nearest")[
            mid : src.size - mid + 1
        ]
        med = 0.5 * (lo_r + hi_r)
        kth = (mid - 1, mid)

    vw = sliding_window_view(src, window)
    if n_win * window <= _HAMPEL_CHUNK_ELEMS:
        buf = np.subtract(vw, med[:, None])
        np.abs(buf, out=buf)
        buf.partition(kth, axis=1)
        if window & 1:
            mad_sig = buf[:, mid] * MAD_TO_SIGMA
        else:
            mad_sig = (0.5 * (buf[:, mid - 1] + buf[:, mid])) * MAD_TO_SIGMA
        return med, mad_sig

    chunk_n = max(1, _HAMPEL_CHUNK_ELEMS // window)
    mad_sig = np.empty(n_win, dtype=np.float64)
    buf = np.empty((min(chunk_n, n_win), window), dtype=np.float64)
    for start in range(0, n_win, chunk_n):
        stop = min(start + chunk_n, n_win)
        k = stop - start
        b = buf[:k]
        np.subtract(vw[start:stop], med[start:stop, None], out=b)
        np.abs(b, out=b)
        b.partition(kth, axis=1)
        if window & 1:
            np.multiply(b[:, mid], MAD_TO_SIGMA, out=mad_sig[start:stop])
        else:
            np.add(b[:, mid - 1], b[:, mid], out=mad_sig[start:stop])
            mad_sig[start:stop] *= 0.5 * MAD_TO_SIGMA
    return med, mad_sig


def _apply_hampel_scalar_point(
    t: int,
    xt: float,
    fin: np.ndarray,
    *,
    n_sigma: float,
    quarantine_mode: str,
    soft_slack: float,
    scale_floor: float,
    filtered: np.ndarray,
    roll_med: np.ndarray,
    roll_scale: np.ndarray,
    robust_z: np.ndarray,
    outlier_mask: np.ndarray,
) -> None:
    med_s, sig_s, exp = _robust_scale_1d_scaled_fp64(fin, scale_floor=scale_floor)
    med = _ldexp_scalar_safe_fp64(med_s, exp)
    sig = max(_ldexp_scalar_safe_fp64(sig_s, exp), _SMALLEST_SUBNORMAL_F64)
    roll_med[t] = med
    roll_scale[t] = sig
    xt_s = _ldexp_scalar_safe_fp64(xt, -exp)
    if math.isfinite(xt_s):
        try:
            z_val = (xt_s - med_s) / sig_s
        except OverflowError:
            z_val = math.copysign(math.inf, xt_s - med_s)
    else:
        z_val = math.copysign(math.inf, xt - med)
    robust_z[t] = z_val
    az = abs(z_val)
    if az > n_sigma:
        outlier_mask[t] = True
        if quarantine_mode == "median":
            filtered[t] = med
        elif quarantine_mode == "nan":
            filtered[t] = float("nan")
        else:
            sign = 1.0 if z_val > 0.0 else -1.0
            excess = az - n_sigma
            capped_z = n_sigma + soft_slack * math.tanh(excess / soft_slack)
            filtered[t] = _ldexp_scalar_safe_fp64(med_s + sign * capped_z * sig_s, exp)


def _validate_int64_array_strict(values: np.ndarray, name: str) -> np.ndarray:
    """Validate strict signed int64-representable integers (rejects bool/float/unsigned/NaT)."""
    if isinstance(values, np.ma.MaskedArray):
        raise TypeError(
            f"{name} cannot be a numpy MaskedArray (silent mask stripping is forbidden)"
        )
    if isinstance(values, np.ndarray) and values.dtype == np.uint64 and values.size > 0:
        max_i64 = np.uint64(np.iinfo(np.int64).max)
        if bool(np.any(values > max_i64)):
            raise ValueError(
                f"{name} contains uint64 values exceeding signed int64 max ({int(max_i64)}); "
                "silent two's-complement wraparound is forbidden"
            )
    return _as_strict_signed_int64_np(values, name)


def _validate_active_asset_ids_strict(asset_ids: np.ndarray) -> np.ndarray:
    """Validate strict non-negative active asset IDs (rejects PADDING_ASSET_UID == -1 & < 0)."""
    a_arr = _validate_int64_array_strict(asset_ids, "asset_ids")
    if bool(np.any(a_arr < 0)):
        neg_vals = sorted({int(v) for v in a_arr[a_arr < 0][:5]})
        raise ValueError(
            f"asset_ids contains reserved/negative sentinel(s) {neg_vals} "
            f"(contract PADDING_ASSET_UID={PADDING_ASSET_UID} is reserved for SoA padding and "
            "MUST NEVER enter active causal Hampel/FFD/RMT tracks; supply non-negative IDs >= 0)"
        )
    return a_arr


def _hampel_filter_1d_track_fp64(
    track: np.ndarray,
    *,
    window: int,
    n_sigma: float,
    req: int,
    exclude_current: bool,
    quarantine_mode: str,
    soft_slack: float,
    scale_floor: float,
    recursive_clean: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run strictly one-sided causal Hampel/MAD filter on a single contiguous 1D asset track."""
    trk = np.ascontiguousarray(track, dtype=np.float64)
    t_len = int(trk.size)
    filtered = trk.copy()
    roll_med = np.full(t_len, np.nan, dtype=np.float64)
    roll_scale = np.full(t_len, np.nan, dtype=np.float64)
    robust_z = np.full(t_len, np.nan, dtype=np.float64)
    outlier_mask = np.zeros(t_len, dtype=bool)
    w_i = int(window)
    off = 1 if exclude_current else 0

    if recursive_clean or t_len < w_i + off:
        source = filtered if recursive_clean else trk
        for t in range(t_len):
            stop = t if exclude_current else (t + 1)
            lo = max(0, stop - w_i)
            if stop - lo < req:
                continue
            xt = float(trk[t])
            if not math.isfinite(xt):
                continue
            hist = source[lo:stop]
            fin = hist[np.isfinite(hist)]
            if int(fin.size) < req:
                continue
            _apply_hampel_scalar_point(
                t,
                xt,
                fin,
                n_sigma=n_sigma,
                quarantine_mode=quarantine_mode,
                soft_slack=soft_slack,
                scale_floor=scale_floor,
                filtered=filtered,
                roll_med=roll_med,
                roll_scale=roll_scale,
                robust_z=robust_z,
                outlier_mask=outlier_mask,
            )
        return filtered, roll_med, roll_scale, robust_z, outlier_mask

    # 1. Warmup prefix (window size < w_i): strictly one-sided exact scalar path.
    start_full = w_i if exclude_current else (w_i - 1)
    first_t = req if exclude_current else (req - 1)
    for t in range(first_t, min(start_full, t_len)):
        stop = t if exclude_current else (t + 1)
        xt = float(trk[t])
        if not math.isfinite(xt):
            continue
        hist = trk[:stop]
        fin = hist[np.isfinite(hist)]
        if int(fin.size) < req:
            continue
        _apply_hampel_scalar_point(
            t,
            xt,
            fin,
            n_sigma=n_sigma,
            quarantine_mode=quarantine_mode,
            soft_slack=soft_slack,
            scale_floor=scale_floor,
            filtered=filtered,
            roll_med=roll_med,
            roll_scale=roll_scale,
            robust_z=robust_z,
            outlier_mask=outlier_mask,
        )

    # 2. Full-window interior [start_full, t_len): fast vectorized 0-ULP median/MAD on
    #    contiguous all-finite runs with dyadic track prescaling & exact per-row fallback
    #    for zero-MAD / tiny-scale / NaN-touching windows.
    src_full = trk[:-1] if exclude_current else trk
    src_fin = np.isfinite(src_full)

    def _process_finite_run(r_lo: int, r_hi: int) -> None:
        seg = src_full[r_lo:r_hi]
        n_win = (r_hi - r_lo) - w_i + 1
        t_start = r_lo + w_i - 1 + off
        t_end = t_start + n_win
        if t_end > t_len:
            n_win = t_len - t_start
            t_end = t_len
            if n_win <= 0:
                return
            seg = src_full[r_lo : r_lo + n_win + w_i - 1]

        seg_max = float(np.max(np.abs(seg)))
        if seg_max == 0.0:
            t_vals = trk[t_start:t_end]
            t_ok = np.isfinite(t_vals)
            roll_med[t_start:t_end] = np.where(t_ok, 0.0, np.nan)
            roll_scale[t_start:t_end] = np.where(t_ok, scale_floor, np.nan)
            with np.errstate(over="ignore", invalid="ignore"):
                zv = np.where(t_ok, t_vals / scale_floor, np.nan)
            robust_z[t_start:t_end] = zv
            out_local = np.flatnonzero(t_ok & (np.abs(zv) > n_sigma))
            for k in out_local.tolist():
                tk = t_start + k
                outlier_mask[tk] = True
                if quarantine_mode == "median":
                    filtered[tk] = 0.0
                elif quarantine_mode == "nan":
                    filtered[tk] = float("nan")
                else:
                    zk = float(zv[k])
                    sign = 1.0 if zk > 0.0 else -1.0
                    cz = n_sigma + soft_slack * math.tanh((abs(zk) - n_sigma) / soft_slack)
                    filtered[tk] = sign * cz * scale_floor
            return

        # Dyadically prescale the entire run when outside the safe normal FP64 envelope so even
        # 1e-12 or 1e+250 matrices execute on the full vectorized fast path with 0 ULP error.
        if seg_max < 0.5 or seg_max > 1e150:
            _, run_exp = math.frexp(seg_max)
            seg_work = _rescale_power_of_two_fp64(seg, -run_exp)
            safe_thresh = max(
                _dyadic_scale_floor_in_unit_frame(run_exp, scale_floor),
                scale_floor if run_exp < 0 else _HAMPEL_UNIT_DUST_FLOOR,
                1e-150,
            )
            prescaled = True
        else:
            run_exp = 0
            seg_work = seg
            safe_thresh = max(scale_floor, seg_max * (_HAMPEL_UNIT_DUST_FLOOR * 2.0), 1e-150)
            prescaled = False

        med_w, sig_w = _rolling_med_mad_all_finite_1d(seg_work, w_i)
        need_fb = sig_w <= safe_thresh
        t_vals = trk[t_start:t_end]
        t_ok = np.isfinite(t_vals) if exclude_current else np.ones(n_win, dtype=bool)
        fast_ok = t_ok & (~need_fb)

        if prescaled:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                med_u = _rescale_power_of_two_fp64(med_w, run_exp)
                sig_u = np.maximum(
                    _rescale_power_of_two_fp64(sig_w, run_exp), _SMALLEST_SUBNORMAL_F64
                )
                t_work = _rescale_power_of_two_fp64(t_vals, -run_exp)
        else:
            med_u = med_w
            sig_u = sig_w
            t_work = t_vals

        if bool(np.all(fast_ok)):
            roll_med[t_start:t_end] = med_u
            roll_scale[t_start:t_end] = sig_u
            with np.errstate(over="ignore", invalid="ignore"):
                zv = (t_work - med_w) / sig_w
            robust_z[t_start:t_end] = zv
            out_local = np.flatnonzero(np.abs(zv) > n_sigma)
            if out_local.size > 0:
                outlier_mask[t_start + out_local] = True
                if quarantine_mode == "median":
                    filtered[t_start + out_local] = med_u[out_local]
                elif quarantine_mode == "nan":
                    filtered[t_start + out_local] = float("nan")
                else:
                    for k in out_local.tolist():
                        zk = float(zv[k])
                        sign = 1.0 if zk > 0.0 else -1.0
                        cz = n_sigma + soft_slack * math.tanh((abs(zk) - n_sigma) / soft_slack)
                        val_w = float(med_w[k]) + sign * cz * float(sig_w[k])
                        filtered[t_start + k] = (
                            _ldexp_scalar_safe_fp64(val_w, run_exp) if prescaled else val_w
                        )
            return

        if bool(np.any(fast_ok)):
            fi = np.flatnonzero(fast_ok)
            tf = t_start + fi
            roll_med[tf] = med_u[fi]
            roll_scale[tf] = sig_u[fi]
            with np.errstate(over="ignore", invalid="ignore"):
                zv_f = (t_work[fi] - med_w[fi]) / sig_w[fi]
            robust_z[tf] = zv_f
            out_sub = np.flatnonzero(np.abs(zv_f) > n_sigma)
            if out_sub.size > 0:
                oi = fi[out_sub]
                to = t_start + oi
                outlier_mask[to] = True
                if quarantine_mode == "median":
                    filtered[to] = med_u[oi]
                elif quarantine_mode == "nan":
                    filtered[to] = float("nan")
                else:
                    for idx_s, k in zip(out_sub.tolist(), oi.tolist(), strict=True):
                        zk = float(zv_f[idx_s])
                        sign = 1.0 if zk > 0.0 else -1.0
                        cz = n_sigma + soft_slack * math.tanh((abs(zk) - n_sigma) / soft_slack)
                        val_w = float(med_w[k]) + sign * cz * float(sig_w[k])
                        filtered[t_start + k] = (
                            _ldexp_scalar_safe_fp64(val_w, run_exp) if prescaled else val_w
                        )

        fb_idx = np.flatnonzero(t_ok & need_fb)
        for k in fb_idx.tolist():
            tk = t_start + k
            lo_k = r_lo + k
            _apply_hampel_scalar_point(
                tk,
                float(trk[tk]),
                src_full[lo_k : lo_k + w_i],
                n_sigma=n_sigma,
                quarantine_mode=quarantine_mode,
                soft_slack=soft_slack,
                scale_floor=scale_floor,
                filtered=filtered,
                roll_med=roll_med,
                roll_scale=roll_scale,
                robust_z=robust_z,
                outlier_mask=outlier_mask,
            )

    if bool(np.all(src_fin)):
        _process_finite_run(0, int(src_full.size))
        return filtered, roll_med, roll_scale, robust_z, outlier_mask

    # Partial non-finite track: vectorize every contiguous all-finite run >= w_i and
    # evaluate only NaN/Inf-touching windows via exact scalar helper (never pass NaN to ndimage).
    bad_pos = np.flatnonzero(~src_fin)
    bounds = np.concatenate(([-1], bad_pos, [int(src_full.size)]))
    handled = np.zeros(t_len, dtype=bool)
    for b_i in range(int(bounds.size) - 1):
        r_lo = int(bounds[b_i]) + 1
        r_hi = int(bounds[b_i + 1])
        if r_hi - r_lo >= w_i:
            _process_finite_run(r_lo, r_hi)
            ts = r_lo + w_i - 1 + off
            te = min(t_len, r_hi + off)
            handled[ts:te] = True

    rem_idx = np.flatnonzero(~handled[start_full:]) + start_full
    for t in rem_idx.tolist():
        xt = float(trk[t])
        if not math.isfinite(xt):
            continue
        stop = t if exclude_current else (t + 1)
        hist = trk[stop - w_i : stop]
        fin = hist[np.isfinite(hist)]
        if int(fin.size) < req:
            continue
        _apply_hampel_scalar_point(
            t,
            xt,
            fin,
            n_sigma=n_sigma,
            quarantine_mode=quarantine_mode,
            soft_slack=soft_slack,
            scale_floor=scale_floor,
            filtered=filtered,
            roll_med=roll_med,
            roll_scale=roll_scale,
            robust_z=robust_z,
            outlier_mask=outlier_mask,
        )
    return filtered, roll_med, roll_scale, robust_z, outlier_mask


def causal_hampel_mad_filter_fp64(
    series: np.ndarray,
    *,
    window: int = 21,
    n_sigma: float = 5.0,
    min_obs: int = 5,
    exclude_current: bool = True,
    quarantine_mode: str = "soft_clip",
    soft_slack: float = 1.0,
    scale_floor: float = 1e-8,
    recursive_clean: bool = False,
    timestamps_ns: np.ndarray | None = None,
    session_ids: np.ndarray | None = None,
    asset_ids: np.ndarray | None = None,
) -> CausalHampelResult:
    """Strictly one-sided causal rolling median/MAD bad-tick filter & soft quarantine.

    NEVER uses centered/two-sided windows! At time ``t``, reference median and MAD scale are
    computed ONLY from trailing observations ``[max(0, t - window), t)`` (when
    ``exclude_current=True``, default) or ``[max(0, t - window + 1), t]`` (when ``False``).
    Mutating any observation at ``t' > t`` produces literal ``0.000e+00`` change at ``<= t``.
    When ``timestamps_ns`` or ``session_ids`` are provided, fails closed on any non-chronological
    ordering along axis 0 (and rejects ``INT64_MIN`` / ``NaT`` sentinels).
    When ``asset_ids`` are provided (1D ``[T]`` or 2D ``[T, N]``), Hampel rolling history strictly
    resets whenever an asset identity changes so a replacement asset NEVER inherits prior history.
    """
    arr = _as_strict_float64_np(series, "series")
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D [T] or 2D [T, N] array, got shape {arr.shape}")
    int64_min = int(np.iinfo(np.int64).min)
    ts_chk: np.ndarray | None = None
    if timestamps_ns is not None:
        ts_chk = _validate_int64_array_strict(timestamps_ns, "timestamps_ns")
        if ts_chk.shape != (arr.shape[0],):
            raise ValueError(f"timestamps_ns shape {ts_chk.shape} != ({arr.shape[0]},)")
        if bool(np.any((ts_chk == int64_min) | (ts_chk == PADDING_TS_NS))):
            raise ValueError("timestamps_ns contains invalid INT64_MIN / NaT sentinel")
        if ts_chk.size >= 2 and not bool(np.all(ts_chk[1:] >= ts_chk[:-1])):
            raise ValueError(
                "timestamps_ns must be chronologically non-decreasing along axis 0 "
                "for causal Hampel filtering"
            )
    sess_chk: np.ndarray | None = None
    if session_ids is not None:
        sess_chk = _validate_int64_array_strict(session_ids, "session_ids")
        if sess_chk.shape != (arr.shape[0],):
            raise ValueError(f"session_ids shape {sess_chk.shape} != ({arr.shape[0]},)")
        if sess_chk.size >= 2 and not bool(np.all(sess_chk[1:] >= sess_chk[:-1])):
            raise ValueError(
                "session_ids must be chronologically non-decreasing along axis 0 "
                "for causal Hampel filtering"
            )
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if n_sigma <= 0.0 or not math.isfinite(n_sigma):
        raise ValueError(f"n_sigma must be positive finite, got {n_sigma}")
    if quarantine_mode not in {"soft_clip", "median", "nan"}:
        raise ValueError(
            f"Unsupported quarantine_mode={quarantine_mode!r}; "
            "expected 'soft_clip', 'median', or 'nan'"
        )
    if soft_slack <= 0.0 or not math.isfinite(soft_slack):
        raise ValueError(f"soft_slack must be positive finite, got {soft_slack}")
    if scale_floor <= 0.0 or not math.isfinite(scale_floor):
        raise ValueError(f"scale_floor must be positive finite, got {scale_floor}")

    squeeze = arr.ndim == 1
    x2d = arr[:, None] if squeeze else arr
    t_len, n_cols = x2d.shape
    req = max(2, min(int(min_obs), int(window)))

    filtered = x2d.copy()
    roll_med = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    roll_scale = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    robust_z = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    outlier_mask = np.zeros((t_len, n_cols), dtype=bool)

    if asset_ids is None:
        for c in range(n_cols):
            f_c, m_c, s_c, z_c, o_c = _hampel_filter_1d_track_fp64(
                x2d[:, c],
                window=window,
                n_sigma=n_sigma,
                req=req,
                exclude_current=exclude_current,
                quarantine_mode=quarantine_mode,
                soft_slack=soft_slack,
                scale_floor=scale_floor,
                recursive_clean=recursive_clean,
            )
            filtered[:, c] = f_c
            roll_med[:, c] = m_c
            roll_scale[:, c] = s_c
            robust_z[:, c] = z_c
            outlier_mask[:, c] = o_c
    else:
        a_arr = _validate_active_asset_ids_strict(asset_ids)
        if a_arr.ndim == 1:
            if a_arr.shape != (t_len,):
                raise ValueError(f"1D asset_ids shape {a_arr.shape} != ({t_len},)")
            # Reset Hampel history strictly per unique asset identity (and enforce per-asset clock)
            for aid in np.unique(a_arr):
                idx = np.flatnonzero(a_arr == aid)
                if sess_chk is not None and idx.size >= 2:
                    if not bool(np.all(sess_chk[idx][1:] > sess_chk[idx][:-1])):
                        raise ValueError(
                            f"Asset {int(aid)} has non-increasing or duplicate session_ids"
                        )
                elif ts_chk is not None and idx.size >= 2:
                    if not bool(np.all(ts_chk[idx][1:] > ts_chk[idx][:-1])):
                        raise ValueError(
                            f"Asset {int(aid)} has non-increasing or duplicate timestamps_ns"
                        )
                for c in range(n_cols):
                    f_c, m_c, s_c, z_c, o_c = _hampel_filter_1d_track_fp64(
                        x2d[idx, c],
                        window=window,
                        n_sigma=n_sigma,
                        req=req,
                        exclude_current=exclude_current,
                        quarantine_mode=quarantine_mode,
                        soft_slack=soft_slack,
                        scale_floor=scale_floor,
                        recursive_clean=recursive_clean,
                    )
                    filtered[idx, c] = f_c
                    roll_med[idx, c] = m_c
                    roll_scale[idx, c] = s_c
                    robust_z[idx, c] = z_c
                    outlier_mask[idx, c] = o_c
        elif a_arr.ndim == 2:
            if squeeze or a_arr.shape != (t_len, n_cols):
                raise ValueError(f"2D asset_ids shape {a_arr.shape} != ({t_len}, {n_cols})")
            # Partition each column into contiguous asset-identity runs so replacement assets start
            # with an empty Hampel history (0.000e+00 inheritance from previous slot occupant!)
            for c in range(n_cols):
                col_aids = a_arr[:, c]
                if t_len == 0:
                    continue
                change_pts = np.flatnonzero(col_aids[1:] != col_aids[:-1]) + 1
                bounds = np.concatenate(([0], change_pts, [t_len]))
                for b_idx in range(bounds.size - 1):
                    seg_start = int(bounds[b_idx])
                    seg_end = int(bounds[b_idx + 1])
                    f_c, m_c, s_c, z_c, o_c = _hampel_filter_1d_track_fp64(
                        x2d[seg_start:seg_end, c],
                        window=window,
                        n_sigma=n_sigma,
                        req=req,
                        exclude_current=exclude_current,
                        quarantine_mode=quarantine_mode,
                        soft_slack=soft_slack,
                        scale_floor=scale_floor,
                        recursive_clean=recursive_clean,
                    )
                    filtered[seg_start:seg_end, c] = f_c
                    roll_med[seg_start:seg_end, c] = m_c
                    roll_scale[seg_start:seg_end, c] = s_c
                    robust_z[seg_start:seg_end, c] = z_c
                    outlier_mask[seg_start:seg_end, c] = o_c
        else:
            raise ValueError(f"Unsupported asset_ids shape {a_arr.shape}")

    n_fin = int(np.sum(np.isfinite(x2d)))
    out_rate = float(np.sum(outlier_mask)) / float(max(n_fin, 1))

    if squeeze:
        return CausalHampelResult(
            filtered=filtered[:, 0],
            rolling_median=roll_med[:, 0],
            rolling_scale=roll_scale[:, 0],
            robust_z=robust_z[:, 0],
            outlier_mask=outlier_mask[:, 0],
            outlier_rate=out_rate,
            quarantine_mode=quarantine_mode,
        )
    return CausalHampelResult(
        filtered=filtered,
        rolling_median=roll_med,
        rolling_scale=roll_scale,
        robust_z=robust_z,
        outlier_mask=outlier_mask,
        outlier_rate=out_rate,
        quarantine_mode=quarantine_mode,
    )


def centered_hampel_positive_control_leaky_fp64(
    series: np.ndarray,
    *,
    half_window: int = 10,
    n_sigma: float = 5.0,
    scale_floor: float = 1e-8,
) -> np.ndarray:
    """Two-sided centered Hampel reference STRICTLY for positive-control leak testing.

    Uses future observations ``[t - half_window, t + half_window]`` so causal mutation tests can
    verify that the leak detector genuinely flags two-sided centered filters as FAIL.
    MUST NEVER be used in production pipelines.
    """
    arr = _as_strict_float64_np(series, "series").ravel()
    t_len = int(arr.size)
    out = arr.copy()
    for t in range(t_len):
        if not math.isfinite(arr[t]):
            continue
        lo = max(0, t - int(half_window))
        hi = min(t_len, t + int(half_window) + 1)
        win = arr[lo:hi]
        fin = win[np.isfinite(win)]
        if int(fin.size) < 3:
            continue
        med, sig = _robust_scale_1d_fp64(fin, scale_floor=scale_floor)
        if abs(arr[t] - med) > n_sigma * sig:
            out[t] = med
    return out


def detect_stale_quotes_and_flatlines_causal_fp64(
    prices: np.ndarray,
    *,
    volume: np.ndarray | None = None,
    min_stale_run: int = 3,
    abs_tol: float = 1e-12,
    rel_tol: float = 1e-12,
) -> StaleQuoteResult:
    """Strictly causal stale-quote & flatline run-length detector in FP64.

    Marks bar ``t`` as stale whenever price has remained unchanged (within ``abs_tol + rel_tol *
    |p_{t-1}|``) for at least ``min_stale_run`` consecutive steps (or unchanged with zero volume).
    """
    arr = _as_strict_float64_np(prices, "prices")
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D [T] or 2D [T, N], got shape {arr.shape}")
    if min_stale_run < 1:
        raise ValueError(f"min_stale_run must be >= 1, got {min_stale_run}")

    squeeze = arr.ndim == 1
    p2d = arr[:, None] if squeeze else arr
    t_len, n_cols = p2d.shape
    v2d: np.ndarray | None = None
    if volume is not None:
        v_raw = _as_strict_float64_np(volume, "volume")
        v2d = v_raw[:, None] if squeeze else v_raw
        if v2d.shape != p2d.shape:
            raise ValueError(f"volume shape {v2d.shape} != prices shape {p2d.shape}")

    run_len = np.zeros((t_len, n_cols), dtype=np.int64)
    for t in range(1, t_len):
        prev_p = p2d[t - 1]
        cur_p = p2d[t]
        both_fin = np.isfinite(prev_p) & np.isfinite(cur_p)
        same_px = both_fin & (np.abs(cur_p - prev_p) <= (abs_tol + rel_tol * np.abs(prev_p)))
        if v2d is not None:
            zero_vol = np.isfinite(v2d[t]) & (v2d[t] <= 0.0)
            same_px = same_px | (both_fin & zero_vol & (np.abs(cur_p - prev_p) <= 1e-9))
        run_len[t] = np.where(same_px, run_len[t - 1] + 1, 0)

    is_stale = run_len >= int(min_stale_run)
    max_run = int(np.max(run_len)) if run_len.size > 0 else 0
    stale_frac = float(np.mean(is_stale)) if is_stale.size > 0 else 0.0

    if squeeze:
        return StaleQuoteResult(
            flatline_run_length=run_len[:, 0],
            is_stale=is_stale[:, 0],
            max_run_length=max_run,
            stale_fraction=stale_frac,
        )
    return StaleQuoteResult(
        flatline_run_length=run_len,
        is_stale=is_stale,
        max_run_length=max_run,
        stale_fraction=stale_frac,
    )


def estimate_roll_bid_ask_bounce_causal_fp64(
    prices_or_returns: np.ndarray,
    *,
    is_returns: bool = False,
    window: int = 42,
    min_obs: int = 10,
    exclude_current: bool = False,
) -> RollBounceNoiseResult:
    """Strictly causal Roll (1984) bid-ask bounce noise & effective spread estimator in FP64.

    Under Roll's microstructure model ``Cov(r_t, r_{t-1}) = -c^2 = -s^2 / 4``, estimates:
    - ``effective_spread = 2 * sqrt(max(0, -gamma_1))``
    - ``bounce_half_spread = sqrt(max(0, -gamma_1))``
    - ``noise_variance_share = min(1, 2 * max(0, -gamma_1) / gamma_0)``
    """
    arr = _as_strict_float64_np(prices_or_returns, "prices_or_returns")
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D [T] or 2D [T, N], got shape {arr.shape}")
    if window < 4:
        raise ValueError(f"window must be >= 4, got {window}")

    squeeze = arr.ndim == 1
    x2d = arr[:, None] if squeeze else arr
    t_len, n_cols = x2d.shape

    if is_returns:
        rets = x2d.copy()
    else:
        rets = np.full((t_len, n_cols), np.nan, dtype=np.float64)
        if t_len >= 2:
            ok = np.isfinite(x2d[:-1]) & np.isfinite(x2d[1:]) & (x2d[:-1] > 0.0) & (x2d[1:] > 0.0)
            safe_ratio = np.where(ok, x2d[1:] / np.where(ok, x2d[:-1], 1.0), 1.0)
            rets[1:] = np.where(ok, np.log(safe_ratio), np.nan)

    eff_spread = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    half_spread = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    lag1_cov = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    noise_share = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    bounce_reg = np.zeros((t_len, n_cols), dtype=bool)
    req = max(4, int(min_obs))

    for t in range(t_len):
        stop = t if exclude_current else (t + 1)
        lo = max(0, stop - int(window))
        if stop - lo < req + 1:
            continue
        for c in range(n_cols):
            seg = rets[lo:stop, c]
            r_cur = seg[1:]
            r_prev = seg[:-1]
            ok = np.isfinite(r_cur) & np.isfinite(r_prev)
            m = int(np.sum(ok))
            if m < req:
                continue
            rc = r_cur[ok]
            rp = r_prev[ok]
            mu_c = float(neumaier_sum_fp64(rc)) / float(m)
            mu_p = float(neumaier_sum_fp64(rp)) / float(m)
            dc = rc - mu_c
            dp = rp - mu_p
            g1 = float(neumaier_sum_fp64(dc * dp)) / float(m - 1)
            g0 = float(neumaier_sum_fp64(dc * dc)) / float(m - 1)
            lag1_cov[t, c] = g1
            if g1 < 0.0:
                c_hat = math.sqrt(-g1)
                eff_spread[t, c] = 2.0 * c_hat
                half_spread[t, c] = c_hat
                bounce_reg[t, c] = True
                noise_share[t, c] = min(1.0, (2.0 * (-g1)) / max(g0, 1e-18))
            else:
                eff_spread[t, c] = 0.0
                half_spread[t, c] = 0.0
                bounce_reg[t, c] = False
                noise_share[t, c] = 0.0

    if squeeze:
        return RollBounceNoiseResult(
            effective_spread=eff_spread[:, 0],
            bounce_half_spread=half_spread[:, 0],
            lag1_autocov=lag1_cov[:, 0],
            noise_variance_share=noise_share[:, 0],
            is_bounce_regime=bounce_reg[:, 0],
        )
    return RollBounceNoiseResult(
        effective_spread=eff_spread,
        bounce_half_spread=half_spread,
        lag1_autocov=lag1_cov,
        noise_variance_share=noise_share,
        is_bounce_regime=bounce_reg,
    )


# ---------------------------------------------------------------------------
# 4. FeaturePurityGateV15 (Purged-Train-Only Anti-Noise & Leakage Gate)
# ---------------------------------------------------------------------------


def newey_west_hac_mean_test_fp64(
    series: np.ndarray,
    *,
    maxlags: int | None = None,
) -> tuple[float, float, float, float, float]:
    """Clean-room FP64 Newey-West HAC test for H0: E[series] == 0 (ZERO ``statsmodels``!).

    Returns ``(mean, std, hac_se, hac_t_stat, hac_p_value)``.
    """
    raw = _as_strict_float64_np(series, "series").ravel()
    x = raw[np.isfinite(raw)]
    m = int(x.size)
    if m < 3:
        return float("nan"), float("nan"), float("nan"), float("nan"), 1.0

    mean_x = float(neumaier_sum_fp64(x)) / float(m)
    u = x - mean_x
    gamma0 = float(neumaier_sum_fp64(u * u)) / float(m)
    std_x = math.sqrt(max(gamma0 * float(m) / float(m - 1), 0.0))

    if maxlags is None:
        bw = max(1, min(5, int(math.floor(4.0 * ((float(m) / 100.0) ** (2.0 / 9.0))))))
    else:
        bw = max(0, int(maxlags))
    bw = min(bw, m - 2)

    omega = gamma0
    for lag in range(1, bw + 1):
        w_b = 1.0 - float(lag) / float(bw + 1)
        gamma_l = float(neumaier_sum_fp64(u[lag:] * u[:-lag])) / float(m)
        omega += 2.0 * w_b * gamma_l

    omega = max(omega, 0.0)
    # Finite-sample degrees-of-freedom adjustment m / (m - 1)
    hac_var_mean = omega / float(m - 1)
    if hac_var_mean <= 1e-30:
        if abs(mean_x) <= 1e-15:
            return mean_x, std_x, 0.0, 0.0, 1.0
        t_stat = math.copysign(1e6, mean_x)
        return mean_x, std_x, 0.0, t_stat, 0.0

    hac_se = math.sqrt(hac_var_mean)
    t_stat = mean_x / hac_se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=m - 1))
    return mean_x, std_x, hac_se, t_stat, p_val


def _benjamini_hochberg_fdr(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg adjusted q-values preserving input order."""
    p = _as_strict_float64_np(p_values, "p_values").ravel()
    m = int(p.size)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    p_clean = np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), 1.0)
    order = np.argsort(p_clean)
    ranked = p_clean[order]
    q_ranked = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * float(m) / float(i + 1)
        running_min = min(running_min, val)
        q_ranked[i] = min(1.0, running_min)
    q_out = np.empty(m, dtype=np.float64)
    q_out[order] = q_ranked
    return q_out


@dataclass(frozen=True)
class FeaturePurityGateConfig:
    """Configuration for ``FeaturePurityGateV15`` (non-destructive default ``mode='tag_only'``)."""

    dataset_era: str = "dataset_2000"
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    mode: str = "tag_only"
    drop_redundant_in_quarantine: bool = True
    quarantine_corrupt_in_place_on_tag_only: bool = False
    max_horizon_sessions: int = 5
    purge_gap_sessions: int = 5
    embargo_sessions: int = 5
    max_null_rate: float = 0.05
    max_saturation_rate_ge_8: float = 0.01
    saturation_abs_threshold: float = 8.0
    inputs_are_zscored: bool = False
    scale_min: float = 0.05
    min_abs_ic: float = 0.02
    min_ic_ir: float = 0.15
    p_value_max: float = 0.05
    use_bh_fdr: bool = True
    fdr_alpha: float = 0.05
    max_abs_ic_leakage_hard: float = 0.50
    warn_abs_ic_leakage: float = 0.15
    max_corr: float = 0.70
    redundancy_method: str = "spearman"
    min_era_sign_consistency: float = 0.75
    min_obs_per_era: int = 20
    min_ic_periods: int = 6
    block_size_1d: int = 30
    hac_maxlags: int | None = None
    placebo_permutations: int = 0
    placebo_seed: int = 20240101

    def __post_init__(self) -> None:
        era = _parse_dataset_era_name(self.dataset_era)
        object.__setattr__(self, "dataset_era", era)
        if not isinstance(self.data_mode, DataMode):
            raise TypeError(f"data_mode must be DataMode, got {type(self.data_mode).__name__}")
        if self.mode not in {"tag_only", "quarantine_corrupt"}:
            raise ValueError(
                f"Unsupported mode={self.mode!r}; expected 'tag_only' or 'quarantine_corrupt'"
            )
        if self.max_horizon_sessions < 1:
            raise ValueError("max_horizon_sessions must be >= 1")
        if self.purge_gap_sessions < self.max_horizon_sessions:
            raise ValueError(
                f"purge_gap_sessions ({self.purge_gap_sessions}) < "
                f"max_horizon_sessions ({self.max_horizon_sessions}): horizon leakage forbidden"
            )
        if self.embargo_sessions < 1:
            raise ValueError(f"embargo_sessions must be >= 1, got {self.embargo_sessions}")
        if not (0.0 <= self.max_null_rate < 1.0):
            raise ValueError("max_null_rate must be in [0, 1)")
        if not (0.0 <= self.max_saturation_rate_ge_8 < 1.0):
            raise ValueError("max_saturation_rate_ge_8 must be in [0, 1)")
        if not (0.0 < self.max_corr <= 1.0):
            raise ValueError("max_corr must be in (0, 1]")
        if self.redundancy_method not in {"spearman", "pearson"}:
            raise ValueError("redundancy_method must be 'spearman' or 'pearson'")


@dataclass(frozen=True)
class ChannelPurityReport:
    """Per-feature audit receipt produced strictly on purged training rows."""

    channel_index: int
    channel_name: str
    passed: bool
    is_clean: bool
    is_corrupt_or_noise: bool
    is_redundant_duplicate: bool
    quality_weight: float
    rejection_reason: str
    rejection_reasons: tuple[str, ...]
    null_rate: float
    inf_count: int
    variance: float
    saturation_rate_ge_8: float
    mean_rank_ic: float
    ic_std: float
    ic_ir: float
    hac_t_stat: float
    hac_p_value: float
    bh_fdr_q_value: float
    n_ic_periods: int
    era_ics: dict[str, float]
    era_ic_irs: dict[str, float]
    era_sign_consistency: float
    era_n_observed: int
    leakage_warning: bool
    future_mutation_max_drift: float | None
    redundant_with: str | None
    max_corr_with_kept: float


@dataclass(frozen=True)
class FeaturePurityGateResult:
    """Complete audit receipt from ``FeaturePurityGateV15.evaluate``.

    Non-destructive contract: always emits explicit ``is_clean_mask``, ``is_corrupt_mask``,
    ``quality_weight``, and ``rejection_reason`` per channel while preserving 100% of rows,
    sessions, and assets with ZERO downsampling.
    """

    dataset_era: str
    data_mode: DataMode
    mode: str
    val_start_session: int
    n_retained_train_sessions: int
    retained_train_sessions_sha256: str
    n_input_rows: int
    n_input_assets: int
    zero_downsampling_verified: bool
    n_candidates: int
    n_kept: int
    n_rejected: int
    kept_indices: tuple[int, ...]
    kept_names: tuple[str, ...]
    rejected_indices: tuple[int, ...]
    rejected_names: tuple[str, ...]
    non_corrupt_indices: tuple[int, ...]
    corrupt_indices: tuple[int, ...]
    is_clean_mask: np.ndarray
    is_corrupt_mask: np.ndarray
    quality_weight: np.ndarray
    rejection_reason: tuple[str, ...]
    channel_reports: tuple[ChannelPurityReport, ...]
    redundancy_clusters: dict[str, tuple[str, ...]]
    pairwise_corr_matrix: np.ndarray


class FeaturePurityGateV15:
    """Comprehensive purged-train-only feature quality, stability & anti-noise gate.

    Evaluates candidate features STRICTLY on sessions ``< val_start_session - (purge + embargo)``
    (guaranteeing literal ``0.000e+00`` drift when validation/future rows are mutated!), enforcing:
    1. Mode A pre-2024 seal (``< 2024-01-01T00:00:00Z``) and dataset era bounds.
    2. Hygiene: zero Inf, null rate ``<= max_null_rate`` (excluding honest ``[ERA_ABSENT]=-1``),
       non-degenerate variance, and ``|z| >= 8`` saturation rate ``<= max_saturation_rate_ge_8``.
    3. Signal significance: per-period Spearman Rank-IC, IC-IR, Newey-West HAC t-stat / p-value,
       Benjamini-Hochberg FDR q-value, and optional block-permutation white-noise placebo test.
    4. Multi-era sign stability across the 5 historical eras (``1926-1950`` through ``2012-2023``).
    5. Adversarial leakage guards: hard ``|IC| > max_abs_ic_leakage_hard`` target-leakage screen
       PLUS exact ``0.000e+00`` future-mutation invariance probe when a ``feature_builder`` is
       provided.
    6. Pairwise redundancy clustering: removes channels with ``|rho| > max_corr`` in favor of the
       higher purged-train ``|IC-IR|`` representative.
    """

    def __init__(self, config: FeaturePurityGateConfig | None = None) -> None:
        self.config = FeaturePurityGateConfig() if config is None else config
        self._last_result: FeaturePurityGateResult | None = None

    @property
    def last_result(self) -> FeaturePurityGateResult | None:
        return self._last_result

    def _compute_saturation_rate(self, vals: np.ndarray) -> float:
        """Compute ``|z| >= 8`` saturation rate (heavy tails, IQR collapse & clip pile-up)."""
        n = int(vals.size)
        if n == 0:
            return 1.0
        thr = self.config.saturation_abs_threshold
        med = float(np.median(vals))
        q25, q75 = np.quantile(vals, [0.25, 0.75])
        iqr_s = float(q75 - q25) / IQR_TO_SIGMA
        mad_s = float(np.median(np.abs(vals - med))) * MAD_TO_SIGMA
        raw_scale = max(iqr_s, mad_s)
        if raw_scale <= 1e-12:
            _, _, var_v = _neumaier_mean_var_1d_fp64(vals, ddof=1)
            raw_scale = math.sqrt(var_v) if (math.isfinite(var_v) and var_v > 0.0) else 0.0
        eff_scale = max(raw_scale, self.config.scale_min)
        z_rob = np.abs((vals - med) / eff_scale)
        rob_sat = float(np.mean(z_rob >= thr))

        # Detect hard-clipping boundary pile-up at |x| >= thr (e.g. clipped to [-8, +8])
        max_v = float(np.max(vals))
        min_v = float(np.min(vals))
        hi_pile = float(np.mean(np.abs(vals - max_v) <= 1e-9)) if max_v >= thr else 0.0
        lo_pile = float(np.mean(np.abs(vals - min_v) <= 1e-9)) if min_v <= -thr else 0.0
        # A single non-clipped max/min observation has rate 1/n; pile-up requires >= 2 hits
        clip_sat = 0.0
        if max_v >= thr and int(np.sum(np.abs(vals - max_v) <= 1e-9)) >= 2:
            clip_sat += hi_pile
        if min_v <= -thr and int(np.sum(np.abs(vals - min_v) <= 1e-9)) >= 2:
            clip_sat += lo_pile

        raw_z_sat = float(np.mean(np.abs(vals) >= thr)) if self.config.inputs_are_zscored else 0.0
        return max(rob_sat, clip_sat, raw_z_sat)

    def _compute_period_ic_series(
        self,
        feat_train: np.ndarray,
        target_train: np.ndarray,
        session_train: np.ndarray,
        active_train: np.ndarray,
        *,
        is_3d_panel: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(ic_series, period_session_ids)`` strictly on purged training data."""
        if is_3d_panel:
            # feat_train: [T_tr, N], target_train: [T_tr, N], active_train: [T_tr, N]
            ics: list[float] = []
            sess_out: list[int] = []
            for t in range(feat_train.shape[0]):
                ok = active_train[t] & np.isfinite(feat_train[t]) & np.isfinite(target_train[t])
                if int(np.sum(ok)) < 5:
                    continue
                rho = _spearman_corr_1d_fp64(feat_train[t, ok], target_train[t, ok])
                if math.isfinite(rho):
                    ics.append(rho)
                    sess_out.append(int(session_train[t]))
            return np.asarray(ics, dtype=np.float64), np.asarray(sess_out, dtype=np.int64)

        # 2D stacked rows [M_tr]: detect whether multiple observations share a session (panel)
        # or 1 observation per session (time series -> non-overlapping chronological blocks).
        uniq_sess, counts = np.unique(session_train, return_counts=True)
        if uniq_sess.size > 0 and float(np.median(counts)) >= 5.0:
            ics = []
            sess_out = []
            for s_id in uniq_sess:
                mask = (
                    (session_train == s_id)
                    & active_train
                    & np.isfinite(feat_train)
                    & np.isfinite(target_train)
                )
                if int(np.sum(mask)) < 5:
                    continue
                rho = _spearman_corr_1d_fp64(feat_train[mask], target_train[mask])
                if math.isfinite(rho):
                    ics.append(rho)
                    sess_out.append(int(s_id))
            return np.asarray(ics, dtype=np.float64), np.asarray(sess_out, dtype=np.int64)

        # Single-series chronological non-overlapping blocks (sorted by session_train)
        order = np.argsort(session_train, kind="mergesort")
        f_ord = feat_train[order]
        y_ord = target_train[order]
        s_ord = session_train[order]
        a_ord = active_train[order]
        ok_all = a_ord & np.isfinite(f_ord) & np.isfinite(y_ord)
        f_fin = f_ord[ok_all]
        y_fin = y_ord[ok_all]
        s_fin = s_ord[ok_all]
        n_fin = int(f_fin.size)
        blk = max(10, int(self.config.block_size_1d))
        if n_fin < blk:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)

        ics = []
        sess_out = []
        for start in range(0, n_fin - blk + 1, blk):
            stop = start + blk
            rho = _spearman_corr_1d_fp64(f_fin[start:stop], y_fin[start:stop])
            if math.isfinite(rho):
                ics.append(rho)
                sess_out.append(int(s_fin[stop - 1]))
        return np.asarray(ics, dtype=np.float64), np.asarray(sess_out, dtype=np.int64)

    def _compute_era_stability(
        self,
        feat_train: np.ndarray,
        target_train: np.ndarray,
        ts_train: np.ndarray,
        session_train: np.ndarray,
        active_train: np.ndarray,
        overall_ic: float,
        *,
        is_3d_panel: bool,
    ) -> tuple[dict[str, float], dict[str, float], float, int]:
        """Evaluate per-era Rank-IC & IC-IR across the 5 canonical historical eras."""
        eras_to_check = (
            CANONICAL_5_HISTORICAL_ERAS
            if self.config.dataset_era == "dataset_1926"
            else tuple(e for e in CANONICAL_5_HISTORICAL_ERAS if e.start_year >= 2000)
        )
        era_ics: dict[str, float] = {}
        era_ic_irs: dict[str, float] = {}
        same_sign = 0
        n_observed = 0

        for era in eras_to_check:
            in_era = (ts_train >= era.start_ts_ns) & (ts_train < era.end_ts_ns)
            if not bool(np.any(in_era)):
                continue
            if is_3d_panel:
                f_sub = feat_train[in_era]
                y_sub = target_train[in_era]
                a_sub = active_train[in_era]
                s_sub = session_train[in_era]
                n_obs = int(np.sum(a_sub & np.isfinite(f_sub) & np.isfinite(y_sub)))
            else:
                f_sub = feat_train[in_era]
                y_sub = target_train[in_era]
                a_sub = active_train[in_era]
                s_sub = session_train[in_era]
                n_obs = int(np.sum(a_sub & np.isfinite(f_sub) & np.isfinite(y_sub)))
            if n_obs < self.config.min_obs_per_era:
                continue

            ic_ser, _ = self._compute_period_ic_series(
                f_sub, y_sub, s_sub, a_sub, is_3d_panel=is_3d_panel
            )
            if ic_ser.size >= 3:
                m_ic, sd_ic, _, _, _ = newey_west_hac_mean_test_fp64(
                    ic_ser, maxlags=self.config.hac_maxlags
                )
                ir_val = (m_ic / sd_ic) if (math.isfinite(sd_ic) and sd_ic > 1e-12) else 0.0
            else:
                # Fallback to pooled era rank IC if era has few blocks but >= min_obs_per_era
                ok_sub = a_sub & np.isfinite(f_sub) & np.isfinite(y_sub)
                m_ic = _spearman_corr_1d_fp64(f_sub[ok_sub], y_sub[ok_sub])
                ir_val = 0.0

            if math.isfinite(m_ic):
                era_ics[era.name] = float(m_ic)
                era_ic_irs[era.name] = float(ir_val)
                n_observed += 1
                if math.isfinite(overall_ic) and overall_ic != 0.0 and (m_ic * overall_ic > 0.0):
                    same_sign += 1

        consistency = float(same_sign) / float(n_observed) if n_observed > 0 else 1.0
        return era_ics, era_ic_irs, consistency, n_observed

    def _run_future_mutation_probe(
        self,
        *,
        feature_builder: Callable[[np.ndarray], np.ndarray],
        raw_inputs: np.ndarray,
        split_idx: int,
        n_features: int,
    ) -> np.ndarray:
        """Mutate ``raw_inputs`` strictly for ``t > split_idx`` and measure drift on past."""
        raw = _as_strict_float64_np(raw_inputs, "raw_inputs")
        if raw.shape[0] <= split_idx + 1:
            raise ValueError(
                f"raw_inputs length {raw.shape[0]} must be > split_idx + 1 ({split_idx + 1}) "
                "for future-mutation leakage probe"
            )
        base_out = _as_strict_float64_np(feature_builder(raw.copy()), "feature_builder(raw)")
        mut_raw = raw.copy()
        # Deterministic large adversarial shock strictly in the future t > split_idx
        mut_raw[split_idx + 1 :] = mut_raw[split_idx + 1 :] * (-17.3) + 1337.0
        mut_out = _as_strict_float64_np(feature_builder(mut_raw), "feature_builder(mut_raw)")
        if base_out.shape != mut_out.shape or base_out.shape[-1] != n_features:
            raise ValueError(
                f"feature_builder output shape mismatch: base={base_out.shape}, "
                f"mut={mut_out.shape}, expected last dim {n_features}"
            )

        past_base = base_out[: split_idx + 1]
        past_mut = mut_out[: split_idx + 1]
        drifts = np.zeros(n_features, dtype=np.float64)
        for c in range(n_features):
            b_c = past_base[..., c]
            m_c = past_mut[..., c]
            # Check ALL IEEE classification masks (NaN, finite, +Inf, -Inf) BEFORE finite diff!
            if (
                bool(np.any(np.isnan(b_c) != np.isnan(m_c)))
                or bool(np.any(np.isfinite(b_c) != np.isfinite(m_c)))
                or bool(np.any(np.isposinf(b_c) != np.isposinf(m_c)))
                or bool(np.any(np.isneginf(b_c) != np.isneginf(m_c)))
            ):
                drifts[c] = float("inf")
                continue
            both_fin = np.isfinite(b_c) & np.isfinite(m_c)
            if bool(np.any(both_fin)):
                drifts[c] = float(np.max(np.abs(b_c[both_fin] - m_c[both_fin])))
            else:
                drifts[c] = 0.0
        return drifts

    def evaluate(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        session_ids: np.ndarray,
        *,
        val_start_session: int,
        timestamps_ns: np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
        presence_i8: np.ndarray | None = None,
        feature_builder: Callable[[np.ndarray], np.ndarray] | None = None,
        raw_inputs: np.ndarray | None = None,
        mutation_split_idx: int | None = None,
        allow_pre_1926: bool = False,
    ) -> FeaturePurityGateResult:
        """Evaluate and filter candidate features strictly on purged + embargoed training rows.

        Accepts either:
        - 2D ``features [M, F]``, ``targets [M]``, ``session_ids [M]``, ``timestamps_ns [M]``
        - 3D panel ``features [T, N, F]``, ``targets [T, N]``, ``session_ids [T]``,
          ``timestamps_ns [T]``.
        """
        if type(allow_pre_1926) is not bool:
            raise TypeError(
                f"allow_pre_1926 must be strict bool, got {type(allow_pre_1926).__name__}"
            )
        x = _as_strict_float64_np(features, "features")
        y = _as_strict_float64_np(targets, "targets")
        sess = _as_strict_signed_int64_np(session_ids, "session_ids")

        if x.ndim == 2:
            is_3d = False
            n_t, n_feat = x.shape
            if y.shape != (n_t,) or sess.shape != (n_t,):
                raise ValueError(
                    f"2D shape mismatch: features={x.shape}, targets={y.shape}, "
                    f"session_ids={sess.shape}"
                )
        elif x.ndim == 3:
            is_3d = True
            n_t, n_assets, n_feat = x.shape
            if y.shape != (n_t, n_assets) or sess.shape != (n_t,):
                raise ValueError(
                    f"3D shape mismatch: features={x.shape}, targets={y.shape}, "
                    f"session_ids={sess.shape}"
                )
        else:
            raise ValueError(f"features must be 2D [M, F] or 3D [T, N, F], got shape {x.shape}")

        if n_feat < 1:
            raise ValueError("features must have at least 1 channel")

        names = (
            tuple(f"f_{i}" for i in range(n_feat))
            if feature_names is None
            else tuple(str(nm) for nm in feature_names)
        )
        if len(names) != n_feat:
            raise ValueError(f"feature_names length {len(names)} != n_features {n_feat}")

        # Validate timestamps & Mode A pre-2024 seal + dataset_2000 era lower bound
        ts_arr: np.ndarray | None = None
        if timestamps_ns is not None:
            ts_arr = _enforce_mode_a_timestamps_np(
                timestamps_ns,
                data_mode=self.config.data_mode,
                name="timestamps_ns",
                allow_pre_1926=allow_pre_1926,
            )
            if ts_arr.shape != (n_t,):
                raise ValueError(f"timestamps_ns shape {ts_arr.shape} != ({n_t},)")
            if (
                self.config.dataset_era == "dataset_2000"
                and int(np.min(ts_arr)) < MODERN_2000_START_TS_NS
            ):
                raise ValueError(
                    f"dataset_2000 rejects pre-2000 timestamp {int(np.min(ts_arr))} "
                    f"(< {MODERN_2000_START_TS_NS})"
                )

        # Build exact purged + embargoed training session set strictly before val_start_session!
        unique_sess = np.sort(np.unique(sess))
        pre_val = unique_sess[unique_sess < int(val_start_session)]
        total_gap = self.config.purge_gap_sessions + self.config.embargo_sessions
        if pre_val.size <= total_gap:
            raise ValueError(
                f"Insufficient pre-val sessions ({pre_val.size}) for purge "
                f"({self.config.purge_gap_sessions}) + embargo ({self.config.embargo_sessions})"
            )
        retained_sess = pre_val[: pre_val.size - total_gap].copy()
        retained_sha = hashlib.sha256(retained_sess.tobytes()).hexdigest()

        # STRICT PURGED SLICE: validation, purged, and embargoed rows NEVER enter computations!
        keep_t = np.isin(sess, retained_sess)
        x_tr = np.array(x[keep_t], dtype=np.float64, copy=True)
        y_tr = np.array(y[keep_t], dtype=np.float64, copy=True)
        sess_tr = np.array(sess[keep_t], dtype=np.int64, copy=True)
        ts_tr = None if ts_arr is None else np.array(ts_arr[keep_t], dtype=np.int64, copy=True)

        # Build ERA_ABSENT exclusion mask (honest pre-1992 / pre-2000 structural absence!)
        if presence_i8 is not None:
            if isinstance(presence_i8, np.ma.MaskedArray):
                raise TypeError(
                    "presence_i8 cannot be a numpy MaskedArray (silent mask stripping is forbidden)"
                )
            pres = np.asarray(presence_i8, dtype=np.int8)
            if is_3d:
                if pres.shape == (n_t, n_assets):
                    pres_tr = pres[keep_t, :, None] >= 0
                    pres_tr = np.broadcast_to(pres_tr, x_tr.shape).copy()
                elif pres.shape == (n_t, n_assets, n_feat):
                    pres_tr = (pres[keep_t] >= 0).copy()
                elif pres.shape == (n_t, n_feat):
                    pres_tr = np.broadcast_to(pres[keep_t, None, :] >= 0, x_tr.shape).copy()
                else:
                    raise ValueError(f"Unsupported 3D presence_i8 shape {pres.shape}")
            else:
                if pres.shape == (n_t,):
                    pres_tr = np.broadcast_to((pres[keep_t] >= 0)[:, None], x_tr.shape).copy()
                elif pres.shape == (n_t, n_feat):
                    pres_tr = (pres[keep_t] >= 0).copy()
                else:
                    raise ValueError(f"Unsupported 2D presence_i8 shape {pres.shape}")
        else:
            pres_tr = np.ones(x_tr.shape, dtype=bool)

        # Optional adversarial future-mutation probe (0.000e+00 drift proof!)
        mutation_drifts: np.ndarray | None = None
        if feature_builder is not None:
            if raw_inputs is None:
                raise ValueError("raw_inputs must be provided when feature_builder is supplied")
            split_i = (
                int(np.flatnonzero(keep_t)[-1])
                if mutation_split_idx is None
                else int(mutation_split_idx)
            )
            mutation_drifts = self._run_future_mutation_probe(
                feature_builder=feature_builder,
                raw_inputs=raw_inputs,
                split_idx=split_i,
                n_features=n_feat,
            )

        # Pass 1: Evaluate individual hygiene, Rank-IC, IC-IR, HAC, multi-era & leakage metrics
        prelim: list[dict[str, Any]] = []
        raw_pvals = np.ones(n_feat, dtype=np.float64)

        for c in range(n_feat):
            reasons: list[str] = []
            f_c = x_tr[..., c]
            act_c = pres_tr[..., c]
            n_expected = int(np.sum(act_c))
            if n_expected == 0:
                reasons.append("NO_ACTIVE_ERA_OBSERVATIONS")
                prelim.append(
                    {
                        "reasons": reasons,
                        "null_rate": 1.0,
                        "inf_count": 0,
                        "variance": 0.0,
                        "sat_rate": 1.0,
                        "mean_ic": float("nan"),
                        "ic_std": float("nan"),
                        "ic_ir": 0.0,
                        "hac_t": 0.0,
                        "hac_p": 1.0,
                        "n_ic_periods": 0,
                        "era_ics": {},
                        "era_ic_irs": {},
                        "era_consistency": 0.0,
                        "era_n_obs": 0,
                        "leak_warn": False,
                        "mut_drift": None if mutation_drifts is None else float(mutation_drifts[c]),
                    }
                )
                continue

            vals_expected = f_c[act_c]
            inf_cnt = int(np.sum(np.isinf(vals_expected)))
            nan_cnt = int(np.sum(np.isnan(vals_expected)))
            null_rate = float(nan_cnt) / float(n_expected)
            if inf_cnt > 0:
                reasons.append(f"INF_VALUES({inf_cnt})")
            if null_rate > self.config.max_null_rate:
                reasons.append(f"EXCESS_NULL_RATE({null_rate:.4f}>{self.config.max_null_rate:.4f})")

            fin_vals = vals_expected[np.isfinite(vals_expected)]
            if fin_vals.size < 4:
                var_v = 0.0
                sat_rate = 1.0
                reasons.append("INSUFFICIENT_FINITE_SAMPLES")
            else:
                _, _, var_v = _neumaier_mean_var_1d_fp64(fin_vals, ddof=1)
                var_v = 0.0 if not math.isfinite(var_v) else var_v
                if var_v <= 1e-18:
                    reasons.append("ZERO_VARIANCE")
                sat_rate = self._compute_saturation_rate(fin_vals)
                if sat_rate > self.config.max_saturation_rate_ge_8:
                    reasons.append(
                        f"SATURATION_GE8({sat_rate:.4f}>{self.config.max_saturation_rate_ge_8:.4f})"
                    )

            mut_drift = None if mutation_drifts is None else float(mutation_drifts[c])
            if mut_drift is not None and (not math.isfinite(mut_drift) or mut_drift > 0.0):
                reasons.append(f"FUTURE_MUTATION_LEAKAGE(drift={mut_drift:.3e})")

            ic_ser, _ = self._compute_period_ic_series(f_c, y_tr, sess_tr, act_c, is_3d_panel=is_3d)
            n_periods = int(ic_ser.size)
            if n_periods < self.config.min_ic_periods:
                mean_ic, ic_std, hac_t, hac_p, ic_ir = float("nan"), float("nan"), 0.0, 1.0, 0.0
                reasons.append(f"INSUFFICIENT_IC_PERIODS({n_periods}<{self.config.min_ic_periods})")
            else:
                mean_ic, ic_std, _, hac_t, hac_p = newey_west_hac_mean_test_fp64(
                    ic_ser, maxlags=self.config.hac_maxlags
                )
                ic_ir = (mean_ic / ic_std) if (math.isfinite(ic_std) and ic_std > 1e-12) else 0.0
                raw_pvals[c] = hac_p

                if not math.isfinite(mean_ic) or abs(mean_ic) < self.config.min_abs_ic:
                    reasons.append(f"LOW_ABS_IC({abs(mean_ic):.4f}<{self.config.min_abs_ic:.4f})")
                if abs(ic_ir) < self.config.min_ic_ir:
                    reasons.append(f"LOW_IC_IR({abs(ic_ir):.4f}<{self.config.min_ic_ir:.4f})")
                if hac_p > self.config.p_value_max:
                    reasons.append(
                        f"INSIGNIFICANT_HAC_P({hac_p:.4g}>{self.config.p_value_max:.4g})"
                    )
                if math.isfinite(mean_ic) and abs(mean_ic) > self.config.max_abs_ic_leakage_hard:
                    reasons.append(
                        f"TARGET_LEAKAGE_EXCESS_IC(|IC|={abs(mean_ic):.4f}>"
                        f"{self.config.max_abs_ic_leakage_hard:.4f})"
                    )

                # Optional deterministic circular-shift placebo null check on surviving channels
                if (
                    self.config.placebo_permutations > 0
                    and len(reasons) == 0
                    and math.isfinite(hac_t)
                ):
                    rng = np.random.default_rng(self.config.placebo_seed + c * 1009)
                    exceed = 0
                    for _ in range(self.config.placebo_permutations):
                        shift = int(rng.integers(1, max(2, y_tr.shape[0] - 1)))
                        y_perm = np.roll(y_tr, shift, axis=0)
                        ic_perm, _ = self._compute_period_ic_series(
                            f_c, y_perm, sess_tr, act_c, is_3d_panel=is_3d
                        )
                        if ic_perm.size >= self.config.min_ic_periods:
                            _, _, _, t_perm, _ = newey_west_hac_mean_test_fp64(
                                ic_perm, maxlags=self.config.hac_maxlags
                            )
                            if math.isfinite(t_perm) and abs(t_perm) >= abs(hac_t):
                                exceed += 1
                    p_emp = float(exceed + 1) / float(self.config.placebo_permutations + 1)
                    if p_emp > self.config.p_value_max:
                        reasons.append(f"FAILED_PLACEBO_NULL(p_emp={p_emp:.4f})")

            # Multi-era stability across observed canonical eras
            if ts_tr is not None and math.isfinite(mean_ic):
                era_ics, era_irs, era_cons, era_n_obs = self._compute_era_stability(
                    f_c, y_tr, ts_tr, sess_tr, act_c, mean_ic, is_3d_panel=is_3d
                )
                if era_n_obs >= 2 and era_cons < self.config.min_era_sign_consistency:
                    reasons.append(
                        f"ERA_INSTABILITY(sign_consistency={era_cons:.3f}<"
                        f"{self.config.min_era_sign_consistency:.3f})"
                    )
            else:
                era_ics, era_irs, era_cons, era_n_obs = {}, {}, 1.0, 0

            leak_warn = bool(
                math.isfinite(mean_ic) and abs(mean_ic) > self.config.warn_abs_ic_leakage
            )
            prelim.append(
                {
                    "reasons": reasons,
                    "null_rate": null_rate,
                    "inf_count": inf_cnt,
                    "variance": var_v,
                    "sat_rate": sat_rate,
                    "mean_ic": mean_ic,
                    "ic_std": ic_std,
                    "ic_ir": ic_ir,
                    "hac_t": hac_t,
                    "hac_p": hac_p,
                    "n_ic_periods": n_periods,
                    "era_ics": era_ics,
                    "era_ic_irs": era_irs,
                    "era_consistency": era_cons,
                    "era_n_obs": era_n_obs,
                    "leak_warn": leak_warn,
                    "mut_drift": mut_drift,
                }
            )

        # Apply Benjamini-Hochberg FDR across all candidate features
        q_vals = _benjamini_hochberg_fdr(raw_pvals)
        if self.config.use_bh_fdr:
            for c in range(n_feat):
                if (
                    prelim[c]["n_ic_periods"] >= self.config.min_ic_periods
                    and float(q_vals[c]) > self.config.fdr_alpha
                ):
                    prelim[c]["reasons"].append(
                        f"BH_FDR_REJECTED(q={float(q_vals[c]):.4g}>{self.config.fdr_alpha:.4g})"
                    )

        # Pass 2: Pairwise correlation matrix on purged training slice & redundancy clustering
        flat_x = x_tr.reshape(-1, n_feat)
        flat_act = pres_tr.reshape(-1, n_feat)
        corr_mat = np.eye(n_feat, dtype=np.float64)
        corr_fn = (
            _spearman_corr_1d_fp64
            if self.config.redundancy_method == "spearman"
            else _pearson_corr_1d_fp64
        )
        for i in range(n_feat):
            for j in range(i + 1, n_feat):
                ok_ij = flat_act[:, i] & flat_act[:, j]
                if int(np.sum(ok_ij)) >= 4:
                    rho_ij = corr_fn(flat_x[ok_ij, i], flat_x[ok_ij, j])
                    val_ij = 0.0 if not math.isfinite(rho_ij) else rho_ij
                else:
                    val_ij = 0.0
                corr_mat[i, j] = val_ij
                corr_mat[j, i] = val_ij

        # Greedy clustering among Pass-1 non-corrupt survivors: highest purged |IC-IR| wins!
        survivors = [c for c in range(n_feat) if len(prelim[c]["reasons"]) == 0]
        corrupt_set = set(range(n_feat)) - set(survivors)
        survivors.sort(
            key=lambda c: (
                -abs(float(prelim[c]["ic_ir"])),
                -abs(float(prelim[c]["hac_t"])),
                c,
            )
        )

        kept_list: list[int] = []
        clusters: dict[int, list[str]] = {}
        cluster_rep_of: dict[int, int] = {}
        redundant_with: dict[int, str | None] = {c: None for c in range(n_feat)}
        max_corr_kept: dict[int, float] = {c: 0.0 for c in range(n_feat)}

        for c in survivors:
            best_rep: int | None = None
            best_abs_rho = 0.0
            for rep in kept_list:
                abs_rho = abs(float(corr_mat[c, rep]))
                if abs_rho > best_abs_rho:
                    best_abs_rho = abs_rho
                    best_rep = rep
            max_corr_kept[c] = best_abs_rho
            if best_rep is not None and best_abs_rho > self.config.max_corr:
                rep_name = names[best_rep]
                redundant_with[c] = rep_name
                clusters[best_rep].append(names[c])
                cluster_rep_of[c] = best_rep
                prelim[c]["reasons"].append(
                    f"REDUNDANT_CLUSTER(rep={rep_name},|rho|={best_abs_rho:.4f}>"
                    f"{self.config.max_corr:.4f})"
                )
            else:
                kept_list.append(c)
                clusters[c] = [names[c]]
                cluster_rep_of[c] = c

        # Compute max correlation with kept set for rejected channels too (diagnostic)
        kept_set = set(kept_list)
        for c in range(n_feat):
            if c not in kept_set and kept_list:
                max_corr_kept[c] = max(abs(float(corr_mat[c, rep])) for rep in kept_list)

        kept_sorted = tuple(sorted(kept_list))
        rejected_sorted = tuple(c for c in range(n_feat) if c not in kept_set)
        non_corrupt_sorted = tuple(sorted(set(range(n_feat)) - corrupt_set))
        corrupt_sorted = tuple(sorted(corrupt_set))

        is_clean_mask = np.zeros(n_feat, dtype=bool)
        is_corrupt_mask = np.zeros(n_feat, dtype=bool)
        quality_weight = np.zeros(n_feat, dtype=np.float64)
        reason_strings: list[str] = []

        reports: list[ChannelPurityReport] = []
        for c in range(n_feat):
            p_c = prelim[c]
            is_clean = c in kept_set
            is_corrupt = c in corrupt_set
            is_red_dup = (not is_corrupt) and (not is_clean)
            is_clean_mask[c] = is_clean
            is_corrupt_mask[c] = is_corrupt

            abs_ir = abs(float(p_c["ic_ir"])) if math.isfinite(float(p_c["ic_ir"])) else 0.0
            base_w = min(1.0, max(0.25, abs_ir / (abs_ir + 0.5)))
            if is_corrupt:
                q_w = 0.0
            elif is_red_dup:
                rep_idx = cluster_rep_of[c]
                c_size = max(1, len(clusters[rep_idx]))
                q_w = (base_w / float(c_size)) if self.config.mode == "tag_only" else 0.0
            else:
                q_w = base_w
            quality_weight[c] = q_w

            reason_str = "OK" if is_clean else "; ".join(p_c["reasons"])
            reason_strings.append(reason_str)

            reports.append(
                ChannelPurityReport(
                    channel_index=c,
                    channel_name=names[c],
                    passed=is_clean,
                    is_clean=is_clean,
                    is_corrupt_or_noise=is_corrupt,
                    is_redundant_duplicate=is_red_dup,
                    quality_weight=q_w,
                    rejection_reason=reason_str,
                    rejection_reasons=tuple(p_c["reasons"]),
                    null_rate=float(p_c["null_rate"]),
                    inf_count=int(p_c["inf_count"]),
                    variance=float(p_c["variance"]),
                    saturation_rate_ge_8=float(p_c["sat_rate"]),
                    mean_rank_ic=float(p_c["mean_ic"]),
                    ic_std=float(p_c["ic_std"]),
                    ic_ir=float(p_c["ic_ir"]),
                    hac_t_stat=float(p_c["hac_t"]),
                    hac_p_value=float(p_c["hac_p"]),
                    bh_fdr_q_value=float(q_vals[c]),
                    n_ic_periods=int(p_c["n_ic_periods"]),
                    era_ics=dict(p_c["era_ics"]),
                    era_ic_irs=dict(p_c["era_ic_irs"]),
                    era_sign_consistency=float(p_c["era_consistency"]),
                    era_n_observed=int(p_c["era_n_obs"]),
                    leakage_warning=bool(p_c["leak_warn"]),
                    future_mutation_max_drift=p_c["mut_drift"],
                    redundant_with=redundant_with[c],
                    max_corr_with_kept=float(max_corr_kept[c]),
                )
            )

        cluster_named = {names[rep]: tuple(members) for rep, members in clusters.items()}
        res = FeaturePurityGateResult(
            dataset_era=self.config.dataset_era,
            data_mode=self.config.data_mode,
            mode=self.config.mode,
            val_start_session=int(val_start_session),
            n_retained_train_sessions=int(retained_sess.size),
            retained_train_sessions_sha256=retained_sha,
            n_input_rows=int(n_t),
            n_input_assets=int(n_assets) if is_3d else 1,
            zero_downsampling_verified=True,
            n_candidates=n_feat,
            n_kept=len(kept_sorted),
            n_rejected=len(rejected_sorted),
            kept_indices=kept_sorted,
            kept_names=tuple(names[i] for i in kept_sorted),
            rejected_indices=rejected_sorted,
            rejected_names=tuple(names[i] for i in rejected_sorted),
            non_corrupt_indices=non_corrupt_sorted,
            corrupt_indices=corrupt_sorted,
            is_clean_mask=is_clean_mask,
            is_corrupt_mask=is_corrupt_mask,
            quality_weight=quality_weight,
            rejection_reason=tuple(reason_strings),
            channel_reports=tuple(reports),
            redundancy_clusters=cluster_named,
            pairwise_corr_matrix=corr_mat,
        )
        self._last_result = res
        return res

    def transform(
        self,
        features: np.ndarray,
        *,
        mode: str | None = None,
        apply_quality_weights: bool = False,
        zero_corrupt_in_tag_only: bool | None = None,
    ) -> np.ndarray:
        """Apply non-destructive ``tag_only`` (default) or ``quarantine_corrupt`` transform.

        Always preserves 100% of rows (sessions / 1m bars) and 100% of assets (ZERO downsampling!).
        - ``mode="tag_only"`` (default): preserves FULL ``(..., F)`` dimensionality without dropping
          any channel slot; optionally applies purged-train ``quality_weight`` or zeros only
          provably corrupt/leaked channels in-place.
        - ``mode="quarantine_corrupt"``: explicitly excludes ONLY provably corrupt/leaked/noise
          (and redundant-duplicate when ``drop_redundant_in_quarantine=True``) channels while
          retaining 100% of clean orthogonal signal channels intact.
        """
        if self._last_result is None:
            raise RuntimeError("FeaturePurityGateV15.evaluate() must be called before transform()")
        arr = _as_strict_float64_np(features, "features")
        if arr.shape[-1] != self._last_result.n_candidates:
            raise ValueError(
                f"Expected last dim {self._last_result.n_candidates}, got shape {arr.shape}"
            )
        eff_mode = self.config.mode if mode is None else str(mode)
        if eff_mode not in {"tag_only", "quarantine_corrupt"}:
            raise ValueError(
                f"Unsupported mode={eff_mode!r}; expected 'tag_only' or 'quarantine_corrupt'"
            )

        if eff_mode == "tag_only":
            out = np.array(arr, dtype=np.float64, copy=True)
            zero_corrupt = (
                self.config.quarantine_corrupt_in_place_on_tag_only
                if zero_corrupt_in_tag_only is None
                else bool(zero_corrupt_in_tag_only)
            )
            if zero_corrupt and bool(np.any(self._last_result.is_corrupt_mask)):
                out[..., self._last_result.is_corrupt_mask] = 0.0
            if apply_quality_weights:
                w = self._last_result.quality_weight
                # Safe multiplication: 0.0 weight strictly quarantines NaN/Inf on corrupt channels
                out = np.where(w == 0.0, 0.0, out * w)
            return out

        # mode == "quarantine_corrupt"
        keep_mask = (
            self._last_result.is_clean_mask
            if self.config.drop_redundant_in_quarantine
            else ~self._last_result.is_corrupt_mask
        )
        idx = np.flatnonzero(keep_mask)
        out = np.array(arr[..., idx], dtype=np.float64, copy=True)
        if apply_quality_weights:
            out = out * self._last_result.quality_weight[idx]
        return out

    def tag_and_quarantine(self, features: np.ndarray) -> dict[str, Any]:
        """Return non-destructive tagged bundle with full-shape features + channel masks/weights."""
        if self._last_result is None:
            raise RuntimeError(
                "FeaturePurityGateV15.evaluate() must be called before tag_and_quarantine()"
            )
        return {
            "features": self.transform(features),
            "mode": self.config.mode,
            "is_clean_mask": self._last_result.is_clean_mask.copy(),
            "is_corrupt_mask": self._last_result.is_corrupt_mask.copy(),
            "quality_weight": self._last_result.quality_weight.copy(),
            "rejection_reason": self._last_result.rejection_reason,
        }


# ---------------------------------------------------------------------------
# 5. DualDatasetPatternCoverageMatrix (7 Domains x 12 Horizons x 2 Datasets)
# ---------------------------------------------------------------------------


class AlphaDomain(StrEnum):
    """Canonical 7 orthogonal V15 alpha pattern domains."""

    PRICE_MOMENTUM_REVERSION = "price_momentum_reversion"
    MICROSTRUCTURE_HAWKES_BVC = "microstructure_hawkes_bvc"
    VOLATILITY_ROUGHVOL_JUMPS_VRP = "volatility_roughvol_jumps_vrp"
    CROSS_SECTIONAL_LOO_RMT_BREADTH = "cross_sectional_loo_rmt_breadth"
    MACRO_PIT_ALFRED_CREDIT_SHILLER = "macro_pit_alfred_credit_shiller"
    CORP_ACTION_DELIST_EARNINGS_QM = "corp_action_delist_earnings_qm"
    EVENT_CALENDARS_KNOWN_ADVANCE = "event_calendars_known_advance"


ALL_7_ALPHA_DOMAINS: tuple[AlphaDomain, ...] = (
    AlphaDomain.PRICE_MOMENTUM_REVERSION,
    AlphaDomain.MICROSTRUCTURE_HAWKES_BVC,
    AlphaDomain.VOLATILITY_ROUGHVOL_JUMPS_VRP,
    AlphaDomain.CROSS_SECTIONAL_LOO_RMT_BREADTH,
    AlphaDomain.MACRO_PIT_ALFRED_CREDIT_SHILLER,
    AlphaDomain.CORP_ACTION_DELIST_EARNINGS_QM,
    AlphaDomain.EVENT_CALENDARS_KNOWN_ADVANCE,
)

# Intraday 6 horizons (pre-1992 MUST carry EraTag.ERA_ABSENT == -1!)
_INTRADAY_6_HORIZON_CODES: frozenset[str] = frozenset(
    code for code in CANONICAL_12_HORIZON_CODES if is_intraday_horizon(code, vocabulary="12_slot")
)
_REQUIRED_2000_MARKETS: frozenset[MarketId] = frozenset(
    {MarketId.US_EQ, MarketId.CN_A, MarketId.CRYPTO_24X7}
)


def _normalize_canonical_horizon_code_12(
    horizon_code: HorizonId | HorizonSlot12 | str,
) -> tuple[bool, str]:
    """Normalize any 12-horizon identifier/alias via canonical ``contracts.horizon_labels``."""
    canon_code = normalize_horizon_code_12(horizon_code, vocabulary="12_slot")
    intraday = is_intraday_horizon(horizon_code, vocabulary="12_slot")
    return intraday, canon_code


class CoverageEvidenceStatus(StrEnum):
    """Explicit separation of static schema registration vs empirical data verification."""

    SCHEMA_ONLY = "SCHEMA_ONLY"
    EMPIRICAL_VERIFIED = "EMPIRICAL_VERIFIED"


_EMPIRICAL_VERIFIER_SECRET: bytes = secrets.token_bytes(32)
_VALID_EVIDENCE_SOURCES: frozenset[str] = frozenset({"computed_arrays", "verified_manifest"})


def _is_valid_sha256_hex(digest: str) -> bool:
    s = str(digest).strip().lower()
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _compute_canonical_evidence_sha256(
    *,
    dataset_era: str,
    market_id: MarketId,
    domain: AlphaDomain,
    horizon_code: str,
    n_observations: int,
    n_source_rows: int,
    n_retained_rows: int,
    observed_min_ts_ns: int,
    observed_max_ts_ns: int,
    observed_max_label_avail_ts_ns: int,
    measured_max_pairwise_corr: float,
    rmt_active_rank: int,
    rmt_active_assets: int,
    source_data_sha256: str,
    evidence_source: str,
) -> str:
    """Compute canonical deterministic SHA-256 binding a cell's real measurements & array hash."""
    payload = {
        "schema": "v15_empirical_coverage_cell_v1",
        "dataset_era": dataset_era,
        "market_id": int(market_id),
        "domain": domain.value,
        "horizon_code": horizon_code,
        "n_observations": int(n_observations),
        "n_source_rows": int(n_source_rows),
        "n_retained_rows": int(n_retained_rows),
        "observed_min_ts_ns": int(observed_min_ts_ns),
        "observed_max_ts_ns": int(observed_max_ts_ns),
        "observed_max_label_avail_ts_ns": int(observed_max_label_avail_ts_ns),
        "measured_max_pairwise_corr_hex": float(measured_max_pairwise_corr).hex(),
        "rmt_active_rank": int(rmt_active_rank),
        "rmt_active_assets": int(rmt_active_assets),
        "source_data_sha256": str(source_data_sha256).strip().lower(),
        "evidence_source": str(evidence_source),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _compute_verifier_hmac_tag(
    *,
    dataset_era: str,
    market_id: MarketId,
    domain: AlphaDomain,
    horizon_code: str,
    source_data_sha256: str,
    evidence_sha256: str,
    evidence_source: str,
) -> str:
    """Compute process-authenticated HMAC-SHA256 proving issuance by the V15 empirical verifier."""
    msg = (
        f"v15-emp-auth|{dataset_era}|{int(market_id)}|{domain.value}|{horizon_code}|"
        f"{evidence_source}|{source_data_sha256.strip().lower()}|{evidence_sha256.strip().lower()}"
    ).encode()
    return hmac.new(_EMPIRICAL_VERIFIER_SECRET, msg, hashlib.sha256).hexdigest()


@dataclass(frozen=True, slots=True)
class CellEmpiricalEvidence:
    """Authenticated empirical observation receipt backing an ``EMPIRICAL_VERIFIED`` coverage cell.

    Receipts accepted by ``PatternCoverageEntry``, ``with_empirical_evidence``, and
    ``DualDatasetPatternCoverageMatrix.validate(require_empirical=True)`` MUST be computed from
    real observed arrays or verified on-disk manifests via
    ``compute_empirical_evidence_from_arrays(...)`` or ``verify_empirical_coverage(...)``.
    Manually constructed unauthenticated hashes (e.g. ``"a"*64``) are rejected fail-closed.
    """

    n_observations: int
    n_source_rows: int
    n_retained_rows: int
    observed_min_ts_ns: int
    observed_max_ts_ns: int
    observed_max_label_avail_ts_ns: int
    measured_max_pairwise_corr: float
    rmt_active_rank: int
    rmt_active_assets: int
    evidence_sha256: str
    dataset_era: str = ""
    market_id: MarketId | None = None
    domain: AlphaDomain | None = None
    horizon_code: str = ""
    source_data_sha256: str = ""
    evidence_source: str = "unverified_caller"
    _verifier_tag: str = field(default="", repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.n_observations, bool) or not isinstance(self.n_observations, int):
            raise TypeError("n_observations must be int")
        if self.n_observations < 0:
            raise ValueError(f"n_observations must be >= 0, got {self.n_observations}")
        if (
            isinstance(self.n_source_rows, bool)
            or not isinstance(self.n_source_rows, int)
            or self.n_source_rows < 1
        ):
            raise ValueError(f"n_source_rows must be int >= 1, got {self.n_source_rows!r}")
        if (
            isinstance(self.n_retained_rows, bool)
            or not isinstance(self.n_retained_rows, int)
            or not (0 <= self.n_retained_rows <= self.n_source_rows)
        ):
            raise ValueError(
                f"n_retained_rows ({self.n_retained_rows}) must lie in [0, {self.n_source_rows}]"
            )
        if not math.isfinite(self.measured_max_pairwise_corr) or not (
            0.0 <= self.measured_max_pairwise_corr <= 1.0
        ):
            raise ValueError(
                "measured_max_pairwise_corr must be finite in [0, 1], "
                f"got {self.measured_max_pairwise_corr!r}"
            )
        if self.rmt_active_assets < 0 or self.rmt_active_rank < 0:
            raise ValueError("rmt_active_rank and rmt_active_assets must be >= 0")
        if self.rmt_active_rank > self.rmt_active_assets:
            raise ValueError(
                f"rmt_active_rank ({self.rmt_active_rank}) > "
                f"rmt_active_assets ({self.rmt_active_assets})"
            )
        sha = str(self.evidence_sha256).strip().lower()
        if not _is_valid_sha256_hex(sha):
            raise ValueError(f"evidence_sha256 must be 64-char hex, got {self.evidence_sha256!r}")
        object.__setattr__(self, "evidence_sha256", sha)

    @property
    def zero_downsampling_verified(self) -> bool:
        return self.n_retained_rows == self.n_source_rows

    @property
    def full_rank_rmt_preserved(self) -> bool:
        return self.rmt_active_assets >= 1 and self.rmt_active_rank == self.rmt_active_assets

    @property
    def rmt_active_rank_ratio(self) -> float:
        if self.rmt_active_assets <= 0:
            return 0.0
        return float(self.rmt_active_rank) / float(self.rmt_active_assets)

    def is_verifier_authenticated(
        self,
        *,
        expected_key: tuple[str, MarketId, AlphaDomain, str] | None = None,
    ) -> bool:
        """Return ``True`` iff this receipt was computed & authenticated by the V15 verifier."""
        if self.evidence_source not in _VALID_EVIDENCE_SOURCES:
            return False
        if (
            not self.dataset_era
            or self.market_id is None
            or self.domain is None
            or not self.horizon_code
        ):
            return False
        if not _is_valid_sha256_hex(self.source_data_sha256):
            return False
        if not _is_valid_sha256_hex(self._verifier_tag):
            return False
        if expected_key is not None:
            exp_era, exp_mkt, exp_dom, exp_h = expected_key
            if (self.dataset_era, self.market_id, self.domain, self.horizon_code) != (
                exp_era,
                exp_mkt,
                exp_dom,
                exp_h,
            ):
                return False
        expected_sha = _compute_canonical_evidence_sha256(
            dataset_era=self.dataset_era,
            market_id=self.market_id,
            domain=self.domain,
            horizon_code=self.horizon_code,
            n_observations=self.n_observations,
            n_source_rows=self.n_source_rows,
            n_retained_rows=self.n_retained_rows,
            observed_min_ts_ns=self.observed_min_ts_ns,
            observed_max_ts_ns=self.observed_max_ts_ns,
            observed_max_label_avail_ts_ns=self.observed_max_label_avail_ts_ns,
            measured_max_pairwise_corr=self.measured_max_pairwise_corr,
            rmt_active_rank=self.rmt_active_rank,
            rmt_active_assets=self.rmt_active_assets,
            source_data_sha256=self.source_data_sha256,
            evidence_source=self.evidence_source,
        )
        if not hmac.compare_digest(self.evidence_sha256, expected_sha):
            return False
        expected_tag = _compute_verifier_hmac_tag(
            dataset_era=self.dataset_era,
            market_id=self.market_id,
            domain=self.domain,
            horizon_code=self.horizon_code,
            source_data_sha256=self.source_data_sha256,
            evidence_sha256=expected_sha,
            evidence_source=self.evidence_source,
        )
        return hmac.compare_digest(self._verifier_tag, expected_tag)


def _compute_max_offdiag_corr_fp64(mat_2d: np.ndarray) -> float:
    """Compute exact FP64 maximum absolute off-diagonal Pearson correlation across columns."""
    n_rows, n_cols = mat_2d.shape
    if n_cols < 2 or n_rows < 2:
        return 0.0
    means = np.empty(n_cols, dtype=np.float64)
    for j in range(n_cols):
        means[j] = float(neumaier_sum_fp64(mat_2d[:, j])) / float(n_rows)
    centered = mat_2d - means[None, :]
    cov = (centered.T @ centered) / float(n_rows - 1)
    stds = np.sqrt(np.maximum(np.diag(cov), 0.0))
    active = stds > 1e-15
    if int(np.sum(active)) < 2:
        return 0.0
    idx = np.flatnonzero(active)
    inv_s = 1.0 / stds[idx]
    corr = cov[np.ix_(idx, idx)] * np.outer(inv_s, inv_s)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 0.0)
    return float(np.max(np.abs(corr)))


def _extract_strict_scalar_int(value: Any, name: str) -> int:
    """Extract a strict scalar signed int64 (rejects bool, timedelta64, datetime64, float)."""
    if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if isinstance(value, np.ma.MaskedArray):
        raise TypeError(
            f"{name} cannot be a numpy MaskedArray (silent mask stripping is forbidden)"
        )
    if isinstance(value, np.ndarray):
        if value.size != 1 or value.ndim > 1:
            raise ValueError(f"{name} must be a scalar integer, got array shape {value.shape}")
        if value.dtype.kind not in ("i", "u"):
            raise TypeError(
                f"{name} must have integer dtype (not bool/float/timedelta/datetime), "
                f"got {value.dtype}"
            )
        if value.dtype == np.uint64 and int(value.reshape(-1)[0]) > np.iinfo(np.int64).max:
            raise ValueError(f"{name} uint64 value exceeds signed int64 max")
        return int(value.reshape(-1)[0])
    if isinstance(value, (int, np.integer)):
        v = int(value)
        if v > np.iinfo(np.int64).max or v < np.iinfo(np.int64).min:
            raise ValueError(f"{name} integer value out of signed int64 range")
        return v
    raise TypeError(f"{name} must be int, got {type(value).__name__}")


def _resolve_strict_source_row_count(
    named_values: Sequence[tuple[str, Any]],
    *,
    context: str,
) -> int:
    """Resolve explicit source row count across aliases; fail closed if missing or conflicting."""
    resolved: list[tuple[str, int]] = []
    for key_name, raw_val in named_values:
        if raw_val is not None:
            resolved.append((key_name, _extract_strict_scalar_int(raw_val, key_name)))
    if not resolved:
        raise ValueError(
            f"{context} requires explicit 'n_source_rows' / 'source_row_count' "
            "(fail-closed P1-21: cannot default source row count to retained row count)"
        )
    first_val = resolved[0][1]
    if any(v != first_val for _, v in resolved[1:]):
        detail = ", ".join(f"{k}={v}" for k, v in resolved)
        raise ValueError(f"Conflicting n_source_rows vs source_row_count on {context}: {detail}")
    return first_val


def _canonical_cell_min_start_ts_ns(
    dataset_era: str,
    market_id: MarketId,
    domain: AlphaDomain,
    canon_horizon_code: str,
) -> int:
    """Return canonical earliest legal observation timestamp (UTC ns) for a coverage cell."""
    is_intraday = is_intraday_horizon(canon_horizon_code, vocabulary="12_slot")
    if dataset_era == "dataset_1926":
        if is_intraday or domain == AlphaDomain.MICROSTRUCTURE_HAWKES_BVC:
            return INTRADAY_ERA_START_TS_NS
        return EARLIEST_VALID_TS_NS
    # dataset_2000
    if market_id == MarketId.CRYPTO_24X7:
        return CRYPTO_START_TS_NS
    if market_id == MarketId.CN_A:
        return CN_INTRADAY_START_TS_NS if is_intraday else MODERN_2000_START_TS_NS
    return MODERN_2000_START_TS_NS


def compute_empirical_evidence_from_arrays(
    *,
    dataset_era: str,
    market_id: MarketId,
    domain: AlphaDomain,
    horizon_code: str,
    features: np.ndarray,
    timestamps_ns: np.ndarray,
    label_avail_ts_ns: np.ndarray | None = None,
    n_source_rows: int | None = None,
    source_row_count: int | None = None,
    expected_min_ts_ns: int | None = None,
    expected_max_ts_ns: int | None = None,
    expected_max_label_avail_ts_ns: int | None = None,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
    rmt_method: str = "constant_residual",
    rmt_sigma2_mode: str = "fit_bulk",
    evidence_source: str = "computed_arrays",
    extra_digest_bytes: bytes | None = None,
) -> CellEmpiricalEvidence:
    """Compute an authenticated ``CellEmpiricalEvidence`` directly from real observed arrays.

    Fail-closed P1-21 guarantees:
    - Requires explicit ``label_avail_ts_ns`` (NEVER substitutes observation ``timestamps_ns``!).
    - Requires explicit ``n_source_rows`` (or alias ``source_row_count``; NEVER defaults source
      count to retained count!).
    - Enforces canonical era/market/horizon start bounds (e.g., ``>= 1992-01-01Z`` for
      ``dataset_1926`` intraday/microstructure cells) AND optional declared cell bounds
      ``[expected_min_ts_ns, expected_max_ts_ns]`` / ``expected_max_label_avail_ts_ns``.
    - Measures exact finite sample counts, off-diagonal FP64 max correlation, real RMT
      active-subspace rank (via ``rmt_mp_denoise_causal_fp64``), and binds a cryptographic
      SHA-256 + verifier HMAC digest to the raw array bytes and cell identity.
    """
    era = _parse_dataset_era_name(dataset_era)
    if not isinstance(market_id, MarketId):
        raise TypeError(f"market_id must be MarketId, got {type(market_id).__name__}")
    if not isinstance(domain, AlphaDomain):
        raise TypeError(f"domain must be AlphaDomain, got {type(domain).__name__}")
    if not isinstance(data_mode, DataMode):
        raise TypeError(f"data_mode must be DataMode, got {type(data_mode).__name__}")
    if evidence_source not in _VALID_EVIDENCE_SOURCES:
        raise ValueError(
            f"Unsupported evidence_source={evidence_source!r}; expected one of "
            f"{sorted(_VALID_EVIDENCE_SOURCES)}"
        )
    _, canon_h = _normalize_canonical_horizon_code_12(horizon_code)

    arr = _as_strict_float64_np(features, "features")
    if arr.ndim not in (2, 3):
        raise ValueError(f"features must be 2D [T, F] or 3D [T, N, F], got shape {arr.shape}")
    t_len = int(arr.shape[0])
    if t_len < 2 or arr.shape[-1] < 1:
        raise ValueError(f"features must have T >= 2 and F >= 1, got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[1] < 1:
        raise ValueError(f"3D features must have N >= 1, got shape {arr.shape}")

    ts = _validate_int64_array_strict(timestamps_ns, "timestamps_ns")
    if ts.shape != (t_len,):
        raise ValueError(f"timestamps_ns shape {ts.shape} != ({t_len},)")
    int64_min = int(np.iinfo(np.int64).min)
    if bool(np.any((ts == int64_min) | (ts == PADDING_TS_NS))):
        raise ValueError("timestamps_ns contains invalid INT64_MIN / NaT sentinel")

    if label_avail_ts_ns is None:
        raise ValueError(
            "label_avail_ts_ns is REQUIRED for empirical verification (fail-closed P1-21: "
            "cannot substitute observation timestamps_ns for missing label maturity clocks)"
        )
    lbl_ts = _validate_int64_array_strict(label_avail_ts_ns, "label_avail_ts_ns")
    if lbl_ts.shape != (t_len,):
        raise ValueError(f"label_avail_ts_ns shape {lbl_ts.shape} != ({t_len},)")
    if bool(np.any((lbl_ts == int64_min) | (lbl_ts == PADDING_TS_NS))):
        raise ValueError("label_avail_ts_ns contains invalid INT64_MIN / NaT sentinel")
    if bool(np.any(lbl_ts < ts)):
        raise ValueError("label_avail_ts_ns contains entries earlier than timestamps_ns")

    n_source_eff = _resolve_strict_source_row_count(
        [
            ("n_source_rows", n_source_rows),
            ("source_row_count", source_row_count),
        ],
        context=f"({era}, {market_id.name}, {domain.value}, {canon_h})",
    )

    obs_min = assert_utc_ns_int64(int(np.min(ts)), "observed_min_ts_ns", data_mode=data_mode)
    obs_max = assert_utc_ns_int64(int(np.max(ts)), "observed_max_ts_ns", data_mode=data_mode)
    obs_lbl = assert_utc_ns_int64(
        int(np.max(lbl_ts)), "observed_max_label_avail_ts_ns", data_mode=data_mode
    )

    # Enforce canonical era/market/horizon start bound (blocks e.g. 1980 obs on 1992 intraday!)
    canon_start = _canonical_cell_min_start_ts_ns(era, market_id, domain, canon_h)
    if obs_min < canon_start:
        raise ValueError(
            f"Empirical observed_min_ts_ns ({obs_min}) precedes canonical cell start "
            f"({canon_start}) for ({era}, {market_id.name}, {domain.value}, {canon_h})"
        )
    if expected_min_ts_ns is not None and obs_min < int(expected_min_ts_ns):
        raise ValueError(
            f"Empirical observed_min_ts_ns ({obs_min}) precedes cell declared min_ts_ns "
            f"({int(expected_min_ts_ns)}) for ({era}, {market_id.name}, {domain.value}, {canon_h})"
        )
    if expected_max_ts_ns is not None and obs_max > int(expected_max_ts_ns):
        raise ValueError(
            f"Empirical observed_max_ts_ns ({obs_max}) exceeds cell declared max_ts_ns "
            f"({int(expected_max_ts_ns)}) for ({era}, {market_id.name}, {domain.value}, {canon_h})"
        )
    if expected_max_label_avail_ts_ns is not None and obs_lbl > int(expected_max_label_avail_ts_ns):
        raise ValueError(
            f"Empirical observed_max_label_avail_ts_ns ({obs_lbl}) exceeds cell declared "
            f"max_label_avail_ts_ns ({int(expected_max_label_avail_ts_ns)}) for "
            f"({era}, {market_id.name}, {domain.value}, {canon_h})"
        )

    n_retained_rows = t_len
    if n_source_eff < n_retained_rows:
        raise ValueError(
            f"n_source_rows ({n_source_eff}) cannot be smaller than retained rows "
            f"({n_retained_rows})"
        )

    finite_obs_mask = np.all(np.isfinite(arr), axis=-1)
    n_observations = int(np.sum(finite_obs_mask))

    # Flatten to 2D observation matrix [M, F] for exact pairwise correlation & RMT rank analysis
    mat_feat = arr if arr.ndim == 2 else arr.reshape(-1, arr.shape[2])
    mat_feat_fin = mat_feat[np.all(np.isfinite(mat_feat), axis=1)]
    measured_corr = _compute_max_offdiag_corr_fp64(mat_feat_fin)

    # For RMT active-subspace rank, evaluate over features (or assets if 3D single-feature panel)
    if arr.ndim == 3 and arr.shape[2] == 1 and arr.shape[1] >= 2:
        mat_rmt = arr[:, :, 0]
    else:
        mat_rmt = mat_feat
    mat_rmt_fin = mat_rmt[np.all(np.isfinite(mat_rmt), axis=1)]
    if mat_rmt_fin.shape[0] >= 3 and mat_rmt_fin.shape[1] >= 1:
        rmt_res = rmt_mp_denoise_causal_fp64(
            mat_rmt_fin,
            method=rmt_method,
            sigma2_mode=rmt_sigma2_mode,
        )
        rmt_active_assets = int(rmt_res.n_active_assets)
        rmt_active_rank = int(rmt_res.active_subspace_rank)
    else:
        rmt_active_assets = 0
        rmt_active_rank = 0

    # Cryptographic digest over raw little-endian observed arrays + cell identity
    hasher = hashlib.sha256()
    hasher.update(f"v15-src|{era}|{int(market_id)}|{domain.value}|{canon_h}|{arr.shape}|".encode())
    hasher.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    hasher.update(np.ascontiguousarray(ts, dtype="<i8").tobytes())
    hasher.update(np.ascontiguousarray(lbl_ts, dtype="<i8").tobytes())
    if extra_digest_bytes is not None:
        hasher.update(extra_digest_bytes)
    source_data_sha = hasher.hexdigest()

    evidence_sha = _compute_canonical_evidence_sha256(
        dataset_era=era,
        market_id=market_id,
        domain=domain,
        horizon_code=canon_h,
        n_observations=n_observations,
        n_source_rows=n_source_eff,
        n_retained_rows=n_retained_rows,
        observed_min_ts_ns=obs_min,
        observed_max_ts_ns=obs_max,
        observed_max_label_avail_ts_ns=obs_lbl,
        measured_max_pairwise_corr=measured_corr,
        rmt_active_rank=rmt_active_rank,
        rmt_active_assets=rmt_active_assets,
        source_data_sha256=source_data_sha,
        evidence_source=evidence_source,
    )
    verifier_tag = _compute_verifier_hmac_tag(
        dataset_era=era,
        market_id=market_id,
        domain=domain,
        horizon_code=canon_h,
        source_data_sha256=source_data_sha,
        evidence_sha256=evidence_sha,
        evidence_source=evidence_source,
    )

    return CellEmpiricalEvidence(
        n_observations=n_observations,
        n_source_rows=n_source_eff,
        n_retained_rows=n_retained_rows,
        observed_min_ts_ns=obs_min,
        observed_max_ts_ns=obs_max,
        observed_max_label_avail_ts_ns=obs_lbl,
        measured_max_pairwise_corr=measured_corr,
        rmt_active_rank=rmt_active_rank,
        rmt_active_assets=rmt_active_assets,
        evidence_sha256=evidence_sha,
        dataset_era=era,
        market_id=market_id,
        domain=domain,
        horizon_code=canon_h,
        source_data_sha256=source_data_sha,
        evidence_source=evidence_source,
        _verifier_tag=verifier_tag,
    )


@dataclass(frozen=True, slots=True)
class PatternCoverageEntry:
    """Single auditable coverage cell ``(dataset_era, market_id, domain, horizon_code)``.

    Explicitly separates static schema registration (``CoverageEvidenceStatus.SCHEMA_ONLY``)
    from empirically verified cells backed by ``CellEmpiricalEvidence``.
    """

    dataset_era: str
    market_id: MarketId
    domain: AlphaDomain
    horizon_code: str
    feature_names: tuple[str, ...]
    min_ts_ns: int
    max_ts_ns: int
    max_public_avail_ts_ns: int
    max_label_avail_ts_ns: int
    pre_1992_presence: EraTag
    post_1992_presence: EraTag
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    min_publication_lag_ns: int = 0
    evidence_status: CoverageEvidenceStatus = CoverageEvidenceStatus.SCHEMA_ONLY
    max_pairwise_corr: float | None = None
    fm8_isolated: bool = True
    non_redundant_verified: bool = False
    empirical_evidence: CellEmpiricalEvidence | None = None

    def __post_init__(self) -> None:
        era = _parse_dataset_era_name(self.dataset_era)
        object.__setattr__(self, "dataset_era", era)
        if not isinstance(self.market_id, MarketId):
            raise TypeError(f"market_id must be MarketId, got {type(self.market_id).__name__}")
        if not isinstance(self.domain, AlphaDomain):
            raise TypeError(f"domain must be AlphaDomain, got {type(self.domain).__name__}")
        # Normalize ALL horizon aliases ("H_1MIN"->"H_1M", "H_7D"->"H_1W") via contracts!
        is_intraday_horizon_flag, canon_code = _normalize_canonical_horizon_code_12(
            self.horizon_code
        )
        object.__setattr__(self, "horizon_code", canon_code)
        if not isinstance(self.pre_1992_presence, EraTag) or not isinstance(
            self.post_1992_presence, EraTag
        ):
            raise TypeError("pre_1992_presence and post_1992_presence must be EraTag")
        if not isinstance(self.data_mode, DataMode):
            raise TypeError("data_mode must be DataMode")
        if not isinstance(self.evidence_status, CoverageEvidenceStatus):
            raise TypeError(
                "evidence_status must be CoverageEvidenceStatus, "
                f"got {type(self.evidence_status).__name__}"
            )

        # Strict signed int64 timestamp & Mode A (< 2024-01-01T00:00:00Z) seal enforcement
        min_t = assert_utc_ns_int64(self.min_ts_ns, "min_ts_ns", data_mode=self.data_mode)
        max_t = assert_utc_ns_int64(self.max_ts_ns, "max_ts_ns", data_mode=self.data_mode)
        pub_t = assert_utc_ns_int64(
            self.max_public_avail_ts_ns, "max_public_avail_ts_ns", data_mode=self.data_mode
        )
        lbl_t = assert_utc_ns_int64(
            self.max_label_avail_ts_ns, "max_label_avail_ts_ns", data_mode=self.data_mode
        )
        if min_t > max_t:
            raise ValueError(f"min_ts_ns ({min_t}) > max_ts_ns ({max_t})")
        if pub_t > max_t:
            raise ValueError(
                f"PIT violation: max_public_avail_ts_ns ({pub_t}) > max_ts_ns ({max_t})"
            )
        if lbl_t < max_t:
            raise ValueError(f"max_label_avail_ts_ns ({lbl_t}) < max_ts_ns ({max_t})")

        # Dataset era boundary & market legality (checked against canonical contract is_intraday!)
        if era == "dataset_1926":
            if self.market_id != MarketId.US_EQ:
                raise ValueError(
                    f"dataset_1926 allows only MarketId.US_EQ, got {self.market_id.name}"
                )
            if is_intraday_horizon_flag:
                if self.pre_1992_presence != EraTag.ERA_ABSENT:
                    raise ValueError(
                        f"dataset_1926 intraday horizon {self.horizon_code} MUST have "
                        f"pre_1992_presence == EraTag.ERA_ABSENT (-1), "
                        f"got {self.pre_1992_presence.name}"
                    )
        else:  # dataset_2000
            if min_t < MODERN_2000_START_TS_NS:
                raise ValueError(
                    f"dataset_2000 entry has min_ts_ns={min_t} < 2000-01-01Z "
                    f"({MODERN_2000_START_TS_NS})"
                )
            if self.pre_1992_presence != EraTag.ERA_ABSENT:
                raise ValueError(
                    "dataset_2000 starts in 2000; pre_1992_presence must be EraTag.ERA_ABSENT (-1)"
                )

        if not self.fm8_isolated:
            raise ValueError("FM-8 single-market isolation is mandatory (fm8_isolated=True)")
        if not self.feature_names or any(not str(fn).strip() for fn in self.feature_names):
            raise ValueError("feature_names must contain at least one non-empty feature name")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError(f"Duplicate feature names within entry: {self.feature_names}")
        if self.min_publication_lag_ns < 0:
            raise ValueError("min_publication_lag_ns must be >= 0")

        # Strict schema vs empirical evidence consistency
        if self.evidence_status == CoverageEvidenceStatus.SCHEMA_ONLY:
            if self.empirical_evidence is not None:
                raise ValueError(
                    "SCHEMA_ONLY entry cannot carry empirical_evidence; "
                    "use CoverageEvidenceStatus.EMPIRICAL_VERIFIED"
                )
            if self.non_redundant_verified:
                raise ValueError(
                    "SCHEMA_ONLY entry cannot set non_redundant_verified=True without "
                    "attached CellEmpiricalEvidence"
                )
            if self.max_pairwise_corr is not None and (
                not math.isfinite(self.max_pairwise_corr)
                or not (0.0 <= self.max_pairwise_corr <= 1.0)
            ):
                raise ValueError(
                    f"max_pairwise_corr must be in [0, 1], got {self.max_pairwise_corr}"
                )
        else:  # EMPIRICAL_VERIFIED
            if self.empirical_evidence is None:
                raise ValueError(
                    "EMPIRICAL_VERIFIED entry requires a CellEmpiricalEvidence receipt"
                )
            ev = self.empirical_evidence
            expected_key = (era, self.market_id, self.domain, canon_code)
            if not ev.is_verifier_authenticated(expected_key=expected_key):
                raise ValueError(
                    f"Unauthenticated or cell-mismatched CellEmpiricalEvidence on {expected_key}: "
                    "empirical receipts MUST be produced via "
                    "compute_empirical_evidence_from_arrays() or verify_empirical_coverage()"
                )
            obs_min = assert_utc_ns_int64(
                ev.observed_min_ts_ns, "observed_min_ts_ns", data_mode=self.data_mode
            )
            obs_max = assert_utc_ns_int64(
                ev.observed_max_ts_ns, "observed_max_ts_ns", data_mode=self.data_mode
            )
            obs_lbl = assert_utc_ns_int64(
                ev.observed_max_label_avail_ts_ns,
                "observed_max_label_avail_ts_ns",
                data_mode=self.data_mode,
            )
            if obs_min > obs_max or obs_lbl < obs_max:
                raise ValueError(
                    f"Invalid empirical timestamp bounds: min={obs_min}, max={obs_max}, "
                    f"label_avail={obs_lbl}"
                )
            canon_start = _canonical_cell_min_start_ts_ns(
                era, self.market_id, self.domain, canon_code
            )
            if obs_min < canon_start:
                raise ValueError(
                    f"Empirical observed_min_ts_ns ({obs_min}) precedes canonical cell start "
                    f"({canon_start}) on {expected_key}"
                )
            if obs_min < min_t:
                raise ValueError(
                    f"Empirical observed_min_ts_ns ({obs_min}) precedes cell declared "
                    f"min_ts_ns ({min_t}) on {expected_key}"
                )
            if obs_max > max_t:
                raise ValueError(
                    f"Empirical observed_max_ts_ns ({obs_max}) exceeds cell declared "
                    f"max_ts_ns ({max_t}) on {expected_key}"
                )
            if obs_lbl > lbl_t:
                raise ValueError(
                    f"Empirical observed_max_label_avail_ts_ns ({obs_lbl}) exceeds cell "
                    f"declared max_label_avail_ts_ns ({lbl_t}) on {expected_key}"
                )
            if self.max_pairwise_corr is None:
                object.__setattr__(self, "max_pairwise_corr", ev.measured_max_pairwise_corr)
            elif abs(self.max_pairwise_corr - ev.measured_max_pairwise_corr) > 1e-12:
                raise ValueError(
                    f"max_pairwise_corr ({self.max_pairwise_corr}) disagrees with "
                    f"empirical_evidence.measured_max_pairwise_corr "
                    f"({ev.measured_max_pairwise_corr})"
                )

        # Shiller CAPE +4M lag enforcement whenever a shiller/cape feature appears
        has_shiller = any(
            ("shiller" in fn.lower() or "cape" in fn.lower()) for fn in self.feature_names
        )
        if has_shiller and self.min_publication_lag_ns < SHILLER_CAPE_MIN_LAG_NS:
            raise ValueError(
                f"Shiller/CAPE macro feature requires min_publication_lag_ns >= +4M "
                f"({SHILLER_CAPE_MIN_LAG_NS} ns), got {self.min_publication_lag_ns}"
            )


@dataclass(frozen=True)
class PatternCoverageAuditReport:
    """Immutable audit receipt from ``DualDatasetPatternCoverageMatrix.validate()``."""

    passed: bool
    schema_passed: bool
    empirical_passed: bool
    evidence_status_summary: str
    data_mode: DataMode
    n_entries: int
    n_empirical_verified_cells: int
    n_schema_only_cells: int
    n_domains: int
    n_horizons: int
    n_datasets: int
    dataset_1926_cells_covered: int
    dataset_2000_cells_covered: int
    dataset_2000_markets_covered: tuple[str, ...]
    pre_1992_intraday_era_absent_honest: bool
    shiller_4m_lag_verified: bool
    orthogonal_domains_verified: bool
    mode_a_seal_verified: bool
    zero_downsampling_enforced: bool | None
    full_rank_rmt_preserved: bool | None
    violations: tuple[str, ...]
    empirical_violations: tuple[str, ...]
    schema_sha256: str


# Canonical orthogonal feature templates per domain (distinct prefixes => guaranteed orthogonality)
_CANONICAL_DOMAIN_FEATURES: Mapping[AlphaDomain, tuple[str, ...]] = {
    AlphaDomain.PRICE_MOMENTUM_REVERSION: (
        "pmr_ffd_min_d_logpx",
        "pmr_causal_mom_ret",
        "pmr_short_term_rev_hampel",
    ),
    AlphaDomain.MICROSTRUCTURE_HAWKES_BVC: (
        "micro_1m_prefix_traj_v3",
        "micro_hawkes_orderflow_intensity",
        "micro_bvc_signed_imbalance",
        "micro_roll_bounce_spread",
    ),
    AlphaDomain.VOLATILITY_ROUGHVOL_JUMPS_VRP: (
        "vol_yang_zhang_causal",
        "vol_rough_hurst_h_t",
        "vol_bipower_jump_ratio",
        "vol_vrp_iv_minus_rv",
    ),
    AlphaDomain.CROSS_SECTIONAL_LOO_RMT_BREADTH: (
        "xs_loo_ex_i_mkt_sector_ret",
        "xs_rmt_mp_absorption_ratio",
        "xs_breadth_rana_mcclellan",
        "xs_lead_lag_svd_turbulence",
    ),
    AlphaDomain.MACRO_PIT_ALFRED_CREDIT_SHILLER: (
        "macro_alfred_pit_yc_slope",
        "macro_credit_hy_ig_spread_pit",
        "macro_shiller_cape_lag4m",
    ),
    AlphaDomain.CORP_ACTION_DELIST_EARNINGS_QM: (
        "corp_delist_p_ruin_hazard",
        "corp_action_split_div_adj_factor",
        "corp_earnings_sue_pit",
        "corp_quantmind_news_carry",
    ),
    AlphaDomain.EVENT_CALENDARS_KNOWN_ADVANCE: (
        "cal_fomc_cpi_nfp_countdown",
        "cal_opex_turn_of_month_flag",
        "cal_session_t1_funding_reset",
    ),
}


class DualDatasetPatternCoverageMatrix:
    """Auditable 7-Domain x 12-Horizon x Dual-Dataset (``1926`` & ``2000``) coverage contract.

    Separates static schema completeness (``SCHEMA_ONLY``) from empirical certification
    (``EMPIRICAL_VERIFIED`` backed by per-cell ``CellEmpiricalEvidence`` counts, observed date
    and maturity bounds, measured pairwise correlations, and RMT rank/zero-downsampling receipts).
    """

    def __init__(
        self,
        entries: Sequence[PatternCoverageEntry],
        *,
        data_mode: DataMode = DataMode.MODE_A_PRE2024,
        max_allowed_corr: float = 0.70,
    ) -> None:
        if not isinstance(data_mode, DataMode):
            raise TypeError(f"data_mode must be DataMode, got {type(data_mode).__name__}")
        if not (0.0 < max_allowed_corr <= 1.0):
            raise ValueError(f"max_allowed_corr must be in (0, 1], got {max_allowed_corr}")
        self.data_mode = data_mode
        self.max_allowed_corr = float(max_allowed_corr)
        self.entries: tuple[PatternCoverageEntry, ...] = tuple(entries)

        # Fail-closed Mode A seal check across every entry on construction
        if self.data_mode == DataMode.MODE_A_PRE2024:
            for ent in self.entries:
                if ent.data_mode != DataMode.MODE_A_PRE2024:
                    raise SealViolationError(
                        f"Matrix is MODE_A_PRE2024 but entry ({ent.dataset_era}, "
                        f"{ent.market_id.name}, {ent.domain.value}, {ent.horizon_code}) "
                        f"has data_mode={ent.data_mode.name}"
                    )
                for ts_name, ts_val in (
                    ("min_ts_ns", ent.min_ts_ns),
                    ("max_ts_ns", ent.max_ts_ns),
                    ("max_public_avail_ts_ns", ent.max_public_avail_ts_ns),
                    ("max_label_avail_ts_ns", ent.max_label_avail_ts_ns),
                ):
                    if ts_val >= SEAL_CUTOFF_TS_NS:
                        raise SealViolationError(
                            f"MODE_A_PRE2024 seal violation: {ts_name}={ts_val} >= "
                            f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
                        )

    @classmethod
    def build_canonical_v15(
        cls,
        *,
        data_mode: DataMode = DataMode.MODE_A_PRE2024,
        max_ts_ns: int | None = None,
    ) -> DualDatasetPatternCoverageMatrix:
        """Construct the canonical V15 7-domain x 12-horizon x dual-dataset SCHEMA contract.

        All cells start honestly tagged ``CoverageEvidenceStatus.SCHEMA_ONLY`` with
        ``max_pairwise_corr=None`` and ``non_redundant_verified=False`` (zero fabricated
        empirical numbers!). Attach real cell-level receipts via ``with_empirical_evidence(...)``
        to obtain ``empirical_passed=True``.
        """
        default_max_ts = SEAL_CUTOFF_TS_NS - 2 * NS_PER_DAY
        max_t = default_max_ts if max_ts_ns is None else int(max_ts_ns)
        if data_mode == DataMode.MODE_A_PRE2024 and max_t >= SEAL_CUTOFF_TS_NS:
            raise SealViolationError(
                f"build_canonical_v15 Mode A violation: max_ts_ns={max_t} >= {SEAL_CUTOFF_TS_NS}"
            )
        lbl_max_t = (
            min(max_t + NS_PER_DAY, SEAL_CUTOFF_TS_NS - 1)
            if data_mode == DataMode.MODE_A_PRE2024
            else (max_t + NS_PER_DAY)
        )

        entries: list[PatternCoverageEntry] = []

        # 1) dataset_1926 (US_EQ: 1926 -> 2023, honest ERA_ABSENT=-1 pre-1992 intraday!)
        for domain in ALL_7_ALPHA_DOMAINS:
            base_feats = _CANONICAL_DOMAIN_FEATURES[domain]
            min_lag = (
                SHILLER_CAPE_MIN_LAG_NS
                if domain == AlphaDomain.MACRO_PIT_ALFRED_CREDIT_SHILLER
                else 0
            )
            for h_code in CANONICAL_12_HORIZON_CODES:
                is_intraday = h_code in _INTRADAY_6_HORIZON_CODES
                pre92 = (
                    EraTag.ERA_ABSENT
                    if (is_intraday or domain == AlphaDomain.MICROSTRUCTURE_HAWKES_BVC)
                    else EraTag.FRESH
                )
                min_t = (
                    INTRADAY_ERA_START_TS_NS if pre92 == EraTag.ERA_ABSENT else EARLIEST_VALID_TS_NS
                )
                feats = tuple(f"{fn}__{h_code.lower()}" for fn in base_feats)
                entries.append(
                    PatternCoverageEntry(
                        dataset_era="dataset_1926",
                        market_id=MarketId.US_EQ,
                        domain=domain,
                        horizon_code=h_code,
                        feature_names=feats,
                        min_ts_ns=min_t,
                        max_ts_ns=max_t,
                        max_public_avail_ts_ns=max_t,
                        max_label_avail_ts_ns=lbl_max_t,
                        pre_1992_presence=pre92,
                        post_1992_presence=EraTag.FRESH,
                        data_mode=data_mode,
                        min_publication_lag_ns=min_lag,
                        evidence_status=CoverageEvidenceStatus.SCHEMA_ONLY,
                        max_pairwise_corr=None,
                        fm8_isolated=True,
                        non_redundant_verified=False,
                        empirical_evidence=None,
                    )
                )

        # 2) dataset_2000 (US_EQ + CN_A + CRYPTO_24X7, hard FM-8 single-market isolation)
        market_starts: tuple[tuple[MarketId, int, int], ...] = (
            (MarketId.US_EQ, MODERN_2000_START_TS_NS, MODERN_2000_START_TS_NS),
            (MarketId.CN_A, MODERN_2000_START_TS_NS, CN_INTRADAY_START_TS_NS),
            (MarketId.CRYPTO_24X7, CRYPTO_START_TS_NS, CRYPTO_START_TS_NS),
        )
        for mkt, mkt_daily_start, mkt_intra_start in market_starts:
            for domain in ALL_7_ALPHA_DOMAINS:
                base_feats = _CANONICAL_DOMAIN_FEATURES[domain]
                min_lag = (
                    SHILLER_CAPE_MIN_LAG_NS
                    if domain == AlphaDomain.MACRO_PIT_ALFRED_CREDIT_SHILLER
                    else 0
                )
                for h_code in CANONICAL_12_HORIZON_CODES:
                    is_intraday = h_code in _INTRADAY_6_HORIZON_CODES
                    min_t = mkt_intra_start if is_intraday else mkt_daily_start
                    feats = tuple(f"{fn}__{h_code.lower()}" for fn in base_feats)
                    entries.append(
                        PatternCoverageEntry(
                            dataset_era="dataset_2000",
                            market_id=mkt,
                            domain=domain,
                            horizon_code=h_code,
                            feature_names=feats,
                            min_ts_ns=min_t,
                            max_ts_ns=max_t,
                            max_public_avail_ts_ns=max_t,
                            max_label_avail_ts_ns=lbl_max_t,
                            pre_1992_presence=EraTag.ERA_ABSENT,
                            post_1992_presence=EraTag.FRESH,
                            data_mode=data_mode,
                            min_publication_lag_ns=min_lag,
                            evidence_status=CoverageEvidenceStatus.SCHEMA_ONLY,
                            max_pairwise_corr=None,
                            fm8_isolated=True,
                            non_redundant_verified=False,
                            empirical_evidence=None,
                        )
                    )

        return cls(entries, data_mode=data_mode)

    def with_empirical_evidence(
        self,
        evidence_by_key: Mapping[tuple[str, MarketId, AlphaDomain, str], CellEmpiricalEvidence],
    ) -> DualDatasetPatternCoverageMatrix:
        """Return a new matrix upgrading matching cells from ``SCHEMA_ONLY`` to empirical."""
        norm_map: dict[tuple[str, MarketId, AlphaDomain, str], CellEmpiricalEvidence] = {}
        for (era_k, mkt_k, dom_k, h_k), ev in evidence_by_key.items():
            _, canon_h = _normalize_canonical_horizon_code_12(h_k)
            norm_key = (_parse_dataset_era_name(era_k), mkt_k, dom_k, canon_h)
            if norm_key in norm_map:
                raise ValueError(
                    f"Duplicate canonical coverage cell key {norm_key} in evidence_by_key "
                    f"(alias collision from ({era_k!r}, {mkt_k!r}, {dom_k!r}, {h_k!r}))"
                )
            norm_map[norm_key] = ev

        upgraded: list[PatternCoverageEntry] = []
        for ent in self.entries:
            key = (ent.dataset_era, ent.market_id, ent.domain, ent.horizon_code)
            ev = norm_map.get(key)
            if ev is None:
                upgraded.append(ent)
                continue
            upgraded.append(
                PatternCoverageEntry(
                    dataset_era=ent.dataset_era,
                    market_id=ent.market_id,
                    domain=ent.domain,
                    horizon_code=ent.horizon_code,
                    feature_names=ent.feature_names,
                    min_ts_ns=ent.min_ts_ns,
                    max_ts_ns=ent.max_ts_ns,
                    max_public_avail_ts_ns=ent.max_public_avail_ts_ns,
                    max_label_avail_ts_ns=ent.max_label_avail_ts_ns,
                    pre_1992_presence=ent.pre_1992_presence,
                    post_1992_presence=ent.post_1992_presence,
                    data_mode=ent.data_mode,
                    min_publication_lag_ns=ent.min_publication_lag_ns,
                    evidence_status=CoverageEvidenceStatus.EMPIRICAL_VERIFIED,
                    max_pairwise_corr=ev.measured_max_pairwise_corr,
                    fm8_isolated=ent.fm8_isolated,
                    non_redundant_verified=bool(
                        ev.measured_max_pairwise_corr <= self.max_allowed_corr
                    ),
                    empirical_evidence=ev,
                )
            )
        return DualDatasetPatternCoverageMatrix(
            upgraded, data_mode=self.data_mode, max_allowed_corr=self.max_allowed_corr
        )

    def validate(
        self,
        *,
        require_empirical: bool = False,
        raise_on_failure: bool = False,
    ) -> PatternCoverageAuditReport:
        """Audit schema completeness AND (strictly from real receipts) empirical verification."""
        schema_violations: list[str] = []
        empirical_violations: list[str] = []
        seen_keys: set[tuple[str, MarketId, AlphaDomain, str]] = set()
        cells_1926: set[tuple[AlphaDomain, str]] = set()
        cells_2000: set[tuple[MarketId, AlphaDomain, str]] = set()
        markets_2000: set[MarketId] = set()
        feature_to_domain: dict[str, AlphaDomain] = {}

        pre92_honest = True
        shiller_ok = False
        orthogonal_ok = True
        mode_a_ok = True
        n_emp = 0
        n_schema_only = 0
        all_zero_ds = True
        all_full_rank = True

        for ent in self.entries:
            key = (ent.dataset_era, ent.market_id, ent.domain, ent.horizon_code)
            if key in seen_keys:
                schema_violations.append(
                    f"Duplicate coverage cell: {ent.dataset_era}/{ent.market_id.name}/"
                    f"{ent.domain.value}/{ent.horizon_code}"
                )
            seen_keys.add(key)

            if self.data_mode == DataMode.MODE_A_PRE2024:
                if (
                    ent.max_ts_ns >= SEAL_CUTOFF_TS_NS
                    or ent.max_public_avail_ts_ns >= SEAL_CUTOFF_TS_NS
                    or ent.max_label_avail_ts_ns >= SEAL_CUTOFF_TS_NS
                ):
                    mode_a_ok = False
                    schema_violations.append(f"Mode A seal violation on {key}")

            if ent.evidence_status == CoverageEvidenceStatus.EMPIRICAL_VERIFIED:
                n_emp += 1
                ev = ent.empirical_evidence
                if ev is None:
                    raise RuntimeError(f"EMPIRICAL_VERIFIED entry {key} missing empirical_evidence")
                if not ev.is_verifier_authenticated(expected_key=key):
                    empirical_violations.append(
                        f"Unauthenticated or tampered empirical evidence on {key}"
                    )
                if ev.n_observations < 1:
                    empirical_violations.append(f"Zero empirical observations on {key}")
                if not ev.zero_downsampling_verified:
                    all_zero_ds = False
                    empirical_violations.append(
                        f"Downsampling detected on {key}: "
                        f"retained={ev.n_retained_rows} < source={ev.n_source_rows}"
                    )
                if not ev.full_rank_rmt_preserved:
                    all_full_rank = False
                    empirical_violations.append(
                        f"RMT rank drop on {key}: rank={ev.rmt_active_rank} != "
                        f"active_assets={ev.rmt_active_assets}"
                    )
                if not ent.non_redundant_verified or (
                    ev.measured_max_pairwise_corr > self.max_allowed_corr
                ):
                    empirical_violations.append(
                        f"Redundancy exceeded on {key}: "
                        f"measured_max_pairwise_corr={ev.measured_max_pairwise_corr:.4f} "
                        f"> {self.max_allowed_corr:.4f}"
                    )
                if self.data_mode == DataMode.MODE_A_PRE2024 and (
                    ev.observed_max_ts_ns >= SEAL_CUTOFF_TS_NS
                    or ev.observed_max_label_avail_ts_ns >= SEAL_CUTOFF_TS_NS
                ):
                    mode_a_ok = False
                    empirical_violations.append(f"Empirical Mode A seal violation on {key}")
                canon_start = _canonical_cell_min_start_ts_ns(
                    ent.dataset_era, ent.market_id, ent.domain, ent.horizon_code
                )
                if ev.observed_min_ts_ns < max(ent.min_ts_ns, canon_start):
                    empirical_violations.append(
                        f"Empirical observed_min_ts_ns ({ev.observed_min_ts_ns}) precedes cell "
                        f"start ({max(ent.min_ts_ns, canon_start)}) on {key}"
                    )
                if ev.observed_max_ts_ns > ent.max_ts_ns:
                    empirical_violations.append(
                        f"Empirical observed_max_ts_ns ({ev.observed_max_ts_ns}) exceeds cell "
                        f"max_ts_ns ({ent.max_ts_ns}) on {key}"
                    )
                if ev.observed_max_label_avail_ts_ns > ent.max_label_avail_ts_ns:
                    empirical_violations.append(
                        f"Empirical observed_max_label_avail_ts_ns "
                        f"({ev.observed_max_label_avail_ts_ns}) exceeds cell "
                        f"max_label_avail_ts_ns ({ent.max_label_avail_ts_ns}) on {key}"
                    )
            else:
                n_schema_only += 1
                empirical_violations.append(f"Cell is SCHEMA_ONLY (no empirical receipt): {key}")

            # Domain orthogonality: no feature name may belong to two distinct domains
            for fn in ent.feature_names:
                prev_dom = feature_to_domain.get(fn)
                if prev_dom is not None and prev_dom != ent.domain:
                    orthogonal_ok = False
                    schema_violations.append(
                        f"Cross-domain feature collision on {fn!r}: "
                        f"{prev_dom.value} vs {ent.domain.value}"
                    )
                else:
                    feature_to_domain[fn] = ent.domain
                if ("shiller" in fn.lower() or "cape" in fn.lower()) and (
                    ent.min_publication_lag_ns >= SHILLER_CAPE_MIN_LAG_NS
                ):
                    shiller_ok = True

            if ent.dataset_era == "dataset_1926":
                cells_1926.add((ent.domain, ent.horizon_code))
                if ent.horizon_code in _INTRADAY_6_HORIZON_CODES and (
                    int(ent.pre_1992_presence) != ERA_ABSENT
                ):
                    pre92_honest = False
                    schema_violations.append(
                        f"Pre-1992 intraday honesty violation on {key}: "
                        f"expected ERA_ABSENT (-1), got {int(ent.pre_1992_presence)}"
                    )
            else:
                markets_2000.add(ent.market_id)
                cells_2000.add((ent.market_id, ent.domain, ent.horizon_code))

        # Check complete 7 domains x 12 horizons coverage on dataset_1926
        for dom in ALL_7_ALPHA_DOMAINS:
            for h_code in CANONICAL_12_HORIZON_CODES:
                if (dom, h_code) not in cells_1926:
                    schema_violations.append(f"Missing dataset_1926 cell: ({dom.value}, {h_code})")

        # Check ALL 3 markets x 7 domains x 12 horizons coverage on dataset_2000
        missing_mkts = _REQUIRED_2000_MARKETS - markets_2000
        for mkt in sorted(missing_mkts, key=int):
            schema_violations.append(f"Missing required dataset_2000 market: {mkt.name}")
        for mkt in sorted(_REQUIRED_2000_MARKETS, key=int):
            for dom in ALL_7_ALPHA_DOMAINS:
                for h_code in CANONICAL_12_HORIZON_CODES:
                    if (mkt, dom, h_code) not in cells_2000:
                        schema_violations.append(
                            f"Missing dataset_2000 cell: ({mkt.name}, {dom.value}, {h_code})"
                        )

        if not shiller_ok:
            schema_violations.append("Missing verified Shiller CAPE +4M lagged macro feature")

        canonical_payload = [
            {
                "dataset_era": e.dataset_era,
                "market_id": int(e.market_id),
                "domain": e.domain.value,
                "horizon_code": e.horizon_code,
                "feature_names": list(e.feature_names),
                "min_ts_ns": e.min_ts_ns,
                "max_ts_ns": e.max_ts_ns,
                "pre_1992_presence": int(e.pre_1992_presence),
                "post_1992_presence": int(e.post_1992_presence),
                "min_publication_lag_ns": e.min_publication_lag_ns,
                "evidence_status": e.evidence_status.value,
                "evidence_sha256": (
                    None if e.empirical_evidence is None else e.empirical_evidence.evidence_sha256
                ),
            }
            for e in self.entries
        ]
        schema_sha = hashlib.sha256(
            json.dumps(
                canonical_payload, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        ).hexdigest()

        all_cells_empirical = len(self.entries) > 0 and n_emp == len(self.entries)
        if all_cells_empirical:
            ev_summary = CoverageEvidenceStatus.EMPIRICAL_VERIFIED.value
        elif n_emp == 0:
            ev_summary = CoverageEvidenceStatus.SCHEMA_ONLY.value
        else:
            ev_summary = "PARTIAL_EMPIRICAL"

        schema_ok = len(schema_violations) == 0
        emp_ok = schema_ok and all_cells_empirical and (len(empirical_violations) == 0)
        overall_passed = emp_ok if require_empirical else schema_ok
        combined_violations = (
            tuple(schema_violations + empirical_violations)
            if require_empirical
            else tuple(schema_violations)
        )

        report = PatternCoverageAuditReport(
            passed=overall_passed,
            schema_passed=schema_ok,
            empirical_passed=emp_ok,
            evidence_status_summary=ev_summary,
            data_mode=self.data_mode,
            n_entries=len(self.entries),
            n_empirical_verified_cells=n_emp,
            n_schema_only_cells=n_schema_only,
            n_domains=len(ALL_7_ALPHA_DOMAINS),
            n_horizons=len(CANONICAL_12_HORIZON_CODES),
            n_datasets=len(_CANONICAL_ERA_DATASETS),
            dataset_1926_cells_covered=len(cells_1926),
            dataset_2000_cells_covered=len(cells_2000),
            dataset_2000_markets_covered=tuple(m.name for m in sorted(markets_2000, key=int)),
            pre_1992_intraday_era_absent_honest=pre92_honest,
            shiller_4m_lag_verified=shiller_ok,
            orthogonal_domains_verified=orthogonal_ok,
            mode_a_seal_verified=mode_a_ok,
            zero_downsampling_enforced=all_zero_ds if all_cells_empirical else None,
            full_rank_rmt_preserved=all_full_rank if all_cells_empirical else None,
            violations=combined_violations,
            empirical_violations=tuple(empirical_violations),
            schema_sha256=schema_sha,
        )
        if raise_on_failure and not report.passed:
            raise ValueError(
                f"DualDatasetPatternCoverageMatrix validation failed "
                f"({len(combined_violations)} violations, require_empirical={require_empirical}): "
                f"{'; '.join(combined_violations[:5])}"
            )
        return report

    def verify_empirical_coverage(
        self,
        cell_observations: Mapping[
            tuple[str, MarketId, AlphaDomain, str],
            Mapping[str, Any] | CellEmpiricalEvidence,
        ],
        *,
        rmt_method: str = "constant_residual",
        rmt_sigma2_mode: str = "fit_bulk",
        raise_on_failure: bool = False,
    ) -> tuple[DualDatasetPatternCoverageMatrix, PatternCoverageAuditReport]:
        """Compute authenticated empirical receipts from real arrays/manifests & validate."""
        return verify_empirical_coverage(
            self,
            cell_observations,
            rmt_method=rmt_method,
            rmt_sigma2_mode=rmt_sigma2_mode,
            raise_on_failure=raise_on_failure,
        )

    def to_dict(self, *, require_empirical: bool = False) -> dict[str, Any]:
        """Serialize coverage matrix audit summary deterministically."""
        rep = self.validate(require_empirical=require_empirical, raise_on_failure=False)
        return {
            "passed": rep.passed,
            "schema_passed": rep.schema_passed,
            "empirical_passed": rep.empirical_passed,
            "evidence_status_summary": rep.evidence_status_summary,
            "data_mode": rep.data_mode.name,
            "n_entries": rep.n_entries,
            "n_empirical_verified_cells": rep.n_empirical_verified_cells,
            "n_schema_only_cells": rep.n_schema_only_cells,
            "n_domains": rep.n_domains,
            "n_horizons": rep.n_horizons,
            "n_datasets": rep.n_datasets,
            "dataset_1926_cells_covered": rep.dataset_1926_cells_covered,
            "dataset_2000_cells_covered": rep.dataset_2000_cells_covered,
            "dataset_2000_markets_covered": list(rep.dataset_2000_markets_covered),
            "pre_1992_intraday_era_absent_honest": rep.pre_1992_intraday_era_absent_honest,
            "shiller_4m_lag_verified": rep.shiller_4m_lag_verified,
            "orthogonal_domains_verified": rep.orthogonal_domains_verified,
            "mode_a_seal_verified": rep.mode_a_seal_verified,
            "zero_downsampling_enforced": rep.zero_downsampling_enforced,
            "full_rank_rmt_preserved": rep.full_rank_rmt_preserved,
            "violations": list(rep.violations),
            "empirical_violations": list(rep.empirical_violations),
            "schema_sha256": rep.schema_sha256,
        }


def verify_empirical_coverage(
    matrix: DualDatasetPatternCoverageMatrix,
    cell_observations: Mapping[
        tuple[str, MarketId, AlphaDomain, str],
        Mapping[str, Any] | CellEmpiricalEvidence,
    ],
    *,
    rmt_method: str = "constant_residual",
    rmt_sigma2_mode: str = "fit_bulk",
    raise_on_failure: bool = False,
) -> tuple[DualDatasetPatternCoverageMatrix, PatternCoverageAuditReport]:
    """Verify empirical coverage directly from real observed cell arrays or on-disk `.npz` files.

    Rejects unauthenticated caller-provided summaries and synthetic hashes (e.g. ``"a"*64``):
    every cell receipt must either be freshly computed here from real observed arrays/manifests or
    carry an authentic verifier HMAC tag bound to the exact cell key and array bytes.
    """
    if not isinstance(matrix, DualDatasetPatternCoverageMatrix):
        raise TypeError(
            f"matrix must be DualDatasetPatternCoverageMatrix, got {type(matrix).__name__}"
        )
    entry_by_key: dict[tuple[str, MarketId, AlphaDomain, str], PatternCoverageEntry] = {
        (e.dataset_era, e.market_id, e.domain, e.horizon_code): e for e in matrix.entries
    }
    ev_map: dict[tuple[str, MarketId, AlphaDomain, str], CellEmpiricalEvidence] = {}
    for (era_k, mkt_k, dom_k, h_k), obs in cell_observations.items():
        era_norm = _parse_dataset_era_name(era_k)
        _, h_norm = _normalize_canonical_horizon_code_12(h_k)
        norm_key = (era_norm, mkt_k, dom_k, h_norm)
        if norm_key in ev_map:
            raise ValueError(
                f"Duplicate canonical coverage cell key {norm_key} in cell_observations "
                f"(alias collision from ({era_k!r}, {mkt_k!r}, {dom_k!r}, {h_k!r}))"
            )
        target_ent = entry_by_key.get(norm_key)
        exp_min = None if target_ent is None else target_ent.min_ts_ns
        exp_max = None if target_ent is None else target_ent.max_ts_ns
        exp_lbl = None if target_ent is None else target_ent.max_label_avail_ts_ns

        if isinstance(obs, CellEmpiricalEvidence):
            if not obs.is_verifier_authenticated(expected_key=norm_key):
                raise ValueError(
                    f"Unauthenticated or cell-mismatched CellEmpiricalEvidence on {norm_key}: "
                    "synthetic or unverified hashes are rejected fail-closed"
                )
            ev_map[norm_key] = obs
            continue

        if not isinstance(obs, Mapping):
            raise TypeError(
                f"Observation for {norm_key} must be Mapping or authenticated "
                f"CellEmpiricalEvidence, got {type(obs).__name__}"
            )

        if "npz_path" in obs:
            inline_conflict = [
                k for k in ("features", "timestamps_ns", "label_avail_ts_ns") if k in obs
            ]
            if inline_conflict:
                raise ValueError(
                    f"Ambiguous observation on {norm_key}: cannot mix 'npz_path' with inline "
                    f"array keys {inline_conflict}"
                )
            npz_file = Path(obs["npz_path"])
            if not npz_file.is_file():
                raise FileNotFoundError(
                    f"Empirical manifest array file not found for {norm_key}: {npz_file}"
                )
            file_digest = hashlib.sha256(npz_file.read_bytes()).digest()
            with np.load(npz_file, allow_pickle=False) as data:
                if (
                    "features" not in data
                    or "timestamps_ns" not in data
                    or "label_avail_ts_ns" not in data
                ):
                    raise ValueError(
                        f"NPZ archive {npz_file} for {norm_key} must contain "
                        "'features', 'timestamps_ns', and explicit 'label_avail_ts_ns'"
                    )
                feats = _as_strict_float64_np(data["features"], "features")
                ts_ns = _validate_int64_array_strict(data["timestamps_ns"], "timestamps_ns")
                lbl_ns = _validate_int64_array_strict(
                    data["label_avail_ts_ns"], "label_avail_ts_ns"
                )
                npz_n_src = data["n_source_rows"] if "n_source_rows" in data else None
                npz_src_cnt = data["source_row_count"] if "source_row_count" in data else None
            # Check ALL present source-count keys (inside NPZ AND outer mapping) for contradiction!
            n_src_resolved = _resolve_strict_source_row_count(
                [
                    ("npz:n_source_rows", npz_n_src),
                    ("npz:source_row_count", npz_src_cnt),
                    ("obs:n_source_rows", obs.get("n_source_rows")),
                    ("obs:source_row_count", obs.get("source_row_count")),
                ],
                context=f"NPZ archive {npz_file} for {norm_key}",
            )
            ev_map[norm_key] = compute_empirical_evidence_from_arrays(
                dataset_era=era_norm,
                market_id=mkt_k,
                domain=dom_k,
                horizon_code=h_norm,
                features=feats,
                timestamps_ns=ts_ns,
                label_avail_ts_ns=lbl_ns,
                n_source_rows=n_src_resolved,
                expected_min_ts_ns=exp_min,
                expected_max_ts_ns=exp_max,
                expected_max_label_avail_ts_ns=exp_lbl,
                data_mode=matrix.data_mode,
                rmt_method=rmt_method,
                rmt_sigma2_mode=rmt_sigma2_mode,
                evidence_source="verified_manifest",
                extra_digest_bytes=file_digest,
            )
            continue

        if "features" not in obs or "timestamps_ns" not in obs:
            raise ValueError(
                f"Observation mapping for {norm_key} MUST supply real 'features' and "
                "'timestamps_ns' arrays (or 'npz_path'); raw precomputed summaries are rejected"
            )
        if obs.get("label_avail_ts_ns") is None:
            raise ValueError(
                f"Observation mapping for {norm_key} MUST supply explicit 'label_avail_ts_ns' "
                "(fail-closed P1-21)"
            )
        n_src_dict = _resolve_strict_source_row_count(
            [
                ("n_source_rows", obs.get("n_source_rows")),
                ("source_row_count", obs.get("source_row_count")),
            ],
            context=f"observation mapping for {norm_key}",
        )
        ev_map[norm_key] = compute_empirical_evidence_from_arrays(
            dataset_era=era_norm,
            market_id=mkt_k,
            domain=dom_k,
            horizon_code=h_norm,
            features=obs["features"],
            timestamps_ns=obs["timestamps_ns"],
            label_avail_ts_ns=obs["label_avail_ts_ns"],
            n_source_rows=n_src_dict,
            expected_min_ts_ns=exp_min,
            expected_max_ts_ns=exp_max,
            expected_max_label_avail_ts_ns=exp_lbl,
            data_mode=matrix.data_mode,
            rmt_method=rmt_method,
            rmt_sigma2_mode=rmt_sigma2_mode,
            evidence_source="computed_arrays",
        )

    upgraded = matrix.with_empirical_evidence(ev_map)
    report = upgraded.validate(require_empirical=True, raise_on_failure=raise_on_failure)
    return upgraded, report


# ---------------------------------------------------------------------------
# 6. Composable Strictly Causal Zero-Noise Purification Pipeline (for E2E)
# ---------------------------------------------------------------------------


def _validate_chronological_and_identity_order(
    arr: np.ndarray,
    *,
    session_ids: np.ndarray | None,
    timestamps_ns: np.ndarray | None,
    asset_ids: np.ndarray | None,
    require_clock: bool = True,
    allow_anonymous_single_asset: bool = False,
    on_3d_identity_change: str = "reject",
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Fail-closed chronological clock & per-asset identity boundary validator for causal stages.

    Enforces unconditionally across BOTH ``fit_purged`` AND ``transform_causal`` /
    ``transform_causal_with_tags``:
    - Explicit chronological clock (``session_ids`` or ``timestamps_ns``) REQUIRED whenever
      ``require_clock=True`` (blocks unclocked / shuffled rows from entering Hampel/FFD/RMT).
    - Non-decreasing ``session_ids`` and ``timestamps_ns`` along axis 0 (and rejects ``INT64_MIN``
      / ``NaT`` sentinels).
    - Explicit ``asset_ids`` REQUIRED for ALL 3D panels ``(T, N, F)`` (unless ``N == 1`` AND
      ``allow_anonymous_single_asset=True``) AND for ALL 2D panels ``(M, F)`` (unless strictly
      increasing single-track clock AND ``allow_anonymous_single_asset=True``).
    - For 3D panels with time-varying 2D ``asset_ids`` ``(T, N)``: enforces unique IDs per row and
      either fails closed (``on_3d_identity_change="reject"``, default) or returns ``asset_ids_3d``
      so Hampel/FFD/RMT history resets cleanly on every identity transition (``"reset"``).
    - For 2D panels with ``asset_ids`` ``(M,)``: enforces strictly increasing clocks per unique
      asset and returns ``asset_ids_2d`` so rolling windows reset cleanly across assets.
    """
    if on_3d_identity_change not in {"reject", "reset"}:
        raise ValueError(
            f"Unsupported on_3d_identity_change={on_3d_identity_change!r}; "
            "expected 'reject' or 'reset'"
        )
    if require_clock and session_ids is None and timestamps_ns is None:
        raise ValueError(
            "Causal purification requires explicit chronological session_ids or timestamps_ns "
            "(fail-closed P0-17)"
        )

    n_t = arr.shape[0]
    int64_min = int(np.iinfo(np.int64).min)
    ts: np.ndarray | None = None
    if timestamps_ns is not None:
        ts = _validate_int64_array_strict(timestamps_ns, "timestamps_ns")
        if ts.shape != (n_t,):
            raise ValueError(f"timestamps_ns shape {ts.shape} != ({n_t},)")
        if bool(np.any((ts == int64_min) | (ts == PADDING_TS_NS))):
            raise ValueError("timestamps_ns contains invalid INT64_MIN / NaT sentinel")
        if ts.size >= 2 and not bool(np.all(ts[1:] >= ts[:-1])):
            raise ValueError(
                "timestamps_ns must be chronologically non-decreasing along axis 0 "
                "for ALL causal purification stages (including Hampel)"
            )

    sess: np.ndarray | None = None
    if session_ids is not None:
        sess = _validate_int64_array_strict(session_ids, "session_ids")
        if sess.shape != (n_t,):
            raise ValueError(f"session_ids shape {sess.shape} != ({n_t},)")
        if sess.size >= 2 and not bool(np.all(sess[1:] >= sess[:-1])):
            raise ValueError(
                "session_ids must be chronologically non-decreasing along axis 0 "
                "for ALL causal purification stages (including Hampel)"
            )

    if arr.ndim == 3:
        n_assets = arr.shape[1]
        if sess is not None and sess.size >= 2 and not bool(np.all(sess[1:] > sess[:-1])):
            raise ValueError("3D panel [T, N, F] requires strictly increasing session_ids")
        if sess is None and ts is not None and ts.size >= 2 and not bool(np.all(ts[1:] > ts[:-1])):
            raise ValueError("3D panel [T, N, F] requires strictly increasing timestamps_ns")
        if asset_ids is None:
            if n_assets == 1 and allow_anonymous_single_asset:
                return None, None
            raise ValueError(
                f"3D panel [T, N={n_assets}, F] requires explicit asset_ids (fail-closed P0-17; "
                "set allow_anonymous_single_asset=True only for single-asset N=1 tracks)"
            )
        a_arr = _validate_active_asset_ids_strict(asset_ids)
        if a_arr.ndim == 1:
            if a_arr.shape != (n_assets,):
                raise ValueError(f"1D asset_ids shape {a_arr.shape} != ({n_assets},)")
            if np.unique(a_arr).size != n_assets:
                raise ValueError("Duplicate asset_ids in 3D panel columns")
            return None, None
        if a_arr.ndim == 2:
            if a_arr.shape != (n_t, n_assets):
                raise ValueError(f"2D asset_ids shape {a_arr.shape} != ({n_t}, {n_assets})")
            for row_idx in range(n_t):
                if np.unique(a_arr[row_idx]).size != n_assets:
                    raise ValueError(
                        f"Duplicate asset_ids in 3D panel columns at time index {row_idx}"
                    )
            if n_t >= 2 and not bool(np.all(a_arr == a_arr[0:1, :])):
                if on_3d_identity_change == "reject":
                    raise ValueError(
                        "3D panel asset_ids changed across time along a column: "
                        "causal rolling history cannot cross asset identity boundaries "
                        "(set on_3d_identity_change='reset' to reset history per identity)"
                    )
                return None, a_arr
            return None, None
        raise ValueError(f"Unsupported 3D asset_ids shape {a_arr.shape}")

    if arr.ndim == 2:
        primary_clock = sess if sess is not None else ts
        has_repeated_clock = (
            primary_clock is not None
            and primary_clock.size >= 2
            and not bool(np.all(primary_clock[1:] > primary_clock[:-1]))
        )
        if asset_ids is None:
            if has_repeated_clock:
                raise ValueError(
                    "2D stacked panel with repeated session_ids/timestamps_ns requires explicit "
                    "asset_ids to enforce per-asset causal history boundaries"
                )
            if not allow_anonymous_single_asset:
                raise ValueError(
                    "2D panel requires explicit asset_ids (fail-closed P0-17; set "
                    "allow_anonymous_single_asset=True only for explicit single-asset tracks)"
                )
            return None, None
        a_1d = _validate_active_asset_ids_strict(asset_ids)
        if a_1d.shape != (n_t,):
            raise ValueError(f"2D asset_ids shape {a_1d.shape} != ({n_t},)")
        if primary_clock is not None:
            for aid in np.unique(a_1d):
                idx = np.flatnonzero(a_1d == aid)
                clk_a = primary_clock[idx]
                if clk_a.size >= 2 and not bool(np.all(clk_a[1:] > clk_a[:-1])):
                    raise ValueError(
                        f"Asset {int(aid)} has non-increasing or duplicate clock entries "
                        "in 2D panel"
                    )
        return a_1d, None

    raise ValueError(f"Expected 2D [T, F] or 3D [T, N, F], got shape {arr.shape}")


@dataclass
class ZeroNoisePurifierPipelineV15:
    """Composable strictly causal purification stage preceding ``PurgedScalerV15``.

    Stage order (100% causal, purged-train-only fitting, strict chronological & per-asset
    boundary enforcement across EVERY stage on BOTH ``fit_purged`` AND ``transform_causal``):
    1. Strictly one-sided causal Hampel/MAD bad-tick soft quarantine (resets on asset change).
    2. Optional purged-train-only FFD fractional differentiation on designated non-stationary
       level channels (applying the fixed causal FIR weights learned strictly on purged train).
    3. Optional strictly trailing-window full-rank RMT MP spectral denoising.
    4. ``FeaturePurityGateV15`` purged-train channel evaluation (non-destructive ``tag_only``
       default + explicit ``quarantine_corrupt``).
    """

    gate_config: FeaturePurityGateConfig = field(default_factory=FeaturePurityGateConfig)
    hampel_window: int = 21
    hampel_n_sigma: float = 5.0
    hampel_quarantine_mode: str = "soft_clip"
    apply_rmt_denoise: bool = False
    rmt_window: int = 60
    rmt_method: str = "constant_residual"
    ffd_channel_indices: tuple[int, ...] = ()
    ffd_thresh: float = 1e-4
    ffd_max_width: int | None = 128
    allow_anonymous_single_asset: bool = False
    on_3d_identity_change: str = "reject"

    is_fitted: bool = field(default=False, init=False)
    ffd_orders_: dict[int, float] = field(default_factory=dict, init=False)
    gate_: FeaturePurityGateV15 | None = field(default=None, init=False)
    gate_result_: FeaturePurityGateResult | None = field(default=None, init=False)

    def _apply_single_track_causal_stages(
        self,
        track_2d: np.ndarray,
        ffd_orders: Mapping[int, float],
    ) -> np.ndarray:
        """Apply strictly causal Hampel -> FFD -> optional full-rank RMT to one asset track."""
        cleaned = causal_hampel_mad_filter_fp64(
            track_2d,
            window=self.hampel_window,
            n_sigma=self.hampel_n_sigma,
            exclude_current=True,
            quarantine_mode=self.hampel_quarantine_mode,
        ).filtered
        for ch_idx, d_star in ffd_orders.items():
            if d_star > 0.0:
                ffd_col = fracdiff_ffd_causal_fp64(
                    cleaned[:, ch_idx],
                    d_star,
                    thresh=self.ffd_thresh,
                    max_width=self.ffd_max_width,
                )
                cleaned[:, ch_idx] = np.where(np.isfinite(ffd_col), ffd_col, cleaned[:, ch_idx])
        if self.apply_rmt_denoise and cleaned.shape[1] >= 2:
            cleaned = rmt_denoise_feature_matrix_causal_fp64(
                cleaned,
                window=self.rmt_window,
                method=self.rmt_method,
            )
        return cleaned

    def _apply_stateless_causal_stages(
        self,
        x: np.ndarray,
        ffd_orders: Mapping[int, float],
        *,
        asset_ids_2d: np.ndarray | None = None,
        asset_ids_3d: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply causal stages respecting per-asset identity boundaries & resets for 2D or 3D."""
        arr = _as_strict_float64_np(x, "x")
        if arr.ndim == 2:
            if asset_ids_2d is None:
                return self._apply_single_track_causal_stages(arr, ffd_orders)
            out = np.empty_like(arr, dtype=np.float64)
            for aid in np.unique(asset_ids_2d):
                idx = np.flatnonzero(asset_ids_2d == aid)
                out[idx] = self._apply_single_track_causal_stages(arr[idx], ffd_orders)
            return out

        if arr.ndim == 3:
            t_len, n_assets, _n_feat = arr.shape
            cleaned = np.empty_like(arr, dtype=np.float64)
            if asset_ids_3d is None:
                for a in range(n_assets):
                    cleaned[:, a, :] = self._apply_single_track_causal_stages(
                        arr[:, a, :], ffd_orders
                    )
            else:
                # Reset Hampel/FFD/RMT history cleanly at every asset-identity transition!
                for a in range(n_assets):
                    col_aids = asset_ids_3d[:, a]
                    change_pts = np.flatnonzero(col_aids[1:] != col_aids[:-1]) + 1
                    bounds = np.concatenate(([0], change_pts, [t_len]))
                    for b_idx in range(bounds.size - 1):
                        s0 = int(bounds[b_idx])
                        s1 = int(bounds[b_idx + 1])
                        cleaned[s0:s1, a, :] = self._apply_single_track_causal_stages(
                            arr[s0:s1, a, :], ffd_orders
                        )
            return cleaned

        raise ValueError(f"Expected 2D [T, F] or 3D [T, N, F], got shape {arr.shape}")

    def fit_purged(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        session_ids: np.ndarray,
        *,
        val_start_session: int,
        timestamps_ns: np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
        presence_i8: np.ndarray | None = None,
        asset_ids: np.ndarray | None = None,
        allow_pre_1926: bool = False,
    ) -> FeaturePurityGateResult:
        """Fit FFD orders and ``FeaturePurityGateV15`` strictly on chronological purged train."""
        if type(allow_pre_1926) is not bool:
            raise TypeError(
                f"allow_pre_1926 must be strict bool, got {type(allow_pre_1926).__name__}"
            )
        arr = _as_strict_float64_np(features, "features")
        sess = _validate_int64_array_strict(session_ids, "session_ids")
        asset_ids_2d, asset_ids_3d = _validate_chronological_and_identity_order(
            arr,
            session_ids=sess,
            timestamps_ns=timestamps_ns,
            asset_ids=asset_ids,
            require_clock=True,
            allow_anonymous_single_asset=self.allow_anonymous_single_asset,
            on_3d_identity_change=self.on_3d_identity_change,
        )

        # Determine exact purged train prefix BEFORE any causal filter runs
        unique_sess = np.sort(np.unique(sess))
        pre_val = unique_sess[unique_sess < int(val_start_session)]
        total_gap = self.gate_config.purge_gap_sessions + self.gate_config.embargo_sessions
        if pre_val.size <= total_gap:
            raise ValueError("Insufficient pre-validation sessions for purge + embargo")
        last_retained_sess = int(pre_val[pre_val.size - total_gap - 1])
        train_end_pos = int(np.flatnonzero(sess <= last_retained_sess)[-1]) + 1

        # Strictly slice purged training prefix: purge/embargo/validation rows NEVER touch filters!
        train_prefix = np.array(arr[:train_end_pos], dtype=np.float64, copy=True)
        train_asset_2d = None if asset_ids_2d is None else asset_ids_2d[:train_end_pos]
        train_asset_3d = None if asset_ids_3d is None else asset_ids_3d[:train_end_pos]

        # Select FFD d* strictly on purged training prefix (single contiguous asset track)
        ffd_orders: dict[int, float] = {}
        for ch_idx in self.ffd_channel_indices:
            if train_prefix.ndim == 3:
                if train_asset_3d is not None:
                    col0 = train_asset_3d[:, 0]
                    ch_pts = np.flatnonzero(col0[1:] != col0[:-1]) + 1
                    seg_end = int(ch_pts[0]) if ch_pts.size > 0 else train_prefix.shape[0]
                    series_1d = train_prefix[:seg_end, 0, ch_idx]
                else:
                    series_1d = train_prefix[:, 0, ch_idx]
            elif train_asset_2d is not None:
                first_aid = int(train_asset_2d[0])
                series_1d = train_prefix[train_asset_2d == first_aid, ch_idx]
            else:
                series_1d = train_prefix[:, ch_idx]
            hampel_tr = causal_hampel_mad_filter_fp64(
                series_1d,
                window=self.hampel_window,
                n_sigma=self.hampel_n_sigma,
                exclude_current=True,
                quarantine_mode=self.hampel_quarantine_mode,
            ).filtered
            sel = find_min_d_purged_fp64(
                hampel_tr,
                train_end_idx=hampel_tr.shape[0],
                purge_gap=0,
                embargo=0,
                thresh=self.ffd_thresh,
                max_width=self.ffd_max_width,
                min_valid_obs=min(48, max(20, hampel_tr.shape[0] // 3)),
            )
            ffd_orders[int(ch_idx)] = sel.d_star

        # Purify ONLY the purged training prefix during fit_purged (isolates >= train_end_pos)
        purified_for_gate = np.full_like(arr, np.nan, dtype=np.float64)
        purified_for_gate[:train_end_pos] = self._apply_stateless_causal_stages(
            train_prefix,
            ffd_orders,
            asset_ids_2d=train_asset_2d,
            asset_ids_3d=train_asset_3d,
        )
        gate = FeaturePurityGateV15(self.gate_config)
        res = gate.evaluate(
            purified_for_gate,
            targets,
            session_ids,
            val_start_session=val_start_session,
            timestamps_ns=timestamps_ns,
            feature_names=feature_names,
            presence_i8=presence_i8,
            allow_pre_1926=allow_pre_1926,
        )
        self.ffd_orders_ = ffd_orders
        self.gate_ = gate
        self.gate_result_ = res
        self.is_fitted = True
        return res

    def transform_causal(
        self,
        features: np.ndarray,
        *,
        session_ids: np.ndarray | None = None,
        timestamps_ns: np.ndarray | None = None,
        asset_ids: np.ndarray | None = None,
        mode: str | None = None,
        apply_quality_weights: bool = False,
        zero_corrupt_in_tag_only: bool | None = None,
    ) -> np.ndarray:
        """Apply strictly causal purification and gate transform (ZERO downsampling!).

        Fail-closed P0-17: requires chronological ``session_ids`` or ``timestamps_ns`` AND
        explicit ``asset_ids`` (unless ``allow_anonymous_single_asset=True`` for single-asset
        tracks).
        """
        if not self.is_fitted or self.gate_ is None:
            raise RuntimeError(
                "ZeroNoisePurifierPipelineV15.fit_purged() must be called before transform_causal()"
            )
        arr = _as_strict_float64_np(features, "features")
        asset_ids_2d, asset_ids_3d = _validate_chronological_and_identity_order(
            arr,
            session_ids=session_ids,
            timestamps_ns=timestamps_ns,
            asset_ids=asset_ids,
            require_clock=True,
            allow_anonymous_single_asset=self.allow_anonymous_single_asset,
            on_3d_identity_change=self.on_3d_identity_change,
        )
        purified = self._apply_stateless_causal_stages(
            arr,
            self.ffd_orders_,
            asset_ids_2d=asset_ids_2d,
            asset_ids_3d=asset_ids_3d,
        )
        return self.gate_.transform(
            purified,
            mode=mode,
            apply_quality_weights=apply_quality_weights,
            zero_corrupt_in_tag_only=zero_corrupt_in_tag_only,
        )

    def transform_causal_with_tags(
        self,
        features: np.ndarray,
        *,
        session_ids: np.ndarray | None = None,
        timestamps_ns: np.ndarray | None = None,
        asset_ids: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Return strictly causal purified features plus explicit purity masks & quality weights."""
        if not self.is_fitted or self.gate_ is None:
            raise RuntimeError(
                "ZeroNoisePurifierPipelineV15.fit_purged() must be called before "
                "transform_causal_with_tags()"
            )
        arr = _as_strict_float64_np(features, "features")
        asset_ids_2d, asset_ids_3d = _validate_chronological_and_identity_order(
            arr,
            session_ids=session_ids,
            timestamps_ns=timestamps_ns,
            asset_ids=asset_ids,
            require_clock=True,
            allow_anonymous_single_asset=self.allow_anonymous_single_asset,
            on_3d_identity_change=self.on_3d_identity_change,
        )
        purified = self._apply_stateless_causal_stages(
            arr,
            self.ffd_orders_,
            asset_ids_2d=asset_ids_2d,
            asset_ids_3d=asset_ids_3d,
        )
        return self.gate_.tag_and_quarantine(purified)
