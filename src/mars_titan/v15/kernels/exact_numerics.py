"""Exact FP64/DD64 compensated numerics, Welford statistics, stable LSE, and parity audits.

Clean-room V15 Tier A implementation (zero third-party quant dependencies):
- Knuth branchless ``TwoSum`` & Veltkamp ``TwoProd`` error-free transformations (portable DD64,
  eliminating non-portable ``long double`` across ARM64 Grace and x86-64).
- Neumaier (1974) and Kahan compensated summation in FP64.
- Single-pass Welford online mean/variance/covariance with Chan-Pebay parallel merge and
  safe ``N <= ddof`` guards.
- Numerically stable FP64 log-sum-exp, softmax, log-softmax, and ``softcap`` with explicit
  all-masked (``max == -inf``) zero-NaN guards.
- PyTorch FP32/FP64 Knuth ``TwoSum`` accumulation helpers and ``enabled=False => 0.00e+00``
  exact drift & scale-aware FP64 parity assertions.
"""

from __future__ import annotations

import collections
import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import torch

# Exact IEEE binary64 Veltkamp splitter: 2^27 + 1 (53-bit significand -> 26+27 split).
_VELTKAMP_SPLIT_F64: float = float((1 << 27) + 1)
_MATH_FMA: Any = getattr(math, "fma", None)


_FORBIDDEN_FLOAT_DTYPES: tuple[np.dtype[Any], ...] = (
    np.dtype(np.float16),
    np.dtype(np.longdouble),
)


def _as_strict_f64_array(x: Any, name: str = "values") -> np.ndarray:
    """Convert ``x`` to ``float64`` rejecting MaskedArray/bool/timedelta/float16/longdouble/etc."""
    if isinstance(x, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    if isinstance(x, (collections.UserList, collections.deque)):
        raise TypeError(f"{name} forbids non-standard container {type(x).__name__}")
    if isinstance(x, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be real numeric, got {type(x).__name__}")
    if isinstance(x, np.floating) and x.dtype in _FORBIDDEN_FLOAT_DTYPES:
        raise TypeError(f"{name} forbids reduced/extended float dtype {x.dtype} (#1934)")
    if isinstance(x, np.uint64) and int(x) >= (1 << 63):
        raise ValueError(f"{name} uint64 scalar >= 2^63 overflows signed int64 range")
    arr = np.asarray(x)
    if arr.dtype.kind in ("b", "m", "M", "c", "U", "S", "V"):
        raise TypeError(f"{name} must be real numeric, got dtype={arr.dtype}")
    if arr.dtype in _FORBIDDEN_FLOAT_DTYPES:
        raise TypeError(f"{name} forbids reduced/extended float dtype {arr.dtype} (#1934)")
    if arr.dtype == np.dtype(np.uint64) and arr.size > 0 and bool((arr >= (1 << 63)).any()):
        raise ValueError(f"{name} contains uint64 >= 2^63 (out of valid signed int64 range)")
    return np.asarray(arr, dtype=np.float64)


def _validate_ddof(ddof: int) -> int:
    """Validate non-negative integer ``ddof``, rejecting bool and timedelta64."""
    if isinstance(ddof, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(
        ddof, (int, np.integer)
    ):
        raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}")
    d = int(ddof)
    if d < 0:
        raise ValueError(f"ddof must be >= 0, got {d}")
    return d


# ---------------------------------------------------------------------------
# Error-Free Transformations (EFT) & Double-Double (DD64)
# ---------------------------------------------------------------------------


def two_sum(a: float | np.ndarray, b: float | np.ndarray) -> tuple[Any, Any]:
    """Knuth's exact branchless ``TwoSum`` error-free transformation.

    Satisfies ``a + b == s + e`` exactly in IEEE-754 round-to-nearest-even arithmetic
    without assuming ``|a| >= |b|``.
    """
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def two_prod_f64(a: float, b: float) -> tuple[float, float]:
    """Exact IEEE binary64 ``TwoProd`` returning ``(p, e)`` with ``a * b == p + e``.

    Uses ``math.fma`` when available (Python >= 3.13), fast Veltkamp/Dekker splitting in
    the safe normal exponent band, and exact ``fractions.Fraction`` fallback near the
    binary64 overflow (``e_a + e_b > 995``) and subnormal (``e_a + e_b < -915``) boundaries.
    """
    for _lbl, _val in (("a", a), ("b", b)):
        if isinstance(_val, (bool, np.bool_, np.timedelta64, np.datetime64)):
            raise TypeError(f"{_lbl} must be real numeric, got {type(_val).__name__}")
        if isinstance(_val, np.floating) and _val.dtype in _FORBIDDEN_FLOAT_DTYPES:
            raise TypeError(f"{_lbl} forbids reduced/extended float dtype {_val.dtype} (#1934)")
        if isinstance(_val, np.uint64) and int(_val) >= (1 << 63):
            raise ValueError(f"{_lbl} uint64 scalar >= 2^63 overflows signed int64 range")
    a_f = float(a)
    b_f = float(b)
    p = a_f * b_f
    if not math.isfinite(p) or a_f == 0.0 or b_f == 0.0:
        return p, 0.0
    if _MATH_FMA is not None:
        return p, float(_MATH_FMA(a_f, b_f, -p))

    _, e_a = math.frexp(a_f)
    _, e_b = math.frexp(b_f)
    e_sum = e_a + e_b
    if e_a > 995 or e_b > 995 or e_a < -968 or e_b < -968 or e_sum > 995 or e_sum < -915:
        return p, float(Fraction(a_f) * Fraction(b_f) - Fraction(p))

    ca = _VELTKAMP_SPLIT_F64 * a_f
    a_hi = ca - (ca - a_f)
    a_lo = a_f - a_hi

    cb = _VELTKAMP_SPLIT_F64 * b_f
    b_hi = cb - (cb - b_f)
    b_lo = b_f - b_hi

    err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, err


def dd64_add(hi: float, lo: float, x: float) -> tuple[float, float]:
    """Add FP64 scalar ``x`` into a Double-Double ``(hi, lo)`` accumulator."""
    s, e = two_sum(hi, x)
    lo_new = lo + e
    hi_out, lo_out = two_sum(s, lo_new)
    return float(hi_out), float(lo_out)


def dd64_add_dd(a_hi: float, a_lo: float, b_hi: float, b_lo: float) -> tuple[float, float]:
    """Exact Double-Double addition ``(a_hi, a_lo) + (b_hi, b_lo)``."""
    s_hi, s_lo = two_sum(a_hi, b_hi)
    t_hi, t_lo = two_sum(a_lo, b_lo)
    c = s_lo + t_hi
    v_hi, v_lo = two_sum(s_hi, c)
    w = t_lo + v_lo
    hi_out, lo_out = two_sum(v_hi, w)
    return float(hi_out), float(lo_out)


def _reduce_1d_axis(
    arr: np.ndarray,
    axis: int | None,
    reducer_1d: Any,
    *,
    keepdims: bool = False,
) -> np.ndarray | float:
    x = _as_strict_f64_array(arr, "values")
    if axis is None:
        val = float(reducer_1d(x.ravel()))
        if keepdims:
            return np.full((1,) * x.ndim, val, dtype=np.float64)
        return val

    ax = axis if axis >= 0 else axis + x.ndim
    if ax < 0 or ax >= x.ndim:
        raise np.exceptions.AxisError(axis, x.ndim)

    moved = np.moveaxis(x, ax, -1)
    lead_shape = moved.shape[:-1]
    flat = moved.reshape(-1, moved.shape[-1])
    out = np.empty(flat.shape[0], dtype=np.float64)
    for i in range(flat.shape[0]):
        out[i] = reducer_1d(flat[i])
    res = out.reshape(lead_shape)
    if keepdims:
        res = np.expand_dims(res, axis=ax)
    return res


def _exact_sum_1d(seq: np.ndarray) -> float:
    """Correctly rounded 0-ULP IEEE binary64 sum via Shewchuk ``math.fsum``.

    Preserves IEEE NaN / ``±inf`` propagation and falls back to exact dyadic ``ldexp``
    prescaling (or exact ``Fraction`` when mixed with subnormal-adjacent magnitudes) if an
    intermediate partial sum crosses ``DBL_MAX`` (e.g. ``[1e308, 1e308, -1e308, -1e308]``).
    """
    n = seq.shape[0]
    if n == 0:
        return 0.0
    if not bool(np.isfinite(seq).all()):
        if bool(np.isnan(seq).any()):
            return math.nan
        has_pos = bool(np.isposinf(seq).any())
        has_neg = bool(np.isneginf(seq).any())
        if has_pos and has_neg:
            return math.nan
        return math.inf if has_pos else -math.inf
    vals = seq.tolist()
    try:
        return float(math.fsum(vals))
    except OverflowError:
        max_abs = float(np.max(np.abs(seq)))
        _, e_max = math.frexp(max_abs)
        shift = max(1, e_max - 900 + int(n).bit_length())
        under_exp = shift - 1021
        under_bound = math.ldexp(1.0, under_exp) if under_exp > -1074 else 0.0
        if under_bound > 0.0 and bool(((seq != 0.0) & (np.abs(seq) < under_bound)).any()):
            exact_total = sum((Fraction(float(v)) for v in vals), Fraction(0))
            try:
                return float(exact_total)
            except OverflowError:
                return math.inf if exact_total > 0 else -math.inf
        s_scaled = math.fsum(np.ldexp(seq, -shift).tolist())
        try:
            return float(math.ldexp(s_scaled, shift))
        except OverflowError:
            return math.inf if s_scaled > 0.0 else -math.inf


def _neumaier_1d(seq: np.ndarray) -> float:
    return _exact_sum_1d(seq)


def _kahan_1d(seq: np.ndarray) -> float:
    return _exact_sum_1d(seq)


def _twosum_dd64_1d(seq: np.ndarray) -> tuple[float, float]:
    hi = _exact_sum_1d(seq)
    if math.isnan(hi):
        return math.nan, math.nan
    if not math.isfinite(hi):
        return hi, 0.0
    if seq.shape[0] == 0:
        return 0.0, 0.0
    lo = _exact_sum_1d(np.append(seq, -hi))
    return float(hi), float(lo)


def neumaier_sum_fp64(
    values: np.ndarray | list[float] | tuple[float, ...],
    axis: int | None = None,
    *,
    keepdims: bool = False,
) -> np.ndarray | float:
    """Exact compensated sum (Shewchuk ``math.fsum`` + dyadic overflow guard) in IEEE FP64.

    Eliminates catastrophic cancellation across arbitrary dynamic ranges (0 ULP on
    ``[2^100, 1, -2^100, -1, 2^-80]`` and ``[1e308, 1e308, -1e308, -1e308]``).
    """
    return _reduce_1d_axis(
        _as_strict_f64_array(values, "values"), axis, _neumaier_1d, keepdims=keepdims
    )


def kahan_sum_fp64(
    values: np.ndarray | list[float] | tuple[float, ...],
    axis: int | None = None,
    *,
    keepdims: bool = False,
) -> np.ndarray | float:
    """Exact compensated summation (Shewchuk ``math.fsum`` + dyadic overflow guard) in IEEE FP64."""
    return _reduce_1d_axis(
        _as_strict_f64_array(values, "values"), axis, _kahan_1d, keepdims=keepdims
    )


def two_sum_reduce_fp64(
    values: np.ndarray | list[float] | tuple[float, ...],
    axis: int | None = None,
    *,
    return_pair: bool = False,
    keepdims: bool = False,
) -> np.ndarray | float | tuple[float, float]:
    """Exact Double-Double compensated reduction in IEEE FP64 (106-bit pair when requested)."""
    arr = _as_strict_f64_array(values, "values")
    if return_pair:
        if axis is not None:
            raise ValueError("return_pair=True is only supported when axis=None")
        return _twosum_dd64_1d(arr.ravel())

    def _sum_dd(seq: np.ndarray) -> float:
        hi, lo = _twosum_dd64_1d(seq)
        return hi + lo

    return _reduce_1d_axis(arr, axis, _sum_dd, keepdims=keepdims)


def two_sum_torch(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized branchless Knuth ``TwoSum`` on PyTorch FP32/FP64 tensors."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def compensated_add_torch(
    acc_hi: torch.Tensor,
    acc_lo: torch.Tensor,
    delta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update a compensated ``(acc_hi, acc_lo)`` pair with ``delta`` via Knuth ``TwoSum``."""
    s, e = two_sum_torch(acc_hi, delta)
    lo_new = acc_lo + e
    return two_sum_torch(s, lo_new)


# ---------------------------------------------------------------------------
# Welford Online Variance & Covariance (with Chan-Pebay Parallel Merge)
# ---------------------------------------------------------------------------


def _two_sum_np(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized error-free Knuth ``TwoSum`` on FP64 NumPy arrays."""
    s = a + b
    v = s - a
    err = (a - (s - v)) + (b - v)
    return s, err


@dataclass
class WelfordOnlineStats:
    """Single-pass FP64 Welford online mean & variance accumulator.

    Maintains an error-free Knuth ``TwoSum`` compensated mean ``(mean, mean_lo)`` so both
    single-row updates and Chan-Golub-LeVeque (1979) parallel merges remain invariant to
    batch boundaries even at huge offsets like ``[2^53, 2^53 + 2] + [2^53 + 2]`` (Pass 8B #17).
    """

    shape: tuple[int, ...] = ()
    count: int = 0
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None
    mean_lo: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.mean is None:
            self.mean = np.zeros(self.shape, dtype=np.float64)
        else:
            self.mean = _as_strict_f64_array(self.mean, "mean").copy()
            self.shape = self.mean.shape
        if self.m2 is None:
            self.m2 = np.zeros(self.shape, dtype=np.float64)
        else:
            self.m2 = _as_strict_f64_array(self.m2, "m2").copy()
        if self.mean_lo is None:
            self.mean_lo = np.zeros(self.shape, dtype=np.float64)
        else:
            self.mean_lo = _as_strict_f64_array(self.mean_lo, "mean_lo").copy()

    def update(self, x: float | np.ndarray) -> None:
        """Incorporate a single observation ``x``."""
        arr = _as_strict_f64_array(x, "x")
        if self.count == 0 and self.shape == () and arr.ndim > 0:
            self.shape = arr.shape
            self.mean = np.zeros(self.shape, dtype=np.float64)
            self.m2 = np.zeros(self.shape, dtype=np.float64)
            self.mean_lo = np.zeros(self.shape, dtype=np.float64)
        if self.mean is None or self.m2 is None or self.mean_lo is None:
            raise RuntimeError("WelfordOnlineStats buffers are uninitialized")
        self.count += 1
        n_f = float(self.count)
        with np.errstate(over="ignore", invalid="ignore"):
            raw_delta = arr - self.mean
        if bool(np.isfinite(raw_delta).all()):
            delta = raw_delta - self.mean_lo
            s1, e1 = _two_sum_np(self.mean, delta / n_f)
            self.mean, self.mean_lo = _two_sum_np(s1, self.mean_lo + e1)
            delta2 = (arr - self.mean) - self.mean_lo
            with np.errstate(over="ignore"):
                term = delta * delta2
            if bool(np.isfinite(term).all()):
                self.m2 = self.m2 + term
            else:
                m1, e1_f = np.frexp(delta)
                m2, e2_f = np.frexp(delta2)
                with np.errstate(over="ignore"):
                    self.m2 = self.m2 + np.ldexp(m1 * m2, e1_f + e2_f)
        else:
            # Pass 11B P2-2: Overflow-safe incremental Welford update on [-1e308, 1e308].
            half_d = 0.5 * arr - 0.5 * self.mean
            self.mean = ((n_f - 1.0) / n_f) * self.mean + (1.0 / n_f) * arr
            self.mean_lo = np.zeros_like(self.mean, dtype=np.float64)
            half_d2 = 0.5 * arr - 0.5 * self.mean
            m1, e1_f = np.frexp(half_d)
            m2, e2_f = np.frexp(half_d2)
            with np.errstate(over="ignore"):
                self.m2 = self.m2 + np.ldexp(m1 * m2, e1_f + e2_f + 2)

    def update_batch(self, batch: np.ndarray) -> None:
        """Incorporate a batch of observations along axis 0 via exact compensated Chan merge."""
        arr = _as_strict_f64_array(batch, "batch")
        if arr.ndim == 0:
            self.update(float(arr))
            return
        n_b = arr.shape[0]
        if n_b == 0:
            return
        sub_shape = arr.shape[1:]
        if self.count == 0 and self.shape == () and sub_shape != ():
            self.shape = sub_shape
            self.mean = np.zeros(self.shape, dtype=np.float64)
            self.m2 = np.zeros(self.shape, dtype=np.float64)
            self.mean_lo = np.zeros(self.shape, dtype=np.float64)
        # Shift by first element x0 and keep exact (b_mean, b_mean_lo) via TwoSum so huge
        # offsets like [2^53, 2^53+2] merged with [2^53+2] produce exact variance 4/3!
        # S1-P1-05: Use exact 0-ULP dyadic frexp/ldexp prescaling (never non-dyadic `/mag`).
        x0 = np.asarray(arr[0], dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            shifted = arr - x0
        if bool(np.isfinite(shifted).all()):
            delta_mean = np.asarray(neumaier_sum_fp64(shifted, axis=0), dtype=np.float64) / float(
                n_b
            )
            b_mean, b_mean_lo = _two_sum_np(x0, delta_mean)
            with np.errstate(over="ignore", invalid="ignore"):
                diff = shifted - delta_mean
                diff_sq = diff * diff
            if bool(np.isfinite(diff_sq).all()):
                b_m2 = np.asarray(neumaier_sum_fp64(diff_sq, axis=0), dtype=np.float64)
            else:
                d_mag = np.max(np.abs(diff), axis=0)
                fin_dm = np.isfinite(d_mag) & (d_mag > 0.0)
                _, e_d = np.frexp(np.where(fin_dm, d_mag, 1.0))
                du = np.where(fin_dm, np.ldexp(diff, -e_d), np.where(d_mag == 0.0, 0.0, diff))
                with np.errstate(over="ignore", invalid="ignore"):
                    u_m2 = np.asarray(neumaier_sum_fp64(du * du, axis=0), dtype=np.float64)
                    b_m2 = np.where(
                        fin_dm, np.ldexp(u_m2, 2 * e_d), np.where(d_mag == 0.0, 0.0, u_m2)
                    )
        else:
            mag = np.max(np.abs(arr), axis=0)
            fin_mag = np.isfinite(mag) & (mag > 0.0)
            _, e_g = np.frexp(np.where(fin_mag, mag, 1.0))
            u = np.where(fin_mag, np.ldexp(arr, -e_g), arr)
            u0 = np.asarray(u[0], dtype=np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                u_shift = u - u0
            u_dm = np.asarray(neumaier_sum_fp64(u_shift, axis=0), dtype=np.float64) / float(n_b)
            u_mean, u_mean_lo = _two_sum_np(u0, u_dm)
            with np.errstate(over="ignore", invalid="ignore"):
                u_diff = u_shift - u_dm
                u_m2 = np.asarray(neumaier_sum_fp64(u_diff * u_diff, axis=0), dtype=np.float64)
                b_mean = np.asarray(
                    np.where(fin_mag, np.ldexp(u_mean, e_g), u_mean), dtype=np.float64
                )
                b_mean_lo = np.asarray(
                    np.where(fin_mag, np.ldexp(u_mean_lo, e_g), 0.0), dtype=np.float64
                )
                b_m2 = np.where(fin_mag, np.ldexp(u_m2, 2 * e_g), np.where(mag == 0.0, 0.0, u_m2))
        other = WelfordOnlineStats(
            shape=sub_shape, count=n_b, mean=b_mean, m2=b_m2, mean_lo=b_mean_lo
        )
        self.merge(other)

    def merge(self, other: WelfordOnlineStats) -> None:
        """Merge another ``WelfordOnlineStats`` accumulator using compensated Chan's formula."""
        if other.count == 0:
            return
        if other.mean is None or other.m2 is None or other.mean_lo is None:
            raise RuntimeError("other WelfordOnlineStats buffers are uninitialized")
        if self.count == 0:
            self.shape = other.shape
            self.count = other.count
            self.mean = other.mean.copy()
            self.m2 = other.m2.copy()
            self.mean_lo = other.mean_lo.copy()
            return
        if self.mean is None or self.m2 is None or self.mean_lo is None:
            raise RuntimeError("WelfordOnlineStats buffers are uninitialized")
        if self.shape != other.shape:
            raise ValueError(f"Shape mismatch in Welford merge: {self.shape} vs {other.shape}")
        n_a = float(self.count)
        n_b = float(other.count)
        n_ab = n_a + n_b
        coef = (n_a * n_b) / n_ab
        with np.errstate(over="ignore", invalid="ignore"):
            raw_delta = other.mean - self.mean
        if bool(np.isfinite(raw_delta).all()):
            delta = raw_delta + (other.mean_lo - self.mean_lo)
            s1, e1 = _two_sum_np(self.mean, delta * (n_b / n_ab))
            self.mean, self.mean_lo = _two_sum_np(s1, self.mean_lo + e1)
            # Pass 9B #17 & 12B P2-2: Scale delta BEFORE squaring; suppress expected overflow
            # warning when true merged M2 exceeds DBL_MAX (e.g. merging [0] + [1e200])!
            with np.errstate(over="ignore"):
                if coef <= 1.0:
                    delta_sq_term = (delta * coef) * delta
                else:
                    d_scaled = delta * math.sqrt(coef)
                    delta_sq_term = d_scaled * d_scaled
        else:
            half_delta = 0.5 * other.mean - 0.5 * self.mean
            self.mean = (n_a / n_ab) * self.mean + (n_b / n_ab) * other.mean
            self.mean_lo = np.zeros_like(self.mean, dtype=np.float64)
            m_h, e_h = np.frexp(half_delta)
            m_c, e_c = math.frexp(coef)
            with np.errstate(over="ignore"):
                delta_sq_term = np.ldexp(m_h * m_h * m_c, 2 * e_h + e_c + 2)
        with np.errstate(over="ignore"):
            self.m2 = self.m2 + other.m2 + delta_sq_term
        self.count += other.count

    def variance(self, ddof: int = 1) -> np.ndarray | float:
        """Return non-negative variance; returns ``0.0`` safely when ``count <= ddof``."""
        d = _validate_ddof(ddof)
        if self.m2 is None:
            raise RuntimeError("WelfordOnlineStats.m2 buffer is uninitialized")
        if self.count <= d:
            if self.shape == ():
                return 0.0
            return np.zeros(self.shape, dtype=np.float64)
        var = np.maximum(self.m2 / float(self.count - d), 0.0)
        if self.shape == ():
            return float(var)
        return var

    def std(self, ddof: int = 1) -> np.ndarray | float:
        """Return standard deviation with safe ``count <= ddof`` guard."""
        var = self.variance(ddof=ddof)
        if isinstance(var, float):
            return math.sqrt(var)
        return np.sqrt(var)


@dataclass
class WelfordOnlineCovariance:
    """Single-pass FP64 Welford/Pebay online multivariate mean & covariance (TwoSum-compensated)."""

    dim: int
    count: int = 0
    mean: np.ndarray | None = None
    co_moment: np.ndarray | None = None
    mean_lo: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")
        if self.mean is None:
            self.mean = np.zeros((self.dim,), dtype=np.float64)
        else:
            self.mean = _as_strict_f64_array(self.mean, "mean").copy()
        if self.co_moment is None:
            self.co_moment = np.zeros((self.dim, self.dim), dtype=np.float64)
        else:
            self.co_moment = _as_strict_f64_array(self.co_moment, "co_moment").copy()
        if self.mean_lo is None:
            self.mean_lo = np.zeros((self.dim,), dtype=np.float64)
        else:
            self.mean_lo = _as_strict_f64_array(self.mean_lo, "mean_lo").copy()

    def update(self, x: np.ndarray) -> None:
        """Incorporate a single observation vector of length ``dim``."""
        arr = _as_strict_f64_array(x, "x")
        if arr.shape != (self.dim,):
            raise ValueError(f"Expected vector of shape ({self.dim},), got {arr.shape}")
        if self.mean is None or self.co_moment is None or self.mean_lo is None:
            raise RuntimeError("WelfordOnlineCovariance buffers are uninitialized")
        self.count += 1
        n_f = float(self.count)
        with np.errstate(over="ignore", invalid="ignore"):
            raw_delta = arr - self.mean
        if bool(np.isfinite(raw_delta).all()):
            delta = raw_delta - self.mean_lo
            s1, e1 = _two_sum_np(self.mean, delta / n_f)
            self.mean, self.mean_lo = _two_sum_np(s1, self.mean_lo + e1)
            delta2 = (arr - self.mean) - self.mean_lo
            with np.errstate(over="ignore"):
                outer_t = np.outer(delta, delta2)
            self.co_moment = self.co_moment + outer_t
        else:
            # Pass 11B P2-2: Overflow-safe incremental covariance update on [-1e308, 1e308].
            half_d = 0.5 * arr - 0.5 * self.mean
            self.mean = ((n_f - 1.0) / n_f) * self.mean + (1.0 / n_f) * arr
            self.mean_lo = np.zeros_like(self.mean, dtype=np.float64)
            half_d2 = 0.5 * arr - 0.5 * self.mean
            m1, e1_f = np.frexp(half_d)
            m2, e2_f = np.frexp(half_d2)
            with np.errstate(over="ignore"):
                outer_t = np.ldexp(np.outer(m1, m2), e1_f[:, None] + e2_f[None, :] + 2)
            self.co_moment = self.co_moment + outer_t
        self.co_moment = 0.5 * self.co_moment + 0.5 * self.co_moment.T

    def update_batch(self, batch: np.ndarray) -> None:
        """Incorporate an ``[N, dim]`` observation matrix via exact compensated Pebay merge."""
        arr = _as_strict_f64_array(batch, "batch")
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"Expected 2D array [N, {self.dim}], got {arr.shape}")
        n_b = arr.shape[0]
        if n_b == 0:
            return
        x0 = arr[0]
        with np.errstate(over="ignore", invalid="ignore"):
            shifted = arr - x0[None, :]
        if bool(np.isfinite(shifted).all()):
            delta_mean = np.asarray(neumaier_sum_fp64(shifted, axis=0), dtype=np.float64) / float(
                n_b
            )
            b_mean, b_mean_lo = _two_sum_np(x0, delta_mean)
            with np.errstate(over="ignore", invalid="ignore"):
                centered = shifted - delta_mean[None, :]
                b_cm = centered.T @ centered
            if not bool(np.isfinite(b_cm).all()):
                c_mag = np.max(np.abs(centered), axis=0)
                fin_cm = np.isfinite(c_mag) & (c_mag > 0.0)
                _, e_c = np.frexp(np.where(fin_cm, c_mag, 1.0))
                cu = np.where(
                    fin_cm[None, :],
                    np.ldexp(centered, -e_c[None, :]),
                    np.where(c_mag[None, :] == 0.0, 0.0, centered),
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    u_cm = cu.T @ cu
                    fin_pair = fin_cm[:, None] & fin_cm[None, :]
                    b_cm = np.where(fin_pair, np.ldexp(u_cm, e_c[:, None] + e_c[None, :]), u_cm)
            with np.errstate(over="ignore", invalid="ignore"):
                b_cm = 0.5 * b_cm + 0.5 * b_cm.T
        else:
            mag = np.max(np.abs(arr), axis=0)
            fin_mag = np.isfinite(mag) & (mag > 0.0)
            _, e_g = np.frexp(np.where(fin_mag, mag, 1.0))
            u = np.where(fin_mag[None, :], np.ldexp(arr, -e_g[None, :]), arr)
            u0 = u[0]
            with np.errstate(over="ignore", invalid="ignore"):
                u_shift = u - u0[None, :]
            u_dm = np.asarray(neumaier_sum_fp64(u_shift, axis=0), dtype=np.float64) / float(n_b)
            u_mean, u_mean_lo = _two_sum_np(u0, u_dm)
            with np.errstate(over="ignore", invalid="ignore"):
                u_centered = u_shift - u_dm[None, :]
                u_cm = u_centered.T @ u_centered
                b_mean = np.where(fin_mag, np.ldexp(u_mean, e_g), u_mean)
                b_mean_lo = np.where(fin_mag, np.ldexp(u_mean_lo, e_g), 0.0)
                fin_pair = fin_mag[:, None] & fin_mag[None, :]
                b_cm = np.where(fin_pair, np.ldexp(u_cm, e_g[:, None] + e_g[None, :]), u_cm)
                b_cm = 0.5 * b_cm + 0.5 * b_cm.T
        self.merge(
            WelfordOnlineCovariance(
                dim=self.dim, count=n_b, mean=b_mean, co_moment=b_cm, mean_lo=b_mean_lo
            )
        )

    def merge(self, other: WelfordOnlineCovariance) -> None:
        """Exact compensated parallel Pebay (2008) merge of two covariance accumulators."""
        if other.count == 0:
            return
        if other.dim != self.dim:
            raise ValueError(f"Dimension mismatch: {self.dim} vs {other.dim}")
        if other.mean is None or other.co_moment is None or other.mean_lo is None:
            raise RuntimeError("other WelfordOnlineCovariance buffers are uninitialized")
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean.copy()
            self.co_moment = other.co_moment.copy()
            self.mean_lo = other.mean_lo.copy()
            return
        if self.mean is None or self.co_moment is None or self.mean_lo is None:
            raise RuntimeError("WelfordOnlineCovariance buffers are uninitialized")
        n_a = float(self.count)
        n_b = float(other.count)
        n_ab = n_a + n_b
        coef = (n_a * n_b) / n_ab
        with np.errstate(over="ignore", invalid="ignore"):
            raw_delta = other.mean - self.mean
        if bool(np.isfinite(raw_delta).all()):
            delta = raw_delta + (other.mean_lo - self.mean_lo)
            s1, e1 = _two_sum_np(self.mean, delta * (n_b / n_ab))
            self.mean, self.mean_lo = _two_sum_np(s1, self.mean_lo + e1)
            with np.errstate(over="ignore"):
                if coef <= 1.0:
                    outer_term = np.outer(delta * coef, delta)
                else:
                    d_scaled = delta * math.sqrt(coef)
                    outer_term = np.outer(d_scaled, d_scaled)
        else:
            # Pass 11B P2-2: Overflow-safe covariance merge on [-1e308, 1e308].
            half_delta = 0.5 * other.mean - 0.5 * self.mean
            self.mean = (n_a / n_ab) * self.mean + (n_b / n_ab) * other.mean
            self.mean_lo = np.zeros_like(self.mean, dtype=np.float64)
            m_h, e_h = np.frexp(half_delta)
            m_c, e_c = math.frexp(coef)
            with np.errstate(over="ignore"):
                outer_term = np.ldexp(
                    np.outer(m_h, m_h) * m_c, e_h[:, None] + e_h[None, :] + e_c + 2
                )
        with np.errstate(over="ignore"):
            self.co_moment = self.co_moment + other.co_moment + outer_term
            self.co_moment = 0.5 * self.co_moment + 0.5 * self.co_moment.T
        self.count += other.count

    def covariance(self, ddof: int = 1) -> np.ndarray:
        """Return symmetric covariance matrix; returns zeros safely when ``count <= ddof``."""
        d = _validate_ddof(ddof)
        if self.co_moment is None:
            raise RuntimeError("WelfordOnlineCovariance.co_moment buffer is uninitialized")
        if self.count <= d:
            return np.zeros((self.dim, self.dim), dtype=np.float64)
        cov = self.co_moment / float(self.count - d)
        return 0.5 * cov + 0.5 * cov.T

    def correlation(self, ddof: int = 1) -> np.ndarray:
        """Return correlation matrix with zero-variance channels safely guarded."""
        cov = self.covariance(ddof=ddof)
        diag = np.maximum(np.diag(cov), 0.0)
        sd = np.sqrt(diag)
        denom = np.outer(sd, sd)
        corr = np.zeros_like(cov)
        valid = denom > 0.0
        corr[valid] = cov[valid] / denom[valid]
        np.fill_diagonal(corr, np.where(sd > 0.0, 1.0, 0.0))
        return np.clip(corr, -1.0, 1.0)


def welford_mean_var_fp64(
    x: np.ndarray,
    *,
    axis: int = 0,
    ddof: int = 1,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Compute exact cancellation-free FP64 mean and variance via Welford."""
    d = _validate_ddof(ddof)
    arr = _as_strict_f64_array(x, "x")
    if arr.ndim == 0:
        return float(arr), 0.0
    moved = np.moveaxis(arr, axis, 0)
    stats = WelfordOnlineStats(shape=moved.shape[1:])
    stats.update_batch(moved)
    if stats.mean is None:
        raise RuntimeError("WelfordOnlineStats.mean buffer is uninitialized")
    mean_out: np.ndarray | float = float(stats.mean) if moved.shape[1:] == () else stats.mean
    return mean_out, stats.variance(ddof=d)


def welford_cov_fp64(x: np.ndarray, *, ddof: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact cancellation-free FP64 mean and covariance matrix of ``[N, D]``."""
    d = _validate_ddof(ddof)
    arr = _as_strict_f64_array(x, "x")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    acc = WelfordOnlineCovariance(dim=arr.shape[1])
    acc.update_batch(arr)
    if acc.mean is None:
        raise RuntimeError("WelfordOnlineCovariance.mean buffer is uninitialized")
    return acc.mean, acc.covariance(ddof=d)


# ---------------------------------------------------------------------------
# Numerically Stable Log-Sum-Exp, Softmax, Log-Softmax, Softcap
# ---------------------------------------------------------------------------


def _peak_shifted_log1p(
    arr: np.ndarray, ax: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(max_val, finite_max, safe_max, shifted, log1p_rest)`` excluding one peak slot."""
    max_val = np.max(arr, axis=ax, keepdims=True)
    finite_max = np.isfinite(max_val)
    safe_max = np.where(finite_max, max_val, 0.0)
    idx_max = np.argmax(np.where(np.isnan(arr), -np.inf, arr), axis=ax, keepdims=True)
    pos_shape = tuple(arr.shape[ax] if i == ax else 1 for i in range(arr.ndim))
    is_peak = np.arange(arr.shape[ax], dtype=np.intp).reshape(pos_shape) == idx_max
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        shifted = np.where(finite_max, arr - safe_max, -np.inf)
        rest_exps = np.where(finite_max & (~is_peak), np.exp(shifted), 0.0)
        rest_sum = np.asarray(
            neumaier_sum_fp64(rest_exps, axis=ax, keepdims=True), dtype=np.float64
        )
        log1p_rest = np.log1p(rest_sum)
    return max_val, finite_max, safe_max, shifted, log1p_rest


def stable_logsumexp_fp64(
    x: np.ndarray,
    axis: int = -1,
    *,
    keepdims: bool = False,
) -> np.ndarray | float:
    """Numerically stable FP64 log-sum-exp via ``m + log1p(sum_{i!=peak} exp(x_i - m))``."""
    arr = _as_strict_f64_array(x, "x")
    if arr.size == 0:
        raise ValueError("stable_logsumexp_fp64 received empty input")
    if arr.ndim == 0:
        if axis not in (0, -1):
            raise np.exceptions.AxisError(axis, 0)
        return np.array(float(arr), dtype=np.float64) if keepdims else float(arr)
    ax = axis if axis >= 0 else axis + arr.ndim
    if ax < 0 or ax >= arr.ndim:
        raise np.exceptions.AxisError(axis, arr.ndim)
    max_val, finite_max, safe_max, _, log1p_rest = _peak_shifted_log1p(arr, ax)
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.where(finite_max, safe_max + log1p_rest, max_val)
    has_nan = np.any(np.isnan(arr), axis=ax, keepdims=True)
    out = np.where(has_nan, np.nan, out)
    if not keepdims:
        out = np.squeeze(out, axis=ax)
        if out.ndim == 0:
            return float(out)
    return out


def stable_softmax_fp64(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable FP64 softmax; all-``-inf`` slices return exact ``0.0`` (zero NaNs)."""
    arr = _as_strict_f64_array(x, "x")
    if arr.size == 0:
        raise ValueError("stable_softmax_fp64 received empty input")
    if arr.ndim == 0:
        if axis not in (0, -1):
            raise np.exceptions.AxisError(axis, 0)
        v = float(arr)
        if math.isnan(v) or math.isinf(v) and v > 0.0:
            return np.array(math.nan, dtype=np.float64)
        return np.array(0.0 if math.isinf(v) else 1.0, dtype=np.float64)
    ax = axis if axis >= 0 else axis + arr.ndim
    if ax < 0 or ax >= arr.ndim:
        raise np.exceptions.AxisError(axis, arr.ndim)
    max_val = np.max(arr, axis=ax, keepdims=True)
    all_neg_inf = np.isneginf(max_val)
    finite_max = np.isfinite(max_val)
    safe_max = np.where(finite_max, max_val, 0.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        exps = np.where(all_neg_inf, 0.0, np.exp(arr - safe_max))
        denom = np.asarray(neumaier_sum_fp64(exps, axis=ax, keepdims=True), dtype=np.float64)
        out = np.where(
            finite_max & (denom > 0.0),
            exps / np.where(denom > 0.0, denom, 1.0),
            np.where(all_neg_inf, 0.0, np.nan),
        )
    has_nan = np.any(np.isnan(arr), axis=ax, keepdims=True)
    return np.where(has_nan, np.nan, out)


def stable_log_softmax_fp64(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Direct FP64 log-softmax via ``(x - m) - log1p(sum_{i!=peak} exp(x_i - m))`` (<=0.5 ULP)."""
    arr = _as_strict_f64_array(x, "x")
    if arr.size == 0:
        raise ValueError("stable_log_softmax_fp64 received empty input")
    if arr.ndim == 0:
        if axis not in (0, -1):
            raise np.exceptions.AxisError(axis, 0)
        v = float(arr)
        if math.isnan(v) or (math.isinf(v) and v > 0.0):
            return np.array(math.nan, dtype=np.float64)
        return np.array(-math.inf if math.isinf(v) else 0.0, dtype=np.float64)
    ax = axis if axis >= 0 else axis + arr.ndim
    if ax < 0 or ax >= arr.ndim:
        raise np.exceptions.AxisError(axis, arr.ndim)
    max_val, finite_max, _, shifted, log1p_rest = _peak_shifted_log1p(arr, ax)
    all_neg_inf = np.isneginf(max_val)
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.where(
            finite_max,
            shifted - log1p_rest,
            np.where(all_neg_inf, -np.inf, np.nan),
        )
    has_nan = np.any(np.isnan(arr), axis=ax, keepdims=True)
    return np.where(has_nan, np.nan, out)


def softcap_fp64_torch(logits: torch.Tensor, cap: float = 30.0) -> torch.Tensor:
    """Evaluate ``cap * tanh(logits / cap)`` strictly in IEEE FP64."""
    if isinstance(cap, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise ValueError(f"softcap must be positive and finite, got {cap!r}")
    cap_f = float(cap)
    if not math.isfinite(cap_f) or cap_f <= 0.0:
        raise ValueError(f"softcap must be positive and finite, got {cap!r}")
    x64 = logits.to(torch.float64)
    return cap_f * torch.tanh(x64 / cap_f)


def stable_softmax_fp64_torch(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """FP64-accumulated stable softmax on PyTorch tensors with all-``-inf`` -> ``0.0`` guard."""
    x64 = logits.to(torch.float64)
    max_val = torch.amax(x64, dim=dim, keepdim=True)
    all_neg_inf = torch.isneginf(max_val)
    safe_max = torch.where(torch.isfinite(max_val), max_val, torch.zeros_like(max_val))
    exps = torch.where(all_neg_inf, torch.zeros_like(x64), torch.exp(x64 - safe_max))
    denom = torch.sum(exps, dim=dim, keepdim=True)
    safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
    return torch.where((denom > 0.0) & (~all_neg_inf), exps / safe_denom, torch.zeros_like(exps))


# ---------------------------------------------------------------------------
# Exact Off-Switch Drift & FP64 Differential Parity Assertions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriftAuditResult:
    """Audit receipt for ``enabled=False => 0.00e+00`` bit-exact invariance."""

    label: str
    max_abs_diff: float
    exact_bytes_equal: bool
    sha256_actual: str
    sha256_baseline: str


@dataclass(frozen=True)
class ParityAuditResult:
    """Audit receipt for scale-aware FP64 differential parity verification."""

    label: str
    max_abs_err: float
    max_rel_err: float
    scale_inf_norm: float
    abs_threshold: float
    passed: bool


def _to_numpy_contiguous(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, np.ma.MaskedArray):
        raise TypeError("array must not be a numpy.ma.MaskedArray")
    if isinstance(x, torch.Tensor):
        return np.ascontiguousarray(x.detach().cpu().numpy())
    return np.ascontiguousarray(np.asarray(x))


def assert_zero_drift_disabled(
    actual: np.ndarray | torch.Tensor,
    baseline: np.ndarray | torch.Tensor,
    *,
    label: str = "module",
) -> DriftAuditResult:
    """Assert literal ``0.00e+00`` residual drift AND bit-identical raw bytes.

    Raises ``AssertionError`` on any shape, dtype, value, or raw-byte discrepancy.
    """
    a = _to_numpy_contiguous(actual)
    b = _to_numpy_contiguous(baseline)
    if a.shape != b.shape:
        raise AssertionError(f"[{label}] shape mismatch: {a.shape} != {b.shape}")
    if a.dtype != b.dtype:
        raise AssertionError(f"[{label}] dtype mismatch: {a.dtype} != {b.dtype}")

    sha_a = hashlib.sha256(a.tobytes()).hexdigest()
    sha_b = hashlib.sha256(b.tobytes()).hexdigest()
    exact_bytes = sha_a == sha_b

    if a.size == 0:
        max_diff = 0.0
    else:
        af = a.astype(np.float64)
        bf = b.astype(np.float64)
        if np.isnan(af).any() or np.isnan(bf).any():
            raise AssertionError(f"[{label}] NaN encountered in drift check")
        both_same_inf = np.isinf(af) & (af == bf)
        with np.errstate(over="ignore", invalid="ignore"):
            diff = np.where(both_same_inf, 0.0, np.abs(af - bf))
        if np.isnan(diff).any():
            raise AssertionError(f"[{label}] NaN encountered in drift check")
        max_diff = float(np.max(diff))

    if max_diff != 0.0 or not exact_bytes:
        raise AssertionError(
            f"[{label}] non-zero disabled drift: max_abs_diff={max_diff:.3e}, "
            f"exact_bytes_equal={exact_bytes} (sha_a={sha_a[:12]}, sha_b={sha_b[:12]})"
        )
    return DriftAuditResult(
        label=label,
        max_abs_diff=max_diff,
        exact_bytes_equal=exact_bytes,
        sha256_actual=sha_a,
        sha256_baseline=sha_b,
    )


def assert_fp64_parity(
    actual: np.ndarray | torch.Tensor,
    reference_fp64: np.ndarray | torch.Tensor,
    *,
    tol: float = 1e-6,
    scale_ref: np.ndarray | torch.Tensor | None = None,
    label: str = "kernel",
) -> ParityAuditResult:
    """Verify ``max_abs_err <= tol * max(1.0, ||scale_ref||_inf)`` against FP64 reference.

    Matches the V15 Blackwell numerical gate (§18.4.2) which scales linearly with value
    magnitude once ``||V||_inf > 1.0`` (since ``ulp_FP32(100) = 7.63e-6 > 1e-6``).
    """
    a = _to_numpy_contiguous(actual).astype(np.float64)
    r = _to_numpy_contiguous(reference_fp64).astype(np.float64)
    if a.shape != r.shape:
        raise AssertionError(f"[{label}] shape mismatch: {a.shape} != {r.shape}")
    if not np.isfinite(a).all() or not np.isfinite(r).all():
        raise AssertionError(f"[{label}] non-finite values detected in parity check")

    if not math.isfinite(float(tol)) or float(tol) < 0.0:
        raise AssertionError(f"[{label}] tol must be finite and non-negative, got {tol!r}")
    if scale_ref is None:
        s_arr = r
    else:
        s_arr = _to_numpy_contiguous(scale_ref).astype(np.float64)
        if not np.isfinite(s_arr).all():
            raise AssertionError(f"[{label}] non-finite values detected in scale_ref")

    scale_inf = float(np.max(np.abs(s_arr))) if s_arr.size > 0 else 0.0
    denom_scale = max(1.0, scale_inf)
    abs_thresh = float(tol) * denom_scale

    if a.size == 0:
        max_abs_err = 0.0
        max_rel_err = 0.0
        passed = True
    else:
        with np.errstate(over="ignore"):
            raw_diff = np.abs(a - r)
        if np.isfinite(raw_diff).all():
            max_abs_err = float(np.max(raw_diff))
            max_rel_err = max_abs_err / denom_scale
        else:
            # Overflow-safe half-scaled ratio so finite (DBL_MAX, -DBL_MAX) with
            # scale_ref=DBL_MAX computes exact max_rel_err=2.0 instead of inf <= inf!
            max_half_diff = float(np.max(np.abs(0.5 * a - 0.5 * r)))
            max_rel_err = max_half_diff / (0.5 * denom_scale)
            max_abs_err = float(2.0 * max_half_diff)
        # Pass 9B P2 #19: Exact equality when tol == 0.0 (never let q / DBL_MAX underflow to 0!).
        passed = (max_abs_err == 0.0) if float(tol) == 0.0 else (max_rel_err <= float(tol))
    if not passed:
        raise AssertionError(
            f"[{label}] FP64 parity FAILED: max_abs_err={max_abs_err:.3e} > "
            f"threshold={abs_thresh:.3e} (tol={tol:.1e}, scale_inf={scale_inf:.3e}, "
            f"max_rel_err={max_rel_err:.3e})"
        )
    return ParityAuditResult(
        label=label,
        max_abs_err=max_abs_err,
        max_rel_err=max_rel_err,
        scale_inf_norm=scale_inf,
        abs_threshold=abs_thresh,
        passed=passed,
    )
