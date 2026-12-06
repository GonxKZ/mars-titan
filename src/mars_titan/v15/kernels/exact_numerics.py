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

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

# Exact IEEE binary64 Veltkamp splitter: 2^27 + 1 (53-bit significand -> 26+27 split).
_VELTKAMP_SPLIT_F64: float = float((1 << 27) + 1)
# Threshold above which Veltkamp split can overflow (~2^996); rescale when exceeded.
_VELTKAMP_OVERFLOW_THRESH: float = float(2.0**996)
_VELTKAMP_RESCALE_DOWN: float = float(2.0**-28)
_VELTKAMP_RESCALE_UP: float = float(2.0**28)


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

    Uses ``math.fma`` when available (Python >= 3.13) and exact Veltkamp/Dekker
    splitting with overflow rescaling in Python 3.12 (100% portable across ARM64/x86-64).
    """
    a_f = float(a)
    b_f = float(b)
    p = a_f * b_f
    if not math.isfinite(p):
        return p, 0.0
    if hasattr(math, "fma"):
        return p, float(math.fma(a_f, b_f, -p))  # type: ignore[attr-defined]

    scale = 1.0
    a_s, b_s = a_f, b_f
    if abs(a_s) > _VELTKAMP_OVERFLOW_THRESH:
        a_s *= _VELTKAMP_RESCALE_DOWN
        scale *= _VELTKAMP_RESCALE_UP
    if abs(b_s) > _VELTKAMP_OVERFLOW_THRESH:
        b_s *= _VELTKAMP_RESCALE_DOWN
        scale *= _VELTKAMP_RESCALE_UP

    ca = _VELTKAMP_SPLIT_F64 * a_s
    a_hi = ca - (ca - a_s)
    a_lo = a_s - a_hi

    cb = _VELTKAMP_SPLIT_F64 * b_s
    b_hi = cb - (cb - b_s)
    b_lo = b_s - b_hi

    p_s = a_s * b_s
    err_s = ((a_hi * b_hi - p_s) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, err_s * scale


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
    x = np.asarray(arr, dtype=np.float64)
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


def _neumaier_1d(seq: np.ndarray) -> float:
    total = 0.0
    comp = 0.0
    n = seq.shape[0]
    for idx in range(n):
        v = float(seq[idx])
        if math.isnan(v):
            return math.nan
        t = total + v
        if not math.isfinite(t):
            # Continue IEEE propagation on remaining items so (+inf, -inf) or (+inf, NaN) => NaN.
            acc = t
            for j in range(idx + 1, n):
                acc = acc + float(seq[j])
            return acc
        if abs(total) >= abs(v):
            comp += (total - t) + v
        else:
            comp += (v - t) + total
        total = t
    return total + comp


def _kahan_1d(seq: np.ndarray) -> float:
    total = 0.0
    comp = 0.0
    n = seq.shape[0]
    for idx in range(n):
        v = float(seq[idx])
        if math.isnan(v):
            return math.nan
        y = v - comp
        t = total + y
        if not math.isfinite(t):
            acc = t
            for j in range(idx + 1, n):
                acc = acc + float(seq[j])
            return acc
        comp = (t - total) - y
        total = t
    return total


def _twosum_dd64_1d(seq: np.ndarray) -> tuple[float, float]:
    hi = 0.0
    lo = 0.0
    n = seq.shape[0]
    for idx in range(n):
        v = float(seq[idx])
        if math.isnan(v):
            return math.nan, math.nan
        s, e = two_sum(hi, v)
        if not math.isfinite(s):
            acc = s
            for j in range(idx + 1, n):
                acc = acc + float(seq[j])
            return float(acc), 0.0
        lo = lo + e
        hi, lo = two_sum(s, lo)
    return float(hi), float(lo)


def neumaier_sum_fp64(
    values: np.ndarray | list[float] | tuple[float, ...],
    axis: int | None = None,
    *,
    keepdims: bool = False,
) -> np.ndarray | float:
    """Neumaier (1974) improved Kahan-Babuska compensated sum in IEEE FP64.

    Handles inputs where ``|x_i| > |running_sum|`` without losing low-order bits.
    """
    return _reduce_1d_axis(
        np.asarray(values, dtype=np.float64), axis, _neumaier_1d, keepdims=keepdims
    )


def kahan_sum_fp64(
    values: np.ndarray | list[float] | tuple[float, ...],
    axis: int | None = None,
    *,
    keepdims: bool = False,
) -> np.ndarray | float:
    """Classical Kahan compensated summation in IEEE FP64."""
    return _reduce_1d_axis(np.asarray(values, dtype=np.float64), axis, _kahan_1d, keepdims=keepdims)


def two_sum_reduce_fp64(
    values: np.ndarray | list[float] | tuple[float, ...],
    axis: int | None = None,
    *,
    return_pair: bool = False,
    keepdims: bool = False,
) -> np.ndarray | float | tuple[float, float]:
    """Knuth ``TwoSum`` Double-Double compensated reduction in IEEE FP64."""
    arr = np.asarray(values, dtype=np.float64)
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
            self.mean = np.asarray(self.mean, dtype=np.float64).copy()
            self.shape = self.mean.shape
        if self.m2 is None:
            self.m2 = np.zeros(self.shape, dtype=np.float64)
        else:
            self.m2 = np.asarray(self.m2, dtype=np.float64).copy()
        if self.mean_lo is None:
            self.mean_lo = np.zeros(self.shape, dtype=np.float64)
        else:
            self.mean_lo = np.asarray(self.mean_lo, dtype=np.float64).copy()

    def update(self, x: float | np.ndarray) -> None:
        """Incorporate a single observation ``x``."""
        arr = np.asarray(x, dtype=np.float64)
        if self.count == 0 and self.shape == () and arr.ndim > 0:
            self.shape = arr.shape
            self.mean = np.zeros(self.shape, dtype=np.float64)
            self.m2 = np.zeros(self.shape, dtype=np.float64)
            self.mean_lo = np.zeros(self.shape, dtype=np.float64)
        assert self.mean is not None and self.m2 is not None and self.mean_lo is not None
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
        arr = np.asarray(batch, dtype=np.float64)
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
        # Pass 10B P2-3: Fallback to max-magnitude prescaling if arr - x0 overflows.
        x0 = np.asarray(arr[0], dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            shifted = arr - x0
        if bool(np.isfinite(shifted).all()):
            delta_mean = np.asarray(neumaier_sum_fp64(shifted, axis=0), dtype=np.float64) / float(
                n_b
            )
            b_mean, b_mean_lo = _two_sum_np(x0, delta_mean)
            diff = shifted - delta_mean
            with np.errstate(over="ignore"):
                diff_sq = diff * diff
            if bool(np.isfinite(diff_sq).all()):
                b_m2 = np.asarray(neumaier_sum_fp64(diff_sq, axis=0), dtype=np.float64)
            else:
                d_mag = np.max(np.abs(diff), axis=0)
                safe_dm = np.where(d_mag > 0.0, d_mag, 1.0)
                du = np.where(d_mag > 0.0, diff / safe_dm, 0.0)
                u_m2 = np.asarray(neumaier_sum_fp64(du * du, axis=0), dtype=np.float64)
                m_u, e_u = np.frexp(u_m2)
                m_d, e_d = np.frexp(d_mag)
                with np.errstate(over="ignore"):
                    b_m2 = np.where(d_mag > 0.0, np.ldexp(m_u * m_d * m_d, e_u + 2 * e_d), 0.0)
        else:
            mag = np.max(np.abs(arr), axis=0)
            safe_mag = np.where(mag > 0.0, mag, 1.0)
            u = np.where(mag > 0.0, arr / safe_mag, 0.0)
            u_mean = np.asarray(neumaier_sum_fp64(u, axis=0), dtype=np.float64) / float(n_b)
            u_diff = u - u_mean
            u_m2 = np.asarray(neumaier_sum_fp64(u_diff * u_diff, axis=0), dtype=np.float64)
            b_mean = np.asarray(u_mean * mag, dtype=np.float64)
            b_mean_lo = np.zeros_like(b_mean, dtype=np.float64)
            m_u, e_u = np.frexp(u_m2)
            m_g, e_g = np.frexp(mag)
            with np.errstate(over="ignore"):
                b_m2 = np.where(mag > 0.0, np.ldexp(m_u * m_g * m_g, e_u + 2 * e_g), 0.0)
        other = WelfordOnlineStats(
            shape=sub_shape, count=n_b, mean=b_mean, m2=b_m2, mean_lo=b_mean_lo
        )
        self.merge(other)

    def merge(self, other: WelfordOnlineStats) -> None:
        """Merge another ``WelfordOnlineStats`` accumulator using compensated Chan's formula."""
        if other.count == 0:
            return
        assert other.mean is not None and other.m2 is not None and other.mean_lo is not None
        if self.count == 0:
            self.shape = other.shape
            self.count = other.count
            self.mean = other.mean.copy()
            self.m2 = other.m2.copy()
            self.mean_lo = other.mean_lo.copy()
            return
        assert self.mean is not None and self.m2 is not None and self.mean_lo is not None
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
        assert self.m2 is not None
        if self.count <= ddof:
            if self.shape == ():
                return 0.0
            return np.zeros(self.shape, dtype=np.float64)
        var = np.maximum(self.m2 / float(self.count - ddof), 0.0)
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
            self.mean = np.asarray(self.mean, dtype=np.float64).copy()
        if self.co_moment is None:
            self.co_moment = np.zeros((self.dim, self.dim), dtype=np.float64)
        else:
            self.co_moment = np.asarray(self.co_moment, dtype=np.float64).copy()
        if self.mean_lo is None:
            self.mean_lo = np.zeros((self.dim,), dtype=np.float64)
        else:
            self.mean_lo = np.asarray(self.mean_lo, dtype=np.float64).copy()

    def update(self, x: np.ndarray) -> None:
        """Incorporate a single observation vector of length ``dim``."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (self.dim,):
            raise ValueError(f"Expected vector of shape ({self.dim},), got {arr.shape}")
        assert self.mean is not None and self.co_moment is not None and self.mean_lo is not None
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
        arr = np.asarray(batch, dtype=np.float64)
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
            centered = shifted - delta_mean[None, :]
            with np.errstate(over="ignore"):
                b_cm = centered.T @ centered
            if not bool(np.isfinite(b_cm).all()):
                c_mag = np.max(np.abs(centered), axis=0)
                safe_cm = np.where(c_mag > 0.0, c_mag, 1.0)
                cu = np.where(c_mag[None, :] > 0.0, centered / safe_cm[None, :], 0.0)
                u_cm = cu.T @ cu
                m_u, e_u = np.frexp(u_cm)
                m_c, e_c = np.frexp(c_mag)
                with np.errstate(over="ignore"):
                    b_cm = np.ldexp(m_u * np.outer(m_c, m_c), e_u + e_c[:, None] + e_c[None, :])
            b_cm = 0.5 * b_cm + 0.5 * b_cm.T
        else:
            mag = np.max(np.abs(arr), axis=0)
            safe_mag = np.where(mag > 0.0, mag, 1.0)
            u = np.where(mag[None, :] > 0.0, arr / safe_mag[None, :], 0.0)
            u_mean = np.asarray(neumaier_sum_fp64(u, axis=0), dtype=np.float64) / float(n_b)
            u_centered = u - u_mean[None, :]
            u_cm = u_centered.T @ u_centered
            b_mean = u_mean * mag
            b_mean_lo = np.zeros_like(b_mean, dtype=np.float64)
            m_u, e_u = np.frexp(u_cm)
            m_g, e_g = np.frexp(mag)
            with np.errstate(over="ignore"):
                b_cm = np.ldexp(m_u * np.outer(m_g, m_g), e_u + e_g[:, None] + e_g[None, :])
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
        assert other.mean is not None and other.co_moment is not None and other.mean_lo is not None
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean.copy()
            self.co_moment = other.co_moment.copy()
            self.mean_lo = other.mean_lo.copy()
            return
        assert self.mean is not None and self.co_moment is not None and self.mean_lo is not None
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
        assert self.co_moment is not None
        if self.count <= ddof:
            return np.zeros((self.dim, self.dim), dtype=np.float64)
        cov = self.co_moment / float(self.count - ddof)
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
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        return float(arr), 0.0
    moved = np.moveaxis(arr, axis, 0)
    stats = WelfordOnlineStats(shape=moved.shape[1:])
    stats.update_batch(moved)
    assert stats.mean is not None
    mean_out: np.ndarray | float = float(stats.mean) if moved.shape[1:] == () else stats.mean
    return mean_out, stats.variance(ddof=ddof)


def welford_cov_fp64(x: np.ndarray, *, ddof: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact cancellation-free FP64 mean and covariance matrix of ``[N, D]``."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    acc = WelfordOnlineCovariance(dim=arr.shape[1])
    acc.update_batch(arr)
    assert acc.mean is not None
    return acc.mean, acc.covariance(ddof=ddof)


# ---------------------------------------------------------------------------
# Numerically Stable Log-Sum-Exp, Softmax, Log-Softmax, Softcap
# ---------------------------------------------------------------------------


def stable_logsumexp_fp64(
    x: np.ndarray,
    axis: int = -1,
    *,
    keepdims: bool = False,
) -> np.ndarray | float:
    """Numerically stable FP64 log-sum-exp with explicit all-``-inf`` guard (zero NaNs)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("stable_logsumexp_fp64 received empty input")
    max_val = np.max(arr, axis=axis, keepdims=True)
    # Guard rows where max_val == -inf or +inf so (x - max_val) never forms inf - inf.
    finite_max = np.isfinite(max_val)
    safe_max = np.where(finite_max, max_val, 0.0)
    with np.errstate(over="ignore", under="ignore"):
        shifted = np.where(finite_max, arr - safe_max, -np.inf)
        exp_sum = np.asarray(
            neumaier_sum_fp64(np.exp(shifted), axis=axis, keepdims=True), dtype=np.float64
        )
    out = np.where(
        finite_max,
        safe_max + np.log(np.where(exp_sum > 0.0, exp_sum, 1.0)),
        max_val,
    )
    # Preserve NaN propagation if any input in slice was NaN.
    has_nan = np.any(np.isnan(arr), axis=axis, keepdims=True)
    out = np.where(has_nan, np.nan, out)
    if not keepdims:
        out = np.squeeze(out, axis=axis)
        if out.ndim == 0:
            return float(out)
    return out


def stable_softmax_fp64(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable FP64 softmax; all-``-inf`` slices return exact ``0.0`` (zero NaNs)."""
    arr = np.asarray(x, dtype=np.float64)
    max_val = np.max(arr, axis=axis, keepdims=True)
    all_neg_inf = np.isneginf(max_val)
    safe_max = np.where(np.isfinite(max_val), max_val, 0.0)
    with np.errstate(over="ignore", under="ignore"):
        exps = np.where(all_neg_inf, 0.0, np.exp(arr - safe_max))
    denom = np.asarray(neumaier_sum_fp64(exps, axis=axis, keepdims=True), dtype=np.float64)
    out = np.where((denom > 0.0) & (~all_neg_inf), exps / np.where(denom > 0.0, denom, 1.0), 0.0)
    has_nan = np.any(np.isnan(arr), axis=axis, keepdims=True)
    return np.where(has_nan, np.nan, out)


def stable_log_softmax_fp64(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Direct FP64 log-softmax via ``(x - m) - log(sum(exp(x - m)))`` (exact even at ``2^53``)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("stable_log_softmax_fp64 received empty input")
    max_val = np.max(arr, axis=axis, keepdims=True)
    finite_max = np.isfinite(max_val)
    all_neg_inf = np.isneginf(max_val)
    safe_max = np.where(finite_max, max_val, 0.0)
    with np.errstate(over="ignore", under="ignore"):
        shifted = np.where(finite_max, arr - safe_max, -np.inf)
        exp_sum = np.asarray(
            neumaier_sum_fp64(np.exp(shifted), axis=axis, keepdims=True), dtype=np.float64
        )
    log_denom = np.log(np.where(exp_sum > 0.0, exp_sum, 1.0))
    out = np.where(
        finite_max,
        shifted - log_denom,
        np.where(all_neg_inf, -np.inf, np.nan),
    )
    has_nan = np.any(np.isnan(arr), axis=axis, keepdims=True)
    return np.where(has_nan, np.nan, out)


def softcap_fp64_torch(logits: torch.Tensor, cap: float = 30.0) -> torch.Tensor:
    """Evaluate ``cap * tanh(logits / cap)`` strictly in IEEE FP64."""
    if cap <= 0.0:
        raise ValueError(f"softcap must be positive, got {cap}")
    x64 = logits.to(torch.float64)
    return cap * torch.tanh(x64 / cap)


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
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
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
