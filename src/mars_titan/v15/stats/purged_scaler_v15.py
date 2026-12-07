"""Clean-room V15 Tier A ``PurgedScalerV15`` resolving the 14/24 zero-purge & IQR collapse defects.

Enforces all V15 scaling & FM-8 isolation invariants (§12.6 #3, §20.3.3 #3, §20.4, Pass #5 QM3):
1. Mandatory ``purge_gap_sessions >= max_horizon_sessions`` + ``embargo_sessions >= 1``
   (default ``5``): raises ``ValueError`` on zero-purge unless ``allow_zero_purge_ablation=True``
   is explicitly requested (in which case ``eligible_for_v15_cert=False`` is recorded).
2. Always materializes exact ``retained_train_sessions`` and ``retained_train_days_sha256``
   (eliminating the legacy ``retained_days=None`` defect in ``fit_block_scalers_v13.py``).
3. Strict ``FM-8`` single-market isolation (``70%`` century + ``30%`` modern default Tier A
   allocation, ``0%`` cross-market contamination).
4. Active-only ``mask_shape=[2]`` (``event_day_mask``, ``carry_state_mask`` with decay-dust
   exclusion ``|x| > carry_active_eps``) + robust IQR/MAD scaling with floor ``scale_min=0.05``
   + smooth ``asinh`` tail compression eliminating ``47.70%`` CN / ``23.77%`` US ``|z| >= 8``
   hard-clipping saturation while preserving dispersion and monotonic rank order (QM3!).
"""

from __future__ import annotations

import array
import hashlib
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from mars_titan.v15.contracts.types import _fmt_safe_int, is_strict_int
from mars_titan.v15.kernels.exact_numerics import neumaier_sum_fp64

IQR_TO_SIGMA: float = 1.3489795003921634
MAD_TO_SIGMA: float = 1.482602218505602
CERT_MIN_EMBARGO_SESSIONS: int = 5
GATE_QM3_MAX_SATURATION_RATE: float = 0.005
GATE_QM3_MAX_FALLBACK_RATE: float = 0.05
GATE_QM3_MIN_IQR_Z: float = 0.25
GATE_QM3_MIN_SPEARMAN: float = 0.99
INT64_MIN_SENTINEL: int = -(1 << 63)
PADDING_TS_NS: int = INT64_MIN_SENTINEL + 1  # Explicit padding sentinel (distinct from NaT)
INT64_MAX_SENTINEL: int = (1 << 63) - 1
EARLIEST_PRE_1926_TS_NS: int = -3_786_825_600_000_000_000  # 1850-01-01T00:00:00Z (macro PIT)
MIN_VALID_TS_NS: int = -1_388_534_400_000_000_000  # 1926-01-01T00:00:00Z (V15 contract start)
MAX_VALID_TS_NS: int = 1 << 62


def _require_strict_bool(val: object, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be strict bool, got {type(val).__name__}")
    return val


def _is_non_buffer_int_container(obj: object) -> bool:
    return isinstance(obj, (Sequence, deque)) and not isinstance(
        obj, (str, bytes, bytearray, memoryview, range, array.array)
    )


def _check_python_int_sequence(obj: object, name: str, _seen: set[int] | None = None) -> None:
    """Reject mixed bool/unsigned/non-int elements before ``np.asarray`` silently coerces them."""
    if _is_non_buffer_int_container(obj):
        seen = set() if _seen is None else _seen
        oid = id(obj)
        if oid in seen:
            raise ValueError(f"{name} contains a cyclic self-referential sequence")
        seen.add(oid)
        try:
            for item in obj:
                if _is_non_buffer_int_container(item):
                    _check_python_int_sequence(item, name, seen)
                else:
                    _checked_int_scalar(item, name)
        finally:
            seen.remove(oid)


def _as_checked_int64_nd(arr: object, name: str) -> np.ndarray:
    """Convert to signed ``int64`` strictly rejecting unsigned/bool/float/timedelta/MaskedArray."""
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(
            f"{name} cannot be a numpy MaskedArray (silent mask stripping is forbidden)"
        )
    if not isinstance(arr, np.ndarray):
        _check_python_int_sequence(arr, name)
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or raw.dtype.kind in ("m", "M"):
        raise TypeError(f"{name} cannot have boolean/timedelta/datetime dtype: {raw.dtype}")
    if raw.dtype.kind == "u":
        if raw.size > 0 and bool(np.any(raw > np.uint64((1 << 63) - 1))):
            raise OverflowError(f"{name} contains unsigned values > INT64_MAX (would wrap to < 0)")
        raise TypeError(
            f"{name} must have signed integer dtype (rejecting unsigned {raw.dtype} wraparound)"
        )
    if raw.dtype.kind != "i":
        raise TypeError(f"{name} must have signed integer dtype, got {raw.dtype}")
    return raw.astype(np.int64, copy=False)


def _is_valid_ts_scalar(ts: int, *, allow_pre_1926: bool = False) -> bool:
    """Validate V15 ns UTC timestamp in ``[lo, 2^62)``, allowing valid ``0 ns`` (1970-01-01Z).

    Reserves ONLY ``INT64_MIN_SENTINEL`` (NaT) and ``PADDING_TS_NS`` (``INT64_MIN + 1``)
    as missing sentinels.
    """
    pre = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    t = _checked_int_scalar(ts, "ts")
    if t == INT64_MIN_SENTINEL or t == PADDING_TS_NS:
        return False
    lo = EARLIEST_PRE_1926_TS_NS if pre else MIN_VALID_TS_NS
    return lo <= t < MAX_VALID_TS_NS


def _valid_ts_mask(arr: np.ndarray, *, allow_pre_1926: bool = False) -> np.ndarray:
    """Vectorized V15 ns UTC timestamp guard (allows ``0 ns``; reserves NaT/PADDING_TS_NS)."""
    pre = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
    checked = _as_checked_int64_nd(arr, "timestamps_ns")
    lo = EARLIEST_PRE_1926_TS_NS if pre else MIN_VALID_TS_NS
    return (
        (checked != INT64_MIN_SENTINEL)
        & (checked != PADDING_TS_NS)
        & (checked >= lo)
        & (checked < MAX_VALID_TS_NS)
    )


def _checked_int_scalar(val: object, name: str) -> int:
    """Validate strict signed integer scalar rejecting bool/unsigned/float/timedelta/datetime."""
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} cannot be {type(val).__name__}, got {val!r}")
    if isinstance(val, np.unsignedinteger):
        iv_u = int(val)
        if iv_u >= (1 << 63):
            raise OverflowError(f"{name} value {_fmt_safe_int(iv_u)} exceeds signed int64 bounds")
        raise TypeError(
            f"{name} must be a signed integer (rejecting unsigned {type(val).__name__} wraparound)"
        )
    if isinstance(val, (int, np.signedinteger)):
        iv = int(val)
        if iv < -(1 << 63) or iv >= (1 << 63):
            raise OverflowError(f"{name} value {_fmt_safe_int(iv)} exceeds signed int64 bounds")
        return iv
    raise TypeError(
        f"{name} must be an integer (signed int/np.signedinteger), got {type(val).__name__}"
    )


def _as_checked_int64_1d(arr: np.ndarray, name: str) -> np.ndarray:
    """Convert to 1-D signed ``int64`` strictly rejecting unsigned/bool/float/timedelta dtypes."""
    checked = _as_checked_int64_nd(arr, name)
    if checked.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {checked.shape}")
    return checked


def _reject_sentinel_int64_1d(arr: np.ndarray, name: str) -> np.ndarray:
    """Reject ``INT64_MIN`` (NumPy ``NaT``) and ``INT64_MAX`` sentinels in session arrays."""
    if arr.size > 0 and (
        bool(np.any(arr <= INT64_MIN_SENTINEL)) or bool(np.any(arr >= INT64_MAX_SENTINEL))
    ):
        raise ValueError(
            f"{name} contains forbidden INT64_MIN/INT64_MAX sentinel value (NaT / overflow)"
        )
    return arr


def _reject_sentinel_int_scalar(val: int, name: str) -> int:
    """Reject ``INT64_MIN`` (``NaT``) and ``INT64_MAX`` sentinels in integer scalar cutoffs."""
    if val <= INT64_MIN_SENTINEL or val >= INT64_MAX_SENTINEL:
        raise ValueError(f"{name} cannot be INT64_MIN/INT64_MAX sentinel (got {val})")
    return val


def _as_unmasked_f64(arr: object, name: str) -> np.ndarray:
    """Coerce ``arr`` to float64 ndarray rejecting MaskedArray and timedelta64/datetime64."""
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(
            f"{name} cannot be a numpy MaskedArray (silent mask stripping is forbidden)"
        )
    raw = np.asarray(arr)
    if raw.dtype.kind in ("m", "M", "c", "U", "S", "V"):
        raise TypeError(f"{name} requires real numeric dtype, got {raw.dtype}")
    if raw.dtype in (np.dtype(np.float16), np.dtype(np.longdouble)):
        raise TypeError(f"{name} forbids reduced/extended float dtype {raw.dtype} (#1934)")
    return np.asarray(raw, dtype=np.float64)


def _compensated_sum_1d(a: np.ndarray) -> float:
    """Compensated 1-D sum: exact ``math.fsum`` for small ``n``, SIMD Knuth TwoSum + fsum."""
    n = a.size
    if n == 0:
        return 0.0
    if n <= 256:
        return math.fsum(a.tolist())
    width = 256
    n_full = (n // width) * width
    # Vectorized 2-stage SIMD Knuth TwoSum (4096 -> 256 -> math.fsum) avoids Python list boxing.
    if n >= 8192:
        w1 = 4096
        n1 = (n // w1) * w1
        m1 = a[:n1].reshape(-1, w1)
        s1 = m1[0].copy()
        c1 = np.zeros(w1, dtype=np.float64)
        for row in m1[1:]:
            t = s1 + row
            v = t - s1
            c1 += (s1 - (t - v)) + (row - v)
            s1 = t
        m2 = s1.reshape(16, 256)
        s = m2[0].copy()
        c = np.sum(c1.reshape(16, 256), axis=0)
        for row in m2[1:]:
            t = s + row
            v = t - s
            c += (s - (t - v)) + (row - v)
            s = t
        if n1 < n:
            tail_rem = _compensated_sum_1d(a[n1:])
            return math.fsum(s.tolist() + c.tolist() + [tail_rem])
        return math.fsum(s.tolist() + c.tolist())
    mat = a[:n_full].reshape(-1, width)
    s = mat[0].copy()
    c = np.zeros(width, dtype=np.float64)
    for row in mat[1:]:
        t = s + row
        v = t - s
        c += (s - (t - v)) + (row - v)
        s = t
    if n_full < n:
        return math.fsum(s.tolist() + c.tolist() + a[n_full:].tolist())
    return math.fsum(s.tolist() + c.tolist())


def _safe_std_fp64(vals: np.ndarray, *, known_mag: float | None = None) -> float:
    """Overflow/cancellation-safe FP64 population std via exact 0-ULP dyadic frexp/ldexp."""
    if vals.size <= 1:
        return 0.0
    flat = vals.ravel()
    mag = float(np.max(np.abs(flat))) if known_mag is None else known_mag
    if mag == 0.0:
        return 0.0
    if not math.isfinite(mag):
        return float("inf")
    if 1e-100 <= mag <= 1e100:
        exp2 = 0
        s = flat
    else:
        _, exp2 = math.frexp(mag)
        s = np.ldexp(flat, -exp2)
    anchor = float(s[0])
    sh = s - anchor
    n_f = float(s.size)
    dm = _compensated_sum_1d(sh) / n_f
    dev = sh - dm
    d_mag = float(np.max(np.abs(dev)))
    if d_mag == 0.0:
        return 0.0
    if 1e-100 <= d_mag <= 1e100:
        d_exp = 0
        u = dev
    else:
        _, d_exp = math.frexp(d_mag)
        u = np.ldexp(dev, -d_exp)
    var_u = float(np.dot(u, u)) / n_f if u.size > 1024 else math.fsum((u * u).tolist()) / n_f
    tot_exp = exp2 + d_exp
    if tot_exp == 0:
        return math.sqrt(max(var_u, 0.0))
    try:
        return math.ldexp(math.sqrt(max(var_u, 0.0)), tot_exp)
    except OverflowError:
        return float(np.finfo(np.float64).max)


def _fast_iqr_1d(vals: np.ndarray) -> float:
    """O(N) anchored, overflow-safe interquartile range via in-place ``np.partition``."""
    n = vals.size
    if n <= 1:
        return 0.0
    mag = float(np.max(np.abs(vals)))
    if mag == 0.0:
        return 0.0
    if not math.isfinite(mag):
        return float("inf")
    if 1e-100 <= mag <= 1e100:
        exp2 = 0
        buf = np.array(vals, dtype=np.float64, copy=True)
    else:
        _, exp2 = math.frexp(mag)
        buf = np.ldexp(vals, -exp2)
    p25 = 0.25 * float(n - 1)
    p75 = 0.75 * float(n - 1)
    i25_0, i25_1 = int(math.floor(p25)), int(math.ceil(p25))
    i75_0, i75_1 = int(math.floor(p75)), int(math.ceil(p75))
    buf.partition(sorted({i25_0, i25_1, i75_0, i75_1}))
    anchor = float(buf[i25_0])
    f25 = p25 - float(i25_0)
    f75 = p75 - float(i75_0)
    q25_off = 0.0 if i25_0 == i25_1 else f25 * (float(buf[i25_1]) - anchor)
    d75_0 = float(buf[i75_0]) - anchor
    q75_off = d75_0 if i75_0 == i75_1 else d75_0 + f75 * (float(buf[i75_1]) - anchor - d75_0)
    iqr_off = q75_off - q25_off
    if exp2 == 0:
        return iqr_off
    try:
        return math.ldexp(iqr_off, exp2)
    except OverflowError:
        return float("inf")


def _avg_ranks_sorted_1d(sorted_a: np.ndarray) -> np.ndarray:
    """Return 0-based average ranks (in sorted order), handling ties identically to SciPy."""
    n = sorted_a.size
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    diff_mask = sorted_a[1:] != sorted_a[:-1]
    if bool(diff_mask.all()):
        return np.arange(n, dtype=np.float64)
    obs = np.empty(n + 1, dtype=np.bool_)
    obs[0] = True
    obs[1:n] = diff_mask
    obs[n] = True
    edges = np.flatnonzero(obs)
    avg = 0.5 * (edges[:-1] + edges[1:] - 1)
    return np.repeat(avg, np.diff(edges))


def _iqr_from_sorted_1d(sorted_a: np.ndarray) -> float:
    """O(1) anchored, overflow-safe interquartile range from an already-sorted 1-D array."""
    n = sorted_a.size
    if n <= 1:
        return 0.0
    mag = max(abs(float(sorted_a[0])), abs(float(sorted_a[-1])))
    if mag == 0.0:
        return 0.0
    if not math.isfinite(mag):
        return float("inf")
    _, exp2 = math.frexp(mag)
    p25 = 0.25 * float(n - 1)
    p75 = 0.75 * float(n - 1)
    i25_0, i25_1 = int(math.floor(p25)), int(math.ceil(p25))
    i75_0, i75_1 = int(math.floor(p75)), int(math.ceil(p75))
    a0 = math.ldexp(float(sorted_a[i25_0]), -exp2)
    f25 = p25 - float(i25_0)
    f75 = p75 - float(i75_0)
    q25_off = 0.0 if i25_0 == i25_1 else f25 * (math.ldexp(float(sorted_a[i25_1]), -exp2) - a0)
    d75_0 = math.ldexp(float(sorted_a[i75_0]), -exp2) - a0
    q75_off = (
        d75_0
        if i75_0 == i75_1
        else d75_0 + f75 * (math.ldexp(float(sorted_a[i75_1]), -exp2) - a0 - d75_0)
    )
    try:
        return math.ldexp(q75_off - q25_off, exp2)
    except OverflowError:
        return float("inf")


def _spearman_monotone_sorted_1d(sx: np.ndarray, sz: np.ndarray) -> float:
    """Exact tie-aware Spearman for monotonically non-decreasing ``z = f(x)``."""
    n = sx.size
    if n < 2:
        return 0.0
    diff_x = sx[1:] != sx[:-1]
    if not bool(diff_x.any()):
        return 0.0
    diff_z = sz[1:] != sz[:-1]
    if not bool(diff_z.any()):
        return 0.0
    no_ties_x = bool(diff_x.all())
    if no_ties_x and bool(diff_z.all()):
        return 1.0
    rx_s = np.arange(n, dtype=np.float64) if no_ties_x else _avg_ranks_sorted_1d(sx)
    rz_s = _avg_ranks_sorted_1d(sz)
    mu = 0.5 * float(n - 1)
    dx = rx_s - mu
    dz = rz_s - mu
    nx = math.sqrt(float(np.dot(dx, dx)))
    nz = math.sqrt(float(np.dot(dz, dz)))
    if nx == 0.0 or nz == 0.0:
        return 0.0
    rho = float(np.dot(dx, dz)) / (nx * nz)
    if not math.isfinite(rho):
        return 0.0
    return max(-1.0, min(1.0, rho))


def _fast_spearman_1d(x_c: np.ndarray, z_c: np.ndarray) -> float:
    """Exact tie-aware Spearman rank correlation (fast path for monotone transforms)."""
    n = x_c.size
    if n < 2:
        return 0.0
    ox = np.argsort(x_c, kind="quicksort")
    sx = x_c[ox]
    sz = z_c[ox]
    diff_x = sx[1:] != sx[:-1]
    if not bool(diff_x.any()):
        return 0.0
    no_ties_x = bool(diff_x.all())
    if bool(np.all(sz[1:] >= sz[:-1])):
        diff_z = sz[1:] != sz[:-1]
        if not bool(diff_z.any()):
            return 0.0
        if no_ties_x and bool(diff_z.all()):
            return 1.0
        rx_s = np.arange(n, dtype=np.float64) if no_ties_x else _avg_ranks_sorted_1d(sx)
        rz_s = _avg_ranks_sorted_1d(sz)
        mu = 0.5 * float(n - 1)
        dx = rx_s - mu
        dz = rz_s - mu
    else:
        rx_s = np.arange(n, dtype=np.float64) if no_ties_x else _avg_ranks_sorted_1d(sx)
        rx = np.empty(n, dtype=np.float64)
        rx[ox] = rx_s
        oz = np.argsort(z_c, kind="quicksort")
        sz_true = z_c[oz]
        if not bool(np.any(sz_true[1:] != sz_true[:-1])):
            return 0.0
        rz = np.empty(n, dtype=np.float64)
        rz[oz] = _avg_ranks_sorted_1d(sz_true)
        mu = 0.5 * float(n - 1)
        dx = rx - mu
        dz = rz - mu
    nx = math.sqrt(float(np.dot(dx, dx)))
    nz = math.sqrt(float(np.dot(dz, dz)))
    if nx == 0.0 or nz == 0.0:
        return 0.0
    rho = float(np.dot(dx, dz)) / (nx * nz)
    if not math.isfinite(rho):
        return 0.0
    return max(-1.0, min(1.0, rho))


def _checked_real_scalar(val: object, name: str) -> float:
    """Validate finite real scalar rejecting bool/np.bool_/timedelta64/datetime64."""
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(
        val, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be finite real number, got {type(val).__name__}")
    try:
        fv = float(val)
    except OverflowError:
        raise ValueError(f"{name} overflows float64: {_fmt_safe_int(val)}") from None
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {fv!r}")
    return fv


@dataclass(frozen=True)
class FM8TierASplitSpec:
    """Tier A ``FM-8`` single-market weighting & purged 70%/30% split specification (§20.4)."""

    market_id: int
    train_frac: float = 0.70
    val_frac: float = 0.30
    century_weight: float = 0.70
    modern_weight: float = 0.30
    cross_market_weight: float = 0.0

    def __post_init__(self) -> None:
        if not is_strict_int(self.market_id):
            raise TypeError(
                f"market_id must be strict int in (1, 2, 3), got {type(self.market_id).__name__}"
            )
        if int(self.market_id) not in (1, 2, 3):
            raise ValueError(f"market_id must be in (1, 2, 3), got {_fmt_safe_int(self.market_id)}")
        tf = _checked_real_scalar(self.train_frac, "train_frac")
        vf = _checked_real_scalar(self.val_frac, "val_frac")
        cw = _checked_real_scalar(self.century_weight, "century_weight")
        mw = _checked_real_scalar(self.modern_weight, "modern_weight")
        cmw = _checked_real_scalar(self.cross_market_weight, "cross_market_weight")
        if not (0.0 < tf < 1.0):
            raise ValueError(f"train_frac must lie in (0, 1), got {tf}")
        if not (0.0 < vf < 1.0):
            raise ValueError(f"val_frac must lie in (0, 1), got {vf}")
        if not (0.0 <= cw <= 1.0):
            raise ValueError(f"century_weight must lie in [0, 1], got {cw}")
        if not (0.0 <= mw <= 1.0):
            raise ValueError(f"modern_weight must lie in [0, 1], got {mw}")
        if not math.isclose(tf + vf, 1.0, abs_tol=1e-12):
            raise ValueError("train_frac + val_frac must sum to 1.0")
        if not math.isclose(cw + mw + cmw, 1.0, abs_tol=1e-12):
            raise ValueError("Tier A epoch weights must sum to 1.0")
        if cmw != 0.0:
            raise ValueError("Tier A FM-8 requires cross_market_weight == 0.0")


@dataclass(frozen=True)
class PurgedSplitIndices:
    """Exact purged + embargoed single-market train/val session split."""

    market_id: int
    train_sessions: np.ndarray
    purged_sessions: np.ndarray
    embargoed_sessions: np.ndarray
    val_sessions: np.ndarray
    val_start_session: int
    retained_train_days_sha256: str


@dataclass(frozen=True)
class ScalerCertificationReceipt:
    """Post-fit verified fold-boundary certification receipt (§12.6 L620, P0-12)."""

    eligible_for_v15_cert: bool
    ineligible_reasons: tuple[str, ...]
    market_id: int
    max_horizon_sessions: int
    purge_gap_sessions: int
    embargo_sessions: int
    val_start_session: int
    max_retained_session: int
    n_retained_rows: int
    n_retained_sessions: int
    retained_train_days_sha256: str
    maturity_clock_verified: bool
    max_retained_matured_ts_ns: int | None
    val_start_ts_ns: int | None
    publication_clock_verified: bool
    max_retained_public_avail_ts_ns: int | None
    train_cutoff_ts_ns: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible_for_v15_cert": self.eligible_for_v15_cert,
            "ineligible_reasons": list(self.ineligible_reasons),
            "market_id": self.market_id,
            "max_horizon_sessions": self.max_horizon_sessions,
            "purge_gap_sessions": self.purge_gap_sessions,
            "embargo_sessions": self.embargo_sessions,
            "val_start_session": self.val_start_session,
            "max_retained_session": self.max_retained_session,
            "n_retained_rows": self.n_retained_rows,
            "n_retained_sessions": self.n_retained_sessions,
            "retained_train_days_sha256": self.retained_train_days_sha256,
            "maturity_clock_verified": self.maturity_clock_verified,
            "max_retained_matured_ts_ns": self.max_retained_matured_ts_ns,
            "val_start_ts_ns": self.val_start_ts_ns,
            "publication_clock_verified": self.publication_clock_verified,
            "max_retained_public_avail_ts_ns": self.max_retained_public_avail_ts_ns,
            "train_cutoff_ts_ns": self.train_cutoff_ts_ns,
        }


@dataclass(frozen=True)
class ScalerHealthAudit:
    """Non-tautological ``Gate_QM_3`` transform health audit receipt (§20.3.3 L1575, P1-10)."""

    saturation_rate_ge_8: float
    per_channel_saturation_ge_8: np.ndarray
    active_coverage: float
    fallback_rate: float
    per_channel_iqr_z: np.ndarray
    min_active_iqr_z: float
    per_channel_spearman: np.ndarray
    min_active_spearman: float
    effective_fallback_rate: float = 0.0
    n_degenerate_channels: int = 0
    n_empty_channels: int = 0
    min_nondegenerate_iqr_z: float = 0.0
    min_nondegenerate_spearman: float = 0.0
    signal_variance_mean: float = 0.0
    constant_control_iqr_z: float = 0.0
    signal_beats_constant_control: bool = False
    per_era_coverage: dict[int, float] = field(default_factory=dict)
    per_era_saturation_ge_8: dict[int, float] = field(default_factory=dict)
    per_era_max_channel_saturation_ge_8: dict[int, float] = field(default_factory=dict)
    per_era_min_iqr_z: dict[int, float] = field(default_factory=dict)
    gate_qm3_passed: bool = False
    gate_qm3_failures: tuple[str, ...] = ()


def build_single_market_purged_split(
    unique_sessions: np.ndarray,
    *,
    market_id: int,
    max_horizon_sessions: int,
    purge_gap_sessions: int | None = None,
    embargo_sessions: int = 5,
    train_frac: float = 0.70,
    allow_zero_purge_ablation: bool = False,
) -> PurgedSplitIndices:
    """Build a single-market ``70%/30%`` purged + embargoed session split (FM-8 Tier A)."""
    # Check 1-D structure, strict signed int dtype, and non-sentinel IDs BEFORE np.unique!
    raw_sess = _reject_sentinel_int64_1d(
        _as_checked_int64_1d(unique_sessions, "unique_sessions"), "unique_sessions"
    )
    sess = np.sort(np.unique(raw_sess))
    if sess.ndim != 1 or sess.size < 4:
        raise ValueError("unique_sessions must contain at least 4 distinct sessions")
    if not (0.1 <= train_frac <= 0.95):
        raise ValueError(f"train_frac must be in [0.1, 0.95], got {train_frac}")

    h_max = int(max_horizon_sessions)
    if h_max < 1:
        raise ValueError(f"max_horizon_sessions must be >= 1, got {h_max}")

    p_gap = h_max if purge_gap_sessions is None else int(purge_gap_sessions)
    e_gap = int(embargo_sessions)
    _validate_purge_embargo(
        max_horizon_sessions=h_max,
        purge_gap_sessions=p_gap,
        embargo_sessions=e_gap,
        allow_zero_purge_ablation=allow_zero_purge_ablation,
    )

    val_start_pos = int(math.floor(sess.size * float(train_frac)))
    total_gap = p_gap + e_gap
    train_end_pos = val_start_pos - total_gap
    if train_end_pos <= 0:
        raise ValueError(
            f"Not enough sessions ({sess.size}) for train_frac={train_frac}, "
            f"purge={p_gap}, embargo={e_gap}"
        )

    train_s = sess[:train_end_pos].copy()
    purge_s = sess[train_end_pos : train_end_pos + p_gap].copy()
    embargo_s = sess[train_end_pos + p_gap : val_start_pos].copy()
    val_s = sess[val_start_pos:].copy()
    digest = hashlib.sha256(train_s.tobytes()).hexdigest()

    return PurgedSplitIndices(
        market_id=int(market_id),
        train_sessions=train_s,
        purged_sessions=purge_s,
        embargoed_sessions=embargo_s,
        val_sessions=val_s,
        val_start_session=int(val_s[0]),
        retained_train_days_sha256=digest,
    )


_PRESENCE_MAX_SEQ_DEPTH: int = 2


def _check_presence_seq_elems(root: object) -> None:
    """Iteratively validate exact `list`/`tuple` `presence_i8` (no subclasses, cycles, >2D)."""
    seen: set[int] = set()
    stack: list[tuple[object, int, bool]] = [(root, 0, False)]
    while stack:
        obj, depth, is_exit = stack.pop()
        if is_exit:
            seen.discard(id(obj))
            continue
        if isinstance(obj, np.ma.MaskedArray):
            raise TypeError("presence_i8 must not be a numpy MaskedArray")
        obj_t = type(obj)
        if obj_t in (list, tuple):
            oid = id(obj)
            if oid in seen:
                raise ValueError(
                    "CYCLIC_CONTAINER_FORBIDDEN: cyclic sequence passed as presence_i8"
                )
            if depth >= _PRESENCE_MAX_SEQ_DEPTH:
                raise ValueError(
                    "INVALID_ERA_TAG_MASK: presence_i8 sequence nesting exceeds 2D "
                    f"(depth > {_PRESENCE_MAX_SEQ_DEPTH})"
                )
            seen.add(oid)
            stack.append((obj, depth, True))
            for elem in reversed(obj):  # type: ignore[arg-type]
                stack.append((elem, depth + 1, False))
            continue
        if isinstance(obj, (list, tuple)):
            raise TypeError(
                f"presence_i8 must use exact list/tuple (no subclass), got {obj_t.__name__}"
            )
        if obj_t in (np.ndarray, np.memmap):
            if obj.dtype.kind != "i":  # type: ignore[union-attr]
                raise TypeError(
                    f"presence_i8 must have signed integer dtype (kind=='i'), got {obj.dtype}"  # type: ignore[union-attr]
                )
            continue
        if isinstance(obj, np.ndarray):
            raise TypeError(
                f"presence_i8 must be plain ndarray/memmap (no subclass), got {obj_t.__name__}"
            )
        if isinstance(obj, (bool, np.bool_)):
            raise TypeError("presence_i8 elements must be signed integers, not bool")
        if isinstance(obj, np.generic):
            if obj.dtype.kind != "i":
                raise TypeError(
                    f"presence_i8 elements must be signed integers (kind=='i'), got {obj.dtype}"
                )
            continue
        if obj_t is not int:
            raise TypeError(
                f"presence_i8 elements must be exact signed integers, got {obj_t.__name__}"
            )


def _validate_presence_i8(presence_i8: object, n_rows: int, n_feat: int) -> np.ndarray:
    """Strictly validate ``presence_i8`` signed int ``{-1, 0, +1}`` without wraparound cast."""
    if isinstance(presence_i8, np.ma.MaskedArray):
        raise TypeError("presence_i8 must not be a numpy MaskedArray")
    pres_t = type(presence_i8)
    if pres_t in (np.ndarray, np.memmap):
        raw = presence_i8  # type: ignore[assignment]
    elif isinstance(presence_i8, np.ndarray):
        raise TypeError(
            f"presence_i8 must be plain ndarray/memmap (no subclass), got {pres_t.__name__}"
        )
    elif pres_t in (list, tuple):
        _check_presence_seq_elems(presence_i8)
        try:
            raw = np.asarray(presence_i8)
        except ValueError as exc:
            raise ValueError(f"presence_i8 ragged sequence invalid: {exc}") from exc
    elif isinstance(presence_i8, (list, tuple)):
        raise TypeError(
            f"presence_i8 must use exact list/tuple (no subclass), got {pres_t.__name__}"
        )
    else:
        raise TypeError(
            "presence_i8 must be a signed integer numpy ndarray (or list/tuple of exact ints), "
            f"got {pres_t.__name__}"
        )
    if raw.dtype.kind != "i":
        raise TypeError(
            "presence_i8 must have signed integer dtype (kind=='i', no bool/uint/float/timedelta), "
            f"got {raw.dtype}"
        )
    if raw.ndim == 1:
        if raw.shape[0] != n_rows:
            raise ValueError(f"presence_i8 length {raw.shape[0]} != {n_rows}")
    elif raw.shape != (n_rows, n_feat):
        raise ValueError(f"Invalid presence_i8 shape {raw.shape} for X shape {(n_rows, n_feat)}")
    if raw.size > 0 and bool(np.any((raw < -1) | (raw > 1))):
        raise ValueError(
            "INVALID_ERA_TAG_MASK: presence_i8 must hold strictly tri-state values in {-1, 0, +1}"
        )
    return raw.astype(np.int8, copy=False)


def _validate_purge_embargo(
    *,
    max_horizon_sessions: int,
    purge_gap_sessions: int,
    embargo_sessions: int,
    allow_zero_purge_ablation: bool,
) -> None:
    if max_horizon_sessions < 1:
        raise ValueError(f"max_horizon_sessions must be >= 1, got {max_horizon_sessions}")
    if purge_gap_sessions < 0 or embargo_sessions < 0:
        raise ValueError("purge_gap_sessions and embargo_sessions must be non-negative")
    if not allow_zero_purge_ablation:
        if purge_gap_sessions <= 0:
            raise ValueError(
                "Zero-purge scalers are forbidden in V15 (14/24 legacy defect): "
                "purge_gap_sessions must be >= max_horizon_sessions (pass "
                "allow_zero_purge_ablation=True ONLY for explicit ablation controls)."
            )
        if purge_gap_sessions < max_horizon_sessions:
            raise ValueError(
                f"purge_gap_sessions ({purge_gap_sessions}) < max_horizon_sessions "
                f"({max_horizon_sessions}): horizon boundary leakage detected!"
            )
        if embargo_sessions <= 0:
            raise ValueError(
                f"embargo_sessions must be >= 1 for V15 certification, got {embargo_sessions}"
            )


class PurgedScalerV15:
    """Clean-room V15 Purged & Embargoed Active-Only ``asinh`` Robust Scaler (``FM-8`` safe).

    Args:
        market_id: Single-market scope identifier (e.g., ``1=US_EQ, 2=CN_A, 3=CRYPTO``).
        max_horizon_sessions: Longest label horizon (sessions) covered by this fold.
        purge_gap_sessions: Required gap before validation boundary (must be
            ``>= max_horizon_sessions`` unless ``allow_zero_purge_ablation=True``).
        embargo_sessions: Additional autocorrelation embargo buffer (default ``5``).
        allow_zero_purge_ablation: Explicit opt-in ONLY for ablation controls (marks
            ``eligible_for_v15_cert = False``).
        strict_single_market: When ``True`` (default), ``fit`` raises ``ValueError`` if any
            foreign ``market_id`` is present; when ``False``, foreign markets are filtered
            out with ``0.0`` influence.
        scale_min: Anti-collapse minimum scale floor (default ``0.05`` per §20.3.3 #3).
        clip_limit: Post-``asinh`` safety clip bound (default ``8.0``).
        carry_active_eps: Minimum ``|x|`` threshold on ``carry_state_mask`` channels so
            exponential decay dust (``0.5^21 = 4.77e-7``) never collapses IQR/MAD.
        min_active_samples: Minimum active training samples before fallback (default ``32``).
        event_channels: Optional channel indices governed by ``mask[:, 0]`` (``event_day_mask``).
        macro_channels: Optional channel indices governed by ``mask[:, 0] | mask[:, 1]``.
        carry_channels: Optional channel indices governed by ``mask[:, 1] & (|x| > eps)``.
    """

    def __init__(
        self,
        *,
        market_id: int = 1,
        max_horizon_sessions: int = 5,
        purge_gap_sessions: int = 5,
        embargo_sessions: int = 5,
        allow_zero_purge_ablation: bool = False,
        require_cert_clocks: bool = False,
        strict_single_market: bool = True,
        scale_min: float = 0.05,
        clip_limit: float = 8.0,
        carry_active_eps: float = 1e-3,
        min_active_samples: int = 32,
        zero_train_coverage_policy: Literal["gate_era_absent", "legacy_identity"] = (
            "gate_era_absent"
        ),
        event_channels: tuple[int, ...] | None = None,
        macro_channels: tuple[int, ...] | None = None,
        carry_channels: tuple[int, ...] | None = None,
    ) -> None:
        _validate_purge_embargo(
            max_horizon_sessions=int(max_horizon_sessions),
            purge_gap_sessions=int(purge_gap_sessions),
            embargo_sessions=int(embargo_sessions),
            allow_zero_purge_ablation=bool(allow_zero_purge_ablation),
        )
        if require_cert_clocks and int(embargo_sessions) < CERT_MIN_EMBARGO_SESSIONS:
            raise ValueError(
                f"V15 certification requires embargo_sessions >= {CERT_MIN_EMBARGO_SESSIONS} "
                f"(§12.6 L620), got {embargo_sessions}"
            )
        if scale_min <= 0.0 or not math.isfinite(scale_min):
            raise ValueError(f"scale_min must be positive and finite, got {scale_min}")
        if clip_limit <= 0.0 or not math.isfinite(clip_limit):
            raise ValueError(f"clip_limit must be positive and finite, got {clip_limit}")
        if not math.isfinite(carry_active_eps) or carry_active_eps < 0.0:
            raise ValueError(f"carry_active_eps must be finite and >= 0, got {carry_active_eps}")
        if min_active_samples < 2:
            raise ValueError(f"min_active_samples must be >= 2, got {min_active_samples}")
        if type(zero_train_coverage_policy) is not str or zero_train_coverage_policy not in (
            "gate_era_absent",
            "legacy_identity",
        ):
            raise ValueError(
                "zero_train_coverage_policy must be 'gate_era_absent' or 'legacy_identity', "
                f"got {zero_train_coverage_policy!r}"
            )

        for _bname, _bval in (
            ("allow_zero_purge_ablation", allow_zero_purge_ablation),
            ("require_cert_clocks", require_cert_clocks),
            ("strict_single_market", strict_single_market),
        ):
            if type(_bval) is not bool:
                raise TypeError(f"{_bname} must be strict bool, got {type(_bval).__name__}")

        self.market_id = int(market_id)
        self.max_horizon_sessions = int(max_horizon_sessions)
        self.purge_gap_sessions = int(purge_gap_sessions)
        self.embargo_sessions = int(embargo_sessions)
        self.allow_zero_purge_ablation = allow_zero_purge_ablation
        self.require_cert_clocks = require_cert_clocks
        self.strict_single_market = strict_single_market
        self.scale_min = float(scale_min)
        self.clip_limit = float(clip_limit)
        self.carry_active_eps = float(carry_active_eps)
        self.min_active_samples = int(min_active_samples)
        self.zero_train_coverage_policy: Literal["gate_era_absent", "legacy_identity"] = (
            zero_train_coverage_policy
        )
        self.event_channels = event_channels
        self.macro_channels = macro_channels
        self.carry_channels = carry_channels

        # P0-12: NEVER mark eligible before fit() proves the fold boundary on retained rows!
        self.eligible_for_v15_cert: bool = False
        self.cert_receipt_: ScalerCertificationReceipt | None = None

        # Fitted state.
        self.is_fitted: bool = False
        self.n_features: int = 0
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.channel_status_: list[str] = []
        self.active_counts_: np.ndarray | None = None
        self.untrained_channel_mask_: np.ndarray | None = None
        self.retained_train_sessions_: np.ndarray | None = None
        self.retained_train_days_sha256_: str = ""
        self.val_start_session_: int | None = None

    def _resolve_channel_roles(self, n_features: int) -> tuple[set[int], set[int], set[int]]:
        """Map channels to ``(event, macro, carry)`` roles for ``mask_shape=[2]``."""
        if (
            self.event_channels is not None
            or self.macro_channels is not None
            or self.carry_channels is not None
        ):
            ev = set(self.event_channels or ())
            ma = set(self.macro_channels or ())
            ca = set(self.carry_channels or ())
            return ev, ma, ca
        # Canonical 24-ch QuantMind 19+5 layout (§20.3.3 #3): 0..17 event, 18 macro, 19..23 carry.
        if n_features == 24:
            return set(range(0, 18)), {18}, set(range(19, 24))
        return set(), set(), set()

    def _active_matrix_for_mask(
        self,
        x: np.ndarray,
        mask: np.ndarray | None,
        presence_i8: np.ndarray | None,
    ) -> np.ndarray:
        """Build ``[N, D]`` active mask respecting ``mask_shape=[2]`` & ``ERA_ABSENT``."""
        n_rows, n_feat = x.shape
        finite_ok = np.isfinite(x)

        if presence_i8 is not None:
            pres = _validate_presence_i8(presence_i8, n_rows, n_feat)
            pres_ok = (pres >= 0)[:, None] if pres.ndim == 1 else (pres >= 0)
            finite_ok = finite_ok & pres_ok

        if mask is None:
            return finite_ok

        m = np.asarray(mask)
        if m.ndim == 1:
            if m.shape[0] != n_rows:
                raise ValueError(f"mask length {m.shape[0]} != {n_rows}")
            return finite_ok & (m.astype(np.bool_)[:, None])
        if m.ndim == 2 and m.shape == (n_rows, 1):
            return finite_ok & m.astype(np.bool_)
        has_explicit_roles = (
            self.event_channels is not None
            or self.macro_channels is not None
            or self.carry_channels is not None
        )
        # Respect explicit event/macro/carry role assignments BEFORE the elementwise [N, D]
        # branch when D == 2 so mask=[ev, carry] maps onto explicitly assigned channels!
        if m.ndim == 2 and m.shape == (n_rows, 2) and (n_feat != 2 or has_explicit_roles):
            ev_mask = m[:, 0].astype(np.bool_)
            carry_mask = m[:, 1].astype(np.bool_)
            ev_chs, ma_chs, ca_chs = self._resolve_channel_roles(n_feat)
            out = np.zeros((n_rows, n_feat), dtype=np.bool_)
            if ev_chs or ma_chs or ca_chs:
                for c in range(n_feat):
                    if c in ev_chs:
                        out[:, c] = ev_mask
                    elif c in ma_chs:
                        out[:, c] = ev_mask | carry_mask
                    elif c in ca_chs:
                        out[:, c] = carry_mask & (np.abs(x[:, c]) > self.carry_active_eps)
                    else:
                        out[:, c] = ev_mask | (
                            carry_mask & (np.abs(x[:, c]) > self.carry_active_eps)
                        )
            else:
                # Generic [N, 2] mask: event day OR non-dust carry state.
                out = ev_mask[:, None] | (carry_mask[:, None] & (np.abs(x) > self.carry_active_eps))
            return finite_ok & out
        if m.ndim == 2 and m.shape == (n_rows, n_feat):
            return finite_ok & m.astype(np.bool_)

        raise ValueError(
            f"Unsupported mask shape {m.shape} for X shape {x.shape}; "
            "expected [N], [N, 1], [N, 2], or [N, D]"
        )

    def fit(
        self,
        x: np.ndarray,
        session_ids: np.ndarray,
        *,
        val_start_session: int,
        mask: np.ndarray | None = None,
        market_ids: np.ndarray | None = None,
        presence_i8: np.ndarray | None = None,
        matured_at_ts_ns: np.ndarray | None = None,
        val_start_ts_ns: int | None = None,
        public_available_ts_ns: np.ndarray | None = None,
        train_cutoff_ts_ns: int | None = None,
        allow_pre_1926: bool = False,
    ) -> PurgedScalerV15:
        """Fit active-only robust IQR/MAD scaler strictly on purged + embargoed training rows.

        Retains ONLY sessions strictly before ``val_start_session`` by at least
        ``purge_gap_sessions + embargo_sessions`` distinct trading sessions (and optionally
        ``matured_at_ts_ns < val_start_ts_ns`` and ``public_available_ts_ns <= train_cutoff``).
        Valid UTC ``0 ns`` (``1970-01-01T00:00:00Z``) is accepted; ONLY ``INT64_MIN_SENTINEL``
        and ``PADDING_TS_NS`` are reserved missing sentinels. Setting strict-bool
        ``allow_pre_1926=True`` allows historical PIT ``public_available_ts_ns`` down to
        ``1850-01-01T00:00:00Z`` (``EARLIEST_PRE_1926_TS_NS``) while keeping maturity and
        cutoff clocks at ``>= 1926-01-01T00:00:00Z``.
        """
        pre_1926 = _require_strict_bool(allow_pre_1926, "allow_pre_1926")
        arr = _as_unmasked_f64(x, "x")
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"Expected non-empty 2-D array [N, D], got {arr.shape}")
        n_rows, n_feat = arr.shape

        sess = _reject_sentinel_int64_1d(
            _as_checked_int64_1d(session_ids, "session_ids"), "session_ids"
        )
        if sess.shape != (n_rows,):
            raise ValueError(f"session_ids shape {sess.shape} != ({n_rows},)")

        # FM-8 single-market enforcement.
        if market_ids is not None:
            mkts = _as_checked_int64_1d(market_ids, "market_ids")
            if mkts.shape != (n_rows,):
                raise ValueError(f"market_ids shape {mkts.shape} != ({n_rows},)")
            foreign_mask = mkts != self.market_id
            if bool(foreign_mask.any()):
                if self.strict_single_market:
                    foreign_vals = sorted(set(mkts[foreign_mask].tolist()))
                    raise ValueError(
                        f"FM-8 cross-market contamination detected: scaler market_id="
                        f"{self.market_id}, received foreign market_ids={foreign_vals}"
                    )
                mkt_keep = ~foreign_mask
            else:
                mkt_keep = np.ones(n_rows, dtype=np.bool_)
        else:
            mkt_keep = np.ones(n_rows, dtype=np.bool_)

        # Build sorted calendar of unique sessions within THIS market ONLY (FM-8!).
        market_sessions = np.sort(np.unique(sess[mkt_keep]))
        if market_sessions.size == 0:
            raise ValueError(f"No rows found for market_id={self.market_id}")

        # Validate strict integer cutoffs BEFORE any filtering/comparison (never allow float
        # rounding like float(2**53+3) -> 2**53+4 OR INT64_MIN/NaT sentinels!).
        val_start_sess_i = _reject_sentinel_int_scalar(
            _checked_int_scalar(val_start_session, "val_start_session"), "val_start_session"
        )
        val_start_ts_i = (
            _checked_int_scalar(val_start_ts_ns, "val_start_ts_ns")
            if val_start_ts_ns is not None
            else None
        )
        train_cutoff_ts_i = (
            _checked_int_scalar(train_cutoff_ts_ns, "train_cutoff_ts_ns")
            if train_cutoff_ts_ns is not None
            else None
        )

        # Determine exact retained training sessions strictly prior to val_start_session - gap.
        pre_val_sessions = market_sessions[market_sessions < val_start_sess_i]
        total_gap = self.purge_gap_sessions + self.embargo_sessions
        if pre_val_sessions.size <= total_gap:
            raise ValueError(
                f"Insufficient pre-validation sessions ({pre_val_sessions.size}) for "
                f"purge={self.purge_gap_sessions} + embargo={self.embargo_sessions} = {total_gap}"
            )
        retained_sessions = pre_val_sessions[: pre_val_sessions.size - total_gap].copy()

        cand_mask = mkt_keep & np.isin(sess, retained_sessions)
        row_keep = cand_mask.copy()

        # Bitemporal maturity & publication cutoffs (REQUIRED for V15 certification per §12.6!).
        if self.require_cert_clocks:
            if (
                matured_at_ts_ns is None
                or val_start_ts_i is None
                or public_available_ts_ns is None
                or train_cutoff_ts_i is None
            ):
                raise ValueError(
                    "require_cert_clocks=True requires both (matured_at_ts_ns, val_start_ts_ns) "
                    "and (public_available_ts_ns, train_cutoff_ts_ns) to prove fold boundaries."
                )

        mat_arr: np.ndarray | None = None
        if matured_at_ts_ns is not None or val_start_ts_i is not None:
            if matured_at_ts_ns is None or val_start_ts_i is None:
                raise ValueError("matured_at_ts_ns and val_start_ts_ns must both be provided")
            mat_arr = _as_checked_int64_1d(matured_at_ts_ns, "matured_at_ts_ns")
            if mat_arr.shape != (n_rows,):
                raise ValueError(f"matured_at_ts_ns shape {mat_arr.shape} != ({n_rows},)")
            row_keep = row_keep & (mat_arr < val_start_ts_i)

        pub_arr: np.ndarray | None = None
        if public_available_ts_ns is not None or train_cutoff_ts_i is not None:
            if public_available_ts_ns is None or train_cutoff_ts_i is None:
                raise ValueError(
                    "public_available_ts_ns and train_cutoff_ts_ns must both be provided"
                )
            pub_arr = _as_checked_int64_1d(public_available_ts_ns, "public_available_ts_ns")
            if pub_arr.shape != (n_rows,):
                raise ValueError(f"public_available_ts_ns shape {pub_arr.shape} != ({n_rows},)")
            row_keep = row_keep & (pub_arr <= train_cutoff_ts_i)

        if not bool(row_keep.any()):
            raise ValueError("Zero retained training rows after purge/embargo/maturity filters")

        # Verify fold-boundary certification evidence strictly post-filter on retained rows!
        actual_retained_sessions = np.sort(np.unique(sess[row_keep])).astype(np.int64, copy=True)
        retained_sha = hashlib.sha256(actual_retained_sessions.tobytes()).hexdigest()
        max_ret_sess = int(actual_retained_sessions[-1])
        n_ret_rows = int(np.sum(row_keep))

        max_ret_mat = int(np.max(mat_arr[row_keep])) if mat_arr is not None else None
        max_ret_pub = int(np.max(pub_arr[row_keep])) if pub_arr is not None else None

        # P0-12 / 3B-P1-1 / P0-XSEAM-B1-SCALER: Reject INT64_MIN (NaT), PADDING_TS_NS,
        # pre-floor (< 1926-01-01Z, or < 1850-01-01Z on pub when allow_pre_1926=True), and
        # >= 2^62 sentinel timestamps across candidate rows, retained rows, and scalar cutoffs!
        # Valid UTC 0 ns (1970-01-01T00:00:00Z) is explicitly permitted.
        mat_ts_valid = (
            (mat_arr is not None)
            and (val_start_ts_i is not None)
            and _is_valid_ts_scalar(val_start_ts_i)
            and bool(np.all(_valid_ts_mask(mat_arr[cand_mask])))
            and bool(np.all(_valid_ts_mask(mat_arr[row_keep])))
        )
        pub_ts_valid = (
            (pub_arr is not None)
            and (train_cutoff_ts_i is not None)
            and _is_valid_ts_scalar(train_cutoff_ts_i)
            and bool(np.all(_valid_ts_mask(pub_arr[cand_mask], allow_pre_1926=pre_1926)))
            and bool(np.all(_valid_ts_mask(pub_arr[row_keep], allow_pre_1926=pre_1926)))
        )
        mat_ge_pub = (
            bool(np.all(mat_arr[row_keep] >= pub_arr[row_keep]))
            if (mat_arr is not None and pub_arr is not None)
            else True
        )

        mat_verified = (
            mat_ts_valid
            and (max_ret_mat is not None)
            and (val_start_ts_i is not None)
            and (max_ret_mat < val_start_ts_i)
            and mat_ge_pub
        )
        pub_verified = (
            pub_ts_valid
            and (max_ret_pub is not None)
            and (train_cutoff_ts_i is not None)
            and (max_ret_pub <= train_cutoff_ts_i)
        )

        ineligible_reasons: list[str] = []
        if self.allow_zero_purge_ablation:
            ineligible_reasons.append("ZERO_PURGE_ABLATION_ENABLED")
        if self.purge_gap_sessions < self.max_horizon_sessions or self.purge_gap_sessions <= 0:
            ineligible_reasons.append("INSUFFICIENT_PURGE_GAP")
        if self.embargo_sessions < CERT_MIN_EMBARGO_SESSIONS:
            ineligible_reasons.append(f"EMBARGO_BELOW_{CERT_MIN_EMBARGO_SESSIONS}_SESSIONS")
        if mat_arr is not None and not mat_ts_valid:
            ineligible_reasons.append("INVALID_OR_SENTINEL_MATURITY_TIMESTAMP")
        elif mat_arr is not None and pub_arr is not None and not mat_ge_pub:
            ineligible_reasons.append("MATURITY_PRECEDES_PUBLICATION_TIMESTAMP")
        elif not mat_verified:
            ineligible_reasons.append("MISSING_OR_UNVERIFIED_MATURITY_CLOCK")
        if pub_arr is not None and not pub_ts_valid:
            ineligible_reasons.append("INVALID_OR_SENTINEL_PUBLICATION_TIMESTAMP")
        elif not pub_verified:
            ineligible_reasons.append("MISSING_OR_UNVERIFIED_PUBLICATION_CLOCK")
        if (
            val_start_ts_i is not None
            and train_cutoff_ts_i is not None
            and _is_valid_ts_scalar(val_start_ts_i)
            and _is_valid_ts_scalar(train_cutoff_ts_i)
            and train_cutoff_ts_i > val_start_ts_i
        ):
            ineligible_reasons.append("TRAIN_CUTOFF_EXCEEDS_VAL_START")

        cert_eligible = len(ineligible_reasons) == 0
        if self.require_cert_clocks and not cert_eligible:
            raise ValueError(
                f"Scaler failed V15 certification boundary checks: {ineligible_reasons}"
            )
        cert_receipt = ScalerCertificationReceipt(
            eligible_for_v15_cert=cert_eligible,
            ineligible_reasons=tuple(ineligible_reasons),
            market_id=self.market_id,
            max_horizon_sessions=self.max_horizon_sessions,
            purge_gap_sessions=self.purge_gap_sessions,
            embargo_sessions=self.embargo_sessions,
            val_start_session=val_start_sess_i,
            max_retained_session=max_ret_sess,
            n_retained_rows=n_ret_rows,
            n_retained_sessions=int(actual_retained_sessions.size),
            retained_train_days_sha256=retained_sha,
            maturity_clock_verified=mat_verified,
            max_retained_matured_ts_ns=max_ret_mat,
            val_start_ts_ns=val_start_ts_i,
            publication_clock_verified=pub_verified,
            max_retained_public_avail_ts_ns=max_ret_pub,
            train_cutoff_ts_ns=train_cutoff_ts_i,
        )

        # Active-only observation mask (mask_shape=[1] or [2] + ERA_ABSENT exclusion).
        active_mat = self._active_matrix_for_mask(arr, mask, presence_i8) & row_keep[:, None]

        centers = np.zeros(n_feat, dtype=np.float64)
        scales = np.ones(n_feat, dtype=np.float64)
        counts = np.zeros(n_feat, dtype=np.int64)
        statuses: list[str] = []

        dbl_max = float(np.finfo(np.float64).max)
        n_rows_fit = arr.shape[0]
        arr_f = np.asfortranarray(arr) if n_feat > 1 else arr
        act_f = np.asfortranarray(active_mat) if n_feat > 1 else active_mat
        col_counts = np.sum(act_f, axis=0)

        for c in range(n_feat):
            cnt = int(col_counts[c])
            counts[c] = cnt
            if cnt < self.min_active_samples:
                centers[c] = 0.0
                scales[c] = 1.0
                statuses.append("fallback_too_few")
                continue

            vals = arr_f[:, c] if cnt == n_rows_fit else arr_f[act_f[:, c], c]
            val_mag = float(np.max(np.abs(vals)))
            if val_mag == 0.0:
                centers[c] = 0.0
                scales[c] = 1.0
                statuses.append("ZERO_SCALE_DEGENERATE")
                continue

            # Partition in raw units first (comparisons never overflow or underflow!).
            # Then dyadically prescale using core quartile magnitude (`q25..q75`), NOT `max|vals|`,
            # so a single extreme outlier (e.g. 1e119..1e307 alongside O(1) bulk) neither underflows
            # bulk values nor inflates `core_deg_tol_s` into a false fallback to `'std'` (P1-B1-4).
            buf_raw = np.array(vals, dtype=np.float64, copy=True)
            p25 = 0.25 * float(cnt - 1)
            p50 = 0.5 * float(cnt - 1)
            p75 = 0.75 * float(cnt - 1)
            i25_0, i25_1 = int(math.floor(p25)), int(math.ceil(p25))
            i50_0, i50_1 = int(math.floor(p50)), int(math.ceil(p50))
            i75_0, i75_1 = int(math.floor(p75)), int(math.ceil(p75))
            buf_raw.partition(sorted({i25_0, i25_1, i50_0, i50_1, i75_0, i75_1}))

            core_mag = max(
                abs(float(buf_raw[i25_0])),
                abs(float(buf_raw[i25_1])),
                abs(float(buf_raw[i50_0])),
                abs(float(buf_raw[i50_1])),
                abs(float(buf_raw[i75_0])),
                abs(float(buf_raw[i75_1])),
            )
            # C1-P1-4: 4 * eps_f64 (~8.88e-16) relative tolerance rejects genuinely constant
            # channels while preserving low-vol high-offset signals such as 1e9 + 1e-5 * N(0, 1)
            # (where IQR/1.349 ~ 8.3e-6 >> 8.88e-7 = 4 * eps_f64 * 1e9).
            _rel_deg_eps = 4.0 * float(np.finfo(np.float64).eps)
            if core_mag == 0.0 or (1e-100 <= core_mag <= 1e100):
                exp2 = 0
                buf_c = buf_raw
                core_deg_tol_s = _rel_deg_eps * core_mag
            else:
                _, exp2 = math.frexp(core_mag)
                with np.errstate(over="ignore", under="ignore"):
                    buf_c = np.ldexp(buf_raw, -exp2)
                core_deg_tol_s = _rel_deg_eps * math.ldexp(core_mag, -exp2)

            # Subtract anchor = buf_c[i50_0] (lower median) before a + f*(b-a) interpolation
            # to eliminate cancellation on high-offset low-vol inputs (e.g. 1e9 + 1e-5*u).
            anchor_s = float(buf_c[i50_0])
            f25 = p25 - float(i25_0)
            f50 = p50 - float(i50_0)
            f75 = p75 - float(i75_0)

            d25_0 = float(buf_c[i25_0]) - anchor_s
            q25_off = (
                d25_0 if i25_0 == i25_1 else d25_0 + f25 * (float(buf_c[i25_1]) - anchor_s - d25_0)
            )
            med_off = 0.0 if i50_0 == i50_1 else f50 * (float(buf_c[i50_1]) - anchor_s)
            d75_0 = float(buf_c[i75_0]) - anchor_s
            q75_off = (
                d75_0 if i75_0 == i75_1 else d75_0 + f75 * (float(buf_c[i75_1]) - anchor_s - d75_0)
            )

            try:
                med = math.ldexp(anchor_s + med_off, exp2)
            except OverflowError:
                med = math.copysign(dbl_max, anchor_s)

            iqr_scaled = (q75_off - q25_off) / IQR_TO_SIGMA
            try:
                iqr_s = math.ldexp(iqr_scaled, exp2)
            except OverflowError:
                iqr_s = dbl_max

            # O(N) partition MAD (0 extra full sorts; extreme tail overflows rank above median).
            with np.errstate(over="ignore", invalid="ignore"):
                sh_c = buf_c - anchor_s
                dev_abs = np.abs(sh_c - med_off)
            dev_abs.partition([i50_0] if i50_0 == i50_1 else [i50_0, i50_1])
            m0 = float(dev_abs[i50_0])
            m1 = float(dev_abs[i50_1])
            mad_half_s = (
                m0 if i50_0 == i50_1 else (m0 + f50 * (m1 - m0) if math.isfinite(m1) else m1)
            )
            mad_scaled = mad_half_s * MAD_TO_SIGMA if math.isfinite(mad_half_s) else math.inf
            if math.isfinite(mad_scaled):
                try:
                    mad_s = math.ldexp(mad_scaled, exp2)
                except OverflowError:
                    mad_s = dbl_max
            else:
                mad_s = dbl_max

            if iqr_scaled > core_deg_tol_s:
                raw_s = max(iqr_s, mad_s)
                centers[c] = med
                scales[c] = min(max(raw_s, self.scale_min), dbl_max)
                statuses.append("iqr_mad")
            elif mad_scaled > core_deg_tol_s:
                centers[c] = med
                scales[c] = min(max(mad_s, self.scale_min), dbl_max)
                statuses.append("mad")
            else:
                # Only compute compensated shifted population SD when IQR & MAD are degenerate.
                # Prescale by global val_mag here so extreme outliers never overflow sh_s.
                if 1e-100 <= val_mag <= 1e100:
                    exp_sd = 0
                    buf_sd = buf_raw
                    sd_deg_tol = _rel_deg_eps * val_mag
                else:
                    _, exp_sd = math.frexp(val_mag)
                    buf_sd = np.ldexp(buf_raw, -exp_sd)
                    sd_deg_tol = _rel_deg_eps * math.ldexp(val_mag, -exp_sd)
                sh_sd = buf_sd - float(buf_sd[i50_0])
                dm_u = math.fsum(sh_sd.tolist()) / float(cnt)
                diff_u = sh_sd - dm_u
                max_du = float(np.max(np.abs(diff_u)))
                if max_du == 0.0:
                    sd_scaled = 0.0
                    sd_v = 0.0
                else:
                    _, e_du = math.frexp(max_du)
                    u_n = np.ldexp(diff_u, -e_du)
                    sd_scaled = math.ldexp(
                        math.sqrt(max(math.fsum((u_n * u_n).tolist()) / float(cnt), 0.0)), e_du
                    )
                    try:
                        sd_v = math.ldexp(sd_scaled, exp_sd)
                    except OverflowError:
                        sd_v = dbl_max
                if sd_scaled <= sd_deg_tol:
                    centers[c] = med
                    scales[c] = 1.0
                    statuses.append("ZERO_SCALE_DEGENERATE")
                else:
                    centers[c] = med
                    scales[c] = min(max(sd_v, self.scale_min), dbl_max)
                    statuses.append("std")

        if not (np.isfinite(centers).all() and np.isfinite(scales).all() and (scales > 0.0).all()):
            raise RuntimeError("PurgedScalerV15 fit produced non-finite or non-positive parameters")

        self.is_fitted = True
        self.n_features = n_feat
        self.center_ = centers
        self.scale_ = scales
        self.channel_status_ = statuses
        self.active_counts_ = counts
        self.untrained_channel_mask_ = (counts < self.min_active_samples).astype(np.bool_)
        self.retained_train_sessions_ = actual_retained_sessions
        self.retained_train_days_sha256_ = retained_sha
        self.val_start_session_ = int(val_start_session)
        self.eligible_for_v15_cert = cert_eligible
        self.cert_receipt_ = cert_receipt
        return self

    def _transform_raw_and_clipped(
        self,
        arr: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        presence_i8: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(z_raw_masked, z_clipped_masked, active_mat)`` (Pass 9B #26 pre-clip audit)."""
        if not self.is_fitted or self.center_ is None or self.scale_ is None:
            raise RuntimeError("PurgedScalerV15 must be fitted before calling transform()")
        if arr.ndim != 2 or arr.shape[1] != self.n_features:
            raise ValueError(f"Expected [N, {self.n_features}], got {arr.shape}")

        active_mat = self._active_matrix_for_mask(arr, mask, presence_i8)
        # C4-DATA-P1-2 (CARBON-XSEAM-P1-4): Quarantine zero/sub-threshold train-coverage columns
        # (active_counts_[c] < min_active_samples) to exact 0.0 OOS so untrained weights never
        # detonate when a truncated series (e.g. BAMLH0A3HYC 17 Dec-2023 rows) activates in D_ev!
        if (
            self.zero_train_coverage_policy == "gate_era_absent"
            and self.untrained_channel_mask_ is not None
            and bool(np.any(self.untrained_channel_mask_))
        ):
            active_mat = active_mat & (~self.untrained_channel_mask_[None, :])
        c_row = self.center_[None, :]
        s_row = self.scale_[None, :]
        safe_x = np.where(active_mat, arr, c_row)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            diff_raw = safe_x - c_row
            if bool(np.isfinite(diff_raw).all()):
                ratio = diff_raw / s_row
                diff_h: np.ndarray | None = None
            else:
                diff_h = 0.5 * safe_x - 0.5 * c_row
                half_ratio = diff_h / (0.5 * s_row)
                ratio = np.where(np.isfinite(diff_raw), diff_raw / s_row, half_ratio)
            z_raw = np.arcsinh(ratio)
            # Pass 10B P2-4: For finite diffs whose ratio overflows (e.g. x=DBL_MAX, s=0.05 with
            # clip_limit > 714), compute exact asymptotic asinh(diff/s) via frexp without overflow!
            if not bool(np.isfinite(ratio).all()):
                if diff_h is None:
                    diff_h = 0.5 * safe_x - 0.5 * c_row
                ov_mask = (~np.isfinite(ratio)) & np.isfinite(diff_h) & (diff_h != 0.0)
                if bool(ov_mask.any()):
                    ln2 = math.log(2.0)
                    use_raw_d = np.isfinite(diff_raw) & (diff_raw != 0.0)
                    eff_d = np.where(use_raw_d, diff_raw, diff_h)
                    extra_ln2 = np.where(use_raw_d, ln2, 2.0 * ln2)
                    m_d, e_d = np.frexp(np.where(ov_mask, np.abs(eff_d), 1.0))
                    m_s, e_s = np.frexp(np.broadcast_to(s_row, safe_x.shape))
                    asinh_ov = np.sign(eff_d) * (
                        extra_ln2 + np.log(m_d / m_s) + (e_d - e_s).astype(np.float64) * ln2
                    )
                    z_raw = np.where(ov_mask, asinh_ov, z_raw)
        z_clipped = np.clip(z_raw, -self.clip_limit, self.clip_limit)
        return np.where(active_mat, z_raw, 0.0), np.where(active_mat, z_clipped, 0.0), active_mat

    def transform(
        self,
        x: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        presence_i8: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply ``clip(asinh((x - c_0) / s_0), -clip_limit, clip_limit)`` to active cells."""
        arr = _as_unmasked_f64(x, "x")
        _, z_clipped, _ = self._transform_raw_and_clipped(arr, mask=mask, presence_i8=presence_i8)
        return z_clipped

    def transform_with_presence(
        self,
        x: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        presence_i8: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(z_clipped, out_presence_i8)``; untrained cols -> ``ERA_ABSENT (-1)``."""
        arr = _as_unmasked_f64(x, "x")
        _, z_clipped, active_mat = self._transform_raw_and_clipped(
            arr, mask=mask, presence_i8=presence_i8
        )
        n_rows, n_feat = arr.shape
        if presence_i8 is not None:
            pres = _validate_presence_i8(presence_i8, n_rows, n_feat)
            if pres.ndim == 1:
                out_pres = np.broadcast_to(pres[:, None], (n_rows, n_feat)).copy()
            else:
                out_pres = pres.copy()
            out_pres = np.where(active_mat, out_pres, np.int8(-1))
        else:
            out_pres = np.where(active_mat, np.int8(1), np.int8(-1))
        if (
            self.zero_train_coverage_policy == "gate_era_absent"
            and self.untrained_channel_mask_ is not None
            and bool(np.any(self.untrained_channel_mask_))
        ):
            out_pres[:, self.untrained_channel_mask_] = np.int8(-1)
        return z_clipped, out_pres

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        """Exact inverse ``c_0 + s_0 * sinh(z)`` for unclipped active coordinates."""
        if not self.is_fitted or self.center_ is None or self.scale_ is None:
            raise RuntimeError("PurgedScalerV15 must be fitted before calling inverse_transform()")
        arr = _as_unmasked_f64(z, "z")
        if arr.ndim != 2 or arr.shape[1] != self.n_features:
            raise ValueError(f"Expected [N, {self.n_features}], got {arr.shape}")
        return self.center_[None, :] + self.scale_[None, :] * np.sinh(arr)

    def audit_transform_health(
        self,
        x: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        presence_i8: np.ndarray | None = None,
        era_ids: np.ndarray | None = None,
        max_saturation_rate: float = GATE_QM3_MAX_SATURATION_RATE,
        max_fallback_rate: float = GATE_QM3_MAX_FALLBACK_RATE,
        min_iqr_z: float = GATE_QM3_MIN_IQR_Z,
        min_spearman: float = GATE_QM3_MIN_SPEARMAN,
        min_era_coverage: float = 0.0,
    ) -> ScalerHealthAudit:
        """Run full sealed ``Gate_QM_3`` audit (§20.3.3 L1575, P1-10).

        Enforces ALL acceptance criteria on measured rows without omitting constant/degenerate
        channels:
        1. Overall AND per-channel ``|z| >= 8.0`` saturation ``<= 0.5%`` (``max_saturation_rate``).
        2. Fallback & degenerate-channel rate strictly ``< 5%`` (``max_fallback_rate``).
        3. Non-degenerate dispersion ``min_active_iqr_z >= 0.25`` (including constant/failed
           active channels — never silently excluded!).
        4. Rank-order preservation ``min_active_spearman >= 0.99`` (including constant/failed
           active channels, which score ``0.0``!).
        5. Signal preservation strictly beating a constant-median control (``IQR_z == 0.0``).
        6. Per-era coverage, saturation, and dispersion checks whenever ``era_ids`` is given.
        """
        # P1-10: NEVER allow caller arguments to relax sealed Gate_QM_3 acceptance thresholds!
        if (
            not math.isfinite(max_saturation_rate)
            or max_saturation_rate <= 0.0
            or max_saturation_rate > GATE_QM3_MAX_SATURATION_RATE
        ):
            raise ValueError(
                f"Cannot relax sealed Gate_QM_3 max_saturation_rate ({max_saturation_rate}); "
                f"must lie in (0, {GATE_QM3_MAX_SATURATION_RATE}]"
            )
        if (
            not math.isfinite(max_fallback_rate)
            or max_fallback_rate <= 0.0
            or max_fallback_rate > GATE_QM3_MAX_FALLBACK_RATE
        ):
            raise ValueError(
                f"Cannot relax sealed Gate_QM_3 max_fallback_rate ({max_fallback_rate}); "
                f"must lie in (0, {GATE_QM3_MAX_FALLBACK_RATE}]"
            )
        if not math.isfinite(min_iqr_z) or min_iqr_z < GATE_QM3_MIN_IQR_Z:
            raise ValueError(
                f"Cannot relax sealed Gate_QM_3 min_iqr_z ({min_iqr_z}); "
                f"must be >= {GATE_QM3_MIN_IQR_Z}"
            )
        if not math.isfinite(min_spearman) or min_spearman < GATE_QM3_MIN_SPEARMAN:
            raise ValueError(
                f"Cannot relax sealed Gate_QM_3 min_spearman ({min_spearman}); "
                f"must be >= {GATE_QM3_MIN_SPEARMAN}"
            )
        if not math.isfinite(min_era_coverage) or min_era_coverage < 0.0:
            raise ValueError(f"min_era_coverage must be finite and >= 0.0, got {min_era_coverage}")

        arr = _as_unmasked_f64(x, "x")
        z_raw_all, z, active = self._transform_raw_and_clipped(
            arr, mask=mask, presence_i8=presence_i8
        )
        n_rows, n_feat = arr.shape

        per_ch_sat = np.zeros(n_feat, dtype=np.float64)
        per_ch_iqr = np.zeros(n_feat, dtype=np.float64)
        per_ch_rho = np.zeros(n_feat, dtype=np.float64)
        active_ch_iqrs: list[float] = []
        active_ch_rhos: list[float] = []
        nondeg_ch_iqrs: list[float] = []
        nondeg_ch_rhos: list[float] = []
        ch_vars: list[float] = []

        arr_f = np.asfortranarray(arr) if n_feat > 1 else arr
        z_f = np.asfortranarray(z) if n_feat > 1 else z
        act_f = np.asfortranarray(active) if n_feat > 1 else active
        # Pass 9B #26: Measure |z| >= 8.0 saturation BEFORE clip_limit once across matrix.
        sat_mask = active & (np.abs(z_raw_all) >= 8.0)
        col_counts = np.sum(act_f, axis=0)
        col_sats = np.sum(sat_mask, axis=0)
        total_act = int(np.sum(col_counts))
        total_sat = int(np.sum(col_sats))
        n_degenerate = 0
        n_empty = 0
        failed_ch_indices: set[int] = set()

        for c in range(n_feat):
            if self.channel_status_[c] in ("fallback_too_few", "ZERO_SCALE_DEGENERATE"):
                failed_ch_indices.add(c)
            n_c = int(col_counts[c])
            if n_c == 0:
                n_empty += 1
                failed_ch_indices.add(c)
                per_ch_iqr[c] = 0.0
                per_ch_rho[c] = 0.0
                continue
            if n_c == n_rows:
                z_c = z_f[:, c]
                x_c = arr_f[:, c]
            else:
                a_c = act_f[:, c]
                z_c = z_f[a_c, c]
                x_c = arr_f[a_c, c]
            per_ch_sat[c] = float(col_sats[c]) / float(n_c)

            sz_c = np.sort(z_c)
            z_mag = max(abs(float(sz_c[0])), abs(float(sz_c[-1])))
            iqr_z = _iqr_from_sorted_1d(sz_c)
            std_z = _safe_std_fp64(z_c, known_mag=z_mag)
            with np.errstate(over="ignore"):
                var_z = float(std_z * std_z)
            per_ch_iqr[c] = iqr_z
            ch_vars.append(var_z)

            x_mag = float(np.max(np.abs(x_c)))
            std_x = _safe_std_fp64(x_c, known_mag=x_mag)
            _rel_deg_audit = 4.0 * float(np.finfo(np.float64).eps)
            if (
                x_mag == 0.0
                or z_mag == 0.0
                or std_x <= _rel_deg_audit * x_mag
                or std_z <= _rel_deg_audit * z_mag
            ):
                # Constant / collapsed channel MUST NOT be omitted (P1-10)!
                n_degenerate += 1
                failed_ch_indices.add(c)
                per_ch_rho[c] = 0.0
            else:
                # clip(asinh((x - center) / scale)) with scale > 0 is IEEE monotonically
                # non-decreasing: if sorted z_c is strictly increasing (zero ties), x_c MUST
                # also have zero ties so exact Spearman rho == 1.0 without sorting x_c!
                if sz_c.size >= 2 and bool((sz_c[1:] != sz_c[:-1]).all()):
                    rho_val = 1.0
                else:
                    rho_val = _spearman_monotone_sorted_1d(np.sort(x_c), sz_c)
                per_ch_rho[c] = 0.0 if math.isnan(rho_val) else rho_val
                nondeg_ch_iqrs.append(iqr_z)
                nondeg_ch_rhos.append(per_ch_rho[c])

            active_ch_iqrs.append(iqr_z)
            active_ch_rhos.append(per_ch_rho[c])

        n_fb_fit = sum(
            1 for st in self.channel_status_ if st in ("fallback_too_few", "ZERO_SCALE_DEGENERATE")
        )
        fit_fb_rate = float(n_fb_fit) / float(max(1, n_feat))
        eff_fb_rate = float(len(failed_ch_indices)) / float(max(1, n_feat))
        overall_sat = (float(total_sat) / float(total_act)) if total_act > 0 else 0.0
        min_act_iqr = min(active_ch_iqrs) if active_ch_iqrs else 0.0
        min_act_rho = min(active_ch_rhos) if active_ch_rhos else 0.0
        min_nondeg_iqr = min(nondeg_ch_iqrs) if nondeg_ch_iqrs else 0.0
        min_nondeg_rho = min(nondeg_ch_rhos) if nondeg_ch_rhos else 0.0
        sig_var_mean = float(neumaier_sum_fp64(np.asarray(ch_vars, dtype=np.float64))) / float(
            max(1, len(ch_vars))
        )

        # Constant-median control (z_const == 0 everywhere => IQR_z == 0, var == 0, rho == 0).
        const_control_iqr = 0.0
        beats_const = bool(
            (total_act > 0)
            and (min_act_iqr >= float(min_iqr_z))
            and (min_act_iqr > const_control_iqr)
            and (sig_var_mean > 0.0)
            and (min_act_rho >= float(min_spearman))
        )

        failures: list[str] = []
        if total_act == 0:
            failures.append("ZERO_ACTIVE_OBSERVATIONS")
        # P1-10: Strict '< max_saturation_rate' (0.5% == 0.005 MUST FAIL sealed Gate_QM_3!).
        if overall_sat >= float(max_saturation_rate):
            failures.append(f"OVERALL_SATURATION_GE_{max_saturation_rate:.4f}({overall_sat:.6f})")
        bad_sat_chs = [
            c
            for c in range(n_feat)
            if int(col_counts[c]) > 0 and per_ch_sat[c] >= float(max_saturation_rate)
        ]
        if bad_sat_chs:
            failures.append(f"CHANNEL_SATURATION_GE_LIMIT(channels={bad_sat_chs})")
        if fit_fb_rate >= float(max_fallback_rate) or eff_fb_rate >= float(max_fallback_rate):
            failures.append(
                f"FALLBACK_RATE_GE_{max_fallback_rate:.3f}"
                f"(fit={fit_fb_rate:.4f},effective={eff_fb_rate:.4f})"
            )
        if min_act_iqr < float(min_iqr_z):
            failures.append(f"MIN_ACTIVE_IQR_Z_LT_{min_iqr_z:.2f}({min_act_iqr:.6f})")
        if min_act_rho < float(min_spearman):
            failures.append(f"MIN_ACTIVE_SPEARMAN_LT_{min_spearman:.2f}({min_act_rho:.6f})")
        if not beats_const:
            failures.append("FAILED_SIGNAL_PRESERVATION_VS_CONSTANT_CONTROL")

        # Per-era coverage & per-(era, channel) transform health enforcement (P1-10).
        per_era_cov: dict[int, float] = {}
        per_era_sat: dict[int, float] = {}
        per_era_max_ch_sat: dict[int, float] = {}
        per_era_iqr: dict[int, float] = {}
        if era_ids is None:
            failures.append("MISSING_ERA_IDS_FOR_PER_ERA_AUDIT")
        else:
            eras = _as_checked_int64_1d(era_ids, "era_ids")
            if eras.shape != (n_rows,):
                raise ValueError(f"era_ids shape {eras.shape} != ({n_rows},)")
            for e_val in sorted(set(eras.tolist())):
                e_mask = eras == e_val
                n_e_rows = int(np.sum(e_mask))
                act_e = np.asfortranarray(act_f[e_mask]) if n_feat > 1 else act_f[e_mask]
                sat_e_mat = sat_mask[e_mask]
                col_cnt_e = np.sum(act_e, axis=0)
                col_sat_e = np.sum(sat_e_mat, axis=0)
                n_act_e = int(np.sum(col_cnt_e))
                cov_e = float(n_act_e) / float(max(1, n_e_rows * n_feat))
                per_era_cov[int(e_val)] = cov_e
                if n_act_e == 0:
                    per_era_sat[int(e_val)] = 1.0
                    per_era_max_ch_sat[int(e_val)] = 1.0
                    per_era_iqr[int(e_val)] = 0.0
                    failures.append(f"ERA_{e_val}_ZERO_ACTIVE_COVERAGE")
                    continue
                z_e = np.asfortranarray(z_f[e_mask]) if n_feat > 1 else z_f[e_mask]
                sat_e = float(np.sum(col_sat_e)) / float(n_act_e)
                per_era_sat[int(e_val)] = sat_e
                era_ch_iqrs: list[float] = []
                max_ch_sat_e = 0.0
                bad_era_sat_chs: list[int] = []
                for c in range(n_feat):
                    n_ce = int(col_cnt_e[c])
                    if n_ce > 0:
                        sat_ec = float(col_sat_e[c]) / float(n_ce)
                        if sat_ec > max_ch_sat_e:
                            max_ch_sat_e = sat_ec
                        if sat_ec >= float(max_saturation_rate):
                            bad_era_sat_chs.append(c)
                        z_ec = z_e[:, c] if n_ce == n_e_rows else z_e[act_e[:, c], c]
                        era_ch_iqrs.append(_fast_iqr_1d(z_ec))
                per_era_max_ch_sat[int(e_val)] = max_ch_sat_e
                min_iqr_e = min(era_ch_iqrs) if era_ch_iqrs else 0.0
                per_era_iqr[int(e_val)] = min_iqr_e
                if cov_e <= float(min_era_coverage):
                    failures.append(f"ERA_{e_val}_COVERAGE_LE_{min_era_coverage:.4f}({cov_e:.6f})")
                if sat_e >= float(max_saturation_rate):
                    failures.append(
                        f"ERA_{e_val}_SATURATION_GE_{max_saturation_rate:.4f}({sat_e:.6f})"
                    )
                if bad_era_sat_chs:
                    failures.append(
                        f"ERA_{e_val}_CHANNEL_SATURATION_GE_{max_saturation_rate:.4f}"
                        f"(channels={bad_era_sat_chs})"
                    )
                if min_iqr_e < float(min_iqr_z):
                    failures.append(f"ERA_{e_val}_MIN_IQR_Z_LT_{min_iqr_z:.2f}({min_iqr_e:.6f})")

        return ScalerHealthAudit(
            saturation_rate_ge_8=overall_sat,
            per_channel_saturation_ge_8=per_ch_sat,
            active_coverage=float(total_act) / float(arr.size),
            fallback_rate=fit_fb_rate,
            per_channel_iqr_z=per_ch_iqr,
            min_active_iqr_z=min_act_iqr,
            per_channel_spearman=per_ch_rho,
            min_active_spearman=min_act_rho,
            effective_fallback_rate=eff_fb_rate,
            n_degenerate_channels=n_degenerate,
            n_empty_channels=n_empty,
            min_nondegenerate_iqr_z=min_nondeg_iqr,
            min_nondegenerate_spearman=min_nondeg_rho,
            signal_variance_mean=sig_var_mean,
            constant_control_iqr_z=const_control_iqr,
            signal_beats_constant_control=beats_const,
            per_era_coverage=per_era_cov,
            per_era_saturation_ge_8=per_era_sat,
            per_era_max_channel_saturation_ge_8=per_era_max_ch_sat,
            per_era_min_iqr_z=per_era_iqr,
            gate_qm3_passed=len(failures) == 0,
            gate_qm3_failures=tuple(failures),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize scaler metadata, fitted parameters, and certification boundary receipt."""
        if not self.is_fitted or self.center_ is None or self.scale_ is None:
            raise RuntimeError("Cannot serialize unfitted PurgedScalerV15")
        if self.retained_train_sessions_ is None or self.active_counts_ is None:
            raise RuntimeError("PurgedScalerV15 internal state incomplete during serialization")
        return {
            "scaler_version": "v15_purged_asinh",
            "market_id": self.market_id,
            "max_horizon_sessions": self.max_horizon_sessions,
            "purge_gap_sessions": self.purge_gap_sessions,
            "embargo_sessions": self.embargo_sessions,
            "eligible_for_v15_cert": self.eligible_for_v15_cert,
            "cert_receipt": self.cert_receipt_.to_dict()
            if self.cert_receipt_ is not None
            else None,
            "scale_min": self.scale_min,
            "clip_limit": self.clip_limit,
            "carry_active_eps": self.carry_active_eps,
            "min_active_samples": self.min_active_samples,
            "zero_train_coverage_policy": self.zero_train_coverage_policy,
            "untrained_channel_mask": (
                self.untrained_channel_mask_.tolist()
                if self.untrained_channel_mask_ is not None
                else [False] * self.n_features
            ),
            "val_start_session": self.val_start_session_,
            "n_retained_train_sessions": int(self.retained_train_sessions_.size),
            "retained_train_days_sha256": self.retained_train_days_sha256_,
            "center": self.center_.tolist(),
            "scale": self.scale_.tolist(),
            "channel_status": list(self.channel_status_),
            "active_counts": self.active_counts_.tolist(),
        }
