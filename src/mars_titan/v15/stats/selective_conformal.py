"""Clean-room Selective Conformal Risk Control (``RCPS``, ``LTT``, ``CA-OCRC``) for V15.

Implements finite-sample, embargoed-block distribution-free risk control (§11.1–§11.3,
§17.5.5 L1220) with ZERO external conformal library dependencies:
- Embargoed chronological block partitioning (``embargo_gap >= max_horizon_sessions``) to
  preserve finite-sample validity under temporal overlap & serial dependence.
- Maurer & Pontil (2009) Theorem 4 Empirical-Bernstein UCB + exact closed-form p-value
  bijection, Hoeffding UCB/p-value, and Clopper-Pearson exact Binomial inversion.
- ``RCPSCalibrator`` (Bates et al. 2021): fixed-sequence risk-controlling prediction sets
  for monotone risks.
- ``LTTCalibrator`` (Angelopoulos et al. 2021/2025): Learn-Then-Test with Holm-Bonferroni,
  Bonferroni, or fixed-sequence FWER control for non-monotone selective risks (including
  fail-closed ``loss = 1.0`` on empty-selection blocks so ``0/0`` can never fake ``0%`` error).
- ``CAOCRCController`` (Wang & Simeone 2026): Coverage-Aware Online Conformal Risk Control
  with strict delayed-feedback maturity queue (zero immature-label peeking) & IPW support.
- Abstention-aware selective precision / coverage / payoff-ratio evaluation (§11.1 Thm 3).
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from enum import StrEnum

import numpy as np
from scipy import stats

from mars_titan.v15.kernels.exact_numerics import neumaier_sum_fp64


def _as_unmasked_f64(val: object, name: str) -> np.ndarray:
    """Coerce ``val`` to float64 ndarray rejecting MaskedArray and timedelta64/datetime64."""
    if isinstance(val, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray (masked entries forbidden)")
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be real numeric, got {type(val).__name__}")
    raw = np.asarray(val)
    if raw.dtype.kind in ("b", "O", "m", "M", "c", "U", "S", "V"):
        raise TypeError(f"{name} requires real numeric dtype, got {raw.dtype}")
    return np.asarray(raw, dtype=np.float64)


INT64_MIN_SENTINEL: int = -(1 << 63)
INT64_MAX_SENTINEL: int = (1 << 63) - 1


class DependenceAssumption(StrEnum):
    """Closed set of V15-supported temporal dependence assumptions for block bounds (P1-8)."""

    M_DEPENDENT_EMBARGOED_BLOCKS = "m_dependent_embargoed_blocks"
    BETA_MIXING_EMBARGOED_BLOCKS = "beta_mixing_embargoed_blocks"
    EXCHANGEABLE_SESSIONS = "exchangeable_sessions"


def _validate_dependence_assumption(
    val: DependenceAssumption | str,
) -> DependenceAssumption:
    if isinstance(val, DependenceAssumption):
        return val
    try:
        return DependenceAssumption(str(val))
    except ValueError as exc:
        allowed = [m.value for m in DependenceAssumption]
        raise ValueError(
            f"Unsupported dependence_assumption={val!r}; must be one of {allowed}"
        ) from exc


# ---------------------------------------------------------------------------
# Embargoed Block Partitioning & Finite-Sample Concentration Bounds
# ---------------------------------------------------------------------------


def embargoed_block_slices(
    n_obs: int,
    *,
    block_size: int,
    embargo_gap: int,
    allow_zero_embargo_ablation: bool = False,
) -> list[slice]:
    """Build disjoint chronological block slices separated by at least ``embargo_gap`` steps."""
    if n_obs < 1:
        raise ValueError(f"n_obs must be >= 1, got {n_obs}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if embargo_gap < 0:
        raise ValueError(f"embargo_gap must be >= 0, got {embargo_gap}")
    if not allow_zero_embargo_ablation and embargo_gap < 1:
        raise ValueError(
            f"embargo_gap must be >= 1 for embargoed-block certification (got {embargo_gap}); "
            "pass allow_zero_embargo_ablation=True only for non-certified ablation diagnostics."
        )

    stride = int(block_size) + int(embargo_gap)
    slices: list[slice] = []
    start = 0
    while start + block_size <= n_obs:
        slices.append(slice(start, start + block_size))
        start += stride
    return slices


def _as_checked_signed_int64_1d(arr: np.ndarray, name: str) -> np.ndarray:
    """Convert to 1-D signed ``int64`` strictly rejecting unsigned/bool/float/timedelta dtypes."""
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray (masked entries forbidden)")
    raw = np.asarray(arr)
    if raw.ndim != 1 or raw.size < 1:
        raise ValueError(f"{name} must be a non-empty 1-D array, got shape {raw.shape}")
    if raw.dtype == np.bool_ or raw.dtype.kind != "i":
        raise TypeError(
            f"{name} must have signed integer dtype (rejecting unsigned/bool/float/timedelta), "
            f"got {raw.dtype}"
        )
    return raw.astype(np.int64, copy=False)


def embargoed_session_block_indices(
    session_ids: np.ndarray,
    *,
    block_size: int,
    embargo_gap: int,
    allow_zero_embargo_ablation: bool = False,
) -> list[np.ndarray]:
    """Build disjoint chronological row-index blocks counted strictly in **sessions** (P1-8).

    Groups rows by unique chronological ``session_ids`` so each block spans exactly
    ``block_size`` distinct trading sessions and consecutive blocks are separated by at
    least ``embargo_gap`` **full sessions** (never merely ``embargo_gap`` rows on a
    multi-asset panel!). Runs in ``O(N log N)`` time.
    """
    sess = _as_checked_signed_int64_1d(session_ids, "session_ids")
    if bool(np.any(sess == INT64_MIN_SENTINEL)):
        raise ValueError("session_ids contains INT64_MIN/NaT sentinel values")

    order = np.argsort(sess, kind="mergesort")
    sess_sorted = sess[order]
    uniq_s, start_pos, counts = np.unique(sess_sorted, return_index=True, return_counts=True)
    sess_slices = embargoed_block_slices(
        int(uniq_s.size),
        block_size=block_size,
        embargo_gap=embargo_gap,
        allow_zero_embargo_ablation=allow_zero_embargo_ablation,
    )
    blocks: list[np.ndarray] = []
    for sl in sess_slices:
        lo = int(start_pos[sl.start])
        hi = int(start_pos[sl.stop - 1] + counts[sl.stop - 1])
        blocks.append(order[lo:hi])
    return blocks


def _block_lagk_autocorr(block_vals: np.ndarray, lag: int) -> float:
    """Diagnostic lag-``k`` autocorrelation across embargoed blocks."""
    v = _as_unmasked_f64(block_vals, "block_vals")
    k = int(lag)
    if k < 1 or v.size <= k + 1 or not np.isfinite(v).all():
        return 0.0
    mu = float(neumaier_sum_fp64(v)) / float(v.size)
    c = v - mu
    denom = float(neumaier_sum_fp64(c * c))
    if denom <= 1e-18:
        return 0.0
    num = float(neumaier_sum_fp64(c[:-k] * c[k:]))
    return float(np.clip(num / denom, -1.0, 1.0))


def _block_lag1_autocorr(block_vals: np.ndarray) -> float:
    """Diagnostic lag-1 autocorrelation across consecutive embargoed blocks."""
    return _block_lagk_autocorr(block_vals, 1)


def _block_runs_zscore(block_vals: np.ndarray) -> float:
    """Two-sided Wald-Wolfowitz runs test z-score around the block mean (catches alternation)."""
    v = _as_unmasked_f64(block_vals, "block_vals")
    n = v.size
    if n < 20 or not np.isfinite(v).all():
        return 0.0
    mu = float(neumaier_sum_fp64(v)) / float(n)
    above = v > mu
    n1 = int(np.sum(above))
    n0 = n - n1
    if n1 < 5 or n0 < 5:
        return 0.0
    runs = 1 + int(np.sum(above[1:] != above[:-1]))
    prod = 2.0 * float(n1) * float(n0)
    exp_runs = 1.0 + prod / float(n)
    var_runs = (prod * (prod - float(n))) / (float(n) * float(n) * float(n - 1))
    if var_runs <= 1e-12:
        return 0.0
    return abs(float(runs) - exp_runs) / math.sqrt(var_runs)


def _block_split_shift_zscore(block_vals: np.ndarray) -> float:
    """Welch two-half block-split mean-shift z-score (catches structural regime shifts).

    Uses exact 0-ULP dyadic ``frexp``/``ldexp`` prescaling, common-anchor shifted means,
    compensated per-half variance, ``math.hypot``, and a scale-free zero check (S1-P1-06).
    """
    v = _as_unmasked_f64(block_vals, "block_vals")
    n = v.size
    if n < 20 or not np.isfinite(v).all():
        return 0.0
    mag = float(np.max(np.abs(v)))
    if mag == 0.0:
        return 0.0
    _, exp2 = math.frexp(mag)
    vs = np.ldexp(v, -exp2)
    half = n // 2
    h1 = vs[:half]
    h2 = vs[half:]
    n1 = float(h1.size)
    n2 = float(h2.size)
    a0 = float(vs[0])
    dm1 = math.fsum((h1 - a0).tolist()) / n1
    dm2 = math.fsum((h2 - a0).tolist()) / n2
    diff_mean = abs(dm1 - dm2)

    def _half_se(h: np.ndarray, n_f: float) -> float:
        ah = float(h[0])
        sh = h - ah
        dm = math.fsum(sh.tolist()) / n_f
        dev = sh - dm
        d_mag = float(np.max(np.abs(dev)))
        if d_mag == 0.0:
            return 0.0
        _, d_exp = math.frexp(d_mag)
        u = np.ldexp(dev, -d_exp)
        var_u = math.fsum((u * u).tolist()) / (n_f - 1.0)
        return math.ldexp(math.sqrt(max(var_u, 0.0) / n_f), d_exp)

    se = math.hypot(_half_se(h1, n1), _half_se(h2, n2))
    if se == 0.0:
        return float("inf") if diff_mean > 0.0 else 0.0
    return diff_mean / se


def _audit_block_dependence(
    block_stat: np.ndarray,
    block_raw_err: np.ndarray,
    *,
    max_block_lag1_autocorr: float,
    allow_zero_variance_errors: bool,
) -> tuple[bool, tuple[str, ...], float]:
    """Fail-closed empirical across-block dependence & stationarity screen (P1-8).

    NOTE: No single-path empirical diagnostic can *prove* i.i.d. / mixing independence;
    this screen refutes observable violations while finite-sample certification ALSO requires
    an explicit caller ``independence_assumption_attestation``.

    Rejects:
    1. Repeated common-loss / zero-innovation degeneracies (``ptp == 0`` across ``>= 10`` blocks)
       unless explicitly overridden via ``allow_zero_variance_errors=True`` (which forces
       ``certification_valid=False``).
    2. Two-sided multi-lag autocorrelation ``max_{k=1..K} |acf(k)|`` exceeding
       ``min(0.65, max(max_block_lag1_autocorr, 3.5 / sqrt(B)))`` (catches BOTH persistent
       positive autocorr AND deterministic alternating negative lag-1 / positive lag-2 patterns!).
    3. Wald-Wolfowitz runs non-randomness (``|z_runs| > 5.0``) on ``B >= 20`` blocks.
    4. Two-half structural regime mean-shift (``|z_split| > 5.0``) on ``B >= 20`` blocks.
    """
    n_b = int(block_stat.size)
    lag1_stat = _block_lag1_autocorr(block_stat)
    lag1_raw = _block_lag1_autocorr(block_raw_err)
    rep_lag1 = lag1_stat if abs(lag1_stat) >= abs(lag1_raw) else lag1_raw
    failures: list[str] = []

    if n_b >= 10:
        if not allow_zero_variance_errors:
            if float(np.ptp(block_raw_err)) <= 1e-12:
                failures.append("ZERO_EMPIRICAL_ERROR_INNOVATION_ACROSS_BLOCKS")
            elif float(np.ptp(block_stat)) <= 1e-12:
                failures.append("ZERO_BLOCK_STATISTIC_INNOVATION_ACROSS_BLOCKS")

        max_lag = min(5, max(1, n_b // 4))
        max_abs_acf = 0.0
        worst_lag = 1
        for k in range(1, max_lag + 1):
            a_k = max(
                abs(_block_lagk_autocorr(block_stat, k)),
                abs(_block_lagk_autocorr(block_raw_err, k)),
            )
            if a_k > max_abs_acf:
                max_abs_acf = a_k
                worst_lag = k

        acf_limit = min(0.65, max(float(max_block_lag1_autocorr), 3.5 / math.sqrt(float(n_b))))
        if max_abs_acf > acf_limit:
            failures.append(
                f"EXCESSIVE_BLOCK_AUTOCORR(lag={worst_lag},abs_acf={max_abs_acf:.4f}"
                f">limit={acf_limit:.4f})"
            )

        if n_b >= 20:
            z_runs = max(_block_runs_zscore(block_stat), _block_runs_zscore(block_raw_err))
            if z_runs > 5.0:
                failures.append(f"EXCESSIVE_BLOCK_RUNS_NONRANDOMNESS(z={z_runs:.2f}>5.0)")
            z_split = max(
                _block_split_shift_zscore(block_stat), _block_split_shift_zscore(block_raw_err)
            )
            if z_split > 5.0:
                failures.append(f"BLOCK_SPLIT_REGIME_SHIFT_DETECTED(z={z_split:.2f}>5.0)")

    return len(failures) == 0, tuple(failures), rep_lag1


def embargoed_block_means(
    losses: np.ndarray,
    *,
    block_size: int,
    embargo_gap: int,
    allow_zero_embargo_ablation: bool = False,
) -> np.ndarray:
    """Compute compensated FP64 means over disjoint embargo-separated chronological blocks."""
    arr = _as_unmasked_f64(losses, "losses")
    if arr.ndim != 1:
        raise ValueError(f"losses must be 1-D, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("losses contains non-finite values")
    slices = embargoed_block_slices(
        arr.size,
        block_size=block_size,
        embargo_gap=embargo_gap,
        allow_zero_embargo_ablation=allow_zero_embargo_ablation,
    )
    if not slices:
        raise ValueError(
            f"Too few observations (n={arr.size}) for "
            f"block_size={block_size}, embargo={embargo_gap}"
        )
    means = np.empty(len(slices), dtype=np.float64)
    for idx, sl in enumerate(slices):
        means[idx] = float(neumaier_sum_fp64(arr[sl])) / float(block_size)
    return means


_PVAL_DEC_PREC: int = 80
_PVAL_DEC_EMAX: int = 999_999_999
_PVAL_DEC_EMIN: int = -999_999_999


def _decimal_exp_from_log(log_p: float) -> Decimal:
    """Compute 80-digit ``Decimal`` value of ``exp(log_p)`` with extended exponent range."""
    if not math.isfinite(log_p):
        return Decimal(0) if log_p == float("-inf") else Decimal(1)
    if log_p >= 0.0:
        return Decimal(1)
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        return Decimal.from_float(float(log_p)).exp()


def _conservative_exp_pvalue_from_decimal(p_dec: Decimal) -> float:
    """Round an 80-digit ``Decimal`` probability strictly UPWARD to binary64 (Pass 9B #11).

    Guarantees ``Decimal.from_float(result) >= p_dec`` for every positive probability, so
    reported p-values NEVER round below ``exp(log_p)`` (e.g. ``exp(-4)`` rounds strictly up!).
    """
    if p_dec <= 0:
        return 0.0
    if p_dec >= 1:
        return 1.0
    min_sub = math.ldexp(1.0, -1074)
    if p_dec <= Decimal.from_float(min_sub):
        return min_sub
    p_val = float(p_dec)
    while p_val < 1.0 and Decimal.from_float(p_val) < p_dec:
        p_val = math.nextafter(p_val, 1.0)
    return min(1.0, p_val)


def _conservative_exp_pvalue(log_p: float) -> float:
    """Convert exact ``log_p <= 0`` to binary64 p-value rounded strictly upward (Pass 9B #11)."""
    return _conservative_exp_pvalue_from_decimal(_decimal_exp_from_log(log_p))


def _decimal_ceil_f64(val_dec: Decimal, *, upper_cap: float = float("inf")) -> float:
    """Round a non-negative 80-digit ``Decimal`` strictly UPWARD to binary64."""
    if val_dec <= 0:
        return 0.0
    if math.isfinite(upper_cap) and val_dec >= Decimal.from_float(upper_cap):
        return float(upper_cap)
    min_sub = math.ldexp(1.0, -1074)
    if val_dec <= Decimal.from_float(min_sub):
        return min(upper_cap, min_sub)
    v_f = float(val_dec)
    if not math.isfinite(v_f):
        return float(upper_cap)
    while v_f < upper_cap and math.isfinite(v_f) and Decimal.from_float(v_f) < val_dec:
        v_f = math.nextafter(v_f, float("inf"))
    return min(float(upper_cap), v_f)


def _empirical_bernstein_ucb_from_decimals(
    y_d: list[Decimal],
    *,
    log_delta_dec: Decimal,
    upper_bound: float = 1.0,
) -> tuple[float, Decimal]:
    """Exact 80-digit ``Decimal`` Empirical-Bernstein UCB directly from ``y_d`` (Pass 11B P0-2)."""
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        ub_d = Decimal.from_float(float(upper_bound))
        b_int = len(y_d)
        b_d = Decimal(b_int)
        bm1_d = Decimal(b_int - 1)
        mu_d = sum(y_d, dec_zero) / b_d
        var_d = sum(((yv - mu_d) * (yv - mu_d) for yv in y_d), dec_zero) / bm1_d
        log_term_d = Decimal(2).ln() - log_delta_dec
        rad_d = ((Decimal(2) * var_d * log_term_d) / b_d).sqrt() + (Decimal(7) * log_term_d) / (
            Decimal(3) * bm1_d
        )
        u_dec = min(dec_one, mu_d + rad_d) * ub_d
    return _decimal_ceil_f64(u_dec, upper_cap=float(upper_bound)), u_dec


def _empirical_bernstein_ucb_decimal(
    block_means: np.ndarray,
    *,
    log_delta_dec: Decimal,
    upper_bound: float = 1.0,
) -> float:
    """Exact 80-digit ``Decimal`` Maurer & Pontil (2009) Thm 4 UCB (Pass 10B P0-5)."""
    if log_delta_dec >= 0:
        raise ValueError(f"log_delta must be < 0, got {log_delta_dec}")
    if upper_bound <= 0.0 or not math.isfinite(upper_bound):
        raise ValueError(f"upper_bound must be positive and finite, got {upper_bound}")
    vals = _as_unmasked_f64(block_means, "block_means")
    if vals.ndim != 1 or vals.size < 2:
        raise ValueError(f"Empirical-Bernstein requires >= 2 blocks, got shape {vals.shape}")
    if not np.isfinite(vals).all():
        raise ValueError("block_means contains non-finite values")
    if np.any(vals < -1e-12) or np.any(vals > upper_bound + 1e-12):
        raise ValueError(f"block_means must lie in [0, {upper_bound}]")

    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        ub_d = Decimal.from_float(float(upper_bound))
        y_d = [
            min(dec_one, max(dec_zero, Decimal.from_float(float(v)) / ub_d)) for v in vals.tolist()
        ]
    u_f, _ = _empirical_bernstein_ucb_from_decimals(
        y_d, log_delta_dec=log_delta_dec, upper_bound=upper_bound
    )
    return u_f


def _empirical_bernstein_ucb_log_delta(
    block_means: np.ndarray,
    *,
    log_delta: float,
    upper_bound: float = 1.0,
    log_delta_dec: Decimal | None = None,
) -> float:
    """Maurer & Pontil (2009) Theorem 4 UCB evaluated directly from ``log_delta < 0``."""
    if not math.isfinite(log_delta) or log_delta >= 0.0:
        raise ValueError(f"log_delta must be finite and < 0, got {log_delta}")
    ld_dec = log_delta_dec if log_delta_dec is not None else Decimal.from_float(float(log_delta))
    return _empirical_bernstein_ucb_decimal(
        block_means, log_delta_dec=ld_dec, upper_bound=upper_bound
    )


def empirical_bernstein_ucb(
    block_means: np.ndarray,
    *,
    delta: float,
    upper_bound: float = 1.0,
) -> float:
    """Maurer & Pontil (2009) Theorem 4 finite-sample Empirical-Bernstein UCB on ``[0, B]``."""
    if not math.isfinite(delta) or not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be finite and in (0, 1), got {delta}")
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        ld_dec = Decimal.from_float(float(delta)).ln()
    return _empirical_bernstein_ucb_decimal(
        block_means, log_delta_dec=ld_dec, upper_bound=upper_bound
    )


def _empirical_bernstein_pvalue_from_decimals(y_d: list[Decimal], a_d: Decimal) -> Decimal:
    """Exact 80-digit ``Decimal`` Empirical-Bernstein p-value directly from ``y_d``."""
    b_int = len(y_d)
    if b_int < 2:
        return Decimal(1)
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        if a_d >= dec_one:
            return dec_zero
        if a_d <= dec_zero:
            return dec_one
        b_d = Decimal(b_int)
        bm1_d = Decimal(b_int - 1)
        mu_d = sum(y_d, dec_zero) / b_d
        gap_d = a_d - mu_d
        if gap_d <= dec_zero:
            return dec_one
        var_d = sum(((yv - mu_d) * (yv - mu_d) for yv in y_d), dec_zero) / bm1_d
        a_c = Decimal(7) / (Decimal(3) * bm1_d)
        c_c = ((Decimal(2) * var_d) / b_d).sqrt()
        disc = c_c * c_c + Decimal(4) * a_c * gap_d
        denom = c_c + disc.sqrt()
        if denom <= dec_zero:
            return dec_one
        u_star = (Decimal(2) * gap_d) / denom
        x_star = u_star * u_star
        p_d = Decimal(2) * (-x_star).exp()
        # 1e-50 upward guard keeps p_d > p_exact strictly, guaranteeing p <= delta => ucb <= alpha!
        p_d = p_d * (dec_one + Decimal("1e-50"))
        return dec_one if p_d >= dec_one else p_d


def _empirical_bernstein_pvalue_decimal(
    block_means: np.ndarray,
    *,
    alpha: float,
    upper_bound: float = 1.0,
) -> Decimal:
    """Exact 80-digit ``Decimal`` Empirical-Bernstein p-value (Pass 10B P0-5, conservative)."""
    if upper_bound <= 0.0 or not math.isfinite(upper_bound):
        raise ValueError(f"upper_bound must be positive and finite, got {upper_bound}")
    if not math.isfinite(alpha):
        return Decimal(1)
    vals = _as_unmasked_f64(block_means, "block_means")
    if vals.ndim != 1 or vals.size < 2:
        return Decimal(1)
    if not np.isfinite(vals).all():
        return Decimal(1)
    if np.any(vals < -1e-12) or np.any(vals > upper_bound + 1e-12):
        raise ValueError(f"block_means must lie in [0, {upper_bound}]")

    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        ub_d = Decimal.from_float(float(upper_bound))
        a_d = Decimal.from_float(float(alpha)) / ub_d
        y_d = [
            min(dec_one, max(dec_zero, Decimal.from_float(float(v)) / ub_d)) for v in vals.tolist()
        ]
    return _empirical_bernstein_pvalue_from_decimals(y_d, a_d)


def _empirical_bernstein_log_pvalue(
    block_means: np.ndarray,
    *,
    alpha: float,
    upper_bound: float = 1.0,
) -> float:
    """Exact log p-value inversion of Maurer & Pontil (2009) Theorem 4 (fail-closed -> ``0.0``)."""
    p_d = _empirical_bernstein_pvalue_decimal(block_means, alpha=alpha, upper_bound=upper_bound)
    if p_d <= 0:
        return float("-inf")
    if p_d >= 1:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        return min(0.0, float(p_d.ln()))


def empirical_bernstein_pvalue(
    block_means: np.ndarray,
    *,
    alpha: float,
    upper_bound: float = 1.0,
) -> float:
    """Exact closed-form p-value inversion of Maurer & Pontil (2009) Theorem 4.

    Satisfies the conservative bound ``p <= delta => empirical_bernstein_ucb(..., delta) <= alpha``.
    Fails closed by returning ``1.0`` (NEVER ``0.0``!) on any non-finite input or intermediate
    (``2B-P0-1``), evaluated in 80-digit ``Decimal`` rounded strictly upward (``Pass 10B P0-5``).
    """
    return _conservative_exp_pvalue_from_decimal(
        _empirical_bernstein_pvalue_decimal(block_means, alpha=alpha, upper_bound=upper_bound)
    )


def _hoeffding_ucb_from_decimals(
    y_d: list[Decimal],
    *,
    log_delta_dec: Decimal,
    upper_bound: float = 1.0,
) -> tuple[float, Decimal]:
    """Exact 80-digit ``Decimal`` Hoeffding UCB directly from ``y_d`` (Pass 11B P0-2)."""
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        ub_d = Decimal.from_float(float(upper_bound))
        b_d = Decimal(len(y_d))
        mu_d = sum(y_d, dec_zero) / b_d
        rad_d = ((-log_delta_dec) / (Decimal(2) * b_d)).sqrt()
        u_dec = min(dec_one, mu_d + rad_d) * ub_d
    return _decimal_ceil_f64(u_dec, upper_cap=float(upper_bound)), u_dec


def _hoeffding_ucb_decimal(
    block_means: np.ndarray,
    *,
    log_delta_dec: Decimal,
    upper_bound: float = 1.0,
) -> float:
    """Exact 80-digit ``Decimal`` one-sided Hoeffding UCB (Pass 10B P0-5)."""
    if log_delta_dec >= 0:
        raise ValueError(f"log_delta must be < 0, got {log_delta_dec}")
    if upper_bound <= 0.0 or not math.isfinite(upper_bound):
        raise ValueError(f"upper_bound must be positive and finite, got {upper_bound}")
    vals = _as_unmasked_f64(block_means, "block_means")
    if vals.ndim != 1 or vals.size < 1:
        raise ValueError("block_means must be a non-empty 1-D array")
    if not np.isfinite(vals).all():
        raise ValueError("block_means contains non-finite values")
    if np.any(vals < -1e-12) or np.any(vals > upper_bound + 1e-12):
        raise ValueError(f"block_means must lie in [0, {upper_bound}]")

    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        ub_d = Decimal.from_float(float(upper_bound))
        y_d = [
            min(dec_one, max(dec_zero, Decimal.from_float(float(v)) / ub_d)) for v in vals.tolist()
        ]
    u_f, _ = _hoeffding_ucb_from_decimals(y_d, log_delta_dec=log_delta_dec, upper_bound=upper_bound)
    return u_f


def _hoeffding_ucb_log_delta(
    block_means: np.ndarray,
    *,
    log_delta: float,
    upper_bound: float = 1.0,
    log_delta_dec: Decimal | None = None,
) -> float:
    """One-sided Hoeffding UCB evaluated directly from ``log_delta < 0`` (subnormal-safe)."""
    if not math.isfinite(log_delta) or log_delta >= 0.0:
        raise ValueError(f"log_delta must be finite and < 0, got {log_delta}")
    ld_dec = log_delta_dec if log_delta_dec is not None else Decimal.from_float(float(log_delta))
    return _hoeffding_ucb_decimal(block_means, log_delta_dec=ld_dec, upper_bound=upper_bound)


def hoeffding_ucb(
    block_means: np.ndarray,
    *,
    delta: float,
    upper_bound: float = 1.0,
) -> float:
    """One-sided Hoeffding finite-sample upper confidence bound on ``[0, upper_bound]``."""
    if not math.isfinite(delta) or not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be finite and in (0, 1), got {delta}")
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        ld_dec = Decimal.from_float(float(delta)).ln()
    return _hoeffding_ucb_decimal(block_means, log_delta_dec=ld_dec, upper_bound=upper_bound)


def _hoeffding_pvalue_from_decimals(y_d: list[Decimal], a_d: Decimal) -> Decimal:
    """Exact 80-digit ``Decimal`` Hoeffding p-value directly from ``y_d`` (Pass 11B P0-2)."""
    b_int = len(y_d)
    if b_int < 1:
        return Decimal(1)
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        if a_d >= dec_one:
            return dec_zero
        if a_d <= dec_zero:
            return dec_one
        b_d = Decimal(b_int)
        mu_d = sum(y_d, dec_zero) / b_d
        gap_d = a_d - mu_d
        if gap_d <= dec_zero:
            return dec_one
        p_d = (Decimal(-2) * b_d * gap_d * gap_d).exp()
        p_d = p_d * (dec_one + Decimal("1e-50"))
        return dec_one if p_d >= dec_one else p_d


def _hoeffding_pvalue_decimal(
    block_means: np.ndarray,
    *,
    alpha: float,
    upper_bound: float = 1.0,
) -> Decimal:
    """Exact 80-digit ``Decimal`` one-sided Hoeffding p-value (Pass 10B P0-5, conservative)."""
    if upper_bound <= 0.0 or not math.isfinite(upper_bound):
        raise ValueError(f"upper_bound must be positive and finite, got {upper_bound}")
    if not math.isfinite(alpha):
        return Decimal(1)
    vals = _as_unmasked_f64(block_means, "block_means")
    if vals.ndim != 1 or vals.size < 1:
        return Decimal(1)
    if not np.isfinite(vals).all():
        return Decimal(1)
    if np.any(vals < -1e-12) or np.any(vals > upper_bound + 1e-12):
        raise ValueError(f"block_means must lie in [0, {upper_bound}]")

    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        ub_d = Decimal.from_float(float(upper_bound))
        a_d = Decimal.from_float(float(alpha)) / ub_d
        y_d = [
            min(dec_one, max(dec_zero, Decimal.from_float(float(v)) / ub_d)) for v in vals.tolist()
        ]
    return _hoeffding_pvalue_from_decimals(y_d, a_d)


def _hoeffding_log_pvalue(
    block_means: np.ndarray,
    *,
    alpha: float,
    upper_bound: float = 1.0,
) -> float:
    """Exact one-sided Hoeffding log p-value for ``H_0: E[Y] > alpha`` (fail-closed -> ``0.0``)."""
    p_d = _hoeffding_pvalue_decimal(block_means, alpha=alpha, upper_bound=upper_bound)
    if p_d <= 0:
        return float("-inf")
    if p_d >= 1:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        return min(0.0, float(p_d.ln()))


def hoeffding_pvalue(
    block_means: np.ndarray,
    *,
    alpha: float,
    upper_bound: float = 1.0,
) -> float:
    """Exact one-sided Hoeffding p-value for ``H_0: E[Y] > alpha`` (fail-closed on NaN)."""
    return _conservative_exp_pvalue_from_decimal(
        _hoeffding_pvalue_decimal(block_means, alpha=alpha, upper_bound=upper_bound)
    )


def clopper_pearson_ucb(n_errors: int, n_total: int, *, delta: float) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound for Binomial error rate."""
    if n_total < 1 or n_errors < 0 or n_errors > n_total:
        raise ValueError(f"Invalid counts: n_errors={n_errors}, n_total={n_total}")
    if not math.isfinite(delta) or not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be finite and in (0, 1), got {delta}")
    if n_errors == n_total:
        return 1.0
    # Pass 9B P1 #23 & 10B P0-7: Exact log-space k==0 AND verified logsf <= log(delta) for k>=1!
    log_d = math.log(float(delta))
    if n_errors == 0:
        u0 = float(-math.expm1(log_d / float(n_total)))
        while u0 < 1.0 and float(n_total) * math.log1p(-u0) > log_d:
            u0 = math.nextafter(u0, 1.0)
        return min(1.0, u0)
    a_p = float(n_errors + 1)
    b_p = float(n_total - n_errors)
    if float(delta) >= 1e-300:
        cand = float(stats.beta.isf(float(delta), a_p, b_p))
        if math.isfinite(cand) and 0.0 < cand < 1.0:
            lsf = float(stats.beta.logsf(cand, a_p, b_p))
            if math.isfinite(lsf):
                steps = 0
                while cand < 1.0 and lsf > log_d and steps < 4:
                    cand = math.nextafter(cand, 1.0)
                    lsf = float(stats.beta.logsf(cand, a_p, b_p))
                    steps += 1
                if lsf <= log_d:
                    prev = math.nextafter(cand, 0.0)
                    if prev <= 0.0 or float(stats.beta.logsf(prev, a_p, b_p)) > log_d:
                        return min(1.0, cand)
    # Pass 10B P0-7: Monotone bisection directly on beta.logsf(mid, a, b) <= log(delta) for all
    # subnormal / tiny delta (eliminates 1.02e12x beta.isf anti-conservatism & non-monotonicity).
    lo = 0.0
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        lsf_m = float(stats.beta.logsf(mid, a_p, b_p))
        if (not math.isnan(lsf_m)) and lsf_m <= log_d:
            hi = mid
        else:
            lo = mid
    return min(1.0, hi)


def _coverage_pvalue_from_counts(
    sel_counts: list[int],
    row_counts: list[int],
    norm_max_rows: int,
    c_min: float,
    method: str,
) -> Decimal:
    """Exact 80-digit ``Decimal`` coverage p-value directly from integer counts (Pass 11B P0-2).

    Eliminates binary64 ``float(n_sel_b) * (1.0 / norm_max_rows)`` upward rounding on non-power-of-2
    denominators such as ``norm_max_rows = 5``!
    """
    b = len(sel_counts)
    if b < (2 if method == "empirical_bernstein" else 1):
        return Decimal(1)
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        c_d = Decimal.from_float(float(c_min))
        neg_c_d = -c_d
        den_d = Decimal(int(norm_max_rows))
        surplus_d = [
            min(dec_one, max(neg_c_d, (Decimal(s_c) - c_d * Decimal(r_c)) / den_d))
            for s_c, r_c in zip(sel_counts, row_counts, strict=True)
        ]
        b_d = Decimal(b)
        gap_d = sum(surplus_d, dec_zero) / b_d
        if gap_d <= dec_zero:
            return dec_one
        if method == "hoeffding":
            p_d = (Decimal(-2) * b_d * gap_d * gap_d).exp()
            p_d = p_d * (dec_one + Decimal("1e-50"))
            return dec_one if p_d >= dec_one else p_d
        if method == "empirical_bernstein":
            bm1_d = Decimal(b - 1)
            var_d = sum(((sv - gap_d) * (sv - gap_d) for sv in surplus_d), dec_zero) / bm1_d
            a_c = Decimal(7) / (Decimal(3) * bm1_d)
            c_c = ((Decimal(2) * var_d) / b_d).sqrt()
            disc = c_c * c_c + Decimal(4) * a_c * gap_d
            denom = c_c + disc.sqrt()
            if denom <= dec_zero:
                return dec_one
            u_star = (Decimal(2) * gap_d) / denom
            x_star = u_star * u_star
            p_d = Decimal(2) * (-x_star).exp()
            p_d = p_d * (dec_one + Decimal("1e-50"))
            return dec_one if p_d >= dec_one else p_d
    raise ValueError(f"Unsupported bound method: {method!r}")


def _coverage_lower_bound_pvalue_decimal(
    b_sel_mass: np.ndarray,
    b_row_mass: np.ndarray,
    c_min: float,
    method: str,
) -> Decimal:
    """Exact 80-digit ``Decimal`` p-value for ``H0_cov: E[b_sel_mass - c_min*b_row_mass] <= 0``.

    Pass 10B P0-6: Evaluates ``surplus_i = b_sel_mass_i - c_min * b_row_mass_i`` strictly in
    80-digit ``Decimal`` so ``1.0 - 2^-54`` NEVER absorbs to ``1.0`` on full-selection blocks!
    """
    b = int(b_sel_mass.size)
    if b < (2 if method == "empirical_bernstein" else 1):
        return Decimal(1)
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        c_d = Decimal.from_float(float(c_min))
        neg_c_d = -c_d
        surplus_d = [
            min(
                dec_one,
                max(neg_c_d, Decimal.from_float(float(s_v)) - c_d * Decimal.from_float(float(r_v))),
            )
            for s_v, r_v in zip(b_sel_mass.tolist(), b_row_mass.tolist(), strict=True)
        ]
        b_d = Decimal(b)
        gap_d = sum(surplus_d, dec_zero) / b_d
        if gap_d <= dec_zero:
            return dec_one
        if method == "hoeffding":
            p_d = (Decimal(-2) * b_d * gap_d * gap_d).exp()
            p_d = p_d * (dec_one + Decimal("1e-50"))
            return dec_one if p_d >= dec_one else p_d
        if method == "empirical_bernstein":
            bm1_d = Decimal(b - 1)
            var_d = sum(((sv - gap_d) * (sv - gap_d) for sv in surplus_d), dec_zero) / bm1_d
            a_c = Decimal(7) / (Decimal(3) * bm1_d)
            c_c = ((Decimal(2) * var_d) / b_d).sqrt()
            disc = c_c * c_c + Decimal(4) * a_c * gap_d
            denom = c_c + disc.sqrt()
            if denom <= dec_zero:
                return dec_one
            u_star = (Decimal(2) * gap_d) / denom
            x_star = u_star * u_star
            p_d = Decimal(2) * (-x_star).exp()
            p_d = p_d * (dec_one + Decimal("1e-50"))
            return dec_one if p_d >= dec_one else p_d
    raise ValueError(f"Unsupported bound method: {method!r}")


def _coverage_lower_bound_log_pvalue(
    b_sel_mass: np.ndarray,
    b_row_mass: np.ndarray,
    c_min: float,
    method: str,
) -> float:
    """Exact log p-value wrapper over 80-digit ``_coverage_lower_bound_pvalue_decimal``."""
    p_d = _coverage_lower_bound_pvalue_decimal(b_sel_mass, b_row_mass, c_min, method)
    if p_d <= 0:
        return float("-inf")
    if p_d >= 1:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        return min(0.0, float(p_d.ln()))


def clopper_pearson_pvalue(n_errors: int, n_total: int, *, alpha: float) -> float:
    """Exact Binomial p-value ``P_{Bin(n, alpha)}(K <= k)`` for ``H_0: p > alpha``."""
    if n_total < 1 or n_errors < 0 or n_errors > n_total:
        raise ValueError(f"Invalid counts: n_errors={n_errors}, n_total={n_total}")
    if alpha <= 0.0:
        return 1.0
    if alpha >= 1.0:
        return 0.0
    return float(stats.binom.cdf(n_errors, n_total, alpha))


def _compute_ucb_log_delta(
    block_means: np.ndarray,
    log_delta: float,
    method: str,
    upper_bound: float,
    *,
    log_delta_dec: Decimal | None = None,
) -> float:
    if method == "empirical_bernstein":
        return _empirical_bernstein_ucb_log_delta(
            block_means,
            log_delta=log_delta,
            upper_bound=upper_bound,
            log_delta_dec=log_delta_dec,
        )
    if method == "hoeffding":
        return _hoeffding_ucb_log_delta(
            block_means,
            log_delta=log_delta,
            upper_bound=upper_bound,
            log_delta_dec=log_delta_dec,
        )
    raise ValueError(f"Unsupported bound method: {method!r}")


def _compute_pvalue_from_decimals(y_d: list[Decimal], a_d: Decimal, method: str) -> Decimal:
    if method == "empirical_bernstein":
        return _empirical_bernstein_pvalue_from_decimals(y_d, a_d)
    if method == "hoeffding":
        return _hoeffding_pvalue_from_decimals(y_d, a_d)
    raise ValueError(f"Unsupported bound method: {method!r}")


def _compute_ucb_from_decimals(
    y_d: list[Decimal], log_delta_dec: Decimal, method: str, upper_bound: float
) -> tuple[float, Decimal]:
    if method == "empirical_bernstein":
        return _empirical_bernstein_ucb_from_decimals(
            y_d, log_delta_dec=log_delta_dec, upper_bound=upper_bound
        )
    if method == "hoeffding":
        return _hoeffding_ucb_from_decimals(
            y_d, log_delta_dec=log_delta_dec, upper_bound=upper_bound
        )
    raise ValueError(f"Unsupported bound method: {method!r}")


def _compute_pvalue_decimal(
    block_means: np.ndarray, alpha: float, method: str, upper_bound: float
) -> Decimal:
    if method == "empirical_bernstein":
        return _empirical_bernstein_pvalue_decimal(
            block_means, alpha=alpha, upper_bound=upper_bound
        )
    if method == "hoeffding":
        return _hoeffding_pvalue_decimal(block_means, alpha=alpha, upper_bound=upper_bound)
    raise ValueError(f"Unsupported bound method: {method!r}")


def _compute_ucb(block_means: np.ndarray, delta: float, method: str, upper_bound: float) -> float:
    if method == "empirical_bernstein":
        return empirical_bernstein_ucb(block_means, delta=delta, upper_bound=upper_bound)
    if method == "hoeffding":
        return hoeffding_ucb(block_means, delta=delta, upper_bound=upper_bound)
    raise ValueError(f"Unsupported bound method: {method!r}")


def _compute_log_pvalue(
    block_means: np.ndarray, alpha: float, method: str, upper_bound: float
) -> float:
    if method == "empirical_bernstein":
        return _empirical_bernstein_log_pvalue(block_means, alpha=alpha, upper_bound=upper_bound)
    if method == "hoeffding":
        return _hoeffding_log_pvalue(block_means, alpha=alpha, upper_bound=upper_bound)
    raise ValueError(f"Unsupported bound method: {method!r}")


def _compute_pvalue(
    block_means: np.ndarray, alpha: float, method: str, upper_bound: float
) -> float:
    if method == "empirical_bernstein":
        return empirical_bernstein_pvalue(block_means, alpha=alpha, upper_bound=upper_bound)
    if method == "hoeffding":
        return hoeffding_pvalue(block_means, alpha=alpha, upper_bound=upper_bound)
    raise ValueError(f"Unsupported bound method: {method!r}")


# ---------------------------------------------------------------------------
# Result Dataclasses
# ---------------------------------------------------------------------------


EMPIRICAL_DEPENDENCE_SCREEN_NOTE: str = "EMPIRICAL_SCREEN_ONLY_CANNOT_PROVE_IID_FROM_SINGLE_PATH"


@dataclass(frozen=True)
class RCPSResult:
    """Result of Risk-Controlling Prediction Sets (Bates et al. 2021 / §17.5.5)."""

    threshold: float
    feasible: bool
    achieved_ucb: float
    empirical_risk: float
    empirical_coverage: float
    alpha: float
    delta: float
    n_blocks: int
    block_size: int
    embargo_gap: int
    bound_method: str
    max_horizon_sessions: int = 1
    multiplicity_method: str = "bonferroni"
    delta_effective: float = 0.05
    grid_size: int = 1
    dependence_assumption: str = DependenceAssumption.M_DEPENDENT_EMBARGOED_BLOCKS.value
    block_lag1_autocorr: float = 0.0
    certification_valid: bool = True
    dependence_check_passed: bool = True
    dependence_check_failures: tuple[str, ...] = ()
    independence_assumption_attested: bool = False
    independence_assumption_attestation: str = ""
    empirical_dependence_screen_note: str = EMPIRICAL_DEPENDENCE_SCREEN_NOTE
    log_delta_effective: float = 0.0
    delta_effective_exact: Decimal = Decimal(0)
    delta_effective_underflowed: bool = False


@dataclass(frozen=True)
class LTTResult:
    """Result of Learn-Then-Test (Angelopoulos et al. 2021) with FWER control."""

    threshold: float
    feasible: bool
    valid_thresholds: np.ndarray
    raw_p_values: np.ndarray
    adjusted_p_values: np.ndarray
    empirical_risks: np.ndarray
    empirical_coverages: np.ndarray
    selected_empirical_risk: float
    selected_empirical_coverage: float
    selected_ucb_at_fwer: float
    alpha: float
    delta: float
    fwer_method: str
    risk_mode: str
    n_blocks: int
    block_size: int
    embargo_gap: int
    max_horizon_sessions: int = 1
    min_coverage_lcb: float = 0.0
    max_block_rows: int | None = None
    min_block_selections: int = 1
    n_underpopulated_blocks: int = 0
    grid_size: int = 1
    dependence_assumption: str = DependenceAssumption.M_DEPENDENT_EMBARGOED_BLOCKS.value
    block_lag1_autocorr: float = 0.0
    certification_valid: bool = True
    dependence_check_passed: bool = True
    dependence_check_failures: tuple[str, ...] = ()
    independence_assumption_attested: bool = False
    independence_assumption_attestation: str = ""
    empirical_dependence_screen_note: str = EMPIRICAL_DEPENDENCE_SCREEN_NOTE


@dataclass(frozen=True)
class SelectiveRegimeMetrics:
    """Abstention-aware selective classification / trading evaluation metrics (§11.1)."""

    threshold: float
    coverage: float
    selective_precision: float
    selective_risk: float
    unconditional_accuracy: float
    precision_gain: float
    n_selected: int
    n_total: int
    payoff_ratio: float
    expected_value_selected: float


# ---------------------------------------------------------------------------
# 1. RCPS (Risk-Controlling Prediction Sets — Monotone Risk)
# ---------------------------------------------------------------------------


def _validate_attestation(attestation: str | None) -> str:
    """Strictly validate ``independence_assumption_attestation`` (P1-8: reject bool / non-str)."""
    if attestation is None:
        return ""
    if not isinstance(attestation, str):
        raise TypeError(
            "independence_assumption_attestation must be a str or None, "
            f"got {type(attestation).__name__}"
        )
    return attestation.strip()


def _checked_ts_int(val: object, name: str) -> int:
    """Validate signed int64 timestamp rejecting bool, float, unsigned, timedelta64, datetime64.

    Float timestamps (even integral ``11.0``) are rejected because IEEE-754 binary64 silently
    rounds ns-scale integers ``> 2^53`` (e.g., ``float(2**53 + 3) == 2**53 + 4``).
    Unsigned integers (``np.uint64``) and values outside signed ``int64`` bounds are rejected
    so watermarks can never jump past ``INT64_MAX`` (Pass 8B #2).
    """
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64, np.unsignedinteger)):
        raise TypeError(f"{name} cannot be {type(val).__name__}, got {val!r}")
    if isinstance(val, (int, np.signedinteger)):
        iv = int(val)
        if iv < -(1 << 63) or iv >= (1 << 63):
            raise OverflowError(f"{name} value {iv} exceeds signed int64 bounds")
        return iv
    raise TypeError(
        f"{name} must be an integer (signed int/np.signedinteger), got {type(val).__name__}"
    )


def _sample_exact_bernoulli(rng: np.random.Generator, p: float) -> bool:
    """Exact Bernoulli(p) draw for every binary64 ``p in [0, 1]`` via dyadic 53-bit refinement.

    Draws ``u = rng.random()`` (exact multiple of ``2^-53``) so the fast path matches standard
    53-bit sampling on every non-boundary draw while refining the ``[u, u + 2^-53)`` boundary
    interval via exact exponent shifts ``ldexp(p - u, 53)`` down to ``2^-1074`` (Pass 8B #16).
    """
    if p <= 0.0:
        return False
    if p >= 1.0:
        return True
    eps53 = math.ldexp(1.0, -53)
    rem = float(p)
    while True:
        u = float(rng.random())
        if u + eps53 <= rem:
            return True
        if u >= rem:
            return False
        # Exact residual by Sterbenz's Lemma (or u == 0.0): rescale [u, u + 2^-53) to [0, 1).
        rem = math.ldexp(rem - u, 53)
        if rem <= 0.0:
            return False
        if rem >= 1.0:
            return True


class RCPSCalibrator:
    """Embargoed-block Risk-Controlling Prediction Sets (§17.5.5 L1220 / Bates et al. 2021).

    Requires a **monotone non-increasing** loss function in threshold ``lambda`` (such as
    marginal selective error ``1[score >= lambda and error]``) and enforces a horizon-sized
    embargo counted strictly in **sessions** (``embargo_gap >= max_horizon_sessions >= 1``).
    Defaults to grid-wide Bonferroni multiplicity control ``delta' = delta / |Lambda|`` per
    §17.5.5 L1220 (with explicit opt-in ``multiplicity_method="fixed_sequence"`` for
    preregistered Bates et al. step-down).
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        delta: float = 0.05,
        block_size: int = 10,
        embargo_gap: int = 5,
        max_horizon_sessions: int = 1,
        bound_method: str = "empirical_bernstein",
        multiplicity_method: str = "bonferroni",
        upper_bound: float = 1.0,
        allow_unembargoed_ablation: bool = False,
        dependence_assumption: DependenceAssumption | str = (
            DependenceAssumption.M_DEPENDENT_EMBARGOED_BLOCKS
        ),
        max_block_lag1_autocorr: float = 0.25,
        allow_zero_variance_errors: bool = False,
        independence_assumption_attestation: str | None = None,
    ) -> None:
        if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
            raise ValueError("alpha and delta must lie in (0, 1)")
        if bound_method not in ("empirical_bernstein", "hoeffding"):
            raise ValueError(f"Invalid bound_method: {bound_method!r}")
        if multiplicity_method not in ("bonferroni", "fixed_sequence"):
            raise ValueError(f"Invalid multiplicity_method: {multiplicity_method!r}")
        if int(max_horizon_sessions) < 1:
            raise ValueError(f"max_horizon_sessions must be >= 1, got {max_horizon_sessions}")
        if upper_bound <= 0.0 or not math.isfinite(upper_bound):
            raise ValueError(f"upper_bound must be positive and finite, got {upper_bound}")
        if not (0.0 < max_block_lag1_autocorr < 1.0):
            raise ValueError(
                f"max_block_lag1_autocorr must lie in (0, 1), got {max_block_lag1_autocorr}"
            )
        dep_enum = _validate_dependence_assumption(dependence_assumption)
        if not allow_unembargoed_ablation:
            if int(embargo_gap) < 1 or int(embargo_gap) < int(max_horizon_sessions):
                raise ValueError(
                    f"Certification RCPS requires embargo_gap ({embargo_gap}) >= "
                    f"max_horizon_sessions ({max_horizon_sessions}) >= 1; pass "
                    "allow_unembargoed_ablation=True only for non-certified ablations."
                )

        self.alpha = float(alpha)
        self.delta = float(delta)
        self.block_size = int(block_size)
        self.embargo_gap = int(embargo_gap)
        self.max_horizon_sessions = int(max_horizon_sessions)
        self.bound_method = bound_method
        self.multiplicity_method = multiplicity_method
        self.upper_bound = float(upper_bound)
        self.allow_unembargoed_ablation = bool(allow_unembargoed_ablation)
        self.dependence_assumption: DependenceAssumption = dep_enum
        self.max_block_lag1_autocorr = float(max_block_lag1_autocorr)
        self.allow_zero_variance_errors = bool(allow_zero_variance_errors)
        att_str = _validate_attestation(independence_assumption_attestation)
        self.independence_assumption_attestation: str = att_str
        # P1-8: Certification requires BOTH no ablation overrides (incl. zero-var override!)
        # AND an explicit caller independence_assumption_attestation!
        self.certification_valid: bool = (
            (not self.allow_unembargoed_ablation)
            and (not self.allow_zero_variance_errors)
            and (self.embargo_gap >= self.max_horizon_sessions)
            and (self.embargo_gap >= 1)
            and bool(self.independence_assumption_attestation)
        )

    def calibrate(
        self,
        scores: np.ndarray,
        errors: np.ndarray,
        candidate_thresholds: Sequence[float] | np.ndarray,
        *,
        session_ids: np.ndarray | None = None,
        effective_horizon_sessions: int | None = None,
        independence_assumption_attestation: str | None = None,
    ) -> RCPSResult:
        """Calibrate ``lambda_hat`` for monotone marginal loss ``1[score >= lam] * error``."""
        sc = _as_unmasked_f64(scores, "scores")
        err = _as_unmasked_f64(errors, "errors")
        if sc.ndim != 1 or sc.shape != err.shape or sc.size == 0:
            raise ValueError("scores and errors must be non-empty 1-D arrays of equal length")
        if not np.isfinite(sc).all():
            raise ValueError("scores contains non-finite values")
        if not np.isfinite(err).all():
            raise ValueError("errors contains non-finite values")
        if np.any(err < 0.0) or np.any(err > self.upper_bound):
            raise ValueError(f"errors must lie in [0, {self.upper_bound}]")

        grid = np.sort(_as_unmasked_f64(candidate_thresholds, "candidate_thresholds"))
        if grid.ndim != 1 or grid.size < 1:
            raise ValueError("candidate_thresholds must be non-empty 1-D")
        if not np.isfinite(grid).all():
            raise ValueError("candidate_thresholds contains non-finite values")

        # P1-8: Certification mode strictly requires session_ids & effective_horizon_sessions!
        if not self.allow_unembargoed_ablation:
            if session_ids is None:
                raise ValueError(
                    "Certification RCPS calibrate() requires explicit session_ids so block_size "
                    "and embargo_gap are enforced in sessions (pass "
                    "allow_unembargoed_ablation=True only for non-certified row ablations)."
                )
            if effective_horizon_sessions is None:
                raise ValueError(
                    "Certification RCPS calibrate() requires explicit effective_horizon_sessions "
                    "so embargo_gap >= effective_horizon_sessions is verified."
                )

        if effective_horizon_sessions is not None:
            eff_h = int(effective_horizon_sessions)
            if eff_h < 1:
                raise ValueError(f"effective_horizon_sessions must be >= 1, got {eff_h}")
            if not self.allow_unembargoed_ablation and self.embargo_gap < eff_h:
                raise ValueError(
                    f"embargo_gap ({self.embargo_gap}) < effective_horizon_sessions ({eff_h}): "
                    "horizon overlap invalidates block-independence concentration bound!"
                )
            if (
                self.dependence_assumption == DependenceAssumption.EXCHANGEABLE_SESSIONS
                and eff_h > 1
            ):
                raise ValueError(
                    "dependence_assumption='exchangeable_sessions' requires "
                    f"effective_horizon_sessions == 1, got {eff_h}"
                )
        eff_horizon = (
            max(self.max_horizon_sessions, int(effective_horizon_sessions))
            if effective_horizon_sessions is not None
            else self.max_horizon_sessions
        )

        if session_ids is None:
            sess_arr = np.arange(sc.size, dtype=np.int64)
        else:
            sess_arr = _as_checked_signed_int64_1d(session_ids, "session_ids")
            if sess_arr.shape != (sc.size,):
                raise ValueError(f"session_ids shape {sess_arr.shape} != ({sc.size},)")

        block_indices = embargoed_session_block_indices(
            sess_arr,
            block_size=self.block_size,
            embargo_gap=self.embargo_gap,
            allow_zero_embargo_ablation=self.allow_unembargoed_ablation,
        )
        n_blocks = len(block_indices)
        if n_blocks < (2 if self.bound_method == "empirical_bernstein" else 1):
            raise ValueError(f"Insufficient embargoed blocks ({n_blocks}) for {self.bound_method}")

        total_retained_rows = sum(int(b_idx.size) for b_idx in block_indices)
        b_raw_err = np.array(
            [float(neumaier_sum_fp64(err[b_idx])) / float(b_idx.size) for b_idx in block_indices],
            dtype=np.float64,
        )

        m = int(grid.size)
        delta_eff = (
            self.delta / float(m) if self.multiplicity_method == "bonferroni" else self.delta
        )
        with localcontext() as ctx:
            ctx.prec = _PVAL_DEC_PREC
            ctx.Emax = _PVAL_DEC_EMAX
            ctx.Emin = _PVAL_DEC_EMIN
            delta_eff_exact = (
                Decimal.from_float(float(self.delta)) / Decimal(m)
                if self.multiplicity_method == "bonferroni"
                else Decimal.from_float(float(self.delta))
            )
            log_delta_eff_dec = delta_eff_exact.ln()
        log_delta_eff = math.log(self.delta) - (
            math.log(float(m)) if self.multiplicity_method == "bonferroni" else 0.0
        )

        best_lam = float("inf")
        best_ucb = float(self.upper_bound)
        best_risk = float(self.upper_bound)
        best_cov = 0.0
        best_b_means: np.ndarray | None = None
        last_b_means: np.ndarray | None = None
        feasible = False

        # Step from most conservative (largest lambda) down to smallest.
        # Pass 11B P0-2: Accumulate per-block error sums directly in 80-digit Decimal (ZERO
        # binary64 block-mean pre-rounding on non-power-of-2 denominators like m_rows=3!).
        alpha_dec = Decimal.from_float(float(self.alpha))
        ub_dec = Decimal.from_float(float(self.upper_bound))
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        for lam in grid[::-1]:
            sel = sc >= lam
            marg_loss = np.where(sel, err, 0.0)
            b_means = np.empty(n_blocks, dtype=np.float64)
            y_d_blk: list[Decimal] = []
            with localcontext() as ctx:
                ctx.prec = _PVAL_DEC_PREC
                ctx.Emax = _PVAL_DEC_EMAX
                ctx.Emin = _PVAL_DEC_EMIN
                for b_i, b_idx in enumerate(block_indices):
                    vals_b = marg_loss[b_idx].tolist()
                    n_r_b = int(b_idx.size)
                    err_sum_d = sum((Decimal.from_float(float(v)) for v in vals_b), dec_zero)
                    mean_d = err_sum_d / Decimal(n_r_b)
                    b_means[b_i] = float(mean_d)
                    y_d_blk.append(min(dec_one, max(dec_zero, mean_d / ub_dec)))
            last_b_means = b_means
            ucb, ucb_dec = _compute_ucb_from_decimals(
                y_d_blk,
                log_delta_eff_dec,
                self.bound_method,
                self.upper_bound,
            )
            if ucb_dec <= alpha_dec:
                feasible = True
                best_lam = float(lam)
                best_ucb = ucb
                best_risk = float(neumaier_sum_fp64(b_means)) / float(n_blocks)
                # 3B-P0-1: Compute reported coverage strictly on retained embargoed-block rows!
                ret_sel = sum(int(np.sum(sel[b_idx])) for b_idx in block_indices)
                best_cov = float(ret_sel) / float(total_retained_rows)
                best_b_means = b_means
            elif self.multiplicity_method == "fixed_sequence":
                # Fixed-sequence testing MUST stop at the first failure!
                break

        eff_att = (
            _validate_attestation(independence_assumption_attestation)
            if independence_assumption_attestation is not None
            else self.independence_assumption_attestation
        )
        attested = bool(eff_att)
        screen_b = (
            best_b_means
            if best_b_means is not None
            else (last_b_means if last_b_means is not None else b_raw_err)
        )
        dep_ok, dep_failures, eff_lag1 = _audit_block_dependence(
            screen_b,
            b_raw_err,
            max_block_lag1_autocorr=self.max_block_lag1_autocorr,
            allow_zero_variance_errors=self.allow_zero_variance_errors,
        )
        cert_valid = (
            (not self.allow_unembargoed_ablation)
            and (not self.allow_zero_variance_errors)
            and (self.embargo_gap >= eff_horizon)
            and (self.embargo_gap >= 1)
            and (session_ids is not None)
            and attested
            and dep_ok
        )
        if not dep_ok:
            feasible = False
            best_lam = float("inf")
            best_ucb = float(self.upper_bound)
            best_risk = float(self.upper_bound)
            best_cov = 0.0
            cert_valid = False

        return RCPSResult(
            threshold=best_lam,
            feasible=feasible,
            achieved_ucb=best_ucb,
            empirical_risk=best_risk,
            empirical_coverage=best_cov,
            alpha=self.alpha,
            delta=self.delta,
            n_blocks=n_blocks,
            block_size=self.block_size,
            embargo_gap=self.embargo_gap,
            bound_method=self.bound_method,
            max_horizon_sessions=eff_horizon,
            multiplicity_method=self.multiplicity_method,
            delta_effective=delta_eff,
            grid_size=m,
            dependence_assumption=self.dependence_assumption.value,
            block_lag1_autocorr=eff_lag1,
            certification_valid=cert_valid,
            dependence_check_passed=dep_ok,
            dependence_check_failures=dep_failures,
            independence_assumption_attested=attested,
            independence_assumption_attestation=eff_att,
            empirical_dependence_screen_note=EMPIRICAL_DEPENDENCE_SCREEN_NOTE,
            log_delta_effective=log_delta_eff,
            delta_effective_exact=delta_eff_exact,
            delta_effective_underflowed=(delta_eff == 0.0),
        )


# ---------------------------------------------------------------------------
# 2. LTT (Learn Then Test with FWER Control — Arbitrary / Non-Monotone Risks)
# ---------------------------------------------------------------------------


def _holm_bonferroni_adjust(raw_p: np.ndarray) -> np.ndarray:
    """Exact Holm-Bonferroni FWER-controlling step-down adjusted p-values."""
    p = _as_unmasked_f64(raw_p, "raw_p")
    m = p.size
    if m == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for k in range(m):
        val = float(m - k) * float(p_sorted[k])
        running_max = max(running_max, val)
        adj_sorted[k] = min(1.0, running_max)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def _apply_fwer(
    raw_p: np.ndarray,
    grid: np.ndarray,
    *,
    fwer_method: str,
    delta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply grid-wide FWER control (``holm``, ``bonferroni``, or ``fixed_sequence``)."""
    m = int(raw_p.size)
    if fwer_method == "holm":
        adj_p = _holm_bonferroni_adjust(raw_p)
        return adj_p, adj_p <= delta
    if fwer_method == "bonferroni":
        adj_p = np.minimum(1.0, raw_p * float(m))
        return adj_p, adj_p <= delta
    # Fixed-sequence in descending threshold order (most conservative first).
    desc_order = np.argsort(-grid, kind="mergesort")
    adj_p = np.ones(m, dtype=np.float64)
    rejected = np.zeros(m, dtype=np.bool_)
    running = 0.0
    for idx_k in desc_order:
        running = max(running, float(raw_p[idx_k]))
        adj_p[idx_k] = min(1.0, running)
        if running <= delta:
            rejected[idx_k] = True
        else:
            break
    return adj_p, rejected


def _apply_fwer_decimal(
    raw_dec: list[Decimal],
    grid: np.ndarray,
    *,
    fwer_method: str,
    delta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply grid-wide FWER control directly on 80-digit ``Decimal`` p-values (Pass 10B P0-5)."""
    m = len(raw_dec)
    if m == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.bool_)

    delta_dec = Decimal.from_float(float(delta))
    dec_one = Decimal(1)

    with localcontext() as ctx:
        ctx.prec = _PVAL_DEC_PREC
        ctx.Emax = _PVAL_DEC_EMAX
        ctx.Emin = _PVAL_DEC_EMIN
        if fwer_method == "holm":
            order = sorted(range(m), key=lambda idx: (raw_dec[idx], idx))
            adj_dec: list[Decimal] = [dec_one] * m
            running_max = Decimal(0)
            for k, orig_idx in enumerate(order):
                val = Decimal(m - k) * raw_dec[orig_idx]
                if val > running_max:
                    running_max = val
                adj_dec[orig_idx] = dec_one if running_max > dec_one else running_max
            rejected = np.array([d_v <= delta_dec for d_v in adj_dec], dtype=np.bool_)
        elif fwer_method == "bonferroni":
            dec_m = Decimal(m)
            adj_dec = [min(dec_one, dec_m * p_d) for p_d in raw_dec]
            rejected = np.array([d_v <= delta_dec for d_v in adj_dec], dtype=np.bool_)
        else:
            desc_order = np.argsort(-grid, kind="mergesort")
            adj_dec = [dec_one] * m
            rejected = np.zeros(m, dtype=np.bool_)
            running = Decimal(0)
            for idx_k_raw in desc_order:
                idx_k = int(idx_k_raw)
                if raw_dec[idx_k] > running:
                    running = raw_dec[idx_k]
                adj_dec[idx_k] = dec_one if running > dec_one else running
                if running <= delta_dec:
                    rejected[idx_k] = True
                else:
                    break

    adj_p = np.array(
        [_conservative_exp_pvalue_from_decimal(d_v) for d_v in adj_dec], dtype=np.float64
    )
    return adj_p, rejected


def _apply_fwer_log(
    raw_log_p: np.ndarray,
    grid: np.ndarray,
    *,
    fwer_method: str,
    delta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply grid-wide FWER control in 80-digit Decimal probability space (Pass 9B #11)."""
    lp = _as_unmasked_f64(raw_log_p, "raw_log_p")
    raw_dec = [_decimal_exp_from_log(float(v)) for v in lp]
    return _apply_fwer_decimal(raw_dec, grid, fwer_method=fwer_method, delta=delta)


def _full_grid_fwer_ucb_bisect(
    *,
    best_j: int,
    grid: np.ndarray,
    block_err_sum_dec_all: list[list[Decimal]],
    block_sel_counts_all: list[list[int]],
    block_row_counts: list[int],
    norm_max_rows: int,
    block_underpop_all: list[np.ndarray],
    p_cov_dec_all: list[Decimal],
    risk_mode: str,
    bound_method: str,
    fwer_method: str,
    delta: float,
    alpha_upper: float,
    upper_bound: float,
) -> float:
    """Invert the **FULL grid-wide FWER procedure** in 80-digit Decimal across ALL thresholds."""
    m = int(grid.size)
    b_max = float(upper_bound)
    ub_d = Decimal.from_float(b_max)
    den_max_d = Decimal(int(norm_max_rows))
    dec_zero = Decimal(0)
    dec_one = Decimal(1)

    def _certified_at(a_val: float) -> bool:
        p_dec_vec: list[Decimal] = []
        with localcontext() as ctx:
            ctx.prec = _PVAL_DEC_PREC
            ctx.Emax = _PVAL_DEC_EMAX
            ctx.Emin = _PVAL_DEC_EMIN
            a_d = Decimal.from_float(float(a_val))
            a_y_d = a_d / ub_d
            for j in range(m):
                err_sums = block_err_sum_dec_all[j]
                if risk_mode == "marginal":
                    y_d = [
                        min(dec_one, max(dec_zero, es_d / (Decimal(r_c) * ub_d)))
                        for es_d, r_c in zip(err_sums, block_row_counts, strict=True)
                    ]
                    p_risk_d = _compute_pvalue_from_decimals(y_d, a_y_d, bound_method)
                    p_dec_vec.append(max(p_risk_d, p_cov_dec_all[j]))
                else:
                    sel_cs = block_sel_counts_all[j]
                    underpop_j = block_underpop_all[j].tolist()
                    y_d = [
                        dec_one
                        if up_b
                        else min(
                            dec_one,
                            max(
                                dec_zero,
                                (es_d + a_d * Decimal(int(norm_max_rows) - s_c))
                                / (den_max_d * ub_d),
                            ),
                        )
                        for es_d, s_c, up_b in zip(err_sums, sel_cs, underpop_j, strict=True)
                    ]
                    p_risk_d = _compute_pvalue_from_decimals(y_d, a_y_d, bound_method)
                    p_dec_vec.append(max(p_risk_d, p_cov_dec_all[j]))
        _, rej = _apply_fwer_decimal(p_dec_vec, grid, fwer_method=fwer_method, delta=delta)
        return bool(rej[best_j])

    hi = min(float(alpha_upper), b_max)
    if not _certified_at(hi):
        if not _certified_at(b_max):
            return b_max
        hi = b_max
    lo = 0.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if _certified_at(mid):
            hi = mid
        else:
            lo = mid
    return hi


class LTTCalibrator:
    """Embargoed-block Learn-Then-Test (Angelopoulos et al. 2021) with FWER control.

    Supports both:
    - ``risk_mode="selective"`` (P0-11 exact trade-mass formulation): tests true trade-weighted
      selective risk ``R_sel(lam) = E[sum sel * err] / E[sum sel] <= alpha`` via the exact
      equivalent excess-error block sum normalized by ``M_max = max_b |block_b|``
      ``Z_b(lam) = (1 / M_max) * sum_{i in b} sel_i * (err_i - alpha) in [-alpha, B_max - alpha]``,
      rescaled onto ``[0, 1]`` as ``Y_b = (Z_b + alpha) / B_max`` against ``alpha / B_max``,
      with fail-closed worst-case ``Y_b = 1.0`` on any block failing ``min_block_selections``
      (``2B-P1-2``), combined via Berger's exact Intersection-Union Test with positive coverage
      and full grid-wide FWER inversion!
    - ``risk_mode="marginal"``: marginal loss ``1[score >= lambda] * error``.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        delta: float = 0.05,
        block_size: int = 20,
        embargo_gap: int = 5,
        max_horizon_sessions: int = 1,
        bound_method: str = "empirical_bernstein",
        fwer_method: str = "holm",
        risk_mode: str = "selective",
        min_block_selections: int = 1,
        min_total_selections: int = 1,
        min_coverage_lcb: float = 0.0,
        max_block_rows: int | None = None,
        upper_bound: float = 1.0,
        allow_unembargoed_ablation: bool = False,
        dependence_assumption: DependenceAssumption | str = (
            DependenceAssumption.M_DEPENDENT_EMBARGOED_BLOCKS
        ),
        max_block_lag1_autocorr: float = 0.25,
        allow_zero_variance_errors: bool = False,
        independence_assumption_attestation: str | None = None,
    ) -> None:
        if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
            raise ValueError("alpha and delta must lie in (0, 1)")
        if bound_method not in ("empirical_bernstein", "hoeffding"):
            raise ValueError(f"Invalid bound_method: {bound_method!r}")
        if fwer_method not in ("holm", "bonferroni", "fixed_sequence"):
            raise ValueError(f"Invalid fwer_method: {fwer_method!r}")
        if risk_mode not in ("selective", "marginal"):
            raise ValueError(f"Invalid risk_mode: {risk_mode!r}")
        if min_block_selections < 1 or min_total_selections < 1:
            raise ValueError("min_block_selections and min_total_selections must be >= 1")
        if not (0.0 <= min_coverage_lcb < 1.0):
            raise ValueError(f"min_coverage_lcb must lie in [0, 1), got {min_coverage_lcb}")
        if max_block_rows is not None:
            if isinstance(
                max_block_rows, (bool, np.bool_, np.timedelta64, np.datetime64)
            ) or not isinstance(max_block_rows, (int, np.integer)):
                raise TypeError(
                    f"max_block_rows must be a positive int or None, got {max_block_rows!r}"
                )
            if int(max_block_rows) < 1:
                raise ValueError(f"max_block_rows must be >= 1, got {max_block_rows}")
        if int(max_horizon_sessions) < 1:
            raise ValueError(f"max_horizon_sessions must be >= 1, got {max_horizon_sessions}")
        if upper_bound <= 0.0 or not math.isfinite(upper_bound):
            raise ValueError(f"upper_bound must be positive and finite, got {upper_bound}")
        if not (0.0 < max_block_lag1_autocorr < 1.0):
            raise ValueError(
                f"max_block_lag1_autocorr must lie in (0, 1), got {max_block_lag1_autocorr}"
            )
        dep_enum = _validate_dependence_assumption(dependence_assumption)
        if not allow_unembargoed_ablation:
            if int(embargo_gap) < 1 or int(embargo_gap) < int(max_horizon_sessions):
                raise ValueError(
                    f"Certification LTT requires embargo_gap ({embargo_gap}) >= "
                    f"max_horizon_sessions ({max_horizon_sessions}) >= 1; pass "
                    "allow_unembargoed_ablation=True only for non-certified ablations."
                )

        self.alpha = float(alpha)
        self.delta = float(delta)
        self.block_size = int(block_size)
        self.embargo_gap = int(embargo_gap)
        self.max_horizon_sessions = int(max_horizon_sessions)
        self.bound_method = bound_method
        self.fwer_method = fwer_method
        self.risk_mode = risk_mode
        self.min_block_selections = int(min_block_selections)
        self.min_total_selections = int(min_total_selections)
        self.min_coverage_lcb = float(min_coverage_lcb)
        self.max_block_rows: int | None = (
            int(max_block_rows) if max_block_rows is not None else None
        )
        self.upper_bound = float(upper_bound)
        self.allow_unembargoed_ablation = bool(allow_unembargoed_ablation)
        self.dependence_assumption: DependenceAssumption = dep_enum
        self.max_block_lag1_autocorr = float(max_block_lag1_autocorr)
        self.allow_zero_variance_errors = bool(allow_zero_variance_errors)
        att_str = _validate_attestation(independence_assumption_attestation)
        self.independence_assumption_attestation: str = att_str
        # P1-8 & 4B-P0-1: Certification requires no ablation overrides, explicit attestation,
        # AND an a-priori deterministic max_block_rows for ALL selective-risk calibration OR
        # whenever min_coverage_lcb > 0 (never substituting sample-observed max(n_b)!).
        requires_apriori_max_rows = (self.risk_mode == "selective") or (self.min_coverage_lcb > 0.0)
        self.certification_valid: bool = (
            (not self.allow_unembargoed_ablation)
            and (not self.allow_zero_variance_errors)
            and (self.embargo_gap >= self.max_horizon_sessions)
            and (self.embargo_gap >= 1)
            and bool(self.independence_assumption_attestation)
            and ((not requires_apriori_max_rows) or (self.max_block_rows is not None))
        )

    def calibrate(
        self,
        scores: np.ndarray,
        errors: np.ndarray,
        candidate_thresholds: Sequence[float] | np.ndarray,
        *,
        session_ids: np.ndarray | None = None,
        effective_horizon_sessions: int | None = None,
        independence_assumption_attestation: str | None = None,
    ) -> LTTResult:
        """Select the highest-coverage FWER-certified threshold over session-embargoed blocks."""
        sc = _as_unmasked_f64(scores, "scores")
        err = _as_unmasked_f64(errors, "errors")
        if sc.ndim != 1 or sc.shape != err.shape or sc.size == 0:
            raise ValueError("scores and errors must be non-empty 1-D arrays of equal length")
        if not np.isfinite(sc).all():
            raise ValueError("scores contains non-finite values")
        if not np.isfinite(err).all():
            raise ValueError("errors contains non-finite values")
        if np.any(err < 0.0) or np.any(err > self.upper_bound):
            raise ValueError(f"errors must lie in [0, {self.upper_bound}]")

        grid = _as_unmasked_f64(candidate_thresholds, "candidate_thresholds")
        if grid.ndim != 1 or grid.size < 1:
            raise ValueError("candidate_thresholds must be non-empty 1-D")
        if not np.isfinite(grid).all():
            raise ValueError("candidate_thresholds contains non-finite values")

        # P1-8: Certification mode strictly requires session_ids & effective_horizon_sessions!
        if not self.allow_unembargoed_ablation:
            if session_ids is None:
                raise ValueError(
                    "Certification LTT calibrate() requires explicit session_ids so block_size "
                    "and embargo_gap are enforced in sessions (pass "
                    "allow_unembargoed_ablation=True only for non-certified row ablations)."
                )
            if effective_horizon_sessions is None:
                raise ValueError(
                    "Certification LTT calibrate() requires explicit effective_horizon_sessions "
                    "so embargo_gap >= effective_horizon_sessions is verified."
                )

        if effective_horizon_sessions is not None:
            eff_h = int(effective_horizon_sessions)
            if eff_h < 1:
                raise ValueError(f"effective_horizon_sessions must be >= 1, got {eff_h}")
            if not self.allow_unembargoed_ablation and self.embargo_gap < eff_h:
                raise ValueError(
                    f"embargo_gap ({self.embargo_gap}) < effective_horizon_sessions ({eff_h}): "
                    "horizon overlap invalidates block-independence concentration bound!"
                )
            if (
                self.dependence_assumption == DependenceAssumption.EXCHANGEABLE_SESSIONS
                and eff_h > 1
            ):
                raise ValueError(
                    "dependence_assumption='exchangeable_sessions' requires "
                    f"effective_horizon_sessions == 1, got {eff_h}"
                )
        eff_horizon = (
            max(self.max_horizon_sessions, int(effective_horizon_sessions))
            if effective_horizon_sessions is not None
            else self.max_horizon_sessions
        )

        if session_ids is None:
            sess_arr = np.arange(sc.size, dtype=np.int64)
        else:
            sess_arr = _as_checked_signed_int64_1d(session_ids, "session_ids")
            if sess_arr.shape != (sc.size,):
                raise ValueError(f"session_ids shape {sess_arr.shape} != ({sc.size},)")

        block_indices = embargoed_session_block_indices(
            sess_arr,
            block_size=self.block_size,
            embargo_gap=self.embargo_gap,
            allow_zero_embargo_ablation=self.allow_unembargoed_ablation,
        )
        n_blocks = len(block_indices)
        if n_blocks < (2 if self.bound_method == "empirical_bernstein" else 1):
            raise ValueError(f"Insufficient embargoed blocks ({n_blocks}) for {self.bound_method}")

        observed_max_rows = max(int(b_idx.size) for b_idx in block_indices)
        total_retained_rows = sum(int(b_idx.size) for b_idx in block_indices)
        # 4B-P0-1: Require deterministic a-priori max_block_rows for ALL selective-risk
        # calibration AND whenever min_coverage_lcb > 0 (NEVER sample-observed max(n_b)!).
        needs_apriori_max_rows = (self.risk_mode == "selective") or (self.min_coverage_lcb > 0.0)
        if self.max_block_rows is not None:
            if observed_max_rows > self.max_block_rows:
                raise ValueError(
                    f"Observed block contains {observed_max_rows} rows exceeding a-priori "
                    f"max_block_rows={self.max_block_rows}"
                )
            norm_max_rows = self.max_block_rows
            missing_apriori_max_rows = False
        else:
            norm_max_rows = observed_max_rows
            missing_apriori_max_rows = needs_apriori_max_rows
        inv_max_rows = 1.0 / float(norm_max_rows)
        block_row_counts = [int(b_idx.size) for b_idx in block_indices]
        b_raw_err = np.array(
            [float(neumaier_sum_fp64(err[b_idx])) / float(b_idx.size) for b_idx in block_indices],
            dtype=np.float64,
        )

        m = int(grid.size)
        raw_p_dec: list[Decimal] = [Decimal(1)] * m
        p_cov_dec_all: list[Decimal] = [Decimal(0)] * m
        emp_risks = np.full(m, self.upper_bound, dtype=np.float64)
        emp_covs = np.zeros(m, dtype=np.float64)
        block_err_sum_dec_all: list[list[Decimal]] = []
        block_sel_counts_all: list[list[int]] = []
        block_underpop_all: list[np.ndarray] = []
        block_stat_all: list[np.ndarray] = []

        b_max = self.upper_bound
        dec_zero = Decimal(0)
        dec_one = Decimal(1)
        ub_d = Decimal.from_float(float(b_max))
        alpha_d = Decimal.from_float(float(self.alpha))
        den_max_d = Decimal(int(norm_max_rows))
        with localcontext() as ctx:
            ctx.prec = _PVAL_DEC_PREC
            ctx.Emax = _PVAL_DEC_EMAX
            ctx.Emin = _PVAL_DEC_EMIN
            alpha_y_d = alpha_d / ub_d

        for j, lam in enumerate(grid):
            sel = sc >= lam
            b_err_mass = np.empty(n_blocks, dtype=np.float64)
            b_sel_mass = np.empty(n_blocks, dtype=np.float64)
            b_err_sums_d: list[Decimal] = []
            b_sel_counts: list[int] = []
            b_underpop = np.zeros(n_blocks, dtype=np.bool_)
            total_sel_blocks = 0
            total_err_blocks = 0.0

            with localcontext() as ctx:
                ctx.prec = _PVAL_DEC_PREC
                ctx.Emax = _PVAL_DEC_EMAX
                ctx.Emin = _PVAL_DEC_EMIN
                for b_i, b_idx in enumerate(block_indices):
                    sel_b = sel[b_idx]
                    err_b = err[b_idx]
                    n_sel_b = int(np.sum(sel_b))
                    err_sum_d = sum(
                        (
                            Decimal.from_float(float(e_v))
                            for e_v, s_v in zip(err_b.tolist(), sel_b.tolist(), strict=True)
                            if s_v
                        ),
                        dec_zero,
                    )
                    err_sum_b = float(err_sum_d)
                    b_err_sums_d.append(err_sum_d)
                    b_sel_counts.append(n_sel_b)
                    if self.risk_mode == "marginal":
                        b_err_mass[b_i] = err_sum_b / float(b_idx.size)
                        b_sel_mass[b_i] = float(n_sel_b) * inv_max_rows
                    else:
                        b_err_mass[b_i] = err_sum_b * inv_max_rows
                        b_sel_mass[b_i] = float(n_sel_b) * inv_max_rows
                    if n_sel_b < self.min_block_selections:
                        b_underpop[b_i] = True
                    total_sel_blocks += n_sel_b
                    total_err_blocks += err_sum_b

            # 3B-P0-1: Compute reported coverage strictly on retained embargoed-block rows
            # (the EXACT population tested by H0_cov -> 0.000e+00 drift from embargoed rows!).
            emp_covs[j] = float(total_sel_blocks) / float(total_retained_rows)

            block_err_sum_dec_all.append(b_err_sums_d)
            block_sel_counts_all.append(b_sel_counts)
            block_underpop_all.append(b_underpop)

            if self.risk_mode == "marginal":
                emp_risks[j] = float(neumaier_sum_fp64(b_err_mass)) / float(n_blocks)
                # Pass 11B P0-2: Compute exact per-block normalized risk in 80-digit Decimal!
                with localcontext() as ctx:
                    ctx.prec = _PVAL_DEC_PREC
                    ctx.Emax = _PVAL_DEC_EMAX
                    ctx.Emin = _PVAL_DEC_EMIN
                    y_d_marg = [
                        min(dec_one, max(dec_zero, es_d / (Decimal(r_c) * ub_d)))
                        for es_d, r_c in zip(b_err_sums_d, block_row_counts, strict=True)
                    ]
                p_risk_d = _compute_pvalue_from_decimals(y_d_marg, alpha_y_d, self.bound_method)
                block_stat_all.append(b_err_mass)
                # 4B-P0-1, 10B P0-6 & 11B P0-2: Exact integer-count 80-digit Decimal coverage test!
                if self.min_coverage_lcb > 0.0:
                    if missing_apriori_max_rows or total_sel_blocks < self.min_total_selections:
                        p_cov_d = dec_one
                    else:
                        p_cov_d = _coverage_pvalue_from_counts(
                            b_sel_counts,
                            block_row_counts,
                            norm_max_rows,
                            self.min_coverage_lcb,
                            self.bound_method,
                        )
                else:
                    p_cov_d = dec_zero
                p_cov_dec_all[j] = p_cov_d
                raw_p_dec[j] = max(p_risk_d, p_cov_d)
            else:
                # Exact trade-weighted empirical selective risk across embargoed blocks:
                emp_risks[j] = (
                    (total_err_blocks / float(total_sel_blocks)) if total_sel_blocks > 0 else b_max
                )
                # Pass 11B P0-2: Compute Y_b = (E_sum + alpha*(M_max - n_sel)) / (M_max * B_max)
                # directly in 80-digit Decimal (ZERO inv_max_rows binary64 pre-rounding!).
                underpop_list = b_underpop.tolist()
                with localcontext() as ctx:
                    ctx.prec = _PVAL_DEC_PREC
                    ctx.Emax = _PVAL_DEC_EMAX
                    ctx.Emin = _PVAL_DEC_EMIN
                    y_d_sel = [
                        dec_one
                        if up_b
                        else min(
                            dec_one,
                            max(
                                dec_zero,
                                (es_d + alpha_d * Decimal(int(norm_max_rows) - s_c))
                                / (den_max_d * ub_d),
                            ),
                        )
                        for es_d, s_c, up_b in zip(
                            b_err_sums_d, b_sel_counts, underpop_list, strict=True
                        )
                    ]
                y_b = np.array([float(yv) for yv in y_d_sel], dtype=np.float64)
                block_stat_all.append(y_b)

                if missing_apriori_max_rows:
                    # 4B-P0-1: Fail closed — NEVER certify selective risk using sample-observed
                    # max(n_b) without a-priori deterministic max_block_rows!
                    p_risk_d = dec_one
                    p_cov_d = dec_one
                else:
                    p_risk_d = _compute_pvalue_from_decimals(y_d_sel, alpha_y_d, self.bound_method)
                    if total_sel_blocks < self.min_total_selections:
                        p_cov_d = dec_one
                    elif self.min_coverage_lcb > 0.0:
                        p_cov_d = _coverage_pvalue_from_counts(
                            b_sel_counts,
                            block_row_counts,
                            norm_max_rows,
                            self.min_coverage_lcb,
                            self.bound_method,
                        )
                    else:
                        p_cov_d = dec_zero
                p_cov_dec_all[j] = p_cov_d
                # Berger's exact Intersection-Union Test for H0_risk U H0_cov in 80-digit Decimal:
                raw_p_dec[j] = max(p_risk_d, p_cov_d)

        raw_p = np.array(
            [_conservative_exp_pvalue_from_decimal(d_v) for d_v in raw_p_dec], dtype=np.float64
        )
        adj_p, rejected = _apply_fwer_decimal(
            raw_p_dec, grid, fwer_method=self.fwer_method, delta=self.delta
        )
        eff_att = (
            _validate_attestation(independence_assumption_attestation)
            if independence_assumption_attestation is not None
            else self.independence_assumption_attestation
        )
        attested = bool(eff_att)
        valid_idx = np.nonzero(rejected)[0]

        # P1-8: ALWAYS run the dependence screen BEFORE emitting ANY receipt (even when FWER
        # yields valid_idx empty — NEVER report unscreened dependence_check_passed=True!).
        if valid_idx.size > 0:
            best_j = int(
                max(
                    valid_idx.tolist(),
                    key=lambda idx: (
                        float(emp_covs[idx]),
                        -float(emp_risks[idx]),
                        -float(grid[idx]),
                    ),
                )
            )
            screen_j = best_j
            n_underpop_report = int(np.sum(block_underpop_all[best_j]))
        else:
            best_j = -1
            screen_j = int(np.argmin(raw_p))
            n_underpop_report = int(np.min([int(np.sum(u)) for u in block_underpop_all]))

        dep_ok, dep_failures, eff_lag1 = _audit_block_dependence(
            block_stat_all[screen_j],
            b_raw_err,
            max_block_lag1_autocorr=self.max_block_lag1_autocorr,
            allow_zero_variance_errors=self.allow_zero_variance_errors,
        )
        if missing_apriori_max_rows:
            dep_failures = (*dep_failures, "MISSING_A_PRIORI_MAX_BLOCK_ROWS")

        cert_valid = (
            (not self.allow_unembargoed_ablation)
            and (not self.allow_zero_variance_errors)
            and (not missing_apriori_max_rows)
            and (self.embargo_gap >= eff_horizon)
            and (self.embargo_gap >= 1)
            and (session_ids is not None)
            and attested
            and dep_ok
        )

        if valid_idx.size == 0 or not dep_ok:
            return LTTResult(
                threshold=float("inf"),
                feasible=False,
                valid_thresholds=np.empty(0, dtype=np.float64),
                raw_p_values=raw_p,
                adjusted_p_values=adj_p,
                empirical_risks=emp_risks,
                empirical_coverages=emp_covs,
                selected_empirical_risk=b_max,
                selected_empirical_coverage=0.0,
                selected_ucb_at_fwer=b_max,
                alpha=self.alpha,
                delta=self.delta,
                fwer_method=self.fwer_method,
                risk_mode=self.risk_mode,
                n_blocks=n_blocks,
                block_size=self.block_size,
                embargo_gap=self.embargo_gap,
                max_horizon_sessions=eff_horizon,
                min_coverage_lcb=self.min_coverage_lcb,
                max_block_rows=self.max_block_rows,
                min_block_selections=self.min_block_selections,
                n_underpopulated_blocks=n_underpop_report,
                grid_size=m,
                dependence_assumption=self.dependence_assumption.value,
                block_lag1_autocorr=eff_lag1,
                certification_valid=cert_valid,
                dependence_check_passed=dep_ok,
                dependence_check_failures=dep_failures,
                independence_assumption_attested=attested,
                independence_assumption_attestation=eff_att,
                empirical_dependence_screen_note=EMPIRICAL_DEPENDENCE_SCREEN_NOTE,
            )

        # P0-11: Exact full-grid FWER inversion across ALL M thresholds!
        ucb_best = _full_grid_fwer_ucb_bisect(
            best_j=best_j,
            grid=grid,
            block_err_sum_dec_all=block_err_sum_dec_all,
            block_sel_counts_all=block_sel_counts_all,
            block_row_counts=block_row_counts,
            norm_max_rows=norm_max_rows,
            block_underpop_all=block_underpop_all,
            p_cov_dec_all=p_cov_dec_all,
            risk_mode=self.risk_mode,
            bound_method=self.bound_method,
            fwer_method=self.fwer_method,
            delta=self.delta,
            alpha_upper=self.alpha,
            upper_bound=b_max,
        )

        return LTTResult(
            threshold=float(grid[best_j]),
            feasible=True,
            valid_thresholds=grid[valid_idx].copy(),
            raw_p_values=raw_p,
            adjusted_p_values=adj_p,
            empirical_risks=emp_risks,
            empirical_coverages=emp_covs,
            selected_empirical_risk=float(emp_risks[best_j]),
            selected_empirical_coverage=float(emp_covs[best_j]),
            selected_ucb_at_fwer=ucb_best,
            alpha=self.alpha,
            delta=self.delta,
            fwer_method=self.fwer_method,
            risk_mode=self.risk_mode,
            n_blocks=n_blocks,
            block_size=self.block_size,
            embargo_gap=self.embargo_gap,
            max_horizon_sessions=eff_horizon,
            min_coverage_lcb=self.min_coverage_lcb,
            max_block_rows=self.max_block_rows,
            min_block_selections=self.min_block_selections,
            n_underpopulated_blocks=n_underpop_report,
            grid_size=m,
            dependence_assumption=self.dependence_assumption.value,
            block_lag1_autocorr=eff_lag1,
            certification_valid=cert_valid,
            dependence_check_passed=True,
            dependence_check_failures=(),
            independence_assumption_attested=attested,
            independence_assumption_attestation=eff_att,
            empirical_dependence_screen_note=EMPIRICAL_DEPENDENCE_SCREEN_NOTE,
        )


# ---------------------------------------------------------------------------
# 3. CA-OCRC (Coverage-Aware Online Conformal Risk Control with Delayed Maturity)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DelayedFeedbackItem:
    emit_ts_ns: int
    matured_ts_ns: int
    selected: bool
    loss: float
    include_prob: float
    score: float | None = None


class CAOCRCController:
    """Coverage-Aware Online Conformal Risk Control (Wang & Simeone 2026) with maturity queue.

    Enforces:
    - Strict delayed-feedback causality: outcomes recorded with
      ``matured_ts_ns > current_ts_ns`` remain buffered and NEVER modify ``threshold``
      until ``current_ts_ns >= matured_ts_ns``.
    - Positive inclusion propensity ``exploration_prob >= min_propensity > 0`` in certified
      mode (P1-9), explicit propensity/decision-ID binding (NEVER silently defaulting
      ``include_prob=1.0``!), and **exact unbiased IPW weighting** ``weight = 1.0 / include_prob``.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        init_threshold: float = 0.5,
        step_size: float = 0.05,
        threshold_min: float = 0.0,
        threshold_max: float = 1.0,
        target_min_coverage: float = 0.10,
        coverage_relax_rate: float = 0.25,
        exploration_prob: float = 0.05,
        min_propensity: float | None = None,
        allow_zero_exploration_diagnostic: bool = False,
        seed: int = 42,
    ) -> None:
        # Pass 12B P2-3: Strict finiteness & range validation on ALL float hyperparameters.
        alpha_f = float(alpha)
        step_f = float(step_size)
        init_f = float(init_threshold)
        tmin_f = float(threshold_min)
        tmax_f = float(threshold_max)
        cov_f = float(target_min_coverage)
        relax_f = float(coverage_relax_rate)
        exp_f = float(exploration_prob)
        if not (math.isfinite(alpha_f) and 0.0 < alpha_f < 1.0):
            raise ValueError(f"alpha must be finite and in (0, 1), got {alpha}")
        if not (math.isfinite(step_f) and step_f > 0.0):
            raise ValueError(f"step_size must be finite and > 0, got {step_size}")
        if not math.isfinite(init_f):
            raise ValueError(f"init_threshold must be finite, got {init_threshold}")
        if not (math.isfinite(tmin_f) and math.isfinite(tmax_f) and tmin_f < tmax_f):
            raise ValueError(
                f"threshold_min ({threshold_min}) and threshold_max ({threshold_max}) "
                "must be finite with threshold_min < threshold_max"
            )
        if not (math.isfinite(cov_f) and 0.0 <= cov_f <= 1.0):
            raise ValueError(
                f"target_min_coverage must be finite and in [0, 1], got {target_min_coverage}"
            )
        if not (math.isfinite(relax_f) and relax_f >= 0.0):
            raise ValueError(
                f"coverage_relax_rate must be finite and >= 0, got {coverage_relax_rate}"
            )
        if not (math.isfinite(exp_f) and 0.0 <= exp_f <= 1.0):
            raise ValueError(
                f"exploration_prob must be finite and in [0, 1], got {exploration_prob}"
            )
        if not allow_zero_exploration_diagnostic and exp_f <= 0.0:
            raise ValueError(
                "Certified CAOCRCController requires strictly positive exploration_prob > 0 "
                "(e.g., 0.05) to guarantee positive inclusion propensities; pass "
                "allow_zero_exploration_diagnostic=True only for non-certified diagnostics."
            )

        min_p = exp_f if min_propensity is None else float(min_propensity)
        if not math.isfinite(min_p):
            raise ValueError(f"min_propensity must be finite, got {min_propensity}")
        if not allow_zero_exploration_diagnostic:
            if min_p <= 0.0 or min_p > exp_f or not math.isfinite(1.0 / min_p):
                raise ValueError(
                    f"min_propensity ({min_p}) must satisfy 0 < min_propensity <= "
                    f"exploration_prob ({exploration_prob}) with finite 1 / min_propensity"
                )
        elif min_p < 0.0 or min_p > 1.0 or (min_p > 0.0 and not math.isfinite(1.0 / min_p)):
            raise ValueError(f"min_propensity must lie in [0, 1] with finite inverse, got {min_p}")

        self.alpha = alpha_f
        self.threshold = float(np.clip(init_f, tmin_f, tmax_f))
        self.step_size = step_f
        self.threshold_min = tmin_f
        self.threshold_max = tmax_f
        self.target_min_coverage = cov_f
        self.coverage_relax_rate = relax_f
        self.exploration_prob = exp_f
        self.min_propensity = min_p
        self.allow_zero_exploration_diagnostic = bool(allow_zero_exploration_diagnostic)
        self.certification_valid: bool = (not self.allow_zero_exploration_diagnostic) and (
            self.exploration_prob > 0.0
        )
        self._rng = np.random.Generator(np.random.PCG64(int(seed)))

        self._pending: list[tuple[int, int, int, _DelayedFeedbackItem]] = []
        self._pending_seq: int = 0
        self._last_clock_ts_ns: int | None = None
        self._next_decision_id: int = 1
        self._recorded_decisions: dict[int, tuple[int, bool, float, float]] = {}
        self._unclaimed_scores: dict[tuple[int, bool, float], deque[float]] = {}
        self._unclaimed_order: deque[tuple[int, bool, float]] = deque()
        self.n_matured_updates: int = 0
        self.n_decisions: int = 0
        self.n_selected: int = 0
        self.n_explored: int = 0
        self.last_ipw_weight: float = 0.0
        self.ipw_weight_sum: float = 0.0
        self._ipw_loss_sum: float = 0.0
        self._matured_selected_count: int = 0
        self._ipw_risk_ema: float | None = None
        self._pre_relax_ceiling: float = self.threshold
        self.threshold_history: list[float] = [self.threshold]

    def drain_matured(self, current_ts_ns: int) -> int:
        """Apply updates ONLY from feedback whose ``matured_ts_ns <= current_ts_ns``."""
        now = _checked_ts_int(current_ts_ns, "current_ts_ns")
        if now <= INT64_MIN_SENTINEL or now >= INT64_MAX_SENTINEL:
            raise ValueError(
                f"current_ts_ns ({now}) is a sentinel/invalid int64 timestamp "
                f"(must lie strictly inside ({INT64_MIN_SENTINEL}, {INT64_MAX_SENTINEL}))"
            )
        if self._last_clock_ts_ns is not None and now < self._last_clock_ts_ns:
            raise ValueError(
                f"Non-monotonic decision clock: current_ts_ns ({now}) < "
                f"last_clock_ts_ns ({self._last_clock_ts_ns})"
            )
        self._last_clock_ts_ns = now
        if not self._pending or self._pending[0][0] > now:
            return 0
        # Deterministic O(k log |pending|) chronological order: (matured_ts_ns, emit_ts_ns, seq).
        matured: list[_DelayedFeedbackItem] = []
        while self._pending and self._pending[0][0] <= now:
            matured.append(heapq.heappop(self._pending)[3])

        for item in matured:
            if item.selected:
                # Exact unbiased IPW weight 1 / pi_t (bounded cleanly by 1 / min_propensity!).
                weight = 1.0 / item.include_prob
                self.last_ipw_weight = weight
                self.ipw_weight_sum += weight
                self._ipw_loss_sum += weight * item.loss
                self._matured_selected_count += 1
                self._ipw_risk_ema = (
                    item.loss
                    if self._ipw_risk_ema is None
                    else (0.85 * self._ipw_risk_ema + 0.15 * item.loss)
                )
                # DR-SCRC Horvitz-Thompson target-policy indicator 1[s_t >= lambda]:
                # - Direct target-policy selections at emission (pi_t == 1.0 => weight == 1.0)
                #   always apply their bounded unit-weight update (preventing absorbing locks at
                #   threshold_max=1.0 under delayed out-of-order maturity).
                # - Randomized explorations (pi_t < 1.0) apply 1/pi_t IPW ONLY when inside the
                #   current target set {s_t >= lambda}, preventing 1/pi_t threshold explosions on
                #   explored abstentions while restoring any prior coverage relaxation if toxic!
                is_explored = item.include_prob < (1.0 - 1e-12)
                if not is_explored:
                    in_target = True
                else:
                    in_target = (
                        (item.score >= self.threshold) if (item.score is not None) else False
                    )
                if in_target:
                    grad = weight * (item.loss - self.alpha)
                    self.threshold = float(
                        np.clip(
                            self.threshold + self.step_size * grad,
                            self.threshold_min,
                            self.threshold_max,
                        )
                    )
                    self._pre_relax_ceiling = max(self._pre_relax_ceiling, self.threshold)
                elif (
                    self.target_min_coverage > 0.0
                    and self.coverage_relax_rate > 0.0
                    and item.loss > self.alpha
                    and self.threshold < self._pre_relax_ceiling
                ):
                    # CE-4: Never ignore explored toxic failures after relaxing threshold below
                    # _pre_relax_ceiling; restore back toward ceiling with unit-scale step.
                    restore_step = (
                        self.step_size * self.coverage_relax_rate * (item.loss - self.alpha)
                    )
                    self.threshold = float(
                        np.clip(
                            min(self._pre_relax_ceiling, self.threshold + restore_step),
                            self.threshold_min,
                            self.threshold_max,
                        )
                    )
            else:
                # CE-4: Lexicographic risk dominance over target_min_coverage — ONLY relax
                # threshold for coverage when matured IPW risk evidence confirms risk <= alpha!
                running_cov = self.n_selected / float(max(1, self.n_decisions))
                emp_ipw_risk = (
                    (self._ipw_loss_sum / self.ipw_weight_sum)
                    if self.ipw_weight_sum > 0.0
                    else float("inf")
                )
                risk_safe_to_relax = (
                    self._matured_selected_count >= 1
                    and self._ipw_risk_ema is not None
                    and self._ipw_risk_ema <= self.alpha
                    and emp_ipw_risk <= self.alpha
                )
                if running_cov < self.target_min_coverage and risk_safe_to_relax:
                    self._pre_relax_ceiling = max(self._pre_relax_ceiling, self.threshold)
                    self.threshold = float(
                        np.clip(
                            self.threshold - self.step_size * self.coverage_relax_rate * self.alpha,
                            self.threshold_min,
                            self.threshold_max,
                        )
                    )
            self.n_matured_updates += 1
            self.threshold_history.append(self.threshold)
        return len(matured)

    def _push_unclaimed_score(self, key: tuple[int, bool, float], score_f: float) -> None:
        dq = self._unclaimed_scores.get(key)
        if dq is None:
            dq = deque()
            self._unclaimed_scores[key] = dq
        dq.append(score_f)
        self._unclaimed_order.append(key)
        while len(self._unclaimed_order) > 65536:
            old_k = self._unclaimed_order.popleft()
            old_dq = self._unclaimed_scores.get(old_k)
            if old_dq:
                old_dq.popleft()
                if not old_dq:
                    self._unclaimed_scores.pop(old_k, None)

    def decide(self, score: float, *, current_ts_ns: int) -> tuple[bool, float, float]:
        """Drain matured feedback up to ``current_ts_ns`` and return ``(sel, pi_t, threshold)``."""
        if isinstance(score, bool):
            raise TypeError(f"score must be a finite real number, got bool {score!r}")
        score_f = float(score)
        if not math.isfinite(score_f):
            raise ValueError(f"score must be finite (NaN/Inf rejected), got {score!r}")
        now = _checked_ts_int(current_ts_ns, "current_ts_ns")
        self.drain_matured(now)
        lam = self.threshold
        self.n_decisions += 1
        if score_f >= lam:
            self.n_selected += 1
            self._push_unclaimed_score((now, True, 1.0), score_f)
            return True, 1.0, lam
        if self.exploration_prob > 0.0:
            if _sample_exact_bernoulli(self._rng, self.exploration_prob):
                self.n_selected += 1
                self.n_explored += 1
                self._push_unclaimed_score((now, True, self.exploration_prob), score_f)
                return True, self.exploration_prob, lam
            self._push_unclaimed_score((now, False, self.exploration_prob), score_f)
            return False, self.exploration_prob, lam
        self._push_unclaimed_score((now, False, 0.0), score_f)
        return False, 0.0, lam

    def decide_with_id(self, score: float, *, current_ts_ns: int) -> tuple[int, bool, float, float]:
        """Like ``decide()``, returning ``(decision_id, sel, pi_t, threshold)`` bound for IPW."""
        if isinstance(score, bool):
            raise TypeError(f"score must be a finite real number, got bool {score!r}")
        score_f = float(score)
        now = _checked_ts_int(current_ts_ns, "current_ts_ns")
        sel, pi_t, lam = self.decide(score, current_ts_ns=now)
        u_key = (now, sel, pi_t)
        dq = self._unclaimed_scores.get(u_key)
        if dq:
            dq.pop()
            if not dq:
                self._unclaimed_scores.pop(u_key, None)
        if self._unclaimed_order and self._unclaimed_order[-1] == u_key:
            self._unclaimed_order.pop()
        dec_id = self._next_decision_id
        self._next_decision_id += 1
        self._recorded_decisions[dec_id] = (now, sel, pi_t, score_f)
        return dec_id, sel, pi_t, lam

    def record_outcome(
        self,
        *,
        emit_ts_ns: int,
        matured_ts_ns: int,
        selected: bool,
        loss: float,
        include_prob: float | None = None,
        decision_id: int | None = None,
        score: float | None = None,
    ) -> None:
        """Buffer realized outcome until ``matured_ts_ns`` with mandatory propensity binding.

        P1-9: NEVER silently defaults ``include_prob = 1.0``. Callers MUST supply either an
        explicit ``include_prob`` (returned by ``decide()``) or a ``decision_id`` (returned by
        ``decide_with_id()``) whose recorded ``(emit_ts_ns, selected, include_prob)`` is verified.
        """
        # P1-9: Validate & convert ALL timestamps BEFORE any lookup or pop so NaN/Inf/bool
        # matured_ts_ns or emit_ts_ns can NEVER consume decision_id!
        emit_i = _checked_ts_int(emit_ts_ns, "emit_ts_ns")
        mat_i = _checked_ts_int(matured_ts_ns, "matured_ts_ns")
        if emit_i <= INT64_MIN_SENTINEL or emit_i >= INT64_MAX_SENTINEL:
            raise ValueError(
                f"emit_ts_ns ({emit_i}) is a sentinel/invalid int64 timestamp "
                f"(must lie strictly inside ({INT64_MIN_SENTINEL}, {INT64_MAX_SENTINEL}))"
            )
        if mat_i <= INT64_MIN_SENTINEL or mat_i >= INT64_MAX_SENTINEL:
            raise ValueError(
                f"matured_ts_ns ({mat_i}) is a sentinel/invalid int64 timestamp "
                f"(must lie strictly inside ({INT64_MIN_SENTINEL}, {INT64_MAX_SENTINEL}))"
            )
        if mat_i < emit_i:
            raise ValueError("matured_ts_ns must be >= emit_ts_ns")
        loss_f = float(loss)
        if not math.isfinite(loss_f) or loss_f < 0.0:
            raise ValueError(f"loss must be finite and non-negative, got {loss}")
        score_arg: float | None = None
        if score is not None:
            if isinstance(score, bool):
                raise TypeError(f"score must be a finite real number, got bool {score!r}")
            score_arg = float(score)
            if not math.isfinite(score_arg):
                raise ValueError(f"score must be finite (NaN/Inf rejected), got {score!r}")

        bound_score: float | None = score_arg
        if decision_id is not None:
            dec_key = _checked_ts_int(decision_id, "decision_id")
            # P1-9: Read-only lookup BEFORE all validation checks so an invalid submission
            # never consumes/drops decision_id before a corrected retry!
            rec = self._recorded_decisions.get(dec_key)
            if rec is None:
                raise ValueError(f"Unknown or already-recorded decision_id={decision_id}")
            rec_ts, rec_sel, rec_pi, rec_score = rec
            if emit_i != rec_ts:
                raise ValueError(f"emit_ts_ns ({emit_i}) != recorded decision timestamp ({rec_ts})")
            if bool(selected) != rec_sel:
                raise ValueError(f"selected ({selected}) contradicts recorded decision ({rec_sel})")
            if include_prob is not None:
                pi_arg = float(include_prob)
                if not math.isfinite(pi_arg) or pi_arg != rec_pi:
                    raise ValueError(
                        f"include_prob ({include_prob}) contradicts recorded propensity ({rec_pi})"
                    )
            if score_arg is not None and score_arg != rec_score:
                raise ValueError(f"score ({score}) contradicts recorded score ({rec_score})")
            pi = rec_pi
            bound_score = rec_score
        else:
            dec_key = None
            if include_prob is None:
                raise ValueError(
                    "include_prob is required when decision_id is not provided "
                    "(silent default include_prob=1.0 is forbidden in V15!)"
                )
            pi = float(include_prob)

        if not math.isfinite(pi) or not (0.0 <= pi <= 1.0):
            raise ValueError(f"include_prob must be finite and in [0, 1], got {pi}")
        if self.certification_valid:
            if pi < self.min_propensity or pi <= 0.0 or not math.isfinite(1.0 / pi):
                raise ValueError(
                    f"Outcome include_prob ({pi}) is below certified min_propensity "
                    f"({self.min_propensity}) or lacks finite reciprocal"
                )
        elif selected:
            if pi <= 0.0 or not math.isfinite(1.0 / pi):
                raise ValueError(
                    "Selected outcome must have strictly positive include_prob > 0 with "
                    f"finite 1 / include_prob, got {pi}"
                )
        # All validation passed: atomically consume decision_id / unclaimed score and append item.
        if dec_key is not None:
            self._recorded_decisions.pop(dec_key)
        elif bound_score is None:
            u_key = (emit_i, bool(selected), pi)
            dq = self._unclaimed_scores.get(u_key)
            if dq:
                bound_score = dq.popleft()
                if not dq:
                    self._unclaimed_scores.pop(u_key, None)
        self._pending_seq += 1
        heapq.heappush(
            self._pending,
            (
                mat_i,
                emit_i,
                self._pending_seq,
                _DelayedFeedbackItem(
                    emit_ts_ns=emit_i,
                    matured_ts_ns=mat_i,
                    selected=bool(selected),
                    loss=loss_f,
                    include_prob=pi,
                    score=bound_score,
                ),
            ),
        )


# ---------------------------------------------------------------------------
# 4. Abstention-Aware Selective Regime Evaluation (§11.1 Theorem 3 Compliant)
# ---------------------------------------------------------------------------


def evaluate_selective_regime(
    scores: np.ndarray,
    correct: np.ndarray,
    threshold: float,
    *,
    payoff_win: float = 1.0,
    payoff_loss: float = 1.0,
) -> SelectiveRegimeMetrics:
    """Evaluate selective precision, coverage, and symmetric payoff-ratio economics."""
    sc = _as_unmasked_f64(scores, "scores")
    if isinstance(correct, np.ma.MaskedArray):
        raise TypeError("correct must not be a numpy.ma.MaskedArray (masked entries forbidden)")
    raw_ok = np.asarray(correct)
    if sc.ndim != 1 or raw_ok.ndim != 1 or sc.shape != raw_ok.shape or sc.size == 0:
        raise ValueError("scores and correct must be non-empty 1-D arrays of equal length")
    if not bool(np.isfinite(sc).all()):
        raise ValueError("scores must contain only finite values (NaN/Inf forbidden)")
    if raw_ok.dtype == np.bool_:
        ok = raw_ok
    elif raw_ok.dtype.kind in ("i", "u"):
        if not bool(np.all((raw_ok == 0) | (raw_ok == 1))):
            raise ValueError("correct must contain only finite binary values in {0, 1} or bool")
        ok = raw_ok == 1
    elif raw_ok.dtype.kind == "f":
        c_f64 = np.asarray(raw_ok, dtype=np.float64)
        if not (bool(np.isfinite(c_f64).all()) and bool(np.all((c_f64 == 0.0) | (c_f64 == 1.0)))):
            raise ValueError("correct must contain only finite binary values in {0, 1} or bool")
        ok = c_f64 == 1.0
    else:
        raise TypeError(f"correct requires bool or real numeric binary dtype, got {raw_ok.dtype}")
    thresh_f = float(threshold)
    pw_f = float(payoff_win)
    pl_f = float(payoff_loss)
    if not math.isfinite(thresh_f):
        raise ValueError(f"threshold must be finite, got {threshold}")
    if not (math.isfinite(pw_f) and pw_f > 0.0 and math.isfinite(pl_f) and pl_f > 0.0):
        raise ValueError("payoff_win and payoff_loss must be finite and positive")

    n_total = sc.size
    sel = sc >= thresh_f
    n_sel = int(np.sum(sel))
    cov = float(n_sel) / float(n_total)
    uncond_acc = float(np.mean(ok))
    payoff_ratio = float(payoff_win) / float(payoff_loss)

    if n_sel == 0:
        sel_prec = 0.0
        sel_risk = 1.0
        ev_sel = 0.0
    else:
        sel_prec = float(np.mean(ok[sel]))
        sel_risk = 1.0 - sel_prec
        ev_sel = sel_prec * float(payoff_win) - sel_risk * float(payoff_loss)

    return SelectiveRegimeMetrics(
        threshold=float(threshold),
        coverage=cov,
        selective_precision=sel_prec,
        selective_risk=sel_risk,
        unconditional_accuracy=uncond_acc,
        precision_gain=sel_prec - uncond_acc,
        n_selected=n_sel,
        n_total=n_total,
        payoff_ratio=payoff_ratio,
        expected_value_selected=ev_sel,
    )
