"""Evaluador Granular de 6 Dimensiones (32 métricas) para MARS-TITAN y MMARRS-TITAN.

Mide sin puntos ciegos:
  1. Valor puntual y precio (MAE, MedAE, RMSE, Huber, sMAPE, OOS R^2, Mincer-Zarnowitz).
  2. Ranking transversal y alfa puro (Rank IC, Pearson IC, ICIR, t_NW, IC neutralizado, spreads).
  3. Tendencias, Triple-Barrier (López de Prado) y puntos de giro.
  4. Incertidumbre, colas y calibración (CRPS, Pinball 9 cuantiles, Winkler, PIT KS, Brier/ECE,
     VaR/CVaR Kupiec y Christoffersen).
  5. Autopsia causal del error (descomposición mercado/factor/idiosincrático + salud de bucle/MoE).
  6. Economía real y anti-sobreajuste (Sharpe neto 1x/2x/3x con Almgren-Chriss, Sortino, Calmar,
     MaxDD, capacidad en M USD, Deflated Sharpe Ratio y CSCV/PBO).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np
from scipy import stats
from scipy.special import xlogy

from mars_titan.evaluation import factor_neutralization as fn
from mars_titan.evaluation import online_aggregator as oa

QUANTILE_LEVELS_9 = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
# Versioned canonical grid shared by model heads, POST, GPD/PID, stacking and every scorer.
QUANTILE_GRID_VERSION = "mars_titan_q9_v1"
QUANTILE_LEVEL_ATOL = 1e-7
EULER_GAMMA = 0.5772156649015329
EXECUTION_MODES: tuple[str, ...] = ("close_to_close", "open_to_close_200pct")
MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")
VAR_COV_MODES: tuple[str, ...] = (
    "auto",
    "factor_ewma",
    "causal_corr_ewma",
    "ewma_portfolio",
    "independent",
)
DEFAULT_SURVIVORSHIP_DISCLOSURE = (
    "UNVERIFIED_COHORT_SURVIVORSHIP_CHECK_REQUIRED: co-gate with liquid top-third stratification."
)
_Z_05 = 1.6448536269514722
# Exact analytical E[min(Z^2, chi2_{1, 0.95})] for Z ~ N(0, 1) (s = Phi^{-1}(0.975) = 1.959964).
# Normalizes cross-sectional 95%-winsorized z_i^2 to E = 1.0 while remaining strictly
# scale-equivariant (zero masking of narrow/wide quantile miscalibration).
_Z_025 = 1.959963984540054
_CHI2_1_WIN95_MEAN = (
    0.95
    - 2.0 * _Z_025 * math.exp(-0.5 * _Z_025 * _Z_025) / math.sqrt(2.0 * math.pi)
    + 0.05 * _Z_025 * _Z_025
)

# Single centralized institutional market execution & cost profile shared across all evaluators,
# certifiers, and aligners (eliminates 5x $10M vs $50M AUM mismatch and CRYPTO->US coercion).
MARKET_COST_PROFILES: dict[str, dict[str, float]] = {
    "US": {
        "periods_per_year": 252.0,
        "spread_bps": 5.0,
        "impact_eta": 0.15,
        "aum_musd": 50.0,
        "stamp_bps": 0.0,
        "limit_lock_thr": 99.0,
        "limit_lock_slip_bps": 0.0,
    },
    "CN": {
        "periods_per_year": 252.0,
        "spread_bps": 5.0,
        "impact_eta": 0.15,
        "aum_musd": 50.0,
        "stamp_bps": 10.0,
        "limit_lock_thr": 0.098,
        "limit_lock_slip_bps": 50.0,
    },
    "CRYPTO": {
        "periods_per_year": 365.0,
        "spread_bps": 8.0,  # Binance spot blended half-spread + taker/maker fee
        "impact_eta": 0.18,
        "aum_musd": 10.0,
        "stamp_bps": 0.0,
        "limit_lock_thr": 99.0,
        "limit_lock_slip_bps": 0.0,
    },
}


def get_market_cost_profile(market: str) -> dict[str, float]:
    """Return a copy of the canonical institutional cost & annualization profile for `market`."""
    mkt = str(market).strip().upper()
    if mkt not in MARKET_COST_PROFILES:
        raise ValueError(f"market inválido {market!r}; válidos: {MARKETS}")
    return dict(MARKET_COST_PROFILES[mkt])


# ---------------------------------------------------------------------------------------------
# P0-1: canonical, versioned 9-quantile grid. Columns are ALWAYS resolved by level value.
# ---------------------------------------------------------------------------------------------


def validate_quantile_levels(
    levels: Any,
    *,
    n_columns: int | None = None,
    canonical: tuple[float, ...] | None = QUANTILE_LEVELS_9,
    context: str = "quantiles",
) -> tuple[float, ...]:
    """Validate a declared quantile grid and return it as an FP64 tuple (fail-closed).

    The grid must be finite, strictly inside `(0, 1)`, free of duplicates, match `n_columns`
    and (when `canonical` is not None) be a permutation of the canonical grid within
    `QUANTILE_LEVEL_ATOL`. A grid such as `(.05, .10, .20, .30, .50, .70, .80, .90, .95)` has
    nine columns but different meaning and is rejected (relabeling cannot recover q01/q99).
    """
    if levels is None:
        raise ValueError(f"{context}: quantile_levels is required (fail-closed)")
    lv = np.asarray(levels, dtype=np.float64)
    if lv.ndim != 1:
        raise ValueError(
            f"{context}: quantile_levels must be 1-D, got ndim={lv.ndim} shape={lv.shape}"
        )
    if lv.size == 0 or not np.all(np.isfinite(lv)):
        raise ValueError(f"{context}: quantile_levels must be finite and non-empty, got {lv}")
    if np.any(lv <= 0.0) or np.any(lv >= 1.0):
        raise ValueError(f"{context}: quantile_levels must lie strictly in (0, 1), got {lv}")
    srt = np.sort(lv)
    if srt.size > 1 and float(np.min(np.diff(srt))) <= QUANTILE_LEVEL_ATOL:
        raise ValueError(f"{context}: duplicated quantile levels {lv}")
    if n_columns is not None and int(lv.size) != int(n_columns):
        raise ValueError(
            f"{context}: {int(n_columns)} quantile columns but {lv.size} declared levels {lv}"
        )
    if canonical is not None:
        can = np.sort(np.asarray(canonical, dtype=np.float64))
        if srt.size != can.size or not np.allclose(srt, can, rtol=0.0, atol=QUANTILE_LEVEL_ATOL):
            raise ValueError(
                f"{context}: quantile grid {tuple(float(x) for x in lv)} != canonical "
                f"{QUANTILE_GRID_VERSION} {tuple(canonical)} (fail-closed P0-1)"
            )
    return tuple(float(x) for x in lv)


def quantile_level_index(levels: Any, level: float) -> int | None:
    """Column index of `level` in `levels` (by value within `QUANTILE_LEVEL_ATOL`), else None."""
    lv = np.asarray(levels, dtype=np.float64)
    if lv.ndim != 1:
        raise ValueError(f"quantile_levels must be 1-D, got ndim={lv.ndim} shape={lv.shape}")
    hits = np.nonzero(np.abs(lv - float(level)) <= QUANTILE_LEVEL_ATOL)[0]
    if hits.size == 0:
        return None
    if hits.size > 1:
        raise ValueError(f"ambiguous quantile level {level} in {lv}")
    return int(hits[0])


def reorder_quantiles_to_canonical(
    quantiles: np.ndarray,
    levels: Any,
    *,
    canonical: tuple[float, ...] = QUANTILE_LEVELS_9,
    context: str = "quantiles",
) -> np.ndarray:
    """Validate `levels` and return FP64 quantile columns in canonical ascending-level order."""
    q = np.asarray(quantiles, dtype=np.float64)
    if q.ndim != 2:
        raise ValueError(f"{context}: quantiles must be 2-D (N, K), got ndim={q.ndim}")
    lv = validate_quantile_levels(
        levels, n_columns=int(q.shape[1]), canonical=canonical, context=context
    )
    order = [quantile_level_index(lv, c) for c in canonical]
    if any(o is None for o in order):
        raise ValueError(f"{context}: cannot resolve canonical levels {canonical} in {lv}")
    return q[:, [int(o) for o in order if o is not None]]


# ---------------------------------------------------------------------------------------------
# P1: exact compounding with explicit insolvency (no silent clipping of -100 % to -95 %).
# ---------------------------------------------------------------------------------------------


_DD_SPLIT_F64: float = 134217729.0  # 2**27 + 1 exact binary64 Veltkamp splitter
_LN2_HI_F64: float = math.log(2.0)  # 0.6931471805599453
_LN2_LO_F64: float = 2.3190468138462996e-17  # ln(2) - float(ln(2)) to 106 bits
_SQRT_HALF_F64: float = math.sqrt(0.5)


def _dd_two_sum_np(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Knuth TwoSum error-free transform ``(s, e)`` with ``s + e == a + b``."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _dd_add_np(
    a_hi: np.ndarray, a_lo: np.ndarray, b_hi: np.ndarray, b_lo: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 106-bit double-double addition ``(a_hi, a_lo) + (b_hi, b_lo)``."""
    s_hi, s_lo = _dd_two_sum_np(a_hi, b_hi)
    t_hi, t_lo = _dd_two_sum_np(a_lo, b_lo)
    c_hi, c_lo = _dd_two_sum_np(s_hi, s_lo + t_hi)
    r_hi, r_lo = _dd_two_sum_np(c_hi, c_lo + t_lo)
    return r_hi, r_lo


def _dd_two_prod_bounded_np(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Veltkamp-Dekker TwoProd for bounded arrays (``|x| < 1e150``)."""
    p = a * b
    with np.errstate(under="ignore"):
        ca = _DD_SPLIT_F64 * a
        a_hi = ca - (ca - a)
        a_lo = a - a_hi
        cb = _DD_SPLIT_F64 * b
        b_hi = cb - (cb - b)
        b_lo = b - b_hi
        e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


def _dd_mul_bounded_np(
    a_hi: np.ndarray, a_lo: np.ndarray, b_hi: np.ndarray, b_lo: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 106-bit double-double product for bounded mantissas."""
    p_hi, p_lo = _dd_two_prod_bounded_np(a_hi, b_hi)
    with np.errstate(under="ignore"):
        p_lo = p_lo + (a_hi * b_lo + a_lo * b_hi)
    return _dd_two_sum_np(p_hi, p_lo)


def _dd_div_bounded_np(
    a_hi: np.ndarray, a_lo: np.ndarray, b_hi: np.ndarray, b_lo: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 106-bit double-double quotient for bounded non-zero denominators."""
    q1 = a_hi / b_hi
    p_hi, p_lo = _dd_mul_bounded_np(q1, np.zeros_like(q1), b_hi, b_lo)
    r_hi, r_lo = _dd_add_np(a_hi, a_lo, -p_hi, -p_lo)
    q2 = r_hi / b_hi
    p2_hi, p2_lo = _dd_mul_bounded_np(q2, np.zeros_like(q2), b_hi, b_lo)
    r2_hi, _ = _dd_add_np(r_hi, r_lo, -p2_hi, -p2_lo)
    q3 = r2_hi / b_hi
    s_hi, s_lo = _dd_two_sum_np(q1, q2)
    return _dd_two_sum_np(s_hi, s_lo + q3)


def _dd_log1p_array(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact ~106-bit double-double ``log(1 + r)`` for IEEE-754 ``float64`` (``CX-W2-10``).

    Eliminates per-step 0.5-ULP ``np.log1p`` bias accumulation across long alternating return
    paths (`10,000+` sessions) without overflow near ``DBL_MAX`` or underflow near ``0``.
    Handles exact powers of two ``1 + r = 2^k`` with zero ``+r`` residual and preserves strict
    IEEE-754 domain semantics with zero ``RuntimeWarning``:
      - ``r == -1.0`` -> ``(-inf, 0.0)``
      - ``r < -1.0`` or ``isnan(r)`` -> ``(nan, 0.0)``
      - ``r == +inf`` -> ``(+inf, 0.0)``
    """
    r_arr = np.asarray(r, dtype=np.float64)
    orig_shape = r_arr.shape
    r_flat = r_arr.reshape(-1)
    n = r_flat.size
    if n == 0:
        empty = np.empty(orig_shape, dtype=np.float64)
        return empty, empty.copy()

    is_nan = np.isnan(r_flat)
    is_pos_inf = np.isposinf(r_flat)
    is_neg_one = r_flat == -1.0
    is_lt_neg_one = r_flat < -1.0
    is_valid = ~(is_nan | is_pos_inf | is_neg_one | is_lt_neg_one)
    r_safe = np.where(is_valid, r_flat, 0.0)

    zeros = np.zeros(n, dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)
    small = np.abs(r_safe) < 0.25
    huge = r_safe > 1e100

    # Safe TwoSum(1.0, r_safe): avoids overflow for r near DBL_MAX
    r_safe_sum = np.where(huge, 1.0, r_safe)
    w_hi_s, w_lo_s = _dd_two_sum_np(ones, r_safe_sum)
    w_hi = np.where(huge, r_safe, w_hi_s)
    w_lo = np.where(huge, 1.0, w_lo_s)

    # Range-reduce w = m * 2^e with m in [sqrt(0.5), sqrt(2)]
    m_hi, exp_i = np.frexp(w_hi)
    with np.errstate(under="ignore"):
        m_lo = np.ldexp(w_lo, -exp_i)
    bump = m_hi < _SQRT_HALF_F64
    m_hi = np.where(bump, m_hi * 2.0, m_hi)
    m_lo = np.where(bump, m_lo * 2.0, m_lo)
    exp_f = (exp_i - bump.astype(np.int64)).astype(np.float64)

    # For |r| < 0.25, avoid 1 + r rounding completely: u = r / (2 + r), |u| < 1/7
    num_hi_l, num_lo_l = _dd_add_np(m_hi, m_lo, -ones, zeros)
    den_hi_l, den_lo_l = _dd_add_np(m_hi, m_lo, ones, zeros)
    den_hi_s, den_lo_s = _dd_two_sum_np(
        np.full(n, 2.0, dtype=np.float64), np.where(small, r_safe, 0.0)
    )

    num_hi = np.where(small, r_safe, num_hi_l)
    num_lo = np.where(small, 0.0, num_lo_l)
    den_hi = np.where(small, den_hi_s, den_hi_l)
    den_lo = np.where(small, den_lo_s, den_lo_l)
    exp_f = np.where(small, 0.0, exp_f)

    # Protect |num_hi| < 1e-100 (covers BOTH |r| < 1e-100 where num_hi == r_safe AND exact
    # powers of two 1 + r = 2^k where m_hi == 1.0, num_hi == m_lo == 0 or 2^-exp_i < 1e-100!).
    # In all such cases log(1 + (num_hi + num_lo)) == num_hi + num_lo to >300 bits!
    tiny = np.abs(num_hi) < 1e-100
    u_hi, u_lo = _dd_div_bounded_np(
        np.where(tiny, 0.0, num_hi), np.where(tiny, 0.0, num_lo), den_hi, den_lo
    )
    u2_hi, u2_lo = _dd_mul_bounded_np(u_hi, u_lo, u_hi, u_lo)

    # Odd series log((1+u)/(1-u)) = 2 * u * sum_{k=0}^{20} u^{2k} / (2k + 1)
    # Tail k=10..20 evaluated in FP64 (|u|^20 < 4.5e-16 => >106 bits total accuracy)
    tail = np.full(n, 1.0 / 41.0, dtype=np.float64)
    for k in range(19, 9, -1):
        tail = tail * u2_hi + (1.0 / float(2 * k + 1))
    s_hi = tail
    s_lo = zeros.copy()
    for k in range(9, -1, -1):
        denom_k = float(2 * k + 1)
        c_hi = 1.0 / denom_k
        p_ck = c_hi * denom_k
        ca = _DD_SPLIT_F64 * c_hi
        ch = ca - (ca - c_hi)
        cl = c_hi - ch
        e_ck = (ch * denom_k - p_ck) + cl * denom_k
        c_lo = ((1.0 - p_ck) - e_ck) / denom_k
        s_hi, s_lo = _dd_mul_bounded_np(s_hi, s_lo, u2_hi, u2_lo)
        s_hi, s_lo = _dd_add_np(s_hi, s_lo, np.full(n, c_hi), np.full(n, c_lo))

    lu_hi, lu_lo = _dd_mul_bounded_np(u_hi, u_lo, s_hi, s_lo)
    lu_hi = lu_hi * 2.0
    lu_lo = lu_lo * 2.0
    lu_hi = np.where(tiny, num_hi, lu_hi)
    lu_lo = np.where(tiny, num_lo, lu_lo)

    # Add exp_f * (LN2_HI, LN2_LO) in 106-bit double-double
    eln_hi, eln_lo = _dd_mul_bounded_np(
        exp_f, zeros, np.full(n, _LN2_HI_F64), np.full(n, _LN2_LO_F64)
    )
    out_hi, out_lo = _dd_add_np(lu_hi, lu_lo, eln_hi, eln_lo)

    # Exact IEEE-754 boundary restoration for r <= -1.0, +inf, NaN
    out_hi = np.where(is_neg_one, -np.inf, out_hi)
    out_hi = np.where(is_pos_inf, np.inf, out_hi)
    out_hi = np.where(is_lt_neg_one | is_nan, np.nan, out_hi)
    out_lo = np.where(is_valid, out_lo, 0.0)
    return out_hi.reshape(orig_shape), out_lo.reshape(orig_shape)


def _compensated_log_wealth_scan(r: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Knuth TwoSum 106-bit compensated prefix scan of ``log1p(r)`` (``CX-W2-10``).

    Returns ``(log_prefix_f64, total_hi, total_lo)`` with ``<= 1`` ULP accuracy against an exact
    120-digit ``Decimal`` oracle even across ``10,000+`` alternating cancelling returns.
    """
    n = r.size
    if n == 0:
        return np.empty(0, dtype=np.float64), 0.0, 0.0
    l_hi, l_lo = _dd_log1p_array(r)
    hi_list = l_hi.tolist()
    lo_list = l_lo.tolist()
    prefix = np.empty(n, dtype=np.float64)
    s_hi = 0.0
    s_lo = 0.0
    for i in range(n):
        ah = hi_list[i]
        al = lo_list[i]
        # Knuth TwoSum (s_hi, ah) + exact residual carry (s_lo, al)
        t = s_hi + ah
        v = t - s_hi
        e = (s_hi - (t - v)) + (ah - v)
        c = (s_lo + al) + e
        s_hi = t + c
        s_lo = c - (s_hi - t)
        prefix[i] = s_hi + s_lo
    # Shewchuk exact sum of all (l_hi, l_lo) limbs for 0-ULP terminal log-wealth
    tot_hi = math.fsum(hi_list + lo_list)
    rem_list = [x for x in hi_list]
    rem_list.extend(lo_list)
    rem_list.append(-tot_hi)
    tot_lo = math.fsum(rem_list)
    prefix[-1] = tot_hi + tot_lo
    return prefix, tot_hi, tot_lo


def _dd_div_scalar(a_hi: float, a_lo: float, b: float) -> float:
    """High-precision ``(a_hi + a_lo) / b`` rounded cleanly to binary64."""
    q1 = a_hi / b
    ca = _DD_SPLIT_F64 * q1
    qh = ca - (ca - q1)
    ql = q1 - qh
    cb = _DD_SPLIT_F64 * b
    bh = cb - (cb - b)
    bl = b - bh
    p = q1 * b
    if math.isfinite(ca) and math.isfinite(cb) and math.isfinite(p):
        pe = ((qh * bh - p) + qh * bl + ql * bh) + ql * bl
        rem = math.fsum((a_hi, -p, a_lo, -pe))
        return q1 + rem / b
    return q1 + a_lo / b


def compound_wealth_curve(returns: np.ndarray) -> np.ndarray:
    """Exact wealth path `W_0 = 1, W_t = prod_{s<=t}(1 + r_s)` via compensated `log1p`/`exp`.

    A simple return `r <= -1` is insolvency: wealth is absorbed at exactly `0.0` from that
    session on (no clipping, no resurrection). Using double-double `log1p` + Knuth `TwoSum`
    compensated prefix scan avoids both catastrophic `+1` cancellation on severe drawdowns and
    multi-ULP drift across long alternating return series (`CX-W2-10`).
    """
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    curve = np.ones(r.size + 1, dtype=np.float64)
    if r.size == 0:
        return curve
    if not np.all(np.isfinite(r)):
        raise ValueError("compound_wealth_curve: non-finite session return (fail-closed)")
    ruin = np.nonzero(r <= -1.0)[0]
    t_ruin = int(ruin[0]) if ruin.size else r.size
    if t_ruin == 1:
        curve[1] = 1.0 + float(r[0])
    elif t_ruin > 1:
        log_w, _, _ = _compensated_log_wealth_scan(r[:t_ruin])
        with np.errstate(over="ignore", under="ignore"):
            curve[1 : t_ruin + 1] = np.exp(log_w)
    if ruin.size:
        curve[t_ruin + 1 :] = 0.0
    return curve


def _safe_expm1(x: float) -> float:
    """Compute `exp(x) - 1` cleanly without premature clipping at `log(DBL_MAX)`."""
    try:
        return float(math.expm1(x))
    except OverflowError:
        return float("inf")


def wealth_curve_stats(returns: np.ndarray, periods_per_year: float) -> dict[str, Any]:
    """CAGR, compounded MDD and cumulative return with explicit insolvency tracking (`r <= -1`)."""
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    if r.size > 0 and not np.all(np.isfinite(r)):
        raise ValueError("wealth_curve_stats: non-finite session return (fail-closed)")
    ruin = np.nonzero(r <= -1.0)[0]
    insolvent = bool(ruin.size > 0)
    t_ruin = int(ruin[0]) if insolvent else r.size
    curve = np.ones(r.size + 1, dtype=np.float64)
    dd = np.zeros(r.size + 1, dtype=np.float64)
    log_tot_hi = 0.0
    log_tot_lo = 0.0
    if t_ruin == 1:
        r0_single = float(r[0])
        curve[1] = 1.0 + r0_single
        lw0 = math.log1p(r0_single)
        log_path = np.array([0.0, lw0], dtype=np.float64)
        peak_log = np.maximum.accumulate(log_path)
        dd[:2] = -np.expm1(log_path - peak_log)
        log_tot_hi = lw0
    elif t_ruin > 1:
        log_prefix, log_tot_hi, log_tot_lo = _compensated_log_wealth_scan(r[:t_ruin])
        with np.errstate(over="ignore", under="ignore"):
            curve[1 : t_ruin + 1] = np.exp(log_prefix)
        log_path = np.empty(t_ruin + 1, dtype=np.float64)
        log_path[0] = 0.0
        log_path[1:] = log_prefix
        peak_log = np.maximum.accumulate(log_path)
        # Exact relative drawdown in log space: `1 - exp(log_w - peak_log)` avoids wealth underflow
        dd[: t_ruin + 1] = -np.expm1(log_path - peak_log)
    if insolvent:
        curve[t_ruin + 1 :] = 0.0
        dd[t_ruin + 1 :] = 1.0
    final_w = float(curve[-1])
    ppy = max(float(periods_per_year), 1e-12)
    years = float(r.size) / ppy
    if r.size == 0:
        cagr = 0.0
        net_ret_cum = 0.0
    elif insolvent:
        cagr = -1.0
        net_ret_cum = -1.0
    else:
        r_nz = r[r != 0.0]
        if r_nz.size == 0:
            net_ret_cum = 0.0
            cagr = 0.0
        elif r_nz.size == 1:
            r0 = float(r_nz[0])
            net_ret_cum = r0
            final_w = 1.0 + r0
            if abs(years - 1.0) <= 1e-12:
                cagr = r0
            else:
                cagr = _safe_expm1(math.log1p(r0) / max(years, 1e-6))
        else:
            log_final = log_tot_hi + log_tot_lo
            if years >= 1e-6:
                # Exact (log_tot * ppy) / n avoids rounding error in intermediate `years = n / ppy`
                scaled_hi, scaled_lo = _dd_mul_bounded_np(
                    np.array([log_tot_hi], dtype=np.float64),
                    np.array([log_tot_lo], dtype=np.float64),
                    np.array([ppy], dtype=np.float64),
                    np.array([0.0], dtype=np.float64),
                )
                rate_log = _dd_div_scalar(float(scaled_hi[0]), float(scaled_lo[0]), float(r.size))
                if not math.isfinite(rate_log):
                    rate_log = _dd_div_scalar(log_tot_hi, log_tot_lo, years)
            else:
                rate_log = _dd_div_scalar(log_tot_hi, log_tot_lo, 1e-6)
            cagr = _safe_expm1(rate_log)
            net_ret_cum = _safe_expm1(log_final)
    return {
        "cagr": cagr,
        "max_drawdown": float(np.max(dd)) if dd.size else 0.0,
        "final_wealth": final_w,
        "net_return_cum": net_ret_cum,
        "insolvent": float(insolvent),
        "drawdown_curve": dd,
    }


# ---------------------------------------------------------------------------------------------
# P1: zero-lookahead fallback probability (never mean/std over the whole eval slice).
# ---------------------------------------------------------------------------------------------


def causal_probability_fallback(pred: np.ndarray, bounds: list[tuple[int, int]]) -> np.ndarray:
    """Sign-preserving logistic `P(y>0) = sigmoid(pred / s_t)` with a strictly causal scale.

    `s_t` is the RMS of every forecast from sessions `< t` (expanding window); the first session
    uses only its own same-time cross-section. Appending future forecasts never changes earlier
    probabilities, and `pred = 0` maps to exactly `0.5`.
    """
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    out = np.full(p.size, 0.5, dtype=np.float64)
    sum_sq = 0.0
    cnt = 0
    for lo, hi in bounds:
        if hi <= lo:
            continue
        seg = p[lo:hi]
        fin = np.isfinite(seg)
        if cnt > 0:
            scale = math.sqrt(sum_sq / cnt)
        else:
            scale = math.sqrt(float(np.mean(seg[fin] ** 2))) if np.any(fin) else 0.0
        scale = max(scale, 1e-6)
        z = np.clip(np.where(fin, seg, 0.0) / scale, -8.0, 8.0)
        out[lo:hi] = 1.0 / (1.0 + np.exp(-z))
        sum_sq += float(np.sum(seg[fin] ** 2))
        cnt += int(np.sum(fin))
    return np.clip(out, 1e-6, 1.0 - 1e-6)


def validate_probabilities(prob: np.ndarray, *, context: str = "prob_up") -> np.ndarray:
    """Reject corrupt supplied probabilities (non-finite or outside `[0, 1]`) fail-closed."""
    pr = np.asarray(prob, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(pr)):
        raise ValueError(f"{context}: {int(np.sum(~np.isfinite(pr)))} non-finite probabilities")
    if np.any(pr < 0.0) or np.any(pr > 1.0):
        raise ValueError(f"{context}: probabilities outside [0, 1] (fail-closed)")
    return np.clip(pr, 1e-6, 1.0 - 1e-6)


def validate_bool_mask(
    mask: Any,
    n_rows: int,
    *,
    name: str = "mask",
) -> np.ndarray:
    """Fail-closed boolean mask validator (rejects wrong lengths, NaNs, or non-{0, 1} values)."""
    arr = np.asarray(mask)
    if arr.ndim > 2 or (arr.ndim == 2 and 1 not in arr.shape) or arr.size != int(n_rows):
        raise ValueError(
            f"{name}: malformed mask shape {arr.shape} for n_rows={n_rows} (fail-closed)"
        )
    flat = arr.reshape(-1)
    if flat.dtype == np.bool_:
        return flat
    if np.issubdtype(flat.dtype, np.floating):
        if not np.all(np.isfinite(flat)):
            raise ValueError(f"{name}: mask contains non-finite values (fail-closed)")
        if not np.all((flat == 0.0) | (flat == 1.0)):
            raise ValueError(f"{name}: float mask contains values outside {{0, 1}} (fail-closed)")
        return flat.astype(bool)
    if np.issubdtype(flat.dtype, np.integer):
        if not np.all((flat == 0) | (flat == 1)):
            raise ValueError(f"{name}: integer mask contains values outside {{0, 1}} (fail-closed)")
        return flat.astype(bool)
    raise ValueError(f"{name}: unsupported mask dtype {flat.dtype!r} (fail-closed)")


def triple_barrier_labels(
    returns_panel: np.ndarray,
    vol_panel: np.ndarray,
    *,
    up_mult: float = 2.0,
    down_mult: float = 2.0,
    horizon: int = 5,
) -> np.ndarray:
    """Etiquetas Triple-Barrier de López de Prado (`+1` barrera sup., `-1` inf., `0` vertical)."""
    r = np.asarray(returns_panel, dtype=np.float64)
    v = np.maximum(np.asarray(vol_panel, dtype=np.float64), 1e-6)
    t_len, n_assets = r.shape
    labels = np.zeros((t_len, n_assets), dtype=np.int8)
    for t in range(t_len):
        end = min(t + horizon, t_len)
        if end <= t:
            continue
        cum = np.cumsum(np.nan_to_num(r[t:end], nan=0.0), axis=0)  # (H_eff, N)
        up_thr = up_mult * v[t][None, :]
        dn_thr = -down_mult * v[t][None, :]
        hit_up = cum >= up_thr
        hit_dn = cum <= dn_thr
        any_up = hit_up.any(axis=0)
        any_dn = hit_dn.any(axis=0)
        first_up = np.where(any_up, np.argmax(hit_up, axis=0), horizon + 1)
        first_dn = np.where(any_dn, np.argmax(hit_dn, axis=0), horizon + 1)
        labels[t] = np.where(
            first_up < first_dn,
            1,
            np.where(first_dn < first_up, -1, 0),
        ).astype(np.int8)
    return labels


def compute_quantile_quadrature_weights(levels: Sequence[float]) -> np.ndarray:
    """Trapezoidal quadrature weights ``w_q`` integrating ``2 * int_0^1 rho_tau(y - q_tau) d_tau``.

    Eliminates the -30.6% to -34.9% underestimation bias of uniform ``1/K`` averaging on
    tail-concentrated grids such as ``QUANTILE_LEVELS_9`` while remaining exact ``1/K`` on uniform
    midpoint grids and summing identically to ``1.0``.
    """
    tau = np.asarray(levels, dtype=np.float64).reshape(-1)
    k = int(tau.size)
    if k == 0:
        raise ValueError("compute_quantile_quadrature_weights requires at least 1 quantile level")
    if k == 1:
        return np.ones(1, dtype=np.float64)
    order = np.argsort(tau, kind="mergesort")
    t_ord = tau[order]
    w_ord = np.empty(k, dtype=np.float64)
    w_ord[0] = 0.5 * (t_ord[0] + t_ord[1])
    if k > 2:
        w_ord[1:-1] = 0.5 * (t_ord[2:] - t_ord[:-2])
    w_ord[-1] = 1.0 - 0.5 * (t_ord[-1] + t_ord[-2])
    w_out = np.empty(k, dtype=np.float64)
    w_out[order] = w_ord
    return w_out


def discrete_crps(
    quantiles: np.ndarray,
    target: np.ndarray,
    *,
    levels: tuple[float, ...] = QUANTILE_LEVELS_9,
) -> dict[str, object]:
    """CRPS discreto por cuadratura trapezoidal exacta (2 * Pinball) y Pinball por nivel."""
    q = np.asarray(quantiles, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if q.ndim != 2:
        raise ValueError(f"discrete_crps: quantiles must be 2-D (N, K), got ndim={q.ndim}")
    lv_ok = validate_quantile_levels(
        levels, n_columns=int(q.shape[1]), canonical=None, context="discrete_crps"
    )
    tau = np.asarray(lv_ok, dtype=np.float64)
    w_q = compute_quantile_quadrature_weights(lv_ok)
    fin_rows = np.isfinite(y) & np.isfinite(q).all(axis=1)
    if not bool(np.all(fin_rows)):
        q = q[fin_rows]
        y = y[fin_rows]
    if q.shape[0] == 0:
        return dict(
            crps=float("nan"),
            pinball_mean=float("nan"),
            pinball_unweighted_mean=float("nan"),
            quadrature_weights=tuple(float(v) for v in w_q),
            pinball_by_level={f"{lv:.2f}": float("nan") for lv in levels},
        )
    resid = y[:, None] - q
    pinball = np.maximum(tau[None, :] * resid, (tau[None, :] - 1.0) * resid)
    level_means = pinball.mean(axis=0)
    by_level = {f"{lv:.2f}": float(level_means[i]) for i, lv in enumerate(levels)}
    quad_pb = float(np.sum(level_means * w_q))
    return dict(
        crps=2.0 * quad_pb,
        pinball_mean=quad_pb,
        pinball_unweighted_mean=float(pinball.mean()),
        quadrature_weights=tuple(float(v) for v in w_q),
        pinball_by_level=by_level,
    )


def _var_transition_counts(v: np.ndarray) -> tuple[int, int, int, int]:
    """Integer first-order Markov transition counts `(n00, n01, n10, n11)` of a 0/1 sequence."""
    b = np.asarray(v).reshape(-1) != 0
    if b.size < 2:
        return 0, 0, 0, 0
    prev, curr = b[:-1], b[1:]
    return (
        int(np.sum(~prev & ~curr)),
        int(np.sum(~prev & curr)),
        int(np.sum(prev & ~curr)),
        int(np.sum(prev & curr)),
    )


def kupiec_pof_test(violations: np.ndarray, alpha: float) -> dict[str, Any]:
    """Prueba de proporción de fallos (POF) de Kupiec para backtest de VaR en cola `alpha`.

    Verosimilitudes de frontera exactas con `0 * log(0) = 0` (`scipy.special.xlogy`), sin
    recortes `eps`; `p_value` se conserva en FP64 sin redondear.
    """
    v = np.asarray(violations, dtype=bool).reshape(-1)
    n = int(v.size)
    x = int(v.sum())
    if n == 0 or not (0.0 < alpha < 1.0):
        return dict(
            rate=0.0, lr_stat=0.0, p_value=0.0, n_violations=0.0, n_obs=float(n), testable=0.0
        )
    p_hat = x / n
    ll_null = float(xlogy(n - x, 1.0 - alpha) + xlogy(x, alpha))
    ll_alt = float(xlogy(n - x, 1.0 - p_hat) + xlogy(x, p_hat))
    lr = max(0.0, -2.0 * (ll_null - ll_alt))
    p_val = float(stats.chi2.sf(lr, df=1))
    return dict(
        rate=p_hat,
        lr_stat=lr,
        p_value=p_val,
        n_violations=float(x),
        n_obs=float(n),
        testable=1.0,
    )


def christoffersen_independence_test(violations: np.ndarray) -> dict[str, Any]:
    """Prueba de independencia de agrupamiento de fallos VaR de Christoffersen (1998).

    Trata honestamente secuencias degeneradas (`0` violaciones o `100 %` violaciones):
    sin excedencias no se puede certificar independencia (`p_value=0.0`, nunca falso `1.0`).
    Cuando una fila de transición está vacía (`n10 + n11 == 0` o `n00 + n01 == 0`, p. ej. la única
    excedencia es la última sesión) la independencia NO es contrastable: `testable=0.0` y
    `p_value = lr_ind = NaN` (nunca `1.0`). Verosimilitudes con `0 * log(0) = 0` exacto.
    """
    v = np.asarray(violations).reshape(-1) != 0
    n = int(v.size)
    x = int(np.sum(v))
    n00, n01, n10, n11 = _var_transition_counts(v)
    counts = dict(n00=n00, n01=n01, n10=n10, n11=n11)
    if n < 3 or x == 0 or x == n:
        return dict(
            lr_ind=float("nan"),
            p_value=float("nan"),
            n_violations=float(x),
            degenerate=1.0,
            testable=0.0,
            **counts,
        )
    if (n10 + n11) == 0 or (n00 + n01) == 0:
        return dict(
            lr_ind=float("nan"),
            p_value=float("nan"),
            n_violations=float(x),
            degenerate=0.0,
            testable=0.0,
            **counts,
        )
    n_tr = n00 + n01 + n10 + n11
    pi = (n01 + n11) / n_tr
    pi0 = n01 / (n00 + n01)
    pi1 = n11 / (n10 + n11)
    ll_ind = float(xlogy(n00 + n10, 1.0 - pi) + xlogy(n01 + n11, pi))
    ll_dep = float(
        xlogy(n00, 1.0 - pi0) + xlogy(n01, pi0) + xlogy(n10, 1.0 - pi1) + xlogy(n11, pi1)
    )
    lr = max(0.0, -2.0 * (ll_ind - ll_dep))
    return dict(
        lr_ind=lr,
        p_value=float(stats.chi2.sf(lr, df=1)),
        n_violations=float(x),
        degenerate=0.0,
        testable=1.0,
        **counts,
    )


def christoffersen_conditional_coverage_test(
    violations: np.ndarray,
    alpha: float = 0.05,
    *,
    significance: float = 0.05,
) -> dict[str, Any]:
    """Prueba de Cobertura Condicional de Christoffersen (1998): `LR_cc = LR_pof + LR_ind`.

    Devuelve el p-valor FP64 SIN redondear, los p-valores componentes, los conteos enteros de
    transición y la decisión exacta `passed` (`p_cc >= significance`); el redondeo sólo debe
    aplicarse al renderizar. Si la independencia no es contrastable, `p_value = NaN`,
    `testable = 0.0` y `passed = 0.0` (fail-closed).
    """
    v = np.asarray(violations, dtype=bool).reshape(-1)
    n = int(v.size)
    x = int(v.sum())
    kup = kupiec_pof_test(v, alpha)
    ind = christoffersen_independence_test(v)
    common = dict(
        p_kupiec=float(kup["p_value"]),
        p_independence=float(ind["p_value"]),
        n_obs=float(n),
        n00=int(ind["n00"]),
        n01=int(ind["n01"]),
        n10=int(ind["n10"]),
        n11=int(ind["n11"]),
    )
    if n < 3 or x == 0 or x == n:
        # Empty transition row (0 % or 100 % breaches, or n < 3): independence & CC are untestable
        # (NaN, testable=0.0, passed=0.0 — never fabricate p=0.0 or p=1.0).
        return dict(
            lr_pof=float(kup["lr_stat"]),
            lr_ind=float("nan"),
            lr_cc=float("nan"),
            p_value=float("nan"),
            n_violations=float(x),
            passed=0.0,
            testable=0.0,
            **common,
        )
    if float(ind["testable"]) < 0.5:
        return dict(
            lr_pof=float(kup["lr_stat"]),
            lr_ind=float("nan"),
            lr_cc=float("nan"),
            p_value=float("nan"),
            n_violations=float(x),
            passed=0.0,
            testable=0.0,
            **common,
        )
    lr_cc = max(0.0, float(kup["lr_stat"]) + float(ind["lr_ind"]))
    p_cc = float(stats.chi2.sf(lr_cc, df=2))
    passed = 1.0 if (p_cc >= float(significance) and x > 0) else 0.0
    return dict(
        lr_pof=float(kup["lr_stat"]),
        lr_ind=float(ind["lr_ind"]),
        lr_cc=lr_cc,
        p_value=p_cc,
        n_violations=float(x),
        passed=passed,
        testable=1.0,
        **common,
    )


def deflated_sharpe_ratio(
    returns: np.ndarray,
    *,
    n_trials: int = 1,
    benchmark_sr: float = 0.0,
    periods_per_year: float = 252.0,
    trial_sharpes: np.ndarray | list[float] | None = None,
    sr_std: float | None = None,
    sr_var: float | None = None,
    trial_sharpes_annualized: bool = False,
) -> dict[str, float]:
    """Deflated Sharpe Ratio exacto (Bailey & López de Prado 2014; paridad backtest_overfitting)."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 5 or float(np.std(r, ddof=1)) <= 1e-12:
        return dict(
            sr_annual=0.0,
            sr_threshold=0.0,
            dsr=0.5,
            sr_session=0.0,
            sr_threshold_session=0.0,
            sr_std_used=0.0,
            n_trials_effective=max(int(n_trials), 1),
        )
    sr_daily = float(np.mean(r) / np.std(r, ddof=1))
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))  # curtosis bruta (3 para normal)

    eff_trials = max(int(n_trials), 1)
    ts_clean = np.empty(0, dtype=np.float64)
    if trial_sharpes is not None:
        ts_arr = np.asarray(trial_sharpes, dtype=np.float64)
        ts_clean = ts_arr[np.isfinite(ts_arr)]
        if trial_sharpes_annualized:
            ts_clean = ts_clean / math.sqrt(periods_per_year)
        eff_trials = max(eff_trials, len(ts_clean))

    # Dispersión empírica entre ensayos sqrt(V[{SR_k}]) (paridad exacta backtest_overfitting.py).
    # Guarda P0-2: nunca aceptar sigma_sr degenerado (<= 1e-6, p. ej. [1.0]*N constante).
    sigma_null = 1.0 / math.sqrt(max(n - 1, 1))
    if sr_var is not None:
        cand_sd = math.sqrt(max(float(sr_var), 0.0))
        sigma_sr = cand_sd if cand_sd > 1e-6 else sigma_null
    elif sr_std is not None:
        cand_sd = max(float(sr_std), 0.0)
        sigma_sr = cand_sd if cand_sd > 1e-6 else sigma_null
    elif len(ts_clean) >= 2:
        cand_sd = float(np.std(ts_clean, ddof=1))
        sigma_sr = cand_sd if cand_sd > 1e-6 else sigma_null
    else:
        # Respaldo asintótico nulo cuando solo se aporta una serie sin distribución de ensayos
        sigma_sr = sigma_null

    if eff_trials > 1:
        z1 = float(stats.norm.ppf(1.0 - 1.0 / eff_trials))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (eff_trials * math.e)))
        sr_star = benchmark_sr / math.sqrt(periods_per_year) + sigma_sr * (
            (1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2
        )
    else:
        sr_star = benchmark_sr / math.sqrt(periods_per_year)

    denom_var = max(1.0 - skew * sr_daily + 0.25 * (kurt - 1.0) * sr_daily * sr_daily, 1e-6)
    z_stat = (sr_daily - sr_star) * math.sqrt(max(n - 1, 1)) / math.sqrt(denom_var)
    return dict(
        sr_annual=sr_daily * math.sqrt(periods_per_year),
        sr_threshold=sr_star * math.sqrt(periods_per_year),
        dsr=float(stats.norm.cdf(z_stat)),
        sr_session=sr_daily,
        sr_threshold_session=sr_star,
        sr_std_used=sigma_sr,
        n_trials_effective=eff_trials,
    )


def cscv_pbo(
    returns_matrix: np.ndarray,
    *,
    n_blocks: int = 8,
    purge_sessions: int = 1,
    embargo_sessions: int = 1,
) -> dict[str, float]:
    """Probability of Backtest Overfitting por CSCV purgado y embargado (Bailey et al., 2015).

    Usa `np.array_split` (cero pérdida de cola), purga `purge_sessions` observaciones IS previas
    a cada bloque OOS y embarga `embargo_sessions` posteriores a cada bloque OOS para evitar
    fuga de frontera (`ml4t-cpcv`), filtra columnas de varianza cero y reparte empates con
    `0.5 * ties` para simetría exacta en `rank_oos`. Los empates IS se promedian sobre TODOS los
    ganadores empatados (invariancia exacta a permutaciones de columnas). Sin splits válidos el
    PBO es no disponible (`pbo = NaN`, `available = 0.0`).
    """
    purge = max(0, int(purge_sessions))
    embargo = max(0, int(embargo_sessions))

    def _unavailable() -> dict[str, float]:
        # No surviving split => PBO is UNAVAILABLE (NaN), never a fabricated 0.5.
        return dict(
            pbo=float("nan"),
            n_splits=0,
            logit_median=float("nan"),
            purge_sessions=float(purge),
            embargo_sessions=float(embargo),
            mean_purged_and_embargoed_obs=0.0,
            available=0.0,
            mean_tied_is_winners=0.0,
        )

    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2:
        return _unavailable()
    t_len, _ = mat.shape
    if t_len < n_blocks * 4 or n_blocks < 2 or n_blocks % 2 != 0:
        return _unavailable()
    col_ok = np.all(np.isfinite(mat), axis=0) & (np.std(mat, axis=0, ddof=1) > 1e-12)
    mat = mat[:, col_ok]
    n_strats = int(mat.shape[1])
    if n_strats < 2:
        return _unavailable()
    index_blocks = np.array_split(np.arange(t_len, dtype=np.int64), n_blocks)
    half = n_blocks // 2
    logits: list[float] = []
    overfit_contrib: list[float] = []
    n_tied_winners: list[int] = []
    purged_counts: list[int] = []
    for is_idx in itertools.combinations(range(n_blocks), half):
        is_set = set(is_idx)
        oos_mask = np.zeros(t_len, dtype=bool)
        for g in range(n_blocks):
            if g not in is_set:
                oos_mask[index_blocks[g]] = True
        is_mask = ~oos_mask
        if purge > 0 or embargo > 0:
            padded = np.concatenate(([False], oos_mask, [False]))
            diff = np.diff(padded.astype(np.int8))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            for t_start, t_end in zip(starts, ends, strict=True):
                if purge > 0:
                    p_lo = max(0, int(t_start) - purge)
                    if int(t_start) > p_lo:
                        is_mask[p_lo : int(t_start)] = False
                if embargo > 0:
                    e_hi = min(t_len, int(t_end) + embargo)
                    if e_hi > int(t_end):
                        is_mask[int(t_end) : e_hi] = False
        n_is = int(np.sum(is_mask))
        n_oos = int(np.sum(oos_mask))
        if n_is < 4 or n_oos < 4:
            continue
        purged_counts.append(int(t_len - n_is - n_oos))
        r_is = mat[is_mask]
        r_oos = mat[oos_mask]
        sr_is = np.mean(r_is, axis=0) / np.maximum(np.std(r_is, axis=0, ddof=1), 1e-12)
        sr_oos = np.mean(r_oos, axis=0) / np.maximum(np.std(r_oos, axis=0, ddof=1), 1e-12)
        # P1: an in-sample tie is NOT broken by column order (`argmax`). Every tied IS winner
        # contributes equally (exact expectation under uniform random tie-breaking), so PBO is
        # invariant to any permutation of the trial columns.
        sr_is_max = float(np.max(sr_is))
        tie_tol = 1e-12 * max(1.0, abs(sr_is_max))
        winners = np.nonzero(sr_is >= sr_is_max - tie_tol)[0]
        split_logits: list[float] = []
        split_overfit: list[float] = []
        for best_is in winners.tolist():
            best_oos = sr_oos[int(best_is)]
            # Rango relativo de best_is en OOS con reparto exacto `0.5 * ties`
            n_less = float(np.sum(sr_oos < best_oos))
            n_ties = float(np.sum(sr_oos == best_oos))
            rank_oos = (n_less + 0.5 * (n_ties + 1.0)) / (n_strats + 1.0)
            rank_oos = min(max(rank_oos, 1e-6), 1.0 - 1e-6)
            lg = math.log(rank_oos / (1.0 - rank_oos))
            split_logits.append(lg)
            split_overfit.append(1.0 if lg < -1e-12 else (0.5 if abs(lg) <= 1e-12 else 0.0))
        logits.append(float(np.mean(sorted(split_logits))))
        overfit_contrib.append(float(np.mean(sorted(split_overfit))))
        n_tied_winners.append(int(winners.size))
    if not logits:
        return _unavailable()
    arr = np.asarray(logits, dtype=np.float64)
    pbo_val = float(np.mean(np.asarray(overfit_contrib, dtype=np.float64)))
    return dict(
        pbo=pbo_val,
        n_splits=len(logits),
        logit_median=float(np.median(arr)),
        purge_sessions=float(purge),
        embargo_sessions=float(embargo),
        mean_purged_and_embargoed_obs=float(np.mean(purged_counts)) if purged_counts else 0.0,
        available=1.0,
        mean_tied_is_winners=float(np.mean(n_tied_winners)),
    )


def _newey_west_t(series: np.ndarray) -> float:
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return 0.0
    mean = float(np.mean(x))
    xc = x - mean
    lag = max(1, int(round(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    var = float(np.dot(xc, xc)) / n
    for k in range(1, min(lag + 1, n)):
        w = 1.0 - k / (lag + 1.0)
        cov = float(np.dot(xc[k:], xc[:-k])) / n
        var += 2.0 * w * cov
    se = math.sqrt(max(var, 1e-15) / n)
    return mean / se if se > 1e-15 else 0.0


def _randomized_quantile_pit(
    quantiles: np.ndarray,
    y: np.ndarray,
    levels: tuple[float, ...],
    *,
    seed: int = 0,
) -> np.ndarray:
    """PIT aleatorizado (Czado-Gneiting-Held 2009) sobre una rejilla discreta de cuantiles.

    Exacto (`Uniform(0, 1)`) para distribuciones continuas y saltos binarios simétricos en átomos
    (p. ej. Dirac-delta o `{0, 1}` justo), muestreando uniformemente sobre el salto
    `[edges[k_lt], edges[k_le]]` (hasta `1.0` cuando `k_le == k_q`). Nótese que masas puntuales
    arbitrarias entre niveles de cuantiles adyacentes (p. ej. `P(Y=0)=0.60` vs `0.50` con idénticos
    9 cuantiles) no son identificables únicamente a partir de una rejilla finita de 9 cuantiles.
    """
    q_sorted = np.sort(np.asarray(quantiles, dtype=np.float64), axis=1)
    y_arr = np.asarray(y, dtype=np.float64)
    k_q = int(q_sorted.shape[1])
    edges = np.concatenate(([0.0], np.asarray(levels, dtype=np.float64), [1.0]))
    k_lt = np.sum(q_sorted < y_arr[:, None], axis=1)
    k_le = np.sum(q_sorted <= y_arr[:, None], axis=1)
    is_atom = k_le > k_lt
    rng = np.random.default_rng(seed)
    lo = edges[k_lt]
    hi = np.where(is_atom, np.where(k_le == k_q, 1.0, edges[k_le]), edges[k_le + 1])
    return lo + rng.random(len(y_arr)) * (hi - lo)


def _adv_units_map(l_raw: np.ndarray) -> np.ndarray:
    l_med = float(np.median(l_raw)) if len(l_raw) else 0.0
    if l_med > 50.0:
        return np.clip(l_raw, 1e4, 1e12)
    if l_med >= 6.0:
        return np.exp(np.clip(l_raw, 8.0, 25.0))
    return 1e7 * np.exp(np.clip(l_raw, -4.0, 4.0))


def _normalize_adv_usd(
    liquidity: np.ndarray | None,
    n: int,
    bounds: Sequence[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Normaliza liquidez a ADV en USD (acepta USD crudos >50, log-ADV [6..30] o z-score).

    Con `bounds`, la unidad se infiere POR SESIÓN con la sección cruzada observable en `t`.
    Sin `bounds`, la clasificación es estrictamente elemento a elemento (cero mirada a filas
    futuras: añadir cualquier número de filas futuras nunca altera filas pasadas).
    """
    if liquidity is None:
        return np.full(n, 1e7, dtype=np.float64)
    l_raw = np.nan_to_num(np.asarray(liquidity, dtype=np.float64), nan=0.0)
    if bounds is None:
        return np.where(
            l_raw > 50.0,
            np.clip(l_raw, 1e4, 1e12),
            np.where(
                l_raw >= 6.0,
                np.exp(np.clip(l_raw, 8.0, 25.0)),
                1e7 * np.exp(np.clip(l_raw, -4.0, 4.0)),
            ),
        )
    out = np.full(l_raw.shape[0], 1e7, dtype=np.float64)
    for lo, hi in bounds:
        if hi > lo:
            out[lo:hi] = _adv_units_map(l_raw[lo:hi])
    return out


def _vol_units_map(v_raw: np.ndarray, hi_clip: float) -> np.ndarray:
    if len(v_raw) == 0:
        return np.empty(0, dtype=np.float64)
    if float(np.min(v_raw)) < 0.0 or float(np.median(v_raw)) > 0.25:
        # Z-score de log-volatilidad -> mapear alrededor de 2 % diario
        return 0.02 * np.exp(0.5 * np.clip(v_raw, -3.0, 3.0))
    return np.clip(v_raw, 0.003, hi_clip)


def _normalize_vol_causal(
    volatility: np.ndarray | None,
    n: int,
    bounds: Sequence[tuple[int, int]] | None = None,
    *,
    hi_clip: float = 0.25,
) -> np.ndarray:
    """Normaliza volatilidad causalmente: por sesión con `bounds`, elemento a elemento sin ellos."""
    if volatility is None:
        return np.full(n, 0.02, dtype=np.float64)
    v_raw = np.nan_to_num(np.asarray(volatility, dtype=np.float64), nan=0.02)
    if bounds is None:
        return np.where(
            (v_raw < 0.0) | (v_raw > 0.25),
            0.02 * np.exp(0.5 * np.clip(v_raw, -3.0, 3.0)),
            np.clip(v_raw, 0.003, hi_clip),
        )
    out = np.full(v_raw.shape[0], 0.02, dtype=np.float64)
    for lo, hi in bounds:
        if hi > lo:
            out[lo:hi] = _vol_units_map(v_raw[lo:hi], hi_clip)
    return out


def _causal_cornish_fisher_z05(std_resids: list[float]) -> float:
    """Multiplicador de cola izquierda al 5 % vía expansión de Cornish-Fisher estrictamente causal.

    Usa únicamente residuos estandarizados pasados `u_k = (r_k - mu_k) / sigma_k` (`k < t`).
    Como la asimetría y el exceso de curtosis son estrictamente invariantes a la escala global
    de `sigma_k`, captura colas pesadas y asimetría de caídas SIN enmascarar cuantiles
    mal calibrados en escala.
    """
    m = len(std_resids)
    if m < 15:
        return _Z_05
    u = np.asarray(std_resids, dtype=np.float64)
    u = u[np.isfinite(u)]
    m = len(u)
    if m < 15 or float(np.std(u, ddof=1)) <= 1e-12:
        return _Z_05
    skew_raw = float(stats.skew(u, bias=False))
    kurt_ex_raw = float(stats.kurtosis(u, fisher=True, bias=False))
    shrink = float(m) / float(m + 30.0)
    s = float(np.clip(shrink * skew_raw, -2.0, 2.0))
    k = float(np.clip(shrink * max(kurt_ex_raw, 0.0), 0.0, 6.0))
    z0 = -_Z_05
    z_cf = (
        z0
        + (z0 * z0 - 1.0) * s / 6.0
        + (z0 * z0 * z0 - 3.0 * z0) * k / 24.0
        - (2.0 * z0 * z0 * z0 - 5.0 * z0) * (s * s) / 36.0
    )
    return float(np.clip(-z_cf, 0.75 * _Z_05, 3.5 * _Z_05))


def _compute_portfolio_var05_backtest(
    *,
    y_arr: np.ndarray,
    q05: np.ndarray,
    q50: np.ndarray,
    q95: np.ndarray | None,
    w_all: np.ndarray,
    bounds: list[tuple[int, int]],
    exposures: np.ndarray | None,
    factor_cov: np.ndarray | None,
    var_cov_mode: str,
    var_ewma_decay: float,
    min_factor_rank: int | None = None,
    session_costs: np.ndarray | None = None,
    tail_adjust: bool = True,
    target_valid: np.ndarray | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[float], str]:
    """Backtest causal de VaR 5 % de cartera sobre retornos netos con Cornish-Fisher.

    P0-4: usa EXACTAMENTE las tenencias ejecutadas `w_all` y el retorno neto realizado
    `w'y - coste` que usa la economía. Una sesión en caja (`sum|w| == 0`, señal nula o universo
    no invertible) NUNCA se sustituye por `1/N` largo: su retorno `-coste_s` (coste de liquidación
    incluido) es determinista en `t`, no lleva riesgo de previsión y se EXCLUYE de la secuencia de
    excedencias (un átomo con `P(breach) = 0` sesgaría Kupiec). Devuelve sólo las excedencias de
    sesiones con riesgo; `diagnostics` (opcional) recibe `n_sessions`, `n_risk_bearing_sessions`,
    `n_cash_sessions`, `risk_bearing_session_idx` y `cash_session_net_returns`.
    `target_valid` (opcional) excluye filas sin etiqueta madurada de las actualizaciones causales
    post-observación (su retorno declarado es `0.0` en el P&L, nunca una observación de riesgo).
    """
    exp_arr: np.ndarray | None = None
    if exposures is not None:
        exp_arr = np.nan_to_num(np.asarray(exposures, dtype=np.float64), nan=0.0)
        if exp_arr.ndim == 1:
            exp_arr = exp_arr[:, None]

    fc_arr: np.ndarray | None = None
    if factor_cov is not None:
        fc_arr = np.asarray(factor_cov, dtype=np.float64)
        if fc_arr.ndim not in (2, 3):
            raise ValueError(
                f"factor_cov debe ser 2D (K,K) o 3D (T,K,K); recibido ndim={fc_arr.ndim}"
            )

    costs_arr: np.ndarray | None = None
    if session_costs is not None:
        costs_arr = np.nan_to_num(np.asarray(session_costs, dtype=np.float64), nan=0.0).reshape(-1)
    tv_arr: np.ndarray | None = None
    if target_valid is not None:
        tv_cand = validate_bool_mask(target_valid, len(y_arr), name="target_valid")
        if not bool(tv_cand.all()):
            tv_arr = tv_cand

    if var_cov_mode == "independent":
        resolved_mode = "independent"
    elif var_cov_mode == "ewma_portfolio":
        resolved_mode = "ewma_portfolio"
    elif var_cov_mode == "causal_corr_ewma":
        resolved_mode = "causal_corr_ewma"
    elif var_cov_mode == "factor_ewma" and exp_arr is not None:
        resolved_mode = "causal_factor_ewma"
    elif exp_arr is not None and fc_arr is not None:
        resolved_mode = "explicit_factor"
    elif exp_arr is not None:
        if min_factor_rank is not None and exp_arr.shape[1] < int(min_factor_rank):
            # P1-3: usar `causal_corr_ewma` (acoplado a q05/q95 del modelo!) en vez de
            # `ewma_portfolio` desacoplado cuando exposures es de rango bajo (K < 5).
            resolved_mode = "causal_corr_ewma"
        else:
            resolved_mode = "causal_factor_ewma"
    else:
        resolved_mode = "causal_corr_ewma"

    # Detectar si `exposures` carece de columna constante para añadir intercepto de mercado
    add_intercept = False
    k_eff = 0
    if resolved_mode == "causal_factor_ewma" and exp_arr is not None:
        k_raw = exp_arr.shape[1]
        first_b = None
        for lo, hi in bounds:
            if hi - lo >= 2:
                first_b = exp_arr[lo:hi]
                break
        has_const = first_b is not None and bool(
            np.any((np.std(first_b, axis=0) < 1e-6) & (np.abs(np.mean(first_b, axis=0)) > 1e-6))
        )
        add_intercept = not has_const
        k_eff = k_raw + (1 if add_intercept else 0)

    # Estados causales (actualizados SOLO DESPUÉS de evaluar el breach de la sesión actual)
    n_obs_fac = 0
    ewma_ff = np.zeros((k_eff, k_eff), dtype=np.float64) if k_eff > 0 else np.empty((0, 0))
    ewma_noise = np.zeros((k_eff, k_eff), dtype=np.float64) if k_eff > 0 else np.empty((0, 0))
    ewma_pred_var = 0.0
    ewma_emp_var = 0.0

    n_obs_corr = 0
    ewma_num = 1.0
    ewma_den = 1.0
    max_eff_n = 1.0 / max(1.0 - var_ewma_decay, 1e-6)

    n_obs_port = 0
    ewma_port_var = 0.0
    ewma_cost = 0.0
    std_resids_hist: list[float] = []

    port_viol_list: list[bool] = []
    port_excess_list: list[float] = []
    risk_idx: list[int] = []
    cash_idx: list[int] = []
    cash_net: list[float] = []
    unres_idx: list[int] = []
    unres_net: list[float] = []

    for s_idx, (lo, hi) in enumerate(bounds):
        if hi <= lo:
            continue
        wt_s = np.asarray(w_all[lo:hi], dtype=np.float64)
        y_s = y_arr[lo:hi]
        cost_s = (
            float(costs_arr[s_idx]) if (costs_arr is not None and s_idx < len(costs_arr)) else 0.0
        )
        gross_s = float(np.sum(np.abs(wt_s)))
        if gross_s == 0.0:
            # Deterministic cash session (exact zero holdings): realized net return == -cost_s
            # (liquidation included), zero forecast risk => not a Bernoulli(alpha) breach trial.
            cash_idx.append(int(s_idx))
            cash_net.append(-cost_s)
            continue
        upd = np.ones(hi - lo, dtype=bool) if tv_arr is None else tv_arr[lo:hi].astype(bool)
        if tv_arr is not None and (int(upd.sum()) == 0 or float(np.sum(np.abs(wt_s[upd]))) == 0.0):
            # All held positions have unresolved t+1 labels (e.g. 2023-12-29): realized gross
            # return is deterministically 0.0 (unresolved valuation), so this session carries no
            # observed outcome for VaR breach testing, Cornish-Fisher history, or EWMA updates.
            unres_idx.append(int(s_idx))
            unres_net.append(-cost_s)
            continue
        risk_idx.append(int(s_idx))
        r_p = float(np.dot(wt_s, y_s)) - cost_s
        c_s = q50[lo:hi]
        # Causal expected cost from <= t-1 EWMA state: aligns net mu_p with net r_p without
        # lookahead from session-t realized limit-lock costs, while preserving sensitivity to
        # unexpected cost surges (liquidity/turnover shocks).
        mu_p = float(np.dot(wt_s, c_s)) - ewma_cost
        sd_left = np.maximum(c_s - q05[lo:hi], 1e-8) / _Z_05
        if q95 is not None:
            sd_right = np.maximum(q95[lo:hi] - c_s, 1e-8) / _Z_05
        else:
            sd_right = sd_left
        sd_dir = np.where(wt_s >= 0.0, sd_left, sd_right)
        # Scale-homogeneous variance computation on unit-gross weights `u_w = wt_s / gross_s`
        # avoids fixed variance floors erasing breaches on tiny-gross portfolios (e.g. 2e-12).
        u_w = wt_s / gross_s
        unit_sd_floor = 1e-15
        sigma_indep_unit = max(float(np.linalg.norm(u_w * sd_dir)), unit_sd_floor)
        sigma_indep = gross_s * sigma_indep_unit
        sigma_indep_sq = sigma_indep * sigma_indep
        max_sigma_unit = max(float(np.sum(np.abs(u_w) * sd_dir)), unit_sd_floor)
        max_sigma = gross_s * max_sigma_unit

        b_aug: np.ndarray | None = None
        if resolved_mode == "explicit_factor" and exp_arr is not None and fc_arr is not None:
            b_s = exp_arr[lo:hi]
            sig_f = fc_arr if fc_arr.ndim == 2 else fc_arr[min(s_idx, fc_arr.shape[0] - 1)]
            if sig_f.shape != (b_s.shape[1], b_s.shape[1]):
                raise ValueError(
                    f"factor_cov shape {sig_f.shape} incompatible con exposures K={b_s.shape[1]}"
                )
            sig_f_sym = 0.5 * (sig_f + sig_f.T)
            bu = b_s.T @ u_w
            unit_fac_var = float(max(bu @ sig_f_sym @ bu, 0.0))
            asset_fac_var = np.maximum(np.einsum("ij,jk,ik->i", b_s, sig_f_sym, b_s), 0.0)
            idio_var = np.maximum(sd_dir * sd_dir - asset_fac_var, 0.0)
            unit_idio_var = float(np.sum((u_w * u_w) * idio_var))
            sigma_p = gross_s * math.sqrt(max(unit_fac_var + unit_idio_var, unit_sd_floor**2))
        elif resolved_mode == "causal_factor_ewma" and exp_arr is not None:
            b_s = exp_arr[lo:hi]
            b_aug = (
                np.column_stack((b_s, np.ones(hi - lo, dtype=np.float64))) if add_intercept else b_s
            )
            if n_obs_fac == 0:
                sigma_p = sigma_indep
            else:
                raw_cov = ewma_ff - ewma_noise
                raw_cov = 0.5 * (raw_cov + raw_cov.T)
                eigvals, eigvecs = np.linalg.eigh(raw_cov)
                sig_f_hat = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
                gamma = float(k_eff) / float(n_obs_fac + k_eff)
                sig_f_hat = (1.0 - gamma) * sig_f_hat + gamma * np.diag(np.diag(sig_f_hat))
                c_cal_sq = ewma_pred_var / max(ewma_emp_var, 1e-16)
                sig_f_scaled = c_cal_sq * sig_f_hat
                bu = b_aug.T @ u_w
                unit_fac_var = float(max(bu @ sig_f_scaled @ bu, 0.0))
                asset_fac_var = np.maximum(
                    np.einsum("ij,jk,ik->i", b_aug, sig_f_scaled, b_aug), 0.0
                )
                idio_var = np.maximum(sd_dir * sd_dir - asset_fac_var, 0.0)
                unit_idio_var = float(np.sum((u_w * u_w) * idio_var))
                unit_var_p = min(unit_fac_var + unit_idio_var, max_sigma_unit * max_sigma_unit)
                sigma_p = gross_s * math.sqrt(max(unit_var_p, unit_sd_floor**2))
        elif resolved_mode == "causal_corr_ewma":
            eff_n = min(float(n_obs_corr), max_eff_n)
            kappa_sq = (eff_n * ewma_num + 1.0) / max(eff_n * ewma_den + 1.0, 1e-12)
            sigma_p = min(
                max(sigma_indep * math.sqrt(max(kappa_sq, 1e-6)), gross_s * unit_sd_floor),
                max_sigma,
            )
        elif resolved_mode == "ewma_portfolio":
            eff_n = min(float(n_obs_port), max_eff_n)
            var_p = (eff_n * ewma_port_var + sigma_indep_sq) / (eff_n + 1.0)
            sigma_p = math.sqrt(max(var_p, (gross_s * unit_sd_floor) ** 2))
        else:
            sigma_p = sigma_indep

        z_tail = _causal_cornish_fisher_z05(std_resids_hist) if tail_adjust else _Z_05
        var05_p = mu_p - z_tail * sigma_p
        breached = r_p < var05_p
        port_viol_list.append(breached)
        if breached:
            port_excess_list.append(r_p - var05_p)

        # Actualizaciones causales post-observación de sesión `s_idx`.
        # Excluir sesión de arranque sin covarianza estimada (s=0 con kappa=1 / sigma_indep)
        # evita contaminar skew/kurtosis de Cornish-Fisher con un outlier espurio de warmup.
        has_cov_est = (
            resolved_mode in ("explicit_factor", "independent")
            or (resolved_mode == "causal_factor_ewma" and n_obs_fac > 0)
            or (resolved_mode == "causal_corr_ewma" and n_obs_corr > 0)
            or (resolved_mode == "ewma_portfolio" and n_obs_port > 0)
        )
        if has_cov_est and sigma_p > 0.0 and math.isfinite(r_p - mu_p):
            std_res = (r_p - mu_p) / sigma_p
            if math.isfinite(std_res):
                std_resids_hist.append(std_res)
        if resolved_mode == "causal_factor_ewma" and b_aug is not None and bool(upd.all()):
            e_s = y_s - c_s
            n_s = len(e_s)
            alpha_w = max(1.0 - var_ewma_decay, 1.0 / float(n_obs_fac + 1))
            pred_v_s = float(np.mean(sd_dir * sd_dir))
            emp_v_s = float(np.mean(e_s * e_s))
            ewma_pred_var = (1.0 - alpha_w) * ewma_pred_var + alpha_w * pred_v_s
            ewma_emp_var = (1.0 - alpha_w) * ewma_emp_var + alpha_w * emp_v_s
            if n_s > k_eff + 1:
                gram = b_aug.T @ b_aug
                ridge = 1e-4 * max(float(np.trace(gram)) / float(k_eff), 1.0)
                gram_reg = gram + ridge * np.eye(k_eff, dtype=np.float64)
                try:
                    f_hat = np.linalg.solve(gram_reg, b_aug.T @ e_s)
                    eps_hat = e_s - b_aug @ f_hat
                    gram_inv = np.linalg.inv(gram_reg)
                    meat = (b_aug.T * (eps_hat * eps_hat)[None, :]) @ b_aug
                    v_ols = gram_inv @ meat @ gram_inv
                    ff_s = np.outer(f_hat, f_hat)
                    ewma_ff = (1.0 - alpha_w) * ewma_ff + alpha_w * ff_s
                    ewma_noise = (1.0 - alpha_w) * ewma_noise + alpha_w * v_ols
                    n_obs_fac += 1
                except np.linalg.LinAlgError:
                    pass
        elif resolved_mode == "causal_factor_ewma" and b_aug is not None and int(upd.sum()) > 0:
            # Same update restricted to rows with a matured, valid label (no fake 0.0 outcomes).
            e_s = (y_s - c_s)[upd]
            b_v = b_aug[upd]
            sd_v = sd_dir[upd]
            n_s = len(e_s)
            alpha_w = max(1.0 - var_ewma_decay, 1.0 / float(n_obs_fac + 1))
            ewma_pred_var = (1.0 - alpha_w) * ewma_pred_var + alpha_w * float(np.mean(sd_v * sd_v))
            ewma_emp_var = (1.0 - alpha_w) * ewma_emp_var + alpha_w * float(np.mean(e_s * e_s))
            if n_s > k_eff + 1:
                gram = b_v.T @ b_v
                ridge = 1e-4 * max(float(np.trace(gram)) / float(k_eff), 1.0)
                gram_reg = gram + ridge * np.eye(k_eff, dtype=np.float64)
                try:
                    f_hat = np.linalg.solve(gram_reg, b_v.T @ e_s)
                    eps_hat = e_s - b_v @ f_hat
                    gram_inv = np.linalg.inv(gram_reg)
                    meat = (b_v.T * (eps_hat * eps_hat)[None, :]) @ b_v
                    v_ols = gram_inv @ meat @ gram_inv
                    ewma_ff = (1.0 - alpha_w) * ewma_ff + alpha_w * np.outer(f_hat, f_hat)
                    ewma_noise = (1.0 - alpha_w) * ewma_noise + alpha_w * v_ols
                    n_obs_fac += 1
                except np.linalg.LinAlgError:
                    pass
        elif resolved_mode == "causal_corr_ewma":
            u_s = r_p - mu_p
            e_s = (y_s - c_s)[upd]
            z_p_sq = (u_s / sigma_indep) ** 2
            z_i_sq = (e_s * e_s) / np.maximum(sd_dir[upd] * sd_dir[upd], 1e-16)
            if z_i_sq.size >= 20:
                z_cap = float(np.quantile(z_i_sq, 0.95))
                z_asset_sq = float(np.mean(np.minimum(z_i_sq, z_cap))) / _CHI2_1_WIN95_MEAN
            elif z_i_sq.size > 0:
                z_asset_sq = float(np.mean(z_i_sq))
            else:
                z_asset_sq = ewma_den
            alpha_w = max(1.0 - var_ewma_decay, 1.0 / float(n_obs_corr + 1))
            ewma_num = (1.0 - alpha_w) * ewma_num + alpha_w * z_p_sq
            ewma_den = (1.0 - alpha_w) * ewma_den + alpha_w * z_asset_sq
            n_obs_corr += 1
        elif resolved_mode == "ewma_portfolio":
            u_s = r_p - mu_p
            alpha_w = max(1.0 - var_ewma_decay, 1.0 / float(n_obs_port + 1))
            ewma_port_var = (1.0 - alpha_w) * ewma_port_var + alpha_w * (u_s * u_s)
            n_obs_port += 1
        if costs_arr is not None:
            ewma_cost = var_ewma_decay * ewma_cost + (1.0 - var_ewma_decay) * cost_s

    if diagnostics is not None:
        diagnostics.update(
            n_sessions=int(len(risk_idx) + len(cash_idx) + len(unres_idx)),
            n_risk_bearing_sessions=int(len(risk_idx)),
            n_cash_sessions=int(len(cash_idx)),
            n_unresolved_sessions=int(len(unres_idx)),
            risk_bearing_session_idx=np.asarray(risk_idx, dtype=np.int64),
            cash_session_idx=np.asarray(cash_idx, dtype=np.int64),
            cash_session_net_returns=np.asarray(cash_net, dtype=np.float64),
            unresolved_session_idx=np.asarray(unres_idx, dtype=np.int64),
            unresolved_session_net_returns=np.asarray(unres_net, dtype=np.float64),
        )
    return np.asarray(port_viol_list, dtype=bool), port_excess_list, resolved_mode


def evaluate_granular_six_dimensions(
    *,
    y: np.ndarray,
    pred: np.ndarray,
    bounds: list[tuple[int, int]],
    quantiles: np.ndarray | None = None,
    quantile_levels: tuple[float, ...] = QUANTILE_LEVELS_9,
    probabilities: np.ndarray | None = None,
    volatility: np.ndarray | None = None,
    liquidity: np.ndarray | None = None,
    exposures: np.ndarray | None = None,
    portfolio_weights: np.ndarray | None = None,
    asset_ids: np.ndarray | None = None,
    is_crypto: np.ndarray | None = None,
    investable: np.ndarray | None = None,
    loop_diagnostics: dict[str, float] | None = None,
    n_trials: int = 1,
    trial_sharpes: np.ndarray | list[float] | None = None,
    trial_sharpes_annualized: bool = False,
    periods_per_year: float | None = None,
    sr_std: float | None = None,
    sr_var: float | None = None,
    trial_returns_matrix: np.ndarray | None = None,
    spread_bps: float | None = None,
    impact_eta: float | None = None,
    aum_musd: float | None = None,
    max_adv_participation: float = 0.05,
    execution_mode: Literal["close_to_close", "open_to_close_200pct"] = "close_to_close",
    market: Literal["US", "CN", "CRYPTO"] = "US",
    cn_stamp_tax_bps: float | None = None,
    cn_limit_lock_threshold: float | None = None,
    cn_limit_lock_slippage_bps: float | None = None,
    survivorship_disclosure: str | None = None,
    pit_seed: int = 0,
    factor_cov: np.ndarray | None = None,
    var_cov_mode: Literal[
        "auto", "factor_ewma", "causal_corr_ewma", "ewma_portfolio", "independent"
    ] = "auto",
    var_ewma_decay: float = 0.96,
    require_canonical_quantile_grid: bool = True,
    target_valid: np.ndarray | None = None,
    day: np.ndarray | None = None,
    limit_locked_open: np.ndarray | None = None,
) -> dict[str, dict[str, object]]:
    """Genera el tablero granular completo de 6 dimensiones (32+ métricas).

    `quantile_levels` se valida contra la rejilla canónica versionada `QUANTILE_LEVELS_9`
    (fail-closed) y cada columna se resuelve por NIVEL, nunca por índice fijo.
    """
    if execution_mode not in EXECUTION_MODES:
        raise ValueError(f"execution_mode inválido {execution_mode!r}; válidos: {EXECUTION_MODES}")
    mkt_u = str(market).strip().upper()
    if mkt_u not in MARKETS:
        raise ValueError(f"market inválido {market!r}; válidos: {MARKETS}")
    if var_cov_mode not in VAR_COV_MODES:
        raise ValueError(f"var_cov_mode inválido {var_cov_mode!r}; válidos: {VAR_COV_MODES}")
    if not (0.0 < float(var_ewma_decay) < 1.0):
        raise ValueError("var_ewma_decay debe pertenecer a (0, 1)")
    prof = get_market_cost_profile(mkt_u)
    eff_ppy = float(prof["periods_per_year"] if periods_per_year is None else periods_per_year)
    eff_spread_bps = float(prof["spread_bps"] if spread_bps is None else spread_bps)
    eff_impact_eta = float(prof["impact_eta"] if impact_eta is None else impact_eta)
    eff_aum_musd = float(prof["aum_musd"] if aum_musd is None else aum_musd)
    eff_stamp_bps = float(prof["stamp_bps"] if cn_stamp_tax_bps is None else cn_stamp_tax_bps)
    eff_lock_thr = float(
        prof["limit_lock_thr"] if cn_limit_lock_threshold is None else cn_limit_lock_threshold
    )
    eff_lock_slip_bps = float(
        prof["limit_lock_slip_bps"]
        if cn_limit_lock_slippage_bps is None
        else cn_limit_lock_slippage_bps
    )
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(pred, dtype=np.float64)
    n = len(y_arr)
    tv_mask: np.ndarray | None = None
    if target_valid is not None:
        tv_cand = validate_bool_mask(target_valid, n, name="target_valid")
        if not bool(tv_cand.all()):
            tv_mask = tv_cand
    # P0-2: portfolio weights are formed on the FULL decision-time universe (`bounds`);
    # label-scored dimensions (Dim 1..5) evaluate only valid-label rows (`tv_mask`).
    if tv_mask is not None:
        y_pnl = np.where(tv_mask, np.nan_to_num(y_arr, nan=0.0), 0.0)
        sc_parts: list[np.ndarray] = []
        sc_bounds: list[tuple[int, int]] = []
        sc_off = 0
        for lo, hi in bounds:
            idx_s = np.nonzero(tv_mask[lo:hi])[0] + int(lo)
            if idx_s.size > 0:
                sc_parts.append(idx_s)
                sc_bounds.append((sc_off, sc_off + int(idx_s.size)))
                sc_off += int(idx_s.size)
        sc_idx = np.concatenate(sc_parts) if sc_parts else np.zeros(0, dtype=np.int64)
        y_sc = y_pnl[sc_idx]
        p_sc = p_arr[sc_idx]
        exp_sc = None if exposures is None else np.asarray(exposures, dtype=np.float64)[sc_idx]
    else:
        y_pnl = y_arr
        sc_idx = None
        sc_bounds = bounds
        y_sc = y_arr
        p_sc = p_arr
        exp_sc = exposures
    err = y_sc - p_sc

    # --- DIM 1: Valor puntual, error por sesión (Entregable 2) y clasificación ---
    mae = float(np.mean(np.abs(err)))
    medae = float(np.median(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    sess_maes = [float(np.mean(np.abs(err[lo:hi]))) for lo, hi in sc_bounds if hi > lo]
    sess_rmses = [
        float(np.sqrt(np.mean(err[lo:hi] * err[lo:hi]))) for lo, hi in sc_bounds if hi > lo
    ]
    session_mae = float(np.mean(sess_maes)) if sess_maes else mae
    session_rmse = float(np.mean(sess_rmses)) if sess_rmses else rmse
    # Métricas de clasificación direccional (y > 0 vs pred > 0) sin alucinación
    y_pos = y_sc > 0.0
    p_pos = p_sc > 0.0
    cls_tp = int(np.sum(p_pos & y_pos))
    cls_fp = int(np.sum(p_pos & (~y_pos)))
    cls_fn = int(np.sum((~p_pos) & y_pos))
    cls_tn = int(np.sum((~p_pos) & (~y_pos)))
    precision_pos = float(cls_tp / max(cls_tp + cls_fp, 1)) if (cls_tp + cls_fp) > 0 else 0.0
    recall_pos = float(cls_tp / max(cls_tp + cls_fn, 1)) if (cls_tp + cls_fn) > 0 else 0.0
    f1_pos = (
        float(2.0 * precision_pos * recall_pos / (precision_pos + recall_pos))
        if (precision_pos + recall_pos) > 0.0
        else 0.0
    )
    tpr = float(cls_tp / max(cls_tp + cls_fn, 1)) if (cls_tp + cls_fn) > 0 else 0.0
    tnr = float(cls_tn / max(cls_tn + cls_fp, 1)) if (cls_tn + cls_fp) > 0 else 0.0
    balanced_accuracy = 0.5 * (tpr + tnr)
    mcc_den = math.sqrt(
        float((cls_tp + cls_fp) * (cls_tp + cls_fn) * (cls_tn + cls_fp) * (cls_tn + cls_fn))
    )
    mcc = float((cls_tp * cls_tn - cls_fp * cls_fn) / mcc_den) if mcc_den > 0.0 else 0.0
    huber_d = 0.02
    abs_e = np.abs(err)
    huber_terms = np.where(abs_e <= huber_d, 0.5 * err * err, huber_d * (abs_e - 0.5 * huber_d))
    huber = float(np.mean(huber_terms))
    # sMAPE sobre precio reconstruido P_hat / P_0 = exp(pred) vs P_1 / P_0 = exp(y)
    p_ratio = np.exp(np.clip(p_sc, -1.0, 1.0))
    y_ratio = np.exp(np.clip(y_sc, -1.0, 1.0))
    smape = float(np.mean(2.0 * np.abs(p_ratio - y_ratio) / np.maximum(p_ratio + y_ratio, 1e-8)))
    ss_err = float(np.sum(err * err))
    # Gu-Kelly-Xiu (2020) OOS R^2 estricto: benchmark cero `sum(y^2)` sin lookahead `mean(y)`
    ss_zero = float(np.sum(y_sc * y_sc))
    ss_centered = float(np.sum((y_sc - np.mean(y_sc)) ** 2))
    oos_r2 = 1.0 - ss_err / max(ss_zero, 1e-12)
    oos_r2_centered = 1.0 - ss_err / max(ss_centered, 1e-12)
    # Regresión Mincer-Zarnowitz: y = a + b * pred
    var_p = float(np.var(p_sc))
    if var_p > 1e-12:
        mz_slope = float(np.cov(p_sc, y_sc, ddof=0)[0, 1] / var_p)
        mz_intercept = float(np.mean(y_sc) - mz_slope * np.mean(p_sc))
    else:
        mz_slope, mz_intercept = 0.0, float(np.mean(y_sc))

    dim1 = dict(
        mae=mae,
        session_mae=session_mae,
        session_rmse=session_rmse,
        medae=medae,
        rmse=rmse,
        huber=huber,
        mae_bps=mae * 1e4,
        session_mae_bps=session_mae * 1e4,
        medae_bps=medae * 1e4,
        rmse_bps=rmse * 1e4,
        huber_bps=huber * 1e4,
        price_smape_pct=smape * 100.0,
        oos_r2=oos_r2,
        oos_r2_centered=oos_r2_centered,
        mz_slope=mz_slope,
        mz_intercept_bps=mz_intercept * 1e4,
        precision_pos=precision_pos,
        recall_pos=recall_pos,
        f1_pos=f1_pos,
        balanced_accuracy=balanced_accuracy,
        mcc=mcc,
    )

    # --- DIM 2: Ranking transversal y alfa puro (cestas y neutralización en universo t) ---
    rank_ics, pearson_ics, spreads_10 = [], [], []
    q_buckets: list[list[float]] = [[] for _ in range(5)]
    top_q_precs, bot_q_precs = [], []
    for lo, hi in bounds:
        m_s = hi - lo
        if m_s < 10:
            continue
        ps_full = p_arr[lo:hi]
        ys_full = y_pnl[lo:hi]
        val_s = np.ones(m_s, dtype=bool) if tv_mask is None else tv_mask[lo:hi]
        ps_v, ys_v = ps_full[val_s], ys_full[val_s]
        if ps_v.size >= 10:
            ric = oa.rank_ic_vector(ps_v, ys_v)
            if math.isfinite(ric):
                rank_ics.append(ric)
            if float(np.std(ps_v)) > 1e-12 and float(np.std(ys_v)) > 1e-12:
                pearson_ics.append(float(np.corrcoef(ps_v, ys_v)[0, 1]))
        # Baskets formed strictly from decision-time `ps_full`, then scored on valid labels only
        order = np.argsort(ps_full, kind="stable")
        y_ord = ys_full[order]
        v_ord = val_s[order]
        k10 = max(1, m_s // 10)
        top10_v = y_ord[-k10:][v_ord[-k10:]]
        bot10_v = y_ord[:k10][v_ord[:k10]]
        if top10_v.size > 0 and bot10_v.size > 0:
            spreads_10.append(float(top10_v.mean() - bot10_v.mean()))
        q_idx_splits = np.array_split(np.arange(m_s, dtype=np.int64), 5)
        for qi in range(5):
            q_sl = q_idx_splits[qi]
            q_yv = y_ord[q_sl][v_ord[q_sl]]
            if q_yv.size > 0:
                q_buckets[qi].append(float(np.mean(q_yv)))
        k5 = max(1, m_s // 5)
        if ys_v.size > 0:
            y_med = float(np.median(ys_v))
            t5_v = y_ord[-k5:][v_ord[-k5:]]
            b5_v = y_ord[:k5][v_ord[:k5]]
            if t5_v.size > 0:
                top_q_precs.append(float(np.mean(t5_v > y_med)))
            if b5_v.size > 0:
                bot_q_precs.append(float(np.mean(b5_v < y_med)))

    q1_to_q5_returns = [float(np.mean(b)) if b else 0.0 for b in q_buckets]
    q1_q5_mono = sum(1 for qi in range(4) if q1_to_q5_returns[qi + 1] > q1_to_q5_returns[qi]) / 4.0
    top_q_prec = float(np.mean(top_q_precs)) if top_q_precs else 0.0
    bot_q_prec = float(np.mean(bot_q_precs)) if bot_q_precs else 0.0
    top_q_f1 = (
        2.0 * top_q_prec * bot_q_prec / max(top_q_prec + bot_q_prec, 1e-12)
        if (top_q_prec + bot_q_prec) > 0.0
        else 0.0
    )

    ric_arr = np.asarray(rank_ics, dtype=np.float64)
    ric_mean = float(ric_arr.mean()) if len(ric_arr) else 0.0
    ric_std = float(ric_arr.std(ddof=1)) if len(ric_arr) > 1 else 0.0
    if exposures is not None:
        # P0-2: fit cross-sectional neutralization on decision-time universe BEFORE target_valid!
        p_neut_all = fn.neutralize_sessions(
            p_arr, np.asarray(exposures, dtype=np.float64), bounds, ridge_lambda=1.0, gamma=1.0
        )
        neut_ics = []
        for lo, hi in bounds:
            val_s = np.ones(hi - lo, dtype=bool) if tv_mask is None else tv_mask[lo:hi]
            if int(val_s.sum()) >= 10:
                neut_ics.append(oa.rank_ic_vector(p_neut_all[lo:hi][val_s], y_pnl[lo:hi][val_s]))
        neut_arr = np.asarray([v for v in neut_ics if math.isfinite(v)], dtype=np.float64)
        pure_ic = float(neut_arr.mean()) if len(neut_arr) else 0.0
        neut_sd = float(neut_arr.std(ddof=1)) if len(neut_arr) > 1 else 0.0
        pure_icir = float(pure_ic / neut_sd) if neut_sd > 1e-12 else 0.0
        pure_hit = float(np.mean(neut_arr > 0.0)) if len(neut_arr) else 0.0
    else:
        pure_ic = ric_mean
        pure_icir = ric_mean / ric_std if ric_std > 1e-12 else 0.0
        pure_hit = float(np.mean(ric_arr > 0.0)) if len(ric_arr) else 0.0

    dim2 = dict(
        sessions=len(ric_arr),
        rank_ic_mean=ric_mean,
        rank_ic_std=ric_std,
        rank_icir=ric_mean / ric_std if ric_std > 1e-12 else 0.0,
        rank_ic_t_nw=_newey_west_t(ric_arr),
        rank_ic_pos_rate=float(np.mean(ric_arr > 0.0)) if len(ric_arr) else 0.0,
        pearson_ic_mean=float(np.mean(pearson_ics)) if pearson_ics else 0.0,
        pure_alpha_ic_mean=pure_ic,
        pure_alpha_icir=pure_icir,
        pure_alpha_pos_rate=pure_hit,
        decile_spread_bps=float(np.mean(spreads_10)) * 1e4 if spreads_10 else 0.0,
        q1_to_q5_returns=q1_to_q5_returns,
        q1_q5_monotonicity=float(q1_q5_mono),
        top_quintile_precision=top_q_prec,
        bot_quintile_precision=bot_q_prec,
        top_quintile_f1=float(top_q_f1),
    )

    # --- DIM 3: Tendencias, signo ponderado y puntos de giro ---
    sign_ok = (p_sc * y_sc) > 0.0
    sign_acc = float(np.mean(sign_ok))
    mag_w_acc = float(np.sum(np.abs(y_sc) * sign_ok) / max(float(np.sum(np.abs(y_sc))), 1e-12))
    # Correlación de tendencia de media de sesión (proxy de dirección agregada)
    sess_y = np.array([y_sc[lo:hi].mean() for lo, hi in sc_bounds])
    sess_p = np.array([p_sc[lo:hi].mean() for lo, hi in sc_bounds])
    turns_true = np.zeros(len(sess_y), dtype=bool)
    turns_pred = np.zeros(len(sess_y), dtype=bool)
    if len(sess_y) >= 3:
        turns_true[1:] = (sess_y[1:] * sess_y[:-1]) < 0.0
        turns_pred[1:] = (sess_p[1:] * sess_p[:-1]) < 0.0
    tp_hit = int(np.sum(turns_true & turns_pred))
    tp_rec = tp_hit / max(int(turns_true.sum()), 1)
    tp_prec = tp_hit / max(int(turns_pred.sum()), 1)
    dim3 = dict(
        sign_accuracy=sign_acc,
        magnitude_weighted_sign_acc=mag_w_acc,
        turning_point_recall=tp_rec,
        turning_point_precision=tp_prec,
    )

    # Pesos de cartera compartidos por Dim 4 (VaR temporal de cartera) y Dim 6 (economía real)
    inv_mask: np.ndarray | None = (
        validate_bool_mask(investable, n, name="investable") if investable is not None else None
    )
    ic_mask: np.ndarray | None = (
        validate_bool_mask(is_crypto, n, name="is_crypto") if is_crypto is not None else None
    )

    if portfolio_weights is None:
        w_all = np.zeros(n, dtype=np.float64)
        for lo, hi in bounds:
            if hi <= lo:
                continue
            ps_seg = p_arr[lo:hi]
            if inv_mask is not None:
                im_s = inv_mask[lo:hi]
                if int(np.sum(im_s)) >= 2:
                    p_inv = ps_seg[im_s]
                    ptp_inv = float(np.max(p_inv) - np.min(p_inv))
                    sc_inv = max(1.0, float(np.max(np.abs(p_inv))))
                    if ptp_inv > 1e-12 * sc_inv:
                        z_inv = p_inv - float(np.mean(p_inv))
                        s = float(np.sum(np.abs(z_inv)))
                        if s > 1e-12:
                            w_all[lo:hi][im_s] = z_inv / s
            elif ps_seg.size >= 2:
                ptp_s = float(np.max(ps_seg) - np.min(ps_seg))
                sc_s = max(1.0, float(np.max(np.abs(ps_seg))))
                if ptp_s > 1e-12 * sc_s:
                    z = ps_seg - float(np.mean(ps_seg))
                    s = float(np.sum(np.abs(z)))
                    if s > 1e-12:
                        w_all[lo:hi] = z / s
    else:
        w_all = np.asarray(portfolio_weights, dtype=np.float64).copy()
        if inv_mask is not None:
            for lo, hi in bounds:
                if hi <= lo:
                    continue
                w_all[lo:hi][~inv_mask[lo:hi]] = 0.0

    # Precomputar retornos y costes 1x Almgren-Chriss (compartidos con Dim 4 VaR05 neto y Dim 6)
    # P1: per-session (decision-time) unit inference for vol/ADV — no full-panel peeking.
    vol_all = _normalize_vol_causal(volatility, n, bounds, hi_clip=0.25)
    adv_usd = _normalize_adv_usd(liquidity, n, bounds)
    aids_all = None if asset_ids is None else np.asarray(asset_ids)
    eq_spread_rate = float(eff_spread_bps) * 1e-4
    eq_impact_eta = float(eff_impact_eta)
    eq_stamp_rate = (float(eff_stamp_bps) * 1e-4) if mkt_u == "CN" else 0.0
    eq_lock_slip_rate = (float(eff_lock_slip_bps) * 1e-4) if mkt_u == "CN" else 0.0
    # CUR-07: Dated China A-share stamp duty (10 bps <= 2023-08-27 -> 5 bps >= 2023-08-28)
    # when `day` is provided and no explicit `cn_stamp_tax_bps` override was forced.
    day_arr: np.ndarray | None = None
    if day is not None:
        day_arr = np.asarray(day, dtype=np.int64).reshape(-1)
        if int(day_arr.shape[0]) != n:
            raise ValueError(f"day length {day_arr.shape[0]} != n {n}")
    use_dated_cn_stamp = mkt_u == "CN" and cn_stamp_tax_bps is None and day_arr is not None
    ll_open_mask: np.ndarray | None = (
        validate_bool_mask(limit_locked_open, n, name="limit_locked_open")
        if limit_locked_open is not None
        else None
    )
    cn_law_cls: Any | None = None
    if use_dated_cn_stamp:
        from mars_titan.v15.rl_worlds.exchange_laws import CNAshareExchangeLaw

        cn_law_cls = CNAshareExchangeLaw
    cr_prof = MARKET_COST_PROFILES["CRYPTO"]
    cr_spread_rate = float(cr_prof["spread_bps"]) * 1e-4
    cr_impact_eta = float(cr_prof["impact_eta"])
    cr_aum_usd = float(cr_prof["aum_musd"]) * 1e6
    aum_usd = float(eff_aum_musd) * 1e6
    explicit_aum = aum_musd is not None

    gross_rets: list[float] = []
    turnovers: list[float] = []
    exited_turnovers: list[float] = []
    linear_costs_1x: list[float] = []
    impact_costs_1x: list[float] = []
    stamp_costs_1x: list[float] = []
    max_parts: list[float] = []
    sess_aums_musd: list[float] = []
    limit_lock_rates: list[float] = []

    w_prev_seg: np.ndarray | None = None
    prev_y_seg: np.ndarray | None = None
    prev_w_by_id: dict[Any, float] = {}
    prev_vol_by_id: dict[Any, float] = {}
    prev_adv_by_id: dict[Any, float] = {}
    prev_ic_by_id: dict[Any, bool] = {}
    prev_y_by_id: dict[Any, float] = {}

    for lo, hi in bounds:
        wt = w_all[lo:hi]
        yt = y_pnl[lo:hi]
        y_raw_s = y_arr[lo:hi]
        vt = vol_all[lo:hi]
        adv_t = np.maximum(adv_usd[lo:hi], 1e4)
        gross_rets.append(float(np.dot(wt, yt)))

        if use_dated_cn_stamp and day_arr is not None and cn_law_cls is not None and hi > lo:
            sess_date = date(1970, 1, 1) + timedelta(days=int(day_arr[lo]))
            buy_ppb, sell_ppb = cn_law_cls.stamp_duty_ppb(sess_date)
            tr_rate = float(cn_law_cls.transfer_fee_ppb(sess_date)) * 1e-9
            sess_buy_stamp_rate = float(buy_ppb) * 1e-9 + tr_rate
            sess_sell_stamp_rate = float(sell_ppb) * 1e-9 + tr_rate
        else:
            sess_buy_stamp_rate = 0.0
            sess_sell_stamp_rate = eq_stamp_rate

        # Strictly causal CN limit-lock detection (never peeks at forward return `y_raw_s`!)
        if mkt_u == "CN":
            if ll_open_mask is not None:
                base_locked = ll_open_mask[lo:hi]
            elif aids_all is not None:
                ids_chk = [
                    x.item() if isinstance(x, np.generic) else x for x in aids_all[lo:hi].tolist()
                ]
                prev_y_vec = np.array(
                    [prev_y_by_id.get(aid, 0.0) for aid in ids_chk], dtype=np.float64
                )
                base_locked = np.isfinite(prev_y_vec) & (np.abs(prev_y_vec) >= eff_lock_thr)
            elif prev_y_seg is not None and len(prev_y_seg) == len(yt):
                base_locked = np.isfinite(prev_y_seg) & (np.abs(prev_y_seg) >= eff_lock_thr)
            else:
                base_locked = np.zeros(len(yt), dtype=bool)
        else:
            base_locked = np.zeros(len(yt), dtype=bool)

        if ic_mask is not None:
            ic_s = ic_mask[lo:hi]
            sess_aum_usd = (
                cr_aum_usd
                if ((not explicit_aum) and bool(ic_s.all()) and mkt_u != "CRYPTO")
                else aum_usd
            )
            sp_vec = np.where(ic_s, cr_spread_rate, eq_spread_rate)
            eta_vec = np.where(ic_s, cr_impact_eta, eq_impact_eta)
            st_vec = np.where(ic_s, 0.0, sess_sell_stamp_rate)
            st_buy_vec = np.where(ic_s, 0.0, sess_buy_stamp_rate)
            locked = base_locked & (~ic_s) if mkt_u == "CN" else base_locked
        else:
            ic_s = None
            sess_aum_usd = aum_usd
            sp_vec = eq_spread_rate
            eta_vec = eq_impact_eta
            st_vec = sess_sell_stamp_rate
            st_buy_vec = sess_buy_stamp_rate
            locked = base_locked
        limit_lock_rates.append(float(np.mean(locked)) if len(locked) else 0.0)

        if execution_mode == "open_to_close_200pct":
            abs_w = np.abs(wt)
            to = float(2.0 * np.sum(abs_w))
            exited_to = 0.0
            leg_usd = abs_w * sess_aum_usd
            part_raw = leg_usd / adv_t
            part = np.clip(part_raw, 0.0, 1.0)
            c_spread = float(2.0 * np.sum(abs_w * sp_vec))
            c_stamp = float(np.sum(abs_w * st_vec) + np.sum(abs_w * st_buy_vec))
            c_lock = float(2.0 * np.sum(abs_w[locked]) * eq_lock_slip_rate)
            c_lin = c_spread + c_stamp + c_lock
            c_imp = float(2.0 * np.sum(abs_w * eta_vec * vt * np.sqrt(part)))
            max_part = float(np.max(part_raw)) if len(part_raw) else 0.0
            if aids_all is not None:
                ids_oc = [
                    x.item() if isinstance(x, np.generic) else x for x in aids_all[lo:hi].tolist()
                ]
                prev_y_by_id = {
                    aid: float(yv)
                    for aid, yv in zip(ids_oc, y_raw_s, strict=True)
                    if np.isfinite(yv)
                }
        else:
            if aids_all is not None:
                ids_t = aids_all[lo:hi]
                curr_keys = [x.item() if isinstance(x, np.generic) else x for x in ids_t.tolist()]
                w_prev_al = np.array(
                    [prev_w_by_id.get(aid, 0.0) for aid in curr_keys], dtype=np.float64
                )
                dw_act = np.abs(wt - w_prev_al)
                sell_act = np.maximum(w_prev_al - wt, 0.0)
                buy_act = np.maximum(wt - w_prev_al, 0.0)
                curr_set = set(curr_keys)
                ex_ids = [aid for aid in prev_w_by_id if aid not in curr_set]
                if ex_ids:
                    ex_w = np.array([prev_w_by_id[aid] for aid in ex_ids], dtype=np.float64)
                    ex_dw = np.abs(ex_w)
                    ex_sell = np.maximum(ex_w, 0.0)
                    ex_buy = np.maximum(-ex_w, 0.0)
                    ex_vol = np.array(
                        [prev_vol_by_id.get(aid, 0.02) for aid in ex_ids], dtype=np.float64
                    )
                    ex_adv = np.maximum(
                        np.array(
                            [prev_adv_by_id.get(aid, 1e7) for aid in ex_ids], dtype=np.float64
                        ),
                        1e4,
                    )
                    ex_part_raw = (ex_dw * sess_aum_usd) / ex_adv
                    ex_part = np.clip(ex_part_raw, 0.0, 1.0)
                    exited_to = float(np.sum(ex_dw))
                    if ic_mask is not None:
                        ex_ic = np.array(
                            [prev_ic_by_id.get(aid, False) for aid in ex_ids], dtype=bool
                        )
                        ex_sp = np.where(ex_ic, cr_spread_rate, eq_spread_rate)
                        ex_eta = np.where(ex_ic, cr_impact_eta, eq_impact_eta)
                        ex_st = np.where(ex_ic, 0.0, sess_sell_stamp_rate)
                        ex_st_buy = np.where(ex_ic, 0.0, sess_buy_stamp_rate)
                        ex_c_spread = float(np.sum(ex_dw * ex_sp))
                        ex_c_stamp = float(np.sum(ex_sell * ex_st) + np.sum(ex_buy * ex_st_buy))
                        ex_c_imp = float(np.sum(ex_dw * ex_eta * ex_vol * np.sqrt(ex_part)))
                    else:
                        ex_c_spread = float(np.sum(ex_dw) * eq_spread_rate)
                        ex_c_stamp = float(
                            np.sum(ex_sell) * sess_sell_stamp_rate
                            + np.sum(ex_buy) * sess_buy_stamp_rate
                        )
                        ex_c_imp = float(np.sum(ex_dw * eq_impact_eta * ex_vol * np.sqrt(ex_part)))
                    ex_max_part = float(np.max(ex_part_raw))
                else:
                    exited_to = 0.0
                    ex_c_spread = 0.0
                    ex_c_stamp = 0.0
                    ex_c_imp = 0.0
                    ex_max_part = 0.0

                prev_w_by_id = {aid: float(wv) for aid, wv in zip(curr_keys, wt, strict=True)}
                prev_vol_by_id = {aid: float(vv) for aid, vv in zip(curr_keys, vt, strict=True)}
                prev_adv_by_id = {aid: float(av) for aid, av in zip(curr_keys, adv_t, strict=True)}
                prev_y_by_id = {
                    aid: float(yv)
                    for aid, yv in zip(curr_keys, y_raw_s, strict=True)
                    if np.isfinite(yv)
                }
                if ic_s is not None:
                    prev_ic_by_id = {
                        aid: bool(icv) for aid, icv in zip(curr_keys, ic_s.tolist(), strict=True)
                    }
            else:
                same_prev = w_prev_seg is not None and len(w_prev_seg) == len(wt)
                w_prev_al = w_prev_seg if same_prev else np.zeros_like(wt)
                dw_act = np.abs(wt - w_prev_al)
                sell_act = np.maximum(w_prev_al - wt, 0.0)
                buy_act = np.maximum(wt - w_prev_al, 0.0)
                exited_to = 0.0
                ex_c_spread = 0.0
                ex_c_stamp = 0.0
                ex_c_imp = 0.0
                ex_max_part = 0.0

            to = float(np.sum(dw_act)) + exited_to
            trade_usd = dw_act * sess_aum_usd
            part_raw = trade_usd / adv_t
            part = np.clip(part_raw, 0.0, 1.0)
            c_spread = float(np.sum(dw_act * sp_vec)) + ex_c_spread
            c_stamp = float(np.sum(sell_act * st_vec) + np.sum(buy_act * st_buy_vec)) + ex_c_stamp
            c_lock = float(np.sum(dw_act[locked]) * eq_lock_slip_rate)
            c_lin = c_spread + c_stamp + c_lock
            c_imp = float(np.sum(dw_act * eta_vec * vt * np.sqrt(part))) + ex_c_imp
            act_max_part = float(np.max(part_raw)) if len(part_raw) else 0.0
            max_part = max(act_max_part, ex_max_part)

        turnovers.append(to)
        exited_turnovers.append(exited_to)
        linear_costs_1x.append(c_lin)
        impact_costs_1x.append(c_imp)
        stamp_costs_1x.append(c_stamp)
        max_parts.append(max_part)
        sess_aums_musd.append(sess_aum_usd / 1e6)
        w_prev_seg = wt
        prev_y_seg = y_raw_s

    g_arr = np.asarray(gross_rets, dtype=np.float64)
    c_lin_arr = np.asarray(linear_costs_1x, dtype=np.float64)
    c_imp_arr = np.asarray(impact_costs_1x, dtype=np.float64)
    c_stamp_arr = np.asarray(stamp_costs_1x, dtype=np.float64)
    c_arr = c_lin_arr + c_imp_arr
    to_arr = np.asarray(turnovers, dtype=np.float64)
    ex_to_arr = np.asarray(exited_turnovers, dtype=np.float64)
    mp_arr = np.asarray(max_parts, dtype=np.float64)

    # --- DIM 4: Incertidumbre, colas y calibración ---
    dim4: dict[str, object] = {}
    if quantiles is not None:
        q = np.asarray(quantiles, dtype=np.float64)
        if q.ndim != 2:
            raise ValueError(f"quantiles must be 2-D (N, K), got ndim={q.ndim}")
        # P0-1: validate the declared grid and resolve every column BY LEVEL (fail-closed).
        lv_tuple = validate_quantile_levels(
            quantile_levels,
            n_columns=int(q.shape[1]),
            canonical=QUANTILE_LEVELS_9 if require_canonical_quantile_grid else None,
            context="evaluate_granular_six_dimensions",
        )
        q_sc = q[sc_idx] if sc_idx is not None else q
        crps_out = discrete_crps(q_sc, y_sc, levels=lv_tuple)
        dim4["crps"] = crps_out["crps"]
        dim4["pinball_mean"] = crps_out["pinball_mean"]
        dim4["quantile_grid_version"] = (
            QUANTILE_GRID_VERSION if require_canonical_quantile_grid else "custom"
        )
        lv_order_x = np.argsort(np.asarray(lv_tuple, dtype=np.float64))
        dim4["quantile_crossings"] = int(np.sum(np.diff(q_sc[:, lv_order_x], axis=1) < -1e-7))
        # Cobertura y Winkler en pares centrales disponibles (80 %, 90 %)
        lv_list = list(lv_tuple)
        for nom, lo_lv, hi_lv in ((0.80, 0.10, 0.90), (0.90, 0.05, 0.95)):
            i_lo = quantile_level_index(lv_list, lo_lv)
            i_hi = quantile_level_index(lv_list, hi_lv)
            if i_lo is not None and i_hi is not None:
                ql = q_sc[:, i_lo]
                qh = q_sc[:, i_hi]
                alpha = 1.0 - nom
                cov = float(np.mean((y_sc >= ql) & (y_sc <= qh)))
                winkler = float(
                    np.mean(
                        (qh - ql)
                        + (2.0 / alpha) * np.maximum(ql - y_sc, 0.0)
                        + (2.0 / alpha) * np.maximum(y_sc - qh, 0.0)
                    )
                )
                dim4[f"cov_{int(nom * 100)}"] = cov
                dim4[f"winkler_{int(nom * 100)}"] = winkler
        # PIT aleatorizado continuo exacto (evita p=0 espurio de 10 bins discretos)
        lv_order = np.argsort(np.asarray(lv_tuple, dtype=np.float64))
        pit = _randomized_quantile_pit(
            q_sc[:, lv_order], y_sc, tuple(float(lv_tuple[i]) for i in lv_order), seed=pit_seed
        )
        ks_stat, ks_p = stats.kstest(pit, "uniform")
        dim4["pit_ks_stat"] = float(ks_stat)
        dim4["pit_ks_p"] = float(ks_p)
        # VaR 5 % temporal de cartera (T sesiones, retornos NETOS 1x + Cornish-Fisher + LR_cc)
        i05 = quantile_level_index(lv_list, 0.05)
        i50 = quantile_level_index(lv_list, 0.50)
        i95 = quantile_level_index(lv_list, 0.95)
        if i05 is not None:
            q05 = q[:, i05]
            q50 = q[:, i50] if i50 is not None else p_arr
            q95 = q[:, i95] if i95 is not None else None
            var_diag: dict[str, Any] = {}
            port_viol, port_excess_list, resolved_cov_mode = _compute_portfolio_var05_backtest(
                y_arr=y_pnl,
                q05=q05,
                q50=q50,
                q95=q95,
                w_all=w_all,
                bounds=bounds,
                exposures=exposures,
                factor_cov=factor_cov,
                var_cov_mode=var_cov_mode,
                var_ewma_decay=float(var_ewma_decay),
                session_costs=c_arr,
                tail_adjust=True,
                target_valid=tv_mask,
                diagnostics=var_diag,
            )
            kup = kupiec_pof_test(port_viol, 0.05)
            chr_t = christoffersen_independence_test(port_viol)
            cc_t = christoffersen_conditional_coverage_test(port_viol, 0.05)
            n_viol = int(kup["n_violations"])
            dim4["var05_rate"] = float(kup["rate"]) if kup["testable"] >= 0.5 else float("nan")
            dim4["var05_n_obs"] = len(port_viol)
            dim4["var05_n_violations"] = n_viol
            dim4["var05_n_risk_bearing_sessions"] = int(var_diag["n_risk_bearing_sessions"])
            dim4["var05_n_cash_sessions"] = int(var_diag["n_cash_sessions"])
            dim4["var05_n_unresolved_sessions"] = int(var_diag["n_unresolved_sessions"])
            dim4["var05_cov_mode"] = resolved_cov_mode
            dim4["asset_var05_rate"] = float(
                np.mean(y_sc < (q05[sc_idx] if sc_idx is not None else q05))
            )
            # Unrounded FP64 statistics, integer transitions, testability and exact decision.
            dim4["kupiec_var05_p"] = float(kup["p_value"])
            dim4["christoffersen_var05_p"] = float(chr_t["p_value"])
            dim4["var05_cc_p"] = float(cc_t["p_value"])
            dim4["var05_kupiec_testable"] = bool(kup["testable"] >= 0.5)
            dim4["var05_chr_testable"] = bool(chr_t["testable"] >= 0.5)
            dim4["var05_cc_testable"] = bool(cc_t["testable"] >= 0.5)
            dim4["var05_n00"] = int(cc_t["n00"])
            dim4["var05_n01"] = int(cc_t["n01"])
            dim4["var05_n10"] = int(cc_t["n10"])
            dim4["var05_n11"] = int(cc_t["n11"])
            dim4["var05_calibration_pass"] = bool(cc_t["passed"] >= 0.5)
            dim4["var05_cc_pass"] = bool(cc_t["passed"] >= 0.5)
            dim4["cvar05_excess_bps"] = (
                float(np.mean(port_excess_list)) * 1e4 if port_excess_list else 0.0
            )
    if probabilities is not None:
        pr = validate_probabilities(probabilities, context="evaluate_granular_six_dimensions")
        dim4["prob_up_source"] = "supplied"
    else:
        # P1: strictly causal sign-preserving fallback (no full-slice mean/std peeking).
        pr = causal_probability_fallback(p_arr, bounds)
        dim4["prob_up_source"] = "causal_fallback"
    pr_sc = pr[sc_idx] if sc_idx is not None else pr
    yb = (y_sc > 0.0).astype(np.float64)
    dim4["brier"] = float(np.mean((pr_sc - yb) ** 2))
    dim4["log_loss"] = float(-np.mean(yb * np.log(pr_sc) + (1.0 - yb) * np.log(1.0 - pr_sc)))
    bins = np.clip((pr_sc * 10).astype(np.int64), 0, 9)
    ece = 0.0
    mce = 0.0
    for b_i in range(10):
        m = bins == b_i
        if m.any():
            gap = abs(float(pr_sc[m].mean()) - float(yb[m].mean()))
            ece += float(m.mean()) * gap
            mce = max(mce, gap)
    dim4["ece"] = ece
    dim4["mce"] = mce

    # --- DIM 5: Autopsia causal del error ---
    tot_var = max(float(np.var(err)), 1e-12)
    if exp_sc is not None:
        err_neut = fn.neutralize_sessions(err, exp_sc, sc_bounds, ridge_lambda=0.1, gamma=1.0)
        idio_var = float(np.var(err_neut))
        fac_share = float(np.clip(1.0 - idio_var / tot_var, 0.0, 1.0))
    else:
        idio_var = tot_var
        fac_share = 0.0
    dim5: dict[str, object] = dict(
        total_error_std_bps=math.sqrt(tot_var) * 1e4,
        idio_error_std_bps=math.sqrt(max(idio_var, 0.0)) * 1e4,
        factor_var_share=fac_share,
    )
    if loop_diagnostics:
        dim5.update(loop_diagnostics)

    # --- DIM 6: Economía real con Almgren-Chriss, MDD compuesto, CVaR negativo, DSR y PBO ---
    ppy = max(float(eff_ppy), 1.0)

    def _sr(r_s: np.ndarray) -> float:
        sd = float(np.std(r_s, ddof=1)) if len(r_s) > 1 else 0.0
        return float(np.mean(r_s) / sd * math.sqrt(ppy)) if sd > 1e-12 else 0.0

    net1 = g_arr - c_arr
    net2 = g_arr - 2.0 * c_arr
    net3 = g_arr - 3.0 * c_arr

    # MDD compuesto unificado: riqueza exacta log1p/expm1 con insolvencia explícita en r <= -1
    # (sin recorte silencioso a -95 %), consistente con CAGR/Calmar y el auditor maestro.
    ws1 = wealth_curve_stats(net1, ppy)
    dd_comp1 = np.asarray(ws1["drawdown_curve"], dtype=np.float64)
    max_dd = float(ws1["max_drawdown"])
    ws2 = wealth_curve_stats(net2, ppy)
    max_dd_2x = float(ws2["max_drawdown"])

    eq_add = np.cumsum(net1)
    peak_add = np.maximum.accumulate(np.r_[0.0, eq_add])[1:]
    dd_add = peak_add - eq_add
    max_dd_add = float(dd_add.max()) if len(dd_add) else 0.0

    cagr_1x = float(ws1["cagr"])
    ulcer_index = float(math.sqrt(float(np.mean(dd_comp1[1:] ** 2)))) if len(net1) else 0.0
    down_ms = float(np.mean(np.minimum(net1, 0.0) ** 2)) if len(net1) else 0.0
    sortino = (
        float(np.mean(net1) / math.sqrt(down_ms) * math.sqrt(ppy)) if down_ms > 1e-15 else _sr(net1)
    )
    pos_sum = float(np.sum(np.maximum(net1, 0.0)))
    neg_sum = float(np.sum(np.maximum(-net1, 0.0)))
    omega_ratio = min(pos_sum / max(neg_sum, 1e-12), 100.0) if neg_sum > 1e-12 else 10.0
    if len(net1) >= 2:
        p95_r = float(np.percentile(net1, 95))
        p05_r = abs(float(np.percentile(net1, 5)))
        tail_ratio = min(max(p95_r, 0.0) / max(p05_r, 1e-12), 100.0) if p05_r > 1e-12 else 10.0
    else:
        tail_ratio = 1.0
    if len(net1) >= 1:
        # Convención unificada Expected Shortfall (negativo = pérdida en cola izquierda 5 %)
        sorted_n1 = np.sort(net1)
        k95 = max(1, int(math.ceil(0.05 * len(sorted_n1))))
        cvar_95_1x = float(np.mean(sorted_n1[:k95]))
    else:
        cvar_95_1x = 0.0
    breakeven = float(np.mean(g_arr) / max(float(np.mean(to_arr)), 1e-8)) * 1e4

    # Capacidad exacta: separa coste lineal fijo (c_lin) de impacto sqrt(AUM) (c_imp) + tope ADV,
    # usando la AUM efectiva por sesión (p. ej. $10M en sesiones crypto-only bajo brazo US).
    eff_cap_aum_musd = float(np.mean(sess_aums_musd)) if sess_aums_musd else eff_aum_musd
    mean_g = max(float(np.mean(g_arr)), 0.0)
    mean_c_lin = float(np.mean(c_lin_arr)) if len(c_lin_arr) else 0.0
    mean_c_imp = float(np.mean(c_imp_arr)) if len(c_imp_arr) else 0.0
    mean_c_tot = float(np.mean(c_arr)) if len(c_arr) else 0.0
    alpha_headroom = max(0.5 * mean_g - mean_c_lin, 0.0)
    cap_alpha_musd = (
        float(eff_cap_aum_musd * ((alpha_headroom / max(mean_c_imp, 1e-12)) ** 2))
        if alpha_headroom > 0.0
        else 0.0
    )
    mean_max_part = float(np.mean(mp_arr)) if len(mp_arr) else 0.0
    cap_adv_musd = (
        float(eff_cap_aum_musd * (max_adv_participation / mean_max_part))
        if mean_max_part > 1e-12
        else 1e5
    )
    cap_musd = min(cap_alpha_musd, cap_adv_musd, 1e5)
    safety_margin = float(mean_g / max(mean_c_tot, 1e-12)) if mean_g > 0.0 else 0.0

    # DSR empírico + CSCV PBO purgado/embargado cuando se aporta matriz de ensayos
    pbo_val: float | None = None
    eff_trial_sharpes = trial_sharpes
    eff_trial_annualized = bool(trial_sharpes_annualized)
    if trial_returns_matrix is not None:
        mat_t = np.asarray(trial_returns_matrix, dtype=np.float64)
        pbo_val = float(cscv_pbo(mat_t)["pbo"])
        if eff_trial_sharpes is None and sr_std is None and sr_var is None and mat_t.ndim == 2:
            col_fin = np.all(np.isfinite(mat_t), axis=0)
            col_sd = np.where(
                col_fin, np.std(np.where(col_fin[None, :], mat_t, 0.0), axis=0, ddof=1), 0.0
            )
            valid_cols = col_fin & (col_sd > 1e-12)
            if int(np.sum(valid_cols)) >= 2:
                eff_trial_sharpes = np.mean(mat_t[:, valid_cols], axis=0) / col_sd[valid_cols]
                # P1 guard: internally derived trial Sharpes are SESSION units; the caller's
                # `trial_sharpes_annualized` flag only describes caller-supplied Sharpes and must
                # never divide these by sqrt(P) a second time.
                eff_trial_annualized = False

    dsr_out = deflated_sharpe_ratio(
        net1,
        n_trials=n_trials,
        periods_per_year=ppy,
        trial_sharpes=eff_trial_sharpes,
        trial_sharpes_annualized=eff_trial_annualized,
        sr_std=sr_std,
        sr_var=sr_var,
    )

    calmar_1x: float | None = (
        float(cagr_1x / max_dd)
        if (max_dd > 1e-12 and math.isfinite(cagr_1x) and math.isfinite(cagr_1x / max_dd))
        else None
    )

    dim6 = dict(
        gross_mean_bps=float(np.mean(g_arr)) * 1e4,
        gross_sharpe=_sr(g_arr),
        net_sharpe_1x=_sr(net1),
        net_sharpe_2x=_sr(net2),
        net_sharpe_3x=_sr(net3),
        sortino_1x=sortino,
        cagr_1x=cagr_1x,
        max_drawdown_1x=max_dd,
        max_drawdown_2x=max_dd_2x,
        max_drawdown_additive_1x=max_dd_add,
        calmar_1x=calmar_1x,
        insolvent_1x=bool(float(ws1["insolvent"]) >= 0.5),
        dsr_sr_std_used=float(dsr_out["sr_std_used"]),
        dsr_trial_sharpes_annualized=bool(eff_trial_annualized),
        omega_ratio=omega_ratio,
        ulcer_index=ulcer_index,
        tail_ratio=tail_ratio,
        cvar_95_1x=cvar_95_1x,
        cvar_95_loss_1x=-cvar_95_1x,
        turnover_mean=float(np.mean(to_arr)),
        exited_turnover_mean=float(np.mean(ex_to_arr)),
        linear_cost_bps=mean_c_lin * 1e4,
        impact_cost_bps=mean_c_imp * 1e4,
        safety_margin=safety_margin,
        breakeven_bps=breakeven,
        capacity_alpha_musd=min(cap_alpha_musd, 1e5),
        capacity_adv_cap_musd=min(cap_adv_musd, 1e5),
        capacity_musd=cap_musd,
        dsr=dsr_out["dsr"],
        n_trials=int(dsr_out["n_trials_effective"]),
        pbo=pbo_val,
        execution_mode=execution_mode,
        market=mkt_u,
        periods_per_year=ppy,
        aum_musd=eff_aum_musd,
        spread_bps=eff_spread_bps,
        impact_eta=eff_impact_eta,
        cn_stamp_tax_bps_cost=float(np.mean(c_stamp_arr)) * 1e4,
        cn_limit_lock_rate=float(np.mean(limit_lock_rates)) if limit_lock_rates else 0.0,
        cn_t1_violation=bool(mkt_u == "CN" and execution_mode == "open_to_close_200pct"),
        survivorship_disclosure=survivorship_disclosure or DEFAULT_SURVIVORSHIP_DISCLOSURE,
    )

    return dict(
        dim1_value=dim1,
        dim2_ranking=dim2,
        dim3_trend=dim3,
        dim4_uncertainty=dim4,
        dim5_error_autopsy=dim5,
        dim6_economics=dim6,
    )


def evaluate_liquid_top_third_stratification(
    *,
    y: np.ndarray,
    pred: np.ndarray,
    bounds: list[tuple[int, int]],
    liquidity: np.ndarray,
    top_fraction: float = 1.0 / 3.0,
    quantiles: np.ndarray | None = None,
    probabilities: np.ndarray | None = None,
    volatility: np.ndarray | None = None,
    exposures: np.ndarray | None = None,
    asset_ids: np.ndarray | None = None,
    **eval_kwargs: Any,
) -> dict[str, object]:
    """Evalúa el tercio más líquido de cada sesión para co-validar sesgo de supervivencia."""
    if not (0.0 < float(top_fraction) <= 1.0):
        raise ValueError("top_fraction debe pertenecer a (0, 1]")
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(pred, dtype=np.float64)
    adv_usd = _normalize_adv_usd(liquidity, len(y_arr), bounds)

    keep_idx: list[int] = []
    new_bounds: list[tuple[int, int]] = []
    cursor = 0
    for lo, hi in bounds:
        m = hi - lo
        if m <= 0:
            continue
        k_top = max(1, int(math.ceil(m * float(top_fraction))))
        order = np.argsort(adv_usd[lo:hi], kind="stable")
        chosen = np.sort(order[-k_top:]) + lo
        keep_idx.extend(chosen.tolist())
        new_bounds.append((cursor, cursor + len(chosen)))
        cursor += len(chosen)

    idx = np.asarray(keep_idx, dtype=np.int64)
    sliced_kw = dict(eval_kwargs)
    for mask_key in ("target_valid", "investable", "is_crypto"):
        if mask_key in sliced_kw and sliced_kw[mask_key] is not None:
            full_mask = validate_bool_mask(
                sliced_kw[mask_key],
                len(y_arr),
                name=f"evaluate_liquid_top_third_stratification:{mask_key}",
            )
            sliced_kw[mask_key] = full_mask[idx]
    if "portfolio_weights" in sliced_kw and sliced_kw["portfolio_weights"] is not None:
        pw_raw = np.asarray(sliced_kw["portfolio_weights"])
        if pw_raw.shape[0] != len(y_arr):
            raise ValueError(
                f"evaluate_liquid_top_third_stratification: portfolio_weights length "
                f"{pw_raw.shape[0]} != {len(y_arr)} (fail-closed)"
            )
        sliced_kw["portfolio_weights"] = pw_raw[idx]
    rep = evaluate_granular_six_dimensions(
        y=y_arr[idx],
        pred=p_arr[idx],
        bounds=new_bounds,
        quantiles=None if quantiles is None else np.asarray(quantiles)[idx],
        probabilities=None if probabilities is None else np.asarray(probabilities)[idx],
        volatility=None if volatility is None else np.asarray(volatility)[idx],
        liquidity=adv_usd[idx],
        exposures=None if exposures is None else np.asarray(exposures)[idx],
        asset_ids=None if asset_ids is None else np.asarray(asset_ids)[idx],
        **sliced_kw,
    )
    return dict(
        **rep,
        selected_rows=len(idx),
        selected_fraction=float(len(idx) / max(len(y_arr), 1)),
    )
