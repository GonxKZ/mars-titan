"""Clean-room Zero-``arch`` Statistical Certification Engine V15 (pure NumPy/SciPy FP64).

Implements all Tier A statistical certification primitives (§13.2 #4–#5, §13.3 #4, §17.5.5)
with ZERO dependency on ``arch`` or ``statsmodels``:
- ``Lo (2002)`` signed multi-lag autocorrelation-adjusted Sharpe ratio (exact ``q-1``
  Bartlett kernel + truncated HAC alternative + ``LO_DENOM_DEGENERATE`` guard).
- Joint Newey-West HAC delta-method Sharpe standard error (reduces identically to Mertens
  (2002) non-normal SE when ``L = 0``).
- Exact ``DSR-EO`` (``1 - F_0(s^-)^M`` handling discrete probability atoms at ties/zero!)
  and ``DSR-LS`` (location-scale Gumbel with exact ``beta = sigma * sqrt(6) / pi``,
  ``mu_loc = mu - gamma_E * beta``, plus Bailey-Lopez de Prado non-normal effective trials).
- Clean-room deterministic Politis-Romano (1994) stationary bootstrap (``PCG64``).
- Studentized Hansen (2005) ``SPA`` (guaranteeing ``0 <= p_lower <= p_consistent <= p_upper <= 1``),
  White (2000) Reality Check (``RC``), Romano-Wolf (2005/2016) ``StepM`` (free of ``arch#862``
  & ``arch#871`` bugs), and dependent multivariate null bootstrap ``DSR``.
- ``WWZ26`` anytime-valid joint ``(VaR, ES)`` e-value sequential backtest (explicit ``gamma=0``
  precedence, fail-closed ``e < v`` rejection, exact boundary ``e == v``, non-overlapping
  realized maturity filter, and Shiryaev-Roberts multi-detector ``E-Detector``).
- Strictly positive shifted ``FZ0`` Fissler-Ziegel joint ``(VaR, ES)`` scoring rule
  (``c_0 = 1.0 - L_min => e_loss + c_0 >= v_loss + c_0 >= 1.0 > 0``) and exact analytical
  ``CRPS_mix`` with discrete ruin/recovery atom ``p_ruin``.
- Exact Acerbi-Tasche (2002) ES and exact discrete-atom Euler CVaR attribution.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
from scipy import integrate, stats

from mars_titan.v15.contracts.types import _fmt_safe_int
from mars_titan.v15.kernels.exact_numerics import neumaier_sum_fp64


def _as_unmasked_f64(val: object, name: str) -> np.ndarray:
    """Coerce ``val`` to float64 ndarray, rejecting MaskedArray and timedelta64/datetime64."""
    if isinstance(val, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray (masked entries forbidden)")
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be real numeric, got {type(val).__name__}")
    raw = np.asarray(val)
    if raw.dtype.kind in ("m", "M", "c", "U", "S", "V"):
        raise TypeError(f"{name} requires real numeric dtype, got {raw.dtype}")
    return np.asarray(raw, dtype=np.float64)


def _dyadic_col_scale_2d(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 0-ULP per-column power-of-2 prescaling returning ``(col_scale, arr_s)``.

    For each nonzero column, picks ``e = frexp(max_abs)[1] - 1 in [-1074, 1023]`` so
    ``col_scale = 2**e`` is always finite, ``arr_s = ldexp(arr, -e)`` lies in ``(-2, 2)``
    with 0 ULP rounding error, and ``arr_s * col_scale == arr`` bit-for-bit.
    """
    col_max = np.max(np.abs(arr), axis=0)
    nz = col_max > 0.0
    safe_max = np.where(nz, col_max, 1.0)
    _, raw_exp = np.frexp(safe_max)
    exp_s = np.where(nz, raw_exp - 1, 0).astype(np.int32)
    col_scale = np.where(nz, np.ldexp(1.0, exp_s), 0.0)
    arr_s = np.where(nz[None, :], np.ldexp(arr, -exp_s[None, :]), 0.0)
    return col_scale, arr_s


def _shifted_mean_and_centered_2d(arr_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact anchor-shifted column means & centered matrix via ``math.fsum``."""
    n_obs, n_cols = arr_s.shape
    means = np.empty(n_cols, dtype=np.float64)
    centered = np.empty_like(arr_s, dtype=np.float64)
    inv_n = float(n_obs)
    for m_col in range(n_cols):
        col = arr_s[:, m_col]
        anchor = float(col[0])
        sh = col - anchor
        dm = math.fsum(sh.tolist()) / inv_n
        means[m_col] = math.fsum([anchor, dm])
        centered[:, m_col] = sh - dm
    return means, centered


_HIGH_PREC_DEC_DIGITS: int = 160
_HIGH_PREC_DEC_EMAX: int = 999_999_999
_HIGH_PREC_DEC_EMIN: int = -999_999_999


def _fraction_to_decimal(fq: Fraction) -> Decimal:
    """Convert an exact ``Fraction`` to a 160-digit ``Decimal`` with extended exponent range."""
    with localcontext() as ctx:
        ctx.prec = _HIGH_PREC_DEC_DIGITS
        ctx.Emax = _HIGH_PREC_DEC_EMAX
        ctx.Emin = _HIGH_PREC_DEC_EMIN
        return Decimal(fq.numerator) / Decimal(fq.denominator)


def _decimal_to_fp64(val: Decimal) -> float:
    """Convert a high-precision ``Decimal`` to nearest binary64 float without false overflow."""
    try:
        return float(val)
    except OverflowError:
        return float("inf") if val >= 0 else float("-inf")


EULER_MASCHERONI: float = 0.5772156649015328606
CERT_MIN_BOOTSTRAP_REPLICATES: int = 10_000
CANONICAL_19Q_GRID: tuple[float, ...] = (
    0.01,
    0.025,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.975,
    0.99,
)


# ---------------------------------------------------------------------------
# Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoSharpeResult:
    """Result of Lo (2002) autocorrelation-adjusted Sharpe ratio computation."""

    sr_per_period: float
    sharpe_naive: float
    sharpe_lo: float
    eta_lo: float
    denom_lo: float
    sharpe_lo_hac: float
    eta_lo_hac: float
    hac_lags: int
    q: int
    autocorrelations: np.ndarray
    degenerate: bool
    flag: str


@dataclass(frozen=True)
class DSREOResult:
    """Exact order-statistic Deflated Sharpe Ratio (IID, left-limit CDF ``F_0(s^-)``)."""

    observed_sr: float
    n_trials: int
    f0_left: float
    dsr_eo: float
    p_value: float
    has_discrete_atoms: bool


@dataclass(frozen=True)
class DSRLSResult:
    """Location-scale ``DSR-LS`` approximation (explicitly labeled non-exact)."""

    observed_sr: float
    n_trials: int
    effective_trials: float
    sr_se: float
    mu_max_null: float
    sigma_max_null: float
    gumbel_mu_loc: float
    gumbel_beta: float
    dsr_ls: float
    p_value: float
    dsr_blp_classic: float
    sr_star_blp: float
    family: str
    is_approximation: bool = True


@dataclass(frozen=True)
class DependentDSRResult:
    """Dependent multivariate stationary-bootstrap DSR under ``H_0: E[r_m] = 0``."""

    observed_max_sr: float
    best_model_idx: int
    p_value: float
    dsr_boot: float
    n_bootstrap: int
    block_length: float
    studentized: bool
    certification_valid: bool = True
    is_asymptotic_only: bool = True


@dataclass(frozen=True)
class SPAResult:
    """Hansen (2005) Superior Predictive Ability test result."""

    statistic: float
    p_lower: float
    p_consistent: float
    p_upper: float
    best_model_idx: int
    studentized: bool
    n_bootstrap: int
    block_length: float
    model_stats: np.ndarray
    omega: np.ndarray


@dataclass(frozen=True)
class RealityCheckResult:
    """White (2000) Reality Check test result."""

    statistic: float
    p_value: float
    best_model_idx: int
    n_bootstrap: int
    block_length: float
    model_stats: np.ndarray


@dataclass(frozen=True)
class RomanoWolfResult:
    """Romano-Wolf (2005/2016) StepM FWER-controlling multiple test result."""

    statistics: np.ndarray
    adjusted_p_values: np.ndarray
    rejected: np.ndarray
    alpha: float
    n_steps: int
    studentized: bool
    n_bootstrap: int
    block_length: float


@dataclass(frozen=True)
class WWZ26BacktestResult:
    """Sequential anytime-valid joint ``(VaR, ES)`` e-process backtest result."""

    e_values: np.ndarray
    log_wealth: np.ndarray
    wealth: np.ndarray
    max_wealth: float
    final_wealth: float
    rejected: bool
    rejection_step: int | None
    delta: float
    n_active_bets: int
    n_skipped_overlap: int
    certification_valid: bool = True
    clock_enforced: bool = True
    diagnostic_threshold_crossed: bool = False
    gamma_mode: str = "internal_causal_grapa"


@dataclass(frozen=True)
class FZ0Result:
    """Strictly positive shifted Fissler-Ziegel ``FZ0`` joint ``(VaR, ES)`` loss."""

    losses: np.ndarray
    mean_loss: float
    shift_c0: float
    l_min: float
    min_shifted_es: float


# ---------------------------------------------------------------------------
# 1. Lo (2002) Signed Multi-Lag Autocorrelation-Adjusted Sharpe & Joint HAC SE
# ---------------------------------------------------------------------------


def lo_2002_eta_from_acf(
    acf: Sequence[float] | np.ndarray,
    q: int,
    *,
    eps_denom: float = 1e-12,
) -> tuple[float, float, bool]:
    """Compute exact Lo (2002) Eq. (20–21) scaling ``eta(q) = sqrt(q / D_Lo(q))`` from signed ACF.

    Args:
        acf: Signed autocorrelations ``[rho_1, rho_2, ..., rho_{q-1}]`` (length ``>= q - 1``).
        q: Aggregation horizon (e.g., ``12`` for monthly->annual, ``252`` for daily->annual).
        eps_denom: Degeneracy guard threshold for ``D_Lo``.

    Returns:
        ``(eta_lo, denom_lo, degenerate)``. Never uses ``abs(rho_k)`` and never clamps silently.
    """
    if q < 1:
        raise ValueError(f"q must be >= 1, got {q}")
    if q == 1:
        return 1.0, 1.0, False
    rho = _as_unmasked_f64(acf, "acf")
    if rho.ndim != 1 or rho.size < q - 1:
        raise ValueError(f"acf must be 1-D with at least q - 1 = {q - 1} lags, got {rho.shape}")

    terms = np.empty(q - 1, dtype=np.float64)
    for k in range(1, q):
        terms[k - 1] = 2.0 * (1.0 - float(k) / float(q)) * float(rho[k - 1])
    denom = 1.0 + float(neumaier_sum_fp64(terms))
    if not math.isfinite(denom) or denom <= eps_denom:
        return float("nan"), float(denom), True
    return math.sqrt(float(q) / denom), float(denom), False


def sample_autocorrelations_fp64(returns: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute exact signed sample autocorrelations ``rho_1 .. rho_{max_lag}`` in FP64.

    Uses the standard positive-definite divisor ``T`` (matching Lo 2002 & Newey-West).
    """
    r = _as_unmasked_f64(returns, "returns")
    if r.ndim != 1 or r.size < 2:
        raise ValueError("returns must be a 1-D array with at least 2 observations")
    if not np.isfinite(r).all():
        raise ValueError("returns contains non-finite values")
    n = r.size
    scale_r = float(np.max(np.abs(r)))
    k_max = max(0, min(int(max_lag), n - 1))
    acf = np.zeros(max(0, int(max_lag)), dtype=np.float64)
    if scale_r == 0.0 or k_max == 0:
        return acf
    # Exact 0-ULP dyadic prescaling + anchor shift keeps shifted (1e15) & tiny (2^-600) exact.
    _, exp_r = math.frexp(scale_r)
    r_s = np.ldexp(r, -exp_r)
    sh = r_s - float(r_s[0])
    dm = math.fsum(sh.tolist()) / float(n)
    c = sh - dm
    scale_c = float(np.max(np.abs(c)))
    if scale_c == 0.0:
        return acf
    _, exp_c = math.frexp(scale_c)
    u = np.ldexp(c, -exp_c)
    gamma0 = math.fsum((u * u).tolist())
    if gamma0 <= 0.0:
        return acf
    for k in range(1, k_max + 1):
        acf[k - 1] = math.fsum((u[k:] * u[:-k]).tolist()) / gamma0
    return acf


def lo_2002_sharpe(
    returns: np.ndarray,
    *,
    q: int = 252,
    rf_per_period: float = 0.0,
    ddof: int = 1,
    eps_denom: float = 1e-12,
) -> LoSharpeResult:
    """Compute Lo (2002) signed multi-lag autocorrelation-adjusted Sharpe ratio in FP64.

    Reports BOTH exact ``q - 1`` Lo (2002) and the Newey-West Bartlett-truncated HAC
    variant ``L = min(q - 1, floor(4 * (T / 100)^(2/9)))``. Preserves exact Sharpe sign
    and emits ``LO_DENOM_DEGENERATE`` if the denominator is non-positive.
    """
    r = _as_unmasked_f64(returns, "returns")
    if r.ndim != 1 or r.size < 3:
        raise ValueError("returns must be 1-D with at least 3 observations")
    if not np.isfinite(r).all():
        raise ValueError("returns contains non-finite values")
    if q < 1:
        raise ValueError(f"q must be >= 1, got {q}")

    rf = float(rf_per_period)
    if not math.isfinite(rf):
        raise ValueError(f"rf_per_period must be finite, got {rf_per_period}")
    with np.errstate(over="ignore"):
        excess = r - rf
    if not np.isfinite(excess).all():
        # Pass 11B P2-3: Scale-invariant half-difference prevents overflow on r=1e308, rf=-1e308.
        excess = 0.5 * r - 0.5 * rf
    # Exact 0-ULP dyadic frexp/ldexp prescaling + anchor shift + compensated math.fsum (S1-P1-05).
    ex_mag = float(np.max(np.abs(excess)))
    if ex_mag > 0.0:
        _, ex_exp = math.frexp(ex_mag)
        excess_u = np.ldexp(excess, -ex_exp)
    else:
        excess_u = np.zeros_like(excess)
    anchor = float(excess_u[0])
    shifted = excess_u - anchor
    mean_shift = math.fsum(shifted.tolist()) / float(excess_u.size)
    mu = math.fsum([anchor, mean_shift])
    dev = shifted - mean_shift
    dev_mag = float(np.max(np.abs(dev)))
    if dev_mag == 0.0 or excess_u.size <= ddof:
        sd = 0.0
    else:
        _, dev_exp = math.frexp(dev_mag)
        dev_s = np.ldexp(dev, -dev_exp)
        ss = math.fsum((dev_s * dev_s).tolist())
        sd = math.ldexp(math.sqrt(max(ss / float(excess_u.size - ddof), 0.0)), dev_exp)
    if sd <= 0.0:
        return LoSharpeResult(
            sr_per_period=0.0,
            sharpe_naive=0.0,
            sharpe_lo=0.0,
            eta_lo=math.sqrt(float(q)),
            denom_lo=1.0,
            sharpe_lo_hac=0.0,
            eta_lo_hac=math.sqrt(float(q)),
            hac_lags=0,
            q=int(q),
            autocorrelations=np.zeros(max(0, q - 1), dtype=np.float64),
            degenerate=True,
            flag="ZERO_VOLATILITY",
        )

    sr_1 = mu / sd
    sr_naive = math.sqrt(float(q)) * sr_1

    max_lag_exact = min(q - 1, r.size - 1)
    acf_full = sample_autocorrelations_fp64(excess_u, max(0, q - 1))
    # Exact Lo (2002) with available lags up to q - 1 (zero beyond T - 1).
    eta_lo, denom_lo, deg = lo_2002_eta_from_acf(acf_full, q, eps_denom=eps_denom)
    sr_lo = float("nan") if deg else eta_lo * sr_1

    # Newey-West / Bartlett truncated HAC alternative.
    hac_lags = (
        0
        if q == 1
        else min(max_lag_exact, max(1, int(math.floor(4.0 * ((r.size / 100.0) ** (2.0 / 9.0))))))
    )
    if hac_lags == 0:
        denom_hac = 1.0
    else:
        hac_terms = np.array(
            [
                2.0 * (1.0 - float(k) / float(hac_lags + 1)) * float(acf_full[k - 1])
                for k in range(1, hac_lags + 1)
            ],
            dtype=np.float64,
        )
        denom_hac = 1.0 + float(neumaier_sum_fp64(hac_terms))
    if denom_hac <= eps_denom:
        eta_hac = float("nan")
        sr_hac = float("nan")
    else:
        eta_hac = math.sqrt(float(q) / denom_hac)
        sr_hac = eta_hac * sr_1

    flag = "LO_DENOM_DEGENERATE" if deg else "OK"
    return LoSharpeResult(
        sr_per_period=sr_1,
        sharpe_naive=sr_naive,
        sharpe_lo=sr_lo,
        eta_lo=eta_lo,
        denom_lo=denom_lo,
        sharpe_lo_hac=sr_hac,
        eta_lo_hac=eta_hac,
        hac_lags=hac_lags,
        q=int(q),
        autocorrelations=acf_full,
        degenerate=deg,
        flag=flag,
    )


def sharpe_hac_se(
    returns: np.ndarray,
    *,
    lags: int | None = None,
    rf_per_period: float = 0.0,
    ddof: int = 1,
) -> float:
    """Joint Newey-West HAC standard error of the per-period Sharpe ratio (delta method).

    Computes the joint ``2x2`` Bartlett HAC covariance matrix of ``m_t = (e_t, e_t^2 - s^2)``.
    When ``lags == 0``, this reduces algebraically to Mertens (2002) / Bailey-Lopez de Prado:
    ``sqrt((1 - skew * SR + ((kurt - 1) / 4) * SR^2) / (T - ddof))``.
    """
    r = _as_unmasked_f64(returns, "returns")
    if r.ndim != 1 or r.size < 3:
        raise ValueError("returns must be 1-D with at least 3 observations")
    if not np.isfinite(r).all():
        raise ValueError("returns contains non-finite values")

    rf = float(rf_per_period)
    if not math.isfinite(rf):
        raise ValueError(f"rf_per_period must be finite, got {rf_per_period}")
    n = r.size
    with np.errstate(over="ignore"):
        ex = r - rf
    if not np.isfinite(ex).all():
        ex = 0.5 * r - 0.5 * rf
    scale_ex = float(np.max(np.abs(ex)))
    if scale_ex == 0.0:
        return 0.0
    # Exact 0-ULP dyadic prescaling + anchor shift keeps tiny (2^-600) & shifted (1e15) exact.
    _, exp_ex = math.frexp(scale_ex)
    ex_s = np.ldexp(ex, -exp_ex)
    anchor_ex = float(ex_s[0])
    sh_ex = ex_s - anchor_ex
    dm_ex = math.fsum(sh_ex.tolist()) / float(n)
    mu_s = math.fsum([anchor_ex, dm_ex])
    c_s = sh_ex - dm_ex
    scale_c = float(np.max(np.abs(c_s)))
    if scale_c == 0.0:
        return 0.0
    _, exp_c = math.frexp(scale_c)
    c = np.ldexp(c_s, -exp_c)
    mu_u = math.ldexp(mu_s, -exp_c)
    var_mle = math.fsum((c * c).tolist()) / float(n)
    if var_mle <= 0.0:
        return 0.0
    sd_mle = math.sqrt(var_mle)
    sr_mle = mu_u / sd_mle

    # Moment matrix M [T, 2]: (r_t - mu, (r_t - mu)^2 - sigma^2).
    m_mat = np.column_stack([c, c * c - var_mle])

    if lags is None:
        l_hac = max(0, min(n - 1, int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))))))
    else:
        if lags < 0:
            raise ValueError(f"lags must be >= 0, got {lags}")
        l_hac = min(int(lags), n - 1)

    omega = (m_mat.T @ m_mat) / float(n)
    for k in range(1, l_hac + 1):
        w_k = 1.0 - float(k) / float(l_hac + 1)
        gamma_k = (m_mat[k:].T @ m_mat[:-k]) / float(n)
        omega = omega + w_k * (gamma_k + gamma_k.T)

    # Gradient of g(mu, var) = mu / sqrt(var).
    grad = np.array([1.0 / sd_mle, -sr_mle / (2.0 * var_mle)], dtype=np.float64)
    asymp_var = float(grad @ omega @ grad)
    denom_n = float(max(1, n - ddof))
    return math.sqrt(max(asymp_var, 0.0) / denom_n)


# ---------------------------------------------------------------------------
# 2. DSR-EO (Exact IID Order Statistic with Discrete Atoms) & DSR-LS
# ---------------------------------------------------------------------------


def dsr_eo(
    observed_sr: float,
    n_trials: int,
    *,
    sr_se: float = 1.0,
    null_mean: float = 0.0,
    discrete_atoms: Sequence[tuple[float, float]] | None = None,
    null_cdf_left: Callable[[float], float] | None = None,
    null_sf_inclusive: Callable[[float], float] | None = None,
) -> DSREOResult:
    """Exact IID order-statistic Deflated Sharpe Ratio ``DSR-EO = F_0(s^-)^M``.

    Explicitly evaluates the **left-limit** CDF ``F_0(s^-) = P_{H_0}(S < s)`` AND the
    cancellation-free upper survival tail ``Q_0(s) = P_{H_0}(S >= s) = 1 - F_0(s^-)``
    directly via ``stats.norm.sf`` / ``stats.norm.logsf`` + ``math.log1p`` / ``math.expm1``
    so extreme-sigma tails (e.g., ``9 sigma``, ``p ~ 1.13e-19``) never round to ``0.0`` and
    discrete probability atoms at ties/zero yield exact inclusive tail probabilities.
    For ``M == 1``, applies zero multiple-testing penalty.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    s = float(observed_sr)
    if not math.isfinite(s):
        raise ValueError(f"observed_sr must be finite, got {observed_sr}")

    has_atoms = False
    log_q_underflow: float | None = None
    atom_mass_at_or_above = 0.0
    if null_cdf_left is not None:
        raw_cdf = float(null_cdf_left(s))
        if not (math.isfinite(raw_cdf) and 0.0 <= raw_cdf <= 1.0):
            raise ValueError(
                f"null_cdf_left(observed_sr) must be finite and in [0.0, 1.0], got {raw_cdf}"
            )
        f0_left = raw_cdf
        if null_sf_inclusive is not None:
            raw_sf = float(null_sf_inclusive(s))
            if not (math.isfinite(raw_sf) and 0.0 <= raw_sf <= 1.0):
                raise ValueError(
                    f"null_sf_inclusive(observed_sr) must be finite and in [0.0, 1.0], got {raw_sf}"
                )
            q_tail = raw_sf
        else:
            q_tail = max(0.0, 1.0 - f0_left)
        has_atoms = discrete_atoms is not None and len(discrete_atoms) > 0
    else:
        atom_total_q = Fraction(0)
        atom_below_q = Fraction(0)
        atom_above_q = Fraction(0)
        if discrete_atoms is not None and len(discrete_atoms) > 0:
            has_atoms = True
            for loc, prob in discrete_atoms:
                loc_f = float(loc)
                if not math.isfinite(loc_f):
                    raise ValueError(f"Invalid atom location (must be finite): {loc}")
                p_f = float(prob)
                if p_f < 0.0 or not math.isfinite(p_f):
                    raise ValueError(f"Invalid atom probability: {prob}")
                p_q = Fraction(p_f)
                atom_total_q += p_q
                if loc_f < s:  # Strict '<' gives exact left-limit F_0(s^-)!
                    atom_below_q += p_q
                else:
                    atom_above_q += p_q
            if atom_total_q > Fraction(1) + Fraction(1, 10**12):
                raise ValueError(f"Total discrete atom mass exceeds 1.0: {float(atom_total_q)}")
            if atom_total_q > Fraction(1):
                atom_total_q = Fraction(1)
        atom_mass_below = float(atom_below_q)
        atom_mass_at_or_above = float(atom_above_q)
        # Pass 9B P0-7: Exact rational continuous weight so 0.5 + nextafter(0.5, 0) preserves 2^-54!
        cont_weight_q = max(Fraction(0), Fraction(1) - atom_total_q)
        cont_weight = float(cont_weight_q)
        if cont_weight > 0.0:
            if sr_se <= 0.0 or not math.isfinite(sr_se):
                raise ValueError(f"sr_se must be positive when continuous mass > 0, got {sr_se}")
            # Pass 10B P1-8 & Pass 11B P1-4: Exact overflow- & subnormal-safe z_std via frexp/ldexp
            # when s - null_mean overflows (prevents 0.5 * 2^-1074 == 0.0 ZeroDivisionError!).
            mu0_f = float(null_mean)
            if not math.isfinite(mu0_f):
                raise ValueError(f"null_mean must be finite, got {null_mean}")
            se_f = float(sr_se)
            diff_s = s - mu0_f
            if math.isfinite(diff_s):
                z_std = diff_s / se_f
            else:
                half_d = 0.5 * s - 0.5 * mu0_f
                m_hd, e_hd = math.frexp(half_d)
                m_se, e_se = math.frexp(se_f)
                try:
                    z_std = math.ldexp(m_hd / m_se, e_hd - e_se + 1)
                except OverflowError:
                    z_std = math.copysign(float("inf"), half_d)
            cont_cdf = float(stats.norm.cdf(z_std))
            # P1-11: ALWAYS compute log(w_cont) + logsf(z) in log-space BEFORE multiplying
            # w_cont * cont_sf, so tiny w_cont * subnormal cont_sf never underflows to 0.0!
            log_cont_weighted = math.log(cont_weight) + float(stats.norm.logsf(z_std))
            if atom_mass_at_or_above == 0.0 and log_cont_weighted < -37.0:
                log_q_underflow = log_cont_weighted
            cont_tail = math.exp(log_cont_weighted)
        else:
            cont_cdf = 0.0
            cont_tail = 0.0
        f0_left = min(max(atom_mass_below + cont_weight * cont_cdf, 0.0), 1.0)
        q_tail = min(max(atom_mass_at_or_above + cont_tail, 0.0), 1.0)

    m = int(n_trials)
    if log_q_underflow is not None:
        # Pure log-space extreme upper tail (atom_mass_at_or_above == 0 and Q_0 < 1e-16):
        # log1p(-Q_0) == -Q_0 to < 0.2 ULP, so M * log(F_0) == -exp(log(M) + log(Q_0))!
        # Use math.exp directly (no arbitrary -745 cutoff!) so representable IEEE-754
        # subnormals down to 2^-1074 (log_mq ~ -745.133, e.g. z=38.483 -> 5e-324) are exact!
        log_mq = math.log(float(m)) + log_q_underflow
        if log_mq < -36.8:
            p_val = math.exp(log_mq)
            dsr_val = 1.0 - p_val
        elif log_mq < 709.0:
            mq = math.exp(log_mq)
            dsr_val = math.exp(-mq)
            p_val = -math.expm1(-mq)
        else:
            dsr_val = 0.0
            p_val = 1.0
    elif m == 1:
        p_val = q_tail
        dsr_val = (1.0 - q_tail) if q_tail <= 0.5 else f0_left
    elif q_tail >= 1.0 or f0_left <= 0.0:
        dsr_val = 0.0
        p_val = 1.0
    elif q_tail == 0.0:
        dsr_val = 1.0
        p_val = 0.0
    elif q_tail <= 0.5:
        # Cancellation-free upper-tail log-survival arithmetic:
        # log(F_0(s^-)) = log1p(-Q_0(s)) preserves full 53-bit precision down to Q_0 ~ 1e-308!
        log_f0 = math.log1p(-q_tail)
        log_pow = float(m) * log_f0
        dsr_val = math.exp(log_pow)
        p_val = -math.expm1(log_pow)
    else:
        log_f0 = math.log(f0_left)
        log_pow = float(m) * log_f0
        dsr_val = math.exp(log_pow)
        p_val = -math.expm1(log_pow)

    return DSREOResult(
        observed_sr=s,
        n_trials=m,
        f0_left=f0_left,
        dsr_eo=min(max(dsr_val, 0.0), 1.0),
        p_value=min(max(p_val, 0.0), 1.0),
        has_discrete_atoms=has_atoms,
    )


def _standard_normal_max_moments(m_eff: float) -> tuple[float, float]:
    """Exact mean & std of ``max_{1..M} Z_m`` for ``Z_m ~ N(0, 1)`` via numerical quadrature."""
    m = float(m_eff)
    if m <= 1.0 + 1e-12:
        return 0.0, 1.0

    # Density of Y = max(Z_1..Z_M) is f_Y(y) = M * Phi(y)^{M-1} * phi(y).
    # Integrate via log-domain to prevent underflow for large M.
    def _pdf(y: float) -> float:
        log_cdf = float(stats.norm.logcdf(y))
        log_pdf = float(stats.norm.logpdf(y))
        val = math.log(m) + (m - 1.0) * log_cdf + log_pdf
        return math.exp(val) if val > -740.0 else 0.0

    # Center bracket around the mode sqrt(2 ln M).
    center = math.sqrt(2.0 * math.log(max(m, math.e)))
    lo = min(-8.0, center - 10.0)
    hi = max(8.0, center + 10.0)
    mu, _ = integrate.quad(lambda y: y * _pdf(y), lo, hi, epsabs=1e-11, epsrel=1e-10, limit=200)
    var, _ = integrate.quad(
        lambda y: ((y - mu) ** 2) * _pdf(y), lo, hi, epsabs=1e-11, epsrel=1e-10, limit=200
    )
    return float(mu), math.sqrt(max(float(var), 1e-15))


def effective_trials_from_correlation(corr_matrix: np.ndarray) -> float:
    """Participation-ratio effective number of independent trials ``(sum lam)^2 / sum lam^2``.

    Equals ``1.0`` when all strategies are perfectly correlated and ``M`` when orthogonal.
    Pass 13B P1-1: Strictly rejects non-finite entries and prescales before eigendecomposition
    and squaring so ``1e200 * I`` never overflows or emits ``RuntimeWarning``.
    """
    c = _as_unmasked_f64(corr_matrix, "corr_matrix")
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] < 1:
        raise ValueError(f"Expected square correlation matrix, got {c.shape}")
    if not np.isfinite(c).all():
        raise ValueError("corr_matrix contains non-finite values")
    c_sym = 0.5 * c + 0.5 * c.T
    c_scale = float(np.max(np.abs(c_sym)))
    if c_scale <= 0.0:
        return 1.0
    eigvals = np.maximum(np.linalg.eigvalsh(c_sym / c_scale), 0.0)
    ev_max = float(np.max(eigvals))
    if ev_max <= 0.0:
        return 1.0
    ev_u = eigvals / ev_max
    s1 = float(neumaier_sum_fp64(ev_u))
    s2 = float(neumaier_sum_fp64(ev_u * ev_u))
    if s2 <= 0.0:
        return 1.0
    m_eff = (s1 * s1) / s2
    if not math.isfinite(m_eff):
        raise ValueError(f"Non-finite effective trials computed from corr_matrix: {m_eff}")
    return float(min(max(m_eff, 1.0), float(c.shape[0])))


def dsr_ls(
    observed_sr: float,
    n_trials: int,
    *,
    n_obs: int,
    sr_std: float | None = None,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    family: str = "gumbel",
    effective_trials: float | None = None,
    corr_matrix: np.ndarray | None = None,
) -> DSRLSResult:
    """Location-scale ``DSR-LS`` approximation with exact Gumbel & Bailey-LdP non-normal SE.

    Uses exact Gumbel scale/location mapping (§13.2 #4):
    ``beta = sigma_max * sqrt(6) / pi`` and ``mu_loc = mu_max - gamma_E * beta``.
    Also reports classic Bailey & Lopez de Prado (2014) non-normal DSR for comparison.
    Explicitly flagged ``is_approximation=True`` (never replaces exact ``DSR-EO`` or
    dependent stationary bootstrap!).
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if n_obs < 3:
        raise ValueError(f"n_obs must be >= 3, got {n_obs}")
    if family not in ("gumbel", "normal"):
        raise ValueError(f"family must be 'gumbel' or 'normal', got {family!r}")

    s = float(observed_sr)
    skew_f = float(skew)
    kurt_f = float(kurtosis)
    if not (math.isfinite(s) and math.isfinite(skew_f) and math.isfinite(kurt_f)):
        raise ValueError("observed_sr, skew, and kurtosis must all be finite")
    if sr_std is not None:
        sr_std_f = float(sr_std)
        if not math.isfinite(sr_std_f) or sr_std_f < 0.0:
            raise ValueError(f"sr_std must be finite and >= 0.0 when provided, got {sr_std}")
    if effective_trials is not None:
        et_f = float(effective_trials)
        if not math.isfinite(et_f) or et_f < 1.0:
            raise ValueError(f"effective_trials must be finite and >= 1.0, got {effective_trials}")
        m_eff = min(et_f, float(n_trials))
    elif corr_matrix is not None:
        m_eff = min(effective_trials_from_correlation(corr_matrix), float(n_trials))
    else:
        m_eff = float(n_trials)

    # Non-normal per-period Sharpe SE (Mertens 2002 / Bailey & Lopez de Prado 2014).
    # Pass 13B P1-2: Evaluate exact unbounded rational Fraction var_num first so >80-digit
    # binary64 cancellations (e.g. s=20, sk=5*2^300, ku=2^300 -> -99; s=0.5, sk=1.25e199,
    # ku=1e200 -> 0.9375) NEVER suffer truncation sign flips or magnitude corruption!
    f_s = Fraction(s)
    f_sk = Fraction(skew_f)
    f_ku = Fraction(kurt_f)
    f_var = Fraction(1) - f_sk * f_s + (f_ku - Fraction(1)) * f_s * f_s / Fraction(4)
    if f_var <= 0:
        with localcontext() as ctx:
            ctx.prec = 20
            ctx.Emax = 10**9
            ctx.Emin = -(10**9)
            d_var_disp = Decimal(f_var.numerator) / Decimal(f_var.denominator)
            raise ValueError(
                f"Non-normal Sharpe variance numerator is non-positive ({d_var_disp:.6e}); "
                "check skewness/kurtosis consistency."
            )

    z_mu, z_sigma = _standard_normal_max_moments(m_eff)
    z_beta = z_sigma * math.sqrt(6.0) / math.pi
    z_mu_loc = z_mu - EULER_MASCHERONI * z_beta
    if m_eff <= 1.0 + 1e-12:
        blp_factor = 0.0
    else:
        q1 = float(stats.norm.ppf(1.0 - 1.0 / m_eff))
        q2 = float(stats.norm.ppf(1.0 - 1.0 / (m_eff * math.e)))
        blp_factor = (1.0 - EULER_MASCHERONI) * q1 + EULER_MASCHERONI * q2

    use_custom_std = sr_std is not None and float(sr_std) > 0.0
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.Emax = 10**9
        ctx.Emin = -(10**9)
        d_s = Decimal.from_float(s)
        d_var = Decimal(f_var.numerator) / Decimal(f_var.denominator)
        d_sr_se = (d_var / Decimal(n_obs - 1)).sqrt()
        d_trial_scale = Decimal.from_float(float(sr_std)) if use_custom_std else d_sr_se
        d_blp = Decimal.from_float(blp_factor)

        sr_se = float(d_sr_se)
        mu_max = float(d_trial_scale * Decimal.from_float(z_mu))
        sigma_max = float(d_trial_scale * Decimal.from_float(z_sigma))
        beta = float(d_trial_scale * Decimal.from_float(z_beta))
        mu_loc = float(d_trial_scale * Decimal.from_float(z_mu_loc))
        sr_star = float(d_trial_scale * d_blp)
        s_rel = float(d_s / d_trial_scale)
        z_blp = float((d_s - d_trial_scale * d_blp) / d_sr_se)

    if m_eff <= 1.0 + 1e-12:
        dsr_ls_val = float(stats.norm.cdf(s_rel))
        p_ls = float(stats.norm.sf(s_rel))
    elif family == "gumbel":
        z_g = (s_rel - z_mu_loc) / z_beta
        # CDF of Gumbel: exp(-exp(-z_g)); p-value = 1 - exp(-exp(-z_g)) = -expm1(-exp(-z_g)).
        if z_g > 700.0:
            dsr_ls_val, p_ls = 1.0, 0.0
        elif z_g < -50.0:
            dsr_ls_val, p_ls = 0.0, 1.0
        else:
            e_neg = math.exp(-z_g)
            dsr_ls_val = math.exp(-e_neg)
            p_ls = -math.expm1(-e_neg)
    else:
        z_norm = (s_rel - z_mu) / z_sigma
        dsr_ls_val = float(stats.norm.cdf(z_norm))
        p_ls = float(stats.norm.sf(z_norm))

    dsr_blp = float(stats.norm.cdf(z_blp))

    return DSRLSResult(
        observed_sr=s,
        n_trials=int(n_trials),
        effective_trials=m_eff,
        sr_se=sr_se,
        mu_max_null=mu_max,
        sigma_max_null=sigma_max,
        gumbel_mu_loc=mu_loc,
        gumbel_beta=beta,
        dsr_ls=min(max(dsr_ls_val, 0.0), 1.0),
        p_value=min(max(p_ls, 0.0), 1.0),
        dsr_blp_classic=dsr_blp,
        sr_star_blp=sr_star,
        family=family,
        is_approximation=True,
    )


# ---------------------------------------------------------------------------
# 3. Clean-Room Stationary Politis-Romano Bootstrap, Hansen SPA, White RC, StepM
# ---------------------------------------------------------------------------


def stationary_bootstrap_indices(
    n_obs: int,
    *,
    block_length: float,
    n_bootstrap: int,
    seed: int = 42,
) -> np.ndarray:
    """Generate deterministic Politis & Romano (1994) stationary bootstrap index matrix.

    Args:
        n_obs: Time series length ``T >= 2``.
        block_length: Expected geometric block length ``L >= 1.0`` (restart prob ``p = 1 / L``).
        n_bootstrap: Number of bootstrap replicates ``B >= 1``.
        seed: Deterministic integer seed for ``np.random.PCG64``.

    Returns:
        ``[B, T]`` int64 array of circular stationary bootstrap time indices in ``[0, T - 1]``.
    """
    if n_obs < 2:
        raise ValueError(f"n_obs must be >= 2, got {n_obs}")
    max_block_len = float(n_obs) / 2.0
    if block_length < 1.0 or not math.isfinite(block_length) or float(block_length) > max_block_len:
        raise ValueError(
            f"block_length must lie in [1.0, n_obs / 2.0 = {max_block_len}], got {block_length}"
        )
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")

    p_restart = 1.0 / float(block_length)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    idx = np.empty((n_bootstrap, n_obs), dtype=np.int64)

    chunk = 512
    for b0 in range(0, n_bootstrap, chunk):
        b1 = min(b0 + chunk, n_bootstrap)
        b_c = b1 - b0
        starts = rng.integers(0, n_obs, size=(b_c, n_obs), dtype=np.int64)
        if p_restart >= 1.0:
            idx[b0:b1] = starts
            continue
        restarts = rng.random(size=(b_c, n_obs)) < p_restart
        cur = starts[:, 0].copy()
        idx[b0:b1, 0] = cur
        for t in range(1, n_obs):
            cont = cur + 1
            cont = np.where(cont >= n_obs, 0, cont)
            cur = np.where(restarts[:, t], starts[:, t], cont)
            idx[b0:b1, t] = cur
    return idx


def politis_romano_variance(d: np.ndarray, block_length: float) -> np.ndarray:
    """Hansen (2005) Eq. (5) stationary-bootstrap consistent asymptotic variance ``omega^2``.

    For each column ``m`` of ``d`` (shape ``[T, M]``), computes:
    ``omega_m^2 = gamma_0 + 2 * sum_{k=1}^{T-1} kappa(T, k) * gamma_k``
    where ``kappa(T, k) = ((T - k)/T)*(1 - p)^k + (k/T)*(1 - p)^{T - k}`` with ``p = 1/L``.
    Uses shift-by-first-element and scale-safe normalization to avoid overflow/underflow.
    """
    arr = _as_unmasked_f64(d, "d")
    if arr.ndim == 1:
        arr = arr[:, None]
    n_obs, n_cols = arr.shape
    p = min(max(1.0 / float(block_length), 0.0), 1.0)
    q = 1.0 - p

    # Exact 0-ULP dyadic prescaling + shift-by-first-row per column (S1-P1-05).
    s_norm = np.zeros_like(arr, dtype=np.float64)
    exp_tot = np.zeros(n_cols, dtype=np.int64)
    nonzero = np.zeros(n_cols, dtype=np.bool_)
    for m_col in range(n_cols):
        col = arr[:, m_col]
        cm = float(np.max(np.abs(col)))
        if cm == 0.0:
            continue
        _, e1 = math.frexp(cm)
        u_col = np.ldexp(col, -e1)
        sh_u = u_col - float(u_col[0])
        cs_u = float(np.max(np.abs(sh_u)))
        if cs_u > 0.0:
            _, e2 = math.frexp(cs_u)
            nonzero[m_col] = True
            exp_tot[m_col] = e1 + e2
            s_norm[:, m_col] = np.ldexp(sh_u, -e2)

    s_mean = np.array(
        [math.fsum(s_norm[:, m_col].tolist()) / float(n_obs) for m_col in range(n_cols)],
        dtype=np.float64,
    )
    c = s_norm - s_mean[None, :]
    omega2_s = np.array(
        [math.fsum((c[:, m_col] * c[:, m_col]).tolist()) / float(n_obs) for m_col in range(n_cols)],
        dtype=np.float64,
    )

    if q > 0.0 and n_obs > 1:
        k_arr = np.arange(1, n_obs, dtype=np.float64)
        # Exact Hansen (2005) Eq. (5) kernel weights.
        kappa = ((n_obs - k_arr) / n_obs) * (q**k_arr) + (k_arr / n_obs) * (q ** (n_obs - k_arr))
        active_ks = np.nonzero(kappa > 1e-15)[0]
        for idx_k in active_ks:
            k = int(idx_k) + 1
            gamma_k = np.sum(c[k:] * c[:-k], axis=0) / float(n_obs)
            omega2_s = omega2_s + 2.0 * float(kappa[idx_k]) * gamma_k

    omega2_s = np.maximum(omega2_s, 0.0)
    # Overflow-safe dyadic exponent rescaling ([0, 2^512, 0, 0] -> 3*2^1020; [M, -M] -> +inf)!
    omega2 = np.zeros(n_cols, dtype=np.float64)
    for m_col in range(n_cols):
        if nonzero[m_col] and omega2_s[m_col] > 0.0:
            m_o, e_o = math.frexp(float(omega2_s[m_col]))
            try:
                omega2[m_col] = math.ldexp(m_o, e_o + 2 * int(exp_tot[m_col]))
            except OverflowError:
                omega2[m_col] = float("inf")
    return omega2.reshape((n_cols,))


def _scale_free_omega_and_mean(
    arr: np.ndarray, block_length: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(col_scale, arr_s, d_bar_s, omega_s, d_bar, omega)`` completely scale-invariant.

    Uses exact 0-ULP power-of-2 prescaling (``frexp``/``ldexp``) and anchor-shifted ``math.fsum``
    so both tiny scales (``+-2**-60``) and large-offset series (``1e15 + [-2..2]``) retain full
    FP64 precision (S1-P1-05).
    """
    col_scale, arr_s = _dyadic_col_scale_2d(arr)
    d_bar_s, _ = _shifted_mean_and_centered_2d(arr_s)
    omega_s = np.sqrt(politis_romano_variance(arr_s, block_length))
    # A column is constant iff its scaled range is strictly 0 (arr_s in (-2, 2), no ptp overflow).
    non_const = np.ptp(arr_s, axis=0) > 0.0
    omega_s = np.where(non_const, omega_s, 0.0)
    with np.errstate(over="ignore"):
        d_bar = d_bar_s * col_scale
        omega = omega_s * col_scale
    return col_scale, arr_s, d_bar_s, omega_s, d_bar, omega


def _me_prod(
    vals_s: np.ndarray, col_scale: np.ndarray, sqrt_t: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact overflow/underflow-free ``(m, e)`` representation of ``sqrt_t * vals_s * col_scale``.

    Pass 11B P0-3: Keeps unstudentized bootstrap statistics in exact normalized ``m * 2**e``
    with unbounded ``int64`` exponents (``0.5 <= |m| < 1.0`` for nonzero values, ``(0.0, 0)``
    for zero), eliminating both ``+inf`` saturation on ``[DBL_MAX]*60 + [-DBL_MAX]*40`` and
    ``0.0`` underflow on ``[2**-1074]*51 + [-2**-1074]*49``!
    """
    m_v, e_v = np.frexp(vals_s)
    m_s, e_s = np.frexp(col_scale)
    m_t, e_t = math.frexp(float(sqrt_t))
    e_v64 = e_v.astype(np.int64)
    e_s64 = e_s.astype(np.int64)
    if vals_s.ndim == 2:
        m_s = m_s[None, :]
        e_s64 = e_s64[None, :]
    nz = (m_v != 0.0) & (m_s != 0.0) & (m_t != 0.0)
    m_raw = (m_v * m_s) * m_t
    m_norm, e_norm = np.frexp(m_raw)
    e_tot = e_v64 + e_s64 + np.int64(e_t) + e_norm.astype(np.int64)
    return np.where(nz, m_norm, 0.0), np.where(nz, e_tot, np.int64(0))


def _me_ge(
    m1: np.ndarray, e1: np.ndarray, m2: np.ndarray | float, e2: np.ndarray | int
) -> np.ndarray:
    """Exact vectorized ``(m1 * 2**e1) >= (m2 * 2**e2)`` for canonical ``(m, e)`` pairs."""
    s1 = np.sign(m1)
    s2 = np.sign(m2)
    same_pos = (s1 > 0.0) & (s2 > 0.0)
    same_neg = (s1 < 0.0) & (s2 < 0.0)
    both_zero = (s1 == 0.0) & (s2 == 0.0)
    pos_ge = (e1 > e2) | ((e1 == e2) & (m1 >= m2))
    neg_ge = (e1 < e2) | ((e1 == e2) & (m1 >= m2))
    return (s1 > s2) | both_zero | (same_pos & pos_ge) | (same_neg & neg_ge)


def _me_near_tie(
    m1: np.ndarray, e1: np.ndarray, m2: float, e2: int, rel_tol: float = 1e-11
) -> np.ndarray:
    """Return boolean mask of ``(m1, e1)`` entries within ``rel_tol`` of canonical ``(m2, e2)``."""
    if m2 == 0.0:
        return m1 == 0.0
    same_sign = (m1 > 0.0) if m2 > 0.0 else (m1 < 0.0)
    e2_i = np.int64(e2)
    close_exp = same_sign & (np.abs(e1 - e2_i) <= 1)
    if not bool(np.any(close_exp)):
        return close_exp
    out = np.zeros(m1.shape, dtype=np.bool_)
    idx = np.flatnonzero(close_exp)
    em = np.maximum(e1[idx], e2_i)
    a = np.ldexp(m1[idx], (e1[idx] - em).astype(np.int32))
    b = np.ldexp(m2, (e2_i - em).astype(np.int32))
    denom = np.maximum(np.abs(a), np.abs(b))
    out[idx] = np.abs(a - b) <= rel_tol * denom
    return out


class _LazyExactColCache:
    """Lazily constructed exact ``Fraction`` cache used ONLY to break near-ties (0 ULP drift)."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr
        self._n_obs = int(arr.shape[0])
        self._cols: dict[int, list[Fraction]] = {}
        self._means: dict[int, Fraction] = {}

    def col(self, m: int) -> list[Fraction]:
        c = self._cols.get(m)
        if c is None:
            c = [Fraction(float(v)) for v in self._arr[:, m].tolist()]
            self._cols[m] = c
        return c

    def mean(self, m: int) -> Fraction:
        mu = self._means.get(m)
        if mu is None:
            mu = sum(self.col(m), Fraction(0)) / self._n_obs
            self._means[m] = mu
        return mu

    def boot_mean(self, m: int, row_idx: np.ndarray) -> Fraction:
        c = self.col(m)
        return sum((c[int(i)] for i in row_idx.tolist()), Fraction(0)) / self._n_obs


def _me_max_pair(
    m1: np.ndarray, e1: np.ndarray, m2: np.ndarray, e2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact elementwise max of two canonical ``(m, e)`` arrays."""
    use1 = _me_ge(m1, e1, m2, e2)
    return np.where(use1, m1, m2), np.where(use1, e1, e2)


def _me_max_zero(m: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact elementwise ``max(0.0, m * 2**e)``."""
    pos = m > 0.0
    return np.where(pos, m, 0.0), np.where(pos, e, np.int64(0))


def _me_max_axis1(m2d: np.ndarray, e2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact row-wise maximum over axis 1 for ``[B, M]`` canonical ``(m, e)`` arrays."""
    best_m = m2d[:, 0].copy()
    best_e = e2d[:, 0].copy()
    for j in range(1, int(m2d.shape[1])):
        best_m, best_e = _me_max_pair(best_m, best_e, m2d[:, j], e2d[:, j])
    return best_m, best_e


def _me_suffix_max_axis1(m2d: np.ndarray, e2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact reverse suffix maximum ``max_{k >= j}`` along axis 1 for ``[B, M]`` ``(m, e)``."""
    suf_m = m2d.copy()
    suf_e = e2d.copy()
    for j in range(int(m2d.shape[1]) - 2, -1, -1):
        suf_m[:, j], suf_e[:, j] = _me_max_pair(
            suf_m[:, j], suf_e[:, j], suf_m[:, j + 1], suf_e[:, j + 1]
        )
    return suf_m, suf_e


def _me_sort_key_scalar(m_val: float, e_val: int) -> tuple[int, int, float]:
    """Total-order sort key matching exact real value of canonical ``(m_val, e_val)``."""
    if m_val > 0.0:
        return (1, int(e_val), float(m_val))
    if m_val < 0.0:
        return (-1, -int(e_val), float(m_val))
    return (0, 0, 0.0)


def _me_argmax_1d(m1d: np.ndarray, e1d: np.ndarray) -> int:
    """Stable argmax (lowest index breaks ties) over 1-D canonical ``(m, e)``."""
    n_m = int(m1d.shape[0])
    return max(range(n_m), key=lambda j: (_me_sort_key_scalar(float(m1d[j]), int(e1d[j])), -j))


def _me_argsort_desc_1d(m1d: np.ndarray, e1d: np.ndarray) -> np.ndarray:
    """Stable descending argsort (lowest index breaks ties) over 1-D canonical ``(m, e)``."""
    n_m = int(m1d.shape[0])
    order = sorted(
        range(n_m),
        key=lambda j: (_me_sort_key_scalar(float(m1d[j]), int(e1d[j])), -j),
        reverse=True,
    )
    return np.asarray(order, dtype=np.int64)


def _me_to_fp64(m: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Convert canonical ``(m, e)`` to binary64 ONLY for display fields (never comparisons!)."""
    with np.errstate(over="ignore", under="ignore"):
        e_clip = np.clip(e, -2000, 2000).astype(np.int32)
        return np.where(m != 0.0, np.ldexp(m, e_clip), 0.0)


def _validate_perf_matrix(d: np.ndarray) -> np.ndarray:
    arr = _as_unmasked_f64(d, "d")
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 1:
        raise ValueError(f"Expected 2-D performance matrix [T>=3, M>=1], got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Performance matrix contains non-finite values")
    return arr


def hansen_spa_test(
    d: np.ndarray,
    *,
    block_length: float = 5.0,
    n_bootstrap: int = 2000,
    seed: int = 42,
    studentized: bool = True,
) -> SPAResult:
    """Clean-room Hansen (2005) Superior Predictive Ability (``SPA``) test.

    Tests ``H_0: max_{m=1..M} E[d_{t,m}] <= 0`` (no model outperforms the benchmark) vs
    ``H_1: exists m, E[d_{t,m}] > 0`` using stationary Politis-Romano bootstrap.

    Guarantees ``0 <= p_lower <= p_consistent <= p_upper <= 1`` across every replicate and
    exact scale invariance across arbitrary return magnitudes (``2**-1074`` to ``DBL_MAX``).
    """
    arr = _validate_perf_matrix(d)
    n_obs, _ = arr.shape
    sqrt_t = math.sqrt(float(n_obs))

    col_scale, arr_s, d_bar_s, omega_s, d_bar, omega = _scale_free_omega_and_mean(arr, block_length)

    if studentized:
        valid_om = omega_s > 0.0
        denom_s = np.where(valid_om, omega_s, 1.0)
        # Constant zero-variance column: stat = 0 if d_bar_s <= 0 else +inf.
        t_models = np.where(
            valid_om,
            sqrt_t * d_bar_s / denom_s,
            np.where(d_bar_s > 0.0, np.inf, 0.0),
        )
        best_idx = int(np.argmax(t_models))
        t_obs = max(0.0, float(t_models[best_idx]))
        obs_m_s = 0.0
        obs_e_s = 0
    else:
        denom_s = np.ones_like(omega_s)
        valid_om = np.ones_like(omega_s, dtype=np.bool_)
        # Pass 11B P0-3: Exact (m, e) representation for ALL unstudentized comparisons!
        obs_m_vec, obs_e_vec = _me_prod(d_bar_s, col_scale, sqrt_t)
        best_idx = _me_argmax_1d(obs_m_vec, obs_e_vec)
        if float(obs_m_vec[best_idx]) > 0.0:
            obs_m_s = float(obs_m_vec[best_idx])
            obs_e_s = int(obs_e_vec[best_idx])
        else:
            obs_m_s = 0.0
            obs_e_s = 0
        t_models = _me_to_fp64(obs_m_vec, obs_e_vec)
        t_obs = max(0.0, float(t_models[best_idx]))

    # Hansen (2005) Theorem 2 recenterings — ALWAYS evaluated in per-column scale-free coordinates
    # so neither d_bar nor omega overflows even on [+DBL_MAX/2, +DBL_MAX/2, +DBL_MAX/2, -DBL_MAX/2]!
    a_t = math.sqrt(2.0 * math.log(math.log(float(n_obs))))
    thresh_c_s = -(omega_s / sqrt_t) * a_t

    shift_l_s = np.maximum(d_bar_s, 0.0)
    shift_c_s = np.where(d_bar_s >= thresh_c_s, d_bar_s, 0.0)
    shift_u_s = d_bar_s

    boot_idx = stationary_bootstrap_indices(
        n_obs, block_length=block_length, n_bootstrap=n_bootstrap, seed=seed
    )

    exceed_l = 0
    exceed_c = 0
    exceed_u = 0
    exact_cache = _LazyExactColCache(arr)
    exact_obs: Fraction | None = None
    shift_c_active = d_bar_s >= thresh_c_s
    n_cols = arr.shape[1]

    def _get_exact_obs() -> Fraction:
        nonlocal exact_obs
        if exact_obs is None:
            exact_obs = max(
                (max(Fraction(0), exact_cache.mean(m)) for m in range(n_cols)),
                default=Fraction(0),
            )
        return exact_obs

    def _exact_spa_ge(row_idx: np.ndarray, mode: str) -> bool:
        obs_f = _get_exact_obs()
        if obs_f <= 0:
            return True
        for m in range(n_cols):
            mu_m = exact_cache.mean(m)
            if mode == "l":
                sh_m = mu_m if mu_m > 0 else Fraction(0)
            elif mode == "c":
                sh_m = mu_m if bool(shift_c_active[m]) else Fraction(0)
            else:
                sh_m = mu_m
            if exact_cache.boot_mean(m, row_idx) - sh_m >= obs_f:
                return True
        return False

    chunk = 256
    for b0 in range(0, n_bootstrap, chunk):
        b1 = min(b0 + chunk, n_bootstrap)
        idx_chunk = boot_idx[b0:b1]
        b_means_s = np.mean(arr_s[idx_chunk], axis=1)
        z_l_s = b_means_s - shift_l_s[None, :]
        z_c_s = b_means_s - shift_c_s[None, :]
        z_u_s = b_means_s - shift_u_s[None, :]

        if studentized:
            scale_vec = np.where(valid_om, sqrt_t / denom_s, 0.0)[None, :]
            stat_l = np.maximum(0.0, np.max(z_l_s * scale_vec, axis=1))
            stat_c = np.maximum(0.0, np.max(z_c_s * scale_vec, axis=1))
            stat_u = np.maximum(0.0, np.max(z_u_s * scale_vec, axis=1))
            exceed_l += int(np.sum(stat_l >= t_obs))
            exceed_c += int(np.sum(stat_c >= t_obs))
            exceed_u += int(np.sum(stat_u >= t_obs))
        else:
            ml, el = _me_max_zero(*_me_max_axis1(*_me_prod(z_l_s, col_scale, sqrt_t)))
            mc, ec = _me_max_zero(*_me_max_axis1(*_me_prod(z_c_s, col_scale, sqrt_t)))
            mu, eu = _me_max_zero(*_me_max_axis1(*_me_prod(z_u_s, col_scale, sqrt_t)))
            for mode_k, mk, ek in (("l", ml, el), ("c", mc, ec), ("u", mu, eu)):
                ge_mask = _me_ge(mk, ek, obs_m_s, obs_e_s)
                near = _me_near_tie(mk, ek, obs_m_s, obs_e_s)
                if bool(np.any(near)):
                    for r_pos in np.flatnonzero(near).tolist():
                        ge_mask[r_pos] = _exact_spa_ge(idx_chunk[r_pos], mode_k)
                cnt_k = int(np.sum(ge_mask))
                if mode_k == "l":
                    exceed_l += cnt_k
                elif mode_k == "c":
                    exceed_c += cnt_k
                else:
                    exceed_u += cnt_k

    # Exact finite-sample Monte Carlo p-values (Phipson & Smyth 2010): (1 + count) / (B + 1).
    p_l = float(1 + exceed_l) / float(n_bootstrap + 1)
    p_c = float(1 + exceed_c) / float(n_bootstrap + 1)
    p_u = float(1 + exceed_u) / float(n_bootstrap + 1)

    return SPAResult(
        statistic=t_obs,
        p_lower=p_l,
        p_consistent=p_c,
        p_upper=p_u,
        best_model_idx=best_idx,
        studentized=studentized,
        n_bootstrap=n_bootstrap,
        block_length=float(block_length),
        model_stats=t_models,
        omega=omega,
    )


def white_rc_test(
    d: np.ndarray,
    *,
    block_length: float = 5.0,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> RealityCheckResult:
    """Clean-room White (2000) Reality Check using stationary Politis-Romano bootstrap."""
    arr = _validate_perf_matrix(d)
    n_obs, _ = arr.shape
    sqrt_t = math.sqrt(float(n_obs))

    # Exact 0-ULP power-of-2 prescaling + anchor-shifted mean & centered matrix (S1-P1-05).
    col_scale, arr_s = _dyadic_col_scale_2d(arr)
    d_bar_s, centered_s = _shifted_mean_and_centered_2d(arr_s)

    obs_m_vec, obs_e_vec = _me_prod(d_bar_s, col_scale, sqrt_t)
    best_idx = _me_argmax_1d(obs_m_vec, obs_e_vec)
    v_obs_m = float(obs_m_vec[best_idx])
    v_obs_e = int(obs_e_vec[best_idx])
    model_stats = _me_to_fp64(obs_m_vec, obs_e_vec)
    v_obs = float(model_stats[best_idx])

    boot_idx = stationary_bootstrap_indices(
        n_obs, block_length=block_length, n_bootstrap=n_bootstrap, seed=seed
    )
    exceed = 0
    exact_cache_rc = _LazyExactColCache(arr)
    exact_obs_rc: Fraction | None = None
    n_cols_rc = arr.shape[1]
    chunk = 256
    for b0 in range(0, n_bootstrap, chunk):
        b1 = min(b0 + chunk, n_bootstrap)
        idx_chunk = boot_idx[b0:b1]
        b_centered_means_s = np.mean(centered_s[idx_chunk], axis=1)
        bm, be = _me_max_axis1(*_me_prod(b_centered_means_s, col_scale, sqrt_t))
        ge_mask = _me_ge(bm, be, v_obs_m, v_obs_e)
        near = _me_near_tie(bm, be, v_obs_m, v_obs_e)
        if bool(np.any(near)):
            if exact_obs_rc is None:
                exact_obs_rc = max(exact_cache_rc.mean(m) for m in range(n_cols_rc))
            for r_pos in np.flatnonzero(near).tolist():
                row_idx = idx_chunk[r_pos]
                ge_mask[r_pos] = any(
                    (exact_cache_rc.boot_mean(m, row_idx) - exact_cache_rc.mean(m)) >= exact_obs_rc
                    for m in range(n_cols_rc)
                )
        exceed += int(np.sum(ge_mask))

    p_val = float(1 + exceed) / float(n_bootstrap + 1)
    return RealityCheckResult(
        statistic=v_obs,
        p_value=p_val,
        best_model_idx=best_idx,
        n_bootstrap=n_bootstrap,
        block_length=float(block_length),
        model_stats=model_stats,
    )


def romano_wolf_stepm(
    d: np.ndarray,
    *,
    alpha: float = 0.05,
    block_length: float = 5.0,
    n_bootstrap: int = 2000,
    seed: int = 42,
    studentized: bool = True,
) -> RomanoWolfResult:
    """Clean-room Romano-Wolf (2005/2016) StepM FWER-controlling step-down test.

    Computes exact step-down adjusted p-values (Romano & Wolf 2016 Algorithm 1) with
    guaranteed monotonicity, scale invariance, and finite termination in at most ``M`` steps.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    arr = _validate_perf_matrix(d)
    n_obs, n_models = arr.shape
    sqrt_t = math.sqrt(float(n_obs))

    col_scale, arr_s, d_bar_s, omega_s, _, _ = _scale_free_omega_and_mean(arr, block_length)
    boot_idx = stationary_bootstrap_indices(
        n_obs, block_length=block_length, n_bootstrap=n_bootstrap, seed=seed
    )
    chunk = 256

    if studentized:
        valid_om = omega_s > 0.0
        denom_s = np.where(valid_om, omega_s, 1.0)
        stats_obs = np.where(
            valid_om, sqrt_t * d_bar_s / denom_s, np.where(d_bar_s > 0.0, np.inf, 0.0)
        )
        scale_vec = np.where(valid_om, sqrt_t / denom_s, 0.0)
        boot_stats = np.empty((n_bootstrap, n_models), dtype=np.float64)
        for b0 in range(0, n_bootstrap, chunk):
            b1 = min(b0 + chunk, n_bootstrap)
            b_means_s = np.mean(arr_s[boot_idx[b0:b1]], axis=1)
            boot_stats[b0:b1] = (b_means_s - d_bar_s[None, :]) * scale_vec[None, :]

        order = np.argsort(-stats_obs, kind="mergesort")
        sorted_obs = stats_obs[order]
        sorted_boot = boot_stats[:, order]  # [B, M]
        suffix_max = np.maximum.accumulate(sorted_boot[:, ::-1], axis=1)[:, ::-1]
        adj_p_sorted = np.empty(n_models, dtype=np.float64)
        running_max_p = 0.0
        for j in range(n_models):
            raw_p = float(1 + int(np.sum(suffix_max[:, j] >= sorted_obs[j]))) / float(
                n_bootstrap + 1
            )
            running_max_p = max(running_max_p, raw_p)
            adj_p_sorted[j] = min(running_max_p, 1.0)
    else:
        # Pass 11B P0-3: Exact (m, e) sorting, suffix-max, and >= comparisons so extreme scales
        # ([DBL_MAX]*56+[-DBL_MAX]*44 vs [DBL_MAX]*70+[-DBL_MAX]*30, or 2**-1074) NEVER collide!
        obs_m_vec, obs_e_vec = _me_prod(d_bar_s, col_scale, sqrt_t)
        stats_obs = _me_to_fp64(obs_m_vec, obs_e_vec)
        boot_m = np.empty((n_bootstrap, n_models), dtype=np.float64)
        boot_e = np.empty((n_bootstrap, n_models), dtype=np.int64)
        for b0 in range(0, n_bootstrap, chunk):
            b1 = min(b0 + chunk, n_bootstrap)
            b_means_s = np.mean(arr_s[boot_idx[b0:b1]], axis=1)
            bm, be = _me_prod(b_means_s - d_bar_s[None, :], col_scale, sqrt_t)
            boot_m[b0:b1] = bm
            boot_e[b0:b1] = be

        order = _me_argsort_desc_1d(obs_m_vec, obs_e_vec)
        sorted_obs_m = obs_m_vec[order]
        sorted_obs_e = obs_e_vec[order]
        suf_m, suf_e = _me_suffix_max_axis1(boot_m[:, order], boot_e[:, order])
        adj_p_sorted = np.empty(n_models, dtype=np.float64)
        running_max_p = 0.0
        exact_cache_rw = _LazyExactColCache(arr)
        for j in range(n_models):
            om_j = float(sorted_obs_m[j])
            oe_j = int(sorted_obs_e[j])
            ge_mask = _me_ge(suf_m[:, j], suf_e[:, j], om_j, oe_j)
            near = _me_near_tie(suf_m[:, j], suf_e[:, j], om_j, oe_j)
            if bool(np.any(near)):
                obs_f_j = exact_cache_rw.mean(int(order[j]))
                active_cols_j = [int(order[k]) for k in range(j, n_models)]
                for r_pos in np.flatnonzero(near).tolist():
                    row_idx = boot_idx[r_pos]
                    ge_mask[r_pos] = any(
                        (exact_cache_rw.boot_mean(mc, row_idx) - exact_cache_rw.mean(mc)) >= obs_f_j
                        for mc in active_cols_j
                    )
            cnt = int(np.sum(ge_mask))
            raw_p = float(1 + cnt) / float(n_bootstrap + 1)
            running_max_p = max(running_max_p, raw_p)
            adj_p_sorted[j] = min(running_max_p, 1.0)

    adj_p = np.empty(n_models, dtype=np.float64)
    adj_p[order] = adj_p_sorted
    rejected = adj_p <= float(alpha)

    # Count step-down stages executed until stopping (equivalent to classic iterative StepM).
    n_steps = 1
    for j in range(n_models):
        if adj_p_sorted[j] <= float(alpha):
            n_steps = min(n_models, j + 2)
        else:
            break

    return RomanoWolfResult(
        statistics=stats_obs,
        adjusted_p_values=adj_p,
        rejected=rejected,
        alpha=float(alpha),
        n_steps=n_steps,
        studentized=studentized,
        n_bootstrap=n_bootstrap,
        block_length=float(block_length),
    )


def dsr_dependent_bootstrap(
    returns_matrix: np.ndarray,
    *,
    block_length: float = 5.0,
    n_bootstrap: int = CERT_MIN_BOOTSTRAP_REPLICATES,
    seed: int = 42,
    studentized: bool = False,
    enforce_cert_floor: bool = False,
) -> DependentDSRResult:
    """Dependent multivariate stationary-bootstrap DSR under ``H_0: E[r_m] = 0`` (§13.2 #4).

    Explicitly centers every candidate return series under ``H_0`` and resamples all ``M``
    strategies jointly along the time axis so cross-sectional and serial dependence are
    preserved exactly. Defaults to ``n_bootstrap = 10,000`` (§13.2 #4 certification floor).
    """
    if enforce_cert_floor and int(n_bootstrap) < CERT_MIN_BOOTSTRAP_REPLICATES:
        raise ValueError(
            f"Certification dependent-bootstrap DSR requires n_bootstrap >= "
            f"{CERT_MIN_BOOTSTRAP_REPLICATES}, got {n_bootstrap}"
        )
    arr = _validate_perf_matrix(returns_matrix)
    n_obs, n_models = arr.shape
    # Exact 0-ULP dyadic frexp/ldexp prescaling + anchor-shifted compensated mean/std (S1-P1-05).
    _, arr_s = _dyadic_col_scale_2d(arr)
    means_s, centered_s = _shifted_mean_and_centered_2d(arr_s)
    sds_s = np.zeros(n_models, dtype=np.float64)
    for m_col in range(n_models):
        c_col = centered_s[:, m_col]
        c_mag = float(np.max(np.abs(c_col)))
        if c_mag > 0.0:
            _, c_exp = math.frexp(c_mag)
            cu = np.ldexp(c_col, -c_exp)
            sds_s[m_col] = math.ldexp(
                math.sqrt(max(math.fsum((cu * cu).tolist()) / float(n_obs - 1), 0.0)), c_exp
            )
    # Check constancy on prescaled arr_s in (-2, 2) (zero np.ptp overflow warning).
    non_const = np.ptp(arr_s, axis=0) > 0.0
    valid_sd = non_const & (sds_s > 0.0)
    obs_sr = np.where(valid_sd, means_s / np.where(valid_sd, sds_s, 1.0), 0.0)

    if studentized:
        # Fixed full-sample HAC SE scaling equalizes marginal variance across columns without
        # inner-replicate HAC re-estimation (asymptotic single-pass bootstrap; see
        # is_asymptotic_only=True on DependentDSRResult).
        ses = np.array([sharpe_hac_se(arr_s[:, m]) for m in range(n_models)], dtype=np.float64)
        valid_se = valid_sd & (ses > 0.0)
        obs_stat = np.where(valid_se, obs_sr / np.where(valid_se, ses, 1.0), 0.0)
        scale = np.where(valid_se, 1.0 / np.where(valid_se, ses, 1.0), 0.0)
    else:
        obs_stat = obs_sr
        scale = np.ones(n_models, dtype=np.float64)

    best_idx = int(np.argmax(obs_stat))
    s_obs = float(obs_stat[best_idx])

    boot_idx = stationary_bootstrap_indices(
        n_obs, block_length=block_length, n_bootstrap=n_bootstrap, seed=seed
    )
    exceed = 0
    chunk = 256
    for b0 in range(0, n_bootstrap, chunk):
        b1 = min(b0 + chunk, n_bootstrap)
        sub = centered_s[boot_idx[b0:b1]]  # [b_c, T, M]
        b_mean = np.mean(sub, axis=1)
        b_sd = np.std(sub, axis=1, ddof=1)
        b_valid = (np.ptp(sub, axis=1) > 0.0) & (b_sd > 0.0)
        # Pass 9B P0-6 & 10B P2-2: Constant-positive centered resamples map to +inf and
        # constant-negative centered resamples map to -inf (NEVER collapsed to 0.0!).
        b_sr = np.where(
            b_valid,
            b_mean / np.where(b_valid, b_sd, 1.0),
            np.where(b_mean > 0.0, np.inf, np.where(b_mean < 0.0, -np.inf, 0.0)),
        )
        has_active_col = bool(np.any(scale > 0.0))
        safe_scale = np.where(scale[None, :] > 0.0, scale[None, :], 1.0)
        if has_active_col:
            b_max = np.max(np.where(scale[None, :] > 0.0, b_sr * safe_scale, -np.inf), axis=1)
        else:
            b_max = np.zeros(b1 - b0, dtype=np.float64)
        exceed += int(np.sum(b_max >= s_obs))

    p_val = float(1 + exceed) / float(n_bootstrap + 1)
    # Pass 10B P0-8 & Pass 11B P2-4: Stationary bootstrap DSR is STRICTLY asymptotic
    # (is_asymptotic_only=True); certification requires fixed-HAC-SE cross-column equalization
    # (studentized=True; divides both observed and bootstrap Sharpe ratios by the sample HAC SE
    # to equalize marginal variance across models rather than nested inner-bootstrap SEs),
    # >= 10,000 replicates, n >= 252, L <= n/20, balanced two-sided support (>= 10% each side),
    # bounded sample skew/kurtosis, and no single observation dominating > 10% of sample variance!
    win_col = arr[:, best_idx]
    win_centered = centered_s[:, best_idx]
    win_sd_s = float(sds_s[best_idx])
    min_side = max(15, int(0.10 * n_obs))
    n_pos_win = int(np.sum(win_col > 0.0))
    n_neg_win = int(np.sum(win_col < 0.0))
    balanced_two_sided = (n_pos_win >= min_side) and (n_neg_win >= min_side)
    if win_sd_s > 0.0 and bool(valid_sd[best_idx]):
        z_win = win_centered / win_sd_s
        skew_w = float(np.mean(z_win * z_win * z_win))
        excess_kurt_w = float(np.mean((z_win * z_win) * (z_win * z_win))) - 3.0
        ss_w = float(np.sum(win_centered * win_centered))
        max_var_share = (float(np.max(win_centered * win_centered)) / ss_w) if ss_w > 0.0 else 1.0
        moments_regular = (
            math.isfinite(skew_w)
            and math.isfinite(excess_kurt_w)
            and (abs(skew_w) <= 2.5)
            and (excess_kurt_w <= 10.0)
            and (max_var_share <= 0.10)
        )
    else:
        moments_regular = False
    within_support = abs(float(obs_sr[best_idx])) < math.sqrt(float(n_obs))
    cert_ok = bool(
        studentized
        and (int(n_bootstrap) >= CERT_MIN_BOOTSTRAP_REPLICATES)
        and (n_obs >= 252)
        and (1.0 <= float(block_length) <= float(n_obs) / 20.0)
        and balanced_two_sided
        and moments_regular
        and within_support
        and math.isfinite(s_obs)
    )
    return DependentDSRResult(
        observed_max_sr=s_obs,
        best_model_idx=best_idx,
        p_value=p_val,
        dsr_boot=1.0 - p_val,
        n_bootstrap=int(n_bootstrap),
        block_length=float(block_length),
        studentized=studentized,
        certification_valid=cert_ok,
        is_asymptotic_only=True,
    )


# ---------------------------------------------------------------------------
# 4. WWZ26 Anytime-Valid Joint (VaR, ES) E-Value Sequential Backtest & E-Detector
# ---------------------------------------------------------------------------


def _as_checked_int64_1d(arr: np.ndarray | Sequence[int], name: str) -> np.ndarray:
    """Convert to 1-D signed ``int64`` rejecting ``bool``, ``timedelta64``, and ``uint64`` wrap."""
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or raw.dtype.kind in ("m", "M"):
        raise TypeError(f"{name} cannot have boolean/timedelta/datetime dtype: {raw.dtype}")
    if raw.dtype.kind == "u":
        if raw.size > 0 and bool(np.any(raw > np.uint64((1 << 63) - 1))):
            raise OverflowError(f"{name} contains unsigned values > INT64_MAX (would wrap to < 0)")
    elif raw.dtype.kind != "i":
        raise TypeError(f"{name} must have integer dtype, got {raw.dtype}")
    return raw.astype(np.int64, copy=False)


def _safe_exp_fp64(log_val: float) -> float:
    """Exact FP64 ``exp(log_val)`` preserving finite ``DBL_MAX`` (never false ``+inf``)."""
    if log_val == float("-inf"):
        return 0.0
    if log_val == float("inf"):
        return float("inf")
    try:
        return math.exp(log_val)
    except OverflowError:
        return float("inf")


def _exact_scaled_positive_diff_frexp(a: float, b: float) -> tuple[float, int]:
    """Return ``(m, e)`` with ``a - b == m * 2**e``, ``m in [0.5, 1.0)``, for finite ``a > b``.

    Scales both operands by an exact power of two before subtraction so subnormals
    (``2^-1074``) never underflow and huge opposite-sign values (``1e308 - (-1e308)``) never
    overflow to ``inf``.
    """
    scale_mag = max(abs(a), abs(b))
    _, exp_scale = math.frexp(scale_mag)
    # Shift by -exp_scale so max(|a_s|, |b_s|) in [0.5, 1.0) -> diff in (0, 2.0)!
    a_s = math.ldexp(a, -exp_scale)
    b_s = math.ldexp(b, -exp_scale)
    diff_s = a_s - b_s
    dm, de = math.frexp(diff_s)
    return dm, de + exp_scale


def _wwz26_scaled_excess_ratio_frexp(
    l_f: float,
    v_f: float,
    e_f: float,
    *,
    p_tail: float,
    scale_num: float = 1.0,
) -> tuple[float, int] | None:
    """Exact ``(ratio_m, total_exp)`` representing ``scale_num * max(l-v,0) / (p_tail * (e-v))``.

    Returns ``None`` if the excess is zero; otherwise ``ratio_m * 2**total_exp`` with
    ``ratio_m in (0.25, 4.0)`` and exact integer ``total_exp`` (ZERO binary64 overflow/underflow!).
    """
    if l_f <= v_f or scale_num == 0.0:
        return None
    num_m, num_e = _exact_scaled_positive_diff_frexp(l_f, v_f)
    den_m, den_e = _exact_scaled_positive_diff_frexp(e_f, v_f)
    s_m, s_e = math.frexp(scale_num)
    p_m, p_e = math.frexp(p_tail)
    ratio_m = (num_m / den_m) * (s_m / p_m)  # Strictly in (0.25, 4.0); exact 1.0 when l_f == e_f!
    total_exp = (s_e + num_e) - (p_e + den_e)
    return ratio_m, total_exp


def _wwz26_scaled_excess_ratio(
    l_f: float,
    v_f: float,
    e_f: float,
    *,
    p_tail: float,
    scale_num: float = 1.0,
) -> float:
    """Compute ``scale_num * max(l_f - v_f, 0) / (p_tail * (e_f - v_f))`` without overflow/NaN.

    Assumes finite ``e_f > v_f``, ``p_tail in (0, 1)``, and finite ``scale_num >= 0``.
    Exact across the entire binary64 domain ``[2^-1074, DBL_MAX]`` (CE-TA-1).
    """
    res = _wwz26_scaled_excess_ratio_frexp(l_f, v_f, e_f, p_tail=p_tail, scale_num=scale_num)
    if res is None:
        return 0.0
    ratio_m, total_exp = res
    if total_exp > 1026:
        return float("inf")
    if total_exp < -1078:
        return 0.0
    try:
        return math.ldexp(ratio_m, total_exp)
    except OverflowError:
        return float("inf")


def _wwz26_e_value_and_log(
    loss: float,
    var_loss: float,
    es_loss: float,
    *,
    p_tail: float,
    gamma: float,
) -> tuple[float, float]:
    """Return ``(e_val_fp64, exact_log_e_val)`` directly in log-space (ZERO intermediate overflow!).

    Guarantees that an individual factor whose exact value exceeds ``DBL_MAX`` (e.g. ``2**1025``)
    or underflows below ``2**-1074`` STILL yields its exact finite ``log(e_t)`` so multi-step
    e-process wealth ``exp(sum log e_t)`` NEVER falsely triggers ``hit_inf`` or ``hit_zero``!
    """
    if not (0.0 < p_tail < 1.0):
        raise ValueError(f"p_tail must be in (0, 1), got {p_tail}")
    if not (0.0 <= gamma <= 1.0) or not math.isfinite(gamma):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    l_f = float(loss)
    v_f = float(var_loss)
    e_f = float(es_loss)
    if not (math.isfinite(l_f) and math.isfinite(v_f) and math.isfinite(e_f)):
        raise ValueError("loss, var_loss, and es_loss must all be finite")

    # Rule 1: explicit precedence of gamma == 0.
    if gamma == 0.0:
        return 1.0, 0.0

    # Rule 2: fail-closed forecast coherence.
    if e_f < v_f:
        raise ValueError(
            f"INVALID_ES_BELOW_VAR_REJECTED: es_loss={e_f} < var_loss={v_f} with gamma={gamma}"
        )

    # Rule 3: exact boundary e == v with gamma > 0 (true mathematical +inf when l > v).
    if e_f == v_f:
        return (1.0, 0.0) if l_f <= v_f else (float("inf"), float("inf"))

    # Rule 4: interior e > v evaluated directly in exact power-of-2 log-space!
    g_f = float(gamma)
    frexp_res = _wwz26_scaled_excess_ratio_frexp(l_f, v_f, e_f, p_tail=p_tail, scale_num=g_f)
    if frexp_res is None:
        if g_f == 1.0:
            return 0.0, float("-inf")
        return 1.0 - g_f, math.log1p(-g_f)

    ratio_m, total_exp = frexp_res
    log_r = math.log(ratio_m) + float(total_exp) * math.log(2.0)
    if g_f == 1.0:
        log_e = log_r
    else:
        log_a = math.log1p(-g_f)
        hi_l, lo_l = (log_r, log_a) if log_r >= log_a else (log_a, log_r)
        diff_l = lo_l - hi_l
        log_e = hi_l + (math.log1p(math.exp(diff_l)) if diff_l > -745.0 else 0.0)

    if total_exp > 1026:
        scaled_term = float("inf")
    elif total_exp < -1078:
        scaled_term = 0.0
    else:
        try:
            scaled_term = math.ldexp(ratio_m, total_exp)
        except OverflowError:
            scaled_term = float("inf")
    ev_display = (1.0 - g_f) + scaled_term
    return ev_display, log_e


def wwz26_e_value(
    loss: float,
    var_loss: float,
    es_loss: float,
    p_tail: float,
    gamma: float,
) -> float:
    """Single-step WWZ26 joint ``(VaR, ES)`` e-value under exact conditional null (§13.3 #4).

    Convention: realized loss ``L_t = -r_t``, tail probability ``p_tail in (0, 1)``,
    predictable loss-space forecasts ``(v_t, e_t)`` and betting fraction ``gamma in [0, 1]``.

    Precedence rules (Astra Pass #4–#5 + CE-TA-1 exact power-of-2 scaling):
    1. ``gamma == 0.0`` -> returns ``1.0`` immediately (even at boundary ``e_t == v_t``).
    2. ``gamma > 0.0`` and ``e_t < v_t`` -> raises ``ValueError('INVALID_ES_BELOW_VAR_REJECTED')``.
    3. ``gamma > 0.0`` and ``e_t == v_t`` -> returns ``1.0`` if ``L_t <= v_t`` else ``+inf``.
    4. ``gamma > 0.0`` and ``e_t > v_t`` ->
       ``1 - gamma + gamma * max(L_t - v_t, 0) / (p_tail * (e_t - v_t))``,
       evaluated with exact power-of-2 ``frexp``/``ldexp`` scaling across ``2^-1074 .. DBL_MAX``.
    """
    ev, _ = _wwz26_e_value_and_log(loss, var_loss, es_loss, p_tail=p_tail, gamma=gamma)
    return ev


def _fraction_to_fp64(q: Fraction) -> float:
    """Convert exact ``Fraction`` to nearest IEEE-754 binary64 (``+inf`` ONLY if ``> DBL_MAX``)."""
    try:
        return float(q)
    except OverflowError:
        return float("inf")


def _wwz26_exact_factor_fraction(
    loss: float,
    var_loss: float,
    es_loss: float,
    *,
    p_tail: float,
    gamma: float,
) -> Fraction | None:
    """Exact rational ``Fraction`` WWZ26 factor for finite positive steps (``None`` on 0/+inf)."""
    if gamma == 0.0:
        return Fraction(1)
    if es_loss == var_loss:
        return Fraction(1) if loss <= var_loss else None
    g_q = Fraction(float(gamma))
    if loss <= var_loss:
        return None if gamma == 1.0 else (Fraction(1) - g_q)
    l_q = Fraction(float(loss))
    v_q = Fraction(float(var_loss))
    e_q = Fraction(float(es_loss))
    p_q = Fraction(float(p_tail))
    return (Fraction(1) - g_q) + (g_q * (l_q - v_q)) / (p_q * (e_q - v_q))


def _balanced_fraction_prod(factors: list[Fraction]) -> Fraction:
    """Divide-and-conquer exact ``Fraction`` product (``O(M(B) log T)`` instead of ``O(T^2)``)."""
    if not factors:
        return Fraction(1)
    cur = factors
    while len(cur) > 1:
        nxt: list[Fraction] = []
        n_c = len(cur)
        for i in range(0, n_c - 1, 2):
            nxt.append(cur[i] * cur[i + 1])
        if n_c % 2 == 1:
            nxt.append(cur[-1])
        cur = nxt
    return cur[0]


def _run_wwz26_e_process(
    l_arr: np.ndarray,
    v_arr: np.ndarray,
    e_arr: np.ndarray,
    *,
    p_tail: float,
    g_arr: np.ndarray | None,
    delta: float,
    s_ts: np.ndarray | None,
    m_ts: np.ndarray | None,
    adaptive_gamma_max: float,
    certified: bool,
    gamma_mode: str,
) -> WWZ26BacktestResult:
    if not math.isfinite(float(adaptive_gamma_max)) or not (
        0.0 <= float(adaptive_gamma_max) <= 1.0
    ):
        raise ValueError(f"adaptive_gamma_max must lie in [0, 1], got {adaptive_gamma_max}")
    n = l_arr.size
    e_vals = np.ones(n, dtype=np.float64)
    log_w = np.zeros(n, dtype=np.float64)
    wealth = np.ones(n, dtype=np.float64)

    # Dual accumulator: fast Neumaier log-wealth + exact rational Fraction wealth (zero boundary
    # rounding flips at exact 1/delta such as delta=0.125 vs nextafter(0.125, 0)!).
    lw_sum = 0.0
    lw_comp = 0.0
    hit_zero = False
    hit_inf = False
    exact_w: Fraction | None = Fraction(1)
    dec_w: Decimal | None = None
    active_factors: list[Fraction] = []
    exact_thresh = Fraction(1) / Fraction(float(delta))
    dec_thresh = _fraction_to_decimal(exact_thresh)
    _max_exact_bits = 4096

    # Causal state for adaptive predictable gamma (updated strictly AFTER matured bets!).
    z_hist_sum = 0.0
    z_hist_sq = 0.0
    n_active = 0
    n_skipped = 0
    last_matured_ts: int | None = None

    log_thresh = -math.log(float(delta))
    cross_step: int | None = None

    for t in range(n):
        if s_ts is not None and m_ts is not None:
            if last_matured_ts is not None and int(s_ts[t]) < last_matured_ts:
                # Overlapping unsettled interval: NEVER open a new bet or alter displayed wealth!
                e_vals[t] = 1.0
                n_skipped += 1
                log_w[t] = log_w[t - 1] if t > 0 else 0.0
                wealth[t] = wealth[t - 1] if t > 0 else 1.0
                continue
            last_matured_ts = int(m_ts[t])

        if g_arr is not None:
            g_t = float(g_arr[t])
        else:
            # Predictable GRAPA/Kelly approximation strictly using past matured bets s < t.
            # Pass 7B #9: ALWAYS respect adaptive_gamma_max even during warm-up!
            if n_active < 5:
                g_t = min(0.05, float(adaptive_gamma_max))
            else:
                z_mean = z_hist_sum / float(n_active)
                z_var = max(z_hist_sq / float(n_active), 1e-6)
                g_t = float(np.clip(z_mean / z_var, 0.0, float(adaptive_gamma_max)))

        # Direct log-space e-value computation (ZERO binary64 overflow/underflow before log!).
        ev, log_ev = _wwz26_e_value_and_log(l_arr[t], v_arr[t], e_arr[t], p_tail=p_tail, gamma=g_t)
        e_vals[t] = ev
        n_active += 1

        # Update causal predictable stats AFTER observing matured step t (scale-safe!).
        if e_arr[t] > v_arr[t]:
            z_raw = (
                _wwz26_scaled_excess_ratio(
                    float(l_arr[t]), float(v_arr[t]), float(e_arr[t]), p_tail=p_tail, scale_num=1.0
                )
                - 1.0
            )
            z_t = float(np.clip(z_raw, -1.0, 1e6)) if math.isfinite(z_raw) else 1e6
            z_hist_sum += z_t
            z_hist_sq += z_t * z_t

        if not hit_zero and not hit_inf:
            if log_ev == float("-inf"):
                hit_zero = True
                exact_w = Fraction(0)
                dec_w = None
            elif log_ev == float("inf"):
                hit_inf = True
                exact_w = None
                dec_w = None
            else:
                tmp = lw_sum + log_ev
                if abs(lw_sum) >= abs(log_ev):
                    lw_comp += (lw_sum - tmp) + log_ev
                else:
                    lw_comp += (log_ev - tmp) + lw_sum
                lw_sum = tmp

                fq = _wwz26_exact_factor_fraction(
                    float(l_arr[t]), float(v_arr[t]), float(e_arr[t]), p_tail=p_tail, gamma=g_t
                )
                if fq is not None:
                    active_factors.append(fq)
                    if exact_w is not None:
                        cand_w = exact_w * fq
                        if cand_w.numerator.bit_length() + cand_w.denominator.bit_length() <= (
                            _max_exact_bits
                        ):
                            exact_w = cand_w
                        else:
                            with localcontext() as ctx:
                                ctx.prec = _HIGH_PREC_DEC_DIGITS
                                ctx.Emax = _HIGH_PREC_DEC_EMAX
                                ctx.Emin = _HIGH_PREC_DEC_EMIN
                                dec_w = _fraction_to_decimal(exact_w) * _fraction_to_decimal(fq)
                            exact_w = None
                    elif dec_w is not None:
                        with localcontext() as ctx:
                            ctx.prec = _HIGH_PREC_DEC_DIGITS
                            ctx.Emax = _HIGH_PREC_DEC_EMAX
                            ctx.Emin = _HIGH_PREC_DEC_EMIN
                            dec_w = dec_w * _fraction_to_decimal(fq)

        if hit_inf:
            log_w[t] = float("inf")
            wealth[t] = float("inf")
            crossed_now = True
        elif hit_zero:
            log_w[t] = float("-inf")
            wealth[t] = 0.0
            crossed_now = False
        else:
            cur_lw = lw_sum + lw_comp
            log_w[t] = cur_lw
            if exact_w is not None:
                wealth[t] = _fraction_to_fp64(exact_w)
                crossed_now = exact_w >= exact_thresh
            elif dec_w is not None:
                wealth[t] = _decimal_to_fp64(dec_w)
                with localcontext() as ctx:
                    ctx.prec = _HIGH_PREC_DEC_DIGITS
                    ctx.Emax = _HIGH_PREC_DEC_EMAX
                    ctx.Emin = _HIGH_PREC_DEC_EMIN
                    near_bdry = abs(dec_w - dec_thresh) <= dec_thresh * Decimal("1e-130")
                if near_bdry:
                    w_full = _balanced_fraction_prod(active_factors)
                    wealth[t] = _fraction_to_fp64(w_full)
                    crossed_now = w_full >= exact_thresh
                else:
                    crossed_now = dec_w >= dec_thresh
            else:
                wealth[t] = _safe_exp_fp64(cur_lw)
                err_margin = max(1e-9, float(n_active) * 1e-11)
                if abs(cur_lw - log_thresh) <= err_margin:
                    w_full = _balanced_fraction_prod(active_factors)
                    wealth[t] = _fraction_to_fp64(w_full)
                    crossed_now = w_full >= exact_thresh
                else:
                    crossed_now = cur_lw >= log_thresh

        if cross_step is None and crossed_now:
            cross_step = t

    return WWZ26BacktestResult(
        e_values=e_vals,
        log_wealth=log_w,
        wealth=wealth,
        max_wealth=float(np.max(wealth)) if n > 0 else 1.0,
        final_wealth=float(wealth[-1]) if n > 0 else 1.0,
        rejected=(cross_step is not None) if certified else False,
        rejection_step=cross_step if certified else None,
        delta=float(delta),
        n_active_bets=n_active,
        n_skipped_overlap=n_skipped,
        certification_valid=certified,
        clock_enforced=certified,
        diagnostic_threshold_crossed=(cross_step is not None),
        gamma_mode=gamma_mode,
    )


def wwz26_e_backtest(
    losses: np.ndarray,
    var_losses: np.ndarray,
    es_losses: np.ndarray,
    *,
    start_ts_ns: np.ndarray,
    matured_ts_ns: np.ndarray,
    p_tail: float = 0.05,
    gammas: np.ndarray | float | None = None,
    gamma_decided_ts_ns: np.ndarray | None = None,
    delta: float = 0.05,
    adaptive_gamma_max: float = 0.5,
) -> WWZ26BacktestResult:
    """Certified sequential anytime-valid WWZ26 joint ``(VaR, ES)`` e-process backtest (P1-7).

    Strictly requires effective non-overlapping maturity intervals ``(start_ts_ns,
    matured_ts_ns)`` on a common monotonically non-decreasing clock with strictly positive
    horizon duration ``matured_ts_ns > start_ts_ns`` and predictable bets ``gamma_t``.
    Any external time-varying ``gammas`` sequence MUST supply ``gamma_decided_ts_ns`` proving
    ``gamma_decided_ts_ns <= start_ts_ns`` (failing closed against lookahead betting!).
    For raw unclocked single-step diagnostics, use ``wwz26_e_backtest_raw_diagnostic``.
    """
    l_arr = _as_unmasked_f64(losses, "losses")
    v_arr = _as_unmasked_f64(var_losses, "var_losses")
    e_arr = _as_unmasked_f64(es_losses, "es_losses")
    if not (l_arr.ndim == 1 and l_arr.shape == v_arr.shape == e_arr.shape):
        raise ValueError("losses, var_losses, and es_losses must be 1-D arrays of equal length")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    n = l_arr.size

    if start_ts_ns is None or matured_ts_ns is None:
        raise ValueError(
            "Certified wwz26_e_backtest requires explicit start_ts_ns and matured_ts_ns "
            "maturity intervals on a common clock; use wwz26_e_backtest_raw_diagnostic for "
            "unclocked single-step diagnostics."
        )
    s_ts = _as_checked_int64_1d(start_ts_ns, "start_ts_ns")
    m_ts = _as_checked_int64_1d(matured_ts_ns, "matured_ts_ns")
    if s_ts.shape != (n,) or m_ts.shape != (n,):
        raise ValueError("start_ts_ns and matured_ts_ns must have shape (T,)")
    int64_min = np.iinfo(np.int64).min
    if n > 0 and (bool(np.any(s_ts == int64_min)) or bool(np.any(m_ts == int64_min))):
        raise ValueError(
            "Sentinel INT64_MIN/NaT timestamp detected in start_ts_ns or matured_ts_ns"
        )
    if n > 1 and bool(np.any(s_ts[1:] < s_ts[:-1])):
        raise ValueError("start_ts_ns must be monotonically non-decreasing on a common clock")
    if n > 0 and bool(np.any(m_ts <= s_ts)):
        raise ValueError(
            "Effective maturity intervals must satisfy matured_ts_ns > start_ts_ns for every step "
            "(zero-duration intervals cannot separate unsettled bets!)"
        )

    def _validate_gamma_clocks(gd: np.ndarray) -> None:
        gd_ts = _as_checked_int64_1d(gd, "gamma_decided_ts_ns")
        if gd_ts.shape != (n,):
            raise ValueError(f"gamma_decided_ts_ns shape {gd_ts.shape} != ({n},)")
        if n > 0 and bool(np.any(gd_ts == int64_min)):
            raise ValueError("Sentinel INT64_MIN/NaT timestamp detected in gamma_decided_ts_ns")
        if bool(np.any(gd_ts > s_ts)):
            raise ValueError("Non-predictable bet detected: gamma_decided_ts_ns > start_ts_ns")

    if gammas is None:
        g_arr: np.ndarray | None = None
        gamma_mode = "internal_causal_grapa"
        if gamma_decided_ts_ns is not None:
            _validate_gamma_clocks(gamma_decided_ts_ns)
    elif isinstance(gammas, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"gammas must be float or 1-D float array, got {type(gammas).__name__}")
    elif isinstance(gammas, (int, float, np.integer, np.floating)):
        try:
            g_val = float(gammas)
        except OverflowError:
            raise ValueError(
                f"gamma must be finite and in [0, 1], got {_fmt_safe_int(gammas)}"
            ) from None
        if not math.isfinite(g_val) or not (0.0 <= g_val <= 1.0):
            raise ValueError(f"gamma must be finite and in [0, 1], got {gammas}")
        g_arr = np.full(n, g_val, dtype=np.float64)
        gamma_mode = "constant_scalar"
        if gamma_decided_ts_ns is not None:
            _validate_gamma_clocks(gamma_decided_ts_ns)
    else:
        g_arr = _as_unmasked_f64(gammas, "gammas")
        if g_arr.shape != (n,):
            raise ValueError(f"gammas shape {g_arr.shape} != ({n},)")
        if not np.isfinite(g_arr).all() or bool(np.any((g_arr < 0.0) | (g_arr > 1.0))):
            raise ValueError("gammas must be finite and in [0, 1]")
        # P1-7 fail-closed predictability check: external time-varying gammas MUST carry
        # gamma_decided_ts_ns <= start_ts_ns so lookahead betting can never pass certification!
        if gamma_decided_ts_ns is None:
            raise ValueError(
                "Certified wwz26_e_backtest with external time-varying gammas requires explicit "
                "gamma_decided_ts_ns proving predictability (gamma_decided_ts_ns <= start_ts_ns); "
                "use gammas=None for internal causal GRAPA or pass a constant scalar."
            )
        _validate_gamma_clocks(gamma_decided_ts_ns)
        gamma_mode = "external_clocked"

    return _run_wwz26_e_process(
        l_arr,
        v_arr,
        e_arr,
        p_tail=p_tail,
        g_arr=g_arr,
        delta=delta,
        s_ts=s_ts,
        m_ts=m_ts,
        adaptive_gamma_max=adaptive_gamma_max,
        certified=True,
        gamma_mode=gamma_mode,
    )


def wwz26_e_backtest_raw_diagnostic(
    losses: np.ndarray,
    var_losses: np.ndarray,
    es_losses: np.ndarray,
    *,
    p_tail: float = 0.05,
    gammas: np.ndarray | float | None = None,
    delta: float = 0.05,
    adaptive_gamma_max: float = 0.5,
) -> WWZ26BacktestResult:
    """Unclocked single-step WWZ26 diagnostic (EXPLICITLY ``certification_valid=False``).

    Computes raw step-by-step e-values and wealth without enforcing maturity intervals.
    Never sets ``rejected=True`` (records threshold crossing in ``diagnostic_threshold_crossed``)
    so unclocked overlapping diagnostics can never masquerade as a certified anytime rejection.
    """
    l_arr = _as_unmasked_f64(losses, "losses")
    v_arr = _as_unmasked_f64(var_losses, "var_losses")
    e_arr = _as_unmasked_f64(es_losses, "es_losses")
    if not (l_arr.ndim == 1 and l_arr.shape == v_arr.shape == e_arr.shape):
        raise ValueError("losses, var_losses, and es_losses must be 1-D arrays of equal length")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    n = l_arr.size

    if gammas is None:
        g_arr: np.ndarray | None = None
        gamma_mode = "internal_causal_grapa"
    elif isinstance(gammas, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"gammas must be float or 1-D float array, got {type(gammas).__name__}")
    elif isinstance(gammas, (int, float, np.integer, np.floating)):
        try:
            g_val = float(gammas)
        except OverflowError:
            raise ValueError(
                f"gamma must be finite and in [0, 1], got {_fmt_safe_int(gammas)}"
            ) from None
        g_arr = np.full(n, g_val, dtype=np.float64)
        gamma_mode = "constant_scalar"
    else:
        g_arr = _as_unmasked_f64(gammas, "gammas")
        if g_arr.shape != (n,):
            raise ValueError(f"gammas shape {g_arr.shape} != ({n},)")
        gamma_mode = "external_unclocked_diagnostic"

    return _run_wwz26_e_process(
        l_arr,
        v_arr,
        e_arr,
        p_tail=p_tail,
        g_arr=g_arr,
        delta=delta,
        s_ts=None,
        m_ts=None,
        adaptive_gamma_max=adaptive_gamma_max,
        certified=False,
        gamma_mode=gamma_mode,
    )


def shiryaev_roberts_e_detector(
    e_values_matrix: np.ndarray,
    *,
    a_min: float = 200.0,
    weights: Sequence[float] | None = None,
) -> dict[str, object]:
    """Multi-detector Shiryaev-Roberts ``E-Detector`` with joint ARL guarantee (§13.3 #4 G7).

    For ``D`` detectors operating on a common clock ``G_t``, updates the uncapped log-space
    recurrence ``log R_t^{(d)} = logaddexp(0, log R_{t-1}^{(d)}) + log E_t^{(d)}`` (equivalent
    to ``R_t^{(d)} = (1 + R_{t-1}^{(d)}) * E_t^{(d)}``, with ``E_t == 0 => R_t == 0.0`` and
    never producing ``+inf * 0.0 -> NaN`` — CE-TA-2!) against ``log(A_d) = log(a_min / w_d)``
    (``sum(w_d) == 1``), guaranteeing ``ARL(first alarm) >= a_min`` under ``H_0``.
    """
    arr = _as_unmasked_f64(e_values_matrix, "e_values_matrix")
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"e_values_matrix must be 1-D or 2-D, got shape {arr.shape}")
    if bool(np.any(np.isnan(arr))) or bool(np.any(arr < 0.0)):
        raise ValueError("e_values_matrix entries must be non-negative (never NaN or < 0)")
    n_t, n_d = arr.shape
    if a_min <= 0.0 or not math.isfinite(a_min):
        raise ValueError(f"a_min must be finite and > 0, got {a_min}")
    if weights is None:
        w = np.full(n_d, 1.0 / float(n_d), dtype=np.float64)
        exact_w = [Fraction(1, n_d) for _ in range(n_d)]
    else:
        w = _as_unmasked_f64(weights, "weights")
        if w.shape != (n_d,) or not np.isfinite(w).all() or np.any(w <= 0.0):
            raise ValueError("weights must be finite, positive, and match detector count")
        exact_w = [Fraction(float(wd)) for wd in w.tolist()]
        exact_w_sum = sum(exact_w, Fraction(0))
        # Pass 8B #7: NEVER allow exact sum(w) > 1.0 (e.g. w=[1+2^-30] violates ARL >= a_min!).
        if exact_w_sum > Fraction(1) or float(exact_w_sum) < 1.0 - 1e-9:
            raise ValueError(
                f"weights must satisfy exact sum(w) <= 1.0 and close to 1.0, "
                f"got exact sum={float(exact_w_sum):.17g}"
            )
    # Log-space weighted thresholds (NEVER divide a_min / w before log — avoids +inf at w=1e-310!)
    log_w_vec = np.log(w)
    log_thresholds = math.log(float(a_min)) - log_w_vec
    with np.errstate(over="ignore"):
        thresholds = float(a_min) / w

    r_traj = np.zeros((n_t, n_d), dtype=np.float64)
    log_r_traj = np.full((n_t, n_d), -np.inf, dtype=np.float64)
    joint_stat = np.zeros(n_t, dtype=np.float64)
    log_r_cur = np.full(n_d, -np.inf, dtype=np.float64)
    # Triple exact rational + 160-digit Decimal + uncapped log state (Pass 7B/8B #10, #12):
    # - Exact boundary threshold check: R_t < a_min / w_d NEVER alarms (e.g. nextafter(200, 0))!
    # - Exact finite joint stat even after > 8,192 bits via seamless 160-digit Decimal handoff!
    exact_a_min = Fraction(float(a_min))
    dec_w = [_fraction_to_decimal(ew) for ew in exact_w]
    dec_a_min = _fraction_to_decimal(exact_a_min)
    exact_r: list[Fraction | None] = [Fraction(0) for _ in range(n_d)]
    dec_r: list[Decimal | None] = [None for _ in range(n_d)]
    last_zero_step: list[int] = [-1 for _ in range(n_d)]
    _max_sr_bits = 8192

    def _replay_detector_exact(d_idx: int, end_t: int) -> Fraction:
        r_ex = Fraction(0)
        for s_t in range(last_zero_step[d_idx] + 1, end_t + 1):
            r_ex = (r_ex + 1) * Fraction(float(arr[s_t, d_idx]))
        return r_ex

    alarm_step: int | None = None
    alarm_detector: int | None = None

    with localcontext() as dec_ctx:
        dec_ctx.prec = _HIGH_PREC_DEC_DIGITS
        dec_ctx.Emax = _HIGH_PREC_DEC_EMAX
        dec_ctx.Emin = _HIGH_PREC_DEC_EMIN
        dec_one = Decimal(1)
        dec_zero = Decimal(0)
        dec_half = Decimal("0.5")
        dec_tol_rel = Decimal("1e-130")
        # Pass 10B P1-3: Exact IEEE-754 binary64 overflow midpoint (2 - 2^-53) * 2^1023!
        dec_overflow_mid = Decimal((1 << 54) - 1) * (Decimal(2) ** 970)

        def _is_near_fp64_midpoint(val_dec: Decimal, f_val: float) -> bool:
            if not math.isfinite(f_val):
                return abs(val_dec - dec_overflow_mid) <= dec_overflow_mid * dec_tol_rel
            f_dec = Decimal.from_float(f_val)
            f_hi = math.nextafter(f_val, float("inf"))
            f_lo = math.nextafter(f_val, float("-inf"))
            if math.isfinite(f_hi):
                m_hi = (f_dec + Decimal.from_float(f_hi)) * dec_half
                if abs(val_dec - m_hi) <= max(abs(m_hi), Decimal("1e-324")) * dec_tol_rel:
                    return True
            else:
                if abs(val_dec - dec_overflow_mid) <= dec_overflow_mid * dec_tol_rel:
                    return True
            if math.isfinite(f_lo):
                m_lo = (f_dec + Decimal.from_float(f_lo)) * dec_half
                if abs(val_dec - m_lo) <= max(abs(m_lo), Decimal("1e-324")) * dec_tol_rel:
                    return True
            return False

        for t in range(n_t):
            for d in range(n_d):
                e_val = float(arr[t, d])
                prev_lr = float(log_r_cur[d])
                if e_val == 0.0:
                    lr = float("-inf")
                    exact_r[d] = Fraction(0)
                    dec_r[d] = None
                    last_zero_step[d] = t
                elif math.isinf(e_val):
                    lr = float("inf")
                    exact_r[d] = None
                    dec_r[d] = None
                else:
                    log_1p_r = float(np.logaddexp(0.0, prev_lr))
                    lr = log_1p_r + math.log(e_val)
                    if exact_r[d] is not None:
                        cand_r = (exact_r[d] + 1) * Fraction(e_val)
                        if cand_r.numerator.bit_length() + cand_r.denominator.bit_length() <= (
                            _max_sr_bits
                        ):
                            exact_r[d] = cand_r
                        else:
                            cur_d = Decimal(exact_r[d].numerator) / Decimal(exact_r[d].denominator)
                            dec_r[d] = (cur_d + dec_one) * Decimal.from_float(e_val)
                            exact_r[d] = None
                    elif dec_r[d] is not None:
                        dec_r[d] = (dec_r[d] + dec_one) * Decimal.from_float(e_val)
                log_r_cur[d] = lr
                log_r_traj[t, d] = lr
                if exact_r[d] is not None:
                    r_traj[t, d] = _fraction_to_fp64(exact_r[d])
                elif dec_r[d] is not None:
                    f_cand = _decimal_to_fp64(dec_r[d])
                    if _is_near_fp64_midpoint(dec_r[d], f_cand):
                        r_traj[t, d] = _fraction_to_fp64(_replay_detector_exact(d, t))
                    else:
                        r_traj[t, d] = f_cand
                elif lr == float("-inf"):
                    r_traj[t, d] = 0.0
                elif prev_lr == float("-inf") and math.isfinite(e_val):
                    r_traj[t, d] = e_val
                else:
                    r_traj[t, d] = _safe_exp_fp64(lr)

            # Exact weighted joint stat (Fraction -> 160-digit Decimal + exact midpoint replay!).
            if any(
                math.isinf(float(log_r_cur[d])) and float(log_r_cur[d]) > 0.0 for d in range(n_d)
            ):
                joint_stat[t] = float("inf")
            elif all(er is not None for er in exact_r):
                j_exact = sum((exact_w[d] * exact_r[d] for d in range(n_d)), Fraction(0))  # type: ignore[operator]
                joint_stat[t] = _fraction_to_fp64(j_exact)
            else:
                j_dec = dec_zero
                for d in range(n_d):
                    er_d = exact_r[d]
                    if er_d is not None:
                        r_dec = Decimal(er_d.numerator) / Decimal(er_d.denominator)
                    else:
                        if dec_r[d] is None:
                            raise RuntimeError(
                                f"dec_r[{d}] unexpectedly None when exact_r[{d}] is None"
                            )
                        r_dec = dec_r[d]
                    j_dec += dec_w[d] * r_dec
                j_cand = _decimal_to_fp64(j_dec)
                if _is_near_fp64_midpoint(j_dec, j_cand):
                    j_re = Fraction(0)
                    for d in range(n_d):
                        r_ex_d = (
                            exact_r[d] if exact_r[d] is not None else _replay_detector_exact(d, t)
                        )
                        j_re += exact_w[d] * r_ex_d
                    joint_stat[t] = _fraction_to_fp64(j_re)
                else:
                    joint_stat[t] = j_cand

            if alarm_step is None:
                for d in range(n_d):
                    lr_d = float(log_r_cur[d])
                    if lr_d == float("-inf"):
                        hit_d = False
                    elif lr_d == float("inf"):
                        hit_d = True
                    elif exact_r[d] is not None:
                        hit_d = (exact_w[d] * exact_r[d]) >= exact_a_min
                    else:
                        if dec_r[d] is None:
                            raise RuntimeError(
                                f"dec_r[{d}] unexpectedly None when exact_r[{d}] is None"
                            )
                        prod_d = dec_w[d] * dec_r[d]
                        if abs(prod_d - dec_a_min) <= dec_a_min * dec_tol_rel:
                            hit_d = (exact_w[d] * _replay_detector_exact(d, t)) >= exact_a_min
                        else:
                            hit_d = prod_d >= dec_a_min
                    if hit_d:
                        alarm_step = t
                        alarm_detector = d
                        break

    return {
        "r_trajectories": r_traj,
        "log_r_trajectories": log_r_traj,
        "log_thresholds": log_thresholds,
        "joint_statistic": joint_stat,
        "thresholds": thresholds,
        "alarm_triggered": alarm_step is not None,
        "alarm_step": alarm_step,
        "alarm_detector": alarm_detector,
    }


# ---------------------------------------------------------------------------
# 5. FZ0 Fissler-Ziegel Joint (VaR, ES) Loss & CRPS_mix with Ruin Atom
# ---------------------------------------------------------------------------


def fz0_loss(
    var_loss: np.ndarray | float,
    es_loss: np.ndarray | float,
    loss: np.ndarray | float,
    *,
    p_tail: float = 0.05,
    l_min: float = -10.0,
) -> FZ0Result:
    """Strictly consistent Fissler-Ziegel ``FZ0`` joint ``(VaR, ES)`` loss with positive shift.

    Enforces ``c_0 = 1.0 - l_min`` (§17.5.5, Pass #5 P0-6) so EVERY admissible forecast
    satisfying ``e_loss >= v_loss >= l_min`` guarantees ``e_loss + c_0 >= v_loss + c_0 >= 1.0 > 0``,
    making ``log(e_loss + c_0)`` strictly defined and ``FZ0 >= 0.0`` everywhere!

    Formula on shifted positive quantities ``v_s = v_loss + c_0``, ``e_s = e_loss + c_0``,
    ``L_s = loss + c_0``:
        ``FZ0 = (1 / (p_tail * e_s)) * 1[L_s >= v_s] * (L_s - v_s) + v_s / e_s + log(e_s) - 1``
    """
    if not (0.0 < p_tail < 1.0):
        raise ValueError(f"p_tail must be in (0, 1), got {p_tail}")
    if not math.isfinite(l_min):
        raise ValueError(f"l_min must be finite, got {l_min}")

    v = _as_unmasked_f64(var_loss, "var_loss")
    e = _as_unmasked_f64(es_loss, "es_loss")
    y = _as_unmasked_f64(loss, "loss")
    v, e, y = np.broadcast_arrays(v, e, y)

    if not (np.isfinite(v).all() and np.isfinite(e).all() and np.isfinite(y).all()):
        raise ValueError("var_loss, es_loss, and loss must all be finite")
    if np.any(v < l_min):
        raise ValueError(
            f"var_loss below admissible lower bound l_min={l_min}: min={float(np.min(v))}"
        )
    if np.any(e < v):
        raise ValueError("Incoherent forecast: es_loss < var_loss")

    l_min_f = float(l_min)
    c_0 = 1.0 - l_min_f
    # Half-scaled shift eliminates inf/inf NaN at v=e=L=DBL_MAX, l_min=-DBL_MAX while
    # staying exact at v=e=L=l_min=-2**53 (v_h=e_h=0.5 -> log(2*0.5)=0, Pass 8B #20)!
    v_h = (0.5 * v - 0.5 * l_min_f) + 0.5
    e_h = (0.5 * e - 0.5 * l_min_f) + 0.5
    half_max = 0.5 * float(np.finfo(np.float64).max)

    # Strict positivity domain invariant: e_h >= v_h >= 0.5 > 0.
    min_es_h = float(np.min(e_h)) if e_h.size > 0 else 0.5
    if min_es_h <= 0.0:
        raise ValueError(f"Shifted ES must be strictly positive, got min={2.0 * min_es_h}")
    with np.errstate(over="ignore"):
        min_es = float(2.0 * min_es_h) if min_es_h <= half_max else float("inf")

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        exceed_raw = np.where(y >= v, y - v, 0.0)
        exceed_h = np.where(y >= v, 0.5 * y - 0.5 * v, 0.0)
        e_full = 2.0 * e_h
        log_e_s = np.where(e_h <= half_max, np.log(e_full), np.log(e_h) + math.log(2.0))
        # Pass 10B P1-4: Use exact unhalved (y - v) via frexp/ldexp when finite (preserves odd
        # subnormal excesses q and 3*q without 0.5*q underflow!), falling back to half-scaled
        # exceed_h / e_h ONLY when y - v or 2 * e_h overflows!
        raw_ok = np.isfinite(exceed_raw) & np.isfinite(e_full) & (e_full > 0.0)
        num_eff = np.where(raw_ok, exceed_raw, exceed_h)
        den_eff = np.where(raw_ok, e_full, e_h)
        pos_ex = num_eff > 0.0
        m_n, e_n = np.frexp(np.where(pos_ex, num_eff, 1.0))
        m_d, e_d = np.frexp(np.where(pos_ex, den_eff, 1.0))
        m_p, e_p = math.frexp(float(p_tail))
        exceed_term = np.where(pos_ex, np.ldexp(m_n / (m_d * m_p), e_n - e_d - e_p), 0.0)
    vals = exceed_term + (v_h / e_h) + log_e_s - 1.0
    # Clamp numerical roundoff like -1e-16 at v_s == e_s == 1.0 to exact 0.0.
    vals = np.maximum(vals, 0.0)
    mean_val = float(neumaier_sum_fp64(vals.ravel())) / float(vals.size) if vals.size > 0 else 0.0

    return FZ0Result(
        losses=vals,
        mean_loss=mean_val,
        shift_c0=c_0,
        l_min=l_min_f,
        min_shifted_es=min_es,
    )


def quantile_quadrature_weights(tau_grid: Sequence[float] | np.ndarray) -> np.ndarray:
    """Trapezoidal probability mass weights ``omega_j`` summing identically to ``1.0`` (§17.4 B)."""
    tau = _as_unmasked_f64(tau_grid, "tau_grid")
    if tau.ndim != 1 or tau.size < 2:
        raise ValueError("tau_grid must be 1-D with at least 2 quantile levels")
    if np.any(tau <= 0.0) or np.any(tau >= 1.0) or np.any(np.diff(tau) <= 0.0):
        raise ValueError("tau_grid must be strictly increasing inside (0, 1)")
    k = tau.size
    w = np.empty(k, dtype=np.float64)
    w[0] = 0.5 * (tau[0] + tau[1])
    for j in range(1, k - 1):
        w[j] = 0.5 * (tau[j + 1] - tau[j - 1])
    w[-1] = 1.0 - 0.5 * (tau[-2] + tau[-1])
    # Exact FP64 renormalization to 1.0.
    w = w / float(neumaier_sum_fp64(w))
    return w


def crps_mix_with_ruin(
    y: np.ndarray | float,
    quantiles: np.ndarray,
    *,
    tau_grid: Sequence[float] | np.ndarray = CANONICAL_19Q_GRID,
    p_ruin: np.ndarray | float = 0.0,
    ruin_recovery_factor: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Exact strictly proper analytical ``CRPS_mix`` with discrete ruin/recovery atom (§17.5.5).

    Predictive distribution:
        ``F_mix(x) = p_ruin * 1[x >= g_rec - 1] + (1 - p_ruin) * sum_j omega_j * 1[x >= q_j]``
    Evaluated via the **exact non-negative piecewise CDF/SF integral**:
        ``CRPS(F_mix, y) = int_{-inf}^y F_mix(x)^2 dx + int_y^{+inf} S_mix(x)^2 dx``
    which has ZERO subtraction (eliminating catastrophic rare-ruin cancellation such as
    ``p_ruin = 2**-60 -> exact p_ruin^2 = 2**-120``!).
    """
    q_in = _as_unmasked_f64(quantiles, "quantiles")
    y_in = _as_unmasked_f64(y, "y")
    pr_in = _as_unmasked_f64(p_ruin, "p_ruin")
    grec_in = _as_unmasked_f64(ruin_recovery_factor, "ruin_recovery_factor")

    if q_in.ndim == 1:
        k_q = q_in.shape[0]
        batch_bcast = np.broadcast_shapes(y_in.shape, pr_in.shape, grec_in.shape)
        if len(batch_bcast) > 1:
            raise ValueError(
                f"Expected scalar or 1-D batch inputs, got broadcast shape {batch_bcast}"
            )
        scalar_out = len(batch_bcast) == 0
        n_rows = 1 if scalar_out else batch_bcast[0]
        q = np.broadcast_to(q_in[None, :], (n_rows, k_q))
    elif q_in.ndim == 2:
        n_rows, k_q = q_in.shape
        scalar_out = False
        q = q_in
    else:
        raise ValueError(f"quantiles must be 1-D [K] or 2-D [N, K], got shape {q_in.shape}")

    omega = quantile_quadrature_weights(tau_grid)
    if omega.size != k_q:
        raise ValueError(f"quantiles width {k_q} != len(tau_grid) {omega.size}")
    if not np.isfinite(q).all():
        raise ValueError("quantiles contains non-finite values")
    if np.any((0.5 * q[:, 1:] - 0.5 * q[:, :-1]) < -0.5e-12):
        raise ValueError("quantiles must be non-decreasing across tau_grid")

    y_arr = np.broadcast_to(y_in, (n_rows,))
    pr_arr = np.broadcast_to(pr_in, (n_rows,))
    grec_arr = np.broadcast_to(grec_in, (n_rows,))

    if np.any((pr_arr < 0.0) | (pr_arr > 1.0)) or not np.isfinite(pr_arr).all():
        raise ValueError("p_ruin must lie in [0, 1]")
    if np.any(grec_arr < 0.0) or not np.isfinite(grec_arr).all():
        raise ValueError("ruin_recovery_factor must be non-negative and finite")

    # Assemble atoms [N, K + 1] and normalized weights [N, K + 1], then sort ascending per row.
    x_ruin = (grec_arr - 1.0)[:, None]  # [N, 1]
    atoms = np.concatenate([x_ruin, q], axis=1)  # [N, M]
    weights = np.concatenate([pr_arr[:, None], (1.0 - pr_arr)[:, None] * omega[None, :]], axis=1)

    order = np.argsort(atoms, axis=1, kind="mergesort")
    a_s = np.take_along_axis(atoms, order, axis=1)
    w_s = np.take_along_axis(weights, order, axis=1)

    # Exact left-to-right CDF and right-to-left survival function (ZERO subtraction!).
    cdf_s = np.cumsum(w_s, axis=1)  # [N, M]: F_mix(a_s[i]) on [a_s[i], a_s[i+1])
    sf_s = np.cumsum(w_s[:, ::-1], axis=1)[:, ::-1]  # [N, M]: S_mix(a_s[i-1]) on [a_s[i-1], a_s[i])

    a_lo = a_s[:, :-1]  # [N, M-1]
    a_hi = a_s[:, 1:]  # [N, M-1]
    y_col = y_arr[:, None]

    with np.errstate(over="ignore"):
        dx_left = np.maximum(0.0, np.minimum(a_hi, y_col) - a_lo)
        dx_right = np.maximum(0.0, a_hi - np.maximum(a_lo, y_col))
    dx_left_h = np.maximum(0.0, 0.5 * np.minimum(a_hi, y_col) - 0.5 * a_lo)
    dx_right_h = np.maximum(0.0, 0.5 * a_hi - 0.5 * np.maximum(a_lo, y_col))

    # Pass 8B/9B #21: Multiply width by prob before squaring AND half-scale overflowing dx
    # so [-M, M] at cdf=0.5 returns exact M/2 while p_ruin=2^-600, width=2^300 stays 2^-900!
    c_l = cdf_s[:, :-1]
    s_r = sf_s[:, 1:]
    left_terms = np.where(
        np.isfinite(dx_left), (dx_left * c_l) * c_l, (dx_left_h * c_l) * (2.0 * c_l)
    )
    right_terms = np.where(
        np.isfinite(dx_right), (dx_right * s_r) * s_r, (dx_right_h * s_r) * (2.0 * s_r)
    )
    left_int = np.sum(left_terms, axis=1)
    right_int = np.sum(right_terms, axis=1)
    with np.errstate(over="ignore"):
        tail_left = np.maximum(0.0, a_s[:, 0] - y_arr)  # S_mix == 1.0 on [y, a_s[0])
        tail_right = np.maximum(0.0, y_arr - a_s[:, -1])  # F_mix == 1.0 on [a_s[-1], y)
    out = left_int + right_int + tail_left + tail_right
    return np.asarray(out[0], dtype=np.float64) if scalar_out else out


# ---------------------------------------------------------------------------
# 6. Acerbi-Tasche Exact Discrete ES & Exact Discrete-Atom Euler CVaR Attribution
# ---------------------------------------------------------------------------


def _exact_sum_fraction_1d(vals: np.ndarray) -> Fraction:
    """True exact rational sum of 1-D finite FP64 values (Pass 10B P1-5: zero rounding)."""
    if vals.size == 0:
        return Fraction(0)
    return sum((Fraction(float(v)) for v in vals.tolist()), Fraction(0))


def acerbi_tasche_es(
    losses: np.ndarray,
    *,
    p_tail: float = 0.05,
) -> tuple[float, float]:
    """Exact discrete Acerbi & Tasche (2002) upper-tail ``(VaR, ES)`` in loss space (§13.2 #4)."""
    arr = _as_unmasked_f64(losses, "losses")
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError("losses must be non-empty 1-D array")
    if not (0.0 < p_tail < 1.0):
        raise ValueError(f"p_tail must be in (0, 1), got {p_tail}")
    t = arr.size
    sorted_l = np.sort(arr)
    # Pass 8B/9B/10B #22 & P1-5: exact rational order statistic & zero-rounding rational tail sum!
    alpha_q = Fraction(t) * Fraction(float(p_tail))
    k = int(alpha_q)
    frac_q = alpha_q - k
    var_idx = max(0, min(t - 1, t - k - 1)) if k < t else 0
    var_val = float(sorted_l[var_idx])
    tail_vals = sorted_l[t - k :] if k > 0 else np.empty(0, dtype=np.float64)
    tail_sum_q = _exact_sum_fraction_1d(tail_vals)
    if frac_q > 0:
        tail_sum_q += frac_q * Fraction(var_val)
    es_val = _fraction_to_fp64(tail_sum_q / alpha_q)
    return var_val, es_val


def euler_cvar_attribution(
    component_losses: np.ndarray,
    *,
    p_tail: float = 0.05,
) -> tuple[np.ndarray, float, float]:
    """Exact non-Gaussian Euler CVaR attribution with discrete atoms (§13.2 #5).

    Pass 10B P1-5: Evaluates portfolio row totals, VaR ordering, tie-splitting, and component
    tail sums strictly in exact ``Fraction`` (ZERO FP64 false ties on cancelling components!).
    """
    comp = _as_unmasked_f64(component_losses, "component_losses")
    if comp.ndim != 2 or comp.shape[0] < 1:
        raise ValueError(f"Expected 2-D [T, K] component losses, got {comp.shape}")
    if not (0.0 < p_tail < 1.0):
        raise ValueError(f"p_tail must be in (0, 1), got {p_tail}")
    t, n_comp = comp.shape
    total_q = [_exact_sum_fraction_1d(comp[i]) for i in range(t)]
    sorted_q = sorted(total_q)

    alpha_q = Fraction(t) * Fraction(float(p_tail))
    k = int(alpha_q)
    frac_q = alpha_q - k
    var_idx = max(0, min(t - 1, t - k - 1)) if k < t else 0
    var_q = sorted_q[var_idx]
    var_val = _fraction_to_fp64(var_q)
    tail_sum_q = sum(sorted_q[t - k :], Fraction(0)) if k > 0 else Fraction(0)
    if frac_q > 0:
        tail_sum_q += frac_q * var_q
    es_val = _fraction_to_fp64(tail_sum_q / alpha_q)

    above_idx = [i for i in range(t) if total_q[i] > var_q]
    bdry_idx = [i for i in range(t) if total_q[i] == var_q]
    n_above = len(above_idx)
    n_at = len(bdry_idx)
    w_bdry_q = ((alpha_q - n_above) / Fraction(n_at)) if n_at > 0 else Fraction(0)

    rc = np.zeros(n_comp, dtype=np.float64)
    above_rows = comp[above_idx] if above_idx else np.empty((0, n_comp), dtype=np.float64)
    bdry_rows = (
        comp[bdry_idx] if (bdry_idx and w_bdry_q > 0) else np.empty((0, n_comp), dtype=np.float64)
    )
    for c in range(n_comp):
        sum_q = Fraction(0)
        if above_rows.shape[0] > 0:
            sum_q += _exact_sum_fraction_1d(above_rows[:, c])
        if bdry_rows.shape[0] > 0:
            sum_q += w_bdry_q * _exact_sum_fraction_1d(bdry_rows[:, c])
        rc[c] = _fraction_to_fp64(sum_q / alpha_q)
    return rc, var_val, es_val


# ---------------------------------------------------------------------------
# Unified Facade Class: StatCertificationEngineV15
# ---------------------------------------------------------------------------


class StatCertificationEngineV15:
    """Clean-room zero-``arch`` statistical certification facade for MARS-TITAN V15."""

    def __init__(
        self,
        *,
        default_block_length: float = 5.0,
        default_n_bootstrap: int = CERT_MIN_BOOTSTRAP_REPLICATES,
        seed: int = 42,
        enforce_cert_floor: bool = False,
    ) -> None:
        self.default_block_length = float(default_block_length)
        self.default_n_bootstrap = int(n_bootstrap := default_n_bootstrap)
        self.seed = int(seed)
        self.enforce_cert_floor = bool(enforce_cert_floor)
        if (
            n_bootstrap < 1
            or not math.isfinite(self.default_block_length)
            or self.default_block_length < 1.0
        ):
            raise ValueError("Invalid default bootstrap settings")
        if self.enforce_cert_floor and n_bootstrap < CERT_MIN_BOOTSTRAP_REPLICATES:
            raise ValueError(
                f"Certification mode requires default_n_bootstrap >= "
                f"{CERT_MIN_BOOTSTRAP_REPLICATES}, got {n_bootstrap}"
            )

    def lo_sharpe(
        self, returns: np.ndarray, *, q: int = 252, rf_per_period: float = 0.0
    ) -> LoSharpeResult:
        return lo_2002_sharpe(returns, q=q, rf_per_period=rf_per_period)

    def sharpe_se_hac(
        self, returns: np.ndarray, *, lags: int | None = None, rf_per_period: float = 0.0
    ) -> float:
        return sharpe_hac_se(returns, lags=lags, rf_per_period=rf_per_period)

    def dsr_eo(
        self,
        observed_sr: float,
        n_trials: int,
        *,
        sr_se: float = 1.0,
        null_mean: float = 0.0,
        discrete_atoms: Sequence[tuple[float, float]] | None = None,
        null_cdf_left: Callable[[float], float] | None = None,
        null_sf_inclusive: Callable[[float], float] | None = None,
    ) -> DSREOResult:
        return dsr_eo(
            observed_sr,
            n_trials,
            sr_se=sr_se,
            null_mean=null_mean,
            discrete_atoms=discrete_atoms,
            null_cdf_left=null_cdf_left,
            null_sf_inclusive=null_sf_inclusive,
        )

    def dsr_ls(
        self,
        observed_sr: float,
        n_trials: int,
        *,
        n_obs: int,
        sr_std: float | None = None,
        skew: float = 0.0,
        kurtosis: float = 3.0,
        family: str = "gumbel",
        effective_trials: float | None = None,
        corr_matrix: np.ndarray | None = None,
    ) -> DSRLSResult:
        return dsr_ls(
            observed_sr,
            n_trials,
            n_obs=n_obs,
            sr_std=sr_std,
            skew=skew,
            kurtosis=kurtosis,
            family=family,
            effective_trials=effective_trials,
            corr_matrix=corr_matrix,
        )

    def dsr_dependent(
        self,
        returns_matrix: np.ndarray,
        *,
        block_length: float | None = None,
        n_bootstrap: int | None = None,
        seed: int | None = None,
        studentized: bool = False,
        enforce_cert_floor: bool | None = None,
    ) -> DependentDSRResult:
        return dsr_dependent_bootstrap(
            returns_matrix,
            block_length=self.default_block_length if block_length is None else block_length,
            n_bootstrap=self.default_n_bootstrap if n_bootstrap is None else n_bootstrap,
            seed=self.seed if seed is None else seed,
            studentized=studentized,
            enforce_cert_floor=(
                self.enforce_cert_floor if enforce_cert_floor is None else enforce_cert_floor
            ),
        )

    def hansen_spa(
        self,
        d: np.ndarray,
        *,
        block_length: float | None = None,
        n_bootstrap: int | None = None,
        seed: int | None = None,
        studentized: bool = True,
    ) -> SPAResult:
        return hansen_spa_test(
            d,
            block_length=self.default_block_length if block_length is None else block_length,
            n_bootstrap=self.default_n_bootstrap if n_bootstrap is None else n_bootstrap,
            seed=self.seed if seed is None else seed,
            studentized=studentized,
        )

    def white_rc(
        self,
        d: np.ndarray,
        *,
        block_length: float | None = None,
        n_bootstrap: int | None = None,
        seed: int | None = None,
    ) -> RealityCheckResult:
        return white_rc_test(
            d,
            block_length=self.default_block_length if block_length is None else block_length,
            n_bootstrap=self.default_n_bootstrap if n_bootstrap is None else n_bootstrap,
            seed=self.seed if seed is None else seed,
        )

    def romano_wolf_stepm(
        self,
        d: np.ndarray,
        *,
        alpha: float = 0.05,
        block_length: float | None = None,
        n_bootstrap: int | None = None,
        seed: int | None = None,
        studentized: bool = True,
    ) -> RomanoWolfResult:
        return romano_wolf_stepm(
            d,
            alpha=alpha,
            block_length=self.default_block_length if block_length is None else block_length,
            n_bootstrap=self.default_n_bootstrap if n_bootstrap is None else n_bootstrap,
            seed=self.seed if seed is None else seed,
            studentized=studentized,
        )

    def wwz26_backtest(
        self,
        losses: np.ndarray,
        var_losses: np.ndarray,
        es_losses: np.ndarray,
        *,
        start_ts_ns: np.ndarray,
        matured_ts_ns: np.ndarray,
        p_tail: float = 0.05,
        gammas: np.ndarray | float | None = None,
        gamma_decided_ts_ns: np.ndarray | None = None,
        delta: float = 0.05,
    ) -> WWZ26BacktestResult:
        return wwz26_e_backtest(
            losses,
            var_losses,
            es_losses,
            start_ts_ns=start_ts_ns,
            matured_ts_ns=matured_ts_ns,
            p_tail=p_tail,
            gammas=gammas,
            gamma_decided_ts_ns=gamma_decided_ts_ns,
            delta=delta,
        )

    def wwz26_backtest_raw_diagnostic(
        self,
        losses: np.ndarray,
        var_losses: np.ndarray,
        es_losses: np.ndarray,
        *,
        p_tail: float = 0.05,
        gammas: np.ndarray | float | None = None,
        delta: float = 0.05,
    ) -> WWZ26BacktestResult:
        return wwz26_e_backtest_raw_diagnostic(
            losses,
            var_losses,
            es_losses,
            p_tail=p_tail,
            gammas=gammas,
            delta=delta,
        )

    def fz0(
        self,
        var_loss: np.ndarray | float,
        es_loss: np.ndarray | float,
        loss: np.ndarray | float,
        *,
        p_tail: float = 0.05,
        l_min: float = -10.0,
    ) -> FZ0Result:
        return fz0_loss(var_loss, es_loss, loss, p_tail=p_tail, l_min=l_min)

    def crps_mix(
        self,
        y: np.ndarray | float,
        quantiles: np.ndarray,
        *,
        tau_grid: Sequence[float] | np.ndarray = CANONICAL_19Q_GRID,
        p_ruin: np.ndarray | float = 0.0,
        ruin_recovery_factor: np.ndarray | float = 0.0,
    ) -> np.ndarray:
        return crps_mix_with_ruin(
            y,
            quantiles,
            tau_grid=tau_grid,
            p_ruin=p_ruin,
            ruin_recovery_factor=ruin_recovery_factor,
        )
