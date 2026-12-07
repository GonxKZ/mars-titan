"""V15 Pure FP64 Fredholm Joint KKT Portfolio Solver (§12.8, Astra Pass #2-#5 P0-3 closure).

Implements:
  - Exact multi-period difference operator `D` (`U = D W - e_1 w_0^T`) and exact closed-form
    spectral norm squared `||D^T D||_2 = 4 * sin^2((2H - 1)*pi / (2*(2H + 1)))`.
  - Exact safe Lipschitz step bound `L_safe = lambda_risk * max_h ||Sigma_h||_2 + ||D^T G_sym D||_2`
    WITHOUT double-multiplying by `||D_I||_inf` (witness: H=1, G_sym=0.25, lambda_risk=0 -> 0.25).
  - Rotation-invariant factor hedge gradient (`O(NK)`, residual ~5.55e-17 FP64) and Grassmann
    subspace distance.
  - Exact box constraint builder harmonized with §12.6: bilateral `u_min = u_max = 0` on
    `TRADING_HALT` / `vol_raw == 0`, directional CN limit-up / limit-down locks, and CN T+1
    `u_min >= -max(0, w_total_before_order - w_locked_buy_today)`.
  - `0/0`-guarded scalar proximal operator `prox_32_box` with explicit `kappa = (3/2) * kappa_raw`
    and safeguarded Newton + bisection neutrality root solver `solve_neutral_prox_step`
    (reproducing both spec fixtures: `kappa_raw=2/3 -> w=(+1,-1)` and
    `kappa_raw=1 -> |w|=0.723828411` with KKT residual < 1e-15).
  - Exact Phase-I LP joint feasibility check with verified mathematical **Farkas infeasibility
    certificate** distinguishing `NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY`,
    `JOINT_CONSTRAINTS_INFEASIBLE`, and `MAX_ITER_UNCONVERGED`.
  - Full multi-period pure-FP64 Primal-Dual Interior-Point + Active-Set Polish joint KKT solver
    with Rockafellar-Uryasev CVaR separating objective penalty `a_cvar` and explicit CVaR cap
    multiplier `eta_cvar` (`sum_m nu_{h,m} = a_cvar + eta_cvar`,
    `nu_{h,m} + q_{h,m} = (a_cvar + eta_cvar)/(p*M)`),
    solving the `a_cvar = 0, eta_cvar > 0` active-cap case and verifying all 4 KKT residual blocks
    to `<= 1e-12`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction
from typing import Literal

import numpy as np
from scipy.optimize import linprog

from mars_titan.v15.contracts.types import TradabilityBit, _fmt_safe_int, is_strict_int


def _as_strict_f64(val: object, name: str) -> np.ndarray:
    """Coerce ``val`` to float64 ndarray, rejecting MaskedArray and bool/timedelta64/datetime64."""
    if isinstance(val, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray (masked entries forbidden)")
    if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be real numeric, got {type(val).__name__}")
    raw = np.asarray(val)
    if raw.dtype.kind in ("m", "M", "c", "U", "S", "V"):
        raise TypeError(f"{name} requires real numeric dtype, got {raw.dtype}")
    if raw.dtype in (np.dtype(np.float16), np.dtype(np.longdouble)):
        raise TypeError(f"{name} forbids reduced/extended float dtype {raw.dtype} (#1934)")
    return np.asarray(raw, dtype=np.float64)


def _dyadic_prescale_f64(arr: np.ndarray) -> np.ndarray:
    """Exact 0-ULP power-of-2 prescaling to prevent overflow/underflow in QR."""
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return arr
    mag = float(np.max(np.abs(arr)))
    if mag == 0.0:
        return arr
    _, exp2 = math.frexp(mag)
    return np.ldexp(arr, -exp2)


def _fro_norm_scaled(arr: np.ndarray) -> float:
    """Underflow/overflow-safe compensated Frobenius norm via dyadic prescaling."""
    if arr.size == 0:
        return 0.0
    mag = float(np.max(np.abs(arr)))
    if not math.isfinite(mag) or mag == 0.0:
        return mag
    _, exp2 = math.frexp(mag)
    scaled = np.ldexp(arr, -exp2).ravel()
    return math.ldexp(math.sqrt(math.fsum((scaled * scaled).tolist())), exp2)


__all__ = [
    "FarkasCertificate",
    "FredholmDualVariables",
    "FredholmKKTResiduals",
    "FredholmProblem",
    "FredholmSolution",
    "FredholmStatus",
    "build_box_constraints_v15",
    "build_difference_operator",
    "compute_safe_lipschitz",
    "exact_dtd_spectral_norm_sq",
    "grassmann_subspace_distance",
    "prox_32_box",
    "rot_invariant_factor_grad",
    "solve_fredholm_joint_kkt",
    "solve_neutral_prox_step",
    "validate_farkas_certificate",
    "verify_kkt_residuals",
]


class FredholmStatus(IntEnum):
    """Explicit solver status (distinguishing infeasibility, numerical failure, max-iter)."""

    OPTIMAL = 0
    NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY = 1
    JOINT_CONSTRAINTS_INFEASIBLE = 2
    MAX_ITER_UNCONVERGED = 3
    NUMERICAL_INCONCLUSIVE = 4


@dataclass(frozen=True, slots=True)
class FarkasCertificate:
    """Verified mathematical Farkas certificate of primal infeasibility.

    For `A_eq x = b_eq`, `A_ub x <= b_ub`:
      `y_ub >= 0`, `||A_eq^T y_eq + A_ub^T y_ub||_inf <= tol`,
      and `b_eq^T y_eq + b_ub^T y_ub < 0`.
    """

    y_eq: np.ndarray
    y_ub: np.ndarray
    dual_norm_residual: float
    strict_negative_rhs: float
    is_valid: bool


@dataclass(frozen=True, slots=True)
class FredholmKKTResiduals:
    """All 4 mandatory KKT residual blocks (§12.8 L688-691)."""

    primal_feasibility: (
        float  # max(dynamics, neutrality, boxes, factors, gross L1, CVaR epigraph/cap)
    )
    dual_feasibility: (
        float  # max violation of eta >= 0, lam_gross >= 0, nu >= 0, q >= 0, box/fac duals >= 0
    )
    stationarity_W: float
    stationarity_U: float
    stationarity_zeta: float  # max_h |sum_m nu_{h,m} - (a_cvar_h + eta_cvar_h)|
    stationarity_s: float  # max_{h,m} |nu_{h,m} + q_{h,m} - (a_cvar_h + eta_cvar_h)/(p*M)|
    complementarity: float
    max_residual: float


@dataclass(frozen=True, slots=True)
class FredholmDualVariables:
    """Complete primal-dual multiplier set for §12.8 KKT verification."""

    Y_dyn: np.ndarray  # [H, N] dual of D W - e_1 w_0^T - U = 0
    mu_neutral: np.ndarray  # [H] dual of 1^T w_h = 0
    lam_u_lo: np.ndarray  # [H, N] >= 0 dual of u_min - u <= 0
    lam_u_hi: np.ndarray  # [H, N] >= 0 dual of u - u_max <= 0
    lam_fac_lo: np.ndarray | None  # [H, K] >= 0 dual of -B^T w - eps_f <= 0
    lam_fac_hi: np.ndarray | None  # [H, K] >= 0 dual of B^T w - eps_f <= 0
    lam_gross: np.ndarray | None  # [H] >= 0 dual of ||w_h||_1 - G_max <= 0
    lam_w_abs_pos: np.ndarray | None  # [H, N] >= 0 subgradient split w_h - t_h <= 0
    lam_w_abs_neg: np.ndarray | None  # [H, N] >= 0 subgradient split -w_h - t_h <= 0
    eta_cvar: np.ndarray  # [H] >= 0 dual of explicit CVaR cap <= cvar_max
    nu_scen: np.ndarray | None  # [H, M] >= 0 dual of -r_m^T w_h - zeta_h - s_{h,m} <= 0
    q_slack: np.ndarray | None  # [H, M] >= 0 dual of -s_{h,m} <= 0


@dataclass(frozen=True, slots=True)
class FredholmProblem:
    """Complete multi-period Fredholm convex portfolio optimization problem (§12.8 L669)."""

    mu_hat: np.ndarray  # [H, N] expected return alpha vector per period
    w0: np.ndarray  # [N] initial inventory
    u_min: np.ndarray  # [H, N] lower trade box
    u_max: np.ndarray  # [H, N] upper trade box
    sigma: np.ndarray | None = None  # [H, N, N] or [N, N] PSD covariance matrices
    lambda_risk: float = 0.0
    G_sym: np.ndarray | None = None  # [H*N, H*N] or [H, H] or [N] symmetric PSD OW matrix
    c_l1: np.ndarray | None = None  # [H, N] linear cost >= 0
    gamma_l2: np.ndarray | None = None  # [H, N] quadratic cost >= 0
    kappa_raw: np.ndarray | None = (
        None  # [H, N] 3/2 impact coeff (>=0; deriv uses kappa=1.5*kappa_raw!)
    )
    enforce_neutrality: bool = True
    B_factors: np.ndarray | None = None  # [H, N, K] or [N, K] factor loadings
    eps_factor: np.ndarray | float | None = None  # [K] or scalar >= 0
    gross_l1_max: np.ndarray | float | None = None  # [H] or scalar >= 0
    scenarios: np.ndarray | None = None  # [M, N] matured return scenarios r_m
    p_tail: float = 0.05  # tail probability in (0, 1)
    a_cvar: np.ndarray | float = 0.0  # objective CVaR penalty weight >= 0 (separate from eta_cvar!)
    cvar_max: np.ndarray | float | None = None  # explicit CVaR upper bound (optional)

    def __post_init__(self) -> None:
        # 10A-P0-1 + 10A-P1-6: Fail closed on NaN, non-finite inputs, or negative lambda_risk!
        if isinstance(self.enforce_neutrality, bool) is False:
            raise TypeError(
                f"enforce_neutrality must be bool, got {type(self.enforce_neutrality).__name__}"
            )
        if isinstance(
            self.lambda_risk, (bool, np.bool_, np.timedelta64, np.datetime64)
        ) or not isinstance(self.lambda_risk, (int, float, np.floating, np.integer)):
            raise ValueError(
                "lambda_risk must be finite >= 0.0, "
                f"got {_fmt_safe_int(self.lambda_risk)} (10A-P1-6)"
            )
        try:
            lr_f = float(self.lambda_risk)
        except OverflowError:
            raise ValueError(
                f"lambda_risk overflows float64: {_fmt_safe_int(self.lambda_risk)} (10A-P1-6)"
            ) from None
        if not math.isfinite(lr_f) or lr_f < 0.0:
            raise ValueError(
                f"lambda_risk must be finite >= 0.0, got {self.lambda_risk!r} (10A-P1-6)"
            )
        if isinstance(
            self.p_tail, (bool, np.bool_, np.timedelta64, np.datetime64)
        ) or not isinstance(self.p_tail, (int, float, np.floating, np.integer)):
            raise ValueError(f"p_tail must be finite in (0, 1), got {_fmt_safe_int(self.p_tail)}")
        try:
            pt_f = float(self.p_tail)
        except OverflowError:
            raise ValueError(f"p_tail overflows float64: {_fmt_safe_int(self.p_tail)}") from None
        if not math.isfinite(pt_f) or not (0.0 < pt_f < 1.0):
            raise ValueError(f"p_tail must be finite in (0, 1), got {self.p_tail!r}")

        for name, val in (
            ("mu_hat", self.mu_hat),
            ("w0", self.w0),
            ("sigma", self.sigma),
            ("G_sym", self.G_sym),
            ("c_l1", self.c_l1),
            ("gamma_l2", self.gamma_l2),
            ("kappa_raw", self.kappa_raw),
            ("B_factors", self.B_factors),
            ("scenarios", self.scenarios),
            ("a_cvar", self.a_cvar),
        ):
            if val is not None:
                arr = _as_strict_f64(val, f"FredholmProblem.{name}")
                if not bool(np.all(np.isfinite(arr))):
                    raise ValueError(
                        f"FredholmProblem.{name} must contain only finite values (10A-P0-1)"
                    )

        u_lo = _as_strict_f64(self.u_min, "FredholmProblem.u_min")
        u_hi = _as_strict_f64(self.u_max, "FredholmProblem.u_max")
        if bool(np.any(np.isnan(u_lo))) or bool(np.any(np.isposinf(u_lo))):
            raise ValueError("FredholmProblem.u_min must not contain NaN or +inf (10A-P0-1)")
        if bool(np.any(np.isnan(u_hi))) or bool(np.any(np.isneginf(u_hi))):
            raise ValueError("FredholmProblem.u_max must not contain NaN or -inf (10A-P0-1)")
        for name, val in (
            ("eps_factor", self.eps_factor),
            ("gross_l1_max", self.gross_l1_max),
        ):
            if val is not None:
                arr = _as_strict_f64(val, f"FredholmProblem.{name}")
                if bool(np.any(np.isnan(arr))) or bool(np.any(arr < 0.0)):
                    raise ValueError(
                        f"FredholmProblem.{name} must be >= 0 (or +inf) with no NaN (10A-P0-1)"
                    )
        if self.cvar_max is not None:
            cm_arr = _as_strict_f64(self.cvar_max, "FredholmProblem.cvar_max")
            if bool(np.any(np.isnan(cm_arr))) or bool(np.any(np.isneginf(cm_arr))):
                raise ValueError("FredholmProblem.cvar_max must not contain NaN or -inf (10A-P0-1)")


@dataclass(frozen=True, slots=True)
class FredholmSolution:
    """Complete primal + dual + KKT residual + Farkas certificate solution."""

    status: FredholmStatus
    W: np.ndarray  # [H, N]
    U: np.ndarray  # [H, N]
    zeta: np.ndarray | None  # [H]
    s: np.ndarray | None  # [H, M]
    objective_value: float
    duals: FredholmDualVariables | None
    residuals: FredholmKKTResiduals | None
    farkas: FarkasCertificate | None
    n_iter: int


# ---------------------------------------------------------------------------
# Exact Multi-Period Difference Operator, Spectral Norm & Lipschitz Bound
# ---------------------------------------------------------------------------


def build_difference_operator(H: int) -> np.ndarray:
    """Construct H x H temporal difference operator D: (D W)_0 = w_0, (D W)_h = w_h - w_{h-1}."""
    if H < 1:
        raise ValueError(f"H must be >= 1, got {H}")
    D = np.eye(H, dtype=np.float64)
    for h in range(1, H):
        D[h, h - 1] = -1.0
    return D


def exact_dtd_spectral_norm_sq(H: int) -> float:
    """Exact closed-form ||D^T D||_2 = 4 * sin^2((2H - 1)*pi / (2*(2H + 1))) (§12.8 L676)."""
    if H < 1:
        raise ValueError(f"H must be >= 1, got {H}")
    s = math.sin(((2 * H - 1) * math.pi) / (2.0 * (2 * H + 1)))
    return 4.0 * s * s


def _assert_symmetric_psd_matrix(mat: np.ndarray, label: str) -> None:
    """Scale-invariant symmetric PSD certification (9A-P1-7 / P1-8).

    Rejects:
      1. Any strictly negative diagonal entry (`mat[i, i] < 0.0`).
      2. Any non-zero coupling in a zero-diagonal row/column (`|mat[i, j]| > 1e-12 * scale`).
      3. Negative eigenvalues exceeding `min(1e-12 * scale, 1e-9)` on the raw matrix OR
         exceeding `-1e-12` on the diagonal-congruence normalized matrix `D^{-1/2} M D^{-1/2}`
         (catches ill-conditioned indefinite matrices like `diag(1e14, -50.0)` and
         `block_diag(1e14, [[1, 10], [10, 1]])`!).
    """
    if mat.size == 0:
        return
    diag = np.diag(mat)
    if bool(np.any(diag < 0.0)):
        min_d = float(np.min(diag))
        raise ValueError(
            f"{label} must be symmetric positive semidefinite "
            f"(negative diagonal entry={min_d:.3e}) (9A-P1-7)"
        )
    eigs = np.linalg.eigvalsh(mat)
    min_ev = float(eigs[0])
    scale = max(1.0, float(np.max(np.abs(eigs))))
    abs_tol = min(1e-12 * scale, 1e-9)
    if min_ev < -abs_tol:
        raise ValueError(
            f"{label} must be symmetric positive semidefinite "
            f"(min eigenvalue={min_ev:.3e}) (9A-P1-7)"
        )
    pos = diag > 0.0
    if bool(np.any(~pos)):
        # 11A P1-5: By Cauchy-Schwarz (m_ij^2 <= m_ii * m_jj = 0), ANY zero-diagonal row of a
        # symmetric PSD matrix MUST be identically zero (kills block_diag(1e14, [[0,5e-10],..])).
        if bool(np.any(mat[~pos, :] != 0.0)):
            off_zero = float(np.max(np.abs(mat[~pos, :])))
            raise ValueError(
                f"{label} must be symmetric positive semidefinite "
                f"(non-zero off-diagonal={off_zero:.3e} on zero-diagonal row) (9A-P1-7)"
            )
    if bool(np.any(pos)):
        sub = mat[np.ix_(pos, pos)]
        inv_sqrt_d = 1.0 / np.sqrt(diag[pos])
        with np.errstate(over="ignore", invalid="ignore"):
            norm_sub = (sub * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
            norm_sub = 0.5 * (norm_sub + norm_sub.T)
        if not bool(np.all(np.isfinite(norm_sub))):
            raise ValueError(
                f"{label} must be symmetric positive semidefinite "
                "(non-finite diagonal-congruence normalization) (9A-P1-7)"
            )
        min_norm_ev = float(np.linalg.eigvalsh(norm_sub)[0])
        if min_norm_ev < -1e-12:
            raise ValueError(
                f"{label} must be symmetric positive semidefinite "
                f"(normalized min eigenvalue={min_norm_ev:.3e}) (9A-P1-7)"
            )


def _expand_G_sym_full(G_sym: np.ndarray | None, H: int, N: int) -> np.ndarray:
    """Expand G_sym into exact symmetric PSD [H*N, H*N] matrix (9A-P1-7 PSD check)."""
    hn = H * N
    if G_sym is None:
        return np.zeros((hn, hn), dtype=np.float64)
    g = _as_strict_f64(G_sym, "G_sym")
    if not bool(np.all(np.isfinite(g))):
        raise ValueError("G_sym must contain only finite values (9A-P1-7)")
    if g.ndim == 0:
        out = float(g) * np.eye(hn, dtype=np.float64)
    elif g.shape == (N,):
        out = np.kron(np.eye(H, dtype=np.float64), np.diag(g))
    elif g.shape == (H, H):
        out = np.kron(0.5 * (g + g.T), np.eye(N, dtype=np.float64))
    elif g.shape == (N, N):
        out = np.kron(np.eye(H, dtype=np.float64), 0.5 * (g + g.T))
    elif g.shape == (hn, hn):
        out = 0.5 * (g + g.T)
    else:
        raise ValueError(f"incompatible G_sym shape {g.shape} for H={H}, N={N}")
    _assert_symmetric_psd_matrix(out, "G_sym")
    return out


def _expand_sigma_3d(sigma: np.ndarray | None, H: int, N: int) -> np.ndarray:
    if sigma is None:
        return np.zeros((H, N, N), dtype=np.float64)
    s = _as_strict_f64(sigma, "sigma")
    if not bool(np.all(np.isfinite(s))):
        raise ValueError("sigma must contain only finite values (9A-P1-7)")
    if s.shape == (N, N):
        s_sym = 0.5 * (s + s.T)
        out = np.broadcast_to(s_sym[None, :, :], (H, N, N)).copy()
    elif s.shape == (H, N, N):
        out = 0.5 * (s + np.swapaxes(s, -1, -2))
    else:
        raise ValueError(f"incompatible sigma shape {s.shape} for H={H}, N={N}")
    for h in range(H):
        _assert_symmetric_psd_matrix(out[h], f"sigma[{h}]")
    return out


def compute_safe_lipschitz(
    H: int,
    N: int,
    *,
    lambda_risk: float = 0.0,
    sigma: np.ndarray | None = None,
    G_sym: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute exact safe Lipschitz constant `L_safe` AND upper bound WITHOUT double ||D_I||_inf.

    Returns `(L_exact, L_upper_bound)` where:
      - `L_exact = lambda_risk * max_h ||Sigma_h||_2 + ||(D kron I_N)^T G_sym (D kron I_N)||_2`
      - `L_upper_bound = lambda_risk * max_h ||Sigma_h||_2 + ||D^T D||_2 * ||G_sym||_2`

    Witness (§12.8 L678): H=1, G_sym=0.25*I, lambda_risk=0 => L_exact = 0.25 (NOT 0.0625!).
    """
    sig_3d = _expand_sigma_3d(sigma, H, N)
    max_sig_norm = 0.0
    if lambda_risk > 0.0 and sigma is not None:
        for h in range(H):
            ev = float(np.linalg.eigvalsh(sig_3d[h])[-1])
            max_sig_norm = max(max_sig_norm, max(0.0, ev))
    risk_part = float(lambda_risk) * max_sig_norm

    G_full = _expand_G_sym_full(G_sym, H, N)
    if not np.any(G_full):
        return risk_part, risk_part
    D_kron = np.kron(build_difference_operator(H), np.eye(N, dtype=np.float64))
    dtgd = D_kron.T @ G_full @ D_kron
    dtgd = 0.5 * (dtgd + dtgd.T)
    norm_dtgd = max(0.0, float(np.linalg.eigvalsh(dtgd)[-1]))
    norm_g = max(0.0, float(np.linalg.eigvalsh(G_full)[-1]))
    dtd_sq = exact_dtd_spectral_norm_sq(H)
    return risk_part + norm_dtgd, risk_part + dtd_sq * norm_g


# ---------------------------------------------------------------------------
# Rotation-Invariant Factor Gradient & Grassmann Distance (§12.8 L673-675)
# ---------------------------------------------------------------------------


def rot_invariant_factor_grad(
    B_t: np.ndarray,
    sigma_drv_t: np.ndarray,
    B_prev: np.ndarray,
    sigma_drv_prev: np.ndarray,
    w_prev: np.ndarray,
) -> np.ndarray:
    """O(NK) rotation-invariant factor risk drift gradient:
    `B_t (Sigma_drv_t (B_t^T w)) - B_{t-1} (Sigma_drv_{t-1} (B_{t-1}^T w))`.
    Invariant to simultaneous basis rotation `(B -> B R, Sigma -> R^T Sigma R)` to ~1e-16 FP64.
    """
    Bt = _as_strict_f64(B_t, "B_t")
    St = _as_strict_f64(sigma_drv_t, "sigma_drv_t")
    Bp = _as_strict_f64(B_prev, "B_prev")
    Sp = _as_strict_f64(sigma_drv_prev, "sigma_drv_prev")
    wp = _as_strict_f64(w_prev, "w_prev")
    return Bt @ (St @ (Bt.T @ wp)) - Bp @ (Sp @ (Bp.T @ wp))


def grassmann_subspace_distance(B_t: np.ndarray, B_prev: np.ndarray) -> float:
    """Grassmann projection distance `||P_t - P_{t-1}||_F = sqrt(2 * sum_i sin^2(theta_i))`.

    Uses Björck–Golub orthogonal residual `res = Q_p - Q_t (Q_t^T Q_p)` with one
    re-orthogonalization step when `||res||_F < 0.5` and 0-ULP dyadic prescaling
    to avoid catastrophic cancellation for small principal angles.
    """
    Bt = _dyadic_prescale_f64(_as_strict_f64(B_t, "B_t"))
    Bp = _dyadic_prescale_f64(_as_strict_f64(B_prev, "B_prev"))
    Qt, _ = np.linalg.qr(Bt, mode="reduced")
    Qp, _ = np.linalg.qr(Bp, mode="reduced")
    kt = Qt.shape[1]
    kp = Qp.shape[1]
    if kt < kp:
        Qt, Qp = Qp, Qt
        kt, kp = kp, kt
    res = Qp - Qt @ (Qt.T @ Qp)
    r_norm = _fro_norm_scaled(res)
    if r_norm < 0.5:
        res = res - Qt @ (Qt.T @ res)
        r_norm = _fro_norm_scaled(res)
    if kt == kp:
        return math.sqrt(2.0) * r_norm
    return math.hypot(math.sqrt(float(kt - kp)), math.sqrt(2.0) * r_norm)


# ---------------------------------------------------------------------------
# Exact Box Constraints Builder (§12.6, §12.8 L681)
# ---------------------------------------------------------------------------


def build_box_constraints_v15(
    w_total_before_order: np.ndarray,
    tradability_bits: np.ndarray,
    *,
    base_u_min: np.ndarray | float = -np.inf,
    base_u_max: np.ndarray | float = np.inf,
    vol_raw: np.ndarray | None = None,
    w_locked_buy_today: np.ndarray | None = None,
    is_cn_t1: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact per-asset trade boxes `[u_min, u_max]` harmonized with §12.6 and §12.8.

    - `TRADING_HALT` or `vol_raw == 0`: bilateral `u_min = u_max = 0.0` (blocks buy AND sell!)
    - `LIMIT_DOWN`: `u_min = 0.0` (blocks sells, allows buys)
    - `LIMIT_UP`: `u_max = 0.0` (blocks buys, allows sells)
    - `CN T+1` (or `CN_T1_LOCK`): `u_min >= -max(0.0, w_total_before_order - w_locked_buy_today)`
      (where `w_total_before_order` is TOTAL inventory immediately before the order, so
      100 settled + 10 bought today -> sellable_start = 100 -> 100 legal, 101 blocked!)
    """
    w_tot = _as_strict_f64(w_total_before_order, "w_total_before_order").reshape(-1)
    n = w_tot.size
    if isinstance(tradability_bits, np.ma.MaskedArray):
        raise TypeError("tradability_bits must not be a numpy.ma.MaskedArray")
    bits = np.asarray(tradability_bits, dtype=np.uint32).reshape(n)
    u_lo = np.broadcast_to(_as_strict_f64(base_u_min, "base_u_min"), (n,)).copy()
    u_hi = np.broadcast_to(_as_strict_f64(base_u_max, "base_u_max"), (n,)).copy()

    # CN T+1 sellable settled inventory bound
    locked = (
        np.zeros(n, dtype=np.float64)
        if w_locked_buy_today is None
        else _as_strict_f64(w_locked_buy_today, "w_locked_buy_today").reshape(n)
    )
    t1_mask = np.ones(n, dtype=bool) if is_cn_t1 else ((bits & int(TradabilityBit.CN_T1_LOCK)) != 0)
    if bool(t1_mask.any()):
        sellable_start = np.maximum(0.0, w_tot - locked)
        u_lo = np.where(t1_mask, np.maximum(u_lo, -sellable_start), u_lo)

    # Directional limit locks
    lim_down = (bits & int(TradabilityBit.LIMIT_DOWN)) != 0
    lim_up = (bits & int(TradabilityBit.LIMIT_UP)) != 0
    u_lo = np.where(lim_down, np.maximum(u_lo, 0.0), u_lo)
    u_hi = np.where(lim_up, np.minimum(u_hi, 0.0), u_hi)

    # Bilateral halt / zero-volume lock (blocks BOTH buys and sells!)
    halted = (bits & int(TradabilityBit.HALTED)) != 0
    if vol_raw is not None:
        v_r = _as_strict_f64(vol_raw, "vol_raw").reshape(n)
        halted = halted | (~np.isfinite(v_r)) | (v_r <= 0.0)
    u_lo = np.where(halted, 0.0, u_lo)
    u_hi = np.where(halted, 0.0, u_hi)

    return u_lo, u_hi


# ---------------------------------------------------------------------------
# 0/0-Guarded Scalar Proximal & Safeguarded Newton Neutrality Root (§12.8 L679-686)
# ---------------------------------------------------------------------------


def prox_32_box(
    z: np.ndarray,
    *,
    alpha: float,
    c_l1: np.ndarray | float = 0.0,
    gamma_l2: np.ndarray | float = 0.0,
    kappa_raw: np.ndarray | float = 0.0,
    u_min: np.ndarray | float = -np.inf,
    u_max: np.ndarray | float = np.inf,
) -> tuple[np.ndarray, np.ndarray]:
    """0/0-guarded prox of `alpha*(c|u| + (gamma/2)u^2 + kappa_raw|u|^{3/2}) + I_[u_min, u_max]`.

    Uses explicit convention `kappa = (3/2) * kappa_raw` (§12.8 L679).
    Returns `(u_prox, d_prox_dz)` where `d_prox_dz` is the exact active derivative.
    """
    zv = _as_strict_f64(z, "z")
    if isinstance(alpha, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"alpha must be finite float > 0, got {type(alpha).__name__} ({alpha!r})")
    al = float(alpha)
    if (not math.isfinite(al)) or al <= 0.0:
        raise ValueError(f"alpha must be finite and > 0, got {al}")
    c = np.broadcast_to(_as_strict_f64(c_l1, "c_l1"), zv.shape)
    gam = np.broadcast_to(_as_strict_f64(gamma_l2, "gamma_l2"), zv.shape)
    kr = np.broadcast_to(_as_strict_f64(kappa_raw, "kappa_raw"), zv.shape)
    lo = np.broadcast_to(_as_strict_f64(u_min, "u_min"), zv.shape)
    hi = np.broadcast_to(_as_strict_f64(u_max, "u_max"), zv.shape)
    if (
        not bool(np.all(np.isfinite(zv)))
        or not bool(np.all(np.isfinite(c)))
        or not bool(np.all(np.isfinite(gam)))
        or not bool(np.all(np.isfinite(kr)))
        or bool(np.any(c < 0.0))
        or bool(np.any(gam < 0.0))
        or bool(np.any(kr < 0.0))
        or bool(np.any(np.isnan(lo)))
        or bool(np.any(np.isnan(hi)))
        or bool(np.any(np.isposinf(lo)))
        or bool(np.any(np.isneginf(hi)))
    ):
        raise ValueError("prox_32_box received NaN, invalid non-finite, or negative convex cost")

    x = np.maximum(np.abs(zv) - al * c, 0.0)
    a = 1.0 + al * gam
    b = al * 1.5 * kr  # kappa = (3/2) * kappa_raw!

    # 0/0-guarded & overflow-safe branch: x == 0 -> s = 0, u_unclipped = 0
    s_ax = np.sqrt(a) * np.sqrt(x)
    disc = np.hypot(b, 2.0 * s_ax)
    denom = b + disc
    s = np.where(x > 0.0, (2.0 * x) / np.where(x > 0.0, denom, 1.0), 0.0)
    with np.errstate(over="ignore"):
        u_mag = np.where(b == 0.0, x / a, s * s)
    u_raw = np.sign(zv) * u_mag
    u = np.clip(u_raw, lo, hi)

    # Exact derivative: 2*s / sqrt(b^2 + 4*a*x) strictly inside (lo, hi) and x > 0
    in_interior = (x > 0.0) & (u_raw > lo) & (u_raw < hi)
    # Note: when b == 0 and x > 0, 2*s / sqrt(4*a*x) = 2*sqrt(x/a) / (2*sqrt(a*x)) = 1/a!
    deriv = np.where(
        in_interior,
        np.where(
            b == 0.0,
            1.0 / a,
            np.where(disc > 0.0, (2.0 * s) / np.where(disc > 0.0, disc, 1.0), 1.0 / a),
        ),
        0.0,
    )
    return u, deriv


def solve_neutral_prox_step(
    v: np.ndarray,
    w0: np.ndarray,
    *,
    alpha: float = 1.0,
    c_l1: np.ndarray | float = 0.0,
    gamma_l2: np.ndarray | float = 0.0,
    kappa_raw: np.ndarray | float = 0.0,
    u_min: np.ndarray | float = -np.inf,
    u_max: np.ndarray | float = np.inf,
    tol: float = 1e-14,
    max_iter: int = 100,
) -> tuple[FredholmStatus, np.ndarray, np.ndarray, float, float]:
    """Solve single-period neutral proximal step `sum_i [w0_i + prox_box(v_i - w0_i - mu)] = 0`.

    Returns `(status, w, u, mu, kkt_residual)`:
      - Pre-checks `0 in [sum(w0 + u_min), sum(w0 + u_max)]` in exact `Fraction` arithmetic
        BEFORE Newton; if violated beyond `tol`, returns `NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY`
        preserving trapped inventory `w = w0`.
      - Safeguarded Newton + bisection with dynamic `mu` bracketing up to FP64 limits.
      - Certifies `FredholmStatus.OPTIMAL` **iff** post-FP64 exact `Fraction` neutrality,
        box feasibility, and first-order subgradient stationarity ALL satisfy `kkt_res <= tol`
        (11A P0-2).
    """
    if isinstance(alpha, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"alpha must be finite float > 0, got {type(alpha).__name__} ({alpha!r})")
    al = float(alpha)
    if (not math.isfinite(al)) or al <= 0.0:
        raise ValueError(f"alpha must be finite and > 0, got {al}")
    if isinstance(tol, (bool, np.bool_, np.timedelta64, np.datetime64)):
        raise TypeError(f"tol must be finite float >= 0, got {type(tol).__name__} ({tol!r})")
    tol_f = float(tol)
    if (not math.isfinite(tol_f)) or tol_f < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol_f}")
    if not is_strict_int(max_iter):
        raise TypeError(f"max_iter must be non-bool int >= 1, got {_fmt_safe_int(max_iter)}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {_fmt_safe_int(max_iter)}")

    vv = _as_strict_f64(v, "v").reshape(-1)
    w0v = _as_strict_f64(w0, "w0").reshape(-1)
    if vv.size == 0 or vv.size != w0v.size:
        raise ValueError(
            f"v and w0 must be non-empty with equal size, got {vv.size} and {w0v.size}"
        )
    n = vv.size
    lo = np.broadcast_to(_as_strict_f64(u_min, "u_min"), (n,)).copy()
    hi = np.broadcast_to(_as_strict_f64(u_max, "u_max"), (n,)).copy()
    c_arr = np.broadcast_to(_as_strict_f64(c_l1, "c_l1"), (n,))
    g_arr = np.broadcast_to(_as_strict_f64(gamma_l2, "gamma_l2"), (n,))
    k_arr = np.broadcast_to(_as_strict_f64(kappa_raw, "kappa_raw"), (n,))
    if (
        not bool(np.all(np.isfinite(vv)))
        or not bool(np.all(np.isfinite(w0v)))
        or not bool(np.all(np.isfinite(c_arr)))
        or not bool(np.all(np.isfinite(g_arr)))
        or not bool(np.all(np.isfinite(k_arr)))
        or bool(np.any(c_arr < 0.0))
        or bool(np.any(g_arr < 0.0))
        or bool(np.any(k_arr < 0.0))
        or bool(np.any(np.isnan(lo)))
        or bool(np.any(np.isnan(hi)))
        or bool(np.any(np.isposinf(lo)))
        or bool(np.any(np.isneginf(hi)))
    ):
        raise ValueError(
            "solve_neutral_prox_step received NaN, invalid non-finite, or negative convex cost"
        )
    if bool(np.any(lo > hi)):
        return (
            FredholmStatus.NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY,
            w0v.copy(),
            np.zeros(n, dtype=np.float64),
            0.0,
            math.inf,
        )

    # 10A-P0-2 / 11A P0-2: Exact Fraction feasibility & neutrality sums (immune to 2^54 cancel!)
    def _exact_sum_w0_plus_frac(u_vec: np.ndarray) -> Fraction | None:
        if bool(np.any(~np.isfinite(u_vec))):
            return None
        tot = Fraction(0)
        for i_f in range(n):
            tot += Fraction(float(w0v[i_f])) + Fraction(float(u_vec[i_f]))
        return tot

    def _exact_sum_w0_plus(u_vec: np.ndarray) -> float:
        if bool(np.any(np.isneginf(u_vec))):
            return -math.inf
        if bool(np.any(np.isposinf(u_vec))):
            return math.inf
        tot = Fraction(0)
        for i_f in range(n):
            tot += Fraction(float(w0v[i_f])) + Fraction(float(u_vec[i_f]))
        return float(tot)

    s_min_frac = _exact_sum_w0_plus_frac(lo)
    s_max_frac = _exact_sum_w0_plus_frac(hi)
    tol_frac = Fraction(tol_f)
    if s_min_frac is not None and s_min_frac > tol_frac:
        return (
            FredholmStatus.NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY,
            w0v.copy(),
            np.zeros(n, dtype=np.float64),
            0.0,
            float(s_min_frac),
        )
    if s_max_frac is not None and s_max_frac < -tol_frac:
        return (
            FredholmStatus.NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY,
            w0v.copy(),
            np.zeros(n, dtype=np.float64),
            0.0,
            float(-s_max_frac),
        )

    base = vv - w0v
    if not bool(np.all(np.isfinite(base))):
        return (
            FredholmStatus.NUMERICAL_INCONCLUSIVE,
            w0v.copy(),
            np.zeros(n, dtype=np.float64),
            0.0,
            math.inf,
        )

    def _eval(mu_val: float) -> tuple[float, float, np.ndarray]:
        z_m = base - mu_val
        if not bool(np.all(np.isfinite(z_m))):
            # Overflow in base - mu_val: saturate to finite box bounds or +/-inf direction
            u_sat = np.where(z_m > 0.0, hi, np.where(z_m < 0.0, lo, 0.0))
            return _exact_sum_w0_plus(u_sat), 0.0, u_sat
        u_m, du_m = prox_32_box(
            z_m,
            alpha=al,
            c_l1=c_arr,
            gamma_l2=g_arr,
            kappa_raw=k_arr,
            u_min=lo,
            u_max=hi,
        )
        # f(mu) = sum(w0 + u(mu)) evaluated in exact Fraction arithmetic (10A-P0-2)
        return _exact_sum_w0_plus(u_m), -float(np.sum(du_m)), u_m

    # Establish strict bracket [mu_lo, mu_hi] with f(mu_lo) >= 0 >= f(mu_hi)
    hit_max_iter = False
    f0, _, u0 = _eval(0.0)
    if abs(f0) <= tol_f:
        mu = 0.0
        u_cur = u0
    else:
        scale_b = float(np.max(np.abs(base)))
        scale_g = 1.0 + al * float(np.max(g_arr))
        raw_step = scale_b * scale_g + al * float(np.max(c_arr)) + 1.0
        step = raw_step if (math.isfinite(raw_step) and 1.0 <= raw_step <= 1e290) else 1.0
        max_mu = 1e300
        if f0 > 0.0:
            mu_lo, mu_hi = 0.0, step
            while _eval(mu_hi)[0] > 0.0:
                if mu_hi >= max_mu:
                    break
                mu_lo = mu_hi
                nxt = mu_hi * 2.0
                mu_hi = nxt if (math.isfinite(nxt) and nxt <= max_mu) else max_mu
        else:
            mu_lo, mu_hi = -step, 0.0
            while _eval(mu_lo)[0] < 0.0:
                if mu_lo <= -max_mu:
                    break
                mu_hi = mu_lo
                nxt = mu_lo * 2.0
                mu_lo = nxt if (math.isfinite(nxt) and nxt >= -max_mu) else -max_mu

        mu = 0.5 * (mu_lo + mu_hi)
        u_cur = u0
        for it in range(max_iter):
            fm, dfm, u_cur = _eval(mu)
            if abs(fm) <= tol_f:
                break
            if fm > 0.0:
                mu_lo = mu
            else:
                mu_hi = mu
            if it == max_iter - 1:
                hit_max_iter = True
                break
            if abs(dfm) > 0.0 and math.isfinite(fm / dfm):
                cand = mu - fm / dfm
                mu = cand if (mu_lo < cand < mu_hi) else 0.5 * (mu_lo + mu_hi)
            else:
                mu = 0.5 * (mu_lo + mu_hi)
            if abs(mu_hi - mu_lo) <= 1e-15 * max(1.0, abs(mu)):
                _, _, u_cur = _eval(mu)
                break

    # 11A P0-2: Unified post-FP64 certification across BOTH f0==0 and Newton/bisection exits!
    w_sol = w0v + u_cur
    if not (
        math.isfinite(mu) and bool(np.all(np.isfinite(u_cur))) and bool(np.all(np.isfinite(w_sol)))
    ):
        return (
            FredholmStatus.NUMERICAL_INCONCLUSIVE,
            w0v.copy(),
            np.zeros(n, dtype=np.float64),
            0.0,
            math.inf,
        )

    # Verify exact 1-step subgradient stationarity residual:
    # 0 in u - (v - w0 - mu) + alpha*(c*sgn(u) + gamma*u + 1.5*kappa_raw*sgn(u)*sqrt(|u|)) + N_box
    with np.errstate(over="ignore", invalid="ignore"):
        grad_smooth = (
            u_cur
            - (base - mu)
            + al * (g_arr * u_cur + 1.5 * k_arr * np.sign(u_cur) * np.sqrt(np.abs(u_cur)))
        )
    stat_res = 0.0
    for i in range(n):
        ui = float(u_cur[i])
        ci = al * float(c_arr[i])
        gs = float(grad_smooth[i])
        if not math.isfinite(gs):
            stat_res = math.inf
            break
        sub_lo = -ci if ui == 0.0 else (ci if ui > 0.0 else -ci)
        sub_hi = ci if ui == 0.0 else (ci if ui > 0.0 else -ci)
        if math.isfinite(lo[i]) and ui <= lo[i] + 1e-13 * max(1.0, abs(lo[i])):
            sub_lo = -math.inf
        if math.isfinite(hi[i]) and ui >= hi[i] - 1e-13 * max(1.0, abs(hi[i])):
            sub_hi = math.inf
        viol = max(0.0, gs + sub_lo, -(gs + sub_hi))
        stat_res = max(stat_res, viol)

    box_viol = 0.0
    if bool(np.any(u_cur < lo)):
        box_viol = max(box_viol, float(np.max(lo - u_cur)))
    if bool(np.any(u_cur > hi)):
        box_viol = max(box_viol, float(np.max(u_cur - hi)))

    # Exact post-FP64 neutrality on realized w_sol (catches 2^54 + (-1.0) == 2^54 absorption!)
    exact_neut_res = abs(float(sum((Fraction(float(x)) for x in w_sol.tolist()), Fraction(0))))
    if not (math.isfinite(exact_neut_res) and math.isfinite(stat_res) and math.isfinite(box_viol)):
        kkt_res = math.inf
    else:
        kkt_res = max(exact_neut_res, stat_res, box_viol)

    if math.isfinite(kkt_res) and kkt_res <= tol_f:
        status = FredholmStatus.OPTIMAL
    elif hit_max_iter:
        status = FredholmStatus.MAX_ITER_UNCONVERGED
    else:
        status = FredholmStatus.NUMERICAL_INCONCLUSIVE
    return status, w_sol, u_cur, mu, kkt_res


# ---------------------------------------------------------------------------
# Internal Constraint Compiler + Exact Phase-I Farkas LP + Pure-FP64 IPM Solver
# ---------------------------------------------------------------------------


@dataclass
class _CompiledSystem:
    H: int
    N: int
    M: int
    has_split_u: np.ndarray  # [H*N] bool where c > 0 or kappa_raw > 0
    idx_w: slice
    idx_u: slice
    idx_up: slice  # length n_split
    idx_um: slice  # length n_split
    idx_t: slice  # length H*N if has_gross else empty
    idx_zeta: slice  # length H if has_cvar else empty
    idx_s: slice  # length H*M if has_cvar else empty
    n_x: int
    has_gross: bool
    has_cvar: bool
    has_cvar_cap: bool
    has_factors: bool
    K: int
    mu_flat: np.ndarray
    w0: np.ndarray
    sigma_3d: np.ndarray
    lambda_risk: float
    G_full: np.ndarray
    c_flat: np.ndarray
    gamma_flat: np.ndarray
    kappa_raw_flat: np.ndarray
    u_min_flat: np.ndarray
    u_max_flat: np.ndarray
    a_cvar_vec: np.ndarray  # [H]
    cvar_max_vec: np.ndarray | None  # [H]
    p_tail: float
    scenarios: np.ndarray | None  # [M, N]
    B_3d: np.ndarray | None  # [H, N, K]
    eps_fac_2d: np.ndarray | None  # [H, K]
    gross_max_vec: np.ndarray | None  # [H]
    enforce_neutrality: bool
    D_kron: np.ndarray  # [H*N, H*N]
    e1_w0: np.ndarray  # [H*N]
    A_eq: np.ndarray
    b_eq: np.ndarray
    A_ub: np.ndarray
    b_ub: np.ndarray
    # Row slices inside A_eq and A_ub for exact dual recovery
    eq_dyn_slice: slice
    eq_neut_slice: slice
    eq_usplit_slice: slice
    ub_up_nn_slice: slice
    ub_um_nn_slice: slice
    ub_u_lo_slice: slice
    ub_u_hi_slice: slice
    ub_fac_lo_slice: slice
    ub_fac_hi_slice: slice
    ub_w_pos_slice: slice
    ub_w_neg_slice: slice
    ub_gross_slice: slice
    ub_s_nn_slice: slice
    ub_scen_slice: slice
    ub_cvar_cap_slice: slice
    # Mask of active finite lower/upper box constraints & finite gross L1 periods
    finite_u_lo_idx: np.ndarray
    finite_u_hi_idx: np.ndarray
    finite_gross_periods: np.ndarray


def _compile_problem(prob: FredholmProblem) -> _CompiledSystem:
    mu_hat = np.asarray(prob.mu_hat, dtype=np.float64)
    if mu_hat.ndim == 1:
        mu_hat = mu_hat[None, :]
    H, N = mu_hat.shape
    hn = H * N

    w0 = np.asarray(prob.w0, dtype=np.float64).reshape(N)
    u_min = np.broadcast_to(np.asarray(prob.u_min, dtype=np.float64), (H, N)).reshape(hn).copy()
    u_max = np.broadcast_to(np.asarray(prob.u_max, dtype=np.float64), (H, N)).reshape(hn).copy()

    c_flat = (
        np.zeros(hn, dtype=np.float64)
        if prob.c_l1 is None
        else np.broadcast_to(np.asarray(prob.c_l1, dtype=np.float64), (H, N)).reshape(hn).copy()
    )
    gamma_flat = (
        np.zeros(hn, dtype=np.float64)
        if prob.gamma_l2 is None
        else np.broadcast_to(np.asarray(prob.gamma_l2, dtype=np.float64), (H, N)).reshape(hn).copy()
    )
    kappa_raw_flat = (
        np.zeros(hn, dtype=np.float64)
        if prob.kappa_raw is None
        else np.broadcast_to(np.asarray(prob.kappa_raw, dtype=np.float64), (H, N))
        .reshape(hn)
        .copy()
    )
    if np.any(c_flat < 0.0) or np.any(gamma_flat < 0.0) or np.any(kappa_raw_flat < 0.0):
        raise ValueError("c_l1, gamma_l2, and kappa_raw must all be >= 0")

    sigma_3d = _expand_sigma_3d(prob.sigma, H, N)
    G_full = _expand_G_sym_full(prob.G_sym, H, N)

    # Factor bounds (P1-3: fail closed on incomplete factor spec!)
    if (prob.B_factors is None) != (prob.eps_factor is None):
        raise ValueError(
            "incomplete factor constraint spec: BOTH B_factors and eps_factor must be provided"
        )
    has_factors = prob.B_factors is not None and prob.eps_factor is not None
    if has_factors:
        B_raw = np.asarray(prob.B_factors, dtype=np.float64)
        if B_raw.ndim == 2:
            B_3d = np.broadcast_to(B_raw[None, :, :], (H, N, B_raw.shape[1])).copy()
        elif B_raw.ndim == 3 and B_raw.shape[:2] == (H, N):
            B_3d = B_raw.copy()
        else:
            raise ValueError(f"invalid B_factors shape {B_raw.shape}")
        if not bool(np.all(np.isfinite(B_3d))):
            raise ValueError("B_factors must contain only finite values")
        K = B_3d.shape[2]
        eps_fac_2d = np.broadcast_to(np.asarray(prob.eps_factor, dtype=np.float64), (H, K)).copy()
        if not bool(np.all(np.isfinite(eps_fac_2d))) or bool(np.any(eps_fac_2d < 0.0)):
            raise ValueError("eps_factor must be finite and >= 0")
    else:
        B_3d = None
        K = 0
        eps_fac_2d = None

    # Gross L1 cap compiled PER PERIOD (P1-3: [0.2, +inf] enforces period 0 cap!)
    if prob.gross_l1_max is not None:
        gross_raw = np.broadcast_to(np.asarray(prob.gross_l1_max, dtype=np.float64), (H,)).copy()
        if bool(np.any(np.isnan(gross_raw))) or bool(np.any(gross_raw < 0.0)):
            raise ValueError("gross_l1_max entries must be >= 0 (finite or +inf)")
        finite_gross_periods = np.flatnonzero(np.isfinite(gross_raw))
        has_gross = finite_gross_periods.size > 0
        gross_max_vec = gross_raw if has_gross else None
    else:
        finite_gross_periods = np.zeros(0, dtype=np.int64)
        has_gross = False
        gross_max_vec = None

    # CVaR (separate objective penalty a_cvar and explicit cap cvar_max; P1-3 fail closed!)
    a_cvar_vec = np.broadcast_to(np.asarray(prob.a_cvar, dtype=np.float64), (H,)).copy()
    if not bool(np.all(np.isfinite(a_cvar_vec))) or bool(np.any(a_cvar_vec < 0.0)):
        raise ValueError("a_cvar must be finite and >= 0")
    if prob.cvar_max is not None:
        cvar_raw = np.broadcast_to(np.asarray(prob.cvar_max, dtype=np.float64), (H,)).copy()
        if bool(np.any(np.isnan(cvar_raw))) or bool(np.any(np.isneginf(cvar_raw))):
            raise ValueError(
                "cvar_max entries must be finite or +inf (NaN and -inf are forbidden!)"
            )
        has_cvar_cap = bool(np.any(np.isfinite(cvar_raw)))
        cvar_max_vec = cvar_raw if has_cvar_cap else None
    else:
        has_cvar_cap = False
        cvar_max_vec = None
    cvar_requested = bool(np.any(a_cvar_vec > 0.0)) or has_cvar_cap
    if cvar_requested and prob.scenarios is None:
        raise ValueError(
            "incomplete CVaR spec: scenarios must be provided when a_cvar > 0 or cvar_max is finite"
        )
    if prob.scenarios is not None:
        scen_chk = np.asarray(prob.scenarios, dtype=np.float64)
        if scen_chk.ndim != 2 or scen_chk.shape[0] == 0 or scen_chk.shape[1] != N:
            raise ValueError(
                f"scenarios must have shape (M, {N}) with M >= 1, got {scen_chk.shape}"
            )
        if not bool(np.all(np.isfinite(scen_chk))):
            raise ValueError("scenarios must contain only finite values")
    has_cvar = prob.scenarios is not None and cvar_requested
    if has_cvar:
        scen = np.asarray(prob.scenarios, dtype=np.float64)
        M = int(scen.shape[0])
        if not (0.0 < float(prob.p_tail) < 1.0):
            raise ValueError(f"p_tail must lie in (0, 1), got {prob.p_tail}")
    else:
        scen = None
        M = 0

    has_split_u = (c_flat > 0.0) | (kappa_raw_flat > 0.0)
    n_split = int(has_split_u.sum())
    n_gross_vars = int(finite_gross_periods.size) * N

    # Variable packing: [w (hn), u (hn), u+ (n_split), u- (n_split), t (n_gross_vars?), zeta, s]
    cur = 0
    idx_w = slice(cur, cur + hn)
    cur += hn
    idx_u = slice(cur, cur + hn)
    cur += hn
    idx_up = slice(cur, cur + n_split)
    cur += n_split
    idx_um = slice(cur, cur + n_split)
    cur += n_split
    idx_t = slice(cur, cur + n_gross_vars)
    cur += n_gross_vars
    idx_zeta = slice(cur, cur + (H if has_cvar else 0))
    cur += H if has_cvar else 0
    idx_s = slice(cur, cur + (H * M if has_cvar else 0))
    cur += H * M if has_cvar else 0
    n_x = cur

    D_kron = np.kron(build_difference_operator(H), np.eye(N, dtype=np.float64))
    e1_w0 = np.zeros(hn, dtype=np.float64)
    e1_w0[:N] = w0

    # Build A_eq x = b_eq
    eq_rows: list[np.ndarray] = []
    eq_rhs: list[np.ndarray] = []
    r_eq = 0

    # 1. Dynamics: D w - u = e_1 w_0
    A_dyn = np.zeros((hn, n_x), dtype=np.float64)
    A_dyn[:, idx_w] = D_kron
    A_dyn[:, idx_u] = -np.eye(hn, dtype=np.float64)
    eq_rows.append(A_dyn)
    eq_rhs.append(e1_w0)
    eq_dyn_slice = slice(r_eq, r_eq + hn)
    r_eq += hn

    # 2. Neutrality: 1^T w_h = 0
    if prob.enforce_neutrality:
        A_neut = np.zeros((H, n_x), dtype=np.float64)
        for h in range(H):
            A_neut[h, h * N : (h + 1) * N] = 1.0
        eq_rows.append(A_neut)
        eq_rhs.append(np.zeros(H, dtype=np.float64))
        eq_neut_slice = slice(r_eq, r_eq + H)
        r_eq += H
    else:
        eq_neut_slice = slice(r_eq, r_eq)

    # 3. Trade split: u_k - u^+_k + u^-_k = 0 (for indices where c > 0 or kappa_raw > 0)
    if n_split > 0:
        A_us = np.zeros((n_split, n_x), dtype=np.float64)
        split_indices = np.flatnonzero(has_split_u)
        for j, ui in enumerate(split_indices.tolist()):
            A_us[j, hn + ui] = 1.0
            A_us[j, idx_up.start + j] = -1.0
            A_us[j, idx_um.start + j] = 1.0
        eq_rows.append(A_us)
        eq_rhs.append(np.zeros(n_split, dtype=np.float64))
        eq_usplit_slice = slice(r_eq, r_eq + n_split)
        r_eq += n_split
    else:
        eq_usplit_slice = slice(r_eq, r_eq)

    A_eq = np.vstack(eq_rows)
    b_eq = np.concatenate(eq_rhs)

    # Build A_ub x <= b_ub
    ub_rows: list[np.ndarray] = []
    ub_rhs: list[np.ndarray] = []
    r_ub = 0

    def _add_ub(A_blk: np.ndarray, b_blk: np.ndarray) -> slice:
        nonlocal r_ub
        m_b = A_blk.shape[0]
        if m_b == 0:
            return slice(r_ub, r_ub)
        ub_rows.append(A_blk)
        ub_rhs.append(b_blk)
        sl = slice(r_ub, r_ub + m_b)
        r_ub += m_b
        return sl

    # u^+ >= 0 (-u^+ <= 0) and u^- >= 0 (-u^- <= 0)
    if n_split > 0:
        A_up = np.zeros((n_split, n_x), dtype=np.float64)
        A_up[np.arange(n_split), np.arange(idx_up.start, idx_up.stop)] = -1.0
        ub_up_nn_slice = _add_ub(A_up, np.zeros(n_split, dtype=np.float64))

        A_um = np.zeros((n_split, n_x), dtype=np.float64)
        A_um[np.arange(n_split), np.arange(idx_um.start, idx_um.stop)] = -1.0
        ub_um_nn_slice = _add_ub(A_um, np.zeros(n_split, dtype=np.float64))
    else:
        ub_up_nn_slice = slice(r_ub, r_ub)
        ub_um_nn_slice = slice(r_ub, r_ub)

    # Box lower: -u_i <= -u_min_i (only finite bounds)
    finite_u_lo_idx = np.flatnonzero(np.isfinite(u_min))
    if finite_u_lo_idx.size > 0:
        A_lo = np.zeros((finite_u_lo_idx.size, n_x), dtype=np.float64)
        A_lo[np.arange(finite_u_lo_idx.size), hn + finite_u_lo_idx] = -1.0
        ub_u_lo_slice = _add_ub(A_lo, -u_min[finite_u_lo_idx])
    else:
        ub_u_lo_slice = slice(r_ub, r_ub)

    # Box upper: u_i <= u_max_i (only finite bounds)
    finite_u_hi_idx = np.flatnonzero(np.isfinite(u_max))
    if finite_u_hi_idx.size > 0:
        A_hi = np.zeros((finite_u_hi_idx.size, n_x), dtype=np.float64)
        A_hi[np.arange(finite_u_hi_idx.size), hn + finite_u_hi_idx] = 1.0
        ub_u_hi_slice = _add_ub(A_hi, u_max[finite_u_hi_idx])
    else:
        ub_u_hi_slice = slice(r_ub, r_ub)

    # Factor bounds: -B_h^T w_h <= eps_f, B_h^T w_h <= eps_f
    if has_factors and B_3d is not None and eps_fac_2d is not None:
        A_fl = np.zeros((H * K, n_x), dtype=np.float64)
        A_fh = np.zeros((H * K, n_x), dtype=np.float64)
        for h in range(H):
            A_fl[h * K : (h + 1) * K, h * N : (h + 1) * N] = -B_3d[h].T
            A_fh[h * K : (h + 1) * K, h * N : (h + 1) * N] = B_3d[h].T
        ub_fac_lo_slice = _add_ub(A_fl, eps_fac_2d.reshape(-1))
        ub_fac_hi_slice = _add_ub(A_fh, eps_fac_2d.reshape(-1))
    else:
        ub_fac_lo_slice = slice(r_ub, r_ub)
        ub_fac_hi_slice = slice(r_ub, r_ub)

    # Gross L1 cap per finite period: w_h - t_h <= 0, -w_h - t_h <= 0, sum_i t_{h,i} <= G_max_h
    if has_gross and gross_max_vec is not None:
        n_gp = int(finite_gross_periods.size)
        A_wp = np.zeros((n_gp * N, n_x), dtype=np.float64)
        A_wn = np.zeros((n_gp * N, n_x), dtype=np.float64)
        A_gr = np.zeros((n_gp, n_x), dtype=np.float64)
        for pos_g, h in enumerate(finite_gross_periods.tolist()):
            r0, r1 = pos_g * N, (pos_g + 1) * N
            w0_c, w1_c = h * N, (h + 1) * N
            t0_c, t1_c = idx_t.start + r0, idx_t.start + r1
            A_wp[r0:r1, w0_c:w1_c] = np.eye(N, dtype=np.float64)
            A_wp[r0:r1, t0_c:t1_c] = -np.eye(N, dtype=np.float64)
            A_wn[r0:r1, w0_c:w1_c] = -np.eye(N, dtype=np.float64)
            A_wn[r0:r1, t0_c:t1_c] = -np.eye(N, dtype=np.float64)
            A_gr[pos_g, t0_c:t1_c] = 1.0
        ub_w_pos_slice = _add_ub(A_wp, np.zeros(n_gp * N, dtype=np.float64))
        ub_w_neg_slice = _add_ub(A_wn, np.zeros(n_gp * N, dtype=np.float64))
        ub_gross_slice = _add_ub(A_gr, gross_max_vec[finite_gross_periods])
    else:
        ub_w_pos_slice = slice(r_ub, r_ub)
        ub_w_neg_slice = slice(r_ub, r_ub)
        ub_gross_slice = slice(r_ub, r_ub)

    # CVaR Rockafellar-Uryasev constraints
    if has_cvar and scen is not None:
        hm = H * M
        # -s_{h,m} <= 0 (dual = q_{h,m} >= 0)
        A_snn = np.zeros((hm, n_x), dtype=np.float64)
        A_snn[np.arange(hm), np.arange(idx_s.start, idx_s.stop)] = -1.0
        ub_s_nn_slice = _add_ub(A_snn, np.zeros(hm, dtype=np.float64))

        # -r_m^T w_h - zeta_h - s_{h,m} <= 0 (dual = nu_{h,m} >= 0)
        A_sc = np.zeros((hm, n_x), dtype=np.float64)
        for h in range(H):
            r0, r1 = h * M, (h + 1) * M
            A_sc[r0:r1, h * N : (h + 1) * N] = -scen
            A_sc[r0:r1, idx_zeta.start + h] = -1.0
            A_sc[r0:r1, idx_s.start + r0 : idx_s.start + r1] = -np.eye(M, dtype=np.float64)
        ub_scen_slice = _add_ub(A_sc, np.zeros(hm, dtype=np.float64))

        # Explicit CVaR cap: zeta_h + (1/(p*M)) sum_m s_{h,m} <= cvar_max_h (dual = eta_cvar_h >= 0)
        if has_cvar_cap and cvar_max_vec is not None:
            fin_cap = np.flatnonzero(np.isfinite(cvar_max_vec))
            A_cc = np.zeros((fin_cap.size, n_x), dtype=np.float64)
            inv_pm = 1.0 / (float(prob.p_tail) * float(M))
            for row_i, h in enumerate(fin_cap.tolist()):
                A_cc[row_i, idx_zeta.start + h] = 1.0
                A_cc[row_i, idx_s.start + h * M : idx_s.start + (h + 1) * M] = inv_pm
            ub_cvar_cap_slice = _add_ub(A_cc, cvar_max_vec[fin_cap])
        else:
            ub_cvar_cap_slice = slice(r_ub, r_ub)
    else:
        ub_s_nn_slice = slice(r_ub, r_ub)
        ub_scen_slice = slice(r_ub, r_ub)
        ub_cvar_cap_slice = slice(r_ub, r_ub)

    if ub_rows:
        A_ub = np.vstack(ub_rows)
        b_ub = np.concatenate(ub_rhs)
    else:
        A_ub = np.zeros((0, n_x), dtype=np.float64)
        b_ub = np.zeros(0, dtype=np.float64)

    return _CompiledSystem(
        H=H,
        N=N,
        M=M,
        has_split_u=has_split_u,
        idx_w=idx_w,
        idx_u=idx_u,
        idx_up=idx_up,
        idx_um=idx_um,
        idx_t=idx_t,
        idx_zeta=idx_zeta,
        idx_s=idx_s,
        n_x=n_x,
        has_gross=has_gross,
        has_cvar=has_cvar,
        has_cvar_cap=has_cvar_cap,
        has_factors=has_factors,
        K=K,
        mu_flat=mu_hat.reshape(hn),
        w0=w0,
        sigma_3d=sigma_3d,
        lambda_risk=float(prob.lambda_risk),
        G_full=G_full,
        c_flat=c_flat,
        gamma_flat=gamma_flat,
        kappa_raw_flat=kappa_raw_flat,
        u_min_flat=u_min,
        u_max_flat=u_max,
        a_cvar_vec=a_cvar_vec,
        cvar_max_vec=cvar_max_vec,
        p_tail=float(prob.p_tail),
        scenarios=scen,
        B_3d=B_3d,
        eps_fac_2d=eps_fac_2d,
        gross_max_vec=gross_max_vec,
        enforce_neutrality=bool(prob.enforce_neutrality),
        D_kron=D_kron,
        e1_w0=e1_w0,
        A_eq=A_eq,
        b_eq=b_eq,
        A_ub=A_ub,
        b_ub=b_ub,
        eq_dyn_slice=eq_dyn_slice,
        eq_neut_slice=eq_neut_slice,
        eq_usplit_slice=eq_usplit_slice,
        ub_up_nn_slice=ub_up_nn_slice,
        ub_um_nn_slice=ub_um_nn_slice,
        ub_u_lo_slice=ub_u_lo_slice,
        ub_u_hi_slice=ub_u_hi_slice,
        ub_fac_lo_slice=ub_fac_lo_slice,
        ub_fac_hi_slice=ub_fac_hi_slice,
        ub_w_pos_slice=ub_w_pos_slice,
        ub_w_neg_slice=ub_w_neg_slice,
        ub_gross_slice=ub_gross_slice,
        ub_s_nn_slice=ub_s_nn_slice,
        ub_scen_slice=ub_scen_slice,
        ub_cvar_cap_slice=ub_cvar_cap_slice,
        finite_u_lo_idx=finite_u_lo_idx,
        finite_u_hi_idx=finite_u_hi_idx,
        finite_gross_periods=finite_gross_periods,
    )


def _fraction_validate_farkas(
    A_eq_q: list[list[Fraction]],
    b_eq_q: list[Fraction],
    A_ub_q: list[list[Fraction]],
    b_ub_q: list[Fraction],
    y_eq_q: list[Fraction],
    y_ub_q: list[Fraction],
    n_x: int,
    x_lo_q: list[Fraction | None],
    x_hi_q: list[Fraction | None],
) -> tuple[bool, float, float]:
    """Exact arbitrary-precision `Fraction` Farkas proof verifier (zero FP64 loopholes, P1-4).

    Mathematical proof:
      For any feasible `x` satisfying `A_eq x = b_eq`, `A_ub x <= b_ub`, `x_lo <= x <= x_hi`,
      and multipliers `y_ub >= 0`:
        `r^T x = y_eq^T (A_eq x) + y_ub^T (A_ub x) <= y_eq^T b_eq + y_ub^T b_ub = rhs`.
      Minimizing `r^T x` over `x in [x_lo, x_hi]`:
        - If `r_j == 0`: exact contribution `0` (valid on bounded OR unbounded `x_j`).
        - If `r_j > 0`: requires finite `x_lo[j]`, contributing `r_j * x_lo[j]`.
        - If `r_j < 0`: requires finite `x_hi[j]`, contributing `r_j * x_hi[j]`.
      Infeasibility is RIGOROUSLY PROVEN iff `y_ub >= 0`, `sum(|y|) > 0`, every nonzero `r_j`
      is bounded on its required side, and exact `rhs < min_{x in box} r^T x`!
    """
    zero = Fraction(0)
    if any(v < zero for v in y_ub_q):
        return False, float("inf"), float("nan")
    y_l1_q = sum((abs(v) for v in y_eq_q), zero) + sum((abs(v) for v in y_ub_q), zero)
    if y_l1_q <= zero:
        return False, float("inf"), float("nan")

    r_q: list[Fraction] = [zero] * n_x
    for i, yi in enumerate(y_eq_q):
        if yi == zero:
            continue
        row = A_eq_q[i]
        for j in range(n_x):
            aij = row[j]
            if aij != zero:
                r_q[j] += aij * yi
    for i, yi in enumerate(y_ub_q):
        if yi == zero:
            continue
        row = A_ub_q[i]
        for j in range(n_x):
            aij = row[j]
            if aij != zero:
                r_q[j] += aij * yi

    rhs_q = sum((b_eq_q[i] * y_eq_q[i] for i in range(len(y_eq_q))), zero) + sum(
        (b_ub_q[i] * y_ub_q[i] for i in range(len(y_ub_q))), zero
    )

    def _safe_q_to_float(q_val: Fraction) -> float:
        try:
            return float(q_val)
        except OverflowError:
            return float("-inf") if q_val < 0 else float("inf")

    dual_res = max((abs(_safe_q_to_float(v)) for v in r_q), default=0.0)
    rhs_val = _safe_q_to_float(rhs_q)

    min_rx_q = zero
    for j, rj in enumerate(r_q):
        if rj == zero:
            continue
        if rj > zero:
            lo = x_lo_q[j]
            if lo is None:
                return False, dual_res, rhs_val
            min_rx_q += rj * lo
        else:
            hi = x_hi_q[j]
            if hi is None:
                return False, dual_res, rhs_val
            min_rx_q += rj * hi

    return bool(rhs_q < min_rx_q), dual_res, rhs_val


def validate_farkas_certificate(
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    y_eq: np.ndarray,
    y_ub: np.ndarray,
    *,
    primal_box_radius: float | None = None,
    x_lower: np.ndarray | None = None,
    x_upper: np.ndarray | None = None,
) -> FarkasCertificate:
    """Exact rigorous mathematical Farkas certificate validator (P1-4).

    Uses exact `fractions.Fraction` arithmetic over IEEE-754 binary-rational representations:
      - On unbounded primal domains (`primal_box_radius is None` and `x_lower`/`x_upper` omitted
        or infinite): requires EXACT `A_eq^T y_eq + A_ub^T y_ub == 0` (rejecting ANY non-zero
        floating-point residual, defeating ALL nearly-parallel / `2^-40` feasible counterexamples!).
      - On bounded primal domains (`||x||_inf <= R_box` or per-coordinate `[x_lower, x_upper]`):
        requires exact `rhs < min_{x in box} r^T x` (so `rhs + ||r||_1 * R_box < 0` in exact
        arithmetic!), giving a 100% mathematically airtight infeasibility proof!
    """
    A_eq_a = _as_strict_f64(A_eq, "A_eq")
    b_eq_a = _as_strict_f64(b_eq, "b_eq")
    A_ub_a = _as_strict_f64(A_ub, "A_ub")
    b_ub_a = _as_strict_f64(b_ub, "b_ub")
    ye = _as_strict_f64(y_eq, "y_eq")
    yu = _as_strict_f64(y_ub, "y_ub")

    # 6A-P1-1: Validate STRICT matrix (ndim==2) and vector (ndim==1) ranks BEFORE any flatten/use!
    if A_eq_a.ndim != 2:
        raise ValueError(f"A_eq must be strictly 2D, got shape {A_eq_a.shape}")
    if A_ub_a.ndim != 2:
        raise ValueError(f"A_ub must be strictly 2D, got shape {A_ub_a.shape}")
    if b_eq_a.ndim != 1:
        raise ValueError(f"b_eq must be strictly 1D, got shape {b_eq_a.shape}")
    if b_ub_a.ndim != 1:
        raise ValueError(f"b_ub must be strictly 1D, got shape {b_ub_a.shape}")
    if ye.ndim != 1:
        raise ValueError(f"y_eq must be strictly 1D, got shape {ye.shape}")
    if yu.ndim != 1:
        raise ValueError(f"y_ub must be strictly 1D, got shape {yu.shape}")
    m_eq, n_x_eq = A_eq_a.shape
    m_ub, n_x_ub = A_ub_a.shape
    if n_x_eq != n_x_ub:
        raise ValueError(f"A_eq cols {n_x_eq} != A_ub cols {n_x_ub}")
    n_x = n_x_eq
    if b_eq_a.shape != (m_eq,):
        raise ValueError(f"b_eq shape {b_eq_a.shape} != expected ({m_eq},)")
    if b_ub_a.shape != (m_ub,):
        raise ValueError(f"b_ub shape {b_ub_a.shape} != expected ({m_ub},)")
    if ye.shape != (m_eq,):
        raise ValueError(f"y_eq shape {ye.shape} != expected ({m_eq},)")
    if yu.shape != (m_ub,):
        raise ValueError(f"y_ub shape {yu.shape} != expected ({m_ub},)")

    all_fin = bool(
        np.all(np.isfinite(A_eq_a))
        and np.all(np.isfinite(b_eq_a))
        and np.all(np.isfinite(A_ub_a))
        and np.all(np.isfinite(b_ub_a))
        and np.all(np.isfinite(ye))
        and np.all(np.isfinite(yu))
    )
    if not all_fin:
        return FarkasCertificate(
            y_eq=ye.copy(),
            y_ub=yu.copy(),
            dual_norm_residual=float("inf"),
            strict_negative_rhs=float("nan"),
            is_valid=False,
        )

    # Resolve per-coordinate exact rational bounds `[x_lo_q, x_hi_q]`
    x_lo_q: list[Fraction | None] = [None] * n_x
    x_hi_q: list[Fraction | None] = [None] * n_x
    if primal_box_radius is not None:
        r_b = float(primal_box_radius)
        if math.isnan(r_b) or r_b < 0.0:
            raise ValueError(f"primal_box_radius must be >= 0 or +inf, got {r_b!r}")
        if math.isfinite(r_b):
            rq = Fraction(r_b)
            x_lo_q = [-rq] * n_x
            x_hi_q = [rq] * n_x
    if x_lower is not None:
        xl = np.asarray(x_lower, dtype=np.float64).reshape(n_x)
        for j in range(n_x):
            v = float(xl[j])
            if math.isfinite(v):
                vq = Fraction(v)
                x_lo_q[j] = vq if x_lo_q[j] is None else max(x_lo_q[j], vq)  # type: ignore[type-var]
    if x_upper is not None:
        xu = np.asarray(x_upper, dtype=np.float64).reshape(n_x)
        for j in range(n_x):
            v = float(xu[j])
            if math.isfinite(v):
                vq = Fraction(v)
                x_hi_q[j] = vq if x_hi_q[j] is None else min(x_hi_q[j], vq)  # type: ignore[type-var]

    A_eq_q = [[Fraction(float(A_eq_a[i, j])) for j in range(n_x)] for i in range(m_eq)]
    b_eq_q = [Fraction(float(b_eq_a[i])) for i in range(m_eq)]
    A_ub_q = [[Fraction(float(A_ub_a[i, j])) for j in range(n_x)] for i in range(m_ub)]
    b_ub_q = [Fraction(float(b_ub_a[i])) for i in range(m_ub)]
    y_eq_q = [Fraction(float(ye[i])) for i in range(m_eq)]
    y_ub_q = [Fraction(float(yu[i])) for i in range(m_ub)]

    ok, dual_res, rhs_val = _fraction_validate_farkas(
        A_eq_q, b_eq_q, A_ub_q, b_ub_q, y_eq_q, y_ub_q, n_x, x_lo_q, x_hi_q
    )
    return FarkasCertificate(
        y_eq=ye.copy(),
        y_ub=yu.copy(),
        dual_norm_residual=dual_res,
        strict_negative_rhs=rhs_val,
        is_valid=ok,
    )


def _derive_implied_primal_box_exact(
    sys: _CompiledSystem,
) -> tuple[list[Fraction | None], list[Fraction | None]]:
    """Derive exact arbitrary-precision `Fraction` coordinate bounds `[x_lo_q, x_hi_q]` (P1-4).

    Never rounds `w_0 + sum u` through binary64 (prevents inward rounding on `w0=1, u=2^-53`!).
    """
    H, N = sys.H, sys.N
    x_lo_q: list[Fraction | None] = [None] * sys.n_x
    x_hi_q: list[Fraction | None] = [None] * sys.n_x

    def _f2q(v: float) -> Fraction | None:
        return Fraction(float(v)) if math.isfinite(float(v)) else None

    # Trade bounds u_min <= u <= u_max
    u_lo_mat = sys.u_min_flat.reshape(H, N)
    u_hi_mat = sys.u_max_flat.reshape(H, N)
    u0 = sys.idx_u.start
    for k in range(H * N):
        x_lo_q[u0 + k] = _f2q(float(sys.u_min_flat[k]))
        x_hi_q[u0 + k] = _f2q(float(sys.u_max_flat[k]))

    # Exact rational cumulative position bounds w_h = w_0 + sum_{s <= h} u_s
    cum_lo: list[Fraction | None] = [_f2q(float(sys.w0[i])) for i in range(N)]
    cum_hi: list[Fraction | None] = [_f2q(float(sys.w0[i])) for i in range(N)]
    w0_idx = sys.idx_w.start
    finite_gross_map: dict[int, tuple[int, Fraction]] = {}
    if sys.has_gross and sys.gross_max_vec is not None:
        for pos_g, h in enumerate(sys.finite_gross_periods.tolist()):
            finite_gross_map[int(h)] = (pos_g, Fraction(float(sys.gross_max_vec[h])))
    for h in range(H):
        g_info = finite_gross_map.get(h)
        for i in range(N):
            ulo = _f2q(float(u_lo_mat[h, i]))
            uhi = _f2q(float(u_hi_mat[h, i]))
            cum_lo[i] = None if (cum_lo[i] is None or ulo is None) else (cum_lo[i] + ulo)
            cum_hi[i] = None if (cum_hi[i] is None or uhi is None) else (cum_hi[i] + uhi)
            w_lo_i = cum_lo[i]
            w_hi_i = cum_hi[i]
            if g_info is not None:
                pos_g, g_q = g_info
                w_lo_i = -g_q if w_lo_i is None else max(w_lo_i, -g_q)
                w_hi_i = g_q if w_hi_i is None else min(w_hi_i, g_q)
                t_idx = sys.idx_t.start + pos_g * N + i
                x_lo_q[t_idx] = Fraction(0)
                x_hi_q[t_idx] = g_q
            x_lo_q[w0_idx + h * N + i] = w_lo_i
            x_hi_q[w0_idx + h * N + i] = w_hi_i

    # Split trade non-negativity: u+ >= 0, u- >= 0
    if sys.idx_up.stop > sys.idx_up.start:
        for j in range(sys.idx_up.start, sys.idx_up.stop):
            x_lo_q[j] = Fraction(0)
        for j in range(sys.idx_um.start, sys.idx_um.stop):
            x_lo_q[j] = Fraction(0)

    # CVaR slack non-negativity: s >= 0
    if sys.has_cvar and sys.idx_s.stop > sys.idx_s.start:
        for j in range(sys.idx_s.start, sys.idx_s.stop):
            x_lo_q[j] = Fraction(0)

    return x_lo_q, x_hi_q


def _derive_implied_primal_box(sys: _CompiledSystem) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded FP64 wrapper over exact `Fraction` implied bounds (never narrows box!)."""
    lo_q, hi_q = _derive_implied_primal_box_exact(sys)
    x_lo = np.full(sys.n_x, -math.inf, dtype=np.float64)
    x_hi = np.full(sys.n_x, math.inf, dtype=np.float64)
    for j in range(sys.n_x):
        if lo_q[j] is not None:
            f_lo = float(lo_q[j])  # type: ignore[arg-type]
            if Fraction(f_lo) > lo_q[j]:  # type: ignore[operator]
                f_lo = math.nextafter(f_lo, -math.inf)
            x_lo[j] = f_lo
        if hi_q[j] is not None:
            f_hi = float(hi_q[j])  # type: ignore[arg-type]
            if Fraction(f_hi) < hi_q[j]:  # type: ignore[operator]
                f_hi = math.nextafter(f_hi, math.inf)
            x_hi[j] = f_hi
    return x_lo, x_hi


def _check_joint_feasibility_and_farkas(
    sys: _CompiledSystem,
) -> tuple[
    Literal["FEASIBLE", "CERTIFIED_INFEASIBLE", "NUMERICAL_INCONCLUSIVE"],
    np.ndarray | None,
    FarkasCertificate | None,
]:
    """Exact Phase-I LP check returning FEASIBLE, CERTIFIED_INFEASIBLE, or NUMERICAL_INCONCLUSIVE.

    Solves unified inequality form with scalar `theta >= 0`:
      min theta  s.t.  A_eq x - theta <= b_eq, -A_eq x - theta <= -b_eq,
                       A_ub x - theta <= b_ub, theta >= 0.
    This LP is always feasible and bounded below by 0. If optimal `theta* > 0`,
    strong LP duality yields Farkas multipliers `(y_eq, y_ub >= 0)` verified in exact
    `fractions.Fraction` arithmetic (with implied primal box bounds or exact `r == 0`!).
    NEVER emits `CERTIFIED_INFEASIBLE` unless exact `cert.is_valid` holds (P1-4)!
    """
    m_eq, n_x = sys.A_eq.shape
    m_ub = sys.A_ub.shape[0]
    m_tot = 2 * m_eq + m_ub

    # Variables: [x (n_x, free), theta (1, >= 0)]
    c_lp = np.zeros(n_x + 1, dtype=np.float64)
    c_lp[-1] = 1.0

    A_p1 = np.zeros((m_tot, n_x + 1), dtype=np.float64)
    b_p1 = np.zeros(m_tot, dtype=np.float64)
    A_p1[:m_eq, :n_x] = sys.A_eq
    A_p1[:m_eq, -1] = -1.0
    b_p1[:m_eq] = sys.b_eq

    A_p1[m_eq : 2 * m_eq, :n_x] = -sys.A_eq
    A_p1[m_eq : 2 * m_eq, -1] = -1.0
    b_p1[m_eq : 2 * m_eq] = -sys.b_eq

    if m_ub > 0:
        A_p1[2 * m_eq :, :n_x] = sys.A_ub
        A_p1[2 * m_eq :, -1] = -1.0
        b_p1[2 * m_eq :] = sys.b_ub

    bounds = [(None, None)] * n_x + [(0.0, None)]
    res = linprog(c_lp, A_ub=A_p1, b_ub=b_p1, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return "NUMERICAL_INCONCLUSIVE", None, None

    theta_star = float(res.x[-1])
    if theta_star <= 1e-11:
        return "FEASIBLE", res.x[:n_x].copy(), None

    # Extract Farkas dual certificate from HiGHS inequality marginals
    if res.ineqlin is None or res.ineqlin.marginals is None:
        return "NUMERICAL_INCONCLUSIVE", None, None
    y_all = -np.asarray(res.ineqlin.marginals, dtype=np.float64)
    y_all = np.maximum(y_all, 0.0)
    y_eq = y_all[:m_eq] - y_all[m_eq : 2 * m_eq]
    y_ub = y_all[2 * m_eq :]

    if not (np.all(np.isfinite(y_eq)) and np.all(np.isfinite(y_ub))):
        return "NUMERICAL_INCONCLUSIVE", None, None

    x_lo_q, x_hi_q = _derive_implied_primal_box_exact(sys)
    A_eq_q = [[Fraction(float(sys.A_eq[i, j])) for j in range(n_x)] for i in range(m_eq)]
    b_eq_q = [Fraction(float(sys.b_eq[i])) for i in range(m_eq)]
    A_ub_q = [[Fraction(float(sys.A_ub[i, j])) for j in range(n_x)] for i in range(m_ub)]
    b_ub_q = [Fraction(float(sys.b_ub[i])) for i in range(m_ub)]
    y_eq_q0 = [Fraction(float(v)) for v in y_eq]
    y_ub_q0 = [Fraction(float(v)) for v in y_ub]
    ok0, dr0, rhs0 = _fraction_validate_farkas(
        A_eq_q, b_eq_q, A_ub_q, b_ub_q, y_eq_q0, y_ub_q0, n_x, x_lo_q, x_hi_q
    )
    cert0 = FarkasCertificate(
        y_eq=y_eq.copy(),
        y_ub=y_ub.copy(),
        dual_norm_residual=dr0,
        strict_negative_rhs=rhs0,
        is_valid=ok0,
    )
    if ok0:
        return "CERTIFIED_INFEASIBLE", None, cert0

    # Optional exact rational refinement for genuinely infeasible unbounded systems with tiny
    # FP64 solver noise (5A-P1-1: scale rational ray by LCM of denominators into primitive
    # integers when representable AND ALWAYS re-verify the FINAL stored binary64 values via exact
    # Fraction arithmetic before emitting is_valid=True!).
    def _try_exact_fp64_cert(
        ye_q_in: list[Fraction], yu_q_in: list[Fraction]
    ) -> FarkasCertificate | None:
        candidates: list[tuple[list[Fraction], list[Fraction]]] = []
        # 1. Primitive integer-scaled ray (turns e.g. (3/10, 1/10) into exact binary64 (3.0, 1.0)!)
        den_lcm = 1
        for v in ye_q_in:
            if v != 0:
                den_lcm = math.lcm(den_lcm, v.denominator)
        for v in yu_q_in:
            if v != 0:
                den_lcm = math.lcm(den_lcm, v.denominator)
        if den_lcm > 0:
            ints_e = [int(v * den_lcm) for v in ye_q_in]
            ints_u = [int(v * den_lcm) for v in yu_q_in]
            nz_gcd = 0
            for iv in ints_e:
                if iv != 0:
                    nz_gcd = math.gcd(nz_gcd, abs(iv))
            for iv in ints_u:
                if iv != 0:
                    nz_gcd = math.gcd(nz_gcd, abs(iv))
            if nz_gcd > 1:
                ints_e = [iv // nz_gcd for iv in ints_e]
                ints_u = [iv // nz_gcd for iv in ints_u]
            candidates.append(([Fraction(iv) for iv in ints_e], [Fraction(iv) for iv in ints_u]))
        candidates.append((ye_q_in, yu_q_in))
        for cand_e, cand_u in candidates:
            try:
                ye_f = np.array([float(v) for v in cand_e], dtype=np.float64)
                yu_f = np.array([float(v) for v in cand_u], dtype=np.float64)
            except OverflowError:
                continue
            if not (np.all(np.isfinite(ye_f)) and np.all(np.isfinite(yu_f))):
                continue
            if np.any(yu_f < 0.0):
                continue
            # Mandatory re-verification of the EXACT stored binary64 values!
            ok_f, dr_f, rhs_f = _fraction_validate_farkas(
                A_eq_q,
                b_eq_q,
                A_ub_q,
                b_ub_q,
                [Fraction(float(v)) for v in ye_f],
                [Fraction(float(v)) for v in yu_f],
                n_x,
                x_lo_q,
                x_hi_q,
            )
            if ok_f:
                return FarkasCertificate(
                    y_eq=ye_f,
                    y_ub=yu_f,
                    dual_norm_residual=dr_f,
                    strict_negative_rhs=rhs_f,
                    is_valid=True,
                )
        return None

    for max_den in (10_000, 10**9):
        ye_q = [
            Fraction(0) if abs(float(v)) < 1e-13 else Fraction(float(v)).limit_denominator(max_den)
            for v in y_eq
        ]
        yu_q = [
            Fraction(0) if float(v) < 1e-13 else Fraction(float(v)).limit_denominator(max_den)
            for v in y_ub
        ]
        ok_q, _, _ = _fraction_validate_farkas(
            A_eq_q, b_eq_q, A_ub_q, b_ub_q, ye_q, yu_q, n_x, x_lo_q, x_hi_q
        )
        if ok_q:
            cert_exact = _try_exact_fp64_cert(ye_q, yu_q)
            if cert_exact is not None:
                return "CERTIFIED_INFEASIBLE", None, cert_exact

    return "NUMERICAL_INCONCLUSIVE", None, cert0


def _eval_obj_grad_hess(
    sys: _CompiledSystem, x: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate exact smooth objective, gradient, and Hessian at interior point x (u+, u- > 0)."""
    H, N, M = sys.H, sys.N, sys.M
    w = x[sys.idx_w]
    u = x[sys.idx_u]

    grad = np.zeros(sys.n_x, dtype=np.float64)
    hess = np.zeros((sys.n_x, sys.n_x), dtype=np.float64)

    # -mu^T w + (lambda_risk/2) sum_h w_h^T Sigma_h w_h
    obj = -float(sys.mu_flat @ w)
    grad[sys.idx_w] = -sys.mu_flat
    if sys.lambda_risk > 0.0:
        for h in range(H):
            sl = slice(h * N, (h + 1) * N)
            sw = sys.sigma_3d[h] @ w[sl]
            obj += 0.5 * sys.lambda_risk * float(w[sl] @ sw)
            grad[sl] += sys.lambda_risk * sw
            hess[sl, sl] += sys.lambda_risk * sys.sigma_3d[h]

    # (1/2) u^T G_sym u + (1/2) sum gamma_i u_i^2
    Gu = sys.G_full @ u
    obj += 0.5 * float(u @ Gu) + 0.5 * float(np.sum(sys.gamma_flat * (u * u)))
    grad[sys.idx_u] = Gu + sys.gamma_flat * u
    hess[sys.idx_u, sys.idx_u] = sys.G_full + np.diag(sys.gamma_flat)

    # Split trade terms: c*(u+ + u-) + kappa_raw*(u+^{3/2} + u-^{3/2})
    if sys.idx_up.stop > sys.idx_up.start:
        split_mask = sys.has_split_u
        c_s = sys.c_flat[split_mask]
        k_s = sys.kappa_raw_flat[split_mask]
        up = np.maximum(x[sys.idx_up], 1e-300)
        um = np.maximum(x[sys.idx_um], 1e-300)
        sq_p = np.sqrt(up)
        sq_m = np.sqrt(um)
        obj += float(np.sum(c_s * (up + um) + k_s * (up * sq_p + um * sq_m)))
        grad[sys.idx_up] = c_s + 1.5 * k_s * sq_p
        grad[sys.idx_um] = c_s + 1.5 * k_s * sq_m
        # Second derivative of kappa_raw * z^{3/2} is (3/4) * kappa_raw * z^{-1/2}
        # Cap extreme curvature near zero for numerical safety while preserving accuracy
        inv_sq_p = np.where(k_s > 0.0, 0.75 * k_s / np.maximum(sq_p, 1e-18), 0.0)
        inv_sq_m = np.where(k_s > 0.0, 0.75 * k_s / np.maximum(sq_m, 1e-18), 0.0)
        idx_p = np.arange(sys.idx_up.start, sys.idx_up.stop)
        idx_m = np.arange(sys.idx_um.start, sys.idx_um.stop)
        hess[idx_p, idx_p] += inv_sq_p
        hess[idx_m, idx_m] += inv_sq_m

    # CVaR objective penalty: sum_h a_cvar_h * (zeta_h + (1/(p*M)) sum_m s_{h,m})
    if sys.has_cvar:
        zeta = x[sys.idx_zeta]
        s_vec = x[sys.idx_s].reshape(H, M)
        inv_pm = 1.0 / (sys.p_tail * float(M))
        for h in range(H):
            ah = float(sys.a_cvar_vec[h])
            if ah > 0.0:
                obj += ah * (float(zeta[h]) + inv_pm * float(np.sum(s_vec[h])))
                grad[sys.idx_zeta.start + h] += ah
                grad[sys.idx_s.start + h * M : sys.idx_s.start + (h + 1) * M] += ah * inv_pm

    return obj, grad, hess


def _extract_duals(
    sys: _CompiledSystem, y_eq: np.ndarray, lam_ub: np.ndarray
) -> FredholmDualVariables:
    H, N, M = sys.H, sys.N, sys.M
    hn = H * N

    # Eq 1: D w - u = e1 w0 -> dual Y_dyn (sign matches §12.8 L690: +(D^T Y)_h in W, -Y_h in U!)
    Y_dyn = y_eq[sys.eq_dyn_slice].reshape(H, N).copy()
    mu_neut = (
        y_eq[sys.eq_neut_slice].copy() if sys.enforce_neutrality else np.zeros(H, dtype=np.float64)
    )

    lam_u_lo = np.zeros(hn, dtype=np.float64)
    if sys.finite_u_lo_idx.size > 0:
        lam_u_lo[sys.finite_u_lo_idx] = lam_ub[sys.ub_u_lo_slice]
    lam_u_hi = np.zeros(hn, dtype=np.float64)
    if sys.finite_u_hi_idx.size > 0:
        lam_u_hi[sys.finite_u_hi_idx] = lam_ub[sys.ub_u_hi_slice]

    lam_fac_lo = lam_ub[sys.ub_fac_lo_slice].reshape(H, sys.K).copy() if sys.has_factors else None
    lam_fac_hi = lam_ub[sys.ub_fac_hi_slice].reshape(H, sys.K).copy() if sys.has_factors else None

    if sys.has_gross:
        lam_gross = np.zeros(H, dtype=np.float64)
        lam_w_abs_pos = np.zeros((H, N), dtype=np.float64)
        lam_w_abs_neg = np.zeros((H, N), dtype=np.float64)
        gp = sys.finite_gross_periods
        lam_gross[gp] = lam_ub[sys.ub_gross_slice]
        wp_raw = lam_ub[sys.ub_w_pos_slice].reshape(gp.size, N)
        wn_raw = lam_ub[sys.ub_w_neg_slice].reshape(gp.size, N)
        for pos_g, h in enumerate(gp.tolist()):
            lam_w_abs_pos[h] = wp_raw[pos_g]
            lam_w_abs_neg[h] = wn_raw[pos_g]
    else:
        lam_gross = None
        lam_w_abs_pos = None
        lam_w_abs_neg = None

    eta_cvar = np.zeros(H, dtype=np.float64)
    if sys.has_cvar and sys.has_cvar_cap and sys.cvar_max_vec is not None:
        fin_cap = np.flatnonzero(np.isfinite(sys.cvar_max_vec))
        eta_cvar[fin_cap] = lam_ub[sys.ub_cvar_cap_slice]

    if sys.has_cvar:
        q_slack = lam_ub[sys.ub_s_nn_slice].reshape(H, M).copy()
        nu_scen = lam_ub[sys.ub_scen_slice].reshape(H, M).copy()
    else:
        q_slack = None
        nu_scen = None

    return FredholmDualVariables(
        Y_dyn=Y_dyn,
        mu_neutral=mu_neut,
        lam_u_lo=lam_u_lo.reshape(H, N),
        lam_u_hi=lam_u_hi.reshape(H, N),
        lam_fac_lo=lam_fac_lo,
        lam_fac_hi=lam_fac_hi,
        lam_gross=lam_gross,
        lam_w_abs_pos=lam_w_abs_pos,
        lam_w_abs_neg=lam_w_abs_neg,
        eta_cvar=eta_cvar,
        nu_scen=nu_scen,
        q_slack=q_slack,
    )


def verify_kkt_residuals(
    prob: FredholmProblem,
    W: np.ndarray,
    U: np.ndarray,
    duals: FredholmDualVariables,
    *,
    zeta: np.ndarray | None = None,
    s: np.ndarray | None = None,
) -> FredholmKKTResiduals:
    """Independent verifier computing all 4 KKT residual blocks directly from §12.8 L688-691."""
    sys = _compile_problem(prob)
    H, N, M = sys.H, sys.N, sys.M
    W2 = _as_strict_f64(W, "W").reshape(H, N)
    U2 = _as_strict_f64(U, "U").reshape(H, N)
    # 8A-P1-3: Fail closed on ANY NaN/Inf in primal variables or dual multipliers (never let
    # Python `max(0.0, nan)` silently swallow a non-finite stationarity or dual entry!).
    check_arrays: list[np.ndarray | None] = [
        W2,
        U2,
        None if zeta is None else _as_strict_f64(zeta, "zeta"),
        None if s is None else _as_strict_f64(s, "s"),
        duals.Y_dyn,
        duals.mu_neutral,
        duals.lam_u_lo,
        duals.lam_u_hi,
        duals.lam_fac_lo,
        duals.lam_fac_hi,
        duals.lam_gross,
        duals.lam_w_abs_pos,
        duals.lam_w_abs_neg,
        duals.eta_cvar,
        duals.nu_scen,
        duals.q_slack,
    ]
    for arr_chk in check_arrays:
        if arr_chk is not None and arr_chk.size > 0 and not bool(np.all(np.isfinite(arr_chk))):
            return FredholmKKTResiduals(
                primal_feasibility=math.inf,
                dual_feasibility=math.inf,
                stationarity_W=math.inf,
                stationarity_U=math.inf,
                stationarity_zeta=math.inf,
                stationarity_s=math.inf,
                complementarity=math.inf,
                max_residual=math.inf,
            )

    w_flat = W2.reshape(-1)
    u_flat = U2.reshape(-1)

    # (i) Primal feasibility (9A-P1-2: exact Fraction neutrality sum avoids FP64 cancellation!)
    p_dyn = float(np.max(np.abs(sys.D_kron @ w_flat - sys.e1_w0 - u_flat)))
    p_neut = (
        max(
            abs(float(sum((Fraction(float(v)) for v in W2[h].tolist()), Fraction(0))))
            for h in range(H)
        )
        if sys.enforce_neutrality
        else 0.0
    )
    p_box_lo = float(np.max(np.maximum(sys.u_min_flat - u_flat, 0.0)))
    p_box_hi = float(np.max(np.maximum(u_flat - sys.u_max_flat, 0.0)))
    p_fac = 0.0
    if sys.has_factors and sys.B_3d is not None and sys.eps_fac_2d is not None:
        for h in range(H):
            bw = sys.B_3d[h].T @ W2[h]
            p_fac = max(p_fac, float(np.max(np.maximum(np.abs(bw) - sys.eps_fac_2d[h], 0.0))))
    p_gross = 0.0
    if prob.gross_l1_max is not None:
        # Independent check directly against originally requested per-period gross_l1_max (P1-3)
        raw_gmax = np.broadcast_to(np.asarray(prob.gross_l1_max, dtype=np.float64), (H,))
        for h in range(H):
            if math.isfinite(float(raw_gmax[h])):
                p_gross = max(p_gross, max(0.0, float(np.sum(np.abs(W2[h]))) - float(raw_gmax[h])))
    p_cvar = 0.0
    if sys.has_cvar and sys.scenarios is not None:
        if zeta is None or s is None:
            raise ValueError("verify_kkt_residuals requires zeta and s when problem has CVaR")
        z_v = _as_strict_f64(zeta, "zeta").reshape(H)
        s_m = _as_strict_f64(s, "s").reshape(H, M)
        p_cvar = max(p_cvar, float(np.max(np.maximum(-s_m, 0.0))))
        inv_pm = 1.0 / (sys.p_tail * float(M))
        for h in range(H):
            ep_viol = -sys.scenarios @ W2[h] - z_v[h] - s_m[h]
            p_cvar = max(p_cvar, float(np.max(np.maximum(ep_viol, 0.0))))
            if (
                sys.has_cvar_cap
                and sys.cvar_max_vec is not None
                and math.isfinite(sys.cvar_max_vec[h])
            ):
                cvar_h = float(z_v[h]) + inv_pm * float(np.sum(s_m[h]))
                p_cvar = max(p_cvar, max(0.0, cvar_h - float(sys.cvar_max_vec[h])))
    primal_feas = max(p_dyn, p_neut, p_box_lo, p_box_hi, p_fac, p_gross, p_cvar)

    # (ii) Dual feasibility (all inequality multipliers >= 0)
    d_feas = max(
        0.0,
        float(np.max(np.maximum(-duals.lam_u_lo, 0.0))),
        float(np.max(np.maximum(-duals.lam_u_hi, 0.0))),
        float(np.max(np.maximum(-duals.eta_cvar, 0.0))),
    )
    if duals.lam_fac_lo is not None:
        d_feas = max(d_feas, float(np.max(np.maximum(-duals.lam_fac_lo, 0.0))))
    if duals.lam_fac_hi is not None:
        d_feas = max(d_feas, float(np.max(np.maximum(-duals.lam_fac_hi, 0.0))))
    if duals.lam_gross is not None:
        d_feas = max(d_feas, float(np.max(np.maximum(-duals.lam_gross, 0.0))))
    if duals.lam_w_abs_pos is not None:
        d_feas = max(d_feas, float(np.max(np.maximum(-duals.lam_w_abs_pos, 0.0))))
    if duals.lam_w_abs_neg is not None:
        d_feas = max(d_feas, float(np.max(np.maximum(-duals.lam_w_abs_neg, 0.0))))
    if duals.nu_scen is not None:
        d_feas = max(d_feas, float(np.max(np.maximum(-duals.nu_scen, 0.0))))
    if duals.q_slack is not None:
        d_feas = max(d_feas, float(np.max(np.maximum(-duals.q_slack, 0.0))))

    # (iii) Exact stationarity in W, U, zeta, s (§12.8 L690)
    dt_y = (sys.D_kron.T @ duals.Y_dyn.reshape(-1)).reshape(H, N)
    stat_W = 0.0
    for h in range(H):
        g_w = -sys.mu_flat[h * N : (h + 1) * N] + dt_y[h]
        if sys.lambda_risk > 0.0:
            g_w = g_w + sys.lambda_risk * (sys.sigma_3d[h] @ W2[h])
        if sys.enforce_neutrality:
            g_w = g_w + duals.mu_neutral[h]
        if (
            sys.has_factors
            and sys.B_3d is not None
            and duals.lam_fac_hi is not None
            and duals.lam_fac_lo is not None
        ):
            g_w = g_w + sys.B_3d[h] @ (duals.lam_fac_hi[h] - duals.lam_fac_lo[h])
        if sys.has_cvar and sys.scenarios is not None and duals.nu_scen is not None:
            g_w = g_w - sys.scenarios.T @ duals.nu_scen[h]
        if sys.has_gross and duals.lam_gross is not None:
            # Distance of -g_w to lam_gross[h] * partial ||w_h||_1
            lg = float(duals.lam_gross[h])
            for i in range(N):
                wi = float(W2[h, i])
                if wi > 1e-11:
                    sub_lo, sub_hi = lg, lg
                elif wi < -1e-11:
                    sub_lo, sub_hi = -lg, -lg
                else:
                    sub_lo, sub_hi = -lg, lg
                stat_W = max(stat_W, max(0.0, g_w[i] + sub_lo, -(g_w[i] + sub_hi)))
        else:
            stat_W = max(stat_W, float(np.max(np.abs(g_w))))

    # Stationarity in U:
    # 0 in G_sym U - Y + gamma*u + 1.5*kappa_raw*sign(u)*sqrt(|u|) + c*d|u| + lam_u_hi - lam_u_lo
    Gu = sys.G_full @ u_flat
    g_u_base = (
        Gu
        - duals.Y_dyn.reshape(-1)
        + sys.gamma_flat * u_flat
        + 1.5 * sys.kappa_raw_flat * np.sign(u_flat) * np.sqrt(np.abs(u_flat))
        + duals.lam_u_hi.reshape(-1)
        - duals.lam_u_lo.reshape(-1)
    )
    stat_U = 0.0
    for idx in range(H * N):
        ui = float(u_flat[idx])
        ci = float(sys.c_flat[idx])
        if ui > 1e-11:
            sub_lo, sub_hi = ci, ci
        elif ui < -1e-11:
            sub_lo, sub_hi = -ci, -ci
        else:
            sub_lo, sub_hi = -ci, ci
        stat_U = max(stat_U, max(0.0, g_u_base[idx] + sub_lo, -(g_u_base[idx] + sub_hi)))

    # Stationarity in zeta and s (§12.8 L690 — explicitly testing a_cvar + eta_cvar!)
    stat_zeta = 0.0
    stat_s = 0.0
    if sys.has_cvar and duals.nu_scen is not None and duals.q_slack is not None:
        inv_pm = 1.0 / (sys.p_tail * float(M))
        for h in range(H):
            total_cvar_wt = float(sys.a_cvar_vec[h]) + float(duals.eta_cvar[h])
            stat_zeta = max(stat_zeta, abs(float(np.sum(duals.nu_scen[h])) - total_cvar_wt))
            stat_s = max(
                stat_s,
                float(
                    np.max(np.abs((duals.nu_scen[h] + duals.q_slack[h]) - total_cvar_wt * inv_pm))
                ),
            )

    # (iv) Complementarity across boxes, factors, gross L1, CVaR cap, neutrality, and scenarios
    # 8A-P1-3 / 11A P1-2: Non-zero duals on ABSENT/disabled/infinite bounds MUST register!
    comp = 0.0
    if not sys.enforce_neutrality and duals.mu_neutral is not None and duals.mu_neutral.size > 0:
        if not bool(np.all(np.isfinite(duals.mu_neutral))):
            comp = math.inf
        else:
            comp = max(comp, float(np.max(np.abs(duals.mu_neutral))))
    lam_lo_flat = duals.lam_u_lo.reshape(-1)
    lam_hi_flat = duals.lam_u_hi.reshape(-1)
    if sys.finite_u_lo_idx.size > 0:
        lo_sl = u_flat[sys.finite_u_lo_idx] - sys.u_min_flat[sys.finite_u_lo_idx]
        comp = max(comp, float(np.max(np.abs(lam_lo_flat[sys.finite_u_lo_idx] * lo_sl))))
    inf_u_lo_mask = ~np.isfinite(sys.u_min_flat)
    if bool(inf_u_lo_mask.any()):
        comp = max(comp, float(np.max(np.abs(lam_lo_flat[inf_u_lo_mask]))))
    if sys.finite_u_hi_idx.size > 0:
        hi_sl = sys.u_max_flat[sys.finite_u_hi_idx] - u_flat[sys.finite_u_hi_idx]
        comp = max(comp, float(np.max(np.abs(lam_hi_flat[sys.finite_u_hi_idx] * hi_sl))))
    inf_u_hi_mask = ~np.isfinite(sys.u_max_flat)
    if bool(inf_u_hi_mask.any()):
        comp = max(comp, float(np.max(np.abs(lam_hi_flat[inf_u_hi_mask]))))
    if sys.has_factors and sys.B_3d is not None and sys.eps_fac_2d is not None:
        if duals.lam_fac_lo is None or duals.lam_fac_hi is None:
            raise ValueError(
                "verify_kkt_residuals requires lam_fac_lo and lam_fac_hi when problem has factors"
            )
        for h in range(H):
            bw = sys.B_3d[h].T @ W2[h]
            eps_h = sys.eps_fac_2d[h]
            fin_f = np.isfinite(eps_h)
            if bool(fin_f.any()):
                comp = max(
                    comp,
                    float(np.max(np.abs(duals.lam_fac_lo[h, fin_f] * (eps_h[fin_f] + bw[fin_f])))),
                    float(np.max(np.abs(duals.lam_fac_hi[h, fin_f] * (eps_h[fin_f] - bw[fin_f])))),
                )
            if bool((~fin_f).any()):
                comp = max(
                    comp,
                    float(np.max(np.abs(duals.lam_fac_lo[h, ~fin_f]))),
                    float(np.max(np.abs(duals.lam_fac_hi[h, ~fin_f]))),
                )
    else:
        # 8A-P1-3: Non-zero factor multipliers on a problem without factor bounds violate comp!
        if duals.lam_fac_lo is not None and duals.lam_fac_lo.size > 0:
            comp = max(comp, float(np.max(np.abs(duals.lam_fac_lo))))
        if duals.lam_fac_hi is not None and duals.lam_fac_hi.size > 0:
            comp = max(comp, float(np.max(np.abs(duals.lam_fac_hi))))
    if duals.lam_gross is not None:
        for h in range(H):
            if (
                sys.has_gross
                and sys.gross_max_vec is not None
                and math.isfinite(sys.gross_max_vec[h])
            ):
                comp = max(
                    comp,
                    abs(
                        float(duals.lam_gross[h])
                        * (float(sys.gross_max_vec[h]) - float(np.sum(np.abs(W2[h]))))
                    ),
                )
            else:
                comp = max(comp, abs(float(duals.lam_gross[h])))
    # 8A-P1-3: Ghost gross-aux duals (lam_w_abs_pos/neg) on absent/infinite gross periods!
    for w_abs_dual in (duals.lam_w_abs_pos, duals.lam_w_abs_neg):
        if w_abs_dual is not None and w_abs_dual.size > 0:
            if not sys.has_gross or sys.gross_max_vec is None:
                comp = max(comp, float(np.max(np.abs(w_abs_dual))))
            else:
                for h in range(min(H, int(w_abs_dual.shape[0]))):
                    if not math.isfinite(float(sys.gross_max_vec[h])):
                        comp = max(comp, float(np.max(np.abs(w_abs_dual[h]))))
    if sys.has_cvar and sys.scenarios is not None:
        if zeta is None or s is None:
            raise ValueError("verify_kkt_residuals requires zeta and s when problem has CVaR")
        if duals.nu_scen is None or duals.q_slack is None:
            raise ValueError(
                "verify_kkt_residuals requires nu_scen and q_slack when problem has CVaR"
            )
        z_v = _as_strict_f64(zeta, "zeta").reshape(H)
        s_m = _as_strict_f64(s, "s").reshape(H, M)
        inv_pm = 1.0 / (sys.p_tail * float(M))
        for h in range(H):
            ep_sl = s_m[h] + sys.scenarios @ W2[h] + z_v[h]
            comp = max(
                comp,
                float(np.max(np.abs(duals.nu_scen[h] * ep_sl))),
                float(np.max(np.abs(duals.q_slack[h] * s_m[h]))),
            )
            if (
                sys.has_cvar_cap
                and sys.cvar_max_vec is not None
                and math.isfinite(sys.cvar_max_vec[h])
            ):
                cvar_h = float(z_v[h]) + inv_pm * float(np.sum(s_m[h]))
                comp = max(
                    comp,
                    abs(float(duals.eta_cvar[h]) * (float(sys.cvar_max_vec[h]) - cvar_h)),
                )
            else:
                comp = max(comp, abs(float(duals.eta_cvar[h])))
    else:
        comp = max(comp, float(np.max(np.abs(duals.eta_cvar))))
        # 8A-P1-3: Ghost scenario duals (nu_scen/q_slack) on CVaR-free problems violate comp!
        if duals.nu_scen is not None and duals.nu_scen.size > 0:
            comp = max(comp, float(np.max(np.abs(duals.nu_scen))))
        if duals.q_slack is not None and duals.q_slack.size > 0:
            comp = max(comp, float(np.max(np.abs(duals.q_slack))))

    # 10A-P0-1: NaN-safe residual aggregation (never let Python max(0.0, nan) erase NaN!)
    all_parts = (primal_feas, d_feas, stat_W, stat_U, stat_zeta, stat_s, comp)
    if any(not math.isfinite(v) for v in all_parts):
        return FredholmKKTResiduals(
            primal_feasibility=primal_feas if math.isfinite(primal_feas) else math.inf,
            dual_feasibility=d_feas if math.isfinite(d_feas) else math.inf,
            stationarity_W=stat_W if math.isfinite(stat_W) else math.inf,
            stationarity_U=stat_U if math.isfinite(stat_U) else math.inf,
            stationarity_zeta=stat_zeta if math.isfinite(stat_zeta) else math.inf,
            stationarity_s=stat_s if math.isfinite(stat_s) else math.inf,
            complementarity=comp if math.isfinite(comp) else math.inf,
            max_residual=math.inf,
        )
    max_res = max(all_parts)
    return FredholmKKTResiduals(
        primal_feasibility=primal_feas,
        dual_feasibility=d_feas,
        stationarity_W=stat_W,
        stationarity_U=stat_U,
        stationarity_zeta=stat_zeta,
        stationarity_s=stat_s,
        complementarity=comp,
        max_residual=max_res,
    )


def solve_fredholm_joint_kkt(
    prob: FredholmProblem,
    *,
    tol: float = 1e-12,
    max_iter: int = 120,
) -> FredholmSolution:
    """Solve the full multi-period Fredholm joint KKT problem in pure FP64 (`<= 1e-12`).

    Pipeline:
      1. Fast trapped-inventory pre-check (`NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY`).
      2. Exact Phase-I LP joint feasibility check returning a verified `FarkasCertificate`
         (`JOINT_CONSTRAINTS_INFEASIBLE`) whenever the joint constraint cone is empty.
      3. Pure-FP64 Mehrotra Predictor-Corrector Primal-Dual Interior-Point Newton solver
         handling `Sigma`, `G_sym`, `c|u|`, `gamma u^2/2`, `kappa_raw |u|^{3/2}`, boxes,
         neutrality, factor bounds, gross L1 cap, CVaR penalty `a_cvar`, AND CVaR cap `eta_cvar`
         (including `a_cvar = 0, eta_cvar > 0`).
      4. Independent KKT residual verification across all 4 blocks (`verify_kkt_residuals`).
    """
    sys = _compile_problem(prob)
    H, N, M = sys.H, sys.N, sys.M

    # Step 1: Fast boxes + neutrality trapped-inventory guard (§12.8 L683, exact Fraction 8A-P1-4)
    if sys.enforce_neutrality:
        u_lo_2d = sys.u_min_flat.reshape(H, N)
        u_hi_2d = sys.u_max_flat.reshape(H, N)
        # Cumulative reachable sum for period h is sum(w0) + sum_{tau<=h} sum(u_tau),
        # summed in exact rational Fraction arithmetic to avoid FP64 catastrophic cancellation!
        sum_w0_exact = sum((Fraction(float(v)) for v in sys.w0.tolist()), Fraction(0))
        cum_min_exact: Fraction | None = sum_w0_exact  # None => -inf
        cum_max_exact: Fraction | None = sum_w0_exact  # None => +inf
        tol_frac = Fraction(1, 10**12)
        for h in range(H):
            if bool(np.any(u_lo_2d[h] > u_hi_2d[h] + 1e-12)):
                _, _, cert = _check_joint_feasibility_and_farkas(sys)
                W_trap = np.broadcast_to(sys.w0[None, :], (H, N)).copy()
                return FredholmSolution(
                    status=FredholmStatus.NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY,
                    W=W_trap,
                    U=np.zeros((H, N), dtype=np.float64),
                    zeta=None,
                    s=None,
                    objective_value=float("nan"),
                    duals=None,
                    residuals=None,
                    farkas=cert,
                    n_iter=0,
                )
            row_lo = u_lo_2d[h].tolist()
            row_hi = u_hi_2d[h].tolist()
            if cum_min_exact is not None:
                if any((not math.isfinite(v)) and v < 0.0 for v in row_lo):
                    cum_min_exact = None
                else:
                    cum_min_exact += sum((Fraction(float(v)) for v in row_lo), Fraction(0))
            if cum_max_exact is not None:
                if any((not math.isfinite(v)) and v > 0.0 for v in row_hi):
                    cum_max_exact = None
                else:
                    cum_max_exact += sum((Fraction(float(v)) for v in row_hi), Fraction(0))
            if (cum_min_exact is not None and cum_min_exact > tol_frac) or (
                cum_max_exact is not None and cum_max_exact < -tol_frac
            ):
                _, _, cert = _check_joint_feasibility_and_farkas(sys)
                W_trap = np.broadcast_to(sys.w0[None, :], (H, N)).copy()
                return FredholmSolution(
                    status=FredholmStatus.NEUTRALITY_INFEASIBLE_TRAPPED_INVENTORY,
                    W=W_trap,
                    U=np.zeros((H, N), dtype=np.float64),
                    zeta=None,
                    s=None,
                    objective_value=float("nan"),
                    duals=None,
                    residuals=None,
                    farkas=cert,
                    n_iter=0,
                )

    # Step 2: Exact Phase-I LP joint feasibility check + Farkas certificate (P1-4)
    p1_status, x_feas, farkas = _check_joint_feasibility_and_farkas(sys)
    if p1_status != "FEASIBLE" or x_feas is None:
        W_trap = np.broadcast_to(sys.w0[None, :], (H, N)).copy()
        infeas_status = (
            FredholmStatus.JOINT_CONSTRAINTS_INFEASIBLE
            if (p1_status == "CERTIFIED_INFEASIBLE" and farkas is not None and farkas.is_valid)
            else FredholmStatus.NUMERICAL_INCONCLUSIVE
        )
        return FredholmSolution(
            status=infeas_status,
            W=W_trap,
            U=np.zeros((H, N), dtype=np.float64),
            zeta=None,
            s=None,
            objective_value=float("nan"),
            duals=None,
            residuals=None,
            farkas=farkas,
            n_iter=0,
        )

    # Step 3: Pure-FP64 Primal-Dual Interior-Point Mehrotra Predictor-Corrector Solver
    A_eq, b_eq = sys.A_eq, sys.b_eq
    A_ub, b_ub = sys.A_ub, sys.b_ub
    m_eq, n_x = A_eq.shape
    m_ub = A_ub.shape[0]

    # Pure equality-only problem (m_ub == 0): direct KKT solve!
    if m_ub == 0:
        obj, grad, hess = _eval_obj_grad_hess(sys, x_feas)
        K_mat = np.zeros((n_x + m_eq, n_x + m_eq), dtype=np.float64)
        K_mat[:n_x, :n_x] = hess
        K_mat[:n_x, n_x:] = A_eq.T
        K_mat[n_x:, :n_x] = A_eq
        rhs = np.concatenate([-grad, -(A_eq @ x_feas - b_eq)])
        delta = np.linalg.lstsq(K_mat, rhs, rcond=None)[0]
        x = x_feas + delta[:n_x]
        y_eq = delta[n_x:]
        lam_ub = np.zeros(0, dtype=np.float64)
        obj_final, _, _ = _eval_obj_grad_hess(sys, x)
        duals = _extract_duals(sys, y_eq, lam_ub)
        W_sol = x[sys.idx_w].reshape(H, N)
        U_sol = x[sys.idx_u].reshape(H, N)
        res_kkt = verify_kkt_residuals(prob, W_sol, U_sol, duals)
        return FredholmSolution(
            status=FredholmStatus.OPTIMAL
            if res_kkt.max_residual <= tol
            else FredholmStatus.MAX_ITER_UNCONVERGED,
            W=W_sol,
            U=U_sol,
            zeta=None,
            s=None,
            objective_value=obj_final,
            duals=duals,
            residuals=res_kkt,
            farkas=None,
            n_iter=1,
        )

    # Initialize strictly interior primal/dual state (x, sigma > 0, y_eq, lam_ub > 0)
    x = x_feas.copy()
    if sys.idx_up.stop > sys.idx_up.start:
        # Nudge split variables strictly positive while keeping u+ - u- == u
        shift_u = 0.5
        up0 = np.maximum(x[sys.idx_up], 0.0) + shift_u
        um0 = np.maximum(x[sys.idx_um], 0.0) + shift_u
        x[sys.idx_up] = up0
        x[sys.idx_um] = um0
    if sys.has_gross:
        w_2d = x[sys.idx_w].reshape(H, N)
        t_init = np.concatenate([np.abs(w_2d[h]) + 0.1 for h in sys.finite_gross_periods.tolist()])
        x[sys.idx_t] = np.maximum(x[sys.idx_t], t_init)
    if sys.has_cvar:
        x[sys.idx_s] = np.maximum(x[sys.idx_s], 0.1)

    sigma = np.maximum(b_ub - A_ub @ x, 1.0)
    y_eq = np.zeros(m_eq, dtype=np.float64)
    lam_ub = np.ones(m_ub, dtype=np.float64)

    def _solve_kkt_step(
        H_mat: np.ndarray,
        sig_v: np.ndarray,
        lam_v: np.ndarray,
        r_d: np.ndarray,
        r_e: np.ndarray,
        r_u: np.ndarray,
        r_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve row-scaled uncondensed KKT system (ZERO division by tiny sigma or lam!).

        Row 3: (lam_j / scale_j) * A_ub_j dx - (sig_j / scale_j) * dlam_j
               = -(lam_j * r_u_j - r_c_j) / scale_j
        with scale_j = max(sig_j, lam_j, 1e-15), keeping every row O(1) even at 1e-16!
        """
        n_tot = n_x + m_eq + m_ub
        K_sys = np.zeros((n_tot, n_tot), dtype=np.float64)
        K_sys[:n_x, :n_x] = H_mat + 1e-15 * np.eye(n_x, dtype=np.float64)
        K_sys[:n_x, n_x : n_x + m_eq] = A_eq.T
        K_sys[:n_x, n_x + m_eq :] = A_ub.T

        K_sys[n_x : n_x + m_eq, :n_x] = A_eq

        row_scale = np.maximum(np.maximum(sig_v, lam_v), 1e-15)
        lam_s = lam_v / row_scale
        sig_s = sig_v / row_scale
        K_sys[n_x + m_eq :, :n_x] = lam_s[:, None] * A_ub
        K_sys[n_x + m_eq :, n_x + m_eq :] = -np.diag(sig_s)

        rhs_x = -r_d
        rhs_e = -r_e
        rhs_u = -(lam_v * r_u - r_c) / row_scale
        rhs_all = np.concatenate([rhs_x, rhs_e, rhs_u])
        try:
            sol = np.linalg.solve(K_sys, rhs_all)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(K_sys, rhs_all, rcond=None)[0]
        dx = sol[:n_x]
        dy = sol[n_x : n_x + m_eq]
        dlam = sol[n_x + m_eq :]
        dsig = -r_u - A_ub @ dx
        return dx, dy, dsig, dlam

    def _max_step(v: np.ndarray, dv: np.ndarray, frac: float = 0.995) -> float:
        neg = dv < 0.0
        if not bool(np.any(neg)):
            return 1.0
        ratios = -v[neg] / dv[neg]
        return min(1.0, frac * float(np.min(ratios)))

    def _kkt_error(
        grad_v: np.ndarray,
        x_v: np.ndarray,
        sig_v: np.ndarray,
        y_v: np.ndarray,
        lam_v: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        r_d = grad_v + A_eq.T @ y_v + A_ub.T @ lam_v
        r_e = A_eq @ x_v - b_eq
        r_u = A_ub @ x_v + sig_v - b_ub
        max_comp = float(np.max(sig_v * lam_v))
        err = max(
            float(np.max(np.abs(r_d))),
            float(np.max(np.abs(r_e))) if m_eq > 0 else 0.0,
            float(np.max(np.abs(r_u))),
            max_comp,
        )
        return r_d, r_e, r_u, err

    def _extract_and_verify(
        x_v: np.ndarray,
        y_v: np.ndarray,
        lam_v: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        FredholmDualVariables,
        FredholmKKTResiduals,
    ]:
        w_cur = x_v[sys.idx_w].reshape(H, N).copy()
        u_cur = x_v[sys.idx_u].reshape(H, N).copy()
        z_cur = x_v[sys.idx_zeta].copy() if sys.has_cvar else None
        s_cur = np.maximum(x_v[sys.idx_s].reshape(H, M), 0.0) if sys.has_cvar else None
        d_cur = _extract_duals(sys, y_v, lam_v)
        res_cur = verify_kkt_residuals(prob, w_cur, u_cur, d_cur, zeta=z_cur, s=s_cur)

        # Snap tiny inactive |u| < 1e-13 to exact 0.0 ONLY if it preserves or improves KKT residuals
        tiny_u = np.abs(u_cur) < 1e-13
        if bool(np.any(tiny_u)) and float(np.max(np.abs(u_cur[tiny_u]))) < 1e-13:
            u_try = np.where(tiny_u, 0.0, u_cur)
            w_try = np.linalg.solve(sys.D_kron, u_try.reshape(-1) + sys.e1_w0).reshape(H, N)
            if not sys.enforce_neutrality or float(np.max(np.abs(np.sum(w_try, axis=1)))) <= 1e-13:
                res_try = verify_kkt_residuals(prob, w_try, u_try, d_cur, zeta=z_cur, s=s_cur)
                if res_try.max_residual <= res_cur.max_residual:
                    w_cur, u_cur, res_cur = w_try, u_try, res_try
        return w_cur, u_cur, z_cur, s_cur, d_cur, res_cur

    n_iter_done = 0
    converged = False
    best_candidate: (
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            np.ndarray | None,
            FredholmDualVariables,
            FredholmKKTResiduals,
            int,
        ]
        | None
    ) = None

    for it in range(1, max_iter + 1):
        n_iter_done = it
        _, grad, hess = _eval_obj_grad_hess(sys, x)
        r_d, r_e, r_u, err = _kkt_error(grad, x, sigma, y_eq, lam_ub)
        # Once interior-point error approaches tolerance, check the exact standalone
        # KKT verifier (including L1 kink subdifferential thresholds at |u|,|w| ~ 1e-11)
        # so small-cost inactive kinks never trigger premature exit.
        if err <= max(tol * 100.0, 1e-10):
            cand = _extract_and_verify(x, y_eq, lam_ub)
            res_cur = cand[5]
            if best_candidate is None or res_cur.max_residual < best_candidate[5].max_residual:
                best_candidate = (*cand, it)
            if res_cur.max_residual <= tol:
                converged = True
                break

        mu = float(sigma @ lam_ub) / float(m_ub)
        res_lin = max(
            float(np.max(np.abs(r_d))),
            float(np.max(np.abs(r_e))) if m_eq > 0 else 0.0,
            float(np.max(np.abs(r_u))),
        )
        # 1. Affine-scaling (predictor) step: tau = 0
        r_c_aff = sigma * lam_ub
        dx_a, dy_a, dsig_a, dlam_a = _solve_kkt_step(hess, sigma, lam_ub, r_d, r_e, r_u, r_c_aff)
        ap_a = _max_step(sigma, dsig_a, frac=1.0)
        ad_a = _max_step(lam_ub, dlam_a, frac=1.0)
        if sys.idx_up.stop > sys.idx_up.start:
            ap_a = min(
                ap_a,
                _max_step(x[sys.idx_up], dx_a[sys.idx_up], frac=1.0),
                _max_step(x[sys.idx_um], dx_a[sys.idx_um], frac=1.0),
            )
        mu_aff = float((sigma + ap_a * dsig_a) @ (lam_ub + ad_a * dlam_a)) / float(m_ub)
        cent = min(0.5, max(0.0, (mu_aff / max(mu, 1e-30)) ** 3))
        # Prevent premature complementarity collapse while dual/primal residuals remain large
        if res_lin > 10.0 * mu and mu > 1e-15:
            cent = max(cent, 0.1)
        tau = cent * mu

        # 2. Corrector step including second-order Mehrotra cross-term dsig_a * dlam_a
        r_c = sigma * lam_ub + dsig_a * dlam_a - tau
        dx, dy, dsig, dlam = _solve_kkt_step(hess, sigma, lam_ub, r_d, r_e, r_u, r_c)

        ap = _max_step(sigma, dsig, frac=0.995)
        ad = _max_step(lam_ub, dlam, frac=0.995)

        # Keep split u+, u- strictly positive for exact 3/2 curvature
        if sys.idx_up.stop > sys.idx_up.start:
            ap = min(
                ap,
                _max_step(x[sys.idx_up], dx[sys.idx_up], frac=0.995),
                _max_step(x[sys.idx_um], dx[sys.idx_um], frac=0.995),
            )

        # Nonlinear merit safeguard for u^{3/2} term: backtrack if total residual explodes
        best_step = (ap, ad)
        if np.any(sys.kappa_raw_flat > 0.0):
            cur_merit = (
                float(np.linalg.norm(r_d))
                + float(np.linalg.norm(r_e))
                + float(np.linalg.norm(r_u))
                + mu * m_ub
            )
            scale = 1.0
            for _ls in range(8):
                ap_t, ad_t = ap * scale, ad * scale
                x_t = x + ap_t * dx
                sig_t = sigma + ap_t * dsig
                y_t = y_eq + ad_t * dy
                lam_t = lam_ub + ad_t * dlam
                _, g_t, _ = _eval_obj_grad_hess(sys, x_t)
                rd_t, re_t, ru_t, _ = _kkt_error(g_t, x_t, sig_t, y_t, lam_t)
                merit_t = (
                    float(np.linalg.norm(rd_t))
                    + float(np.linalg.norm(re_t))
                    + float(np.linalg.norm(ru_t))
                    + float(sig_t @ lam_t)
                )
                if merit_t <= cur_merit * 1.05 or scale < 1e-3:
                    best_step = (ap_t, ad_t)
                    break
                scale *= 0.5

        ap_f, ad_f = best_step
        x = x + ap_f * dx
        sigma = np.maximum(sigma + ap_f * dsig, 1e-300)
        y_eq = y_eq + ad_f * dy
        lam_ub = np.maximum(lam_ub + ad_f * dlam, 1e-300)

    # Extract final iterate and keep best verified KKT iterate if late floor steps drifted
    final_cand = _extract_and_verify(x, y_eq, lam_ub)
    if best_candidate is not None and best_candidate[5].max_residual < final_cand[5].max_residual:
        W_sol, U_sol, zeta_sol, s_sol, duals, res_kkt, n_iter_done = best_candidate
    else:
        W_sol, U_sol, zeta_sol, s_sol, duals, res_kkt = final_cand

    # Compute exact primal objective value directly on (W_sol, U_sol, zeta_sol, s_sol)
    obj_val = -float(sys.mu_flat @ W_sol.reshape(-1))
    if sys.lambda_risk > 0.0:
        for h in range(H):
            obj_val += 0.5 * sys.lambda_risk * float(W_sol[h] @ (sys.sigma_3d[h] @ W_sol[h]))
    u_fl = U_sol.reshape(-1)
    obj_val += 0.5 * float(u_fl @ (sys.G_full @ u_fl))
    obj_val += float(
        np.sum(
            sys.c_flat * np.abs(u_fl)
            + 0.5 * sys.gamma_flat * (u_fl * u_fl)
            + sys.kappa_raw_flat * (np.abs(u_fl) ** 1.5)
        )
    )
    if sys.has_cvar and zeta_sol is not None and s_sol is not None:
        inv_pm = 1.0 / (sys.p_tail * float(M))
        for h in range(H):
            obj_val += float(sys.a_cvar_vec[h]) * (
                float(zeta_sol[h]) + inv_pm * float(np.sum(s_sol[h]))
            )

    final_status = (
        FredholmStatus.OPTIMAL
        if (converged or res_kkt.max_residual <= tol) and res_kkt.max_residual <= tol
        else FredholmStatus.MAX_ITER_UNCONVERGED
    )
    return FredholmSolution(
        status=final_status,
        W=W_sol,
        U=U_sol,
        zeta=zeta_sol,
        s=s_sol,
        objective_value=obj_val,
        duals=duals,
        residuals=res_kkt,
        farkas=None,
        n_iter=n_iter_done,
    )
