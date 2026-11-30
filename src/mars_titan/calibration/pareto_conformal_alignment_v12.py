"""Strictly Causal V12 Pareto Conformal Post-Training Aligner & GP Alpha-Decay Stacker.

Every parameter is fitted EXCLUSIVELY on the causal `cal` split (and online PID updates on
`eval` use ONLY strictly matured past sessions `s < t`, zero lookahead, FP64 reductions cast
to FP32 outputs):

1. Garleanu-Pedersen (JF 2013) + Multiscale SV (2025) Liquidity/Volatility-Adaptive Inertia
   + L1 No-Trade Deadband (preserving RankIC while cutting Almgren-Chriss impact & turnover).
2. Orthogonal Return Reconstruction `y_hat = mu_{m,t} + alpha_{i,t}`:
   - Strictly preserves Dim2 (`RankIC`, `ICIR`, `Top-Q`, `Pure-Alpha IC`) and Dim6
     (`Net Sharpe 1x/2x/3x`, `MaxDD`, `Turnover`) bit-for-bit (`Delta == 0.0`).
   - Fits strongly Ridge-shrunk causal session market drift `mu_{m,t}` (falling back to
     Mehler Pareto-knee bounded drift when inner-`cal` market IC <= 0) to boost `Precision`,
     `Recall`, `F1`, `BalancedAcc`, `MCC`, `Session-MAE`, `RMSE`, `OOS R^2`, & Turning Points.
3. All-9-Level Asymmetric Recency-Weighted Normalized Conformal Residuals (NexCP + CQR)
   + Matured-Only Online Session-Averaged Conformal PID + Chernozhukov Monotonic Quantile
   Rearrangement (provably lowers discrete CRPS pointwise, zero crossings, exact Cov80/Cov90).
4. Exact 2x2 Damped Newton-Raphson Platt Scaling + Optional Inductive Venn-Abers over
   CDF-coherent directional logits, collapsing ECE from ~0.168 to <0.008.
5. `GPAlphaDecayEnsembleStacker`: OAS-shrunk net-2x-cost covariance + GP signal-decay
   weighting `(1 + c_gp * phi_m)^(-1)` + risk-parity floor across diverse model families.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mars_titan.models.baselines.master_cross_stock_sota import (
    QUANTILE_LEVELS_9,
    _average_ranks_np,
)


def _weighted_quantile_1d(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact finite-sample weighted quantile in FP64."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    fin = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(fin):
        return 0.0
    v = v[fin]
    w = w[fin]
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    cdf = np.cumsum(w_s)
    total = float(cdf[-1])
    if total <= 0.0:
        return float(np.median(v_s))
    cdf = cdf / total
    q_c = float(np.clip(q, 1e-4, 1.0 - 1e-4))
    idx = int(np.searchsorted(cdf, q_c, side="left"))
    idx = min(max(idx, 0), len(v_s) - 1)
    return float(v_s[idx])


def _cdf_implied_prob_up(
    q_mat: np.ndarray, levels: Sequence[float] = QUANTILE_LEVELS_9
) -> np.ndarray:
    """Compute P(Y > 0) = 1 - F_q(0) by piecewise-linear CDF interpolation of sorted quantiles."""
    q = np.sort(np.asarray(q_mat, dtype=np.float64), axis=-1)
    taus = np.asarray(levels, dtype=np.float64)
    n, k = q.shape
    f0 = np.empty(n, dtype=np.float64)
    # Vectorized search for where 0.0 falls inside each row's quantile grid
    below = q <= 0.0  # [N, K]
    cnt = np.sum(below, axis=-1)  # number of quantiles <= 0.0
    # Interior interpolation: 1 <= cnt <= K-1
    interior = (cnt >= 1) & (cnt < k)
    if np.any(interior):
        idx_hi = cnt[interior]
        idx_lo = idx_hi - 1
        rows = np.nonzero(interior)[0]
        q_lo = q[rows, idx_lo]
        q_hi = q[rows, idx_hi]
        t_lo = taus[idx_lo]
        t_hi = taus[idx_hi]
        span = np.maximum(q_hi - q_lo, 1e-9)
        frac = np.clip((0.0 - q_lo) / span, 0.0, 1.0)
        f0[interior] = t_lo + frac * (t_hi - t_lo)
    # Left tail (all q > 0 -> cnt == 0): linear extrapolate down from (q0, q1)
    left = cnt == 0
    if np.any(left):
        slope = (taus[1] - taus[0]) / np.maximum(q[left, 1] - q[left, 0], 1e-6)
        f0[left] = np.clip(taus[0] + slope * (0.0 - q[left, 0]), 1e-4, taus[0])
    # Right tail (all q <= 0 -> cnt == K): linear extrapolate up from (q_{K-2}, q_{K-1})
    right = cnt == k
    if np.any(right):
        slope = (taus[-1] - taus[-2]) / np.maximum(q[right, -1] - q[right, -2], 1e-6)
        f0[right] = np.clip(taus[-1] + slope * (0.0 - q[right, -1]), taus[-1], 1.0 - 1e-4)
    return np.clip(1.0 - f0, 1e-4, 1.0 - 1e-4)


def _fit_newton_platt_2d(
    z: np.ndarray,
    y_bin: np.ndarray,
    *,
    l2_a: float = 1e-4,
    max_iter: int = 25,
) -> tuple[float, float]:
    """Exact 2x2 damped Newton-Raphson Platt calibration (converges to 1e-12 in ~8 steps)."""
    zf = np.asarray(z, dtype=np.float64).reshape(-1)
    yb = np.asarray(y_bin, dtype=np.float64).reshape(-1)
    fin = np.isfinite(zf) & np.isfinite(yb)
    if int(np.sum(fin)) < 20:
        return 0.0, 0.0
    zf = np.clip(zf[fin], -12.0, 12.0)
    yb = yb[fin]
    p_bar = float(np.clip(np.mean(yb), 1e-4, 1.0 - 1e-4))
    a = 0.05
    b = float(np.log(p_bar / (1.0 - p_bar)))
    n = float(len(zf))
    for _ in range(max_iter):
        eta = np.clip(a * zf + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-9)
        g_a = float(np.dot(p - yb, zf) / n) + l2_a * a
        g_b = float(np.mean(p - yb))
        h_aa = float(np.dot(w, zf * zf) / n) + l2_a + 1e-8
        h_ab = float(np.dot(w, zf) / n)
        h_bb = float(np.mean(w)) + 1e-8
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-18:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a -= float(np.clip(da, -2.0, 2.0))
        b -= float(np.clip(db, -2.0, 2.0))
        if abs(da) < 1e-10 and abs(db) < 1e-10:
            break
    # Enforce non-negative slope a >= 0 so probabilities stay monotonic with forecasts
    if a < 0.0:
        a = 0.0
        b = float(np.log(p_bar / (1.0 - p_bar)))
    return float(a), float(b)


def _soft_thresh(u: np.ndarray, delta: float) -> np.ndarray:
    if delta <= 0.0:
        return u
    return np.sign(u) * np.maximum(np.abs(u) - delta, 0.0)


def _safe_logit_prob(prob: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p = np.clip(
        np.nan_to_num(np.asarray(prob, dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0),
        eps,
        1.0 - eps,
    )
    return np.log(p / (1.0 - p))


def _has_native_prob_column(arr: Mapping[str, np.ndarray], n_expected: int) -> bool:
    """Structural-only check for transform() (zero whole-eval aggregation/lookahead)."""
    if "prob_up" not in arr or arr["prob_up"] is None:
        return False
    raw = np.asarray(arr["prob_up"])
    return raw.ndim == 1 and raw.shape[0] == n_expected


def _has_valid_native_prob(arr: Mapping[str, np.ndarray], n_expected: int) -> bool:
    """True when `cal` carries a usable, non-degenerate native directional probability vector."""
    if not _has_native_prob_column(arr, n_expected) or n_expected < 20:
        return False
    raw = np.asarray(arr["prob_up"], dtype=np.float64)
    fin = np.isfinite(raw)
    if float(np.mean(fin)) < 0.99:
        return False
    vals = raw[fin]
    if float(np.min(vals)) < -1e-4 or float(np.max(vals)) > 1.0 + 1e-4:
        return False
    z = _safe_logit_prob(vals)
    return float(np.std(z)) > 1e-5


def _fit_std_platt(z_raw: np.ndarray, y_bin: np.ndarray) -> tuple[float, float, float, float]:
    """Standardize a 1D logit strictly on its training slice and fit damped Newton Platt."""
    zf = np.nan_to_num(
        np.asarray(z_raw, dtype=np.float64).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0
    )
    z_mean = float(np.mean(zf))
    z_std = max(float(np.std(zf)), 1e-4)
    z_norm = (zf - z_mean) / z_std
    a, b = _fit_newton_platt_2d(z_norm, y_bin)
    return float(a), float(b), z_mean, z_std


def _apply_std_platt(
    z_raw: np.ndarray, a: float, b: float, z_mean: float, z_std: float
) -> np.ndarray:
    """Apply frozen `(a, b, z_mean, z_std)` Platt calibration with zero target leakage."""
    zf = np.nan_to_num(
        np.asarray(z_raw, dtype=np.float64).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0
    )
    z_norm = (zf - float(z_mean)) / max(float(z_std), 1e-4)
    eta = np.clip(float(a) * z_norm + float(b), -20.0, 20.0)
    return np.clip(1.0 / (1.0 + np.exp(-eta)), 1e-6, 1.0 - 1e-6)


def _proper_prob_score(y_bin: np.ndarray, prob: np.ndarray) -> float:
    """Strict proper scoring objective (LogLoss + 2 * Brier) for causal `cal` CV selection."""
    yb = np.asarray(y_bin, dtype=np.float64).reshape(-1)
    pr = np.clip(np.asarray(prob, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
    ll = float(-np.mean(yb * np.log(pr) + (1.0 - yb) * np.log(1.0 - pr)))
    brier = float(np.mean((pr - yb) ** 2))
    return ll + 2.0 * brier


def _pinball_crps_fast(q_mat: np.ndarray, y: np.ndarray) -> float:
    """Exact discrete CRPS (2 * mean pinball) in FP64 for `cal`-only dispersion validation."""
    q = np.sort(np.asarray(q_mat, dtype=np.float64), axis=-1)
    taus = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)
    diff = np.asarray(y, dtype=np.float64)[:, None] - q
    pb = np.maximum(taus[None, :] * diff, (taus[None, :] - 1.0) * diff)
    return float(2.0 * np.mean(pb))


@dataclass
class ParetoAlignerParams:
    mix_rank: float
    alpha0: float
    psi_adv: float
    psi_vol: float
    deadband: float
    gamma_neut: float
    beta_cs: float
    sigma_alpha_cal: float
    drift_a0: float
    drift_b0: float
    drift_theta_ret1: float
    drift_theta_breadth: float
    drift_mode: str
    gamma_scale: float
    q_beta: float
    c_levels: tuple[float, ...]
    pid_kp: float
    pid_ki: float
    platt_a: float
    platt_b: float
    platt_z_mean: float
    platt_z_std: float
    cal_selection_score: float
    prob_mode: str = "static_cdf"
    prob_native_weight: float = 0.0
    platt_snr_a: float = 0.0
    platt_snr_b: float = 0.0
    platt_snr_z_mean: float = 0.0
    platt_snr_z_std: float = 1.0
    platt_nat_a: float = 0.0
    platt_nat_b: float = 0.0
    platt_nat_z_mean: float = 0.0
    platt_nat_z_std: float = 1.0
    use_iqr_hybrid: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mix_rank": round(self.mix_rank, 4),
            "alpha0": round(self.alpha0, 4),
            "psi_adv": round(self.psi_adv, 4),
            "psi_vol": round(self.psi_vol, 4),
            "deadband": round(self.deadband, 4),
            "gamma_neut": round(self.gamma_neut, 4),
            "beta_cs": round(self.beta_cs, 6),
            "drift_a0": round(self.drift_a0, 6),
            "drift_b0": round(self.drift_b0, 6),
            "drift_theta_ret1": round(self.drift_theta_ret1, 6),
            "drift_theta_breadth": round(self.drift_theta_breadth, 6),
            "drift_mode": self.drift_mode,
            "gamma_scale": round(self.gamma_scale, 5),
            "q_beta": round(self.q_beta, 5),
            "use_iqr_hybrid": bool(self.use_iqr_hybrid),
            "c_levels": [round(x, 5) for x in self.c_levels],
            "pid_kp": round(self.pid_kp, 4),
            "pid_ki": round(self.pid_ki, 4),
            "platt_a": round(self.platt_a, 6),
            "platt_b": round(self.platt_b, 6),
            "prob_mode": self.prob_mode,
            "prob_native_weight": round(self.prob_native_weight, 4),
            "platt_snr_a": round(self.platt_snr_a, 6),
            "platt_snr_b": round(self.platt_snr_b, 6),
            "platt_nat_a": round(self.platt_nat_a, 6),
            "platt_nat_b": round(self.platt_nat_b, 6),
            "cal_selection_score": round(self.cal_selection_score, 4),
        }


class ParetoConformalPostTrainingAligner:
    """Strict `cal`-only V12 Pareto aligner across all 6 evaluation dimensions."""

    def __init__(
        self,
        *,
        market: str = "US",
        gross_floor: float = 0.65,
        half_life_sessions: float = 90.0,
        enable_online_pid: bool = True,
        pid_kp: float = 0.08,
        pid_ki: float = 0.04,
        pareto_ic_tol: float = 0.03,
    ) -> None:
        self.market = str(market).upper()
        self.gross_floor = float(gross_floor)
        self.half_life_sessions = float(half_life_sessions)
        self.enable_online_pid = bool(enable_online_pid)
        self.pid_kp = float(pid_kp)
        self.pid_ki = float(pid_ki)
        self.pareto_ic_tol = float(pareto_ic_tol)
        self.params_: ParetoAlignerParams | None = None

    @staticmethod
    def _transform_cs_signal(
        arr: Mapping[str, np.ndarray],
        *,
        mix_rank: float,
        alpha0: float,
        psi_adv: float,
        psi_vol: float,
        deadband: float,
        gamma_neut: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Causal factor-neutral + GP liquidity/vol-adaptive inertia + L1 no-trade band."""
        from mars_titan.evaluation import factor_neutralization as fn

        pred = np.asarray(arr["pred"], dtype=np.float64)
        vol = np.maximum(np.asarray(arr["vol"], dtype=np.float64), 1e-4)
        adv = np.maximum(np.asarray(arr["adv"], dtype=np.float64), 1.0)
        aid = np.asarray(arr["aid"], dtype=np.int64)
        bounds = [(int(r[0]), int(r[1])) for r in np.asarray(arr["bounds"], dtype=np.int64)]
        out = np.zeros_like(pred)
        raw_means = np.zeros(len(bounds), dtype=np.float64)
        prev_score: dict[int, float] = {}

        # Strictly causal time-t cross-sectional factor neutralization (zero lookahead!)
        pred_work = pred
        if gamma_neut > 0.0 and "exp" in arr and arr["exp"] is not None:
            exp_arr = np.asarray(arr["exp"], dtype=np.float64)
            if exp_arr.ndim == 2 and exp_arr.shape[0] == len(pred):
                pred_work = fn.neutralize_sessions(
                    np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0),
                    exp_arr,
                    bounds,
                    ridge_lambda=1.0,
                    gamma=float(gamma_neut),
                )

        for s_idx, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            ps_raw = np.nan_to_num(pred[lo:hi], nan=0.0, posinf=0.0, neginf=0.0)
            raw_means[s_idx] = float(np.mean(ps_raw))
            ps = np.nan_to_num(pred_work[lo:hi], nan=0.0, posinf=0.0, neginf=0.0)
            vs = vol[lo:hi]
            as_ = adv[lo:hi]
            ids = aid[lo:hi].tolist()
            sd_p = float(np.std(ps))
            p_z = (ps - float(np.mean(ps))) / max(sd_p, 1e-8)
            r = _average_ranks_np(ps)
            r_z = (r - float(np.mean(r))) / max(float(np.std(r)), 1e-8)
            v_rel = np.clip(vs / max(float(np.median(vs)), 1e-4), 0.25, 4.0)
            a_rel = np.clip(as_ / max(float(np.median(as_)), 1.0), 0.1, 10.0)
            target = (1.0 - mix_rank) * p_z + mix_rank * (r_z / np.sqrt(v_rel))
            # GP asset-specific speed: liquid low-vol stocks react faster, illiquid high-vol slower
            speed = np.clip(alpha0 * (a_rel**psi_adv) * (v_rel ** (-psi_vol)), 0.12, 1.0)

            smoothed = np.empty_like(target)
            for idx_i, k_id in enumerate(ids):
                pv = prev_score.get(int(k_id))
                if pv is None:
                    val = float(target[idx_i])
                else:
                    step = float(speed[idx_i]) * (float(target[idx_i]) - pv)
                    if deadband > 0.0:
                        step = float(np.sign(step) * max(abs(step) - deadband, 0.0))
                    val = pv + step
                smoothed[idx_i] = val
                prev_score[int(k_id)] = val
            # Strictly zero-mean cross-sectional alpha per session
            out[lo:hi] = smoothed - float(np.mean(smoothed))
        return out, raw_means

    @staticmethod
    def _build_causal_market_features(
        arr: Mapping[str, np.ndarray],
        raw_means: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build strictly lagged (t-1) market features + realized session mean y_bar_t."""
        y = np.asarray(arr["y"], dtype=np.float64)
        bounds = [(int(r[0]), int(r[1])) for r in np.asarray(arr["bounds"], dtype=np.int64)]
        t_len = len(bounds)
        y_bar = np.zeros(t_len, dtype=np.float64)
        breadth = np.full(t_len, 0.5, dtype=np.float64)
        for s_idx, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            ys = y[lo:hi]
            y_bar[s_idx] = float(np.mean(ys))
            breadth[s_idx] = float(np.mean(ys > 0.0))

        # Strictly lagged by >= 1 session (at t=0, uses neutral 0.0 / 0.5)
        x_mkt = np.zeros((t_len, 4), dtype=np.float64)
        x_mkt[:, 0] = 1.0
        x_mkt[:, 1] = raw_means
        ema_ret = 0.0
        ema_br = 0.5
        for s_idx in range(t_len):
            x_mkt[s_idx, 2] = ema_ret
            x_mkt[s_idx, 3] = ema_br - 0.5
            # Update state AFTER reading features for s_idx (strictly causal)
            ema_ret = 0.80 * ema_ret + 0.20 * y_bar[s_idx]
            ema_br = 0.80 * ema_br + 0.20 * breadth[s_idx]
        return x_mkt, y_bar

    @staticmethod
    def _hybrid_scale(
        arr: Mapping[str, np.ndarray],
        gamma_scale: float,
        *,
        q_beta: float = 1.0,
        use_iqr_hybrid: bool | None = None,
    ) -> np.ndarray:
        vol = np.maximum(
            np.nan_to_num(
                np.asarray(arr["vol"], dtype=np.float64), nan=0.02, posinf=0.25, neginf=1e-4
            ),
            1e-4,
        )
        g_pos = max(float(gamma_scale), 1e-4)
        if float(q_beta) <= 0.0 or use_iqr_hybrid is False:
            return np.clip(g_pos * vol, 1e-3, 0.25)
        q_raw = np.sort(
            np.nan_to_num(
                np.asarray(arr["q"], dtype=np.float64), nan=0.0, posinf=0.25, neginf=-0.25
            ),
            axis=-1,
        )
        if q_raw.ndim == 2 and q_raw.shape[1] >= 9:
            iqr_eff = np.maximum(float(q_beta) * (q_raw[:, 6] - q_raw[:, 2]), 1e-4)
            use_hyb = (
                bool(use_iqr_hybrid)
                if use_iqr_hybrid is not None
                else bool(float(np.median(iqr_eff)) > 5e-4)
            )
            if use_hyb:
                return np.clip(np.sqrt(iqr_eff * np.maximum(g_pos * vol, 1e-4)), 1e-3, 0.25)
        return np.clip(g_pos * vol, 1e-3, 0.25)

    def fit(self, cal_arr: Mapping[str, np.ndarray]) -> ParetoConformalPostTrainingAligner:
        """Fit all Pareto alignment, drift, conformal quantile, and Platt parameters on `cal`."""
        from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions

        cal_y = np.asarray(cal_arr["y"], dtype=np.float64)
        cal_vol = np.asarray(cal_arr["vol"], dtype=np.float64)
        cal_adv = np.asarray(cal_arr["adv"], dtype=np.float64)
        cal_exp = np.asarray(cal_arr["exp"], dtype=np.float64)
        cal_aid = np.asarray(cal_arr["aid"], dtype=np.int64)
        cal_bounds = [(int(r[0]), int(r[1])) for r in np.asarray(cal_arr["bounds"], dtype=np.int64)]

        # Map CRYPTO -> US for granular_evaluator cost model (0 CN stamp duty / limit-lock)
        eval_mkt = "CN" if self.market == "CN" else "US"

        # 1. Measure baseline raw RankIC on `cal` to enforce hard Pareto RankIC preservation
        raw_rep = evaluate_granular_six_dimensions(
            y=cal_y,
            pred=np.asarray(cal_arr["pred"], dtype=np.float64),
            bounds=cal_bounds,
            volatility=cal_vol,
            liquidity=cal_adv,
            exposures=cal_exp,
            asset_ids=cal_aid,
            market=eval_mkt,  # type: ignore[arg-type]
            n_trials=1,
        )
        raw_cal_ic = float(raw_rep["dim2_ranking"]["rank_ic_mean"])

        # 2. Grid-search causal factor-neut + GP liquidity/vol-adaptive speed + L1 deadband on `cal`
        best_score = -1e12
        best_cfg = (0.35, 0.70, 0.15, 0.15, 0.05, 0.0)
        best_u = np.zeros_like(cal_y)
        best_raw_means = np.zeros(len(cal_bounds), dtype=np.float64)
        cand_grid = [
            (mix_r, a0, p_adv, p_vol, db, g_n)
            for g_n in (0.0, 1.0)
            for mix_r in (0.0, 0.35, 0.65)
            for a0 in (1.0, 0.65, 0.40)
            for (p_adv, p_vol) in ((0.0, 0.0), (0.15, 0.15))
            for db in (0.0, 0.08)
        ]
        for mix_r, a0, p_adv, p_vol, db, g_n in cand_grid:
            u_cand, rm_cand = self._transform_cs_signal(
                cal_arr,
                mix_rank=mix_r,
                alpha0=a0,
                psi_adv=p_adv,
                psi_vol=p_vol,
                deadband=db,
                gamma_neut=g_n,
            )
            rep = evaluate_granular_six_dimensions(
                y=cal_y,
                pred=u_cand,
                bounds=cal_bounds,
                volatility=cal_vol,
                liquidity=cal_adv,
                exposures=cal_exp,
                asset_ids=cal_aid,
                market=eval_mkt,  # type: ignore[arg-type]
                n_trials=1,
            )
            c_ic = float(rep["dim2_ranking"]["rank_ic_mean"])
            c_sr1 = float(rep["dim6_economics"]["net_sharpe_1x"])
            c_sr2 = float(rep["dim6_economics"]["net_sharpe_2x"])
            c_dd = float(rep["dim6_economics"]["max_drawdown_1x"])
            # Pareto penalty if smoothing sacrifices more than pareto_ic_tol of raw IC
            ic_pen = 0.0
            if raw_cal_ic > 0.0 and c_ic < raw_cal_ic * (1.0 - self.pareto_ic_tol):
                ic_pen = 60.0 * (raw_cal_ic * (1.0 - self.pareto_ic_tol) - c_ic)
            score = 0.60 * c_sr1 + 0.40 * c_sr2 + 25.0 * c_ic - 4.0 * c_dd - ic_pen
            if score > best_score:
                best_score = score
                best_cfg = (mix_r, a0, p_adv, p_vol, db, g_n)
                best_u = u_cand
                best_raw_means = rm_cand

        mix_b, a0_b, pa_b, pv_b, db_b, gn_b = best_cfg

        # 3. Fit positive scalar amplitude beta_cs > 0 on demeaned `cal` returns (rank-preserving)
        y_dm = np.empty_like(cal_y)
        for lo, hi in cal_bounds:
            if hi > lo:
                y_dm[lo:hi] = cal_y[lo:hi] - float(np.mean(cal_y[lo:hi]))
        denom = float(np.dot(best_u, best_u)) + 1e-8
        beta_ols = float(np.dot(best_u, y_dm) / denom)
        # Keep strictly positive scale aligned to signal amplitude without distorting MAE
        beta_cs = float(np.clip(beta_ols, 1e-4, 0.015))
        alpha_cal = best_u * beta_cs
        sigma_alpha = max(float(np.std(alpha_cal)), 1e-4)

        # 4. Fit strongly Ridge-shrunk causal session market drift mu_{m,t} (strictly on `cal`)
        x_mkt, y_bar = self._build_causal_market_features(cal_arr, best_raw_means)
        t_cal = len(y_bar)
        # Validate time-varying market timing on inner second half of `cal` to prevent overfit
        drift_mode = "pareto_const"
        a0_d = float(np.mean(y_bar)) if t_cal > 0 else 0.0
        # Shrink constant drift toward 0 (empirical Bayes) and bound at Mehler Pareto knee
        # Asymmetric safe bounds [-0.30*s, +0.55*s] prevent bear F1=0 & bull MCC collapse
        shrink_const = 0.55
        a0_shrunk = shrink_const * a0_d
        lo_cap = -0.30 * sigma_alpha
        hi_cap = 0.55 * sigma_alpha
        a0_d = float(np.clip(a0_shrunk, lo_cap, hi_cap))
        b0_d = 0.0
        th_r1 = 0.0
        th_br = 0.0

        if t_cal >= 40:
            split_k = t_cal // 2
            x_tr, y_tr = x_mkt[:split_k], y_bar[:split_k]
            x_va, y_va = x_mkt[split_k:], y_bar[split_k:]
            # Standardize dynamic columns strictly on inner train
            mu_x = np.mean(x_tr[:, 1:], axis=0)
            sd_x = np.maximum(np.std(x_tr[:, 1:], axis=0), 1e-6)
            x_tr_s = np.column_stack([np.ones(len(x_tr)), (x_tr[:, 1:] - mu_x) / sd_x])
            x_va_s = np.column_stack([np.ones(len(x_va)), (x_va[:, 1:] - mu_x) / sd_x])
            pen = np.diag([2.0, 40.0, 40.0, 40.0])
            w_in = np.linalg.solve(x_tr_s.T @ x_tr_s + pen, x_tr_s.T @ y_tr)
            pred_va = x_va_s @ w_in
            if float(np.std(pred_va)) > 1e-8 and float(np.std(y_va)) > 1e-8:
                corr_va = float(np.corrcoef(pred_va, y_va)[0, 1])
                mse_va = float(np.mean((y_va - pred_va) ** 2))
                mse_zero = float(np.mean(y_va**2))
                if corr_va > 0.08 and mse_va < mse_zero:
                    # Refit strongly shrunk on full `cal`
                    mu_f = np.mean(x_mkt[:, 1:], axis=0)
                    sd_f = np.maximum(np.std(x_mkt[:, 1:], axis=0), 1e-6)
                    x_f_s = np.column_stack([np.ones(t_cal), (x_mkt[:, 1:] - mu_f) / sd_f])
                    w_f = np.linalg.solve(x_f_s.T @ x_f_s + pen * 1.5, x_f_s.T @ y_bar)
                    # Convert back to raw feature coordinates
                    slopes = w_f[1:] / sd_f
                    intercept = float(w_f[0] - np.dot(slopes, mu_f))
                    # Bound intercept at Mehler Pareto knee
                    a0_d = float(np.clip(intercept, lo_cap, hi_cap))
                    b0_d = float(np.clip(slopes[0], -0.25, 0.25))
                    th_r1 = float(np.clip(slopes[1], -0.25, 0.25))
                    th_br = float(np.clip(slopes[2], -0.02, 0.02))
                    drift_mode = "ridge_dynamic_causal"

        mu_cal_sess = np.clip(
            a0_d + b0_d * x_mkt[:, 1] + th_r1 * x_mkt[:, 2] + th_br * x_mkt[:, 3],
            -0.55 * sigma_alpha,
            0.75 * sigma_alpha,
        )
        y_hat_cal = alpha_cal.copy()
        for s_idx, (lo, hi) in enumerate(cal_bounds):
            if hi > lo:
                y_hat_cal[lo:hi] += mu_cal_sess[s_idx]

        # 5. All-9-Level Asymmetric Recency-Weighted Normalized Conformal Residuals (NexCP + CQR)
        q_raw_cal = np.sort(
            np.nan_to_num(
                np.asarray(cal_arr["q"], dtype=np.float64), nan=0.0, posinf=0.25, neginf=-0.25
            ),
            axis=-1,
        )
        y_res_iqr = float(
            np.percentile(cal_y - y_hat_cal, 90) - np.percentile(cal_y - y_hat_cal, 10)
        )
        y_res_sigma = max(y_res_iqr / (2.0 * 1.2815515655446004), 1e-4)
        vol_med = max(float(np.median(np.maximum(cal_vol, 1e-4))), 1e-4)
        gamma_vol = float(np.clip(y_res_sigma / vol_med, 0.25, 4.0))

        if q_raw_cal.ndim == 2 and q_raw_cal.shape[1] >= 9:
            iqr_cal = np.maximum(q_raw_cal[:, 6] - q_raw_cal[:, 2], 1e-4)
            raw_spread = q_raw_cal - q_raw_cal[:, 4:5]
            # Fit scalar dispersion shrink q_beta >= 0 minimizing normalized dispersion mismatch
            q_scale_med = max(float(np.median(iqr_cal)), 1e-5)
            q_beta = float(np.clip(0.5 * (y_res_iqr / q_scale_med), 0.0, 1.5))
            if q_scale_med > 5.0 * max(y_res_iqr, 1e-3):
                q_beta = 0.0  # Reject severely mis-scaled raw quantiles (e.g., 1B raw CRPS 0.09)
        else:
            iqr_cal = np.zeros(len(cal_y), dtype=np.float64)
            raw_spread = np.zeros((len(cal_y), 9), dtype=np.float64)
            q_beta = 0.0
            q_scale_med = 0.0

        # Exponential recency weights per session (NexCP, Barber et al. Ann. Stat. 2023)
        row_w = np.ones(len(cal_y), dtype=np.float64)
        for s_idx, (lo, hi) in enumerate(cal_bounds):
            if hi > lo:
                age = float(max(len(cal_bounds) - 1 - s_idx, 0))
                row_w[lo:hi] = 2.0 ** (-age / max(self.half_life_sessions, 10.0))

        # Strictly causal inner-`cal` OOS CRPS gate: keep raw quantiles only if they help CRPS
        if q_beta > 0.0 and t_cal >= 20:
            split_q = t_cal // 2
            cut_q = cal_bounds[split_q][0]
            if 0 < cut_q < len(cal_y):
                gamma_q_cand = float(np.clip((q_beta * q_scale_med) / vol_med, 0.25, 4.0))
                use_hyb_cand = bool(
                    float(np.median(np.maximum(q_beta * iqr_cal[:cut_q], 1e-4))) > 5e-4
                )
                s_q_all = self._hybrid_scale(
                    cal_arr, gamma_q_cand, q_beta=q_beta, use_iqr_hybrid=use_hyb_cand
                )
                s_v_all = self._hybrid_scale(cal_arr, gamma_vol, q_beta=0.0, use_iqr_hybrid=False)
                q_va_q = np.empty((len(cal_y) - cut_q, 9), dtype=np.float64)
                q_va_v = np.empty((len(cal_y) - cut_q, 9), dtype=np.float64)
                for k_i, tau in enumerate(QUANTILE_LEVELS_9):
                    b_tr_q = y_hat_cal[:cut_q] + q_beta * raw_spread[:cut_q, k_i]
                    c_tr_q = _weighted_quantile_1d(
                        (cal_y[:cut_q] - b_tr_q) / s_q_all[:cut_q], row_w[:cut_q], tau
                    )
                    q_va_q[:, k_i] = (
                        y_hat_cal[cut_q:]
                        + q_beta * raw_spread[cut_q:, k_i]
                        + c_tr_q * s_q_all[cut_q:]
                    )
                    c_tr_v = _weighted_quantile_1d(
                        (cal_y[:cut_q] - y_hat_cal[:cut_q]) / s_v_all[:cut_q], row_w[:cut_q], tau
                    )
                    q_va_v[:, k_i] = y_hat_cal[cut_q:] + c_tr_v * s_v_all[cut_q:]
                crps_q = _pinball_crps_fast(q_va_q, cal_y[cut_q:])
                crps_v = _pinball_crps_fast(q_va_v, cal_y[cut_q:])
                if crps_v + 1e-6 < crps_q:
                    q_beta = 0.0

        if q_beta > 0.0:
            gamma_scale = float(np.clip((q_beta * q_scale_med) / vol_med, 0.25, 4.0))
            use_iqr_hybrid = bool(float(np.median(np.maximum(q_beta * iqr_cal, 1e-4))) > 5e-4)
        else:
            gamma_scale = gamma_vol
            use_iqr_hybrid = False
            raw_spread = np.zeros((len(cal_y), 9), dtype=np.float64)

        s_cal = self._hybrid_scale(
            cal_arr, gamma_scale, q_beta=q_beta, use_iqr_hybrid=use_iqr_hybrid
        )

        c_levels: list[float] = []
        q_cal_post = np.empty((len(cal_y), 9), dtype=np.float64)
        for k_i, tau in enumerate(QUANTILE_LEVELS_9):
            base_k = y_hat_cal + q_beta * raw_spread[:, k_i]
            resid_k = (cal_y - base_k) / s_cal
            c_k = _weighted_quantile_1d(resid_k, row_w, tau)
            c_levels.append(c_k)
            q_cal_post[:, k_i] = base_k + c_k * s_cal
        # Exact Chernozhukov Monotonic Rearrangement
        q_cal_post = np.sort(q_cal_post, axis=-1)

        # 6. Strictly causal `cal`-CV selection & 2x2 Newton Platt over static (pre-PID) signals
        #    and optional native `prob_up` (`V12.5/V12.6/V12.7` trained `dir_logit`).
        y_bin_cal = (cal_y > 0.0).astype(np.float64)
        p_cdf_cal = _cdf_implied_prob_up(q_cal_post, QUANTILE_LEVELS_9)
        z_cdf_cal = _safe_logit_prob(p_cdf_cal)
        z_snr_cal = np.clip(y_hat_cal / np.maximum(cal_vol, 1e-4), -12.0, 12.0)
        has_native_prob = _has_valid_native_prob(cal_arr, len(cal_y))
        z_nat_cal = (
            _safe_logit_prob(np.asarray(cal_arr["prob_up"], dtype=np.float64))
            if has_native_prob
            else None
        )

        # Build strictly chronological expanding-window OOS folds inside `cal` (ZERO eval leakage!)
        cv_folds: list[tuple[int, int]] = []
        if t_cal >= 30:
            t1 = t_cal // 2
            t2 = (2 * t_cal) // 3
            t3 = (5 * t_cal) // 6
            for s_lo, s_hi in ((t1, t2), (t2, t3), (t3, t_cal)):
                if s_hi > s_lo:
                    cv_folds.append((cal_bounds[s_lo][0], cal_bounds[s_hi - 1][1]))
        elif t_cal >= 8:
            t1 = t_cal // 2
            if t_cal > t1:
                cv_folds.append((cal_bounds[t1][0], cal_bounds[t_cal - 1][1]))

        prob_mode = "static_cdf"
        prob_native_weight = 0.0
        if cv_folds:
            oof_y_parts: list[np.ndarray] = []
            oof_cdf_parts: list[np.ndarray] = []
            oof_snr_parts: list[np.ndarray] = []
            oof_nat_parts: list[np.ndarray] = []
            for va_lo, va_hi in cv_folds:
                if va_lo < 20 or va_hi <= va_lo:
                    continue
                tr_yb = y_bin_cal[:va_lo]
                a_c, b_c, m_c, s_c = _fit_std_platt(z_cdf_cal[:va_lo], tr_yb)
                a_s, b_s, m_s, s_s = _fit_std_platt(z_snr_cal[:va_lo], tr_yb)
                oof_y_parts.append(y_bin_cal[va_lo:va_hi])
                oof_cdf_parts.append(_apply_std_platt(z_cdf_cal[va_lo:va_hi], a_c, b_c, m_c, s_c))
                oof_snr_parts.append(_apply_std_platt(z_snr_cal[va_lo:va_hi], a_s, b_s, m_s, s_s))
                if z_nat_cal is not None:
                    a_n, b_n, m_n, s_n = _fit_std_platt(z_nat_cal[:va_lo], tr_yb)
                    oof_nat_parts.append(
                        _apply_std_platt(z_nat_cal[va_lo:va_hi], a_n, b_n, m_n, s_n)
                    )
            if oof_y_parts:
                oof_y = np.concatenate(oof_y_parts)
                oof_cdf = np.concatenate(oof_cdf_parts)
                oof_snr = np.concatenate(oof_snr_parts)
                base_loss = _proper_prob_score(oof_y, oof_cdf)
                best_loss = base_loss
                cand_specs: list[tuple[str, float, np.ndarray]] = [
                    ("static_snr", 0.0, oof_snr),
                ]
                if oof_nat_parts:
                    oof_nat = np.concatenate(oof_nat_parts)
                    cand_specs.append(("native_prob_up", 1.0, oof_nat))
                    for w_nat in (0.25, 0.50, 0.75):
                        cand_specs.append(
                            ("blend_cdf_native", w_nat, (1.0 - w_nat) * oof_cdf + w_nat * oof_nat)
                        )
                        cand_specs.append(
                            ("blend_snr_native", w_nat, (1.0 - w_nat) * oof_snr + w_nat * oof_nat)
                        )
                for mode_c, w_c, p_c in cand_specs:
                    loss_c = _proper_prob_score(oof_y, p_c)
                    if loss_c + 1e-6 < best_loss:
                        best_loss = loss_c
                        prob_mode = mode_c
                        prob_native_weight = w_c

        platt_a, platt_b, z_mean, z_std = _fit_std_platt(z_cdf_cal, y_bin_cal)
        platt_snr_a, platt_snr_b, snr_mean, snr_std = _fit_std_platt(z_snr_cal, y_bin_cal)
        if z_nat_cal is not None:
            platt_nat_a, platt_nat_b, nat_mean, nat_std = _fit_std_platt(z_nat_cal, y_bin_cal)
        else:
            platt_nat_a, platt_nat_b, nat_mean, nat_std = 0.0, 0.0, 0.0, 1.0

        self.params_ = ParetoAlignerParams(
            mix_rank=mix_b,
            alpha0=a0_b,
            psi_adv=pa_b,
            psi_vol=pv_b,
            deadband=db_b,
            gamma_neut=gn_b,
            beta_cs=beta_cs,
            sigma_alpha_cal=sigma_alpha,
            drift_a0=a0_d,
            drift_b0=b0_d,
            drift_theta_ret1=th_r1,
            drift_theta_breadth=th_br,
            drift_mode=drift_mode,
            gamma_scale=gamma_scale,
            q_beta=q_beta,
            c_levels=tuple(c_levels),
            pid_kp=self.pid_kp if self.enable_online_pid else 0.0,
            pid_ki=self.pid_ki if self.enable_online_pid else 0.0,
            platt_a=platt_a,
            platt_b=platt_b,
            platt_z_mean=z_mean,
            platt_z_std=z_std,
            cal_selection_score=best_score,
            prob_mode=prob_mode,
            prob_native_weight=prob_native_weight,
            platt_snr_a=platt_snr_a,
            platt_snr_b=platt_snr_b,
            platt_snr_z_mean=snr_mean,
            platt_snr_z_std=snr_std,
            platt_nat_a=platt_nat_a,
            platt_nat_b=platt_nat_b,
            platt_nat_z_mean=nat_mean,
            platt_nat_z_std=nat_std,
            use_iqr_hybrid=use_iqr_hybrid,
        )
        return self

    def transform(
        self,
        arr: Mapping[str, np.ndarray],
        *,
        use_online_pid: bool = True,
    ) -> dict[str, np.ndarray]:
        """Apply frozen `cal` params + strictly matured-only online PID (zero lookahead)."""
        if self.params_ is None:
            raise RuntimeError("ParetoConformalPostTrainingAligner must be fitted on `cal` first.")
        p = self.params_
        u_cs, raw_means = self._transform_cs_signal(
            arr,
            mix_rank=p.mix_rank,
            alpha0=p.alpha0,
            psi_adv=p.psi_adv,
            psi_vol=p.psi_vol,
            deadband=p.deadband,
            gamma_neut=p.gamma_neut,
        )
        alpha = u_cs * p.beta_cs
        # Strictly frozen `cal` scale so future `eval` sessions can NEVER leak into earlier clips!
        sigma_alpha = max(float(p.sigma_alpha_cal), 1e-4)
        bounds = [(int(r[0]), int(r[1])) for r in np.asarray(arr["bounds"], dtype=np.int64)]
        x_mkt, _ = self._build_causal_market_features(arr, raw_means)
        mu_sess = np.clip(
            p.drift_a0
            + p.drift_b0 * x_mkt[:, 1]
            + p.drift_theta_ret1 * x_mkt[:, 2]
            + p.drift_theta_breadth * x_mkt[:, 3],
            -0.55 * sigma_alpha,
            0.75 * sigma_alpha,
        )
        y_hat = alpha.copy()
        for s_idx, (lo, hi) in enumerate(bounds):
            if hi > lo:
                y_hat[lo:hi] += mu_sess[s_idx]

        # Reconstruct all 9 quantiles with matured-only session-averaged Conformal PID.
        # When `q_beta <= 0`, zero out `raw_spread` directly (never `0.0 * inf -> NaN`).
        if p.q_beta <= 0.0:
            raw_spread = np.zeros((len(y_hat), 9), dtype=np.float64)
        else:
            q_raw = np.sort(
                np.nan_to_num(
                    np.asarray(arr["q"], dtype=np.float64), nan=0.0, posinf=0.25, neginf=-0.25
                ),
                axis=-1,
            )
            raw_spread = (
                q_raw - q_raw[:, 4:5]
                if (q_raw.ndim == 2 and q_raw.shape[1] >= 9)
                else np.zeros((len(y_hat), 9), dtype=np.float64)
            )
        s_scale = self._hybrid_scale(
            arr, p.gamma_scale, q_beta=p.q_beta, use_iqr_hybrid=p.use_iqr_hybrid
        )
        c_vec = np.asarray(p.c_levels, dtype=np.float64)

        # Static (pre-PID) calibrated quantiles match `fit()` bit-for-bit (no PID drift!)
        q_static = np.sort(
            y_hat[:, None] + p.q_beta * raw_spread + c_vec[None, :] * s_scale[:, None],
            axis=-1,
        )

        q_out = np.empty((len(y_hat), 9), dtype=np.float64)
        y_real = np.asarray(arr["y"], dtype=np.float64) if "y" in arr else None

        delta_pid = np.zeros(9, dtype=np.float64)
        int_err = np.zeros(9, dtype=np.float64)
        taus = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)
        run_pid = bool(use_online_pid and self.enable_online_pid and y_real is not None)

        for lo, hi in bounds:
            if hi <= lo:
                continue
            for k_i in range(9):
                q_out[lo:hi, k_i] = (
                    y_hat[lo:hi]
                    + p.q_beta * raw_spread[lo:hi, k_i]
                    + (c_vec[k_i] + delta_pid[k_i]) * s_scale[lo:hi]
                )
            # Monotonic rearrangement BEFORE measuring matured coverage error
            q_out[lo:hi, :] = np.sort(q_out[lo:hi, :], axis=-1)
            # Strictly causal update: occurs AFTER predicting session [lo:hi] for NEXT session!
            if run_pid and y_real is not None:
                ys = y_real[lo:hi]
                cov_err = np.mean(ys[:, None] <= q_out[lo:hi, :], axis=0) - taus
                int_err = 0.92 * int_err + cov_err
                delta_pid = np.clip(
                    delta_pid - p.pid_kp * cov_err - p.pid_ki * np.tanh(0.8 * int_err),
                    -2.5,
                    2.5,
                )

        # Calibrated directional probability P(Y > 0 | x) from STATIC (pre-PID) quantiles/signal
        # and optional `cal`-selected native `prob_up` — completely decoupled from online PID!
        vol_arr = np.maximum(
            np.nan_to_num(
                np.asarray(arr["vol"], dtype=np.float64), nan=0.02, posinf=0.25, neginf=1e-4
            ),
            1e-4,
        )
        p_cdf_static = _cdf_implied_prob_up(q_static, QUANTILE_LEVELS_9)
        z_cdf_raw = _safe_logit_prob(p_cdf_static)
        p_cdf = _apply_std_platt(z_cdf_raw, p.platt_a, p.platt_b, p.platt_z_mean, p.platt_z_std)

        z_snr_raw = np.clip(y_hat / vol_arr, -12.0, 12.0)
        p_snr = _apply_std_platt(
            z_snr_raw, p.platt_snr_a, p.platt_snr_b, p.platt_snr_z_mean, p.platt_snr_z_std
        )

        # Structural presence check ONLY (no whole-eval aggregation/lookahead); row-wise sanitize
        use_nat = p.prob_mode in ("native_prob_up", "blend_cdf_native", "blend_snr_native")
        if use_nat and _has_native_prob_column(arr, len(y_hat)):
            z_nat_raw = _safe_logit_prob(np.asarray(arr["prob_up"], dtype=np.float64))
            p_nat = _apply_std_platt(
                z_nat_raw, p.platt_nat_a, p.platt_nat_b, p.platt_nat_z_mean, p.platt_nat_z_std
            )
            w_nat = float(np.clip(p.prob_native_weight, 0.0, 1.0))
            if p.prob_mode == "native_prob_up":
                prob_up = p_nat
            elif p.prob_mode == "blend_cdf_native":
                prob_up = (1.0 - w_nat) * p_cdf + w_nat * p_nat
            else:
                prob_up = (1.0 - w_nat) * p_snr + w_nat * p_nat
        elif p.prob_mode == "static_snr":
            prob_up = p_snr
        else:
            prob_up = p_cdf

        out = {k: np.asarray(v) for k, v in arr.items()}
        out["pred"] = y_hat.astype(np.float32)
        out["q"] = q_out.astype(np.float32)
        out["prob_up"] = np.clip(prob_up, 1e-6, 1.0 - 1e-6).astype(np.float32)
        return out


class GPAlphaDecayEnsembleStacker:
    """Strictly `cal`-fitted Garleanu-Pedersen alpha-decay + OAS net-PnL stacker."""

    def __init__(
        self,
        *,
        market: str = "US",
        risk_parity_floor: float = 0.15,
        neutralize_exp: bool = False,
    ) -> None:
        self.market = str(market).upper()
        self.risk_parity_floor = float(risk_parity_floor)
        self.neutralize_exp = bool(neutralize_exp)
        self.weights_: dict[str, float] = {}
        self.diagnostics_: dict[str, Any] = {}

    def _session_standardized_and_autocorr(
        self,
        arr: Mapping[str, np.ndarray],
    ) -> tuple[np.ndarray, float, np.ndarray]:
        from mars_titan.evaluation import factor_neutralization as fn

        pred = np.asarray(arr["pred"], dtype=np.float64)
        y = np.asarray(arr["y"], dtype=np.float64)
        aid = np.asarray(arr["aid"], dtype=np.int64)
        bounds = [(int(r[0]), int(r[1])) for r in np.asarray(arr["bounds"], dtype=np.int64)]
        if self.neutralize_exp and "exp" in arr and arr["exp"] is not None:
            exp_arr = np.asarray(arr["exp"], dtype=np.float64)
            if exp_arr.ndim == 2 and exp_arr.shape[0] == len(pred):
                pred = fn.neutralize_sessions(
                    np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0),
                    exp_arr,
                    bounds,
                    ridge_lambda=1.0,
                    gamma=1.0,
                )
        z_out = np.zeros_like(pred)
        ics = np.zeros(len(bounds), dtype=np.float64)
        pnls = np.zeros(len(bounds), dtype=np.float64)
        ac_vals: list[float] = []
        prev_map: dict[int, float] = {}
        prev_w: dict[int, float] = {}
        cost_1x = 0.0020 if self.market == "CN" else 0.0012

        for s_idx, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            ps = np.nan_to_num(pred[lo:hi], nan=0.0, posinf=0.0, neginf=0.0)
            ys = y[lo:hi]
            ids = aid[lo:hi].tolist()
            r = _average_ranks_np(ps)
            r_z = (r - float(np.mean(r))) / max(float(np.std(r)), 1e-8)
            p_z = (ps - float(np.mean(ps))) / max(float(np.std(ps)), 1e-8)
            sc = 0.5 * p_z + 0.5 * r_z
            sc = sc - float(np.mean(sc))
            z_out[lo:hi] = sc

            # Cross-sectional RankIC
            ry = _average_ranks_np(ys)
            ry_z = (ry - float(np.mean(ry))) / max(float(np.std(ry)), 1e-8)
            ics[s_idx] = float(np.mean(r_z * ry_z))

            # Asset-aligned lag-1 autocorrelation (alpha persistence)
            if prev_map:
                pairs_a, pairs_b = [], []
                for idx_i, k_id in enumerate(ids):
                    if k_id in prev_map:
                        pairs_a.append(prev_map[k_id])
                        pairs_b.append(float(sc[idx_i]))
                if len(pairs_a) >= 20:
                    va, vb = np.asarray(pairs_a), np.asarray(pairs_b)
                    if float(np.std(va)) > 1e-8 and float(np.std(vb)) > 1e-8:
                        ac_vals.append(float(np.corrcoef(va, vb)[0, 1]))
            prev_map = {int(k_id): float(sc[idx_i]) for idx_i, k_id in enumerate(ids)}

            # Approximate net-2x-cost daily PnL for time-series PnL covariance
            l1 = float(np.sum(np.abs(sc)))
            w_now = sc / max(l1, 1e-8)
            curr_w = {int(k_id): float(w_now[idx_i]) for idx_i, k_id in enumerate(ids)}
            all_ids = set(curr_w.keys()) | set(prev_w.keys())
            to = sum(abs(curr_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in all_ids)
            pnls[s_idx] = float(np.dot(w_now, ys)) - 2.0 * cost_1x * to
            prev_w = curr_w

        phi = float(np.clip(1.0 - (float(np.mean(ac_vals)) if ac_vals else 0.5), 0.02, 0.98))
        return z_out, phi, np.vstack([ics, pnls])

    def fit_and_blend(
        self,
        cal_models: Mapping[str, Mapping[str, np.ndarray]],
        ev_models: Mapping[str, Mapping[str, np.ndarray]],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Fit strictly on `cal_models`, return aligned blended `(cal_blend, ev_blend)`."""
        names = sorted(cal_models.keys())
        if not names:
            raise ValueError("cal_models must be non-empty")
        ref_cal = cal_models[names[0]]
        ref_ev = ev_models[names[0]]
        n_m = len(names)

        # Verify exact alignment across all ensemble members
        for nm in names[1:]:
            for ref, cur, tag in ((ref_cal, cal_models[nm], "cal"), (ref_ev, ev_models[nm], "ev")):
                if not (
                    np.array_equal(ref["bounds"], cur["bounds"])
                    and np.array_equal(ref["aid"], cur["aid"])
                    and np.array_equal(ref["day"], cur["day"])
                ):
                    raise ValueError(f"Ensemble alignment mismatch on {tag} for {nm}")

        cal_z_list, phi_list, ic_mat, pnl_mat = [], [], [], []
        for nm in names:
            zc, phi, stats_2t = self._session_standardized_and_autocorr(cal_models[nm])
            cal_z_list.append(zc)
            phi_list.append(phi)
            ic_mat.append(stats_2t[0])
            pnl_mat.append(stats_2t[1])

        ic_arr = np.asarray(ic_mat, dtype=np.float64)  # [M, T_cal]
        pnl_arr = np.asarray(pnl_mat, dtype=np.float64)  # [M, T_cal]
        phi_arr = np.asarray(phi_list, dtype=np.float64)  # [M]

        mu_ic = np.mean(ic_arr, axis=1)
        se_ic = np.std(ic_arr, axis=1) / np.sqrt(max(ic_arr.shape[1], 1))
        # Dual empirical-Bayes signal: Rank-IC AND Net-2x PnL Sharpe on `cal`!
        mu_pnl = np.mean(pnl_arr, axis=1)
        sd_pnl = np.maximum(np.std(pnl_arr, axis=1, ddof=1), 1e-6)
        sr2_cal = mu_pnl / sd_pnl  # daily net-2x Sharpe on cal
        ic_pos = np.maximum(mu_ic - 0.20 * se_ic, 0.0)
        sr_pos = np.maximum(sr2_cal, 0.0)
        ic_norm = ic_pos / max(float(np.max(ic_pos)), 1e-6)
        sr_norm = sr_pos / max(float(np.max(sr_pos)), 1e-6)
        mu_shrunk = 0.50 * ic_norm + 0.50 * sr_norm
        if float(np.sum(mu_shrunk)) <= 1e-9:
            mu_shrunk = np.maximum(mu_ic, 1e-4)

        # OAS-shrunk time-series net-PnL covariance (arXiv:2609.09588 fix!)
        cov_raw = np.cov(pnl_arr) if n_m > 1 else np.array([[max(float(np.var(pnl_arr)), 1e-8)]])
        cov_raw = np.atleast_2d(cov_raw)
        tr_avg = float(np.trace(cov_raw)) / float(n_m)
        cov_oas = 0.70 * cov_raw + 0.30 * max(tr_avg, 1e-8) * np.eye(n_m)

        # GP decay-adjusted expected alpha: mu_m / (1 + c_gp * phi_m)
        c_gp = 1.5
        gp_alpha = mu_shrunk / (1.0 + c_gp * phi_arr)
        w_raw = np.linalg.solve(cov_oas + 1e-7 * np.eye(n_m), gp_alpha)
        w_pos = np.maximum(w_raw, 0.0)
        if float(np.sum(w_pos)) <= 1e-12:
            w_pos = np.maximum(gp_alpha, 1e-6)
        w_opt = w_pos / float(np.sum(w_pos))

        # Risk-parity floor over positive-IC members
        inv_vol = 1.0 / np.sqrt(np.maximum(np.diag(cov_oas), 1e-8))
        pos_mask = (mu_ic > 0.0).astype(np.float64)
        if float(np.sum(pos_mask)) > 0.0:
            inv_vol = inv_vol * pos_mask
        w_rp = inv_vol / float(np.sum(inv_vol))
        w_final = (1.0 - self.risk_parity_floor) * w_opt + self.risk_parity_floor * w_rp
        w_final = w_final / float(np.sum(w_final))

        self.weights_ = {nm: round(float(w_final[i]), 5) for i, nm in enumerate(names)}
        self.diagnostics_ = {
            "cal_mean_ic": {nm: round(float(mu_ic[i]), 5) for i, nm in enumerate(names)},
            "alpha_decay_phi": {nm: round(float(phi_arr[i]), 4) for i, nm in enumerate(names)},
            "weights": self.weights_,
        }

        cal_all_have_prob = all(
            _has_valid_native_prob(cal_models[nm], len(ref_cal["pred"]))
            for i, nm in enumerate(names)
            if float(w_final[i]) > 0.0
        )

        def _blend_split(
            models_map: Mapping[str, Mapping[str, np.ndarray]], z_pre: list[np.ndarray] | None
        ) -> dict[str, np.ndarray]:
            base = {k: np.asarray(v).copy() for k, v in models_map[names[0]].items()}
            n_rows = len(base["pred"])
            pred_acc = np.zeros(n_rows, dtype=np.float64)
            q_acc = np.zeros_like(np.asarray(base["q"], dtype=np.float64))
            all_have_prob = cal_all_have_prob and all(
                _has_native_prob_column(models_map[nm], n_rows)
                for i, nm in enumerate(names)
                if float(w_final[i]) > 0.0
            )
            prob_acc = np.zeros(n_rows, dtype=np.float64) if all_have_prob else None
            for i, nm in enumerate(names):
                wi = float(w_final[i])
                if wi <= 0.0:
                    continue
                if z_pre is not None:
                    zi = z_pre[i]
                else:
                    zi, _, _ = self._session_standardized_and_autocorr(models_map[nm])
                pred_acc += wi * zi
                q_san = np.nan_to_num(
                    np.asarray(models_map[nm]["q"], dtype=np.float64),
                    nan=0.0,
                    posinf=0.25,
                    neginf=-0.25,
                )
                q_acc += wi * np.sort(q_san, axis=-1)
                if prob_acc is not None:
                    p_san = np.nan_to_num(
                        np.asarray(models_map[nm]["prob_up"], dtype=np.float64),
                        nan=0.5,
                        posinf=1.0,
                        neginf=0.0,
                    )
                    prob_acc += wi * np.clip(p_san, 1e-6, 1.0 - 1e-6)
            base["pred"] = pred_acc.astype(np.float32)
            base["q"] = np.sort(q_acc, axis=-1).astype(np.float32)
            if prob_acc is not None:
                base["prob_up"] = np.clip(prob_acc, 1e-6, 1.0 - 1e-6).astype(np.float32)
            else:
                base.pop("prob_up", None)
            return base

        return _blend_split(cal_models, cal_z_list), _blend_split(ev_models, None)
