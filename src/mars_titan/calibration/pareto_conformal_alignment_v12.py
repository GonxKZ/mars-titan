"""MARS-TITAN V14 Beyond-SOTA Stage-3 Multi-Objective Post-Training Alignment & Stacking.

Strictly `cal`-only fitted (ZERO `eval` lookahead, `< 2024` seal preserved) and
accelerated by portable C++17 + OpenMP IEEE-754 FP64 kernels (`_pareto_native.py`)
with exact pure-NumPy fallbacks (`< 1e-12` parity on same binary).

Six unified scientific pillars (A1–A6) + Bare-Metal Kernel Layer (A7):
1. **A1 (`WNS-Geo`):** Kurtosis-adaptive heavy-tail bounded-influence signal geometry
   (`h(c) = c * tanh((x - med) / (sig * c))` scaled by `max(1.4826*MAD, IQR/1.349)`
   + exact Acklam FP64 Blom normal scores `Phi^{-1}((r - 3/8) / (N + 1/4))`).
   Engages automatically per stratum when `cal` signal kurtosis `> 15.0` (e.g. heavy-tail
   Crypto `kurt = 189..318`, preventing linear slope sign-flip), while preserving clean
   linear conviction on normal-tailed Equities (`kurt = 6..8`).
2. **A2 (`HEB-MCP` + `DR-GP`):** Volatility-normalized Hierarchical Empirical-Bayes
   Mondrian stratification (Equities vs Crypto when both have `>= 30` investable
   assets across `>= 20` `cal` sessions; exact no-op on single-class panels),
   independent per-stratum normalization + 24-config Crypto GP subgrid under exact
   `$10M / 8 bps / eta=0.18 / 0 lock` Crypto cost physics (`w_gamma = 0.0`), purged
   (`1`-session gap) inner-`cal` split-half dominance gate on the exact deployed
   transform, Newey-West HAC positive-part EB shrinkage on dimensionless `tilde_beta_g`
   and conformal wings, decoupled directional base-rate intercepts `b_g` / `mu_{g,t}`,
   and pre-specified cross-class amplitude ratio cap enforced on realized amplitudes.
3. **A3 (`WC-DSCRC` + `HT-GPD-CP`):** Winner's-Curse-corrected dual-scale conformal:
   - Converged weighted Huber IRLS investable slope + Newey-West HAC EB reliability
     (skipping sessions with `< 5` investable assets; removes arbitrary `0.015` cap).
   - Strictly matured (`s < t`) online Bayesian WLS portfolio-slope multiplier
     `kappa_{g,t}` (`N_0 = 25, lambda = 0.96`, clamped `[0.15, 1.40]`).
   - Strictly monotone 21-bin Huber-Isotonic `q50` anchor + zero-bias per-session
     median shift `c_{g,50} * med(s_{g,t})` with frozen `delta_PID[idx_q50] = 0.0`
     and fixed-`q50` split monotone projection (`q50` NEVER moves!).
   - Investable-universe Chebyshev conviction-tilted dual scale `phi_eta(r_w)`,
     single-coordinate recency-weighted Hosking-Wallis PWM-GPD tail conformal
     (`xi in [-0.15, 0.45]`, refitted `sigma = a0 * (1 - xi)` after clip, exact
     `expm1(xi * log(p_u / alpha)) / xi`), complete-wing variance targeting
     `q'_tau = q50 + m_t * (q_tau - q50)` (`m_t in [0.65, 2.25]`), and `0` crossings.
4. **A4 (`IVAP` + Platt):** Session-normalized `O(N log N)` Inductive Venn-Abers
   (`VennAbersCalibrator`, `w_{i,s} = (1 / N_{g,s}) * 2^(-age_s / H)`, `w_reg in {1.0, 4.0}`)
   blended monotonically with damped Newton Platt (`lam in {0.0, 0.25, 0.50, 0.75, 1.0}`)
   per stratum via strictly cross-fitted purged chronological 3-fold `cal` CV using
   consistent session-normalized weights (`LogLoss + 2 * Brier + max(ECE - 0.008, 0)`
   with `+1e-4` parsimony margin over Platt).
5. **A5 (`E-Shift`):** Vovk (2003) smoothed sequential conformal test supermartingale
   (`p_s = (|{k < s : r_k > r_s}| + U_s * (1 + |{k < s : r_k == r_s}|)) / s`,
   exact i.i.d. `Uniform(0, 1)` under ANY exchangeable null including discrete ties &
   point masses; Shiryaev-Roberts weighted-start mixture `M_s = R_s + C_s`,
   Shafer/Vovk-Wang calibrator `B = {0.25, 0.50, 0.75}`, `e_max = 8.0`) computed on
   frozen stateless calibration quantiles over investable rows, modulating strictly
   matured (`s < t`) online PID gain `1 + beta_p * S_{t-1}`.
6. **A6 (`O-GP-Stack`):** `GPAlphaDecayEnsembleStacker` V14 with cancellation-free
   Chen-Wiesel-Eldar-Hero OAS + Constant-Correlation (and nonlinear eig shrinkage
   if `M >= 30`), Simplex-Constrained Convex QP + active-set KKT check + `M x M`
   cross-model turnover-netting `Omega_dz` (including signed exits on asset union) +
   multi-horizon GP decay `phi^(1,2,5)` + Family-Hierarchical Risk-Parity floor +
   scale-invariant deployed holdings + decoupled CRPS/LogLoss Q/P stacking.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize

from mars_titan.calibration import _pareto_native as _pn
from mars_titan.calibration.venn_abers_ltt import VennAbersCalibrator
from mars_titan.models.baselines.master_cross_stock_sota import (
    QUANTILE_LEVELS_9,
    _average_ranks_np,
)


def _resolve_quantile_indices(levels: Sequence[float]) -> dict[str, int]:
    """Validate strictly ascending canonical 9-quantile grid and resolve column indices by level."""
    lv = np.asarray(levels, dtype=np.float64).reshape(-1)
    if lv.shape[0] != 9 or not bool(np.all(np.isfinite(lv))) or not bool(np.all(np.diff(lv) > 0.0)):
        raise ValueError(f"Expected 9 strictly ascending finite quantile levels, got {levels!r}")

    def _find(target: float) -> int:
        idx = int(np.argmin(np.abs(lv - target)))
        if abs(float(lv[idx]) - target) > 1e-4:
            raise ValueError(f"Canonical quantile level {target} missing from grid {levels!r}")
        return idx

    return {
        "q01": _find(0.01),
        "q05": _find(0.05),
        "q10": _find(0.10),
        "q25": _find(0.25),
        "q50": _find(0.50),
        "q75": _find(0.75),
        "q90": _find(0.90),
        "q95": _find(0.95),
        "q99": _find(0.99),
    }


_QIDX: dict[str, int] = _resolve_quantile_indices(QUANTILE_LEVELS_9)
_TAUS_9: np.ndarray = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)


def _validate_input_quantile_levels(
    arr: Mapping[str, np.ndarray],
    *,
    require_quantile_levels: bool = False,
) -> None:
    """Fail-closed validation of input quantile matrix shape and canonical `QUANTILE_LEVELS_9`."""
    n_expected: int | None = None
    if "pred" in arr and arr["pred"] is not None:
        n_expected = int(np.asarray(arr["pred"]).shape[0])
    elif "y" in arr and arr["y"] is not None:
        n_expected = int(np.asarray(arr["y"]).shape[0])

    has_q = "q" in arr and arr["q"] is not None
    if has_q:
        q_arr = np.asarray(arr["q"])
        if q_arr.ndim != 2 or q_arr.shape[1] != 9:
            raise ValueError(
                f"Input 'q' must have shape (N, 9) matching QUANTILE_LEVELS_9, got {q_arr.shape}"
            )
        if n_expected is not None and q_arr.shape[0] != n_expected:
            raise ValueError(f"Input 'q' rows {q_arr.shape[0]} != expected rows {n_expected}")

    if "quantile_levels" in arr:
        raw_ql = arr["quantile_levels"]
        if raw_ql is None:
            raise ValueError("Input 'quantile_levels' cannot be None.")
        ql = np.asarray(raw_ql, dtype=np.float64)
        if ql.ndim != 1 or ql.shape != _TAUS_9.shape:
            raise ValueError(f"Input 'quantile_levels' must be 1-D with shape (9,), got {ql.shape}")
        if not bool(np.all(np.isfinite(ql))) or not bool(
            np.allclose(ql, _TAUS_9, atol=1e-7, rtol=0.0)
        ):
            raise ValueError(
                f"Input quantile_levels {ql.tolist()} does not match canonical "
                f"QUANTILE_LEVELS_9 {_TAUS_9.tolist()}"
            )
    elif require_quantile_levels and has_q:
        raise ValueError(
            "Input carries 'q' without required 'quantile_levels' metadata (fail-closed)."
        )


def _extract_validated_bounds(
    arr: Mapping[str, np.ndarray],
    n_rows: int,
) -> list[tuple[int, int]]:
    """Fail-closed integer-dtype & disjoint session bounds validation BEFORE int64 casting."""
    if "bounds" not in arr or arr["bounds"] is None:
        raise ValueError("Input mapping must contain integer 'bounds' of shape (S, 2).")
    b_raw = np.asarray(arr["bounds"])
    if b_raw.ndim != 2 or b_raw.shape[1] != 2:
        raise ValueError(f"bounds must have shape (S, 2), got {b_raw.shape}")
    if b_raw.shape[0] > 0 and not np.issubdtype(b_raw.dtype, np.integer):
        raise ValueError(f"bounds must have integer dtype, got {b_raw.dtype}")
    if np.issubdtype(b_raw.dtype, np.unsignedinteger) and b_raw.size > 0:
        if int(np.max(b_raw)) > np.iinfo(np.int64).max:
            raise ValueError("unsigned bounds exceed int64 range")
    b64 = np.asarray(b_raw, dtype=np.int64)
    if b64.shape[0] > 0:
        los = b64[:, 0]
        his = b64[:, 1]
        if bool(np.any(los < 0)) or bool(np.any(his > n_rows)) or bool(np.any(his < los)):
            raise ValueError(f"bounds out of range [0, {n_rows}] or hi < lo")
        if b64.shape[0] > 1 and bool(np.any(los[1:] < his[:-1])):
            raise ValueError("bounds sessions must be non-overlapping and sorted")
    return [(int(r[0]), int(r[1])) for r in b64]


# =============================================================================
# Core Low-Level Primitives (Exact FP64 + Native C++17 Acceleration)
# =============================================================================


def _fast_average_ranks_f32(values: np.ndarray) -> np.ndarray:
    """Exact FP32 1-based average ranks (matching `online_aggregator._average_ranks`)."""
    arr = np.asarray(values, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)
    order = np.argsort(arr, kind="mergesort")
    sv = arr[order]
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    if n > 1:
        diff[1:] = sv[1:] != sv[:-1]
    if bool(np.all(diff)):
        ranks = np.empty(n, dtype=np.float32)
        ranks[order] = np.arange(1, n + 1, dtype=np.float32)
        return ranks
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_r = ((starts + 1 + ends) * 0.5).astype(np.float32)
    ranks_sorted = np.repeat(avg_r, ends - starts)
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = ranks_sorted
    return ranks


def _fast_rank_ic_prepped(pred: np.ndarray, ly: np.ndarray, n_y: float) -> float:
    """Exact Spearman RankIC using precomputed target rank residuals `(ly, n_y)` in FP64."""
    if n_y <= 0.0:
        return float("nan")
    r_p = _fast_average_ranks_f32(pred).astype(np.float64)
    lp = r_p - float(np.mean(r_p))
    n_p = float(np.dot(lp, lp))
    denom = math.sqrt(n_p * n_y)
    if denom <= 0.0 or not math.isfinite(denom):
        return float("nan")
    num = float(np.dot(lp, np.asarray(ly, dtype=np.float64)))
    val = num / denom
    return float(max(-1.0, min(1.0, val))) if math.isfinite(val) else float("nan")


def _clean_and_sort_q9(q_in: np.ndarray, *, fixed_q50: bool = False) -> np.ndarray:
    """Fast `nan_to_num` + monotone row sort (holding `q50` immutable when `fixed_q50=True`)."""
    q64 = np.asarray(q_in, dtype=np.float64)
    if q64.ndim == 2 and q64.shape[1] == 9:
        nat = _pn.clean_and_sort_q9_native(q64, fixed_q50=fixed_q50)
        if nat is not None:
            return nat
    cleaned = np.nan_to_num(q64, nan=0.0, posinf=0.25, neginf=-0.25)
    if not fixed_q50 or cleaned.ndim != 2 or cleaned.shape[1] != 9:
        return np.sort(cleaned, axis=-1)
    return _project_monotone_fixed_q50_np(cleaned)


def _project_monotone_fixed_q50_np(q_mat: np.ndarray) -> np.ndarray:
    """Hold `q[:, idx_q50]` immutable; project lower wings `<= q50` and upper wings `>= q50`."""
    idx_m = _QIDX["q50"]
    out = np.asarray(q_mat, dtype=np.float64).copy()
    q50 = out[:, idx_m : idx_m + 1]
    lo = np.sort(np.minimum(out[:, :idx_m], q50), axis=-1)
    hi = np.sort(np.maximum(out[:, idx_m + 1 :], q50), axis=-1)
    out[:, :idx_m] = lo
    out[:, idx_m + 1 :] = hi
    return out


def _acklam_norm_ppf_python(p: np.ndarray) -> np.ndarray:
    """Exact Peter J. Acklam inverse standard normal CDF + 1 Halley step in pure NumPy FP64."""
    from scipy.special import erfc

    pa = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    a = np.array(
        [
            -3.969683028665376e01,
            2.209460984245205e02,
            -2.759285104469687e02,
            1.383577518672690e02,
            -3.066479806614716e01,
            2.506628277459239e00,
        ],
        dtype=np.float64,
    )
    b = np.array(
        [
            -5.447609879822406e01,
            1.615858368580409e02,
            -1.556989798598866e02,
            6.680131188771972e01,
            -1.328068155288572e01,
        ],
        dtype=np.float64,
    )
    c = np.array(
        [
            -7.784894002430293e-03,
            -3.223964580411365e-01,
            -2.400758277161838e00,
            -2.549732539343734e00,
            4.374664141464968e00,
            2.938163982698783e00,
        ],
        dtype=np.float64,
    )
    d = np.array(
        [
            7.784695709041462e-03,
            3.224671290700398e-01,
            2.445134137142996e00,
            3.754408661907416e00,
        ],
        dtype=np.float64,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    x = np.empty_like(pa)

    m_lo = pa < p_low
    if np.any(m_lo):
        q = np.sqrt(-2.0 * np.log(pa[m_lo]))
        x[m_lo] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    m_mid = (~m_lo) & (pa <= p_high)
    if np.any(m_mid):
        q = pa[m_mid] - 0.5
        r = q * q
        x[m_mid] = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    m_hi = pa > p_high
    if np.any(m_hi):
        q = np.sqrt(-2.0 * np.log(1.0 - pa[m_hi]))
        x[m_hi] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    inv_sqrt2 = 0.70710678118654752440
    inv_sqrt2pi = 0.39894228040143267794
    err = np.where(
        pa <= 0.5,
        0.5 * erfc(-x * inv_sqrt2) - pa,
        (1.0 - pa) - 0.5 * erfc(x * inv_sqrt2),
    )
    pdf = inv_sqrt2pi * np.exp(-0.5 * x * x)
    step = np.where(pdf > 1e-300, err / np.maximum(pdf, 1e-300), 0.0)
    x = x - step / (1.0 + 0.5 * x * step)
    return x


def _wns_geo_session_transform(
    pred: np.ndarray,
    bounds: Sequence[tuple[int, int]],
    *,
    c_tanh: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """A1 WNS-Geo: bounded-influence MAD/IQR `c*tanh(z/c)` + Acklam Blom normal scores.

    Note: Blom scores use exact 1-based midranks `Phi^{-1}((r - 3/8)/(N + 1/4))`;
    `h_geo` is strictly monotone in exact real arithmetic (extreme outliers `|z| >> 20`
    saturate to `+/- c` in IEEE-754 FP64, and degenerate two-point distributions retain
    fixed standardized kurtosis `(n - 2)^2 / (n - 1)`).
    """
    p64 = np.asarray(pred, dtype=np.float64).reshape(-1)
    b64 = (
        np.asarray(bounds, dtype=np.int64).reshape(-1, 2) if bounds else np.empty((0, 2), np.int64)
    )
    native = _pn.wns_geo_session_transform_native(p64, b64, c_tanh=c_tanh)
    if native is not None:
        return native

    n_rows = p64.shape[0]
    h_geo = np.zeros(n_rows, dtype=np.float64)
    z_blom = np.zeros(n_rows, dtype=np.float64)
    c_val = float(c_tanh) if (c_tanh > 0.0 and math.isfinite(c_tanh)) else 3.0
    for lo, hi in bounds:
        n = hi - lo
        if n < 2:
            continue
        seg = p64[lo:hi]
        fin = np.isfinite(seg)
        med = float(np.median(seg[fin])) if np.any(fin) else 0.0
        clean = np.where(fin, seg, med)
        m = float(np.median(clean))
        q25, q75 = np.percentile(clean, [25.0, 75.0])
        iqr = float(q75 - q25)
        mad = float(np.median(np.abs(clean - m)))
        sig = max(1.4826 * mad, iqr / 1.3489795003921634)
        if sig <= 1e-8:
            sig = float(np.std(clean))
        if sig > 1e-12:
            hv = c_val * np.tanh((clean - m) / (sig * c_val))
            hv = hv - float(np.mean(hv))
            hsd = float(np.std(hv))
            if hsd > 1e-12:
                h_geo[lo:hi] = hv / hsd
        r1 = _average_ranks_np(clean).astype(np.float64) + 1.0
        p_blom = np.clip((r1 - 0.375) / (float(n) + 0.25), 1e-12, 1.0 - 1e-12)
        gv = _acklam_norm_ppf_python(p_blom)
        gv = gv - float(np.mean(gv))
        gsd = float(np.std(gv))
        if gsd > 1e-12:
            z_blom[lo:hi] = gv / gsd
    return h_geo, z_blom


def _safe_pearson_kurtosis(x: np.ndarray) -> float | None:
    """Underflow- and overflow-safe scale-invariant Pearson kurtosis (`E[(z^2)^2]`)."""
    if len(x) == 0:
        return None
    # Rescale by max(|x|) BEFORE computing mean so 1e308 inputs never overflow sum(x)!
    m_raw = float(np.max(np.abs(x)))
    if m_raw <= 0.0 or not math.isfinite(m_raw):
        return None
    x_scaled = x / m_raw
    xc = x_scaled - float(np.mean(x_scaled))
    m_abs = float(np.max(np.abs(xc)))
    if m_abs <= 0.0 or not math.isfinite(m_abs):
        return None
    # Rescale centered deviations before squaring so 1e-200 never underflows variance!
    xs = xc / m_abs
    sd = float(np.std(xs))
    if sd <= 0.0 or not math.isfinite(sd):
        return None
    z = xs / sd
    k_val = float(np.mean((z * z) ** 2))
    return k_val if math.isfinite(k_val) else None


def _estimate_session_signal_kurtosis(
    pred: np.ndarray,
    bounds: Sequence[tuple[int, int]],
) -> float:
    """Compute scale-invariant max(pooled-raw kurtosis, p90 session kurtosis) strictly on `cal`."""
    p64 = np.nan_to_num(np.asarray(pred, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if len(p64) < 20 or not bounds:
        return 3.0
    # 1. Scale-invariant, underflow-safe pooled Pearson kurtosis
    raw_k = _safe_pearson_kurtosis(p64)
    raw_kurt = raw_k if raw_k is not None else 3.0
    # 2. Scale-invariant, underflow-safe p90 per-session Pearson kurtosis
    sess_kurts: list[float] = []
    for lo, hi in bounds:
        if hi - lo < 10:
            continue
        ks = _safe_pearson_kurtosis(p64[lo:hi])
        if ks is not None:
            sess_kurts.append(ks)
    p90_sess = float(np.percentile(sess_kurts, 90)) if sess_kurts else 3.0
    return max(raw_kurt, p90_sess)


def _neutralize_sessions_fast(
    score: np.ndarray,
    exposures: np.ndarray,
    bounds: Sequence[tuple[int, int]],
    *,
    ridge_lambda: float = 1.0,
    gamma: float = 1.0,
    include_intercept: bool = True,
) -> np.ndarray:
    """Exact FP64 Ridge factor neutralization accelerated by C++17+OpenMP (no BLAS thrashing)."""
    b64 = (
        np.asarray(bounds, dtype=np.int64).reshape(-1, 2) if bounds else np.empty((0, 2), np.int64)
    )
    native = _pn.neutralize_sessions_native(
        score,
        exposures,
        b64,
        ridge_lambda=ridge_lambda,
        gamma=gamma,
        include_intercept=include_intercept,
    )
    if native is not None:
        return native
    from mars_titan.evaluation import factor_neutralization as fn

    return fn.neutralize_sessions(
        score,
        exposures,
        list(bounds),
        ridge_lambda=ridge_lambda,
        gamma=gamma,
        include_intercept=include_intercept,
    )


def _normalize_adv_usd_fast(liquidity: np.ndarray | None, n: int) -> np.ndarray:
    """Exact pure-NumPy mirror of `granular_evaluator._normalize_adv_usd`."""
    if liquidity is None:
        return np.full(n, 1e7, dtype=np.float64)
    l_raw = np.nan_to_num(np.asarray(liquidity, dtype=np.float64), nan=0.0)
    l_med = float(np.median(l_raw)) if len(l_raw) else 0.0
    if l_med > 50.0:
        return np.clip(l_raw, 1e4, 1e12)
    if l_med >= 6.0:
        return np.exp(np.clip(l_raw, 8.0, 25.0))
    return 1e7 * np.exp(np.clip(l_raw, -4.0, 4.0))


def _weighted_quantiles_1d(
    values: np.ndarray, weights: np.ndarray, qs: Sequence[float]
) -> list[float]:
    """Exact finite-sample weighted quantiles in FP64 (O(N) native quickselect or mergesort)."""
    qs_arr = np.asarray(qs, dtype=np.float64)
    native = _pn.weighted_quantiles_1d_multi_native(values, weights, qs_arr)
    if native is not None:
        return [float(x) for x in native]
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    fin = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(fin):
        return [0.0 for _ in qs]
    v = v[fin]
    w = w[fin]
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    max_w = float(np.max(w_s))
    if not (max_w > 0.0) or not math.isfinite(max_w):
        med = float(np.median(v_s))
        return [med for _ in qs]
    # Exact power-of-2 rescaling via frexp/ldexp: ZERO mantissa rounding (0.0 ULP match to C++!)
    # while preventing overflow on 1e308 weights AND underflow on 1e-300 weights!
    _, exp_max = math.frexp(max_w)
    cdf = np.cumsum(np.ldexp(w_s, -exp_max))
    total = float(cdf[-1])
    if total <= 0.0 or not math.isfinite(total):
        med = float(np.median(v_s))
        return [med for _ in qs]
    cdf = cdf / total
    n_m1 = len(v_s) - 1
    out: list[float] = []
    for q in qs:
        q_c = float(np.clip(q, 1e-4, 1.0 - 1e-4))
        idx = int(np.searchsorted(cdf, q_c, side="left"))
        idx = min(max(idx, 0), n_m1)
        out.append(float(v_s[idx]))
    return out


def _weighted_quantiles_batch(
    vals_mat: np.ndarray, weights: np.ndarray, qs: Sequence[float]
) -> list[float]:
    """Parallel O(N) weighted quickselect across `K` residual arrays `[K, N]`."""
    qs_arr = np.asarray(qs, dtype=np.float64)
    native = _pn.weighted_quantiles_batch_native(vals_mat, weights, qs_arr)
    if native is not None:
        return [float(x) for x in native]
    return [_weighted_quantile_1d(vals_mat[k], weights, float(qs_arr[k])) for k in range(len(qs))]


def _compact_asset_codes(
    aid: np.ndarray,
    bounds: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, int, bool]:
    """Map arbitrary int64 asset_ids to compact [0..U-1] codes and detect per-session uniqueness."""
    if len(aid) == 0:
        return np.empty(0, dtype=np.int64), 0, True
    _, codes = np.unique(aid, return_inverse=True)
    codes = np.asarray(codes, dtype=np.int64)
    n_unique = int(codes.max()) + 1
    unique_per_sess = True
    stamp = np.full(n_unique, -1, dtype=np.int32)
    for s_idx, (lo, hi) in enumerate(bounds):
        if hi <= lo + 1:
            continue
        cs = codes[lo:hi]
        if bool(np.all(cs[1:] > cs[:-1])):
            continue
        stamp[cs] = s_idx
        if int(np.count_nonzero(stamp == s_idx)) != (hi - lo):
            unique_per_sess = False
            break
    return codes, n_unique, unique_per_sess


def _newey_west_mean_var(series: np.ndarray, max_lag: int = 5) -> tuple[float, float]:
    """Newey-West HAC mean and variance of the sample mean of a session-level time series."""
    x = np.asarray(series, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    t = len(x)
    if t == 0:
        return 0.0, 1.0
    mu = float(np.mean(x))
    if t < 4:
        return mu, max(float(np.var(x)) / max(t, 1), 1e-12)
    xc = x - mu
    g0 = float(np.dot(xc, xc)) / float(t)
    l_use = min(int(max_lag), max(1, t // 4))
    lrv = g0
    for lag in range(1, l_use + 1):
        w = 1.0 - float(lag) / float(l_use + 1)
        gl = float(np.dot(xc[lag:], xc[:-lag])) / float(t)
        lrv += 2.0 * w * gl
    var_mean = max(lrv, 0.25 * g0, 1e-12) / float(t)
    return mu, var_mean


def _subset_panel_by_mask(
    arr: Mapping[str, np.ndarray],
    mask: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, list[int]]:
    """Slice a panel dict strictly to `mask`, returning `(sub_arr, row_indices, orig_sess_idx)`."""
    m_all = np.asarray(mask, dtype=bool).reshape(-1)
    n_total = len(m_all)
    orig_bounds = np.asarray(arr["bounds"], dtype=np.int64)
    idx_parts: list[np.ndarray] = []
    new_bounds: list[list[int]] = []
    orig_sess_idx: list[int] = []
    cur = 0
    for s_idx in range(len(orig_bounds)):
        lo, hi = int(orig_bounds[s_idx, 0]), int(orig_bounds[s_idx, 1])
        m_s = m_all[lo:hi]
        cnt = int(np.count_nonzero(m_s))
        if cnt > 0:
            idx_parts.append(np.flatnonzero(m_s) + lo)
            new_bounds.append([cur, cur + cnt])
            orig_sess_idx.append(s_idx)
            cur += cnt
    row_idx = np.concatenate(idx_parts) if idx_parts else np.empty(0, dtype=np.int64)
    sub: dict[str, np.ndarray] = {}
    for k, v in arr.items():
        if k == "bounds":
            sub[k] = (
                np.asarray(new_bounds, dtype=np.int64)
                if new_bounds
                else np.empty((0, 2), dtype=np.int64)
            )
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_total:
            sub[k] = v[row_idx]
        else:
            sub[k] = v
    return sub, row_idx, orig_sess_idx


def _slice_panel_by_sessions(
    arr: Mapping[str, np.ndarray],
    s_start: int,
    s_end: int,
) -> dict[str, np.ndarray]:
    """Zero-copy chronological slice of a panel dict over sessions `[s_start, s_end)`."""
    orig_bounds = np.asarray(arr["bounds"], dtype=np.int64)
    s0 = max(0, int(s_start))
    s1 = min(len(orig_bounds), int(s_end))
    n_tot = len(np.asarray(arr["y"])) if "y" in arr else len(np.asarray(arr["pred"]))
    if s1 <= s0:
        out_empty: dict[str, np.ndarray] = {"bounds": np.empty((0, 2), dtype=np.int64)}
        for k, v in arr.items():
            if k == "bounds":
                continue
            if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_tot:
                out_empty[k] = v[:0]
            else:
                out_empty[k] = v
        return out_empty
    r_lo = int(orig_bounds[s0, 0])
    r_hi = int(orig_bounds[s1 - 1, 1])
    new_bounds = orig_bounds[s0:s1].copy() - r_lo
    out: dict[str, np.ndarray] = {"bounds": new_bounds}
    for k, v in arr.items():
        if k == "bounds":
            continue
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_tot:
            out[k] = v[r_lo:r_hi]
        else:
            out[k] = v
    return out


# =============================================================================
# Cross-Sectional Precomputed Panel & Fast Grid Evaluator
# =============================================================================


class _PrecomputedCSPanel:
    """Reusable per-session statistics for fast exact Pareto grid search & WNS-Geo."""

    def __init__(
        self,
        arr: Mapping[str, np.ndarray],
        *,
        use_wns_geo: bool = False,
        wns_c_tanh: float = 3.0,
    ) -> None:
        self.pred = np.asarray(arr["pred"], dtype=np.float64)
        self.vol = np.maximum(
            np.nan_to_num(
                np.asarray(arr["vol"], dtype=np.float64), nan=0.02, posinf=0.25, neginf=1e-4
            ),
            1e-4,
        )
        self.adv = np.maximum(
            np.nan_to_num(
                np.asarray(arr["adv"], dtype=np.float64), nan=1e7, posinf=1e12, neginf=1.0
            ),
            1.0,
        )
        self.aid = np.asarray(arr["aid"], dtype=np.int64)
        self.bounds = [(int(r[0]), int(r[1])) for r in np.asarray(arr["bounds"], dtype=np.int64)]
        self.bounds_arr = (
            np.asarray(self.bounds, dtype=np.int64)
            if self.bounds
            else np.empty((0, 2), dtype=np.int64)
        )
        self.n_rows = len(self.pred)
        self.use_wns_geo = bool(use_wns_geo)
        self.wns_c_tanh = float(wns_c_tanh)
        self.aid_codes, self.n_unique, self.unique_per_sess = _compact_asset_codes(
            self.aid, self.bounds
        )
        self.pred_clean = np.nan_to_num(self.pred, nan=0.0, posinf=0.0, neginf=0.0)
        self.raw_means = np.zeros(len(self.bounds), dtype=np.float64)
        self.v_rel: list[np.ndarray] = []
        self.a_rel: list[np.ndarray] = []
        self.inv_sqrt_v_rel: list[np.ndarray] = []
        self.v_rel_flat = np.ones(self.n_rows, dtype=np.float64)
        self.a_rel_flat = np.ones(self.n_rows, dtype=np.float64)
        self.inv_sqrt_v_rel_flat = np.ones(self.n_rows, dtype=np.float64)

        for s_idx, (lo, hi) in enumerate(self.bounds):
            if hi <= lo:
                empty = np.empty(0, dtype=np.float64)
                self.v_rel.append(empty)
                self.a_rel.append(empty)
                self.inv_sqrt_v_rel.append(empty)
                continue
            self.raw_means[s_idx] = float(np.mean(self.pred_clean[lo:hi]))
            vs = self.vol[lo:hi]
            as_ = self.adv[lo:hi]
            vr = np.clip(vs / max(float(np.median(vs)), 1e-4), 0.25, 4.0)
            ar = np.clip(as_ / max(float(np.median(as_)), 1.0), 0.1, 10.0)
            inv_sv = 1.0 / np.sqrt(vr)
            self.v_rel.append(vr)
            self.a_rel.append(ar)
            self.inv_sqrt_v_rel.append(inv_sv)
            self.v_rel_flat[lo:hi] = vr
            self.a_rel_flat[lo:hi] = ar
            self.inv_sqrt_v_rel_flat[lo:hi] = inv_sv

        self._exp_arr: np.ndarray | None = None
        if "exp" in arr and arr["exp"] is not None:
            exp_arr = np.asarray(arr["exp"], dtype=np.float64)
            if exp_arr.ndim == 2 and exp_arr.shape[0] == self.n_rows:
                self._exp_arr = exp_arr
        self._by_gamma: dict[float, list[tuple[np.ndarray, np.ndarray]]] = {}
        self._by_gamma_flat: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        self._by_psi: dict[tuple[float, float], list[np.ndarray]] = {}

    def _get_gamma_flat(self, gamma_neut: float) -> tuple[np.ndarray, np.ndarray]:
        key = float(gamma_neut)
        cached = self._by_gamma_flat.get(key)
        if cached is not None:
            return cached
        if key > 0.0 and self._exp_arr is not None:
            pred_work = _neutralize_sessions_fast(
                self.pred_clean, self._exp_arr, self.bounds, ridge_lambda=1.0, gamma=key
            )
            pred_work = np.nan_to_num(pred_work, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            pred_work = self.pred_clean

        if self.use_wns_geo:
            h_geo, z_blom = _wns_geo_session_transform(
                pred_work, self.bounds, c_tanh=self.wns_c_tanh
            )
            pz_flat = h_geo
            rz_v_flat = z_blom * self.inv_sqrt_v_rel_flat
        else:
            pz_flat = np.zeros(self.n_rows, dtype=np.float64)
            rz_v_flat = np.zeros(self.n_rows, dtype=np.float64)
            for s_idx, (lo, hi) in enumerate(self.bounds):
                if hi <= lo:
                    continue
                ps = pred_work[lo:hi]
                sd_p = float(np.std(ps))
                pz_flat[lo:hi] = (ps - float(np.mean(ps))) / max(sd_p, 1e-8)
                r = _average_ranks_np(ps)
                r_z = (r - float(np.mean(r))) / max(float(np.std(r)), 1e-8)
                rz_v_flat[lo:hi] = r_z * self.inv_sqrt_v_rel[s_idx]

        self._by_gamma_flat[key] = (pz_flat, rz_v_flat)
        return pz_flat, rz_v_flat

    def _get_gamma_slices(self, gamma_neut: float) -> list[tuple[np.ndarray, np.ndarray]]:
        key = float(gamma_neut)
        cached = self._by_gamma.get(key)
        if cached is not None:
            return cached
        pz_flat, rz_v_flat = self._get_gamma_flat(key)
        slices: list[tuple[np.ndarray, np.ndarray]] = []
        for lo, hi in self.bounds:
            if hi <= lo:
                empty = np.empty(0, dtype=np.float64)
                slices.append((empty, empty))
            else:
                slices.append((pz_flat[lo:hi], rz_v_flat[lo:hi]))
        self._by_gamma[key] = slices
        return slices

    def _get_psi_factors(self, psi_adv: float, psi_vol: float) -> list[np.ndarray]:
        key = (float(psi_adv), float(psi_vol))
        cached = self._by_psi.get(key)
        if cached is not None:
            return cached
        factors: list[np.ndarray] = []
        for s_idx, (lo, hi) in enumerate(self.bounds):
            if hi <= lo:
                factors.append(np.empty(0, dtype=np.float64))
                continue
            if psi_adv == 0.0 and psi_vol == 0.0:
                factors.append(np.ones(hi - lo, dtype=np.float64))
            else:
                factors.append((self.a_rel[s_idx] ** psi_adv) * (self.v_rel[s_idx] ** (-psi_vol)))
        self._by_psi[key] = factors
        return factors

    def transform_cs(
        self,
        *,
        mix_rank: float,
        alpha0: float,
        psi_adv: float,
        psi_vol: float,
        deadband: float,
        gamma_neut: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact FP64 vectorized causal inertia + L1 deadband (0.0 ULP vs dict loop)."""
        out = np.zeros(self.n_rows, dtype=np.float64)
        gamma_slices = self._get_gamma_slices(gamma_neut)
        psi_factors = self._get_psi_factors(psi_adv, psi_vol)
        one_minus_mix = 1.0 - float(mix_rank)
        mr = float(mix_rank)
        a0 = float(alpha0)
        db = float(deadband)

        if self.unique_per_sess:
            prev_arr = np.full(self.n_unique, np.nan, dtype=np.float64)
            for s_idx, (lo, hi) in enumerate(self.bounds):
                if hi <= lo:
                    continue
                p_z, r_z_v = gamma_slices[s_idx]
                target = p_z if mr == 0.0 else (one_minus_mix * p_z + mr * r_z_v)
                speed = np.clip(a0 * psi_factors[s_idx], 0.12, 1.0)
                codes_s = self.aid_codes[lo:hi]
                pv = prev_arr[codes_s]
                has_prev = ~np.isnan(pv)
                pv_safe = np.where(has_prev, pv, 0.0)
                step = speed * (target - pv_safe)
                if db > 0.0:
                    step = np.sign(step) * np.maximum(np.abs(step) - db, 0.0)
                direct_assign = (speed >= 1.0) & (db == 0.0)
                smoothed = np.where(has_prev & ~direct_assign, pv_safe + step, target)
                prev_arr[codes_s] = smoothed
                out[lo:hi] = smoothed - float(np.mean(smoothed))
            return out, self.raw_means.copy()

        prev_score: dict[int, float] = {}
        for s_idx, (lo, hi) in enumerate(self.bounds):
            if hi <= lo:
                continue
            p_z, r_z_v = gamma_slices[s_idx]
            target = p_z if mr == 0.0 else (one_minus_mix * p_z + mr * r_z_v)
            speed = np.clip(a0 * psi_factors[s_idx], 0.12, 1.0)
            ids = self.aid[lo:hi].tolist()
            smoothed = np.empty_like(target)
            for idx_i, k_id in enumerate(ids):
                pv_f = prev_score.get(int(k_id))
                if (
                    (float(speed[idx_i]) >= 1.0 and db == 0.0)
                    or pv_f is None
                    or not math.isfinite(pv_f)
                ):
                    val = float(target[idx_i])
                else:
                    step_f = float(speed[idx_i]) * (float(target[idx_i]) - pv_f)
                    if db > 0.0:
                        step_f = float(np.sign(step_f) * max(abs(step_f) - db, 0.0))
                    val = pv_f + step_f
                smoothed[idx_i] = val
                prev_score[int(k_id)] = val
            out[lo:hi] = smoothed - float(np.mean(smoothed))
        return out, self.raw_means.copy()


class _FastParetoGridEvaluator:
    """Exact FP64 vectorized Dim2 RankIC + Dim6 Net Sharpe/MaxDD scorer for `fit()` grid search."""

    def __init__(
        self,
        *,
        y: np.ndarray,
        bounds: list[tuple[int, int]],
        volatility: np.ndarray,
        liquidity: np.ndarray,
        aid_codes: np.ndarray,
        n_unique: int,
        unique_per_sess: bool,
        market: str,
        is_crypto: np.ndarray | None = None,
        investable: np.ndarray | None = None,
        limit_locked_open: np.ndarray | None = None,
    ) -> None:
        from mars_titan.evaluation import online_aggregator as oa
        from mars_titan.evaluation.granular_evaluator import (
            MARKET_COST_PROFILES,
            get_market_cost_profile,
        )

        self._oa = oa
        self.y = np.asarray(y, dtype=np.float64)
        self.bounds = bounds
        self.bounds_arr = (
            np.asarray(bounds, dtype=np.int64) if bounds else np.empty((0, 2), dtype=np.int64)
        )
        self.n_rows = len(self.y)
        self.aid_codes = aid_codes
        self.n_unique = n_unique
        self.unique_per_sess = unique_per_sess
        self.market = str(market).strip().upper()
        prof = get_market_cost_profile(self.market)
        cr_prof = MARKET_COST_PROFILES["CRYPTO"]
        self.periods_per_year = float(prof["periods_per_year"])

        self.prepped_targets: list[tuple[int, int, np.ndarray, float]] = []
        self.prepped_by_sess: list[tuple[np.ndarray, float] | None] = []
        self._ly_flat = np.zeros(self.n_rows, dtype=np.float64)
        self._ny_arr = np.zeros(len(bounds), dtype=np.float64)
        for s_idx, (lo, hi) in enumerate(bounds):
            if hi - lo >= 10:
                ly, n_y = oa._prep_target_ranks(self.y[lo:hi])
                self.prepped_targets.append((lo, hi, ly, n_y))
                self.prepped_by_sess.append((ly, n_y))
                self._ly_flat[lo:hi] = ly
                self._ny_arr[s_idx] = float(n_y)
            else:
                self.prepped_by_sess.append(None)

        v_raw = np.nan_to_num(np.asarray(volatility, dtype=np.float64), nan=0.02)
        if self.n_rows > 0 and (float(np.min(v_raw)) < 0.0 or float(np.median(v_raw)) > 0.25):
            self.vol_all = 0.02 * np.exp(0.5 * np.clip(v_raw, -3.0, 3.0))
        else:
            self.vol_all = np.clip(v_raw, 0.003, 0.25)
        self.adv_usd = np.maximum(_normalize_adv_usd_fast(liquidity, self.n_rows), 1e4)

        self.spread_rate = float(prof["spread_bps"]) * 1e-4
        self.impact_eta = float(prof["impact_eta"])
        self.aum_usd = float(prof["aum_musd"]) * 1e6
        self.stamp_rate = (float(prof["stamp_bps"]) * 1e-4) if self.market == "CN" else 0.0
        self.lock_slip_rate = (
            (float(prof["limit_lock_slip_bps"]) * 1e-4) if self.market == "CN" else 0.0
        )
        cr_spread = float(cr_prof["spread_bps"]) * 1e-4
        cr_eta = float(cr_prof["impact_eta"])
        lock_thr = float(prof["limit_lock_thr"])

        ic_all: np.ndarray | None = None
        if is_crypto is not None:
            ic_c = np.asarray(is_crypto, dtype=bool).reshape(-1)
            if ic_c.shape[0] == self.n_rows:
                ic_all = ic_c
        inv_all: np.ndarray | None = None
        if investable is not None:
            inv_c = np.asarray(investable, dtype=bool).reshape(-1)
            if inv_c.shape[0] == self.n_rows:
                inv_all = inv_c
        self._inv_all = inv_all
        self.inv_slices: list[np.ndarray | None] = [
            inv_all[lo:hi] if inv_all is not None else None for lo, hi in bounds
        ]
        # Strictly causal CN limit-lock mask matching granular_evaluator.py:1929-1946 & 2050-2054
        # (never peeks at forward return `self.y[t]`; shared by Python & C++17 batch paths).
        base_locked_flat: np.ndarray | None = None
        if self.market == "CN":
            if limit_locked_open is not None:
                ll_c = np.asarray(limit_locked_open, dtype=bool).reshape(-1)
                if ll_c.shape[0] != self.n_rows:
                    raise ValueError(
                        f"limit_locked_open length {ll_c.shape[0]} != n_rows {self.n_rows}"
                    )
                base_locked_flat = ll_c.copy()
            else:
                base_locked_flat = np.zeros(self.n_rows, dtype=bool)
                if n_unique > 0:
                    prev_y_code = np.zeros(n_unique, dtype=np.float64)
                    prev_y_present = np.zeros(n_unique, dtype=bool)
                    for lo, hi in bounds:
                        if hi <= lo:
                            continue
                        codes_s = aid_codes[lo:hi]
                        y_s = self.y[lo:hi]
                        pv = np.where(prev_y_present[codes_s], prev_y_code[codes_s], 0.0)
                        base_locked_flat[lo:hi] = np.isfinite(pv) & (np.abs(pv) >= lock_thr)
                        prev_y_present[:] = False
                        if unique_per_sess:
                            fin_m = np.isfinite(y_s)
                            prev_y_code[codes_s[fin_m]] = y_s[fin_m]
                            prev_y_present[codes_s[fin_m]] = True
                        else:
                            for c_i, y_i in zip(codes_s.tolist(), y_s.tolist(), strict=True):
                                if math.isfinite(y_i):
                                    prev_y_code[c_i] = y_i
                                    prev_y_present[c_i] = True
                else:
                    prev_y_seg: np.ndarray | None = None
                    for lo, hi in bounds:
                        if hi <= lo:
                            continue
                        y_s = self.y[lo:hi]
                        if prev_y_seg is not None and len(prev_y_seg) == len(y_s):
                            base_locked_flat[lo:hi] = np.isfinite(prev_y_seg) & (
                                np.abs(prev_y_seg) >= lock_thr
                            )
                        prev_y_seg = y_s
        self.has_per_asset_costs = ic_all is not None
        if ic_all is not None:
            sp_all = np.where(ic_all, cr_spread, self.spread_rate)
            eta_all = np.where(ic_all, cr_eta, self.impact_eta)
            st_all = np.where(ic_all, 0.0, self.stamp_rate)
            self._sp_flat: np.ndarray | None = sp_all
            self._st_flat: np.ndarray | None = st_all
            self._eta_vol_flat = eta_all * self.vol_all
            self._locked_flat: np.ndarray | None = (
                (base_locked_flat & (~ic_all)) if base_locked_flat is not None else None
            )
            self.spread_slices: list[np.ndarray | float] = [sp_all[lo:hi] for lo, hi in bounds]
            self.stamp_slices: list[np.ndarray | float] = [st_all[lo:hi] for lo, hi in bounds]
            self.eta_vol_slices = [self._eta_vol_flat[lo:hi] for lo, hi in bounds]
            self.locked_slices = [
                self._locked_flat[lo:hi] if self._locked_flat is not None else None
                for lo, hi in bounds
            ]
        else:
            sp_all = None
            eta_all = None
            st_all = None
            self._sp_flat = None
            self._st_flat = None
            self._eta_vol_flat = self.impact_eta * self.vol_all
            self._locked_flat = base_locked_flat
            self.spread_slices = [self.spread_rate for _ in bounds]
            self.stamp_slices = [self.stamp_rate for _ in bounds]
            self.eta_vol_slices = [self._eta_vol_flat[lo:hi] for lo, hi in bounds]
            self.locked_slices = [
                self._locked_flat[lo:hi] if self._locked_flat is not None else None
                for lo, hi in bounds
            ]

        self._aum_over_adv_flat = self.aum_usd / self.adv_usd
        self.y_slices = [self.y[lo:hi] for lo, hi in bounds]
        self.codes_slices = [aid_codes[lo:hi] for lo, hi in bounds]
        self.aum_over_adv_slices = [self._aum_over_adv_flat[lo:hi] for lo, hi in bounds]

        self.exited_info: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | float, np.ndarray | float] | None
        ] = []
        ex_off = [0]
        ex_c_l: list[np.ndarray] = []
        ex_ev_l: list[np.ndarray] = []
        ex_aoa_l: list[np.ndarray] = []
        ex_sp_l: list[np.ndarray] = []
        ex_st_l: list[np.ndarray] = []

        if n_unique > 0:
            prev_active = np.zeros(n_unique, dtype=bool)
            prev_codes = np.empty(0, dtype=np.int64)
            prev_vol = np.full(n_unique, 0.02, dtype=np.float64)
            prev_adv = np.full(n_unique, 1e7, dtype=np.float64)
            prev_sp = np.full(n_unique, self.spread_rate, dtype=np.float64)
            prev_eta = np.full(n_unique, self.impact_eta, dtype=np.float64)
            prev_st = np.full(n_unique, self.stamp_rate, dtype=np.float64)
            cur_flag = np.zeros(n_unique, dtype=bool)
            for lo, hi in bounds:
                raw_codes_s = aid_codes[lo:hi]
                codes_s = raw_codes_s if unique_per_sess else np.unique(raw_codes_s)
                if len(prev_codes) > 0:
                    cur_flag[codes_s] = True
                    ex_mask = ~cur_flag[prev_codes]
                    if np.any(ex_mask):
                        ex_c = prev_codes[ex_mask].copy()
                        ex_ev = (prev_eta[ex_c] * prev_vol[ex_c]).copy()
                        ex_aoa = (self.aum_usd / prev_adv[ex_c]).copy()
                        ex_sp_arr = prev_sp[ex_c].copy()
                        ex_st_arr = prev_st[ex_c].copy()
                        self.exited_info.append(
                            (
                                ex_c,
                                ex_ev,
                                ex_aoa,
                                ex_sp_arr if self.has_per_asset_costs else self.spread_rate,
                                ex_st_arr if self.has_per_asset_costs else self.stamp_rate,
                            )
                        )
                        ex_c_l.append(ex_c)
                        ex_ev_l.append(ex_ev)
                        ex_aoa_l.append(ex_aoa)
                        ex_sp_l.append(ex_sp_arr)
                        ex_st_l.append(ex_st_arr)
                        ex_off.append(ex_off[-1] + len(ex_c))
                    else:
                        self.exited_info.append(None)
                        ex_off.append(ex_off[-1])
                    cur_flag[codes_s] = False
                    prev_active[prev_codes] = False
                else:
                    self.exited_info.append(None)
                    ex_off.append(ex_off[-1])
                prev_codes = codes_s
                if len(raw_codes_s) > 0:
                    prev_active[codes_s] = True
                    prev_vol[raw_codes_s] = self.vol_all[lo:hi]
                    prev_adv[raw_codes_s] = self.adv_usd[lo:hi]
                    if sp_all is not None and eta_all is not None and st_all is not None:
                        prev_sp[raw_codes_s] = sp_all[lo:hi]
                        prev_eta[raw_codes_s] = eta_all[lo:hi]
                        prev_st[raw_codes_s] = st_all[lo:hi]
        else:
            self.exited_info = [None] * len(bounds)
            ex_off = [0] * (len(bounds) + 1)

        self._ex_offsets = np.asarray(ex_off, dtype=np.int64)
        self._ex_codes = np.concatenate(ex_c_l) if ex_c_l else np.empty(0, dtype=np.int64)
        self._ex_eta_vol = np.concatenate(ex_ev_l) if ex_ev_l else np.empty(0, dtype=np.float64)
        self._ex_aum_over_adv = (
            np.concatenate(ex_aoa_l) if ex_aoa_l else np.empty(0, dtype=np.float64)
        )
        self._ex_spread = np.concatenate(ex_sp_l) if ex_sp_l else np.empty(0, dtype=np.float64)
        self._ex_stamp = np.concatenate(ex_st_l) if ex_st_l else np.empty(0, dtype=np.float64)

    def rank_ic_mean(self, pred: np.ndarray) -> float:
        ics: list[float] = []
        for lo, hi, ly, n_y in self.prepped_targets:
            ric = _fast_rank_ic_prepped(pred[lo:hi], ly, n_y)
            if math.isfinite(ric):
                ics.append(ric)
        return float(np.mean(ics)) if ics else 0.0

    def score_candidate(self, pred: np.ndarray) -> tuple[float, float, float, float]:
        """Return exact `(rank_ic_mean, net_sharpe_1x, net_sharpe_2x, max_drawdown_1x)`."""
        n_sess = len(self.bounds)
        if n_sess == 0:
            return 0.0, 0.0, 0.0, 0.0

        ics: list[float] = []
        g_arr = np.empty(n_sess, dtype=np.float64)
        c_arr = np.empty(n_sess, dtype=np.float64)
        prev_w = np.zeros(self.n_unique, dtype=np.float64)
        stamp_rate = self.stamp_rate
        lock_slip_rate = self.lock_slip_rate

        for s_idx, (lo, hi) in enumerate(self.bounds):
            ps = pred[lo:hi]
            prep = self.prepped_by_sess[s_idx]
            if prep is not None:
                ric = _fast_rank_ic_prepped(ps, prep[0], prep[1])
                if math.isfinite(ric):
                    ics.append(ric)
            if hi > lo:
                inv_s = self.inv_slices[s_idx]
                if inv_s is not None:
                    wt = np.zeros(hi - lo, dtype=np.float64)
                    if np.any(inv_s):
                        z_inv = ps[inv_s] - float(np.mean(ps[inv_s]))
                        s_abs = float(np.sum(np.abs(z_inv)))
                        if s_abs > 1e-12:
                            wt[inv_s] = z_inv / s_abs
                else:
                    z = ps - np.mean(ps)
                    s_abs = float(np.sum(np.abs(z)))
                    wt = (z / s_abs) if s_abs > 1e-12 else np.zeros(hi - lo, dtype=np.float64)
            else:
                wt = np.empty(0, dtype=np.float64)
            yt = self.y_slices[s_idx]
            codes_s = self.codes_slices[s_idx]

            g_arr[s_idx] = float(np.dot(wt, yt))
            if self.unique_per_sess or len(codes_s) == 0:
                u_codes = codes_s
                u_wt = wt
                u_aoa = self.aum_over_adv_slices[s_idx]
                u_sp = self.spread_slices[s_idx]
                u_st = self.stamp_slices[s_idx]
                u_ev = self.eta_vol_slices[s_idx]
                u_locked = self.locked_slices[s_idx]
            else:
                u_codes, inv_u = np.unique(codes_s, return_inverse=True)
                n_u = len(u_codes)
                u_cnt = np.maximum(np.bincount(inv_u, minlength=n_u), 1).astype(np.float64)
                u_wt = np.bincount(inv_u, weights=wt, minlength=n_u)
                u_aoa = (
                    np.bincount(inv_u, weights=self.aum_over_adv_slices[s_idx], minlength=n_u)
                    / u_cnt
                )
                sp_sl = self.spread_slices[s_idx]
                u_sp = (
                    np.bincount(inv_u, weights=sp_sl, minlength=n_u) / u_cnt
                    if isinstance(sp_sl, np.ndarray)
                    else sp_sl
                )
                st_sl = self.stamp_slices[s_idx]
                u_st = (
                    np.bincount(inv_u, weights=st_sl, minlength=n_u) / u_cnt
                    if isinstance(st_sl, np.ndarray)
                    else st_sl
                )
                u_ev = np.bincount(inv_u, weights=self.eta_vol_slices[s_idx], minlength=n_u) / u_cnt
                lk_sl = self.locked_slices[s_idx]
                u_locked = (
                    (np.bincount(inv_u, weights=lk_sl.astype(np.float64), minlength=n_u) > 0.0)
                    if lk_sl is not None
                    else None
                )

            w_prev_al = prev_w[u_codes]
            dw_act = np.abs(u_wt - w_prev_al)

            ex_rec = self.exited_info[s_idx]
            if ex_rec is not None:
                ex_c, ex_eta_vol, ex_aum_over_adv, ex_sp, ex_st = ex_rec
                ex_w = prev_w[ex_c]
                ex_dw = np.abs(ex_w)
                ex_part = np.clip(ex_dw * ex_aum_over_adv, 0.0, 1.0)
                ex_c_spread = float(np.sum(ex_dw * ex_sp))
                ex_c_stamp = (
                    float(np.sum(np.maximum(ex_w, 0.0) * ex_st)) if stamp_rate > 0.0 else 0.0
                )
                ex_c_imp = float(np.sum(ex_dw * ex_eta_vol * np.sqrt(ex_part)))
                prev_w[ex_c] = 0.0
            else:
                ex_c_spread = 0.0
                ex_c_stamp = 0.0
                ex_c_imp = 0.0

            prev_w[u_codes] = u_wt

            part = np.clip(dw_act * u_aoa, 0.0, 1.0)
            c_spread = float(np.sum(dw_act * u_sp)) + ex_c_spread
            if stamp_rate > 0.0:
                c_stamp = float(np.sum(np.maximum(w_prev_al - u_wt, 0.0) * u_st)) + ex_c_stamp
            else:
                c_stamp = 0.0
            c_lock = (
                float(np.sum(dw_act[u_locked])) * lock_slip_rate
                if (u_locked is not None and lock_slip_rate > 0.0)
                else 0.0
            )
            c_imp = float(np.sum(dw_act * u_ev * np.sqrt(part))) + ex_c_imp
            c_arr[s_idx] = c_spread + c_stamp + c_lock + c_imp

        ric_mean = float(np.mean(ics)) if ics else 0.0
        net1 = g_arr - c_arr
        net2 = g_arr - 2.0 * c_arr
        sqrt_ppy = math.sqrt(self.periods_per_year)

        def _sr(r_s: np.ndarray) -> float:
            sd = float(np.std(r_s, ddof=1)) if len(r_s) > 1 else 0.0
            return float(np.mean(r_s) / sd * sqrt_ppy) if sd > 1e-12 else 0.0

        w_c = np.r_[1.0, np.cumprod(1.0 + np.clip(net1, -0.95, 5.0))]
        peak = np.maximum.accumulate(w_c)
        dd = (peak - w_c) / np.maximum(peak, 1e-12)
        max_dd = float(dd.max()) if len(dd) else 0.0
        return ric_mean, _sr(net1), _sr(net2), max_dd

    def score_cs_fused(
        self,
        panel: _PrecomputedCSPanel,
        *,
        mix_rank: float,
        alpha0: float,
        psi_adv: float,
        psi_vol: float,
        deadband: float,
        gamma_neut: float,
    ) -> tuple[float, float, float, float]:
        """Single-pass fused CS transform + Dim2/Dim6 exact scoring."""
        n_sess = len(self.bounds)
        if n_sess == 0:
            return 0.0, 0.0, 0.0, 0.0
        gamma_slices = panel._get_gamma_slices(gamma_neut)
        psi_factors = panel._get_psi_factors(psi_adv, psi_vol)
        mr = float(mix_rank)
        one_minus_mix = 1.0 - mr
        a0 = float(alpha0)
        db = float(deadband)
        no_smooth = a0 == 1.0 and psi_adv == 0.0 and psi_vol == 0.0 and db == 0.0

        ics: list[float] = []
        g_arr = np.empty(n_sess, dtype=np.float64)
        c_arr = np.empty(n_sess, dtype=np.float64)
        prev_arr = np.full(self.n_unique, np.nan, dtype=np.float64) if not no_smooth else None
        prev_w = np.zeros(self.n_unique, dtype=np.float64)
        stamp_rate = self.stamp_rate
        lock_slip_rate = self.lock_slip_rate

        for s_idx, (lo, hi) in enumerate(self.bounds):
            codes_s = self.codes_slices[s_idx]
            yt = self.y_slices[s_idx]
            if hi > lo:
                p_z, r_z_v = gamma_slices[s_idx]
                target = p_z if mr == 0.0 else (one_minus_mix * p_z + mr * r_z_v)
                if prev_arr is None:
                    ps = target - float(np.mean(target))
                else:
                    speed = np.clip(a0 * psi_factors[s_idx], 0.12, 1.0)
                    pv = prev_arr[codes_s]
                    has_prev = ~np.isnan(pv)
                    pv_safe = np.where(has_prev, pv, 0.0)
                    step = speed * (target - pv_safe)
                    if db > 0.0:
                        step = np.sign(step) * np.maximum(np.abs(step) - db, 0.0)
                    smoothed = np.where(has_prev, pv_safe + step, target)
                    prev_arr[codes_s] = smoothed
                    ps = smoothed - float(np.mean(smoothed))
                prep = self.prepped_by_sess[s_idx]
                if prep is not None:
                    ric = _fast_rank_ic_prepped(ps, prep[0], prep[1])
                    if math.isfinite(ric):
                        ics.append(ric)
                inv_s = self.inv_slices[s_idx]
                if inv_s is not None:
                    wt = np.zeros(hi - lo, dtype=np.float64)
                    if np.any(inv_s):
                        z_inv = ps[inv_s] - float(np.mean(ps[inv_s]))
                        s_abs = float(np.sum(np.abs(z_inv)))
                        if s_abs > 1e-12:
                            wt[inv_s] = z_inv / s_abs
                else:
                    z = ps - np.mean(ps)
                    s_abs = float(np.sum(np.abs(z)))
                    wt = (z / s_abs) if s_abs > 1e-12 else np.zeros(hi - lo, dtype=np.float64)
            else:
                wt = np.empty(0, dtype=np.float64)

            g_arr[s_idx] = float(np.dot(wt, yt))
            if self.unique_per_sess or len(codes_s) == 0:
                u_codes = codes_s
                u_wt = wt
                u_aoa = self.aum_over_adv_slices[s_idx]
                u_sp = self.spread_slices[s_idx]
                u_st = self.stamp_slices[s_idx]
                u_ev = self.eta_vol_slices[s_idx]
                u_locked = self.locked_slices[s_idx]
            else:
                u_codes, inv_u = np.unique(codes_s, return_inverse=True)
                n_u = len(u_codes)
                u_cnt = np.maximum(np.bincount(inv_u, minlength=n_u), 1).astype(np.float64)
                u_wt = np.bincount(inv_u, weights=wt, minlength=n_u)
                u_aoa = (
                    np.bincount(inv_u, weights=self.aum_over_adv_slices[s_idx], minlength=n_u)
                    / u_cnt
                )
                sp_sl = self.spread_slices[s_idx]
                u_sp = (
                    np.bincount(inv_u, weights=sp_sl, minlength=n_u) / u_cnt
                    if isinstance(sp_sl, np.ndarray)
                    else sp_sl
                )
                st_sl = self.stamp_slices[s_idx]
                u_st = (
                    np.bincount(inv_u, weights=st_sl, minlength=n_u) / u_cnt
                    if isinstance(st_sl, np.ndarray)
                    else st_sl
                )
                u_ev = np.bincount(inv_u, weights=self.eta_vol_slices[s_idx], minlength=n_u) / u_cnt
                lk_sl = self.locked_slices[s_idx]
                u_locked = (
                    (np.bincount(inv_u, weights=lk_sl.astype(np.float64), minlength=n_u) > 0.0)
                    if lk_sl is not None
                    else None
                )

            w_prev_al = prev_w[u_codes]
            dw_act = np.abs(u_wt - w_prev_al)

            ex_rec = self.exited_info[s_idx]
            if ex_rec is not None:
                ex_c, ex_eta_vol, ex_aum_over_adv, ex_sp, ex_st = ex_rec
                ex_w = prev_w[ex_c]
                ex_dw = np.abs(ex_w)
                ex_part = np.clip(ex_dw * ex_aum_over_adv, 0.0, 1.0)
                ex_c_spread = float(np.sum(ex_dw * ex_sp))
                ex_c_stamp = (
                    float(np.sum(np.maximum(ex_w, 0.0) * ex_st)) if stamp_rate > 0.0 else 0.0
                )
                ex_c_imp = float(np.sum(ex_dw * ex_eta_vol * np.sqrt(ex_part)))
                prev_w[ex_c] = 0.0
            else:
                ex_c_spread = 0.0
                ex_c_stamp = 0.0
                ex_c_imp = 0.0

            prev_w[u_codes] = u_wt

            part = np.clip(dw_act * u_aoa, 0.0, 1.0)
            c_spread = float(np.sum(dw_act * u_sp)) + ex_c_spread
            if stamp_rate > 0.0:
                c_stamp = float(np.sum(np.maximum(w_prev_al - u_wt, 0.0) * u_st)) + ex_c_stamp
            else:
                c_stamp = 0.0
            c_lock = (
                float(np.sum(dw_act[u_locked])) * lock_slip_rate
                if (u_locked is not None and lock_slip_rate > 0.0)
                else 0.0
            )
            c_imp = float(np.sum(dw_act * u_ev * np.sqrt(part))) + ex_c_imp
            c_arr[s_idx] = c_spread + c_stamp + c_lock + c_imp

        ric_mean = float(np.mean(ics)) if ics else 0.0
        net1 = g_arr - c_arr
        net2 = g_arr - 2.0 * c_arr
        sqrt_ppy = math.sqrt(self.periods_per_year)

        def _sr(r_s: np.ndarray) -> float:
            sd = float(np.std(r_s, ddof=1)) if len(r_s) > 1 else 0.0
            return float(np.mean(r_s) / sd * sqrt_ppy) if sd > 1e-12 else 0.0

        w_c = np.r_[1.0, np.cumprod(1.0 + np.clip(net1, -0.95, 5.0))]
        peak = np.maximum.accumulate(w_c)
        dd = (peak - w_c) / np.maximum(peak, 1e-12)
        max_dd = float(dd.max()) if len(dd) else 0.0
        return ric_mean, _sr(net1), _sr(net2), max_dd

    def score_cs_batch(
        self,
        panel: _PrecomputedCSPanel,
        cfgs: Sequence[tuple[float, float, float, float, float, float]],
    ) -> np.ndarray:
        """Evaluate all `G` candidate configs via OpenMP C++17 batch kernel (exact fallback)."""
        cfg_arr = np.asarray(cfgs, dtype=np.float64).reshape(-1, 6)
        n_cfg = cfg_arr.shape[0]
        if n_cfg == 0 or len(self.bounds) == 0:
            return np.zeros((n_cfg, 4), dtype=np.float64)

        if self.unique_per_sess:
            raw_pz, raw_rz = panel._get_gamma_flat(0.0)
            needs_neut = bool(np.any(cfg_arr[:, 5] > 0.5))
            if needs_neut:
                neut_pz, neut_rz = panel._get_gamma_flat(1.0)
            else:
                neut_pz, neut_rz = None, None
            nat = _pn.score_pareto_grid_batch_native(
                bounds=self.bounds_arr,
                aid_codes=self.aid_codes,
                n_unique=self.n_unique,
                raw_std=raw_pz,
                rnk_std=raw_rz,
                neut_std=neut_pz,
                neut_rnk_std=neut_rz,
                v_rel=panel.v_rel_flat,
                a_rel=panel.a_rel_flat,
                y=self.y,
                ly=self._ly_flat,
                n_y=self._ny_arr,
                inv_mask=self._inv_all,
                aum_over_adv=self._aum_over_adv_flat,
                eta_vol=self._eta_vol_flat,
                spread_arr=self._sp_flat,
                stamp_arr=self._st_flat,
                locked_mask=self._locked_flat,
                spread_scalar=self.spread_rate,
                stamp_scalar=self.stamp_rate,
                lock_slip_rate=self.lock_slip_rate,
                periods_per_year=self.periods_per_year,
                ex_offsets=self._ex_offsets,
                ex_codes=self._ex_codes,
                ex_eta_vol=self._ex_eta_vol,
                ex_aum_over_adv=self._ex_aum_over_adv,
                ex_spread=self._ex_spread,
                ex_stamp=self._ex_stamp,
                cfgs=cfg_arr,
            )
            if nat is not None:
                return nat

        out = np.empty((n_cfg, 4), dtype=np.float64)
        for i, (mix_r, a0, p_adv, p_vol, db, g_n) in enumerate(cfgs):
            out[i] = self.score_cs_fused(
                panel,
                mix_rank=mix_r,
                alpha0=a0,
                psi_adv=p_adv,
                psi_vol=p_vol,
                deadband=db,
                gamma_neut=g_n,
            )
        return out


# =============================================================================
# Conformal Quantiles, PWM-GPD Tails, Huber-Isotonic q50, Platt & IVAP Helpers
# =============================================================================


def _weighted_quantile_1d(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact finite-sample weighted quantile in FP64."""
    return _weighted_quantiles_1d(values, weights, (q,))[0]


def _cdf_implied_prob_up(
    q_mat: np.ndarray,
    levels: Sequence[float] = QUANTILE_LEVELS_9,
    *,
    already_sorted: bool = False,
) -> np.ndarray:
    """Compute P(Y > 0) = 1 - F_q(0) via piecewise-linear CDF interpolation of quantiles."""
    taus = np.asarray(levels, dtype=np.float64)
    if taus.ndim != 1 or taus.shape[0] < 2:
        raise ValueError(f"levels must be 1-D with length >= 2, got shape {taus.shape}")
    if (
        not bool(np.all(np.isfinite(taus)))
        or bool(np.any((taus <= 0.0) | (taus >= 1.0)))
        or bool(np.any(taus[:-1] >= taus[1:]))
    ):
        raise ValueError("levels must be strictly increasing finite values in (0, 1)")
    native = _pn.cdf_implied_prob_up_native(q_mat, taus, already_sorted=already_sorted)
    if native is not None:
        return native
    q_in = np.asarray(q_mat, dtype=np.float64)
    if q_in.ndim != 2 or q_in.shape[1] != taus.shape[0]:
        raise ValueError(f"cdf_implied_prob_up shape mismatch: {q_in.shape} vs {taus.shape}")
    q = q_in if already_sorted else np.sort(q_in, axis=-1)
    n, k = q.shape
    f0 = np.empty(n, dtype=np.float64)
    below = q <= 0.0
    cnt = np.sum(below, axis=-1)
    interior = (cnt >= 1) & (cnt < k)
    if np.any(interior):
        idx_hi = cnt[interior]
        idx_lo = idx_hi - 1
        rows = np.nonzero(interior)[0]
        q_lo = q[rows, idx_lo]
        q_hi = q[rows, idx_hi]
        t_lo = taus[idx_lo]
        t_hi = taus[idx_hi]
        span = np.maximum(q_hi - q_lo, 1e-30)
        frac = np.clip((0.0 - q_lo) / span, 0.0, 1.0)
        f0[interior] = t_lo + frac * (t_hi - t_lo)
    left = cnt == 0
    if np.any(left):
        slope = (taus[1] - taus[0]) / np.maximum(q[left, 1] - q[left, 0], 1e-30)
        f0[left] = np.clip(taus[0] + slope * (0.0 - q[left, 0]), 1e-4, taus[0])
    right = cnt == k
    if np.any(right):
        slope = (taus[-1] - taus[-2]) / np.maximum(q[right, -1] - q[right, -2], 1e-30)
        f0[right] = np.clip(taus[-1] + slope * (0.0 - q[right, -1]), taus[-1], 1.0 - 1e-4)
    return np.clip(1.0 - f0, 1e-4, 1.0 - 1e-4)


def _fit_newton_platt_2d(
    z: np.ndarray,
    y_bin: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    l2_a: float = 1e-4,
    max_iter: int = 25,
) -> tuple[float, float]:
    """Exact 2x2 damped Newton-Raphson Platt calibration (native C++17 + pure-NumPy fallback)."""
    native = _pn.fit_newton_platt_2d_native(z, y_bin, weights=weights, l2_a=l2_a, max_iter=max_iter)
    if native is not None:
        return native
    zf = np.asarray(z, dtype=np.float64).reshape(-1)
    yb = np.asarray(y_bin, dtype=np.float64).reshape(-1)
    wf = (
        np.ones_like(zf, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).reshape(-1)
    )
    fin = np.isfinite(zf) & np.isfinite(yb) & np.isfinite(wf) & (wf > 0.0)
    if int(np.sum(fin)) < 20:
        return 0.0, 0.0
    zf = np.clip(zf[fin], -12.0, 12.0)
    yb = yb[fin]
    wf = wf[fin]
    sum_w = float(np.sum(wf))
    if sum_w <= 0.0:
        return 0.0, 0.0
    zf2 = zf * zf
    p_bar = float(np.clip(np.dot(wf, yb) / sum_w, 1e-4, 1.0 - 1e-4))
    a = 0.05
    b = float(np.log(p_bar / (1.0 - p_bar)))
    inv_w = 1.0 / sum_w
    for _ in range(max_iter):
        eta = np.clip(a * zf + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = wf * np.maximum(p * (1.0 - p), 1e-9)
        diff = wf * (p - yb)
        g_a = float(np.dot(diff, zf)) * inv_w + l2_a * a
        g_b = float(np.sum(diff)) * inv_w
        h_aa = float(np.dot(w, zf2)) * inv_w + l2_a + 1e-8
        h_ab = float(np.dot(w, zf)) * inv_w
        h_bb = float(np.sum(w)) * inv_w + 1e-8
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-18:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a -= float(np.clip(da, -2.0, 2.0))
        b -= float(np.clip(db, -2.0, 2.0))
        if abs(da) < 1e-10 and abs(db) < 1e-10:
            break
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


def _fit_std_platt(
    z_raw: np.ndarray,
    y_bin: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Standardize a 1D logit strictly on its training slice and fit damped Newton Platt."""
    zf = np.nan_to_num(
        np.asarray(z_raw, dtype=np.float64).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0
    )
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        sw = float(np.sum(w))
        if sw > 0.0:
            z_mean = float(np.dot(w, zf) / sw)
            z_std = max(math.sqrt(float(np.dot(w, (zf - z_mean) ** 2) / sw)), 1e-4)
        else:
            z_mean = float(np.mean(zf))
            z_std = max(float(np.std(zf)), 1e-4)
    else:
        z_mean = float(np.mean(zf))
        z_std = max(float(np.std(zf)), 1e-4)
    z_norm = (zf - z_mean) / z_std
    a, b = _fit_newton_platt_2d(z_norm, y_bin, weights=weights)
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


def _weighted_ece(
    prob: np.ndarray, y_bin: np.ndarray, *, weights: np.ndarray | None = None, n_bins: int = 10
) -> float:
    """Weighted 10-bin Expected Calibration Error matching session-normalized CV weights."""
    pr = np.clip(np.asarray(prob, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
    yb = np.asarray(y_bin, dtype=np.float64).reshape(-1)
    if len(pr) == 0:
        return 0.0
    w = (
        np.ones(len(pr), dtype=np.float64)
        if weights is None
        else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    )
    tot_w = float(np.sum(w))
    if tot_w <= 0.0:
        return 0.0
    bins = np.clip((pr * n_bins).astype(np.int64), 0, n_bins - 1)
    wb = np.bincount(bins, weights=w, minlength=n_bins)
    wp = np.bincount(bins, weights=w * pr, minlength=n_bins)
    wy = np.bincount(bins, weights=w * yb, minlength=n_bins)
    pos = wb > 0.0
    if not np.any(pos):
        return 0.0
    return float(np.sum(np.abs(wp[pos] - wy[pos])) / tot_w)


def _proper_prob_score(
    y_bin: np.ndarray, prob: np.ndarray, *, weights: np.ndarray | None = None
) -> float:
    """Strict proper scoring objective (LogLoss + 2 * Brier) with optional consistent weights."""
    yb = np.asarray(y_bin, dtype=np.float64).reshape(-1)
    pr = np.clip(np.asarray(prob, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
    ll_v = -(yb * np.log(pr) + (1.0 - yb) * np.log(1.0 - pr))
    br_v = (pr - yb) ** 2
    if weights is None:
        return float(np.mean(ll_v) + 2.0 * np.mean(br_v))
    w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    sw = float(np.sum(w))
    if sw <= 0.0:
        return float(np.mean(ll_v) + 2.0 * np.mean(br_v))
    return float(np.dot(w, ll_v + 2.0 * br_v) / sw)


def _ivap_composite_score(
    y_bin: np.ndarray, prob: np.ndarray, *, weights: np.ndarray | None = None
) -> float:
    """A4 CV objective: `LogLoss + 2 * Brier + max(ECE - 0.008, 0.0)` with consistent weights."""
    base = _proper_prob_score(y_bin, prob, weights=weights)
    ece = _weighted_ece(prob, y_bin, weights=weights, n_bins=10)
    return base + max(ece - 0.008, 0.0)


def _pinball_crps_fast(q_mat: np.ndarray, y: np.ndarray, *, already_sorted: bool = False) -> float:
    """Exact discrete CRPS (2 * mean pinball) in FP64 (C++17+OpenMP accelerated)."""
    nat = _pn.pinball_crps_q9_native(q_mat, y, _TAUS_9, already_sorted=already_sorted)
    if nat is not None:
        return nat
    y_arr = np.asarray(y, dtype=np.float64)
    fin = np.isfinite(y_arr)
    if not np.any(fin):
        return 0.0
    q = np.asarray(q_mat, dtype=np.float64)[fin]
    if not already_sorted:
        q = np.sort(q, axis=-1)
    diff = y_arr[fin, None] - q
    pb = np.maximum(_TAUS_9[None, :] * diff, (_TAUS_9[None, :] - 1.0) * diff)
    return float(2.0 * np.mean(pb))


def _fit_conformal_offsets_q9(
    y: np.ndarray,
    q50_anchor: np.ndarray,
    q_raw_sorted: np.ndarray | None,
    q_beta: float,
    scale: np.ndarray,
    weights: np.ndarray,
    *,
    s_med: np.ndarray | None = None,
) -> list[float]:
    """Zero-copy C++17+OpenMP weighted residual quantiles across all 9 canonical levels."""
    nat = _pn.weighted_quantiles_resid_q9_native(
        y=y,
        q50_anchor=q50_anchor,
        q_raw_sorted=q_raw_sorted,
        q_beta=q_beta,
        scale=scale,
        s_med=s_med,
        weights=weights,
        taus=_TAUS_9,
    )
    if nat is not None:
        return [float(x) for x in nat]
    im = _QIDX["q50"]
    if float(q_beta) <= 0.0 or q_raw_sorted is None:
        c_list = _weighted_quantiles_1d((y - q50_anchor) / scale, weights, QUANTILE_LEVELS_9)
    else:
        spread = q_raw_sorted - q_raw_sorted[:, im : im + 1]
        rm = ((y[:, None] - (q50_anchor[:, None] + float(q_beta) * spread)) / scale[:, None]).T
        c_list = _weighted_quantiles_batch(rm, weights, QUANTILE_LEVELS_9)
    if s_med is not None:
        # Exclude zero-investable sessions where `s_med <= 0.0` (exact match to C++!)
        sm_pos = np.isfinite(s_med) & (s_med > 0.0)
        if np.any(sm_pos):
            c_list[im] = _weighted_quantile_1d(
                (y[sm_pos] - q50_anchor[sm_pos]) / np.maximum(s_med[sm_pos], 1e-4),
                weights[sm_pos],
                0.50,
            )
        else:
            c_list[im] = 0.0
    return c_list


def _eval_conformal_crps_q9(
    y: np.ndarray,
    q50_anchor: np.ndarray,
    q_raw_sorted: np.ndarray | None,
    q_beta: float,
    scale: np.ndarray,
    c_levels: Sequence[float] | np.ndarray,
    *,
    s_med: np.ndarray | None = None,
    fixed_q50: bool = False,
) -> float:
    """Zero-copy C++17+OpenMP fused conformal CRPS evaluator (0 `[N, 9]` Python allocs)."""
    c_arr = np.asarray(c_levels, dtype=np.float64)
    nat = _pn.eval_conformal_crps_q9_native(
        y=y,
        q50_anchor=q50_anchor,
        q_raw_sorted=q_raw_sorted,
        q_beta=q_beta,
        scale=scale,
        s_med=s_med,
        c_levels=c_arr,
        taus=_TAUS_9,
        fixed_q50=fixed_q50,
    )
    if nat is not None:
        return nat
    im = _QIDX["q50"]
    if float(q_beta) > 0.0 and q_raw_sorted is not None:
        spread = q_raw_sorted - q_raw_sorted[:, im : im + 1]
        q_mat = q50_anchor[:, None] + float(q_beta) * spread + c_arr[None, :] * scale[:, None]
    else:
        q_mat = q50_anchor[:, None] + c_arr[None, :] * scale[:, None]
    if s_med is not None:
        q_mat[:, im] = q50_anchor + c_arr[im] * s_med
    q_mat = _clean_and_sort_q9(q_mat, fixed_q50=fixed_q50)
    return _pinball_crps_fast(q_mat, y, already_sorted=True)


def _conformal_cdf_prob_up_q9(
    q50_anchor: np.ndarray,
    q_raw_sorted: np.ndarray | None,
    q_beta: float,
    scale: np.ndarray,
    s_med: np.ndarray,
    c_levels: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Zero-copy C++17+OpenMP fused fixed-q50 conformal quantiles -> CDF P(Y > 0)."""
    c_arr = np.asarray(c_levels, dtype=np.float64)
    nat = _pn.conformal_cdf_prob_up_q9_native(
        q50_anchor=q50_anchor,
        q_raw_sorted=q_raw_sorted,
        q_beta=q_beta,
        scale=scale,
        s_med=s_med,
        c_levels=c_arr,
        taus=_TAUS_9,
    )
    if nat is not None:
        return nat
    im = _QIDX["q50"]
    c_w = c_arr.copy()
    c_w[im] = 0.0
    if float(q_beta) > 0.0 and q_raw_sorted is not None:
        spread = q_raw_sorted - q_raw_sorted[:, im : im + 1]
        q_mat = q50_anchor[:, None] + float(q_beta) * spread + c_w[None, :] * scale[:, None]
    else:
        q_mat = q50_anchor[:, None] + c_w[None, :] * scale[:, None]
    q_mat[:, im] = q50_anchor + c_arr[im] * s_med
    q_mat = _clean_and_sort_q9(q_mat, fixed_q50=True)
    return _cdf_implied_prob_up(q_mat, QUANTILE_LEVELS_9, already_sorted=True)


def _build_base_and_static_q9(
    q50_base: np.ndarray,
    q_raw_sorted: np.ndarray | None,
    q_beta: float,
    scale: np.ndarray,
    s_med: np.ndarray,
    c_levels: np.ndarray,
    *,
    need_static: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fused OpenMP builder for `base_q_shifted` and optional fixed-q50 `q_static`."""
    nat = _pn.build_base_and_static_q9_native(
        q50_base=q50_base,
        q_raw_sorted=q_raw_sorted,
        q_beta=q_beta,
        scale=scale,
        s_med=s_med,
        c_levels=c_levels,
        need_static=need_static,
    )
    if nat is not None:
        return nat
    im = _QIDX["q50"]
    if float(q_beta) > 0.0 and q_raw_sorted is not None:
        spread = q_raw_sorted - q_raw_sorted[:, im : im + 1]
        base_q_sh = q50_base[:, None] + float(q_beta) * spread
    else:
        base_q_sh = np.repeat(q50_base[:, None], 9, axis=1)
    base_q_sh[:, im] = q50_base + c_levels[im] * s_med
    if not need_static:
        return base_q_sh, None
    c_w = c_levels.copy()
    c_w[im] = 0.0
    q_st = _clean_and_sort_q9(base_q_sh + c_w[None, :] * scale[:, None], fixed_q50=True)
    return base_q_sh, q_st


def _venn_abers_predict_minimax(va_mod: VennAbersCalibrator, scores: np.ndarray) -> np.ndarray:
    """Fast OpenMP Inductive Venn-Abers minimax probability lookup (0.0 ULP vs NumPy)."""
    nat = _pn.venn_abers_predict_minimax_native(
        unique_x=va_mod.unique_x,
        gap_p0=va_mod.gap_p0,
        gap_p1=va_mod.gap_p1,
        tie_p0=va_mod.tie_p0,
        tie_p1=va_mod.tie_p1,
        scores=scores,
    )
    if nat is not None:
        return nat
    return np.asarray(va_mod.predict(scores)["p_minimax"], dtype=np.float64)


def _session_normalized_recency_weights(
    bounds: Sequence[tuple[int, int]],
    n_rows: int,
    half_life: float,
) -> np.ndarray:
    """A4 weights: `w_{i,s} = (1 / N_s) * 2^(-age_s / H)` normalized to mean 1."""
    w = np.ones(n_rows, dtype=np.float64)
    t_len = len(bounds)
    hl = max(float(half_life), 10.0)
    for s_idx, (lo, hi) in enumerate(bounds):
        cnt = hi - lo
        if cnt <= 0:
            continue
        age = float(max(t_len - 1 - s_idx, 0))
        w[lo:hi] = (2.0 ** (-age / hl)) / float(cnt)
    mean_w = float(np.mean(w)) if n_rows > 0 else 1.0
    if mean_w > 0.0:
        w /= mean_w
    return w


def _sanitize_vol_f64(vol: np.ndarray) -> np.ndarray:
    """Unified volatility sanitization (`NaN -> 0.02`, `+inf -> 0.25`, floor `1e-4`)."""
    return np.maximum(
        np.nan_to_num(np.asarray(vol, dtype=np.float64), nan=0.02, posinf=0.25, neginf=1e-4),
        1e-4,
    )


def _fit_huber_slope_session_series(
    u: np.ndarray,
    y: np.ndarray,
    vol: np.ndarray,
    bounds: Sequence[tuple[int, int]],
    *,
    investable: np.ndarray | None = None,
    max_irls_iter: int = 50,
) -> tuple[float, float, float, float]:
    """A3: Converged weighted Huber IRLS investable slope + Newey-West HAC EB reliability.

    Excludes ineligible sessions (`< 5` investable/finite assets) from BOTH `sigma_bar`
    and session slope estimates. When NO session is eligible, returns constant `sigma_bar = 0.02`
    (never falls back to ineligible rows). Iterates IRLS to `1e-9` relative fixed-point accuracy.
    Returns `(tilde_beta_eb, tilde_beta_raw, var_hac, sigma_bar)`.
    """
    slopes: list[float] = []
    vol_safe = _sanitize_vol_f64(vol)
    inv_bool = np.asarray(investable, dtype=bool).reshape(-1) if investable is not None else None

    # First collect eligible session slices so `sigma_bar` excludes ineligible (<5 investable) ones!
    elig_slices: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    elig_vols: list[np.ndarray] = []
    for lo, hi in bounds:
        if hi - lo < 5:
            continue
        us = u[lo:hi]
        ys = y[lo:hi]
        vs = vol_safe[lo:hi]
        if inv_bool is not None:
            inv_s = inv_bool[lo:hi]
            if int(np.count_nonzero(inv_s)) < 5:
                continue
            us = us[inv_s]
            ys = ys[inv_s]
            vs = vs[inv_s]
        fin = np.isfinite(us) & np.isfinite(ys) & np.isfinite(vs)
        if int(np.count_nonzero(fin)) < 5:
            continue
        us_f, ys_f, vs_f = us[fin], ys[fin], vs[fin]
        elig_slices.append((us_f, ys_f, vs_f))
        elig_vols.append(vs_f)

    if elig_vols:
        sigma_bar = max(float(np.median(np.concatenate(elig_vols))), 1e-4)
    else:
        # When NO session meets eligibility (`>= 5` investable finite rows), return constant default
        # `0.02` — NEVER fall back to ineligible `< 5`-row sessions!
        sigma_bar = 0.02

    for us, ys, vs in elig_slices:
        uc = us - float(np.mean(us))
        yc = ys - float(np.mean(ys))
        yn = yc / vs
        med_yn = float(np.median(yn))
        mad_yn = float(np.median(np.abs(yn - med_yn)))
        delta_h = max(2.5 * 1.4826 * mad_yn, 1.5)
        inv_v_w = 1.0 / np.maximum(vs / sigma_bar, 0.25)

        b_cur = float(np.sum(inv_v_w * uc * yn) / (np.sum(inv_v_w * uc * uc) + 1e-8))
        for _ in range(max_irls_iter):
            res = yn - b_cur * uc
            abs_r = np.abs(res)
            w_h = np.where(abs_r <= delta_h, 1.0, delta_h / np.maximum(abs_r, 1e-12))
            w_tot = w_h * inv_v_w
            b_next = float(np.sum(w_tot * uc * yn) / (np.sum(w_tot * uc * uc) + 1e-8))
            if abs(b_next - b_cur) <= 1e-9 * max(1.0, abs(b_cur)):
                b_cur = b_next
                break
            b_cur = b_next
        if math.isfinite(b_cur):
            slopes.append(b_cur)

    if not slopes:
        return 0.005, 0.0, 1.0, sigma_bar

    mu_b, var_hac = _newey_west_mean_var(np.asarray(slopes, dtype=np.float64), max_lag=5)
    # Explicit scalar Empirical-Bayes reliability weight `mu^2 / (mu^2 + var_hac)` in [0, 1)
    # with tiny positive floor `0.005` on beta to preserve strict cross-sectional rank order.
    if mu_b <= 0.0:
        return 0.005, mu_b, var_hac, sigma_bar
    eb_rel = (mu_b * mu_b) / (mu_b * mu_b + var_hac)
    tilde_eb = max(mu_b * eb_rel, 0.005)
    return float(tilde_eb), float(mu_b), float(var_hac), float(sigma_bar)


def _fit_pwm_gpd_one_tail(
    x_signed: np.ndarray, w_all: np.ndarray, u_thr: float, target_alphas: list[float]
) -> list[float] | None:
    """Scale-invariant single-tail recency-weighted Hosking-Wallis PWM-GPD estimator."""
    fin = np.isfinite(x_signed) & np.isfinite(w_all) & (w_all > 0.0)
    if int(np.count_nonzero(fin)) < 200:
        return None
    xf = x_signed[fin]
    wf = w_all[fin]
    sw_tot = float(np.sum(wf))
    if sw_tot <= 0.0:
        return None
    exc_m = xf > u_thr
    if int(np.count_nonzero(exc_m)) < 30:
        return None
    z = xf[exc_m] - u_thr
    wz = wf[exc_m]
    sw_exc = float(np.sum(wz))
    p_u = float(sw_exc / sw_tot)
    if not (p_u > 0.0 and math.isfinite(p_u)):
        return None
    order = np.argsort(z, kind="mergesort")
    zs = z[order]
    p = wz[order] / sw_exc
    cdf = np.cumsum(p) - 0.5 * p
    a0 = float(np.dot(p, zs))
    a1 = float(np.dot(p * (1.0 - cdf), zs))
    denom = a0 - 2.0 * a1
    if a0 <= 0.0 or a1 <= 0.0 or denom <= 1e-12 * a0:
        return None
    xi_raw = 2.0 - a0 / denom
    xi = float(np.clip(xi_raw, -0.15, 0.45))
    scale_floor = max(1e-30, 1e-12 * a0)
    if abs(xi - xi_raw) > 1e-12:
        sigma = max(a0 * (1.0 - xi), scale_floor)
    else:
        sigma = max(2.0 * a0 * a1 / denom, scale_floor)

    qs_out: list[float] = []
    for alpha in target_alphas:
        a_c = max(float(alpha), 1e-12)
        ratio = p_u / a_c
        if ratio <= 1.0:
            qs_out.append(float(u_thr))
        elif abs(xi) < 1e-12:
            qs_out.append(float(u_thr + sigma * math.log(ratio)))
        else:
            qs_out.append(float(u_thr + (sigma / xi) * math.expm1(xi * math.log(ratio))))
    return qs_out


def _blend_pwm_gpd_tails(
    c_emp: Sequence[float],
    gpd_tails: Mapping[int, float],
    k_gpd: float,
    *,
    enforce_wing_order: bool = False,
) -> list[float]:
    """Blend empirical offsets `c_emp` with precomputed PWM-GPD tail quantiles (`O(1)`).

    Only enforces cross-level offset ordering when `enforce_wing_order=True` (single-coordinate
    `q_beta == 0` residuals). When `q_beta > 0`, per-level conformal offsets live in different
    coordinates and may legitimately be negative over wide raw spreads; final monotone projection
    is enforced on delivered quantiles via `project_monotone_fixed_q50`.
    """
    out = [float(x) for x in c_emp]
    if k_gpd <= 0.0 or len(out) != 9 or not gpd_tails:
        return out
    w_blend = float(k_gpd) / (float(k_gpd) + 20.0)
    for k_idx, q_val in gpd_tails.items():
        out[k_idx] = (1.0 - w_blend) * out[k_idx] + w_blend * float(q_val)
    if enforce_wing_order:
        im = _QIDX["q50"]
        c_arr = np.asarray(out, dtype=np.float64)
        c50 = c_arr[im]
        c_arr[:im] = np.sort(np.minimum(c_arr[:im], c50))
        c_arr[im + 1 :] = np.sort(np.maximum(c_arr[im + 1 :], c50))
        return [float(x) for x in c_arr]
    return out


def _estimate_pwm_gpd_tails_from_raw(
    y: np.ndarray,
    q50_anchor: np.ndarray,
    q_raw_sorted: np.ndarray | None,
    q_beta: float,
    scale: np.ndarray,
    weights: np.ndarray,
    c_emp: Sequence[float],
) -> dict[int, float]:
    """Fit PWM-GPD tail targets ONCE directly from raw arrays (0 `[9, N]` alloc!)."""
    if len(c_emp) != 9:
        return {}
    w_in = np.asarray(weights, dtype=np.float64).reshape(-1)
    i01, i05, i10 = _QIDX["q01"], _QIDX["q05"], _QIDX["q10"]
    i90, i95, i99 = _QIDX["q90"], _QIDX["q95"], _QIDX["q99"]
    im = _QIDX["q50"]
    tails: dict[int, float] = {}
    if float(q_beta) <= 0.0 or q_raw_sorted is None:
        r_1d = (y - q50_anchor) / scale
        q_hi = _fit_pwm_gpd_one_tail(
            r_1d, w_in, float(c_emp[i90]), [1.0 - _TAUS_9[i95], 1.0 - _TAUS_9[i99]]
        )
        if q_hi is not None:
            tails[i95] = q_hi[0]
            tails[i99] = q_hi[1]
        q_lo = _fit_pwm_gpd_one_tail(-r_1d, w_in, -float(c_emp[i10]), [_TAUS_9[i05], _TAUS_9[i01]])
        if q_lo is not None:
            tails[i05] = -q_lo[0]
            tails[i01] = -q_lo[1]
        return tails

    qr4 = q_raw_sorted[:, im]
    qb = float(q_beta)
    for k_idx in (i95, i99):
        rk = (y - (q50_anchor + qb * (q_raw_sorted[:, k_idx] - qr4))) / scale
        u_k = _weighted_quantile_1d(rk, w_in, 0.90)
        qk = _fit_pwm_gpd_one_tail(rk, w_in, u_k, [1.0 - _TAUS_9[k_idx]])
        if qk is not None:
            tails[k_idx] = qk[0]
    for k_idx in (i05, i01):
        rk_neg = ((q50_anchor + qb * (q_raw_sorted[:, k_idx] - qr4)) - y) / scale
        u_k = _weighted_quantile_1d(rk_neg, w_in, 0.90)
        qk = _fit_pwm_gpd_one_tail(rk_neg, w_in, u_k, [_TAUS_9[k_idx]])
        if qk is not None:
            tails[k_idx] = -qk[0]
    return tails


def _fit_weighted_pwm_gpd_tails(
    resid_by_level: np.ndarray,
    weights: np.ndarray,
    c_emp: Sequence[float],
    *,
    k_gpd: float = 0.0,
) -> list[float]:
    """A3 HT-GPD-CP: Single-coordinate recency-weighted Hosking-Wallis PWM-GPD tail conformal."""
    out = [float(x) for x in c_emp]
    if k_gpd <= 0.0 or len(out) != 9:
        return out
    w_in = np.asarray(weights, dtype=np.float64).reshape(-1)
    r_in = np.asarray(resid_by_level, dtype=np.float64)
    i01, i05, i10 = _QIDX["q01"], _QIDX["q05"], _QIDX["q10"]
    i90, i95, i99 = _QIDX["q90"], _QIDX["q95"], _QIDX["q99"]
    tails: dict[int, float] = {}

    if r_in.ndim == 1:
        q_hi = _fit_pwm_gpd_one_tail(r_in, w_in, out[i90], [1.0 - _TAUS_9[i95], 1.0 - _TAUS_9[i99]])
        if q_hi is not None:
            tails[i95] = q_hi[0]
            tails[i99] = q_hi[1]
        q_lo = _fit_pwm_gpd_one_tail(-r_in, w_in, -out[i10], [_TAUS_9[i05], _TAUS_9[i01]])
        if q_lo is not None:
            tails[i05] = -q_lo[0]
            tails[i01] = -q_lo[1]
    elif r_in.ndim == 2 and r_in.shape[0] == 9:
        for k_idx in (i95, i99):
            rk = r_in[k_idx]
            u_k = _weighted_quantile_1d(rk, w_in, 0.90)
            qk = _fit_pwm_gpd_one_tail(rk, w_in, u_k, [1.0 - _TAUS_9[k_idx]])
            if qk is not None:
                tails[k_idx] = qk[0]
        for k_idx in (i05, i01):
            rk_neg = -r_in[k_idx]
            u_k = _weighted_quantile_1d(rk_neg, w_in, 0.90)
            qk = _fit_pwm_gpd_one_tail(rk_neg, w_in, u_k, [_TAUS_9[k_idx]])
            if qk is not None:
                tails[k_idx] = -qk[0]
    return _blend_pwm_gpd_tails(out, tails, k_gpd, enforce_wing_order=(r_in.ndim == 1))


def _pava_isotonic_l1_1d(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact weighted L1 (median) Pool-Adjacent-Violators Algorithm for monotone medians."""
    n = len(y)
    if n <= 1:
        return y.astype(np.float64).copy()
    # Each block stores (list_of_vals, list_of_weights, count) and computes weighted median!
    blocks: list[tuple[list[float], list[float], int, float]] = []
    for vi, wi in zip(
        y.astype(np.float64).tolist(), np.maximum(w.astype(np.float64), 1e-12).tolist(), strict=True
    ):
        blocks.append(([vi], [wi], 1, vi))
        while len(blocks) >= 2 and blocks[-2][3] > blocks[-1][3]:
            v1, w1, c1, _ = blocks[-2]
            v2, w2, c2, _ = blocks[-1]
            vm = v1 + v2
            wm = w1 + w2
            med = _weighted_quantile_1d(np.asarray(vm), np.asarray(wm), 0.50)
            blocks[-2] = (vm, wm, c1 + c2, med)
            blocks.pop()
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for _, _, cnt, med in blocks:
        out[pos : pos + cnt] = med
        pos += cnt
    return out


def _fit_monotone_21bin_q50_anchor(
    u: np.ndarray,
    y_dm: np.ndarray,
    beta_cs: float,
    weights: np.ndarray,
    *,
    n_bins: int = 21,
) -> tuple[np.ndarray, np.ndarray]:
    """A3: Strictly monotone 21-bin L1-PAVA median curve `f_iso(u)` on `cal`."""
    uf = np.asarray(u, dtype=np.float64).reshape(-1)
    yf = np.asarray(y_dm, dtype=np.float64).reshape(-1)
    wf = np.asarray(weights, dtype=np.float64).reshape(-1)
    fin = np.isfinite(uf) & np.isfinite(yf) & np.isfinite(wf) & (wf > 0.0)
    if int(np.count_nonzero(fin)) < n_bins * 20:
        kx = np.array([-3.0, 0.0, 3.0], dtype=np.float64)
        return kx, kx * beta_cs

    uf = uf[fin]
    yf = yf[fin]
    wf = wf[fin]
    edges = np.unique(np.quantile(uf, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 4:
        kx = np.array([-3.0, 0.0, 3.0], dtype=np.float64)
        return kx, kx * beta_cs

    k_actual = len(edges) - 1
    kx = np.empty(k_actual, dtype=np.float64)
    ky = np.empty(k_actual, dtype=np.float64)
    kw = np.empty(k_actual, dtype=np.float64)
    for b in range(k_actual):
        lo_e, hi_e = edges[b], edges[b + 1]
        m_b = (uf >= lo_e) & (uf <= hi_e if b == k_actual - 1 else uf < hi_e)
        cnt = int(np.count_nonzero(m_b))
        if cnt < 5:
            xm = 0.5 * (lo_e + hi_e)
            kx[b] = xm
            ky[b] = beta_cs * xm
            kw[b] = 1.0
        else:
            ub = uf[m_b]
            yb = yf[m_b]
            wb = wf[m_b]
            xm = float(np.median(ub))
            ym = _weighted_quantile_1d(yb, wb, 0.5)
            shr = float(cnt) / (float(cnt) + 200.0)
            kx[b] = xm
            ky[b] = shr * ym + (1.0 - shr) * (beta_cs * xm)
            kw[b] = float(np.sum(wb))

    ky_iso = _pava_isotonic_l1_1d(ky, kw)
    ky_iso = ky_iso - float(np.average(ky_iso, weights=np.maximum(kw, 1e-12)))
    min_slope = max(1e-4 * beta_cs, 1e-7)
    for b in range(1, k_actual):
        dx = max(kx[b] - kx[b - 1], 1e-6)
        if ky_iso[b] <= ky_iso[b - 1] + min_slope * dx:
            ky_iso[b] = ky_iso[b - 1] + min_slope * dx
    ky_iso = ky_iso - float(np.average(ky_iso, weights=np.maximum(kw, 1e-12)))
    return kx, ky_iso


def _eval_monotone_q50_anchor(
    u: np.ndarray,
    knots_x: np.ndarray | None,
    knots_y: np.ndarray | None,
    beta_cs: float,
) -> np.ndarray:
    """Evaluate strictly monotone piecewise-linear Huber-Isotonic q50 anchor."""
    uf = np.asarray(u, dtype=np.float64)
    if knots_x is None or knots_y is None or len(knots_x) < 2:
        return uf * beta_cs
    kx = np.asarray(knots_x, dtype=np.float64)
    ky = np.asarray(knots_y, dtype=np.float64)
    y_interp = np.interp(uf, kx, ky)
    slope_lo = max((ky[1] - ky[0]) / max(kx[1] - kx[0], 1e-6), max(1e-4 * beta_cs, 1e-7))
    slope_hi = max((ky[-1] - ky[-2]) / max(kx[-1] - kx[-2], 1e-6), max(1e-4 * beta_cs, 1e-7))
    below = uf < kx[0]
    if np.any(below):
        y_interp[below] = ky[0] + slope_lo * (uf[below] - kx[0])
    above = uf > kx[-1]
    if np.any(above):
        y_interp[above] = ky[-1] + slope_hi * (uf[above] - kx[-1])
    return y_interp


def _conviction_tilt_scale(
    u: np.ndarray,
    bounds: Sequence[tuple[int, int]],
    eta: float,
    *,
    investable: np.ndarray | None = None,
) -> np.ndarray:
    """A3: Within-session Chebyshev conviction-tilted scale strictly over `investable` rows."""
    n = len(u)
    if float(eta) <= 0.0 or n == 0:
        return np.ones(n, dtype=np.float64)
    phi = np.ones(n, dtype=np.float64)
    e_val = float(np.clip(eta, 0.0, 1.25))
    inv_bool = np.asarray(investable, dtype=bool).reshape(-1) if investable is not None else None
    for lo, hi in bounds:
        if hi <= lo + 1:
            continue
        us = u[lo:hi]
        if inv_bool is not None:
            inv_s = inv_bool[lo:hi]
            # Strictly investable-only SD: excluded rows NEVER perturb investable multipliers!
            if int(np.count_nonzero(inv_s)) < 2:
                continue
            sd = max(float(np.std(us[inv_s])), 1e-6)
        else:
            sd = max(float(np.std(us)), 1e-6)
        r_w = np.clip(np.abs(us) / sd, 0.0, 3.0)
        phi[lo:hi] = np.clip(
            np.sqrt(np.maximum(1.0 + e_val * (r_w * r_w - 1.0) / 8.0, 0.25)), 0.75, 1.50
        )
    return phi


def _session_median_vector(
    scale: np.ndarray,
    bounds: Sequence[tuple[int, int]],
    *,
    investable: np.ndarray | None = None,
) -> np.ndarray:
    """Within-session investable median of `scale` broadcast per row (zero-initialized)."""
    out = np.zeros(len(scale), dtype=np.float64)
    inv_bool = np.asarray(investable, dtype=bool).reshape(-1) if investable is not None else None
    for lo, hi in bounds:
        if hi <= lo:
            continue
        seg = scale[lo:hi]
        if inv_bool is not None:
            inv_s = inv_bool[lo:hi]
            if bool(np.any(inv_s)):
                out[lo:hi] = float(np.median(seg[inv_s]))
            # When investable mask is supplied and ZERO rows are investable,
            # leave out[lo:hi] == 0.0 (NEVER fall back to excluded rows!).
            continue
        out[lo:hi] = float(np.median(seg))
    return out


def _run_online_pid_conformal(
    *,
    bounds: Sequence[tuple[int, int]],
    bounds_arr: np.ndarray,
    base_q_shifted: np.ndarray,
    scale: np.ndarray,
    y: np.ndarray | None,
    c_wings: np.ndarray,
    shift_mult: np.ndarray | None,
    pid_kp: float,
    pid_ki: float,
    use_pid: bool,
    freeze_median_pid: bool,
    use_var_target: bool,
    var_target_r2: float,
) -> np.ndarray:
    """Unified C++17+OpenMP & exact pure-NumPy online PID + complete-wing variance targeting."""
    q_nat = _pn.online_pid_conformal_native(
        bounds=bounds_arr,
        base_q=base_q_shifted,
        scale=scale,
        y=y,
        c_levels=c_wings,
        taus=_TAUS_9,
        shift_mult=shift_mult,
        pid_kp=pid_kp,
        pid_ki=pid_ki,
        use_pid=use_pid,
        freeze_median_pid=freeze_median_pid,
        use_var_target=use_var_target,
        var_target_r2=var_target_r2,
        var_ema_lam=0.08,
        var_m_lo=0.65,
        var_m_hi=2.25,
    )
    if q_nat is not None:
        return q_nat

    n_rows = base_q_shifted.shape[0]
    im = _QIDX["q50"]
    q_out = np.zeros((n_rows, 9), dtype=np.float64)
    delta_pid = np.zeros(9, dtype=np.float64)
    int_err = np.zeros(9, dtype=np.float64)
    m2_ema = 1.0
    m_cur = 1.0
    target_r2 = max(float(var_target_r2), 1e-4)

    for s_idx, (lo, hi) in enumerate(bounds):
        if hi <= lo:
            continue
        c_plus_d = c_wings + delta_pid
        if freeze_median_pid:
            c_plus_d[im] = 0.0
        m_eff = m_cur if use_var_target else 1.0
        bq_s = base_q_shifted[lo:hi, :]
        sc_s = scale[lo:hi]
        q50_s = bq_s[:, im : im + 1] + (0.0 if freeze_median_pid else c_plus_d[im] * sc_s[:, None])
        if m_eff == 1.0:
            # Direct arithmetic avoids `(bq - q50) + q50` cancellation when m_eff == 1.0!
            q_blk = bq_s + c_plus_d[None, :] * sc_s[:, None]
            q_blk[:, im : im + 1] = q50_s
        else:
            wings = (bq_s - bq_s[:, im : im + 1]) + c_plus_d[None, :] * sc_s[:, None]
            q_blk = q50_s + m_eff * wings
            q_blk[:, im : im + 1] = q50_s
        q_blk = (
            _project_monotone_fixed_q50_np(q_blk) if freeze_median_pid else np.sort(q_blk, axis=-1)
        )
        q_out[lo:hi, :] = q_blk

        if use_pid and y is not None:
            ys = y[lo:hi]
            fin = np.isfinite(ys)
            n_fin = int(np.count_nonzero(fin))
            if n_fin >= 5:
                gain = (
                    float(np.clip(shift_mult[s_idx], 0.5, 4.0)) if shift_mult is not None else 1.0
                )
                cov_err = (
                    np.sum(ys[fin, None] <= q_blk[fin], axis=0, dtype=np.float64) / float(n_fin)
                ) - _TAUS_9
                int_err = 0.92 * int_err + cov_err
                delta_pid = np.clip(
                    delta_pid
                    - (pid_kp * gain) * cov_err
                    - (pid_ki * gain) * np.tanh(0.8 * int_err),
                    -2.5,
                    2.5,
                )
                if freeze_median_pid:
                    delta_pid[im] = 0.0
                    int_err[im] = 0.0
                if use_var_target:
                    z2 = np.minimum(
                        ((ys[fin] - q_blk[fin, im]) / np.maximum(sc_s[fin], 1e-5)) ** 2, 25.0
                    )
                    ratio = float(np.clip(float(np.mean(z2)) / target_r2, 0.65 * 0.65, 2.25 * 2.25))
                    m2_ema = 0.92 * m2_ema + 0.08 * ratio
                    m_cur = float(np.clip(math.sqrt(max(m2_ema, 1e-6)), 0.65, 2.25))
    return q_out


# =============================================================================
# A5: Sequential Online Conformal Test Supermartingale (`E-Shift`, Exact Ville)
# =============================================================================


@dataclass
class _EShiftState:
    """Deterministic zero-RNG conformal test wealth dominated by Vovk's p-value supermartingale.

    Uses frozen `cal` standardization `(d_mean, d_std, m_mean, m_std)` ONLY to map each
    evaluation session `s` (scored via frozen stateless `cal` quantiles on investable rows!)
    into a finite scalar nonconformity score `r_s`. Defines the deterministic conservative
    conformal p-value:
        `p_s^cons = (1 + |{k < s : r_k >= r_s}|) / s`
    Because `p_s^cons >= p_s(U_s) = (|{k < s : r_k > r_s}| + U_s*(1 + |{k < s : r_k == r_s}|)) / s`
    pointwise for EVERY `U_s in [0, 1]`, and the Vovk-Wang calibrator mixture
    `f(u) = min(mean_{b in {0.25,0.50,0.75}} b * u^(b-1), e_max)` is nonnegative, monotonically
    non-increasing, and satisfies `integral_0^1 f(u) du <= 1`, the Shiryaev-Roberts wealth
    recursion (`R_s = (R_{s-1} + pi_s) * f(p_s^cons)`, `C_s = C_{s-1} - pi_s`, `M_s = R_s + C_s`,
    `pi_s = 6 / (pi^2 * s^2)`) satisfies `0 <= M_s^det <= M_s(U)` **pointwise** for every
    realization of ideal i.i.d. `U_s ~ Uniform(0, 1)`. Since `M_s(U)` is a nonnegative test
    supermartingale with respect to the p-value filtration `G_s = sigma(p_1(U_1), ..., p_s(U_s))`
    (since capped `f(u)` has `integral_0^1 f(u) du <= 1`, not claiming a raw-observation-filtration
    supermartingale), pointwise domination guarantees unconditionally with ZERO RNG and ZERO seed:
        `M_1^det <= 1.0`, `E_0[M_s^det] <= 1.0`, and `P_0(sup_{s >= 1} M_s^det >= 1/alpha) <= alpha`
    for EVERY exchangeable distribution (continuous, discrete `Bern(p)`, or point-mass!).
    """

    ref_sorted: np.ndarray
    d_mean: float
    d_std: float
    m_mean: float
    m_std: float
    eps_dkw: float
    beta_p: float = 1.25
    e_max: float = 8.0

    def compute_causal_shift_mult_and_process(
        self,
        bounds: Sequence[tuple[int, int]],
        y: np.ndarray | None,
        q_static: np.ndarray,
        scale: np.ndarray,
        *,
        investable: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return strictly matured `(shift_mult[s], wealth_M[s])` with zero-RNG Ville control."""
        n_sess = len(bounds)
        mult = np.ones(n_sess, dtype=np.float64)
        wealth = np.ones(n_sess, dtype=np.float64)
        if y is None or n_sess == 0:
            return mult, wealth

        inv_bool = (
            np.asarray(investable, dtype=bool).reshape(-1) if investable is not None else None
        )
        i10, i50, i90 = _QIDX["q10"], _QIDX["q50"], _QIDX["q90"]
        b_grid = (0.25, 0.50, 0.75)
        r_wealth = 0.0
        c_reserve = 1.0
        m_cur = 1.0
        obs_scores: list[float] = []
        n_obs = 0
        inv_pi2_6 = 6.0 / (math.pi * math.pi)

        for s_idx, (lo, hi) in enumerate(bounds):
            # Strictly matured wealth M_{s-1} BEFORE observing session s_idx!
            wealth[s_idx] = m_cur
            s_prev = math.tanh(max(0.0, math.log(max(m_cur, 1e-12))) / 4.0)
            mult[s_idx] = 1.0 + self.beta_p * s_prev

            if hi <= lo + 4:
                continue
            ys = y[lo:hi]
            qs = q_static[lo:hi]
            sc = scale[lo:hi]
            fin = (
                np.isfinite(ys)
                & np.isfinite(sc)
                & np.isfinite(qs[:, i10])
                & np.isfinite(qs[:, i50])
                & np.isfinite(qs[:, i90])
            )
            if inv_bool is not None:
                fin = fin & inv_bool[lo:hi]
            if int(np.count_nonzero(fin)) < 5:
                continue
            ys_f = ys[fin]
            qs_f = qs[fin]
            sc_f = np.maximum(sc[fin], 1e-5)

            z2 = np.minimum(((ys_f - qs_f[:, i50]) / sc_f) ** 2, 25.0)
            d_s = float(np.mean(z2))
            cov80 = float(np.mean((ys_f >= qs_f[:, i10]) & (ys_f <= qs_f[:, i90])))
            m_s = abs(cov80 - 0.80)
            r_s = 0.5 * ((d_s - self.d_mean) / self.d_std) + 0.5 * (
                (m_s - self.m_mean) / self.m_std
            )
            # Never admit a non-finite session score into rank counts or wealth updates!
            if not (math.isfinite(d_s) and math.isfinite(m_s) and math.isfinite(r_s)):
                continue

            # Deterministic conservative conformal p-value (`p_s^cons >= p_s(U_s)` pointwise!):
            n_ge = sum(1 for rk in obs_scores if rk >= r_s)
            n_obs += 1
            p_s = min(max(float(1 + n_ge) / float(n_obs), 1e-12), 1.0)
            obs_scores.append(r_s)

            # Nonnegative, monotonically non-increasing Vovk-Wang calibrator (`integral <= 1.0`):
            e_s = sum(b * (p_s ** (b - 1.0)) for b in b_grid) / float(len(b_grid))
            e_s = min(max(e_s, 0.0), self.e_max)

            # Exact Shiryaev-Roberts weighted-start wealth (`0 <= M_s^det <= M_s(U)` everywhere):
            pi_s = min(inv_pi2_6 / float(n_obs * n_obs), c_reserve)
            c_reserve = max(c_reserve - pi_s, 0.0)
            r_wealth = (r_wealth + pi_s) * e_s
            m_cur = r_wealth + c_reserve

        return mult, wealth

    def compute_causal_shift_mult(
        self,
        bounds: Sequence[tuple[int, int]],
        y: np.ndarray | None,
        q_static: np.ndarray,
        scale: np.ndarray,
        *,
        investable: np.ndarray | None = None,
    ) -> np.ndarray:
        mult, _ = self.compute_causal_shift_mult_and_process(
            bounds, y, q_static, scale, investable=investable
        )
        return mult


def _fit_eshift_reference(
    bounds: Sequence[tuple[int, int]],
    y: np.ndarray,
    q_static: np.ndarray,
    scale: np.ndarray,
    *,
    investable: np.ndarray | None = None,
    beta_p: float = 1.25,
) -> _EShiftState:
    """Freeze `cal` session dispersion & 80%-interval (`q10..q90`) scores on investable rows."""
    inv_bool = np.asarray(investable, dtype=bool).reshape(-1) if investable is not None else None
    i10, i50, i90 = _QIDX["q10"], _QIDX["q50"], _QIDX["q90"]
    d_list: list[float] = []
    m_list: list[float] = []
    for lo, hi in bounds:
        if hi <= lo + 4:
            continue
        ys = y[lo:hi]
        qs = q_static[lo:hi]
        sc = scale[lo:hi]
        fin = (
            np.isfinite(ys)
            & np.isfinite(sc)
            & np.isfinite(qs[:, i10])
            & np.isfinite(qs[:, i50])
            & np.isfinite(qs[:, i90])
        )
        if inv_bool is not None:
            fin = fin & inv_bool[lo:hi]
        if int(np.count_nonzero(fin)) < 5:
            continue
        ys_f = ys[fin]
        qs_f = qs[fin]
        sc_f = np.maximum(sc[fin], 1e-5)
        d_val = float(np.mean(np.minimum(((ys_f - qs_f[:, i50]) / sc_f) ** 2, 25.0)))
        cov80 = float(np.mean((ys_f >= qs_f[:, i10]) & (ys_f <= qs_f[:, i90])))
        m_val = abs(cov80 - 0.80)
        if math.isfinite(d_val) and math.isfinite(m_val):
            d_list.append(d_val)
            m_list.append(m_val)

    m_cnt = len(d_list)
    if m_cnt < 5:
        return _EShiftState(
            ref_sorted=np.empty(0, dtype=np.float64),
            d_mean=1.0,
            d_std=1.0,
            m_mean=0.05,
            m_std=0.05,
            eps_dkw=0.5,
            beta_p=beta_p,
        )
    d_arr = np.asarray(d_list, dtype=np.float64)
    m_arr = np.asarray(m_list, dtype=np.float64)
    d_mean = float(np.mean(d_arr))
    d_std = max(float(np.std(d_arr)), 1e-4)
    m_mean = float(np.mean(m_arr))
    m_std = max(float(np.std(m_arr)), 1e-4)
    r_cal = 0.5 * ((d_arr - d_mean) / d_std) + 0.5 * ((m_arr - m_mean) / m_std)
    eps_dkw = math.sqrt(math.log(2.0 / 0.05) / (2.0 * float(m_cnt)))
    return _EShiftState(
        ref_sorted=np.sort(r_cal),
        d_mean=d_mean,
        d_std=d_std,
        m_mean=m_mean,
        m_std=m_std,
        eps_dkw=eps_dkw,
        beta_p=beta_p,
    )


def _pool_eb_betas(
    u_eq: np.ndarray,
    y_eq: np.ndarray,
    vol_eq: np.ndarray,
    bnds_eq: Sequence[tuple[int, int]],
    inv_eq: np.ndarray | None,
    u_cr: np.ndarray,
    y_cr: np.ndarray,
    vol_cr: np.ndarray,
    bnds_cr: Sequence[tuple[int, int]],
    inv_cr: np.ndarray | None,
    beta_ratio_cap: float,
) -> tuple[float, float]:
    """Shared A2 Empirical-Bayes pooled slopes `(beta_eq, beta_cr)` for gate, prefix CV & deploy."""
    tb_e, raw_e, vh_e, sig_e = _fit_huber_slope_session_series(
        u_eq, y_eq, vol_eq, bnds_eq, investable=inv_eq
    )
    tb_c, raw_c, vh_c, sig_c = _fit_huber_slope_session_series(
        u_cr, y_cr, vol_cr, bnds_cr, investable=inv_cr
    )
    ive = 1.0 / max(vh_e, 1e-10)
    ivc = 1.0 / max(vh_c, 1e-10)
    tbp = (ive * max(raw_e, 0.0) + ivc * max(raw_c, 0.0)) / (ive + ivc)
    t2 = max(0.5 * ((tb_e - tbp) ** 2 + (tb_c - tbp) ** 2) - 0.5 * (vh_e + vh_c), 1e-6)
    we = t2 / (t2 + vh_e)
    wc = t2 / (t2 + vh_c)
    b_e = float(
        np.clip(
            max(we * tb_e + (1.0 - we) * tbp, 0.005) * sig_e,
            1e-4,
            max(0.025, 0.15 * sig_e / 0.02),
        )
    )
    b_c_raw = float(
        np.clip(
            max(wc * tb_c + (1.0 - wc) * tbp, 0.005) * sig_c,
            1e-4,
            max(0.025, 0.15 * sig_c / 0.02),
        )
    )
    b_c = float(max(min(b_c_raw, beta_ratio_cap * b_e), 1e-6))
    return b_e, b_c


# =============================================================================
# Per-Stratum Fitted Parameters & Aligner Parameters Dataclasses
# =============================================================================


@dataclass
class _StratumParams:
    """Self-contained frozen `cal` parameters for one stratum (unified, equities, or crypto)."""

    name: str
    use_wns_geo: bool
    mix_rank: float
    alpha0: float
    psi_adv: float
    psi_vol: float
    deadband: float
    gamma_neut: float
    beta_cs: float
    tilde_beta_cal: float
    sigma_bar_cal: float
    sigma_alpha_cal: float
    prior_kappa_den: float
    drift_a0: float
    drift_b0: float
    drift_theta_ret1: float
    drift_theta_breadth: float
    drift_mode: str
    gamma_scale: float
    q_beta: float
    use_iqr_hybrid: bool
    eta_conv: float
    k_gpd: float
    use_iso_q50: bool
    iso_knots_x: tuple[float, ...]
    iso_knots_y: tuple[float, ...]
    c_levels: tuple[float, ...]
    use_var_target: bool
    var_target_r2: float
    pid_kp: float
    pid_ki: float
    platt_a: float
    platt_b: float
    platt_z_mean: float
    platt_z_std: float
    prob_mode: str
    prob_native_weight: float
    platt_snr_a: float
    platt_snr_b: float
    platt_snr_z_mean: float
    platt_snr_z_std: float
    platt_nat_a: float
    platt_nat_b: float
    platt_nat_z_mean: float
    platt_nat_z_std: float
    prob_ivap_weight: float = 0.0
    prob_ivap_w_reg: float = 1.0
    cal_selection_score: float = 0.0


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
    use_wns_geo: bool = False
    is_stratified: bool = False
    dr_gp_active: bool = False
    crypto_beta_ratio_cap: float = 0.0
    eta_conv: float = 0.0
    k_gpd: float = 0.0
    use_iso_q50: bool = False
    use_var_target: bool = False
    prob_ivap_weight: float = 0.0
    prob_ivap_w_reg: float = 1.0
    eshift_enabled: bool = True
    quantile_levels: tuple[float, ...] = QUANTILE_LEVELS_9
    crypto_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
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
            "use_wns_geo": bool(self.use_wns_geo),
            "is_stratified": bool(self.is_stratified),
            "dr_gp_active": bool(self.dr_gp_active),
            "crypto_beta_ratio_cap": round(self.crypto_beta_ratio_cap, 4),
            "eta_conv": round(self.eta_conv, 4),
            "k_gpd": round(self.k_gpd, 2),
            "use_iso_q50": bool(self.use_iso_q50),
            "use_var_target": bool(self.use_var_target),
            "prob_ivap_weight": round(self.prob_ivap_weight, 4),
            "prob_ivap_w_reg": round(self.prob_ivap_w_reg, 2),
            "eshift_enabled": bool(self.eshift_enabled),
            "quantile_levels": list(self.quantile_levels),
        }
        if self.crypto_summary:
            d["crypto_summary"] = self.crypto_summary
        return d


# =============================================================================
# Main Stage-3 Aligner (A1-A5 + A7 Bare-Metal C++17/OpenMP)
# =============================================================================


class ParetoConformalPostTrainingAligner:
    """Strict `cal`-only V14 Beyond-SOTA Pareto Conformal Aligner across all 6 dimensions."""

    _UNIFIED_GRID: tuple[tuple[float, float, float, float, float, float], ...] = tuple(
        (mix_r, a0, p_adv, p_vol, db, g_n)
        for g_n in (0.0, 1.0)
        for mix_r in (0.0, 0.35, 0.65)
        for a0 in (1.0, 0.65, 0.40)
        for (p_adv, p_vol) in ((0.0, 0.0), (0.15, 0.15))
        for db in (0.0, 0.08)
    )

    _CRYPTO_GRID_24: tuple[tuple[float, float, float, float, float, float], ...] = tuple(
        (mix_r, a0, p_adv, p_vol, db, 0.0)
        for mix_r in (0.0, 0.50)
        for a0 in (1.0, 0.65, 0.35)
        for (p_adv, p_vol) in ((0.0, 0.0), (0.15, 0.15))
        for db in (0.0, 0.08)
    )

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
        use_wns_geo: bool | None = None,
        wns_kurtosis_threshold: float = 15.0,
        enable_mondrian_stratification: bool = True,
        crypto_beta_ratio_cap: float = 1.0,
        enable_ivap: bool = True,
        enable_eshift: bool = True,
        enable_online_kappa: bool = True,
        require_quantile_levels: bool = False,
        purge_sessions: int = 1,
    ) -> None:
        if (
            isinstance(purge_sessions, bool)
            or not isinstance(purge_sessions, int)
            or purge_sessions < 1
        ):
            raise ValueError(f"purge_sessions must be an integer >= 1, got {purge_sessions!r}")
        self.market = str(market).upper()
        self.gross_floor = float(gross_floor)
        self.half_life_sessions = float(half_life_sessions)
        self.enable_online_pid = bool(enable_online_pid)
        self.pid_kp = float(pid_kp)
        self.pid_ki = float(pid_ki)
        self.pareto_ic_tol = float(pareto_ic_tol)
        # None -> kurtosis-adaptive per stratum (`kurt > 15.0`); True/False -> explicit override
        self.use_wns_geo = use_wns_geo
        self.wns_kurtosis_threshold = float(wns_kurtosis_threshold)
        self.enable_mondrian_stratification = bool(enable_mondrian_stratification)
        self.crypto_beta_ratio_cap = float(max(crypto_beta_ratio_cap, 0.25))
        self.enable_ivap = bool(enable_ivap)
        self.enable_eshift = bool(enable_eshift)
        self.enable_online_kappa = bool(enable_online_kappa)
        self.require_quantile_levels = bool(require_quantile_levels)
        self.purge_sessions = int(purge_sessions)
        self.params_: ParetoAlignerParams | None = None
        self._strata: dict[str, _StratumParams] = {}
        self._ivap_models: dict[str, VennAbersCalibrator] = {}
        self._eshift_states: dict[str, _EShiftState] = {}

    @staticmethod
    def _build_purged_cv_folds(
        t_cal: int, *, purge_sessions: int = 1
    ) -> list[tuple[int, int, int]]:
        """Build chronological CV folds `(tr_end_s, va_lo_s, va_hi_s)` with `>= purge_sessions`."""
        if (
            isinstance(purge_sessions, bool)
            or not isinstance(purge_sessions, int)
            or purge_sessions < 1
        ):
            raise ValueError(f"purge_sessions must be an integer >= 1, got {purge_sessions!r}")
        purge_gap = max(1, int(purge_sessions))
        folds: list[tuple[int, int, int]] = []
        if t_cal >= 30:
            t1 = t_cal // 2
            t2 = (2 * t_cal) // 3
            t3 = (5 * t_cal) // 6
            for s_lo, s_hi in ((t1, t2), (t2, t3), (t3, t_cal)):
                tr_end_s = max(0, s_lo - purge_gap)
                if s_hi > s_lo and tr_end_s >= 5:
                    folds.append((tr_end_s, s_lo, s_hi))
        elif t_cal >= 8:
            t1 = t_cal // 2
            tr_end_s = max(0, t1 - purge_gap)
            if t_cal > t1 and tr_end_s >= 1:
                folds.append((tr_end_s, t1, t_cal))
        return folds

    @staticmethod
    def _resolve_purged_split_half(
        t_len: int, *, purge_sessions: int = 1, min_total: int = 20
    ) -> tuple[int, int]:
        """Return `(tr_end_s, va_start_s)` with `va_start_s - tr_end_s >= purge_sessions`."""
        if (
            isinstance(purge_sessions, bool)
            or not isinstance(purge_sessions, int)
            or purge_sessions < 1
        ):
            raise ValueError(f"purge_sessions must be an integer >= 1, got {purge_sessions!r}")
        if t_len < min_total:
            return 0, t_len
        tr_end_s = t_len // 2
        va_start_s = tr_end_s + max(1, int(purge_sessions))
        if tr_end_s <= 0 or va_start_s >= t_len:
            return 0, t_len
        return tr_end_s, va_start_s

    def _resolve_wns_geo(self, arr: Mapping[str, np.ndarray]) -> bool:
        """Select WNS-Geo strictly on `cal`: explicit flag or heavy-tail kurtosis > threshold."""
        if self.use_wns_geo is not None:
            return bool(self.use_wns_geo)
        pred_arr = np.asarray(arr["pred"], dtype=np.float64)
        bnds = _extract_validated_bounds(arr, len(pred_arr))
        kurt = _estimate_session_signal_kurtosis(pred_arr, bnds)
        return kurt > self.wns_kurtosis_threshold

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
        use_wns_geo: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Causal factor-neutral + optional WNS-Geo + GP inertia + L1 deadband."""
        panel = _PrecomputedCSPanel(arr, use_wns_geo=use_wns_geo)
        return panel.transform_cs(
            mix_rank=mix_rank,
            alpha0=alpha0,
            psi_adv=psi_adv,
            psi_vol=psi_vol,
            deadband=deadband,
            gamma_neut=gamma_neut,
        )

    @staticmethod
    def _build_causal_market_features(
        arr: Mapping[str, np.ndarray],
        raw_means: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build strictly lagged (t-1) market features + realized session mean y_bar_t."""
        bounds = [(int(r[0]), int(r[1])) for r in np.asarray(arr["bounds"], dtype=np.int64)]
        t_len = len(bounds)
        y_bar = np.zeros(t_len, dtype=np.float64)
        breadth = np.full(t_len, 0.5, dtype=np.float64)
        if "y" in arr and arr["y"] is not None:
            y = np.asarray(arr["y"], dtype=np.float64)
            for s_idx, (lo, hi) in enumerate(bounds):
                if hi <= lo:
                    continue
                ys = y[lo:hi]
                fin = np.isfinite(ys)
                if np.any(fin):
                    y_bar[s_idx] = float(np.mean(ys[fin]))
                    breadth[s_idx] = float(np.mean(ys[fin] > 0.0))

        x_mkt = np.zeros((t_len, 4), dtype=np.float64)
        x_mkt[:, 0] = 1.0
        x_mkt[:, 1] = raw_means
        ema_ret = 0.0
        ema_br = 0.5
        for s_idx in range(t_len):
            x_mkt[s_idx, 2] = ema_ret
            x_mkt[s_idx, 3] = ema_br - 0.5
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
        q_sorted: np.ndarray | None = None,
    ) -> np.ndarray:
        """Hybrid dispersion scale (reuses pre-sorted `q_sorted` to avoid redundant sorting)."""
        vol = np.maximum(
            np.nan_to_num(
                np.asarray(arr["vol"], dtype=np.float64), nan=0.02, posinf=0.25, neginf=1e-4
            ),
            1e-4,
        )
        g_pos = max(float(gamma_scale), 1e-4)
        if float(q_beta) <= 0.0 or use_iqr_hybrid is False:
            return np.clip(g_pos * vol, 1e-3, 0.25)
        if q_sorted is None and ("q" not in arr or arr["q"] is None):
            return np.clip(g_pos * vol, 1e-3, 0.25)
        q_raw = q_sorted if q_sorted is not None else _clean_and_sort_q9(np.asarray(arr["q"]))
        if q_raw.ndim == 2 and q_raw.shape[1] >= 9:
            # Resolve 80%-interval width (q90 - q10) strictly by canonical level!
            iqr_eff = np.maximum(
                float(q_beta) * (q_raw[:, _QIDX["q90"]] - q_raw[:, _QIDX["q10"]]), 1e-4
            )
            use_hyb = (
                bool(use_iqr_hybrid)
                if use_iqr_hybrid is not None
                else bool(float(np.median(iqr_eff)) > 5e-4)
            )
            if use_hyb:
                return np.clip(np.sqrt(iqr_eff * np.maximum(g_pos * vol, 1e-4)), 1e-3, 0.25)
        return np.clip(g_pos * vol, 1e-3, 0.25)

    def _detect_mixed_crypto_strata(self, cal_arr: Mapping[str, np.ndarray]) -> bool:
        """A2: True iff Equities & Crypto each have >= 30 investable assets in >= 20 sessions."""
        if not self.enable_mondrian_stratification:
            return False
        if "is_crypto" not in cal_arr or cal_arr["is_crypto"] is None:
            return False
        ic = np.asarray(cal_arr["is_crypto"], dtype=bool).reshape(-1)
        n_rows = len(np.asarray(cal_arr["y"]))
        if ic.shape[0] != n_rows or not (bool(np.any(ic)) and bool(np.any(~ic))):
            return False
        inv = (
            np.asarray(cal_arr["investable"], dtype=bool).reshape(-1)
            if ("investable" in cal_arr and cal_arr["investable"] is not None)
            else np.ones(n_rows, dtype=bool)
        )
        if inv.shape[0] != n_rows:
            inv = np.ones(n_rows, dtype=bool)
        bnds = np.asarray(cal_arr["bounds"], dtype=np.int64)
        eq_sess = 0
        cr_sess = 0
        for s_idx in range(len(bnds)):
            lo, hi = int(bnds[s_idx, 0]), int(bnds[s_idx, 1])
            if int(np.count_nonzero((~ic[lo:hi]) & inv[lo:hi])) >= 30:
                eq_sess += 1
            if int(np.count_nonzero(ic[lo:hi] & inv[lo:hi])) >= 30:
                cr_sess += 1
        return eq_sess >= 20 and cr_sess >= 20

    def _search_gp_grid(
        self,
        cal_arr: Mapping[str, np.ndarray],
        *,
        eval_mkt: str,
        cand_grid: Sequence[tuple[float, float, float, float, float, float]],
        use_wns_geo: bool,
        prior_cfg: tuple[float, float, float, float, float, float] | None = None,
        eb_prior_weight: float = 0.0,
    ) -> tuple[
        tuple[float, float, float, float, float, float],
        float,
        _PrecomputedCSPanel,
        np.ndarray,
        np.ndarray,
    ]:
        """Run C++17 batch GP grid search on a panel with optional Empirical-Bayes prior."""
        cal_y = np.asarray(cal_arr["y"], dtype=np.float64)
        cal_vol = np.asarray(cal_arr["vol"], dtype=np.float64)
        cal_adv = np.asarray(cal_arr["adv"], dtype=np.float64)
        cal_bounds = _extract_validated_bounds(cal_arr, len(cal_y))
        cal_ic = (
            np.asarray(cal_arr["is_crypto"], dtype=bool)
            if ("is_crypto" in cal_arr and cal_arr["is_crypto"] is not None)
            else None
        )
        cal_inv = (
            np.asarray(cal_arr["investable"], dtype=bool)
            if ("investable" in cal_arr and cal_arr["investable"] is not None)
            else None
        )
        panel = _PrecomputedCSPanel(cal_arr, use_wns_geo=use_wns_geo)
        fast_eval = (
            _FastParetoGridEvaluator(
                y=cal_y,
                bounds=cal_bounds,
                volatility=cal_vol,
                liquidity=cal_adv,
                aid_codes=panel.aid_codes,
                n_unique=panel.n_unique,
                unique_per_sess=panel.unique_per_sess,
                market=eval_mkt,
                is_crypto=cal_ic,
                investable=cal_inv,
            )
            if panel.unique_per_sess
            else None
        )

        if fast_eval is not None:
            raw_cal_ic = fast_eval.rank_ic_mean(np.asarray(cal_arr["pred"], dtype=np.float64))
            metrics = fast_eval.score_cs_batch(panel, cand_grid)
        else:
            from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions

            cal_exp = np.asarray(cal_arr["exp"], dtype=np.float64)
            cal_aid = np.asarray(cal_arr["aid"], dtype=np.int64)
            raw_rep = evaluate_granular_six_dimensions(
                y=cal_y,
                pred=np.asarray(cal_arr["pred"], dtype=np.float64),
                bounds=cal_bounds,
                volatility=cal_vol,
                liquidity=cal_adv,
                exposures=cal_exp,
                asset_ids=cal_aid,
                is_crypto=cal_ic,
                investable=cal_inv,
                market=eval_mkt,  # type: ignore[arg-type]
                n_trials=1,
            )
            raw_cal_ic = float(raw_rep["dim2_ranking"]["rank_ic_mean"])
            metrics = np.empty((len(cand_grid), 4), dtype=np.float64)
            for idx_c, (mix_r, a0, p_adv, p_vol, db, g_n) in enumerate(cand_grid):
                u_c, _ = panel.transform_cs(
                    mix_rank=mix_r,
                    alpha0=a0,
                    psi_adv=p_adv,
                    psi_vol=p_vol,
                    deadband=db,
                    gamma_neut=g_n,
                )
                rep = evaluate_granular_six_dimensions(
                    y=cal_y,
                    pred=u_c,
                    bounds=cal_bounds,
                    volatility=cal_vol,
                    liquidity=cal_adv,
                    exposures=cal_exp,
                    asset_ids=cal_aid,
                    is_crypto=cal_ic,
                    investable=cal_inv,
                    market=eval_mkt,  # type: ignore[arg-type]
                    n_trials=1,
                )
                metrics[idx_c] = (
                    float(rep["dim2_ranking"]["rank_ic_mean"]),
                    float(rep["dim6_economics"]["net_sharpe_1x"]),
                    float(rep["dim6_economics"]["net_sharpe_2x"]),
                    float(rep["dim6_economics"]["max_drawdown_1x"]),
                )

        ic_floor = raw_cal_ic * (1.0 - self.pareto_ic_tol)
        best_score = -1e12
        best_cfg = cand_grid[0]
        for idx_c, cfg_t in enumerate(cand_grid):
            c_ic, c_sr1, c_sr2, c_dd = (
                float(metrics[idx_c, 0]),
                float(metrics[idx_c, 1]),
                float(metrics[idx_c, 2]),
                float(metrics[idx_c, 3]),
            )
            ic_pen = 60.0 * (ic_floor - c_ic) if (raw_cal_ic > 0.0 and c_ic < ic_floor) else 0.0
            eb_pen = 0.0
            if prior_cfg is not None and eb_prior_weight > 0.0:
                d_mix = cfg_t[0] - prior_cfg[0]
                d_a0 = cfg_t[1] - prior_cfg[1]
                d_pa = cfg_t[2] - prior_cfg[2]
                d_pv = cfg_t[3] - prior_cfg[3]
                d_db = (cfg_t[4] - prior_cfg[4]) * 5.0
                eb_pen = eb_prior_weight * (
                    d_mix * d_mix + d_a0 * d_a0 + d_pa * d_pa + d_pv * d_pv + d_db * d_db
                )
            sc = 0.60 * c_sr1 + 0.40 * c_sr2 + 25.0 * c_ic - 4.0 * c_dd - ic_pen - eb_pen
            if sc > best_score:
                best_score = sc
                best_cfg = cfg_t

        best_u, best_raw_means = panel.transform_cs(
            mix_rank=best_cfg[0],
            alpha0=best_cfg[1],
            psi_adv=best_cfg[2],
            psi_vol=best_cfg[3],
            deadband=best_cfg[4],
            gamma_neut=best_cfg[5],
        )
        return best_cfg, float(best_score), panel, best_u, best_raw_means

    @staticmethod
    def _fit_drift_ridge_causal(
        x_mkt: np.ndarray,
        y_bar: np.ndarray,
        sigma_alpha: float,
    ) -> tuple[float, float, float, float, str]:
        """Fit strongly Ridge-shrunk causal session market drift strictly on its training slice."""
        t_len = len(y_bar)
        drift_mode = "pareto_const"
        a0_d = float(np.mean(y_bar)) if t_len > 0 else 0.0
        lo_cap = -0.30 * sigma_alpha
        hi_cap = 0.55 * sigma_alpha
        a0_d = float(np.clip(0.55 * a0_d, lo_cap, hi_cap))
        b0_d = 0.0
        th_r1 = 0.0
        th_br = 0.0

        if t_len >= 40:
            split_k = t_len // 2
            x_tr, y_tr = x_mkt[:split_k], y_bar[:split_k]
            x_va, y_va = x_mkt[split_k:], y_bar[split_k:]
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
                    mu_f = np.mean(x_mkt[:, 1:], axis=0)
                    sd_f = np.maximum(np.std(x_mkt[:, 1:], axis=0), 1e-6)
                    x_f_s = np.column_stack([np.ones(t_len), (x_mkt[:, 1:] - mu_f) / sd_f])
                    w_f = np.linalg.solve(x_f_s.T @ x_f_s + pen * 1.5, x_f_s.T @ y_bar)
                    slopes = w_f[1:] / sd_f
                    intercept = float(w_f[0] - np.dot(slopes, mu_f))
                    a0_d = float(np.clip(intercept, lo_cap, hi_cap))
                    b0_d = float(np.clip(slopes[0], -0.25, 0.25))
                    th_r1 = float(np.clip(slopes[1], -0.25, 0.25))
                    th_br = float(np.clip(slopes[2], -0.02, 0.02))
                    drift_mode = "ridge_dynamic_causal"
        return a0_d, b0_d, th_r1, th_br, drift_mode

    def _fit_stratum(
        self,
        cal_arr: Mapping[str, np.ndarray],
        *,
        name: str,
        use_wns_geo: bool,
        best_cfg: tuple[float, float, float, float, float, float],
        best_score: float,
        best_u: np.ndarray,
        best_raw_means: np.ndarray,
        beta_override: float | None = None,
        prefix_beta_fn: Callable[[int], float] | None = None,
        prefix_signal_fn: Callable[[int], tuple[np.ndarray, np.ndarray, float | None]]
        | None = None,
        eb_c_prior: np.ndarray | None = None,
        eb_c_weight: float = 0.0,
    ) -> tuple[_StratumParams, VennAbersCalibrator | None, _EShiftState, dict[str, np.ndarray]]:
        """Fit A3 (WC-DSCRC + HT-GPD-CP), A4 (IVAP + Platt) & A5 (E-Shift) on one `cal` stratum."""
        cal_y = np.asarray(cal_arr["y"], dtype=np.float64)
        cal_vol = _sanitize_vol_f64(cal_arr["vol"])
        cal_bounds = [(int(r[0]), int(r[1])) for r in np.asarray(cal_arr["bounds"], dtype=np.int64)]
        cal_bounds_arr = (
            np.asarray(cal_bounds, dtype=np.int64)
            if cal_bounds
            else np.empty((0, 2), dtype=np.int64)
        )
        cal_inv = (
            np.asarray(cal_arr["investable"], dtype=bool)
            if ("investable" in cal_arr and cal_arr["investable"] is not None)
            else None
        )
        n_rows = len(cal_y)
        t_cal = len(cal_bounds)
        mix_b, a0_b, pa_b, pv_b, db_b, gn_b = best_cfg
        im = _QIDX["q50"]

        # 3. A3: Converged weighted Huber IRLS investable slope + HAC EB reliability
        tilde_eb, _, _, sigma_bar = _fit_huber_slope_session_series(
            best_u, cal_y, cal_vol, cal_bounds, investable=cal_inv
        )
        beta_cap_hi = max(0.025, 0.15 * (sigma_bar / 0.02))
        if beta_override is not None:
            # Match shared `_pool_eb_betas` `1e-6` floor so gate & deployment agree identically!
            beta_cs = float(np.clip(beta_override, 1e-6, beta_cap_hi))
        else:
            beta_cs = float(np.clip(tilde_eb * sigma_bar, 1e-4, beta_cap_hi))
        alpha_cal = best_u * beta_cs
        sigma_alpha = max(float(np.std(alpha_cal)), 1e-4)

        sess_dens: list[float] = []
        for lo, hi in cal_bounds:
            if hi <= lo + 4:
                continue
            a_s = alpha_cal[lo:hi]
            if cal_inv is not None:
                if int(np.count_nonzero(cal_inv[lo:hi])) < 5:
                    continue
                a_s = a_s[cal_inv[lo:hi]]
            d_s = float(np.dot(a_s, a_s))
            if d_s > 1e-12:
                sess_dens.append(d_s)
        prior_kappa_den = float(np.median(sess_dens)) if sess_dens else 1e-4

        # 4. Strongly Ridge-shrunk causal session market drift mu_{g,t}
        x_mkt, y_bar = self._build_causal_market_features(cal_arr, best_raw_means)
        a0_d, b0_d, th_r1, th_br, drift_mode = self._fit_drift_ridge_causal(
            x_mkt, y_bar, sigma_alpha
        )
        mu_cal_sess = np.clip(
            a0_d + b0_d * x_mkt[:, 1] + th_r1 * x_mkt[:, 2] + th_br * x_mkt[:, 3],
            -0.55 * sigma_alpha,
            0.75 * sigma_alpha,
        )
        mu_cal_row = np.zeros(n_rows, dtype=np.float64)
        for s_idx, (lo, hi) in enumerate(cal_bounds):
            if hi > lo:
                mu_cal_row[lo:hi] = mu_cal_sess[s_idx]
        y_hat_cal = alpha_cal + mu_cal_row

        # 5. A3: Pre-sort `q_raw_cal` ONCE via C++17 (eliminates 15.7s of redundant NumPy sorts!)
        row_w = np.ones(n_rows, dtype=np.float64)
        for s_idx, (lo, hi) in enumerate(cal_bounds):
            if hi > lo:
                age = float(max(t_cal - 1 - s_idx, 0))
                row_w[lo:hi] = 2.0 ** (-age / max(self.half_life_sessions, 10.0))

        def _fit_prefix_linear_anchor(
            end_sess: int,
        ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
            """Fit strictly causal prefix (`[:end_sess]`) signal + Huber slope + Ridge drift.

            NEVER injects full-calibration `best_u` or `beta_override` when `prefix_signal_fn`
            is supplied — resolves GP config, causal signal, and EB slope strictly on `[:end_sess]`!
            """
            end_row = cal_bounds[end_sess - 1][1]
            b_tr = cal_bounds[:end_sess]
            inv_tr = cal_inv[:end_row] if cal_inv is not None else None
            if prefix_signal_fn is not None:
                u_p, rm_p, beta_eb_p = prefix_signal_fn(end_sess)
                xm_p, yb_p = self._build_causal_market_features(cal_arr, rm_p)
            else:
                u_p = best_u
                xm_p, yb_p = x_mkt, y_bar
                beta_eb_p = prefix_beta_fn(end_sess) if prefix_beta_fn is not None else None
            tb_p, _, _, sb_p = _fit_huber_slope_session_series(
                u_p[:end_row],
                cal_y[:end_row],
                cal_vol[:end_row],
                b_tr,
                investable=inv_tr,
            )
            beta_cap_p = max(0.025, 0.15 * (sb_p / 0.02))
            if beta_eb_p is not None:
                beta_p = float(np.clip(beta_eb_p, 1e-6, beta_cap_p))
            else:
                beta_p = float(np.clip(tb_p * sb_p, 1e-4, beta_cap_p))
            sig_a_p = max(float(np.std(u_p[:end_row] * beta_p)), 1e-4)
            a0_p, b0_p, r1_p, br_p, _ = self._fit_drift_ridge_causal(
                xm_p[:end_sess], yb_p[:end_sess], sig_a_p
            )
            mu_p_sess = np.clip(
                a0_p + b0_p * xm_p[:, 1] + r1_p * xm_p[:, 2] + br_p * xm_p[:, 3],
                -0.55 * sig_a_p,
                0.75 * sig_a_p,
            )
            mu_p_row = np.zeros(n_rows, dtype=np.float64)
            for s_i, (lo_i, hi_i) in enumerate(cal_bounds):
                if hi_i > lo_i:
                    mu_p_row[lo_i:hi_i] = mu_p_sess[s_i]
            return u_p, beta_p, mu_p_row, u_p * beta_p + mu_p_row

        # Shared prefix-only split-half anchor (`[:split_h]` vs `[va_split_h:]` separated by
        # `self.purge_sessions`): ZERO suffix contamination across all inner-cal split-half gates!
        split_h, va_split_h = self._resolve_purged_split_half(
            t_cal, purge_sessions=self.purge_sessions, min_total=20
        )
        cut_half = cal_bounds[split_h][0] if split_h > 0 else 0
        cut_va_half = cal_bounds[va_split_h][0] if (split_h > 0 and va_split_h < t_cal) else n_rows
        has_split_half = split_h > 0 and va_split_h < t_cal and 0 < cut_half < cut_va_half < n_rows
        u_h = best_u
        beta_h = beta_cs
        mu_h_row = mu_cal_row
        y_hat_h = y_hat_cal
        if has_split_half:
            u_h, beta_h, mu_h_row, y_hat_h = _fit_prefix_linear_anchor(split_h)

        # Monotone 21-bin L1-PAVA q50 anchor (strictly purged prefix-clean inner-cal MAE gate)
        use_iso_q50 = False
        iso_kx: tuple[float, ...] = ()
        iso_ky: tuple[float, ...] = ()
        if has_split_half and n_rows >= 400:
            kx_tr, ky_tr = _fit_monotone_21bin_q50_anchor(
                u_h[:cut_half],
                cal_y[:cut_half] - mu_h_row[:cut_half],
                beta_h,
                row_w[:cut_half],
            )
            q50_iso_va = (
                _eval_monotone_q50_anchor(u_h[cut_va_half:], kx_tr, ky_tr, beta_h)
                + mu_h_row[cut_va_half:]
            )
            fin_va_m = np.isfinite(cal_y[cut_va_half:])
            if np.any(fin_va_m) and float(
                np.mean(np.abs(cal_y[cut_va_half:][fin_va_m] - q50_iso_va[fin_va_m]))
            ) + 1e-6 < float(
                np.mean(np.abs(cal_y[cut_va_half:][fin_va_m] - y_hat_h[cut_va_half:][fin_va_m]))
            ):
                use_iso_q50 = True
                kx_f, ky_f = _fit_monotone_21bin_q50_anchor(
                    best_u, cal_y - mu_cal_row, beta_cs, row_w
                )
                iso_kx = tuple(float(v) for v in kx_f)
                iso_ky = tuple(float(v) for v in ky_f)

        q50_anchor_cal = (
            _eval_monotone_q50_anchor(best_u, np.asarray(iso_kx), np.asarray(iso_ky), beta_cs)
            + mu_cal_row
            if use_iso_q50
            else y_hat_cal
        )

        # Handle optional/missing `q` gracefully (pure vol-scaled conformal without KeyError!)
        if "q" in cal_arr and cal_arr["q"] is not None:
            q_raw_cal = _clean_and_sort_q9(np.asarray(cal_arr["q"]))
            has_q9_cal = (
                q_raw_cal.ndim == 2 and q_raw_cal.shape[1] == 9 and q_raw_cal.shape[0] == n_rows
            )
        else:
            q_raw_cal = np.empty((0, 9), dtype=np.float64)
            has_q9_cal = False
        iqr_cal = (
            np.maximum(q_raw_cal[:, _QIDX["q90"]] - q_raw_cal[:, _QIDX["q10"]], 1e-4)
            if has_q9_cal
            else np.zeros(n_rows, dtype=np.float64)
        )

        def _fit_prefix_scale_params(
            end_row: int,
            anchor_prefix: np.ndarray,
            *,
            force_zero_q_beta: bool = False,
        ) -> tuple[float, float, bool, float]:
            """Compute `(gamma_vol, q_beta, use_iqr_hybrid, gamma_scale)` on finite `[:end_row]`."""
            y_res_raw = cal_y[:end_row] - anchor_prefix
            fin_res = np.isfinite(y_res_raw)
            if np.any(fin_res):
                y_res_p = y_res_raw[fin_res]
                iqr_y_p = float(np.percentile(y_res_p, 90) - np.percentile(y_res_p, 10))
            else:
                iqr_y_p = 0.0
            if not math.isfinite(iqr_y_p):
                iqr_y_p = 0.0
            sig_y_p = max(iqr_y_p / (2.0 * 1.2815515655446004), 1e-4)
            vol_p = cal_vol[:end_row][fin_res] if np.any(fin_res) else cal_vol[:end_row]
            vmed_p = max(float(np.median(vol_p)), 1e-4)
            g_vol_p = float(np.clip(sig_y_p / vmed_p, 0.25, 4.0))
            if force_zero_q_beta or not has_q9_cal:
                return g_vol_p, 0.0, False, g_vol_p
            iqr_p = iqr_cal[:end_row][fin_res] if np.any(fin_res) else iqr_cal[:end_row]
            qmed_p = max(float(np.median(iqr_p)), 1e-5)
            qb_p = float(np.clip(0.5 * (iqr_y_p / qmed_p), 0.0, 1.5))
            if qmed_p > 5.0 * max(iqr_y_p, 1e-3):
                qb_p = 0.0
            if qb_p > 0.0:
                g_sc_p = float(np.clip((qb_p * qmed_p) / vmed_p, 0.25, 4.0))
                hyb_p = bool(float(np.median(np.maximum(qb_p * iqr_p, 1e-4))) > 5e-4)
                return g_vol_p, qb_p, hyb_p, g_sc_p
            return g_vol_p, 0.0, False, g_vol_p

        def _eval_hybrid_scale_slice(
            lo_r: int,
            hi_r: int,
            gamma_s: float,
            qb_s: float,
            hyb_s: bool,
        ) -> np.ndarray:
            g_pos = max(float(gamma_s), 1e-4)
            v_sl = cal_vol[lo_r:hi_r]
            if float(qb_s) <= 0.0 or not hyb_s or not has_q9_cal:
                return np.clip(g_pos * v_sl, 1e-3, 0.25)
            iqr_eff = np.maximum(float(qb_s) * iqr_cal[lo_r:hi_r], 1e-4)
            return np.clip(np.sqrt(iqr_eff * np.maximum(g_pos * v_sl, 1e-4)), 1e-3, 0.25)

        # Shared prefix-only scale params (`[:cut_half]`, ZERO dependency on `[cut_half:]`!)
        g_vol_h, qb_h, hyb_h, g_sc_h = (
            _fit_prefix_scale_params(cut_half, y_hat_h[:cut_half])
            if has_split_half
            else (1.0, 0.0, False, 1.0)
        )
        qr_h = q_raw_cal if (qb_h > 0.0 and has_q9_cal) else None
        s_base_h = (
            _eval_hybrid_scale_slice(0, n_rows, g_sc_h, qb_h, hyb_h) if has_split_half else None
        )

        # Inner-`cal` OOS CRPS gate for raw quantiles (`q_beta > 0` vs pure vol scale):
        # Uses strictly prefix-fitted anchor `y_hat_h` & dispersion (`[:cut_half]`).
        use_raw_q_wings = True
        if has_q9_cal and has_split_half and qb_h > 0.0 and s_base_h is not None:
            s_v_all = _eval_hybrid_scale_slice(0, n_rows, g_vol_h, 0.0, False)
            c_tr_v = _fit_conformal_offsets_q9(
                cal_y[:cut_half],
                y_hat_h[:cut_half],
                None,
                0.0,
                s_v_all[:cut_half],
                row_w[:cut_half],
            )
            crps_v = _eval_conformal_crps_q9(
                cal_y[cut_va_half:],
                y_hat_h[cut_va_half:],
                None,
                0.0,
                s_v_all[cut_va_half:],
                c_tr_v,
            )
            c_tr_q = _fit_conformal_offsets_q9(
                cal_y[:cut_half],
                y_hat_h[:cut_half],
                q_raw_cal[:cut_half],
                qb_h,
                s_base_h[:cut_half],
                row_w[:cut_half],
            )
            crps_q = _eval_conformal_crps_q9(
                cal_y[cut_va_half:],
                y_hat_h[cut_va_half:],
                q_raw_cal[cut_va_half:],
                qb_h,
                s_base_h[cut_va_half:],
                c_tr_q,
            )
            if crps_v + 1e-6 < crps_q:
                use_raw_q_wings = False

        gamma_vol, q_beta, use_iqr_hybrid, gamma_scale = _fit_prefix_scale_params(
            n_rows, q50_anchor_cal, force_zero_q_beta=(not use_raw_q_wings)
        )
        q_raw_active = q_raw_cal if (q_beta > 0.0 and has_q9_cal) else None
        s_base_cal = _eval_hybrid_scale_slice(0, n_rows, gamma_scale, q_beta, use_iqr_hybrid)

        # Inner-`cal` CRPS gate for investable-universe Chebyshev conviction tilt `eta_conv`:
        # Strictly prefix-fitted `u_h`, `y_hat_h` & `s_base_h` (never injects `[cut_half:]` flags!).
        eta_conv = 0.0
        if has_split_half and s_base_h is not None:
            best_eta_crps = float("inf")
            for eta_c in (0.0, 0.35, 0.75, 1.25):
                s_c = s_base_h * _conviction_tilt_scale(u_h, cal_bounds, eta_c, investable=cal_inv)
                c_tr = _fit_conformal_offsets_q9(
                    cal_y[:cut_half],
                    y_hat_h[:cut_half],
                    qr_h[:cut_half] if qr_h is not None else None,
                    qb_h,
                    s_c[:cut_half],
                    row_w[:cut_half],
                )
                crps_c = _eval_conformal_crps_q9(
                    cal_y[cut_va_half:],
                    y_hat_h[cut_va_half:],
                    qr_h[cut_va_half:] if qr_h is not None else None,
                    qb_h,
                    s_c[cut_va_half:],
                    c_tr,
                )
                if eta_c == 0.0:
                    best_eta_crps = crps_c
                    eta_conv = 0.0
                elif crps_c + 1e-6 < best_eta_crps:
                    best_eta_crps = crps_c
                    eta_conv = eta_c

        s_cal = s_base_cal * _conviction_tilt_scale(
            best_u, cal_bounds, eta_conv, investable=cal_inv
        )
        s_med_cal = _session_median_vector(s_cal, cal_bounds, investable=cal_inv)

        # Strictly prefix-only split-half bundle for BOTH `k_gpd` AND `use_var_target` gates:
        # Uses `y_hat_h`, `s_base_h`, and empirical `c_tr_emp_h` fitted 100% on `[:cut_half]`
        # (ZERO dependency on `cal_y[cut_half:]` or any `[cut_half:]`-selected gate!).
        k_gpd = 0.0
        tr_half_bundle: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray | None] | None
        ) = None
        if has_split_half and s_base_h is not None:
            s_med_half = _session_median_vector(s_base_h, cal_bounds, investable=cal_inv)
            c_tr_emp_h = _fit_conformal_offsets_q9(
                cal_y[:cut_half],
                y_hat_h[:cut_half],
                qr_h[:cut_half] if qr_h is not None else None,
                qb_h,
                s_base_h[:cut_half],
                row_w[:cut_half],
                s_med=s_med_half[:cut_half],
            )
            c_tr_half_arr = np.asarray(c_tr_emp_h, dtype=np.float64)
            if n_rows >= 400:
                gpd_tr_tails = _estimate_pwm_gpd_tails_from_raw(
                    cal_y[:cut_half],
                    y_hat_h[:cut_half],
                    qr_h[:cut_half] if qr_h is not None else None,
                    qb_h,
                    s_base_h[:cut_half],
                    row_w[:cut_half],
                    c_tr_emp_h,
                )
                best_gpd_crps = float("inf")
                for kg in (0.0, 8.0, 20.0):
                    c_cand = _blend_pwm_gpd_tails(
                        c_tr_emp_h, gpd_tr_tails, kg, enforce_wing_order=(qb_h <= 0.0)
                    )
                    crps_g = _eval_conformal_crps_q9(
                        cal_y[cut_va_half:],
                        y_hat_h[cut_va_half:],
                        qr_h[cut_va_half:] if qr_h is not None else None,
                        qb_h,
                        s_base_h[cut_va_half:],
                        c_cand,
                        s_med=s_med_half[cut_va_half:],
                        fixed_q50=True,
                    )
                    if kg == 0.0:
                        best_gpd_crps = crps_g
                        k_gpd = 0.0
                    elif crps_g + 1e-6 < best_gpd_crps:
                        best_gpd_crps = crps_g
                        k_gpd = kg
            # Keep `tr_half_bundle` strictly prefix-only (`c_tr_half_arr` NEVER touched by `k_gpd`!)
            tr_half_bundle = (y_hat_h, s_base_h, s_med_half, c_tr_half_arr, qb_h, qr_h)

        # Fit final full-`cal` conformal offsets c_levels (zero-copy C++17+OpenMP!)
        c_emp_full = _fit_conformal_offsets_q9(
            cal_y,
            q50_anchor_cal,
            q_raw_active,
            q_beta,
            s_cal,
            row_w,
            s_med=s_med_cal,
        )
        if k_gpd > 0.0:
            gpd_full_tails = _estimate_pwm_gpd_tails_from_raw(
                cal_y, q50_anchor_cal, q_raw_active, q_beta, s_cal, row_w, c_emp_full
            )
            c_levels_list = _blend_pwm_gpd_tails(
                c_emp_full, gpd_full_tails, k_gpd, enforce_wing_order=(q_beta <= 0.0)
            )
        else:
            c_levels_list = [float(x) for x in c_emp_full]
        if eb_c_prior is not None and eb_c_weight > 0.0 and len(eb_c_prior) == 9:
            c_arr_v = np.asarray(c_levels_list, dtype=np.float64)
            c50_keep = c_arr_v[im]
            c_arr_v = (1.0 - eb_c_weight) * c_arr_v + eb_c_weight * eb_c_prior
            c_arr_v[im] = c50_keep
            # Only enforce cross-level offset ordering when q_beta == 0 (single coordinate);
            # when q_beta > 0, valid negative conformal offsets over wide raw wings are preserved!
            if q_beta <= 0.0:
                c_arr_v[:im] = np.sort(np.minimum(c_arr_v[:im], c50_keep))
                c_arr_v[im + 1 :] = np.sort(np.maximum(c_arr_v[im + 1 :], c50_keep))
            c_levels_list = [float(x) for x in c_arr_v]

        c_vec = np.asarray(c_levels_list, dtype=np.float64)
        base_q_shifted_cal, q_cal_post_opt = _build_base_and_static_q9(
            q50_anchor_cal,
            q_raw_active,
            q_beta,
            s_cal,
            s_med_cal,
            c_vec,
            need_static=True,
        )
        if q_cal_post_opt is None:
            raise RuntimeError("Invariant violation: q_cal_post_opt is None")
        q_cal_post = q_cal_post_opt

        # Inner-`cal` variance-targeting gate: STRICTLY purged prefix-fitted `[:cut_v]` vs
        # `[cut_va_v:]` anchor, dispersion, offsets, and `var_r2_tr`.
        use_var_target = False
        if self.enable_online_pid and t_cal >= 30 and tr_half_bundle is not None:
            cut_v = cut_half
            cut_va_v = cut_va_half
            if 0 < cut_v < cut_va_v < n_rows:
                y_hat_vt, s_vt, s_med_vt, c_tr_vt, qb_vt, qr_vt = tr_half_bundle
                q50_tr_vt = y_hat_vt[:cut_v] + c_tr_vt[im] * s_med_vt[:cut_v]
                fin_z_tr = np.isfinite(cal_y[:cut_v]) & np.isfinite(q50_tr_vt)
                if np.any(fin_z_tr):
                    z2_tr = np.minimum(
                        (
                            (cal_y[:cut_v][fin_z_tr] - q50_tr_vt[fin_z_tr])
                            / np.maximum(s_vt[:cut_v][fin_z_tr], 1e-5)
                        )
                        ** 2,
                        25.0,
                    )
                    var_r2_tr = max(float(np.mean(z2_tr)), 0.10)
                else:
                    var_r2_tr = 1.0

                va_bnds_arr = cal_bounds_arr[va_split_h:] - cut_va_v
                va_bnds_t = [(int(r[0]), int(r[1])) for r in va_bnds_arr]
                bq_va, _ = _build_base_and_static_q9(
                    y_hat_vt[cut_va_v:],
                    qr_vt[cut_va_v:] if qr_vt is not None else None,
                    qb_vt,
                    s_vt[cut_va_v:],
                    s_med_vt[cut_va_v:],
                    c_tr_vt,
                    need_static=False,
                )
                c_pid_tr = c_tr_vt.copy()
                c_pid_tr[im] = 0.0
                q_no_vt = _run_online_pid_conformal(
                    bounds=va_bnds_t,
                    bounds_arr=va_bnds_arr,
                    base_q_shifted=bq_va,
                    scale=s_vt[cut_va_v:],
                    y=cal_y[cut_va_v:],
                    c_wings=c_pid_tr,
                    shift_mult=None,
                    pid_kp=self.pid_kp,
                    pid_ki=self.pid_ki,
                    use_pid=True,
                    freeze_median_pid=True,
                    use_var_target=False,
                    var_target_r2=var_r2_tr,
                )
                q_with_vt = _run_online_pid_conformal(
                    bounds=va_bnds_t,
                    bounds_arr=va_bnds_arr,
                    base_q_shifted=bq_va,
                    scale=s_vt[cut_va_v:],
                    y=cal_y[cut_va_v:],
                    c_wings=c_pid_tr,
                    shift_mult=None,
                    pid_kp=self.pid_kp,
                    pid_ki=self.pid_ki,
                    use_pid=True,
                    freeze_median_pid=True,
                    use_var_target=True,
                    var_target_r2=var_r2_tr,
                )
                if _pinball_crps_fast(
                    q_with_vt, cal_y[cut_va_v:], already_sorted=True
                ) + 1e-6 < _pinball_crps_fast(q_no_vt, cal_y[cut_va_v:], already_sorted=True):
                    use_var_target = True

        fin_z_cal = np.isfinite(cal_y) & np.isfinite(q_cal_post[:, im])
        if np.any(fin_z_cal):
            z2_cal = np.minimum(
                (
                    (cal_y[fin_z_cal] - q_cal_post[fin_z_cal, im])
                    / np.maximum(s_cal[fin_z_cal], 1e-5)
                )
                ** 2,
                25.0,
            )
            var_target_r2 = max(float(np.mean(z2_cal)), 0.10)
        else:
            var_target_r2 = 1.0

        # 5b. A5: Freeze standardization on strictly stateless frozen `cal` quantiles over
        #     investable rows (NEVER reuses `best_u` when psi_adv/psi_vol != 0!).
        if a0_b == 1.0 and db_b == 0.0 and pa_b == 0.0 and pv_b == 0.0:
            u_es_cal = best_u
        else:
            u_es_cal, _ = self._transform_cs_signal(
                cal_arr,
                mix_rank=mix_b,
                alpha0=1.0,
                psi_adv=0.0,
                psi_vol=0.0,
                deadband=0.0,
                gamma_neut=gn_b,
                use_wns_geo=use_wns_geo,
            )
        mu_es_cal_sess = np.clip(
            a0_d + b0_d * best_raw_means,
            -0.55 * sigma_alpha,
            0.75 * sigma_alpha,
        )
        mu_es_cal_row = np.zeros(n_rows, dtype=np.float64)
        for s_idx, (lo, hi) in enumerate(cal_bounds):
            if hi > lo:
                mu_es_cal_row[lo:hi] = mu_es_cal_sess[s_idx]
        q50_es_cal = (
            _eval_monotone_q50_anchor(u_es_cal, np.asarray(iso_kx), np.asarray(iso_ky), beta_cs)
            + mu_es_cal_row
            if use_iso_q50
            else (u_es_cal * beta_cs + mu_es_cal_row)
        )
        s_es_cal = s_base_cal * _conviction_tilt_scale(
            u_es_cal, cal_bounds, eta_conv, investable=cal_inv
        )
        s_med_es_cal = _session_median_vector(s_es_cal, cal_bounds, investable=cal_inv)
        _, q_es_cal_opt = _build_base_and_static_q9(
            q50_es_cal,
            q_raw_active,
            q_beta,
            s_es_cal,
            s_med_es_cal,
            c_vec,
            need_static=True,
        )
        if q_es_cal_opt is None:
            raise RuntimeError("Invariant violation: q_es_cal_opt is None")
        eshift_state = _fit_eshift_reference(
            cal_bounds,
            cal_y,
            q_es_cal_opt,
            s_es_cal,
            investable=cal_inv,
            beta_p=1.25 if self.enable_eshift else 0.0,
        )

        # 6. A4: STRICTLY CROSS-FITTED Purged 3-Fold Chronological CV for Platt + IVAP!
        #    Inside EACH fold `(tr_end_s, va_lo_s, va_hi_s)` (1-session purge gap!), refit
        #    upstream `beta_tr`, `mu_tr`, prefix dispersion `s_f`, `c_f`, and check `prob_up`
        #    eligibility strictly on `[:tr_hi]` (0 suffix contamination!).
        #    Strictly filter out missing/non-finite `cal_y` rows so `(NaN > 0)` NEVER supplies
        #    false negative labels to Platt or IVAP!
        fin_y_cal = np.isfinite(cal_y)
        y_bin_cal = np.where(fin_y_cal, (cal_y > 0.0).astype(np.float64), 0.0)
        p_cdf_cal = _cdf_implied_prob_up(q_cal_post, QUANTILE_LEVELS_9, already_sorted=True)
        z_cdf_cal = _safe_logit_prob(p_cdf_cal)
        z_snr_cal = np.clip(y_hat_cal / cal_vol, -12.0, 12.0)
        has_native_col = _has_native_prob_column(cal_arr, n_rows)
        raw_prob_cal = np.asarray(cal_arr["prob_up"], dtype=np.float64) if has_native_col else None
        has_native_prob = _has_valid_native_prob(cal_arr, n_rows)
        z_nat_cal = (
            _safe_logit_prob(raw_prob_cal)
            if (has_native_prob and raw_prob_cal is not None)
            else None
        )
        sess_w_cal = _session_normalized_recency_weights(
            cal_bounds, n_rows, self.half_life_sessions
        )

        cv_folds_s = self._build_purged_cv_folds(t_cal, purge_sessions=self.purge_sessions)

        prob_mode = "static_cdf"
        prob_native_weight = 0.0
        prob_ivap_weight = 0.0
        prob_ivap_w_reg = 1.0
        ivap_calibrator: VennAbersCalibrator | None = None

        # Precompute strictly cross-fitted fold logits ONCE (zero-copy fused C++17+OpenMP!)
        fold_cache: list[dict[str, Any]] = []
        for tr_end_s, va_lo_s, va_hi_s in cv_folds_s:
            tr_hi = cal_bounds[tr_end_s - 1][1]
            va_lo = cal_bounds[va_lo_s][0]
            va_hi = cal_bounds[va_hi_s - 1][1]
            if tr_hi < 20 or va_hi <= va_lo:
                continue
            b_tr_bnds = cal_bounds[:tr_end_s]
            _, _, _, y_hat_f = _fit_prefix_linear_anchor(tr_end_s)
            y_hat_tr_f = y_hat_f[:tr_hi]
            y_hat_va_f = y_hat_f[va_lo:va_hi]

            # Prefix-only fold dispersion (NEVER injects `[tr_hi:]`-gated `use_raw_q_wings`/`eta`!)
            _, qb_f, hyb_f, g_sc_f = _fit_prefix_scale_params(
                tr_hi, y_hat_tr_f, force_zero_q_beta=False
            )
            qr_f_tr = q_raw_cal[:tr_hi] if (qb_f > 0.0 and has_q9_cal) else None
            qr_f_va = q_raw_cal[va_lo:va_hi] if (qb_f > 0.0 and has_q9_cal) else None
            s_tr_f = _eval_hybrid_scale_slice(0, tr_hi, g_sc_f, qb_f, hyb_f)
            s_med_tr_f = _session_median_vector(
                s_tr_f, b_tr_bnds, investable=cal_inv[:tr_hi] if cal_inv is not None else None
            )
            va_bnds_loc = [
                (cal_bounds[si][0] - va_lo, cal_bounds[si][1] - va_lo)
                for si in range(va_lo_s, va_hi_s)
            ]
            s_va_f = _eval_hybrid_scale_slice(va_lo, va_hi, g_sc_f, qb_f, hyb_f)
            s_med_va_f = _session_median_vector(
                s_va_f,
                va_bnds_loc,
                investable=cal_inv[va_lo:va_hi] if cal_inv is not None else None,
            )

            # Fold-local conformal c_levels + CDF P(Y > 0) strictly on `[:tr_hi]` (0 `[N, 9]` alloc)
            c_f = np.asarray(
                _fit_conformal_offsets_q9(
                    cal_y[:tr_hi],
                    y_hat_tr_f,
                    qr_f_tr,
                    qb_f,
                    s_tr_f,
                    row_w[:tr_hi],
                    s_med=s_med_tr_f,
                ),
                dtype=np.float64,
            )
            zc_tr = _safe_logit_prob(
                _conformal_cdf_prob_up_q9(y_hat_tr_f, qr_f_tr, qb_f, s_tr_f, s_med_tr_f, c_f)
            )
            zc_va = _safe_logit_prob(
                _conformal_cdf_prob_up_q9(y_hat_va_f, qr_f_va, qb_f, s_va_f, s_med_va_f, c_f)
            )
            zs_tr = np.clip(y_hat_tr_f / cal_vol[:tr_hi], -12.0, 12.0)
            zs_va = np.clip(y_hat_va_f / cal_vol[va_lo:va_hi], -12.0, 12.0)
            # Check `prob_up` eligibility strictly on fold prefix `[:tr_hi]`!
            fold_has_nat = raw_prob_cal is not None and _has_valid_native_prob(
                {"prob_up": raw_prob_cal[:tr_hi]}, tr_hi
            )
            zn_tr = (
                _safe_logit_prob(raw_prob_cal[:tr_hi])
                if (fold_has_nat and raw_prob_cal is not None)
                else None
            )
            zn_va = (
                _safe_logit_prob(raw_prob_cal[va_lo:va_hi])
                if (fold_has_nat and raw_prob_cal is not None)
                else None
            )
            tr_w = sess_w_cal[:tr_hi]
            va_w = sess_w_cal[va_lo:va_hi]
            tr_yb = y_bin_cal[:tr_hi]
            va_yb = y_bin_cal[va_lo:va_hi]
            tr_fin = fin_y_cal[:tr_hi]
            va_fin = fin_y_cal[va_lo:va_hi]
            if not np.any(tr_fin) or not np.any(va_fin):
                continue

            pc_t = _fit_std_platt(zc_tr[tr_fin], tr_yb[tr_fin], weights=tr_w[tr_fin])
            ps_t = _fit_std_platt(zs_tr[tr_fin], tr_yb[tr_fin], weights=tr_w[tr_fin])
            pn_t = (
                _fit_std_platt(zn_tr[tr_fin], tr_yb[tr_fin], weights=tr_w[tr_fin])
                if zn_tr is not None
                else (0.0, 0.0, 0.0, 1.0)
            )
            # Nested inner-prefix Platt mode selection strictly on `[:tr_hi]` for IVAP CV
            # (prevents IVAP from reusing a Platt mode selected with `va_yb`!)
            f_mode = "static_cdf"
            f_wnat = 0.0
            in_mid, in_va_s = self._resolve_purged_split_half(
                tr_end_s, purge_sessions=self.purge_sessions, min_total=10
            )
            if in_mid > 0 and in_va_s < tr_end_s:
                in_cut = cal_bounds[in_mid][0]
                in_va_cut = cal_bounds[in_va_s][0]
                if 20 <= in_cut < in_va_cut < tr_hi:
                    in_tr_fin = tr_fin[:in_cut]
                    in_va_fin = tr_fin[in_va_cut:]
                    if np.any(in_tr_fin) and np.any(in_va_fin):
                        p_ic = _apply_std_platt(
                            zc_tr[in_va_cut:][in_va_fin],
                            *_fit_std_platt(
                                zc_tr[:in_cut][in_tr_fin],
                                tr_yb[:in_cut][in_tr_fin],
                                weights=tr_w[:in_cut][in_tr_fin],
                            ),
                        )
                        p_is = _apply_std_platt(
                            zs_tr[in_va_cut:][in_va_fin],
                            *_fit_std_platt(
                                zs_tr[:in_cut][in_tr_fin],
                                tr_yb[:in_cut][in_tr_fin],
                                weights=tr_w[:in_cut][in_tr_fin],
                            ),
                        )
                        f_best = _proper_prob_score(
                            tr_yb[in_va_cut:][in_va_fin], p_ic, weights=tr_w[in_va_cut:][in_va_fin]
                        )
                        in_cands: list[tuple[str, float, np.ndarray]] = [("static_snr", 0.0, p_is)]
                        if zn_tr is not None:
                            p_in = _apply_std_platt(
                                zn_tr[in_va_cut:][in_va_fin],
                                *_fit_std_platt(
                                    zn_tr[:in_cut][in_tr_fin],
                                    tr_yb[:in_cut][in_tr_fin],
                                    weights=tr_w[:in_cut][in_tr_fin],
                                ),
                            )
                            in_cands.append(("native_prob_up", 1.0, p_in))
                            for wn_i in (0.25, 0.50, 0.75):
                                in_cands.append(
                                    ("blend_cdf_native", wn_i, (1.0 - wn_i) * p_ic + wn_i * p_in)
                                )
                                in_cands.append(
                                    ("blend_snr_native", wn_i, (1.0 - wn_i) * p_is + wn_i * p_in)
                                )
                        for m_i, w_i, p_i in in_cands:
                            l_i = _proper_prob_score(
                                tr_yb[in_va_cut:][in_va_fin],
                                p_i,
                                weights=tr_w[in_va_cut:][in_va_fin],
                            )
                            if l_i + 1e-6 < f_best:
                                f_best = l_i
                                f_mode = m_i
                                f_wnat = w_i
            fold_cache.append(
                {
                    "tr_yb": tr_yb[tr_fin],
                    "va_yb": va_yb[va_fin],
                    "tr_w": tr_w[tr_fin],
                    "va_w": va_w[va_fin],
                    "zc_tr": zc_tr[tr_fin],
                    "zc_va": zc_va[va_fin],
                    "zs_tr": zs_tr[tr_fin],
                    "zs_va": zs_va[va_fin],
                    "zn_tr": zn_tr[tr_fin] if zn_tr is not None else None,
                    "zn_va": zn_va[va_fin] if zn_va is not None else None,
                    "pc_t": pc_t,
                    "ps_t": ps_t,
                    "pn_t": pn_t,
                    "f_mode": f_mode,
                    "f_wnat": f_wnat,
                    "p_cdf_va": _apply_std_platt(zc_va[va_fin], *pc_t),
                    "p_snr_va": _apply_std_platt(zs_va[va_fin], *ps_t),
                    "p_nat_va": _apply_std_platt(zn_va[va_fin], *pn_t)
                    if zn_va is not None
                    else None,
                }
            )

        if fold_cache:
            oof_y = np.concatenate([fc["va_yb"] for fc in fold_cache])
            oof_w = np.concatenate([fc["va_w"] for fc in fold_cache])
            oof_cdf = np.concatenate([fc["p_cdf_va"] for fc in fold_cache])
            oof_snr = np.concatenate([fc["p_snr_va"] for fc in fold_cache])
            best_loss = _proper_prob_score(oof_y, oof_cdf, weights=oof_w)
            cand_specs: list[tuple[str, float, np.ndarray]] = [("static_snr", 0.0, oof_snr)]
            if z_nat_cal is not None and all(fc["p_nat_va"] is not None for fc in fold_cache):
                oof_nat = np.concatenate([fc["p_nat_va"] for fc in fold_cache])
                cand_specs.append(("native_prob_up", 1.0, oof_nat))
                for w_nat in (0.25, 0.50, 0.75):
                    cand_specs.append(
                        ("blend_cdf_native", w_nat, (1.0 - w_nat) * oof_cdf + w_nat * oof_nat)
                    )
                    cand_specs.append(
                        ("blend_snr_native", w_nat, (1.0 - w_nat) * oof_snr + w_nat * oof_nat)
                    )
            for mode_c, w_c, p_c in cand_specs:
                loss_c = _proper_prob_score(oof_y, p_c, weights=oof_w)
                if loss_c + 1e-6 < best_loss:
                    best_loss = loss_c
                    prob_mode = mode_c
                    prob_native_weight = w_c

        if np.any(fin_y_cal):
            platt_a, platt_b, z_mean, z_std = _fit_std_platt(
                z_cdf_cal[fin_y_cal], y_bin_cal[fin_y_cal], weights=sess_w_cal[fin_y_cal]
            )
            platt_snr_a, platt_snr_b, snr_mean, snr_std = _fit_std_platt(
                z_snr_cal[fin_y_cal], y_bin_cal[fin_y_cal], weights=sess_w_cal[fin_y_cal]
            )
            if z_nat_cal is not None:
                platt_nat_a, platt_nat_b, nat_mean, nat_std = _fit_std_platt(
                    z_nat_cal[fin_y_cal], y_bin_cal[fin_y_cal], weights=sess_w_cal[fin_y_cal]
                )
            else:
                platt_nat_a, platt_nat_b, nat_mean, nat_std = 0.0, 0.0, 0.0, 1.0
        else:
            platt_a, platt_b, z_mean, z_std = 0.0, 0.0, 0.0, 1.0
            platt_snr_a, platt_snr_b, snr_mean, snr_std = 0.0, 0.0, 0.0, 1.0
            platt_nat_a, platt_nat_b, nat_mean, nat_std = 0.0, 0.0, 0.0, 1.0

        # A4: Strictly cross-fitted IVAP + Platt monotone blending with consistent weights!
        if self.enable_ivap and fold_cache and n_rows >= 200:
            p_platt_full = self._combine_platt_probs(
                z_cdf_cal,
                z_snr_cal,
                z_nat_cal,
                prob_mode=prob_mode,
                prob_native_weight=prob_native_weight,
                platt_cdf=(platt_a, platt_b, z_mean, z_std),
                platt_snr=(platt_snr_a, platt_snr_b, snr_mean, snr_std),
                platt_nat=(platt_nat_a, platt_nat_b, nat_mean, nat_std),
            )
            oof_y_iv: list[np.ndarray] = []
            oof_w_iv: list[np.ndarray] = []
            oof_platt_iv: list[np.ndarray] = []
            oof_va_by_reg: dict[float, list[np.ndarray]] = {1.0: [], 4.0: []}
            for fc in fold_cache:
                if len(fc["tr_yb"]) < 50:
                    continue
                p_tr_base = self._combine_platt_probs(
                    fc["zc_tr"],
                    fc["zs_tr"],
                    fc["zn_tr"],
                    prob_mode=fc["f_mode"],
                    prob_native_weight=fc["f_wnat"],
                    platt_cdf=fc["pc_t"],
                    platt_snr=fc["ps_t"],
                    platt_nat=fc["pn_t"],
                )
                p_va_base = self._combine_platt_probs(
                    fc["zc_va"],
                    fc["zs_va"],
                    fc["zn_va"],
                    prob_mode=fc["f_mode"],
                    prob_native_weight=fc["f_wnat"],
                    platt_cdf=fc["pc_t"],
                    platt_snr=fc["ps_t"],
                    platt_nat=fc["pn_t"],
                )
                s_tr = np.round(np.clip(_safe_logit_prob(p_tr_base), -12.0, 12.0), 4)
                s_va = np.round(np.clip(_safe_logit_prob(p_va_base), -12.0, 12.0), 4)
                med_w = max(float(np.median(fc["tr_w"])), 1e-8)
                oof_y_iv.append(fc["va_yb"])
                oof_w_iv.append(fc["va_w"])
                oof_platt_iv.append(p_va_base)
                for w_reg in (1.0, 4.0):
                    va_mod = VennAbersCalibrator.fit(
                        s_tr, fc["tr_yb"], weights=fc["tr_w"], test_weight=float(w_reg) * med_w
                    )
                    oof_va_by_reg[w_reg].append(
                        np.clip(_venn_abers_predict_minimax(va_mod, s_va), 1e-6, 1.0 - 1e-6)
                    )

            if oof_y_iv:
                oy = np.concatenate(oof_y_iv)
                ow = np.concatenate(oof_w_iv)
                op = np.concatenate(oof_platt_iv)
                platt_obj = _ivap_composite_score(oy, op, weights=ow)
                best_obj = platt_obj
                best_lam = 0.0
                best_w_reg = 1.0
                for w_reg in (1.0, 4.0):
                    ov = np.concatenate(oof_va_by_reg[w_reg])
                    for lam in (0.25, 0.50, 0.75, 1.0):
                        p_bl = (1.0 - lam) * op + lam * ov
                        obj = _ivap_composite_score(oy, p_bl, weights=ow)
                        if obj + 1e-4 < platt_obj and obj < best_obj:
                            best_obj = obj
                            best_lam = lam
                            best_w_reg = w_reg
                if best_lam > 0.0 and np.any(fin_y_cal):
                    s_full = np.round(
                        np.clip(_safe_logit_prob(p_platt_full[fin_y_cal]), -12.0, 12.0), 4
                    )
                    w_fin_full = sess_w_cal[fin_y_cal]
                    med_w_full = max(float(np.median(w_fin_full)), 1e-8)
                    ivap_calibrator = VennAbersCalibrator.fit(
                        s_full,
                        y_bin_cal[fin_y_cal],
                        weights=w_fin_full,
                        test_weight=float(best_w_reg) * med_w_full,
                    )
                    prob_ivap_weight = float(best_lam)
                    prob_ivap_w_reg = float(best_w_reg)

        st_params = _StratumParams(
            name=name,
            use_wns_geo=use_wns_geo,
            mix_rank=mix_b,
            alpha0=a0_b,
            psi_adv=pa_b,
            psi_vol=pv_b,
            deadband=db_b,
            gamma_neut=gn_b,
            beta_cs=beta_cs,
            tilde_beta_cal=tilde_eb,
            sigma_bar_cal=sigma_bar,
            sigma_alpha_cal=sigma_alpha,
            prior_kappa_den=prior_kappa_den,
            drift_a0=a0_d,
            drift_b0=b0_d,
            drift_theta_ret1=th_r1,
            drift_theta_breadth=th_br,
            drift_mode=drift_mode,
            gamma_scale=gamma_scale,
            q_beta=q_beta,
            use_iqr_hybrid=use_iqr_hybrid,
            eta_conv=eta_conv,
            k_gpd=k_gpd,
            use_iso_q50=use_iso_q50,
            iso_knots_x=iso_kx,
            iso_knots_y=iso_ky,
            c_levels=tuple(c_levels_list),
            use_var_target=use_var_target,
            var_target_r2=var_target_r2,
            pid_kp=self.pid_kp if self.enable_online_pid else 0.0,
            pid_ki=self.pid_ki if self.enable_online_pid else 0.0,
            platt_a=platt_a,
            platt_b=platt_b,
            platt_z_mean=z_mean,
            platt_z_std=z_std,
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
            prob_ivap_weight=prob_ivap_weight,
            prob_ivap_w_reg=prob_ivap_w_reg,
            cal_selection_score=best_score,
        )
        return st_params, ivap_calibrator, eshift_state, {"c_levels": c_vec, "y_hat_cal": y_hat_cal}

    @staticmethod
    def _combine_platt_probs(
        z_cdf: np.ndarray | None,
        z_snr: np.ndarray,
        z_nat: np.ndarray | None,
        *,
        prob_mode: str,
        prob_native_weight: float,
        platt_cdf: tuple[float, float, float, float],
        platt_snr: tuple[float, float, float, float],
        platt_nat: tuple[float, float, float, float],
    ) -> np.ndarray:
        use_nat = prob_mode in ("native_prob_up", "blend_cdf_native", "blend_snr_native")
        if use_nat and z_nat is not None:
            p_nat = _apply_std_platt(z_nat, *platt_nat)
            w_nat = float(np.clip(prob_native_weight, 0.0, 1.0))
            if prob_mode == "native_prob_up":
                return p_nat
            if prob_mode == "blend_cdf_native" and z_cdf is not None:
                p_cdf = _apply_std_platt(z_cdf, *platt_cdf)
                return (1.0 - w_nat) * p_cdf + w_nat * p_nat
            p_snr = _apply_std_platt(z_snr, *platt_snr)
            return (1.0 - w_nat) * p_snr + w_nat * p_nat
        if prob_mode == "static_snr" or z_cdf is None:
            return _apply_std_platt(z_snr, *platt_snr)
        return _apply_std_platt(z_cdf, *platt_cdf)

    def _compute_causal_kappa_series(
        self,
        alpha_static: np.ndarray,
        y_real: np.ndarray | None,
        vol_arr: np.ndarray,
        inv_arr: np.ndarray | None,
        bounds: Sequence[tuple[int, int]],
        prior_kappa_den: float,
    ) -> np.ndarray:
        """Strictly matured (`s < t`) Bayesian WLS session multiplier `kappa_t in [0.15, 1.40]`."""
        t_len = len(bounds)
        kappas = np.ones(t_len, dtype=np.float64)
        if not self.enable_online_kappa or y_real is None or t_len <= 1:
            return kappas
        n0 = 25.0
        lam = 0.96
        prior_den = max(float(prior_kappa_den), 1e-6)
        s_xx = 0.0
        s_xy = 0.0
        kappa_cur = 1.0
        inv_bool = np.asarray(inv_arr, dtype=bool).reshape(-1) if inv_arr is not None else None
        for s_idx, (lo, hi) in enumerate(bounds):
            kappas[s_idx] = kappa_cur
            if hi - lo < 5:
                continue
            a_s = alpha_static[lo:hi]
            y_s = y_real[lo:hi]
            v_s = vol_arr[lo:hi]
            if inv_bool is not None:
                # Strictly skip sessions with < 5 investable assets!
                if int(np.count_nonzero(inv_bool[lo:hi])) < 5:
                    continue
                m = inv_bool[lo:hi]
                a_s, y_s, v_s = a_s[m], y_s[m], v_s[m]
            fin = np.isfinite(a_s) & np.isfinite(y_s)
            if int(np.count_nonzero(fin)) < 5:
                continue
            a_f = a_s[fin]
            y_f = y_s[fin] - float(np.mean(y_s[fin]))
            lim = 4.0 * v_s[fin]
            y_f = np.clip(y_f, -lim, lim)
            den_t = float(np.dot(a_f, a_f))
            num_t = float(np.dot(a_f, y_f))
            if math.isfinite(den_t) and math.isfinite(num_t) and den_t > 1e-12:
                s_xx = lam * s_xx + den_t
                s_xy = lam * s_xy + num_t
                kappa_cur = float(
                    np.clip((n0 * prior_den * 1.0 + s_xy) / (n0 * prior_den + s_xx), 0.15, 1.40)
                )
        return kappas

    def _transform_stratum(
        self,
        arr: Mapping[str, np.ndarray],
        sp: _StratumParams,
        *,
        ivap: VennAbersCalibrator | None,
        eshift: _EShiftState | None,
        use_online_pid: bool,
        q_beta_override: float | None = None,
        use_iqr_hybrid_override: bool | None = None,
        kappa_cap_series: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply frozen stratum params + strictly matured online kappa/PID/E-Shift.

        Returns `(y_hat, q_out, prob_up, kappa_sess)`.
        """
        q_beta = sp.q_beta if q_beta_override is None else float(q_beta_override)
        use_iqr_hyb = (
            sp.use_iqr_hybrid if use_iqr_hybrid_override is None else bool(use_iqr_hybrid_override)
        )
        im = _QIDX["q50"]
        panel = _PrecomputedCSPanel(arr, use_wns_geo=sp.use_wns_geo)
        u_cs, raw_means = panel.transform_cs(
            mix_rank=sp.mix_rank,
            alpha0=sp.alpha0,
            psi_adv=sp.psi_adv,
            psi_vol=sp.psi_vol,
            deadband=sp.deadband,
            gamma_neut=sp.gamma_neut,
        )
        n_rows = len(u_cs)
        bounds = [(int(r[0]), int(r[1])) for r in np.asarray(arr["bounds"], dtype=np.int64)]
        bounds_arr = (
            np.asarray(bounds, dtype=np.int64) if bounds else np.empty((0, 2), dtype=np.int64)
        )
        y_real = (
            np.asarray(arr["y"], dtype=np.float64)
            if ("y" in arr and arr["y"] is not None)
            else None
        )
        inv_arr = (
            np.asarray(arr["investable"], dtype=bool)
            if ("investable" in arr and arr["investable"] is not None)
            else None
        )
        vol_arr = _sanitize_vol_f64(arr["vol"])

        alpha_static = u_cs * sp.beta_cs
        kappa_sess = self._compute_causal_kappa_series(
            alpha_static, y_real, vol_arr, inv_arr, bounds, sp.prior_kappa_den
        )
        # Strictly causal realized-amplitude ratio cap (`kappa_cr*beta_cr <= cap*kappa_eq*beta_eq`)
        if kappa_cap_series is not None and len(kappa_cap_series) == len(kappa_sess):
            kappa_sess = np.minimum(kappa_sess, kappa_cap_series)

        # Broadcast stored session kappa_t directly (never rowwise division at zero!)
        kappa_row = np.ones(n_rows, dtype=np.float64)
        for s_idx, (lo, hi) in enumerate(bounds):
            if hi > lo:
                kappa_row[lo:hi] = kappa_sess[s_idx]
        alpha = kappa_row * alpha_static

        sigma_alpha = max(float(sp.sigma_alpha_cal), 1e-4)
        x_mkt, _ = self._build_causal_market_features(arr, raw_means)
        mu_sess = np.clip(
            sp.drift_a0
            + sp.drift_b0 * x_mkt[:, 1]
            + sp.drift_theta_ret1 * x_mkt[:, 2]
            + sp.drift_theta_breadth * x_mkt[:, 3],
            -0.55 * sigma_alpha,
            0.75 * sigma_alpha,
        )
        mu_row = np.zeros(n_rows, dtype=np.float64)
        for s_idx, (lo, hi) in enumerate(bounds):
            if hi > lo:
                mu_row[lo:hi] = mu_sess[s_idx]
        y_hat = alpha + mu_row

        if sp.use_iso_q50 and len(sp.iso_knots_x) >= 2:
            q50_base = (
                _eval_monotone_q50_anchor(
                    u_cs, np.asarray(sp.iso_knots_x), np.asarray(sp.iso_knots_y), sp.beta_cs
                )
                * kappa_row
                + mu_row
            )
        else:
            q50_base = y_hat

        if q_beta <= 0.0 or "q" not in arr or arr["q"] is None:
            q_raw_sorted: np.ndarray | None = None
        else:
            q_raw_cand = _clean_and_sort_q9(np.asarray(arr["q"]))
            q_raw_sorted = (
                q_raw_cand if (q_raw_cand.ndim == 2 and q_raw_cand.shape[1] == 9) else None
            )

        s_base = self._hybrid_scale(
            arr,
            sp.gamma_scale,
            q_beta=q_beta,
            use_iqr_hybrid=use_iqr_hyb,
            q_sorted=q_raw_sorted,
        )
        s_scale = s_base * _conviction_tilt_scale(u_cs, bounds, sp.eta_conv, investable=inv_arr)
        s_med = _session_median_vector(s_scale, bounds, investable=inv_arr)
        c_vec = np.asarray(sp.c_levels, dtype=np.float64)
        c_wings = c_vec.copy()
        c_wings[im] = 0.0

        run_pid = bool(use_online_pid and self.enable_online_pid and y_real is not None)
        needs_cdf_prob = sp.prob_mode in ("static_cdf", "blend_cdf_native") or (
            sp.prob_mode == "native_prob_up" and not _has_native_prob_column(arr, n_rows)
        )
        needs_q_static = (not run_pid) or needs_cdf_prob
        base_q_shifted, q_static = _build_base_and_static_q9(
            q50_base,
            q_raw_sorted,
            q_beta,
            s_scale,
            s_med,
            c_vec,
            need_static=needs_q_static,
        )

        if not run_pid:
            if q_static is None:
                raise RuntimeError("Invariant violation: q_static is None")
            q_out = q_static
        else:
            shift_mult: np.ndarray | None = None
            if eshift is not None and self.enable_eshift:
                # Strictly stateless frozen calibration-time map for E-Shift (NO online kappa_t,
                # NO ema_ret/ema_br warmup, NO temporal smoothing — NEVER reuses u_cs when
                # psi_adv/psi_vol != 0!) scored strictly on investable rows!
                if (
                    sp.alpha0 == 1.0
                    and sp.deadband == 0.0
                    and sp.psi_adv == 0.0
                    and sp.psi_vol == 0.0
                ):
                    u_es = u_cs
                else:
                    u_es, _ = panel.transform_cs(
                        mix_rank=sp.mix_rank,
                        alpha0=1.0,
                        psi_adv=0.0,
                        psi_vol=0.0,
                        deadband=0.0,
                        gamma_neut=sp.gamma_neut,
                    )
                mu_es_sess = np.clip(
                    sp.drift_a0 + sp.drift_b0 * raw_means,
                    -0.55 * sigma_alpha,
                    0.75 * sigma_alpha,
                )
                mu_es_row = np.zeros(n_rows, dtype=np.float64)
                for s_idx, (lo, hi) in enumerate(bounds):
                    if hi > lo:
                        mu_es_row[lo:hi] = mu_es_sess[s_idx]
                if sp.use_iso_q50 and len(sp.iso_knots_x) >= 2:
                    q50_es = (
                        _eval_monotone_q50_anchor(
                            u_es,
                            np.asarray(sp.iso_knots_x),
                            np.asarray(sp.iso_knots_y),
                            sp.beta_cs,
                        )
                        + mu_es_row
                    )
                else:
                    q50_es = u_es * sp.beta_cs + mu_es_row
                s_es = s_base * _conviction_tilt_scale(
                    u_es, bounds, sp.eta_conv, investable=inv_arr
                )
                s_med_es = _session_median_vector(s_es, bounds, investable=inv_arr)
                _, q_es_static = _build_base_and_static_q9(
                    q50_es,
                    q_raw_sorted,
                    q_beta,
                    s_es,
                    s_med_es,
                    c_vec,
                    need_static=True,
                )
                if q_es_static is not None:
                    shift_mult = eshift.compute_causal_shift_mult(
                        bounds, y_real, q_es_static, s_es, investable=inv_arr
                    )
            q_out = _run_online_pid_conformal(
                bounds=bounds,
                bounds_arr=bounds_arr,
                base_q_shifted=base_q_shifted,
                scale=s_scale,
                y=y_real,
                c_wings=c_wings,
                shift_mult=shift_mult,
                pid_kp=sp.pid_kp,
                pid_ki=sp.pid_ki,
                use_pid=True,
                freeze_median_pid=True,
                use_var_target=sp.use_var_target,
                var_target_r2=sp.var_target_r2,
            )

        z_cdf_raw = (
            _safe_logit_prob(_cdf_implied_prob_up(q_static, QUANTILE_LEVELS_9, already_sorted=True))
            if (needs_cdf_prob and q_static is not None)
            else None
        )
        z_snr_raw = np.clip(y_hat / vol_arr, -12.0, 12.0)
        z_nat_raw = (
            _safe_logit_prob(np.asarray(arr["prob_up"], dtype=np.float64))
            if _has_native_prob_column(arr, n_rows)
            else None
        )
        p_platt = self._combine_platt_probs(
            z_cdf_raw,
            z_snr_raw,
            z_nat_raw,
            prob_mode=sp.prob_mode,
            prob_native_weight=sp.prob_native_weight,
            platt_cdf=(sp.platt_a, sp.platt_b, sp.platt_z_mean, sp.platt_z_std),
            platt_snr=(sp.platt_snr_a, sp.platt_snr_b, sp.platt_snr_z_mean, sp.platt_snr_z_std),
            platt_nat=(sp.platt_nat_a, sp.platt_nat_b, sp.platt_nat_z_mean, sp.platt_nat_z_std),
        )
        if ivap is not None and sp.prob_ivap_weight > 0.0:
            s_q = np.round(np.clip(_safe_logit_prob(p_platt), -12.0, 12.0), 4)
            p_ivap = np.clip(_venn_abers_predict_minimax(ivap, s_q), 1e-6, 1.0 - 1e-6)
            w_iv = float(np.clip(sp.prob_ivap_weight, 0.0, 1.0))
            prob_up = (1.0 - w_iv) * p_platt + w_iv * p_ivap
        else:
            prob_up = p_platt

        return y_hat, q_out, np.clip(prob_up, 1e-6, 1.0 - 1e-6), kappa_sess

    def fit(self, cal_arr: Mapping[str, np.ndarray]) -> ParetoConformalPostTrainingAligner:
        """Fit all A1-A5 parameters strictly on `cal` (zero `eval` leakage)."""
        _validate_input_quantile_levels(
            cal_arr, require_quantile_levels=self.require_quantile_levels
        )
        _extract_validated_bounds(cal_arr, len(cal_arr["pred"]))
        eval_mkt = self.market if self.market in ("US", "CN", "CRYPTO") else "US"
        self._strata = {}
        self._ivap_models = {}
        self._eshift_states = {}

        is_mixed = self._detect_mixed_crypto_strata(cal_arr)

        if not is_mixed:
            use_wns = self._resolve_wns_geo(cal_arr)
            best_cfg, best_score, full_panel, best_u, best_rm = self._search_gp_grid(
                cal_arr, eval_mkt=eval_mkt, cand_grid=self._UNIFIED_GRID, use_wns_geo=use_wns
            )
            uni_panels_by_wns: dict[bool, _PrecomputedCSPanel] = {use_wns: full_panel}

            def _prefix_signal_uni(
                end_sess: int,
            ) -> tuple[np.ndarray, np.ndarray, float | None]:
                pref_arr = _slice_panel_by_sessions(cal_arr, 0, end_sess)
                wns_p = self._resolve_wns_geo(pref_arr)
                cfg_p, _, _, _, _ = self._search_gp_grid(
                    pref_arr,
                    eval_mkt=eval_mkt,
                    cand_grid=self._UNIFIED_GRID,
                    use_wns_geo=wns_p,
                )
                pan_p = uni_panels_by_wns.get(wns_p)
                if pan_p is None:
                    pan_p = _PrecomputedCSPanel(cal_arr, use_wns_geo=wns_p)
                    uni_panels_by_wns[wns_p] = pan_p
                u_p, rm_p = pan_p.transform_cs(
                    mix_rank=cfg_p[0],
                    alpha0=cfg_p[1],
                    psi_adv=cfg_p[2],
                    psi_vol=cfg_p[3],
                    deadband=cfg_p[4],
                    gamma_neut=cfg_p[5],
                )
                return u_p, rm_p, None

            sp, ivap, eshift, _ = self._fit_stratum(
                cal_arr,
                name="unified",
                use_wns_geo=use_wns,
                best_cfg=best_cfg,
                best_score=best_score,
                best_u=best_u,
                best_raw_means=best_rm,
                prefix_signal_fn=_prefix_signal_uni,
            )
            self._strata["unified"] = sp
            if ivap is not None:
                self._ivap_models["unified"] = ivap
            self._eshift_states["unified"] = eshift
            self.params_ = self._to_public_params(
                sp, is_stratified=False, dr_gp_active=False, crypto_beta_ratio_cap=0.0
            )
            return self

        # =====================================================================
        # A2: Mixed Equities + Crypto HEB-MCP + DR-GP with Clean Purged Gate
        # =====================================================================
        ic_cal = np.asarray(cal_arr["is_crypto"], dtype=bool).reshape(-1)
        cal_eq, _, eq_orig_sess = _subset_panel_by_mask(cal_arr, ~ic_cal)
        cal_cr, _, cr_orig_sess = _subset_panel_by_mask(cal_arr, ic_cal)

        # Kurtosis-adaptive WNS-Geo resolved independently per stratum!
        # Clean Equities (kurt ~ 6-8) stay linear; heavy-tail Crypto (kurt ~ 189-318) uses WNS-Geo!
        use_wns_eq = self._resolve_wns_geo(cal_eq)
        use_wns_cr = self._resolve_wns_geo(cal_cr)
        beta_ratio_cap = self.crypto_beta_ratio_cap  # Pre-specified BEFORE gate (no double-dip!)

        # 1. Fit full-`cal` Equities GP grid once (Equities is ~95% of Unified; reused cleanly!)
        cfg_eq_full, score_eq_full, panel_eq_full, u_eq_full, rm_eq_full = self._search_gp_grid(
            cal_eq, eval_mkt=eval_mkt, cand_grid=self._UNIFIED_GRID, use_wns_geo=use_wns_eq
        )

        # 2. Purged (1-session gap) chronological inner-`cal` split-half dominance gate for DR-GP
        #    Validates the EXACT deployed transformation (including drifts & online kappa_t)!
        bnds_all = np.asarray(cal_arr["bounds"], dtype=np.int64)
        t_all = len(bnds_all)
        dr_gp_active = False

        purge_gap = max(1, int(self.purge_sessions))
        if t_all >= 40 and (t_all // 2) + purge_gap < t_all:
            mid = t_all // 2
            cal_tr = _slice_panel_by_sessions(cal_arr, 0, mid)
            cal_va = _slice_panel_by_sessions(cal_arr, mid + purge_gap, t_all)
            ic_tr = np.asarray(cal_tr["is_crypto"], dtype=bool).reshape(-1)
            ic_va = np.asarray(cal_va["is_crypto"], dtype=bool).reshape(-1)

            if (
                bool(np.any(ic_tr))
                and bool(np.any(~ic_tr))
                and bool(np.any(ic_va))
                and bool(np.any(~ic_va))
            ):
                tr_eq, _, _ = _subset_panel_by_mask(cal_tr, ~ic_tr)
                tr_cr, _, _ = _subset_panel_by_mask(cal_tr, ic_tr)
                va_eq, va_idx_eq, va_sess_eq = _subset_panel_by_mask(cal_va, ~ic_va)
                va_cr, va_idx_cr, va_sess_cr = _subset_panel_by_mask(cal_va, ic_va)

                # Resolve WNS-Geo strictly on training prefix inside the purged gate!
                use_wns_eq_tr = self._resolve_wns_geo(tr_eq)
                use_wns_cr_tr = self._resolve_wns_geo(tr_cr)

                cfg_eq_tr, _, _, u_eq_tr, rm_eq_tr = self._search_gp_grid(
                    tr_eq,
                    eval_mkt=eval_mkt,
                    cand_grid=self._UNIFIED_GRID,
                    use_wns_geo=use_wns_eq_tr,
                )
                cfg_cr_tr, _, _, u_cr_tr, rm_cr_tr = self._search_gp_grid(
                    tr_cr,
                    eval_mkt="CRYPTO",
                    cand_grid=self._CRYPTO_GRID_24,
                    use_wns_geo=use_wns_cr_tr,
                    prior_cfg=cfg_eq_tr,
                    eb_prior_weight=0.35,
                )

                # Compare unified fallback config (cfg_eq_tr on both, w_gamma=0 on crypto) vs DR-GP
                # using exact deployed signal + EB pooled beta + drift + online kappa_t + exact cap!
                va_panel_eq = _PrecomputedCSPanel(va_eq, use_wns_geo=use_wns_eq_tr)
                va_panel_cr = _PrecomputedCSPanel(va_cr, use_wns_geo=use_wns_cr_tr)
                va_panel_uni = _PrecomputedCSPanel(cal_va, use_wns_geo=use_wns_eq_tr)

                def _pool_tr_betas(u_e: np.ndarray, u_c: np.ndarray) -> tuple[float, float]:
                    be_b = [
                        (int(r[0]), int(r[1])) for r in np.asarray(tr_eq["bounds"], dtype=np.int64)
                    ]
                    bc_b = [
                        (int(r[0]), int(r[1])) for r in np.asarray(tr_cr["bounds"], dtype=np.int64)
                    ]
                    tr_eq_inv = (
                        np.asarray(tr_eq["investable"], dtype=bool)
                        if ("investable" in tr_eq and tr_eq["investable"] is not None)
                        else None
                    )
                    tr_cr_inv = (
                        np.asarray(tr_cr["investable"], dtype=bool)
                        if ("investable" in tr_cr and tr_cr["investable"] is not None)
                        else None
                    )
                    return _pool_eb_betas(
                        u_e,
                        np.asarray(tr_eq["y"], dtype=np.float64),
                        _sanitize_vol_f64(tr_eq["vol"]),
                        be_b,
                        tr_eq_inv,
                        u_c,
                        np.asarray(tr_cr["y"], dtype=np.float64),
                        _sanitize_vol_f64(tr_cr["vol"]),
                        bc_b,
                        tr_cr_inv,
                        beta_ratio_cap,
                    )

                def _deploy_inner(
                    tr_d: Mapping[str, np.ndarray],
                    va_d: Mapping[str, np.ndarray],
                    va_pan: _PrecomputedCSPanel,
                    u_tr: np.ndarray,
                    rm_tr: np.ndarray,
                    cfg: tuple[float, float, float, float, float, float],
                    b_val: float,
                    eq_amp_map: np.ndarray | None = None,
                    va_orig_sess: Sequence[int] | None = None,
                ) -> tuple[np.ndarray, float, np.ndarray]:
                    b_tr_b = [
                        (int(r[0]), int(r[1])) for r in np.asarray(tr_d["bounds"], dtype=np.int64)
                    ]
                    tr_inv = (
                        np.asarray(tr_d["investable"], dtype=bool)
                        if ("investable" in tr_d and tr_d["investable"] is not None)
                        else None
                    )
                    sig_a = max(float(np.std(u_tr * b_val)), 1e-4)
                    xm_tr, yb_tr = self._build_causal_market_features(tr_d, rm_tr)
                    a0_f, b0_f, r1_f, br_f, _ = self._fit_drift_ridge_causal(xm_tr, yb_tr, sig_a)
                    u_va, rm_va = va_pan.transform_cs(
                        mix_rank=cfg[0],
                        alpha0=cfg[1],
                        psi_adv=cfg[2],
                        psi_vol=cfg[3],
                        deadband=cfg[4],
                        gamma_neut=cfg[5],
                    )
                    b_va_b = [
                        (int(r[0]), int(r[1])) for r in np.asarray(va_d["bounds"], dtype=np.int64)
                    ]
                    # Prior kappa den strictly over eligible investable rows (matching deploy!)
                    d_l: list[float] = []
                    for lo, hi in b_tr_b:
                        if hi - lo < 5:
                            continue
                        a_seg = u_tr[lo:hi] * b_val
                        if tr_inv is not None:
                            if int(np.count_nonzero(tr_inv[lo:hi])) < 5:
                                continue
                            a_seg = a_seg[tr_inv[lo:hi]]
                        dv = float(np.dot(a_seg, a_seg))
                        if dv > 1e-12:
                            d_l.append(dv)
                    p_den = float(np.median(d_l)) if d_l else 1e-4
                    vol_va = _sanitize_vol_f64(va_d["vol"])
                    va_inv_b = (
                        np.asarray(va_d["investable"], dtype=bool)
                        if ("investable" in va_d and va_d["investable"] is not None)
                        else None
                    )
                    k_s = self._compute_causal_kappa_series(
                        u_va * b_val,
                        np.asarray(va_d["y"], dtype=np.float64),
                        vol_va,
                        va_inv_b,
                        b_va_b,
                        p_den,
                    )
                    # Exact realized cap divided by ACTUAL deployed b_val (matching transform()!)
                    if eq_amp_map is not None and va_orig_sess is not None:
                        k_cap = np.array(
                            [
                                (beta_ratio_cap * eq_amp_map[orig_s]) / max(b_val, 1e-8)
                                for orig_s in va_orig_sess
                            ],
                            dtype=np.float64,
                        )
                        if len(k_cap) == len(k_s):
                            k_s = np.minimum(k_s, k_cap)
                    xm_va, _ = self._build_causal_market_features(va_d, rm_va)
                    mu_va = np.clip(
                        a0_f + b0_f * xm_va[:, 1] + r1_f * xm_va[:, 2] + br_f * xm_va[:, 3],
                        -0.55 * sig_a,
                        0.75 * sig_a,
                    )
                    y_h = u_va * b_val
                    for si, (lo, hi) in enumerate(b_va_b):
                        if hi > lo:
                            y_h[lo:hi] = k_s[si] * y_h[lo:hi] + mu_va[si]
                    return y_h, b_val, k_s

                cfg_cr_uni = (
                    cfg_eq_tr[0],
                    cfg_eq_tr[1],
                    cfg_eq_tr[2],
                    cfg_eq_tr[3],
                    cfg_eq_tr[4],
                    0.0,
                )
                tr_panel_cr_base = _PrecomputedCSPanel(tr_cr, use_wns_geo=use_wns_cr_tr)
                u_cr_tr_base, rm_cr_tr_base = tr_panel_cr_base.transform_cs(
                    mix_rank=cfg_cr_uni[0],
                    alpha0=cfg_cr_uni[1],
                    psi_adv=cfg_cr_uni[2],
                    psi_vol=cfg_cr_uni[3],
                    deadband=cfg_cr_uni[4],
                    gamma_neut=0.0,
                )
                b_eq_base, b_cr_base = _pool_tr_betas(u_eq_tr, u_cr_tr_base)
                b_eq_dr, b_cr_dr = _pool_tr_betas(u_eq_tr, u_cr_tr)

                yh_va_eq_base, _, k_va_eq_base = _deploy_inner(
                    tr_eq, va_eq, va_panel_eq, u_eq_tr, rm_eq_tr, cfg_eq_tr, b_eq_base
                )
                yh_va_eq_dr, _, k_va_eq_dr = _deploy_inner(
                    tr_eq, va_eq, va_panel_eq, u_eq_tr, rm_eq_tr, cfg_eq_tr, b_eq_dr
                )
                n_va_s = len(np.asarray(cal_va["bounds"], dtype=np.int64))
                eq_amp_base = np.full(n_va_s, b_eq_base, dtype=np.float64)
                eq_amp_dr = np.full(n_va_s, b_eq_dr, dtype=np.float64)
                for loc_i, orig_s in enumerate(va_sess_eq):
                    eq_amp_base[orig_s] = k_va_eq_base[loc_i] * b_eq_base
                    eq_amp_dr[orig_s] = k_va_eq_dr[loc_i] * b_eq_dr

                yh_va_cr_base, _, _ = _deploy_inner(
                    tr_cr,
                    va_cr,
                    va_panel_cr,
                    u_cr_tr_base,
                    rm_cr_tr_base,
                    cfg_cr_uni,
                    b_cr_base,
                    eq_amp_map=eq_amp_base,
                    va_orig_sess=va_sess_cr,
                )
                yh_va_cr_dr, _, _ = _deploy_inner(
                    tr_cr,
                    va_cr,
                    va_panel_cr,
                    u_cr_tr,
                    rm_cr_tr,
                    cfg_cr_tr,
                    b_cr_dr,
                    eq_amp_map=eq_amp_dr,
                    va_orig_sess=va_sess_cr,
                )

                pred_uni_base = np.empty(len(cal_va["y"]), dtype=np.float64)
                pred_uni_base[va_idx_eq] = yh_va_eq_base
                pred_uni_base[va_idx_cr] = yh_va_cr_base

                pred_uni_dr = np.empty(len(cal_va["y"]), dtype=np.float64)
                pred_uni_dr[va_idx_eq] = yh_va_eq_dr
                pred_uni_dr[va_idx_cr] = yh_va_cr_dr

                def _mk_fge(
                    p_dict: Mapping[str, np.ndarray], p_panel: _PrecomputedCSPanel, mkt: str
                ) -> _FastParetoGridEvaluator:
                    return _FastParetoGridEvaluator(
                        y=np.asarray(p_dict["y"], dtype=np.float64),
                        bounds=[
                            (int(r[0]), int(r[1]))
                            for r in np.asarray(p_dict["bounds"], dtype=np.int64)
                        ],
                        volatility=np.asarray(p_dict["vol"], dtype=np.float64),
                        liquidity=np.asarray(p_dict["adv"], dtype=np.float64),
                        aid_codes=p_panel.aid_codes,
                        n_unique=p_panel.n_unique,
                        unique_per_sess=p_panel.unique_per_sess,
                        market=mkt,
                        is_crypto=p_dict.get("is_crypto"),
                        investable=p_dict.get("investable"),
                    )

                fge_va_uni = _mk_fge(cal_va, va_panel_uni, eval_mkt)
                fge_va_cr = _mk_fge(va_cr, va_panel_cr, "CRYPTO")

                def _comp_sr(m4: tuple[float, float, float, float]) -> float:
                    return 0.60 * m4[1] + 0.40 * m4[2]

                s_uni_base = _comp_sr(fge_va_uni.score_candidate(pred_uni_base))
                s_uni_dr = _comp_sr(fge_va_uni.score_candidate(pred_uni_dr))
                s_cr_base = _comp_sr(fge_va_cr.score_candidate(yh_va_cr_base))
                s_cr_dr = _comp_sr(fge_va_cr.score_candidate(yh_va_cr_dr))

                if (s_cr_dr - s_cr_base) >= 0.15 and (s_uni_dr - s_uni_base) >= -0.05:
                    dr_gp_active = True

        # 3. Full-`cal` Crypto GP config (DR-GP if gate passed; else unified execution w/ w_gamma=0)
        cfg_eq = cfg_eq_full
        score_eq = score_eq_full
        u_eq = u_eq_full
        rm_eq = rm_eq_full

        if dr_gp_active:
            cfg_cr, score_cr, panel_cr_full, u_cr, rm_cr = self._search_gp_grid(
                cal_cr,
                eval_mkt="CRYPTO",
                cand_grid=self._CRYPTO_GRID_24,
                use_wns_geo=use_wns_cr,
                prior_cfg=cfg_eq,
                eb_prior_weight=0.35,
            )
        else:
            cfg_cr = (cfg_eq[0], cfg_eq[1], cfg_eq[2], cfg_eq[3], cfg_eq[4], 0.0)
            score_cr = score_eq
            panel_cr_full = _PrecomputedCSPanel(cal_cr, use_wns_geo=use_wns_cr)
            u_cr, rm_cr = panel_cr_full.transform_cs(
                mix_rank=cfg_cr[0],
                alpha0=cfg_cr[1],
                psi_adv=cfg_cr[2],
                psi_vol=cfg_cr[3],
                deadband=cfg_cr[4],
                gamma_neut=0.0,
            )

        # 4. A2: Shared Hierarchical Empirical-Bayes pooled slopes (exact gate/prefix/deploy parity)
        eq_y_f = np.asarray(cal_eq["y"], dtype=np.float64)
        eq_v_f = _sanitize_vol_f64(cal_eq["vol"])
        eq_b_f = [(int(r[0]), int(r[1])) for r in np.asarray(cal_eq["bounds"], dtype=np.int64)]
        eq_i_f = (
            np.asarray(cal_eq["investable"], dtype=bool)
            if ("investable" in cal_eq and cal_eq["investable"] is not None)
            else None
        )
        cr_y_f = np.asarray(cal_cr["y"], dtype=np.float64)
        cr_v_f = _sanitize_vol_f64(cal_cr["vol"])
        cr_b_f = [(int(r[0]), int(r[1])) for r in np.asarray(cal_cr["bounds"], dtype=np.int64)]
        cr_i_f = (
            np.asarray(cal_cr["investable"], dtype=bool)
            if ("investable" in cal_cr and cal_cr["investable"] is not None)
            else None
        )

        beta_eq_final, beta_cr_final = _pool_eb_betas(
            u_eq,
            eq_y_f,
            eq_v_f,
            eq_b_f,
            eq_i_f,
            u_cr,
            cr_y_f,
            cr_v_f,
            cr_b_f,
            cr_i_f,
            beta_ratio_cap,
        )

        # Strictly suffix-free mixed prefix resolver cached by original-session cutoff `max_orig`:
        # Searches GP config, WNS, causal signal & EB slopes strictly on `orig_s <= max_orig`
        # (NEVER reads full-`cal` `cfg_eq`, `u_eq`, `u_cr`, or `dr_gp_active`!).
        eq_panels_by_wns: dict[bool, _PrecomputedCSPanel] = {use_wns_eq: panel_eq_full}
        cr_panels_by_wns: dict[bool, _PrecomputedCSPanel] = {use_wns_cr: panel_cr_full}
        mixed_prefix_cache: dict[
            int, tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, float]
        ] = {}

        def _resolve_mixed_prefix(
            max_orig: int,
        ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, float]:
            cached = mixed_prefix_cache.get(max_orig)
            if cached is not None:
                return cached
            eq_cnt = sum(1 for os_i in eq_orig_sess if os_i <= max_orig)
            cr_cnt = sum(1 for os_i in cr_orig_sess if os_i <= max_orig)

            if eq_cnt > 0:
                eq_pref = _slice_panel_by_sessions(cal_eq, 0, eq_cnt)
                wns_eq_p = self._resolve_wns_geo(eq_pref)
                cfg_eq_p, _, _, _, _ = self._search_gp_grid(
                    eq_pref,
                    eval_mkt=eval_mkt,
                    cand_grid=self._UNIFIED_GRID,
                    use_wns_geo=wns_eq_p,
                )
            else:
                wns_eq_p = False
                cfg_eq_p = self._UNIFIED_GRID[0]

            pan_eq_p = eq_panels_by_wns.get(wns_eq_p)
            if pan_eq_p is None:
                pan_eq_p = _PrecomputedCSPanel(cal_eq, use_wns_geo=wns_eq_p)
                eq_panels_by_wns[wns_eq_p] = pan_eq_p
            u_eq_p, rm_eq_p = pan_eq_p.transform_cs(
                mix_rank=cfg_eq_p[0],
                alpha0=cfg_eq_p[1],
                psi_adv=cfg_eq_p[2],
                psi_vol=cfg_eq_p[3],
                deadband=cfg_eq_p[4],
                gamma_neut=cfg_eq_p[5],
            )

            if cr_cnt > 0:
                cr_pref = _slice_panel_by_sessions(cal_cr, 0, cr_cnt)
                wns_cr_p = self._resolve_wns_geo(cr_pref)
            else:
                wns_cr_p = False
            pan_cr_p = cr_panels_by_wns.get(wns_cr_p)
            if pan_cr_p is None:
                pan_cr_p = _PrecomputedCSPanel(cal_cr, use_wns_geo=wns_cr_p)
                cr_panels_by_wns[wns_cr_p] = pan_cr_p
            u_cr_p, rm_cr_p = pan_cr_p.transform_cs(
                mix_rank=cfg_eq_p[0],
                alpha0=cfg_eq_p[1],
                psi_adv=cfg_eq_p[2],
                psi_vol=cfg_eq_p[3],
                deadband=cfg_eq_p[4],
                gamma_neut=0.0,
            )

            if eq_cnt > 0 and cr_cnt > 0:
                r_eq = eq_b_f[eq_cnt - 1][1]
                r_cr = cr_b_f[cr_cnt - 1][1]
                b_e_p, b_c_p = _pool_eb_betas(
                    u_eq_p[:r_eq],
                    eq_y_f[:r_eq],
                    eq_v_f[:r_eq],
                    eq_b_f[:eq_cnt],
                    eq_i_f[:r_eq] if eq_i_f is not None else None,
                    u_cr_p[:r_cr],
                    cr_y_f[:r_cr],
                    cr_v_f[:r_cr],
                    cr_b_f[:cr_cnt],
                    cr_i_f[:r_cr] if cr_i_f is not None else None,
                    beta_ratio_cap,
                )
            elif eq_cnt > 0:
                r_eq = eq_b_f[eq_cnt - 1][1]
                tb_p, _, _, sb_p = _fit_huber_slope_session_series(
                    u_eq_p[:r_eq],
                    eq_y_f[:r_eq],
                    eq_v_f[:r_eq],
                    eq_b_f[:eq_cnt],
                    investable=eq_i_f[:r_eq] if eq_i_f is not None else None,
                )
                b_e_p = float(np.clip(tb_p * sb_p, 1e-4, max(0.025, 0.15 * sb_p / 0.02)))
                b_c_p = max(min(b_e_p, beta_ratio_cap * b_e_p), 1e-6)
            else:
                r_cr = cr_b_f[cr_cnt - 1][1]
                tb_p, _, _, sb_p = _fit_huber_slope_session_series(
                    u_cr_p[:r_cr],
                    cr_y_f[:r_cr],
                    cr_v_f[:r_cr],
                    cr_b_f[:cr_cnt],
                    investable=cr_i_f[:r_cr] if cr_i_f is not None else None,
                )
                b_c_p = float(np.clip(tb_p * sb_p, 1e-4, max(0.025, 0.15 * sb_p / 0.02)))
                b_e_p = b_c_p

            res_t = (u_eq_p, rm_eq_p, b_e_p, u_cr_p, rm_cr_p, b_c_p)
            mixed_prefix_cache[max_orig] = res_t
            return res_t

        def _prefix_signal_eq(
            end_sess_eq: int,
        ) -> tuple[np.ndarray, np.ndarray, float | None]:
            u_ep, rm_ep, b_ep, _, _, _ = _resolve_mixed_prefix(eq_orig_sess[end_sess_eq - 1])
            return u_ep, rm_ep, b_ep

        def _prefix_signal_cr(
            end_sess_cr: int,
        ) -> tuple[np.ndarray, np.ndarray, float | None]:
            _, _, _, u_cp, rm_cp, b_cp = _resolve_mixed_prefix(cr_orig_sess[end_sess_cr - 1])
            return u_cp, rm_cp, b_cp

        # 5. Fit Equities first, then Crypto with gentle EB wing shrinkage toward Equities
        sp_eq, ivap_eq, eshift_eq, diag_eq = self._fit_stratum(
            cal_eq,
            name="equities",
            use_wns_geo=use_wns_eq,
            best_cfg=cfg_eq,
            best_score=score_eq,
            best_u=u_eq,
            best_raw_means=rm_eq,
            beta_override=beta_eq_final,
            prefix_signal_fn=_prefix_signal_eq,
        )
        sp_cr, ivap_cr, eshift_cr, _ = self._fit_stratum(
            cal_cr,
            name="crypto",
            use_wns_geo=use_wns_cr,
            best_cfg=cfg_cr,
            best_score=score_cr,
            best_u=u_cr,
            best_raw_means=rm_cr,
            beta_override=beta_cr_final,
            prefix_signal_fn=_prefix_signal_cr,
            eb_c_prior=diag_eq["c_levels"],
            eb_c_weight=0.10,
        )

        self._strata["equities"] = sp_eq
        self._strata["crypto"] = sp_cr
        if ivap_eq is not None:
            self._ivap_models["equities"] = ivap_eq
        if ivap_cr is not None:
            self._ivap_models["crypto"] = ivap_cr
        self._eshift_states["equities"] = eshift_eq
        self._eshift_states["crypto"] = eshift_cr

        cr_summary = {
            "use_wns_geo": bool(sp_cr.use_wns_geo),
            "mix_rank": round(sp_cr.mix_rank, 4),
            "alpha0": round(sp_cr.alpha0, 4),
            "deadband": round(sp_cr.deadband, 4),
            "beta_cs": round(sp_cr.beta_cs, 6),
            "drift_a0": round(sp_cr.drift_a0, 6),
            "gamma_scale": round(sp_cr.gamma_scale, 5),
            "eta_conv": round(sp_cr.eta_conv, 4),
            "k_gpd": round(sp_cr.k_gpd, 2),
            "prob_mode": sp_cr.prob_mode,
            "prob_ivap_weight": round(sp_cr.prob_ivap_weight, 4),
            "platt_b": round(sp_cr.platt_b, 6),
        }
        self.params_ = self._to_public_params(
            sp_eq,
            is_stratified=True,
            dr_gp_active=dr_gp_active,
            crypto_beta_ratio_cap=beta_ratio_cap,
            crypto_summary=cr_summary,
        )
        return self

    def _to_public_params(
        self,
        sp: _StratumParams,
        *,
        is_stratified: bool,
        dr_gp_active: bool,
        crypto_beta_ratio_cap: float,
        crypto_summary: dict[str, Any] | None = None,
    ) -> ParetoAlignerParams:
        return ParetoAlignerParams(
            mix_rank=sp.mix_rank,
            alpha0=sp.alpha0,
            psi_adv=sp.psi_adv,
            psi_vol=sp.psi_vol,
            deadband=sp.deadband,
            gamma_neut=sp.gamma_neut,
            beta_cs=sp.beta_cs,
            sigma_alpha_cal=sp.sigma_alpha_cal,
            drift_a0=sp.drift_a0,
            drift_b0=sp.drift_b0,
            drift_theta_ret1=sp.drift_theta_ret1,
            drift_theta_breadth=sp.drift_theta_breadth,
            drift_mode=sp.drift_mode,
            gamma_scale=sp.gamma_scale,
            q_beta=sp.q_beta,
            c_levels=sp.c_levels,
            pid_kp=sp.pid_kp,
            pid_ki=sp.pid_ki,
            platt_a=sp.platt_a,
            platt_b=sp.platt_b,
            platt_z_mean=sp.platt_z_mean,
            platt_z_std=sp.platt_z_std,
            cal_selection_score=sp.cal_selection_score,
            prob_mode=sp.prob_mode,
            prob_native_weight=sp.prob_native_weight,
            platt_snr_a=sp.platt_snr_a,
            platt_snr_b=sp.platt_snr_b,
            platt_snr_z_mean=sp.platt_snr_z_mean,
            platt_snr_z_std=sp.platt_snr_z_std,
            platt_nat_a=sp.platt_nat_a,
            platt_nat_b=sp.platt_nat_b,
            platt_nat_z_mean=sp.platt_nat_z_mean,
            platt_nat_z_std=sp.platt_nat_z_std,
            use_iqr_hybrid=sp.use_iqr_hybrid,
            use_wns_geo=sp.use_wns_geo,
            is_stratified=is_stratified,
            dr_gp_active=dr_gp_active,
            crypto_beta_ratio_cap=crypto_beta_ratio_cap,
            eta_conv=sp.eta_conv,
            k_gpd=sp.k_gpd,
            use_iso_q50=sp.use_iso_q50,
            use_var_target=sp.use_var_target,
            prob_ivap_weight=sp.prob_ivap_weight,
            prob_ivap_w_reg=sp.prob_ivap_w_reg,
            eshift_enabled=self.enable_eshift,
            quantile_levels=QUANTILE_LEVELS_9,
            crypto_summary=crypto_summary or {},
        )

    def transform(
        self,
        arr: Mapping[str, np.ndarray],
        *,
        use_online_pid: bool = True,
    ) -> dict[str, np.ndarray]:
        """Apply frozen `cal` params + strictly matured online kappa/PID/E-Shift (0 lookahead)."""
        if self.params_ is None:
            raise RuntimeError("ParetoConformalPostTrainingAligner must be fitted on `cal` first.")
        _validate_input_quantile_levels(arr, require_quantile_levels=self.require_quantile_levels)
        p = self.params_
        n_rows = len(np.asarray(arr["pred"]))
        _extract_validated_bounds(arr, n_rows)

        if p.is_stratified and "equities" in self._strata and "crypto" in self._strata:
            has_ic = (
                "is_crypto" in arr
                and arr["is_crypto"] is not None
                and np.asarray(arr["is_crypto"]).reshape(-1).shape[0] == n_rows
            )
            if has_ic:
                ic = np.asarray(arr["is_crypto"], dtype=bool).reshape(-1)
                y_hat = np.zeros(n_rows, dtype=np.float64)
                q_out = np.zeros((n_rows, 9), dtype=np.float64)
                prob_up = np.full(n_rows, 0.5, dtype=np.float64)
                sp_eq = self._strata["equities"]
                sp_cr = self._strata["crypto"]
                n_orig_s = len(np.asarray(arr["bounds"], dtype=np.int64))
                eq_amp_by_s = np.full(n_orig_s, sp_eq.beta_cs, dtype=np.float64)

                if bool(np.any(~ic)):
                    sub_eq, idx_eq, orig_s_eq = _subset_panel_by_mask(arr, ~ic)
                    yh_e, q_e, pr_e, k_e = self._transform_stratum(
                        sub_eq,
                        sp_eq,
                        ivap=self._ivap_models.get("equities"),
                        eshift=self._eshift_states.get("equities"),
                        use_online_pid=use_online_pid,
                    )
                    y_hat[idx_eq] = yh_e
                    q_out[idx_eq] = q_e
                    prob_up[idx_eq] = pr_e
                    for loc_i, orig_s in enumerate(orig_s_eq):
                        eq_amp_by_s[orig_s] = k_e[loc_i] * sp_eq.beta_cs

                if bool(np.any(ic)):
                    sub_cr, idx_cr, orig_s_cr = _subset_panel_by_mask(arr, ic)
                    # Realized cross-class ratio cap: kappa_cr*beta_cr <= cap*kappa_eq*beta_eq
                    k_cap_cr = np.array(
                        [
                            (p.crypto_beta_ratio_cap * eq_amp_by_s[orig_s])
                            / max(sp_cr.beta_cs, 1e-8)
                            for orig_s in orig_s_cr
                        ],
                        dtype=np.float64,
                    )
                    yh_c, q_c, pr_c, _ = self._transform_stratum(
                        sub_cr,
                        sp_cr,
                        ivap=self._ivap_models.get("crypto"),
                        eshift=self._eshift_states.get("crypto"),
                        use_online_pid=use_online_pid,
                        kappa_cap_series=k_cap_cr,
                    )
                    y_hat[idx_cr] = yh_c
                    q_out[idx_cr] = q_c
                    prob_up[idx_cr] = pr_c

                out = {k: np.asarray(v) for k, v in arr.items()}
                out["pred"] = y_hat.astype(np.float32)
                out["q"] = q_out.astype(np.float32)
                out["prob_up"] = np.clip(prob_up, 1e-6, 1.0 - 1e-6).astype(np.float32)
                out["quantile_levels"] = np.asarray(QUANTILE_LEVELS_9, dtype=np.float32)
                return out

        sp = self._strata.get("unified") or self._strata["equities"]
        key = "unified" if "unified" in self._strata else "equities"
        y_hat, q_out, prob_up, _ = self._transform_stratum(
            arr,
            sp,
            ivap=self._ivap_models.get(key),
            eshift=self._eshift_states.get(key),
            use_online_pid=use_online_pid,
            q_beta_override=p.q_beta,
            use_iqr_hybrid_override=p.use_iqr_hybrid,
        )
        out = {k: np.asarray(v) for k, v in arr.items()}
        out["pred"] = y_hat.astype(np.float32)
        out["q"] = q_out.astype(np.float32)
        out["prob_up"] = np.clip(prob_up, 1e-6, 1.0 - 1e-6).astype(np.float32)
        out["quantile_levels"] = np.asarray(QUANTILE_LEVELS_9, dtype=np.float32)
        return out


# =============================================================================
# A6: O-GP-Stack (`GPAlphaDecayEnsembleStacker` V14)
# =============================================================================


def _project_to_simplex_with_floor(v: np.ndarray, floor_vec: np.ndarray) -> np.ndarray:
    """Exact overflow-safe Euclidean projection onto `{w : sum(w) = 1, w >= floor_vec}`."""
    fl = np.maximum(np.asarray(floor_vec, dtype=np.float64), 0.0)
    # Exact compensated remainder (avoids 1.0 - sum(fl) cancellation for 2^-54 slacks!)
    rem = math.fsum([1.0, *(-float(x) for x in fl)])
    if rem <= 0.0:
        s = math.fsum(float(x) for x in fl)
        return fl / s if s > 0.0 else np.full_like(fl, 1.0 / len(fl))
    v_arr = np.asarray(v, dtype=np.float64)
    # Shift v by max(v) BEFORE subtracting floor_vec: mathematically invariant under
    # constant shifts and prevents catastrophic cancellation on `[1e16, 1e16]` with floors
    # `[0.25, 0.0]` (where `1e16 - 0.25 == 1e16` would otherwise erase the floor!).
    v_s = v_arr - float(np.max(v_arr))
    u = v_s - fl
    u = np.where(np.isfinite(u), u, -1e300)
    u = u - float(np.max(u))
    u_sorted = np.sort(u)[::-1]
    cssv = np.cumsum(u_sorted) - rem
    ind = np.arange(1, len(u) + 1, dtype=np.float64)
    cond = u_sorted - cssv / ind > 0.0
    rho = int(np.flatnonzero(cond)[-1]) if np.any(cond) else 0
    theta = cssv[rho] / float(rho + 1)
    z = np.maximum(u - theta, 0.0)
    z_sum = float(np.sum(z))
    if z_sum > 0.0:
        z *= rem / z_sum
    else:
        z = np.full_like(u, rem / len(u))
    return fl + z


def _simplex_kkt_residual(grad_w: np.ndarray, w_vec: np.ndarray, floor_vec: np.ndarray) -> float:
    """Exact KKT stationarity + Frank-Wolfe duality gap on `{w >= floor_vec, sum(w) = 1}`."""
    g = np.asarray(grad_w, dtype=np.float64).reshape(-1)
    w = np.asarray(w_vec, dtype=np.float64).reshape(-1)
    fl = np.maximum(np.asarray(floor_vec, dtype=np.float64).reshape(-1), 0.0)
    if len(w) == 0:
        return 0.0
    # Compute per-coordinate slack & exact compensated remainder directly (ZERO 1 - sum(fl) cancel!)
    slack = np.maximum(w - fl, 0.0)
    rem_fsum = max(math.fsum([1.0, *(-float(x) for x in fl)]), 0.0)
    slack_sum = math.fsum(float(x) for x in slack)
    rem_eff = max(rem_fsum, slack_sum)
    if rem_eff <= 0.0:
        return 0.0
    # Exact feasible Frank-Wolfe gap: sum_{i: slack_i > 0} (w_i - fl_i) * (g_i - min_j g_j).
    # Skipping zero-slack coordinates avoids `0.0 * inf = NaN` when `g` spans `[-1e308, 1e308]`.
    g_min = float(np.min(g))
    fw_terms = [
        float(si) * float(gi - g_min) for si, gi in zip(slack, g, strict=True) if float(si) > 0.0
    ]
    fw_gap = float(math.fsum(fw_terms)) if fw_terms else 0.0
    # Scale-relative active-set tolerance: never falsely skips tiny positive slacks (< 1e-12)!
    tol_slack = min(1e-12, 1e-3 * rem_eff)
    interior = slack > tol_slack
    if not np.any(interior):
        interior = slack > 0.0
    if not np.any(interior):
        return max(fw_gap, 0.0)
    mu_kkt = float(np.mean(g[interior]))
    kkt_int = float(np.max(np.abs(g[interior] - mu_kkt)))
    with np.errstate(over="ignore"):
        kkt_bnd = (
            float(np.max(np.maximum(mu_kkt - g[~interior], 0.0))) if np.any(~interior) else 0.0
        )
    return max(kkt_int, kkt_bnd, max(fw_gap, 0.0))


def _chen_oas_and_cc_covariance(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Cancellation-free Chen et al. (2010) OAS + Constant-Correlation (+ NL shrinkage M>=30)."""
    r = np.asarray(returns, dtype=np.float64)
    t_obs, m = r.shape
    if m == 1:
        rc1 = r[:, 0] - np.mean(r[:, 0])
        sc1 = float(np.max(np.abs(rc1))) if rc1.size > 0 else 0.0
        if math.isfinite(sc1) and sc1 > 0.0:
            v1_u = float(np.mean((rc1 / sc1) ** 2))
            v1 = v1_u * sc1 * sc1 if sc1 <= 1e150 else 1e300
        else:
            v1 = 0.0
        return np.array([[max(v1, 1e-10)]], dtype=np.float64), 0.0

    rc = r - np.mean(r, axis=0, keepdims=True)
    r_scale = float(np.max(np.abs(rc))) if rc.size > 0 else 0.0
    if not math.isfinite(r_scale) or r_scale == 0.0:
        return 1e-30 * np.eye(m, dtype=np.float64), 1.0

    rc_u = rc / r_scale
    s_emp_u = (rc_u.T @ rc_u) / float(max(t_obs, 1))
    s_emp_u = 0.5 * (s_emp_u + s_emp_u.T)

    # 1. Exact scale-invariant cancellation-free Chen et al. (2010) OAS via ||S - mu * I||_F^2!
    tr_s_u = float(np.trace(s_emp_u))
    mu_u = tr_s_u / float(m)
    s_dev_u = s_emp_u - mu_u * np.eye(m, dtype=np.float64)
    f_norm2_u = float(np.sum(s_dev_u * s_dev_u))
    tr_s2_u = float(np.sum(s_emp_u * s_emp_u))
    num_oas = (1.0 - 2.0 / float(m)) * tr_s2_u + tr_s_u * tr_s_u
    den_oas = (float(t_obs) + 1.0 - 2.0 / float(m)) * f_norm2_u
    if f_norm2_u > 1e-24 * tr_s_u * tr_s_u and den_oas > 0.0:
        rho_oas = float(np.clip(num_oas / den_oas, 0.0, 1.0))
    else:
        rho_oas = 1.0
    sigma_oas_u = (1.0 - rho_oas) * s_emp_u + rho_oas * mu_u * np.eye(m, dtype=np.float64)

    # 2. Constant-Correlation Shrinkage Target: average r_bar ONLY over non-degenerate pairs!
    raw_diag_u = np.diag(s_emp_u)
    non_degen = raw_diag_u > 1e-30
    diag_floor_u = max(1e-30, 1e-18 * max(mu_u, 0.0))
    diag_s_u = np.maximum(raw_diag_u, diag_floor_u)
    sd_u = np.sqrt(diag_s_u)
    corr = s_emp_u / np.outer(sd_u, sd_u)
    off_mask = (~np.eye(m, dtype=bool)) & np.outer(non_degen, non_degen)
    r_bar = float(np.mean(corr[off_mask])) if np.any(off_mask) else 0.0
    r_bar = float(np.clip(r_bar, -0.5 / max(m - 1, 1), 0.99))
    f_cc_u = r_bar * np.outer(sd_u, sd_u)
    np.fill_diagonal(f_cc_u, diag_s_u)
    rho_cc = float(np.clip(0.5 * rho_oas + 0.15, 0.05, 0.85))
    sigma_cc_u = (1.0 - rho_cc) * s_emp_u + rho_cc * f_cc_u

    sigma_u = 0.5 * sigma_oas_u + 0.5 * sigma_cc_u

    if m >= 30 and t_obs > 5:
        evals, evecs = np.linalg.eigh(s_emp_u)
        evals = np.maximum(evals, diag_floor_u)
        q_rat = float(m) / float(max(t_obs, 1))
        h_bw = max(min(q_rat, 1.0) * (float(t_obs) ** (-0.35)), 0.05)
        d_shrunk = np.empty_like(evals)
        for i in range(m):
            li = evals[i]
            diff = evals - li
            w_h = diff / (diff * diff + (h_bw * li) ** 2)
            w_h[i] = 0.0
            hilb = float(np.mean(w_h))
            denom = (1.0 - q_rat - q_rat * li * hilb) ** 2 + (math.pi * q_rat * li * h_bw) ** 2
            d_shrunk[i] = max(li / max(denom, 0.25), diag_floor_u)
        d_shrunk *= tr_s_u / max(float(np.sum(d_shrunk)), diag_floor_u)
        sigma_nl_u = (evecs * d_shrunk[None, :]) @ evecs.T
        sigma_u = 0.5 * sigma_u + 0.5 * (0.5 * (sigma_nl_u + sigma_nl_u.T))

    # Rescale back to return^2 units, guarded strictly against FP64 overflow at r_scale > 1e150
    max_abs_u = float(np.max(np.abs(sigma_u)))
    if r_scale <= 1e150:
        scale2 = r_scale * r_scale
    else:
        scale2 = 1e300 / max(max_abs_u, 1.0)
    sigma = sigma_u * scale2
    floor_eig = max(1e-30, 1e-6 * max(mu_u * scale2, 0.0))
    sigma = 0.5 * (sigma + sigma.T) + floor_eig * np.eye(m, dtype=np.float64)
    return sigma, rho_oas


def _infer_model_family(name: str) -> str:
    """Infer architecture family prefix for Family-Hierarchical Risk-Parity floor."""
    u = str(name).strip().upper()
    for prefix in ("V12_5", "V12_6", "V12_7", "V12.5", "V12.6", "V12.7", "OMNI", "3MEM", "RIVAL"):
        if u.startswith(prefix) or f"__{prefix}" in u:
            return prefix.replace(".", "_")
    parts = [p for p in u.replace("-", "_").split("_") if p]
    if len(parts) >= 2 and parts[0].startswith("F") and parts[0][1:].isdigit():
        return parts[0]
    return parts[0] if parts else "DEFAULT"


def _family_hrp_floor_weights(names: Sequence[str], vols: np.ndarray) -> np.ndarray:
    """Allocate risk-parity floor hierarchically across model families, then within each family."""
    m = len(names)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    inv_v = 1.0 / np.maximum(np.asarray(vols, dtype=np.float64), 1e-6)
    fam_groups: dict[str, list[int]] = {}
    for idx, nm in enumerate(names):
        fam = _infer_model_family(nm)
        fam_groups.setdefault(fam, []).append(idx)

    fam_names = sorted(fam_groups.keys())
    fam_w_raw = np.empty(len(fam_names), dtype=np.float64)
    for fi, fam in enumerate(fam_names):
        idxs = fam_groups[fam]
        fam_w_raw[fi] = 1.0 / max(float(np.mean(vols[idxs])), 1e-6)
    fam_w = fam_w_raw / max(float(np.sum(fam_w_raw)), 1e-12)

    w_hrp = np.zeros(m, dtype=np.float64)
    for fi, fam in enumerate(fam_names):
        idxs = fam_groups[fam]
        sub_iv = inv_v[idxs]
        sub_w = sub_iv / max(float(np.sum(sub_iv)), 1e-12)
        w_hrp[idxs] = fam_w[fi] * sub_w
    s_tot = float(np.sum(w_hrp))
    return w_hrp / s_tot if s_tot > 0.0 else np.full(m, 1.0 / float(m), dtype=np.float64)


class GPAlphaDecayEnsembleStacker:
    """A6 `O-GP-Stack`: OAS+CC + Simplex QP (KKT checked) + Union-Exit Turnover Netting + HRP.

    Deploys the EXACT scale-invariant holdings transformation fitted by the QP so
    rescaling any single member's raw forecast by `100x` leaves blended holdings invariant!
    """

    def __init__(
        self,
        *,
        market: str = "US",
        risk_parity_floor: float = 0.20,
        neutralize_exp: bool = True,
        turnover_netting_lambda: float = 0.50,
        require_quantile_levels: bool = False,
    ) -> None:
        self.market = str(market).upper()
        self.risk_parity_floor = float(np.clip(risk_parity_floor, 0.0, 1.0))
        self.neutralize_exp = bool(neutralize_exp)
        self.turnover_netting_lambda = float(max(turnover_netting_lambda, 0.0))
        self.require_quantile_levels = bool(require_quantile_levels)
        self.weights_: dict[str, float] = {}
        self.q_weights_: dict[str, float] = {}
        self.prob_weights_: dict[str, float] = {}
        self.diagnostics_: dict[str, Any] = {}

    def _transform_member_holdings(
        self,
        arr: Mapping[str, np.ndarray],
        bounds: Sequence[tuple[int, int]],
    ) -> np.ndarray:
        """Exact scale-invariant per-session investable zero-mean unit-L1 holdings transform."""
        pred_raw = np.nan_to_num(
            np.asarray(arr["pred"], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        pred = pred_raw
        if self.neutralize_exp and "exp" in arr and arr["exp"] is not None:
            exp_a = np.asarray(arr["exp"], dtype=np.float64)
            if exp_a.ndim == 2 and exp_a.shape[0] == len(pred_raw):
                pred = _neutralize_sessions_fast(
                    pred_raw, exp_a, bounds, ridge_lambda=1.0, gamma=1.0
                )
                pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
        inv_arr = (
            np.asarray(arr["investable"], dtype=bool).reshape(-1)
            if ("investable" in arr and arr["investable"] is not None)
            else None
        )

        def _zero_mean_unit_l1(raw_seg: np.ndarray, post_seg: np.ndarray) -> np.ndarray | None:
            if len(post_seg) < 2:
                return None
            raw_max = float(np.max(np.abs(raw_seg)))
            if not math.isfinite(raw_max) or raw_max == 0.0:
                return None
            # Pre-neutralization flatness guard: constant raw forecasts ALWAYS stay flat 0!
            if float(np.ptp(raw_seg)) <= 1e-12 * raw_max:
                return None
            post_max = float(np.max(np.abs(post_seg)))
            ref_scale = max(raw_max, post_max)
            if not math.isfinite(ref_scale) or ref_scale == 0.0:
                return None
            # Post-neutralization flatness guard against pre-neutralization scale!
            if float(np.ptp(post_seg)) <= 1e-12 * ref_scale:
                return None
            z = post_seg - float(np.mean(post_seg))
            m_abs = float(np.max(np.abs(z)))
            if m_abs <= 1e-12 * ref_scale or not math.isfinite(m_abs):
                return None
            zn = z / m_abs
            sa = float(np.sum(np.abs(zn)))
            if sa > 0.0 and math.isfinite(sa):
                return zn / sa
            return None

        wt_all = np.zeros(len(pred), dtype=np.float64)
        for lo, hi in bounds:
            if hi <= lo:
                continue
            rs = pred_raw[lo:hi]
            ps = pred[lo:hi]
            if inv_arr is not None:
                inv_s = inv_arr[lo:hi]
                if np.any(inv_s):
                    w_seg = _zero_mean_unit_l1(rs[inv_s], ps[inv_s])
                    if w_seg is not None:
                        wt_all[lo:hi][inv_s] = w_seg
            else:
                w_seg = _zero_mean_unit_l1(rs, ps)
                if w_seg is not None:
                    wt_all[lo:hi] = w_seg
        return wt_all

    def _model_session_weights_and_net_series(
        self,
        arr: Mapping[str, np.ndarray],
        *,
        eval_mkt: str,
        codes: np.ndarray,
        n_unique: int,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[int, float]], list[dict[int, float]], float]:
        """Compute exact investable + per-class (`is_crypto`) net PnL, union-exit `dw` & phi."""
        from mars_titan.evaluation.granular_evaluator import (
            MARKET_COST_PROFILES,
            get_market_cost_profile,
        )

        y = np.asarray(arr["y"], dtype=np.float64)
        bounds = [(int(r[0]), int(r[1])) for r in np.asarray(arr["bounds"], dtype=np.int64)]
        wt_all = self._transform_member_holdings(arr, bounds)

        vol_raw = np.nan_to_num(
            np.asarray(arr["vol"], dtype=np.float64), nan=0.02, posinf=0.25, neginf=1e-4
        )
        if len(vol_raw) > 0 and (float(np.min(vol_raw)) < 0.0 or float(np.median(vol_raw)) > 0.25):
            vol = 0.02 * np.exp(0.5 * np.clip(vol_raw, -3.0, 3.0))
        else:
            vol = np.clip(vol_raw, 0.003, 0.25)
        adv = np.maximum(_normalize_adv_usd_fast(arr.get("adv"), len(y)), 1e4)
        ic_arr = (
            np.asarray(arr["is_crypto"], dtype=bool).reshape(-1)
            if ("is_crypto" in arr and arr["is_crypto"] is not None)
            else None
        )

        prof = get_market_cost_profile(eval_mkt)
        cr_prof = MARKET_COST_PROFILES["CRYPTO"]
        sp_base = float(prof["spread_bps"]) * 1e-4
        eta_base = float(prof["impact_eta"])
        aum_usd = float(prof["aum_musd"]) * 1e6
        st_base = (float(prof["stamp_bps"]) * 1e-4) if eval_mkt == "CN" else 0.0
        lock_slip = (float(prof["limit_lock_slip_bps"]) * 1e-4) if eval_mkt == "CN" else 0.0
        lock_thr = float(prof["limit_lock_thr"])
        cr_sp = float(cr_prof["spread_bps"]) * 1e-4
        cr_eta = float(cr_prof["impact_eta"])

        t_len = len(bounds)
        net1 = np.zeros(t_len, dtype=np.float64)
        net2 = np.zeros(t_len, dtype=np.float64)
        dw_union_maps: list[dict[int, float]] = []
        cr_union_maps: list[dict[int, float]] = []

        prev_w = np.zeros(max(n_unique, 1), dtype=np.float64)
        prev_sp = np.full(max(n_unique, 1), sp_base, dtype=np.float64)
        prev_st = np.full(max(n_unique, 1), st_base, dtype=np.float64)
        prev_eta_vol = np.full(max(n_unique, 1), eta_base * 0.02, dtype=np.float64)
        prev_aoa = np.full(max(n_unique, 1), aum_usd / 1e7, dtype=np.float64)
        prev_codes = np.empty(0, dtype=np.int64)
        cur_flag = np.zeros(max(n_unique, 1), dtype=bool)

        sig_hist: list[dict[int, float]] = []
        rhos: dict[int, list[float]] = {1: [], 2: [], 5: []}

        for s_idx, (lo, hi) in enumerate(bounds):
            n = hi - lo
            if n <= 0:
                # Empty session MUST liquidate all prior holdings into trade map & reset prev_w!
                dw_empty: dict[int, float] = {}
                cr_empty: dict[int, float] = {}
                c_liq = 0.0
                if len(prev_codes) > 0:
                    ex_u = np.unique(prev_codes)
                    ex_w = prev_w[ex_u]
                    ex_dw = np.abs(ex_w)
                    ex_part = np.clip(ex_dw * prev_aoa[ex_u], 0.0, 1.0)
                    c_liq_sp = float(np.sum(ex_dw * prev_sp[ex_u]))
                    c_liq_st = (
                        float(np.sum(np.maximum(ex_w, 0.0) * prev_st[ex_u]))
                        if st_base > 0.0
                        else 0.0
                    )
                    c_liq_imp = float(np.sum(ex_dw * prev_eta_vol[ex_u] * np.sqrt(ex_part)))
                    c_liq = c_liq_sp + c_liq_st + c_liq_imp
                    n_prev = max(len(ex_u), 1)
                    for ec_i, ew_i in zip(ex_u.tolist(), ex_w.tolist(), strict=True):
                        if ew_i != 0.0:
                            dw_empty[int(ec_i)] = -float(ew_i)
                            cr_empty[int(ec_i)] = float(
                                prev_sp[ec_i]
                                + 0.5 * prev_st[ec_i]
                                + prev_eta_vol[ec_i]
                                * math.sqrt(min(prev_aoa[ec_i] / float(n_prev), 1.0))
                            )
                    prev_w[ex_u] = 0.0
                    prev_codes = np.empty(0, dtype=np.int64)
                net1[s_idx] = -c_liq
                net2[s_idx] = -2.0 * c_liq
                dw_union_maps.append(dw_empty)
                cr_union_maps.append(cr_empty)
                # Empty session still advances the lag clock so adjacent non-empty sessions do not
                # falsely correlate at lag-1 across a gap!
                sig_hist.append({})
                if len(sig_hist) > 6:
                    sig_hist.pop(0)
                continue
            wt = wt_all[lo:hi]
            ys = y[lo:hi]
            vs = vol[lo:hi]
            ads = adv[lo:hi]
            cs = codes[lo:hi]

            if ic_arr is not None:
                ic_s = ic_arr[lo:hi]
                sp_s = np.where(ic_s, cr_sp, sp_base)
                eta_s = np.where(ic_s, cr_eta, eta_base)
                st_s = np.where(ic_s, 0.0, st_base)
                locked_s = (np.abs(ys) >= lock_thr) & (~ic_s) if eval_mkt == "CN" else None
            else:
                sp_s = np.full(n, sp_base, dtype=np.float64)
                eta_s = np.full(n, eta_base, dtype=np.float64)
                st_s = np.full(n, st_base, dtype=np.float64)
                locked_s = (np.abs(ys) >= lock_thr) if eval_mkt == "CN" else None

            aoa_s = aum_usd / ads
            # Aggregate positions by unique asset code (SUM on duplicate IDs within a session!)
            uniq_cs, inv_u = np.unique(cs, return_inverse=True)
            if len(uniq_cs) == n:
                u_codes = cs
                u_wt = wt
                u_sp = sp_s
                u_eta = eta_s
                u_st = st_s
                u_vs = vs
                u_aoa = aoa_s
                u_locked = locked_s
            else:
                u_codes = uniq_cs
                u_cnt = np.maximum(np.bincount(inv_u, minlength=len(uniq_cs)), 1).astype(np.float64)
                u_wt = np.bincount(inv_u, weights=wt, minlength=len(uniq_cs))
                u_sp = np.bincount(inv_u, weights=sp_s, minlength=len(uniq_cs)) / u_cnt
                u_eta = np.bincount(inv_u, weights=eta_s, minlength=len(uniq_cs)) / u_cnt
                u_st = np.bincount(inv_u, weights=st_s, minlength=len(uniq_cs)) / u_cnt
                u_vs = np.bincount(inv_u, weights=vs, minlength=len(uniq_cs)) / u_cnt
                u_aoa = np.bincount(inv_u, weights=aoa_s, minlength=len(uniq_cs)) / u_cnt
                u_locked = (
                    (
                        np.bincount(
                            inv_u, weights=locked_s.astype(np.float64), minlength=len(uniq_cs)
                        )
                        > 0.0
                    )
                    if locked_s is not None
                    else None
                )
            n_u = len(u_codes)

            w_prev_al = prev_w[u_codes]
            dw_signed = u_wt - w_prev_al
            dw_abs = np.abs(dw_signed)
            part = np.clip(dw_abs * u_aoa, 0.0, 1.0)
            c_spread = float(np.sum(dw_abs * u_sp))
            c_stamp = (
                float(np.sum(np.maximum(w_prev_al - u_wt, 0.0) * u_st)) if st_base > 0.0 else 0.0
            )
            c_lock = (
                float(np.sum(dw_abs[u_locked])) * lock_slip
                if (u_locked is not None and lock_slip > 0.0)
                else 0.0
            )
            c_imp = float(np.sum(dw_abs * u_eta * u_vs * np.sqrt(part)))

            # Union of active + exited IDs with exact full liquidation cost (spread+stamp+impact)
            dw_map: dict[int, float] = {}
            cr_map: dict[int, float] = {}
            for k_i in range(n_u):
                c_code = int(u_codes[k_i])
                dw_v = float(dw_signed[k_i])
                if dw_v != 0.0:
                    dw_map[c_code] = dw_v
                    cr_map[c_code] = float(
                        u_sp[k_i]
                        + 0.5 * u_st[k_i]
                        + u_eta[k_i]
                        * u_vs[k_i]
                        * math.sqrt(min(max(u_aoa[k_i] / max(n_u, 1), 0.0), 1.0))
                    )

            c_ex_tot = 0.0
            if len(prev_codes) > 0:
                cur_flag[u_codes] = True
                ex_mask = ~cur_flag[prev_codes]
                if np.any(ex_mask):
                    ex_c = prev_codes[ex_mask]
                    ex_w = prev_w[ex_c]
                    ex_dw = np.abs(ex_w)
                    ex_part = np.clip(ex_dw * prev_aoa[ex_c], 0.0, 1.0)
                    c_ex_sp = float(np.sum(ex_dw * prev_sp[ex_c]))
                    c_ex_st = (
                        float(np.sum(np.maximum(ex_w, 0.0) * prev_st[ex_c]))
                        if st_base > 0.0
                        else 0.0
                    )
                    c_ex_imp = float(np.sum(ex_dw * prev_eta_vol[ex_c] * np.sqrt(ex_part)))
                    c_ex_tot = c_ex_sp + c_ex_st + c_ex_imp
                    for ec_i, ew_i in zip(ex_c.tolist(), ex_w.tolist(), strict=True):
                        if ew_i != 0.0:
                            dw_map[int(ec_i)] = -float(ew_i)  # Signed liquidation trade!
                            cr_map[int(ec_i)] = float(
                                prev_sp[ec_i]
                                + 0.5 * prev_st[ec_i]
                                + prev_eta_vol[ec_i]
                                * math.sqrt(min(prev_aoa[ec_i] / max(n_u, 1), 1.0))
                            )
                    prev_w[ex_c] = 0.0
                cur_flag[u_codes] = False

            prev_w[u_codes] = u_wt
            prev_sp[u_codes] = u_sp
            prev_st[u_codes] = u_st
            prev_eta_vol[u_codes] = u_eta * u_vs
            prev_aoa[u_codes] = u_aoa
            prev_codes = u_codes

            gross = float(np.dot(wt, ys))
            cost_tot = c_spread + c_stamp + c_lock + c_imp + c_ex_tot
            net1[s_idx] = gross - cost_tot
            net2[s_idx] = gross - 2.0 * cost_tot
            dw_union_maps.append(dw_map)
            cr_union_maps.append(cr_map)

            # Compute GP decay strictly from duplicate-aggregated `(u_codes, u_wt)` so swapping
            # duplicate row order NEVER changes lag correlations or `phi_multi`!
            sd_w = float(np.std(u_wt))
            if sd_w > 1e-12:
                wz = (u_wt - float(np.mean(u_wt))) / sd_w
                cur_map = {
                    int(c_i): float(z_i)
                    for c_i, z_i in zip(u_codes.tolist(), wz.tolist(), strict=True)
                }
                for lag in (1, 2, 5):
                    if len(sig_hist) >= lag:
                        old_map = sig_hist[-lag]
                        common = [k for k in cur_map if k in old_map]
                        if len(common) >= 10:
                            a_v = np.array([cur_map[k] for k in common], dtype=np.float64)
                            b_v = np.array([old_map[k] for k in common], dtype=np.float64)
                            if float(np.std(a_v)) > 1e-8 and float(np.std(b_v)) > 1e-8:
                                rhos[lag].append(float(np.corrcoef(a_v, b_v)[0, 1]))
                sig_hist.append(cur_map)
            else:
                sig_hist.append({})
            if len(sig_hist) > 6:
                sig_hist.pop(0)

        r1 = float(np.clip(np.mean(rhos[1]), 0.0, 0.99)) if rhos[1] else 0.5
        r2 = float(np.clip(np.mean(rhos[2]), 0.0, 0.99)) if rhos[2] else r1 * r1
        r5 = float(np.clip(np.mean(rhos[5]), 0.0, 0.99)) if rhos[5] else r1**5
        phi_multi = (
            0.50 * (1.0 - r1)
            + 0.30 * (1.0 - (max(r2, 1e-6) ** 0.5))
            + 0.20 * (1.0 - (max(r5, 1e-6) ** 0.2))
        )
        return net1, net2, dw_union_maps, cr_union_maps, float(np.clip(phi_multi, 0.01, 1.0))

    @staticmethod
    def _fit_simplex_crps_weights(
        q_list: list[np.ndarray],
        y: np.ndarray,
        prior_w: np.ndarray,
    ) -> np.ndarray:
        """A6: Decoupled convex simplex optimization minimizing `cal` discrete CRPS."""
        m = len(q_list)
        if m == 1:
            return np.array([1.0], dtype=np.float64)
        n = len(y)
        step = max(1, n // 120000)
        ys = y[::step]
        qs = [_clean_and_sort_q9(q[::step]) for q in q_list]
        l2_reg = 1e-4

        def _obj(w: np.ndarray) -> float:
            q_bl = np.zeros_like(qs[0])
            for wi, qi in zip(w, qs, strict=True):
                q_bl += wi * qi
            return _pinball_crps_fast(q_bl, ys, already_sorted=True) + l2_reg * float(
                np.sum((w - prior_w) ** 2)
            )

        res = minimize(
            _obj,
            prior_w.copy(),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            options={"maxiter": 60, "ftol": 1e-9},
        )
        w_opt = res.x if (res.success and np.all(np.isfinite(res.x))) else prior_w
        return _project_to_simplex_with_floor(w_opt, np.zeros(m, dtype=np.float64))

    @staticmethod
    def _fit_simplex_prob_weights(
        p_list: list[np.ndarray],
        y_bin: np.ndarray,
        prior_w: np.ndarray,
    ) -> np.ndarray:
        """A6: Decoupled convex simplex optimization minimizing `cal` LogLoss + 2 * Brier."""
        m = len(p_list)
        if m == 1:
            return np.array([1.0], dtype=np.float64)
        n = len(y_bin)
        step = max(1, n // 150000)
        yb = y_bin[::step]
        raw_ps = [np.asarray(p[::step], dtype=np.float64) for p in p_list]
        fin_ms = [np.isfinite(rp) for rp in raw_ps]
        clean_ps = [
            np.clip(np.where(fm, rp, 0.5), 1e-6, 1.0 - 1e-6)
            for rp, fm in zip(raw_ps, fin_ms, strict=True)
        ]
        l2_reg = 1e-4

        # Identical missing-prob handling to deployment: drop NaNs per member & renormalize!
        def _obj(w: np.ndarray) -> float:
            num_p = np.zeros(len(yb), dtype=np.float64)
            den_p = np.zeros(len(yb), dtype=np.float64)
            for wi, pi, fm in zip(w, clean_ps, fin_ms, strict=True):
                num_p += np.where(fm, wi * pi, 0.0)
                den_p += np.where(fm, wi, 0.0)
            p_bl = np.clip(
                np.where(den_p > 1e-12, num_p / np.maximum(den_p, 1e-12), 0.5),
                1e-6,
                1.0 - 1e-6,
            )
            ll = float(-np.mean(yb * np.log(p_bl) + (1.0 - yb) * np.log(1.0 - p_bl)))
            br = float(np.mean((p_bl - yb) ** 2))
            return ll + 2.0 * br + l2_reg * float(np.sum((w - prior_w) ** 2))

        res = minimize(
            _obj,
            prior_w.copy(),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            options={"maxiter": 60, "ftol": 1e-9},
        )
        w_opt = res.x if (res.success and np.all(np.isfinite(res.x))) else prior_w
        return _project_to_simplex_with_floor(w_opt, np.zeros(m, dtype=np.float64))

    def fit_and_blend(
        self,
        cal_models: Mapping[str, Mapping[str, np.ndarray]],
        ev_models: Mapping[str, Mapping[str, np.ndarray]],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Fit strictly on `cal_models` and return aligned `(cal_blend, ev_blend)` dicts."""
        names = sorted(cal_models.keys())
        if not names:
            raise ValueError("cal_models must be non-empty.")
        if set(names) != set(ev_models.keys()):
            raise ValueError("cal_models and ev_models must share identical model keys.")

        # 1. Fail-closed per-member row-extent + `(bounds, aid, day)` alignment + quantile schema!
        ref_cal = cal_models[names[0]]
        ref_ev = ev_models[names[0]]
        for split_lbl, d_map in (("cal", cal_models), ("ev", ev_models)):
            for nm in names:
                cur_d = d_map[nm]
                _validate_input_quantile_levels(
                    cur_d, require_quantile_levels=self.require_quantile_levels
                )
                for req_k in ("pred", "bounds", "aid"):
                    if req_k not in cur_d or cur_d[req_k] is None:
                        raise ValueError(
                            f"{split_lbl} model '{nm}' missing required alignment key '{req_k}'."
                        )
                pred_a = np.asarray(cur_d["pred"])
                if pred_a.ndim != 1:
                    raise ValueError(
                        f"{split_lbl} model '{nm}' pred must be 1-D, got shape {pred_a.shape}."
                    )
                n_r_m = int(pred_a.shape[0])
                bnds_a = np.asarray(cur_d["bounds"])
                if (
                    bnds_a.ndim != 2
                    or bnds_a.shape[1] != 2
                    or not np.issubdtype(bnds_a.dtype, np.integer)
                ):
                    raise ValueError(
                        f"{split_lbl} model '{nm}' bounds must be integer (S, 2), "
                        f"got shape={bnds_a.shape}, dtype={bnds_a.dtype}."
                    )
                if bnds_a.shape[0] == 0:
                    if n_r_m != 0:
                        raise ValueError(
                            f"{split_lbl} model '{nm}' has empty bounds for {n_r_m} predictions."
                        )
                else:
                    b64_m = bnds_a.astype(np.int64, copy=False)
                    los_m, his_m = b64_m[:, 0], b64_m[:, 1]
                    if (
                        bool(np.any(los_m < 0))
                        or bool(np.any(his_m < los_m))
                        or bool(np.any(his_m > n_r_m))
                        or (b64_m.shape[0] > 1 and bool(np.any(los_m[1:] < his_m[:-1])))
                        or int(his_m[-1]) != n_r_m
                    ):
                        raise ValueError(
                            f"{split_lbl} model '{nm}' bounds out of range or misaligned "
                            f"with len(pred)={n_r_m}."
                        )
                aid_a = np.asarray(cur_d["aid"])
                if aid_a.ndim != 1 or int(aid_a.shape[0]) != n_r_m:
                    raise ValueError(
                        f"{split_lbl} model '{nm}' aid shape {aid_a.shape} != ({n_r_m},)."
                    )
                for opt_1d in ("day", "y", "vol", "adv", "investable", "is_crypto", "prob_up"):
                    if opt_1d in cur_d and cur_d[opt_1d] is not None:
                        oa = np.asarray(cur_d[opt_1d])
                        if oa.ndim != 1 or int(oa.shape[0]) != n_r_m:
                            raise ValueError(
                                f"{split_lbl} model '{nm}' key '{opt_1d}' shape {oa.shape} "
                                f"!= ({n_r_m},)."
                            )
                for opt_2d in ("q", "exp"):
                    if opt_2d in cur_d and cur_d[opt_2d] is not None:
                        oa2 = np.asarray(cur_d[opt_2d])
                        if oa2.ndim != 2 or int(oa2.shape[0]) != n_r_m:
                            raise ValueError(
                                f"{split_lbl} model '{nm}' key '{opt_2d}' shape {oa2.shape} "
                                f"incompatible with len(pred)={n_r_m}."
                            )
        for nm in names[1:]:
            for split_lbl, ref_d, cur_d in (
                ("cal", ref_cal, cal_models[nm]),
                ("ev", ref_ev, ev_models[nm]),
            ):
                for key in ("bounds", "aid", "day"):
                    in_ref = key in ref_d and ref_d[key] is not None
                    in_cur = key in cur_d and cur_d[key] is not None
                    if in_ref != in_cur:
                        raise ValueError(
                            f"{split_lbl} alignment key '{key}' presence mismatch for model '{nm}'."
                        )
                    if in_ref and in_cur:
                        a = np.asarray(ref_d[key])
                        b = np.asarray(cur_d[key])
                        if a.shape != b.shape or not np.array_equal(a, b):
                            raise ValueError(
                                f"{split_lbl} alignment mismatch for model '{nm}' on key '{key}'."
                            )

        m = len(names)
        eval_mkt = self.market if self.market in ("US", "CN", "CRYPTO") else "US"
        cal_bounds = [(int(r[0]), int(r[1])) for r in np.asarray(ref_cal["bounds"], dtype=np.int64)]
        t_len = len(cal_bounds)

        if m == 1:
            self.weights_ = {names[0]: 1.0}
            self.q_weights_ = {names[0]: 1.0}
            self.prob_weights_ = {names[0]: 1.0}
            self.diagnostics_ = {
                "weights": dict(self.weights_),
                "oas_shrinkage": 0.0,
                "kkt_residual": 0.0,
                "simplex_feasible": True,
            }

            def _single_norm(d_in: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
                # Omit None entries so `q=None`/`prob_up=None` never become 0-D object arrays!
                out_d = {k: np.asarray(v).copy() for k, v in d_in.items() if v is not None}
                bnds = [(int(r[0]), int(r[1])) for r in np.asarray(out_d["bounds"], dtype=np.int64)]
                out_d["pred"] = self._transform_member_holdings(d_in, bnds).astype(np.float32)
                if "q" in d_in and d_in["q"] is not None:
                    out_d["q"] = _clean_and_sort_q9(np.asarray(d_in["q"], dtype=np.float64)).astype(
                        np.float32
                    )
                    out_d["quantile_levels"] = np.asarray(QUANTILE_LEVELS_9, dtype=np.float32)
                else:
                    out_d.pop("q", None)
                    out_d.pop("quantile_levels", None)
                if "prob_up" in d_in and d_in["prob_up"] is not None:
                    rp = np.asarray(d_in["prob_up"], dtype=np.float64)
                    out_d["prob_up"] = np.clip(
                        np.where(np.isfinite(rp), rp, 0.5), 1e-6, 1.0 - 1e-6
                    ).astype(np.float32)
                else:
                    out_d.pop("prob_up", None)
                return out_d

            return _single_norm(ref_cal), _single_norm(ref_ev)

        cal_aid = np.asarray(ref_cal["aid"], dtype=np.int64)
        codes, n_unique, _ = _compact_asset_codes(cal_aid, cal_bounds)

        # 2. Compute per-model investable/per-class cost PnL, union-exit `dw` & multi-horizon phi
        r_net1_mat = np.zeros((t_len, m), dtype=np.float64)
        r_net2_mat = np.zeros((t_len, m), dtype=np.float64)
        dw_maps_all: list[list[dict[int, float]]] = []
        cr_maps_all: list[list[dict[int, float]]] = []
        phi_vec = np.zeros(m, dtype=np.float64)

        for j, nm in enumerate(names):
            n1, n2, dw_m, cr_m, phi_j = self._model_session_weights_and_net_series(
                cal_models[nm], eval_mkt=eval_mkt, codes=codes, n_unique=n_unique
            )
            r_net1_mat[:, j] = n1
            r_net2_mat[:, j] = n2
            dw_maps_all.append(dw_m)
            cr_maps_all.append(cr_m)
            phi_vec[j] = phi_j

        # 3. Cancellation-free Chen-OAS + Constant-Correlation Covariance on Net-2x returns
        sigma_cov, rho_oas = _chen_oas_and_cc_covariance(r_net2_mat)
        vols = np.sqrt(np.maximum(np.diag(sigma_cov), 1e-12))

        # 4. Exact M x M cross-model turnover-netting Omega_dz over UNION of active + exited IDs!
        omega_dz = np.zeros((m, m), dtype=np.float64)
        if t_len > 0:
            for s_idx in range(t_len):
                union_ids = sorted({cid for j in range(m) for cid in dw_maps_all[j][s_idx].keys()})
                if not union_ids:
                    continue
                k_u = len(union_ids)
                d_mat = np.zeros((m, k_u), dtype=np.float64)
                cr_u = np.zeros(k_u, dtype=np.float64)
                for col_i, cid in enumerate(union_ids):
                    c_val = 0.0
                    for j in range(m):
                        v_j = dw_maps_all[j][s_idx].get(cid, 0.0)
                        if v_j != 0.0:
                            d_mat[j, col_i] = v_j
                            if c_val == 0.0:
                                c_val = cr_maps_all[j][s_idx].get(cid, 0.0)
                    cr_u[col_i] = c_val
                omega_dz += (d_mat * cr_u[None, :]) @ d_mat.T
            omega_dz /= float(t_len)
            omega_dz = 0.5 * (omega_dz + omega_dz.T)

        # 5. Standardized HAC-shrunk Net-Sharpe units + multi-horizon GP persistence factor
        mu_hac = np.zeros(m, dtype=np.float64)
        for j in range(m):
            r_blend = 0.55 * r_net1_mat[:, j] + 0.45 * r_net2_mat[:, j]
            m_j, v_hac_j = _newey_west_mean_var(r_blend, max_lag=5)
            rel_j = (m_j * m_j) / (m_j * m_j + v_hac_j) if m_j > 0.0 else 0.0
            sr_j = (m_j * rel_j if m_j > 0.0 else m_j) / max(vols[j], 1e-6)
            gp_bonus = 1.0 / math.sqrt(max(phi_vec[j], 0.05))
            mu_hac[j] = sr_j * (0.70 + 0.30 * min(gp_bonus, 2.0))

        inv_vol_diag = np.diag(1.0 / np.maximum(vols, 1e-6))
        corr_cov = inv_vol_diag @ sigma_cov @ inv_vol_diag
        corr_cov = 0.5 * (corr_cov + corr_cov.T) + 1e-4 * np.eye(m, dtype=np.float64)
        to_scale = float(np.trace(omega_dz)) / float(m)
        omega_norm = (omega_dz / max(to_scale, 1e-12)) if to_scale > 1e-12 else np.zeros((m, m))
        q_mat = corr_cov + self.turnover_netting_lambda * omega_norm
        q_mat = 0.5 * (q_mat + q_mat.T)

        # 6. Family-Hierarchical Risk-Parity Floor + Exact Simplex-Constrained Convex QP + KKT check
        w_hrp = _family_hrp_floor_weights(names, vols)
        floor_vec = self.risk_parity_floor * w_hrp

        def _qp_obj(w: np.ndarray) -> float:
            return float(0.5 * (w @ (q_mat @ w)) - float(np.dot(mu_hac, w)))

        def _qp_jac(w: np.ndarray) -> np.ndarray:
            return (q_mat @ w) - mu_hac

        def _kkt_residual(w_vec: np.ndarray) -> float:
            return _simplex_kkt_residual(_qp_jac(w_vec), w_vec, floor_vec)

        res_qp = minimize(
            _qp_obj,
            w_hrp.copy(),
            jac=_qp_jac,
            method="SLSQP",
            bounds=[(float(floor_vec[j]), 1.0) for j in range(m)],
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            options={"maxiter": 250, "ftol": 1e-13},
        )
        if res_qp.success and np.all(np.isfinite(res_qp.x)):
            w_alpha = _project_to_simplex_with_floor(res_qp.x, floor_vec)
        else:
            w_alpha = w_hrp.copy()

        # Exact PGD polish if SLSQP stopped with KKT residual > 1e-7 (convex convergence).
        kkt_residual = _kkt_residual(w_alpha)
        if kkt_residual > 1e-7:
            lip = max(float(np.linalg.eigvalsh(q_mat)[-1]), 1e-6)
            step = 1.0 / lip
            for _ in range(2000):
                w_next = _project_to_simplex_with_floor(
                    w_alpha - step * _qp_jac(w_alpha), floor_vec
                )
                w_alpha = w_next
                kkt_residual = _kkt_residual(w_alpha)
                if kkt_residual <= 1e-9:
                    break
        simplex_ok = bool(
            abs(float(np.sum(w_alpha)) - 1.0) < 1e-8
            and float(np.min(w_alpha - floor_vec)) >= -1e-8
            and kkt_residual <= 1e-5
        )
        if not simplex_ok:
            raise RuntimeError(
                f"O-GP-Stack simplex QP failed KKT convergence: residual={kkt_residual:.3e}"
            )

        indiv_to = float(np.dot(w_alpha, np.diag(omega_dz)))
        blend_to = float(w_alpha @ (omega_dz @ w_alpha))
        to_net_ratio = blend_to / max(indiv_to, 1e-12) if indiv_to > 1e-12 else 1.0

        # 7. Strictly `cal`-ONLY decoupled CRPS quantile & LogLoss+2*Brier prob stacking!
        #    NEVER inspect `ev_models` when fitting `w_q` / `w_p` or blending `cal`!
        cal_y = np.asarray(ref_cal["y"], dtype=np.float64)
        has_q_cal = all("q" in cal_models[nm] and cal_models[nm]["q"] is not None for nm in names)
        if has_q_cal:
            q_cals = [np.asarray(cal_models[nm]["q"], dtype=np.float64) for nm in names]
            w_q = self._fit_simplex_crps_weights(q_cals, cal_y, w_alpha)
        else:
            w_q = w_alpha.copy()

        has_p_cal = all(
            "prob_up" in cal_models[nm] and cal_models[nm]["prob_up"] is not None for nm in names
        )
        if has_p_cal:
            fin_p = np.isfinite(cal_y)
            if np.any(fin_p):
                y_bin_cal = (cal_y[fin_p] > 0.0).astype(np.float64)
                p_cals = [
                    np.asarray(cal_models[nm]["prob_up"], dtype=np.float64)[fin_p] for nm in names
                ]
                w_p = self._fit_simplex_prob_weights(p_cals, y_bin_cal, w_alpha)
            else:
                w_p = w_alpha.copy()
        else:
            w_p = w_alpha.copy()

        self.weights_ = {nm: float(w_alpha[j]) for j, nm in enumerate(names)}
        self.q_weights_ = {nm: float(w_q[j]) for j, nm in enumerate(names)}
        self.prob_weights_ = {nm: float(w_p[j]) for j, nm in enumerate(names)}
        self.diagnostics_ = {
            "weights": dict(self.weights_),
            "q_weights": dict(self.q_weights_),
            "prob_weights": dict(self.prob_weights_),
            "family_hrp_weights": {nm: float(w_hrp[j]) for j, nm in enumerate(names)},
            "oas_shrinkage": round(float(rho_oas), 5),
            "turnover_netting_ratio": round(float(to_net_ratio), 5),
            "kkt_residual": float(kkt_residual),
            "simplex_feasible": simplex_ok,
            "gp_phi_multi": {nm: round(float(phi_vec[j]), 5) for j, nm in enumerate(names)},
            "mu_hac_sharpe": {nm: round(float(mu_hac[j]), 5) for j, nm in enumerate(names)},
        }

        def _blend_split(models: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
            base = {k: np.asarray(v).copy() for k, v in models[names[0]].items() if v is not None}
            bnds = [(int(r[0]), int(r[1])) for r in np.asarray(base["bounds"], dtype=np.int64)]
            n_r = len(np.asarray(base["pred"]))
            # Deploy the EXACT scale-invariant holdings transform fitted by the QP!
            pred_b = np.zeros(n_r, dtype=np.float64)
            for j, nm in enumerate(names):
                wt_j = self._transform_member_holdings(models[nm], bnds)
                pred_b += w_alpha[j] * wt_j
            base["pred"] = pred_b.astype(np.float32)

            split_has_q = all("q" in models[nm] and models[nm]["q"] is not None for nm in names)
            if split_has_q:
                q_b = np.zeros((n_r, 9), dtype=np.float64)
                for j, nm in enumerate(names):
                    q_b += w_q[j] * _clean_and_sort_q9(
                        np.asarray(models[nm]["q"], dtype=np.float64)
                    )
                base["q"] = _clean_and_sort_q9(q_b).astype(np.float32)
                base["quantile_levels"] = np.asarray(QUANTILE_LEVELS_9, dtype=np.float32)
            else:
                # Never silently serve unblended member-0 quantiles when any member lacks `q`.
                base.pop("q", None)
                base.pop("quantile_levels", None)

            split_has_p = all(
                "prob_up" in models[nm] and models[nm]["prob_up"] is not None for nm in names
            )
            if split_has_p:
                num_p = np.zeros(n_r, dtype=np.float64)
                den_p = np.zeros(n_r, dtype=np.float64)
                for j, nm in enumerate(names):
                    raw_p = np.asarray(models[nm]["prob_up"], dtype=np.float64)
                    fin_p = np.isfinite(raw_p)
                    clean_p = np.clip(np.where(fin_p, raw_p, 0.5), 1e-6, 1.0 - 1e-6)
                    wj = float(w_p[j])
                    num_p += np.where(fin_p, wj * clean_p, 0.0)
                    den_p += np.where(fin_p, wj, 0.0)
                p_b = np.where(den_p > 1e-12, num_p / np.maximum(den_p, 1e-12), 0.5)
                base["prob_up"] = np.clip(p_b, 1e-6, 1.0 - 1e-6).astype(np.float32)
            else:
                # Never silently serve unblended member-0 `prob_up` when any member lacks it.
                base.pop("prob_up", None)
            return base

        return _blend_split(cal_models), _blend_split(ev_models)
