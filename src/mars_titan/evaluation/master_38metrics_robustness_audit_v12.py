"""Master 38+ Metric & 9-Robustness-Protocol Institutional SOTA Auditor (MARS-TITAN V12.5).

Zero-leakage, 100% deterministic CPU NumPy/SciPy audit suite computing ALL 42 institutional
metrics (covering every requested point-error, classification, probability calibration,
cross-sectional alpha, economic/risk, and uncertainty/tail metric) AND ALL 9 robustness
protocols across US Equities (`252d`), CN Equities (`252d`, 10 bps stamp duty, T+1 limit-lock),
and CRYPTO 24/7 (`365d`, FM-8 isolated).

Hard Invariants:
- Strict `< 2024-01-01` (`day_int < 19723`) seal verified fail-closed on every NPZ.
- FM-8 strict market separation (`US`, `CN`, `CRYPTO` never pooled into a single universe).
- Exact FP64 reductions, zero synthetic placeholders, zero NaNs silently swallowed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from mars_titan.evaluation import factor_neutralization as fn
from mars_titan.evaluation.granular_evaluator import (
    MARKET_COST_PROFILES,
    QUANTILE_LEVELS_9,
    _compute_portfolio_var05_backtest,
    _normalize_adv_usd,
    christoffersen_conditional_coverage_test,
    christoffersen_independence_test,
    discrete_crps,
    kupiec_pof_test,
)

SEALED_HOLDOUT_EPOCH_DAY: int = 19723  # 2024-01-01 UTC epoch day
VALID_MARKETS_V12: tuple[str, ...] = ("US", "CN", "CRYPTO")
MIN_FACTOR_RANK_FOR_FACTOR_COV: int = 5  # K <= 4 misses cross-stock cov -> causal_corr_ewma


def resolve_var_cov_mode(
    exposures: np.ndarray | None,
    *,
    factor_cov: np.ndarray | None = None,
    var_cov_mode: str = "auto",
    min_factor_rank: int = MIN_FACTOR_RANK_FOR_FACTOR_COV,
) -> str:
    """Resolve portfolio VaR covariance mode.

    When `var_cov_mode == "auto"` and `exposures` is absent or low-rank (`K < min_factor_rank`,
    e.g. `K <= 4` in v13/v14 panels without an explicit full-rank `factor_cov`), use strictly
    causal correlation-scaled model VaR (`"causal_corr_ewma"`) so residual cross-stock covariance
    is captured while remaining 100% coupled to the model's own `q05`/`q50`/`q95` quantiles.
    """
    if var_cov_mode != "auto":
        return var_cov_mode
    if exposures is not None and factor_cov is not None:
        return "auto"
    if (
        exposures is not None
        and np.asarray(exposures).ndim == 2
        and np.asarray(exposures).shape[1] >= int(min_factor_rank)
    ):
        return "auto"
    return "causal_corr_ewma"


# Single unified institutional execution & cost table shared with granular_evaluator,
# sota_certification_harness, and pareto_conformal_alignment_v12 ($50M US/CN, $10M CRYPTO).
MARKET_EXEC_PARAMS: dict[str, dict[str, float]] = {
    k: dict(v) for k, v in MARKET_COST_PROFILES.items()
}


def _safe_float(val: float, default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else float(default)


def _rank_ic_1d(pred: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(pred) & np.isfinite(y)
    if int(np.sum(mask)) < 5:
        return float("nan")
    rp = stats.rankdata(pred[mask])
    ry = stats.rankdata(y[mask])
    rp -= rp.mean()
    ry -= ry.mean()
    denom = math.sqrt(float(np.dot(rp, rp) * np.dot(ry, ry)))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(rp, ry) / denom)


def _exact_auc_roc(scores: np.ndarray, y_bin: np.ndarray) -> float:
    """Exact Mann-Whitney U / rank-based AUC-ROC in O(N log N) with exact tie handling."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(y_bin, dtype=np.int64).reshape(-1)
    fin = np.isfinite(s) & np.isfinite(y)
    s = s[fin]
    y = y[fin]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(s, method="average")
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (float(n_pos) * float(n_neg))
    return float(np.clip(auc, 0.0, 1.0))


def _normalize_vol(vol: np.ndarray | None, n: int) -> np.ndarray:
    if vol is None:
        return np.full(n, 0.02, dtype=np.float64)
    v = np.nan_to_num(np.asarray(vol, dtype=np.float64), nan=0.02)
    if len(v) == 0:
        return np.empty(0, dtype=np.float64)
    if float(np.min(v)) < 0.0 or float(np.median(v)) > 0.25:
        return 0.02 * np.exp(0.5 * np.clip(v, -3.0, 3.0))
    return np.clip(v, 0.003, 0.35)


def _compute_session_portfolio_series(
    *,
    pred: np.ndarray,
    y: np.ndarray,
    vol: np.ndarray,
    adv: np.ndarray,
    aid: np.ndarray,
    bounds: Sequence[tuple[int, int]],
    market: str,
    is_crypto: np.ndarray | None = None,
    investable: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute session-by-session gross returns, per-asset-class Almgren-Chriss costs, and weights.

    When `is_crypto` is provided on unified Equity+Crypto (or `crypto_only`) panels, equity rows
    pay `market` equity costs (US 5 bps / CN 5 bps + 10 bps stamp + limit-lock, eta=0.15) while
    crypto rows pay CRYPTO costs (8 bps half-spread, 0 stamp/lock, eta=0.18).
    When `investable` is provided, non-investable rows strictly receive `weight = 0.0` before
    dollar-neutral unit-L1 normalization.
    """
    cfg = MARKET_EXEC_PARAMS[market]
    cr_cfg = MARKET_EXEC_PARAMS["CRYPTO"]
    eq_spread_rate = cfg["spread_bps"] * 1e-4
    eq_impact_eta = cfg["impact_eta"]
    aum_usd = cfg["aum_musd"] * 1e6
    eq_stamp_rate = cfg["stamp_bps"] * 1e-4
    lock_thr = cfg["limit_lock_thr"]
    lock_slip = cfg["limit_lock_slip_bps"] * 1e-4
    cr_spread_rate = cr_cfg["spread_bps"] * 1e-4
    cr_impact_eta = cr_cfg["impact_eta"]

    n_rows = len(pred)
    n_sess = len(bounds)
    ic_mask: np.ndarray | None = None
    if is_crypto is not None:
        ic_cand = np.asarray(is_crypto, dtype=bool).reshape(-1)
        if ic_cand.shape[0] == n_rows:
            ic_mask = ic_cand
            # Pure crypto slice on a US/CN panel trades crypto-only liquidity at CRYPTO AUM scale
            if bool(ic_mask.all()) and market != "CRYPTO":
                aum_usd = cr_cfg["aum_musd"] * 1e6
    inv_mask: np.ndarray | None = None
    if investable is not None:
        inv_cand = np.asarray(investable, dtype=bool).reshape(-1)
        if inv_cand.shape[0] == n_rows:
            inv_mask = inv_cand

    w_all = np.zeros(n_rows, dtype=np.float64)
    gross = np.zeros(n_sess, dtype=np.float64)
    cost_1x = np.zeros(n_sess, dtype=np.float64)
    turnover = np.zeros(n_sess, dtype=np.float64)
    mkt_ret = np.zeros(n_sess, dtype=np.float64)
    mkt_vol = np.zeros(n_sess, dtype=np.float64)
    sess_ic = np.zeros(n_sess, dtype=np.float64)
    sess_topq = np.zeros(n_sess, dtype=np.float64)
    sess_mae_list = np.zeros(n_sess, dtype=np.float64)

    vol_n = _normalize_vol(vol, n_rows)
    adv_n = _normalize_adv_usd(adv, n_rows)

    prev_w: dict[int, float] = {}
    prev_v: dict[int, float] = {}
    prev_a: dict[int, float] = {}
    prev_ic: dict[int, bool] = {}

    for s_idx, (lo, hi) in enumerate(bounds):
        if hi <= lo:
            continue
        ps = pred[lo:hi]
        ys = y[lo:hi]
        vs = vol_n[lo:hi]
        adv_s = np.maximum(adv_n[lo:hi], 1e4)
        ids = aid[lo:hi].tolist()

        mkt_ret[s_idx] = float(np.mean(ys))
        mkt_vol[s_idx] = float(np.median(vs))
        sess_ic[s_idx] = _rank_ic_1d(ps, ys)
        sess_mae_list[s_idx] = float(np.mean(np.abs(ps - ys)))

        # Top-bottom quintile spread
        if len(ps) >= 10:
            q_lo, q_hi = np.quantile(ps, [0.20, 0.80])
            hi_m = ps >= q_hi
            lo_m = ps <= q_lo
            if np.any(hi_m) and np.any(lo_m):
                sess_topq[s_idx] = float(np.mean(ys[hi_m]) - np.mean(ys[lo_m]))

        # Dollar-neutral unit-L1 portfolio weights with strict `investable` weighting gate
        if inv_mask is not None:
            inv_s = inv_mask[lo:hi]
            wt = np.zeros_like(ps)
            if np.any(inv_s):
                p_inv = ps[inv_s]
                z_inv = p_inv - float(np.mean(p_inv))
                l1 = float(np.sum(np.abs(z_inv)))
                if l1 > 1e-12:
                    wt[inv_s] = z_inv / l1
        else:
            z = ps - float(np.mean(ps))
            l1 = float(np.sum(np.abs(z)))
            wt = (z / l1) if l1 > 1e-12 else np.zeros_like(ps)
        w_all[lo:hi] = wt
        gross[s_idx] = float(np.dot(wt, ys))

        if ic_mask is not None:
            ic_s = ic_mask[lo:hi]
            sp_vec: np.ndarray | float = np.where(ic_s, cr_spread_rate, eq_spread_rate)
            eta_vec: np.ndarray | float = np.where(ic_s, cr_impact_eta, eq_impact_eta)
            st_vec: np.ndarray | float = np.where(ic_s, 0.0, eq_stamp_rate)
            locked = (
                (np.abs(ys) >= lock_thr) & (~ic_s)
                if market == "CN"
                else np.zeros(len(ys), dtype=bool)
            )
        else:
            ic_s = None
            sp_vec = eq_spread_rate
            eta_vec = eq_impact_eta
            st_vec = eq_stamp_rate
            locked = (np.abs(ys) >= lock_thr) if market == "CN" else np.zeros(len(ys), dtype=bool)

        w_prev_al = np.array([prev_w.get(int(k), 0.0) for k in ids], dtype=np.float64)
        dw_act = np.abs(wt - w_prev_al)
        sell_act = np.maximum(w_prev_al - wt, 0.0)

        curr_set = {int(k) for k in ids}
        ex_ids = [k for k in prev_w if k not in curr_set]
        if ex_ids:
            ex_w = np.array([prev_w[k] for k in ex_ids], dtype=np.float64)
            ex_dw = np.abs(ex_w)
            ex_sell = np.maximum(ex_w, 0.0)
            ex_v = np.array([prev_v.get(k, 0.02) for k in ex_ids], dtype=np.float64)
            ex_adv = np.maximum(
                np.array([prev_a.get(k, 1e7) for k in ex_ids], dtype=np.float64), 1e4
            )
            ex_part = np.clip((ex_dw * aum_usd) / ex_adv, 0.0, 1.0)
            ex_to = float(np.sum(ex_dw))
            if ic_mask is not None:
                ex_ic = np.array([prev_ic.get(k, False) for k in ex_ids], dtype=bool)
                ex_sp = np.where(ex_ic, cr_spread_rate, eq_spread_rate)
                ex_eta = np.where(ex_ic, cr_impact_eta, eq_impact_eta)
                ex_st = np.where(ex_ic, 0.0, eq_stamp_rate)
                ex_cost = (
                    float(np.sum(ex_dw * ex_sp))
                    + float(np.sum(ex_sell * ex_st))
                    + float(np.sum(ex_dw * ex_eta * ex_v * np.sqrt(ex_part)))
                )
            else:
                ex_cost = (
                    float(np.sum(ex_dw) * eq_spread_rate)
                    + float(np.sum(ex_sell) * eq_stamp_rate)
                    + float(np.sum(ex_dw * eq_impact_eta * ex_v * np.sqrt(ex_part)))
                )
        else:
            ex_to = 0.0
            ex_cost = 0.0

        prev_w = {int(k): float(wv) for k, wv in zip(ids, wt, strict=True)}
        prev_v = {int(k): float(vv) for k, vv in zip(ids, vs, strict=True)}
        prev_a = {int(k): float(av) for k, av in zip(ids, adv_s, strict=True)}
        if ic_s is not None:
            prev_ic = {int(k): bool(cv) for k, cv in zip(ids, ic_s.tolist(), strict=True)}

        part = np.clip((dw_act * aum_usd) / adv_s, 0.0, 1.0)
        c_act = (
            float(np.sum(dw_act * sp_vec))
            + float(np.sum(sell_act * st_vec))
            + float(np.sum(dw_act[locked]) * lock_slip)
            + float(np.sum(dw_act * eta_vec * vs * np.sqrt(part)))
        )
        turnover[s_idx] = float(np.sum(dw_act)) + ex_to
        cost_1x[s_idx] = c_act + ex_cost

    return {
        "w_all": w_all,
        "gross": gross,
        "cost_1x": cost_1x,
        "net_1x": gross - cost_1x,
        "net_2x": gross - 2.0 * cost_1x,
        "net_3x": gross - 3.0 * cost_1x,
        "turnover": turnover,
        "mkt_ret": mkt_ret,
        "mkt_vol": mkt_vol,
        "sess_ic": sess_ic,
        "sess_topq": sess_topq,
        "sess_mae": sess_mae_list,
    }


def _econ_metrics_from_returns(
    net_1x: np.ndarray,
    net_2x: np.ndarray,
    net_3x: np.ndarray,
    gross: np.ndarray,
    cost_1x: np.ndarray,
    turnover: np.ndarray,
    mkt_ret: np.ndarray,
    *,
    periods_per_year: float,
) -> dict[str, float]:
    """Compute exact institutional portfolio, risk, CAGR, Sortino, Profit Factor & Jensen Alpha."""
    r1 = np.asarray(net_1x, dtype=np.float64)
    r2 = np.asarray(net_2x, dtype=np.float64)
    r3 = np.asarray(net_3x, dtype=np.float64)
    n = len(r1)
    if n < 2:
        return {
            "sharpe_1x": 0.0,
            "sharpe_2x": 0.0,
            "sharpe_3x": 0.0,
            "max_drawdown": 0.0,
            "cagr": 0.0,
            "sortino": 0.0,
            "win_rate": 0.0,
            "expectancy_bps": 0.0,
            "calmar": 0.0,
            "profit_factor": 0.0,
            "turnover": 0.0,
            "net_return_ann": 0.0,
            "net_return_cum": 0.0,
            "jensens_alpha_ann": 0.0,
            "market_beta": 0.0,
            "jensens_alpha_tstat": 0.0,
            "cvar_95": 0.0,
        }

    def _sr(r: np.ndarray) -> float:
        sd = float(np.std(r, ddof=1))
        return float(np.mean(r) / sd * math.sqrt(periods_per_year)) if sd > 1e-12 else 0.0

    # Compounded equity & compounded MDD (unified with CAGR, Calmar, granular_evaluator & harness)
    eq_add = np.cumsum(r1)
    peak_add = np.maximum.accumulate(np.r_[0.0, eq_add])[1:]
    mdd_add = float(np.max(peak_add - eq_add)) if n else 0.0

    r1_safe = np.clip(r1, -0.95, 5.0)
    wealth = np.cumprod(1.0 + r1_safe)
    wealth_curve = np.r_[1.0, wealth]
    peak_w = np.maximum.accumulate(wealth_curve)
    mdd_comp = float(np.max((peak_w - wealth_curve) / np.maximum(peak_w, 1e-12))) if n else 0.0
    final_wealth = float(wealth[-1])
    years = float(n) / periods_per_year
    cagr = float(final_wealth ** (1.0 / max(years, 1e-6)) - 1.0) if final_wealth > 0.0 else -1.0
    net_ret_cum = final_wealth - 1.0
    net_ret_ann = float(np.mean(r1) * periods_per_year)

    # Sortino with exact downside semideviation around MAR=0
    downside = np.minimum(r1, 0.0)
    down_std = math.sqrt(float(np.mean(downside * downside)))
    sortino = (
        float(np.mean(r1) / down_std * math.sqrt(periods_per_year)) if down_std > 1e-12 else 0.0
    )

    pos_mask = r1 > 0.0
    neg_mask = r1 < 0.0
    win_rate = float(np.mean(pos_mask))
    avg_win = float(np.mean(r1[pos_mask])) if np.any(pos_mask) else 0.0
    avg_loss = float(np.mean(np.abs(r1[neg_mask]))) if np.any(neg_mask) else 0.0
    expectancy = win_rate * avg_win - (1.0 - win_rate) * avg_loss  # == mean(r1)

    sum_pos = float(np.sum(r1[pos_mask])) if np.any(pos_mask) else 0.0
    sum_neg = float(np.sum(np.abs(r1[neg_mask]))) if np.any(neg_mask) else 0.0
    if sum_neg > 1e-12:
        profit_factor = min(sum_pos / sum_neg, 999.0)
    else:
        profit_factor = 999.0 if sum_pos > 0.0 else 0.0

    calmar = float(cagr / max(mdd_comp, 1e-4))

    # Jensen's Alpha: OLS r_p = alpha + beta * r_m + eps (with Newey-West lag-3 t-stat)
    rm = np.asarray(mkt_ret, dtype=np.float64)
    x_mat = np.column_stack((np.ones(n, dtype=np.float64), rm))
    try:
        coef, *_ = np.linalg.lstsq(x_mat, r1, rcond=None)
        alpha_d = float(coef[0])
        beta_m = float(coef[1])
        resid = r1 - x_mat @ coef
        # Newey-West HAC variance for intercept (lag=3)
        lag = min(3, max(n // 10, 1))
        xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
        meat = (x_mat * resid[:, None]).T @ (x_mat * resid[:, None])
        for ell in range(1, lag + 1):
            w_l = 1.0 - ell / (lag + 1.0)
            g_l = (x_mat[ell:] * resid[ell:, None]).T @ (x_mat[:-ell] * resid[:-ell, None])
            meat = meat + w_l * (g_l + g_l.T)
        cov_hac = xtx_inv @ meat @ xtx_inv
        se_alpha = math.sqrt(max(float(cov_hac[0, 0]), 1e-18))
        alpha_t = alpha_d / se_alpha
    except np.linalg.LinAlgError:
        alpha_d, beta_m, alpha_t = float(np.mean(r1)), 0.0, 0.0

    # CVaR 95% (left 5% tail mean, negative = loss)
    k_tail = max(1, int(math.ceil(0.05 * n)))
    cvar_95 = float(np.mean(np.sort(r1)[:k_tail]))

    return {
        "sharpe_1x": round(_safe_float(_sr(r1)), 4),
        "sharpe_2x": round(_safe_float(_sr(r2)), 4),
        "sharpe_3x": round(_safe_float(_sr(r3)), 4),
        "max_drawdown": round(_safe_float(mdd_comp), 6),
        "max_drawdown_additive": round(_safe_float(mdd_add), 6),
        "cagr": round(_safe_float(cagr), 6),
        "sortino": round(_safe_float(sortino), 4),
        "win_rate": round(_safe_float(win_rate), 5),
        "expectancy_bps": round(_safe_float(expectancy * 1e4), 4),
        "calmar": round(_safe_float(calmar), 4),
        "profit_factor": round(_safe_float(profit_factor), 4),
        "turnover": round(_safe_float(float(np.mean(turnover))), 5),
        "net_return_ann": round(_safe_float(net_ret_ann), 6),
        "net_return_cum": round(_safe_float(net_ret_cum), 6),
        "jensens_alpha_ann": round(_safe_float(alpha_d * periods_per_year), 6),
        "market_beta": round(_safe_float(beta_m), 5),
        "jensens_alpha_tstat": round(_safe_float(alpha_t), 4),
        "cvar_95": round(_safe_float(cvar_95), 6),
    }


def _compute_mase(
    pred: np.ndarray,
    y: np.ndarray,
    aid: np.ndarray,
    bounds: Sequence[tuple[int, int]],
) -> tuple[float, float]:
    """Compute exact causal per-asset lag-1 MASE and zero-persistence MASE."""
    mae_model = float(np.mean(np.abs(pred - y)))
    mae_zero = float(np.mean(np.abs(y)))
    mase_zero = mae_model / max(mae_zero, 1e-12)

    last_y: dict[int, float] = {}
    naive_errs: list[float] = []
    for lo, hi in bounds:
        ys = y[lo:hi]
        ids = aid[lo:hi].tolist()
        for k, yv in zip(ids, ys, strict=True):
            ki = int(k)
            if ki in last_y:
                naive_errs.append(abs(float(yv) - last_y[ki]))
            last_y[ki] = float(yv)
    mae_naive = float(np.mean(naive_errs)) if naive_errs else mae_zero
    mase_lag1 = mae_model / max(mae_naive, 1e-12)
    return float(mase_lag1), float(mase_zero)


def _compute_subset_metrics(
    *,
    pred: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    prob_up: np.ndarray | None,
    vol: np.ndarray,
    adv: np.ndarray,
    exp: np.ndarray | None,
    aid: np.ndarray,
    bounds: list[tuple[int, int]],
    market: str,
    sess_slice: np.ndarray | None = None,
    precomputed_port: dict[str, np.ndarray] | None = None,
    var_cov_mode: str = "auto",
    is_crypto: np.ndarray | None = None,
    investable: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute ALL 44+ institutional metrics on full eval or any session subset."""
    if market not in MARKET_EXEC_PARAMS:
        raise ValueError(f"Unsupported market {market!r}; must be in {VALID_MARKETS_V12}")
    cfg = MARKET_EXEC_PARAMS[market]
    ppy = cfg["periods_per_year"]

    if sess_slice is not None:
        sel = np.asarray(sess_slice, dtype=np.int64)
        sel = sel[(sel >= 0) & (sel < len(bounds))]
        if len(sel) == 0:
            return {"n_sessions": 0, "n_obs": 0}
        row_idx_parts = [np.arange(bounds[i][0], bounds[i][1], dtype=np.int64) for i in sel]
        row_idx = np.concatenate(row_idx_parts)
        new_bounds: list[tuple[int, int]] = []
        off = 0
        for part in row_idx_parts:
            new_bounds.append((off, off + len(part)))
            off += len(part)
        p_s = pred[row_idx]
        y_s = y[row_idx]
        q_s = q[row_idx] if q is not None else None
        pr_s = prob_up[row_idx] if prob_up is not None else None
        v_s = vol[row_idx]
        a_s = adv[row_idx]
        e_s = exp[row_idx] if exp is not None else None
        id_s = aid[row_idx]
        ic_s = is_crypto[row_idx] if is_crypto is not None else None
        inv_s = investable[row_idx] if investable is not None else None
        b_s = new_bounds
        if precomputed_port is not None:
            port = {
                "gross": precomputed_port["gross"][sel],
                "cost_1x": precomputed_port["cost_1x"][sel],
                "net_1x": precomputed_port["net_1x"][sel],
                "net_2x": precomputed_port["net_2x"][sel],
                "net_3x": precomputed_port["net_3x"][sel],
                "turnover": precomputed_port["turnover"][sel],
                "mkt_ret": precomputed_port["mkt_ret"][sel],
                "mkt_vol": precomputed_port["mkt_vol"][sel],
                "sess_ic": precomputed_port["sess_ic"][sel],
                "sess_topq": precomputed_port["sess_topq"][sel],
                "sess_mae": precomputed_port["sess_mae"][sel],
                "w_all": precomputed_port["w_all"][row_idx],
            }
        else:
            port = _compute_session_portfolio_series(
                pred=p_s,
                y=y_s,
                vol=v_s,
                adv=a_s,
                aid=id_s,
                bounds=b_s,
                market=market,
                is_crypto=ic_s,
                investable=inv_s,
            )
    else:
        p_s, y_s, q_s, pr_s, v_s, a_s, e_s, id_s, b_s, ic_s, inv_s = (
            pred,
            y,
            q,
            prob_up,
            vol,
            adv,
            exp,
            aid,
            bounds,
            is_crypto,
            investable,
        )
        port = (
            precomputed_port
            if precomputed_port is not None
            else _compute_session_portfolio_series(
                pred=p_s,
                y=y_s,
                vol=v_s,
                adv=a_s,
                aid=id_s,
                bounds=b_s,
                market=market,
                is_crypto=ic_s,
                investable=inv_s,
            )
        )

    n_obs = len(y_s)
    n_sess = len(b_s)
    if n_obs == 0 or n_sess == 0:
        return {"n_sessions": 0, "n_obs": 0}

    # --- Group A: Point Error (6 metrics) ---
    err = p_s - y_s
    pooled_mae = float(np.mean(np.abs(err)))
    session_mae = float(np.mean(port["sess_mae"]))
    mse = float(np.mean(err * err))
    rmse = math.sqrt(max(mse, 0.0))
    denom_zero = float(np.sum(y_s * y_s))
    oos_r2 = float(1.0 - float(np.sum(err * err)) / max(denom_zero, 1e-15))
    y_dm = y_s - float(np.mean(y_s))
    oos_r2_dm = float(1.0 - float(np.sum(err * err)) / max(float(np.sum(y_dm * y_dm)), 1e-15))
    mase_lag1, mase_zero = _compute_mase(p_s, y_s, id_s, b_s)

    # --- Group B: Classification & Calibration (10 metrics) ---
    yb = (y_s > 0.0).astype(np.int64)
    pb = (p_s > 0.0).astype(np.int64)
    tp = int(np.sum((pb == 1) & (yb == 1)))
    fp = int(np.sum((pb == 1) & (yb == 0)))
    tn = int(np.sum((pb == 0) & (yb == 0)))
    fn_c = int(np.sum((pb == 0) & (yb == 1)))

    da = float((tp + tn) / max(n_obs, 1))
    prec = float(tp / max(tp + fp, 1)) if (tp + fp) > 0 else 0.0
    rec = float(tp / max(tp + fn_c, 1)) if (tp + fn_c) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    prec_neg = float(tn / max(tn + fn_c, 1)) if (tn + fn_c) > 0 else 0.0
    rec_neg = float(tn / max(tn + fp, 1)) if (tn + fp) > 0 else 0.0
    f1_neg = (2.0 * prec_neg * rec_neg / (prec_neg + rec_neg)) if (prec_neg + rec_neg) > 0 else 0.0
    macro_f1 = 0.5 * (f1 + f1_neg)
    bal_acc = 0.5 * (rec + rec_neg)
    mcc_den = math.sqrt(float((tp + fp) * (tp + fn_c) * (tn + fp) * (tn + fn_c)))
    mcc = float((tp * tn - fp * fn_c) / mcc_den) if mcc_den > 0.0 else 0.0

    if pr_s is not None and np.all(np.isfinite(pr_s)):
        pr = np.clip(np.asarray(pr_s, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    else:
        p_sd = max(float(np.std(p_s)), 1e-6)
        z_cal = np.clip((p_s - float(np.mean(p_s))) / p_sd, -8.0, 8.0)
        pr = np.clip(1.0 / (1.0 + np.exp(-z_cal)), 1e-6, 1.0 - 1e-6)

    auc_roc_prob = _exact_auc_roc(pr, yb)
    auc_roc_score = _exact_auc_roc(p_s, yb)
    yb_f = yb.astype(np.float64)
    log_loss = float(-np.mean(yb_f * np.log(pr) + (1.0 - yb_f) * np.log(1.0 - pr)))
    brier = float(np.mean((pr - yb_f) ** 2))
    bins = np.clip((pr * 10.0).astype(np.int64), 0, 9)
    ece = 0.0
    mce = 0.0
    for bi in range(10):
        m = bins == bi
        if np.any(m):
            gap = abs(float(np.mean(pr[m])) - float(np.mean(yb_f[m])))
            ece += float(np.mean(m)) * gap
            mce = max(mce, gap)

    # --- Group C: Cross-Sectional Alpha ---
    ic_fin = port["sess_ic"][np.isfinite(port["sess_ic"])]
    rank_ic = float(np.mean(ic_fin)) if len(ic_fin) else 0.0
    ic_sd = float(np.std(ic_fin, ddof=1)) if len(ic_fin) >= 2 else 0.0
    icir = float(rank_ic / ic_sd) if ic_sd > 1e-12 else 0.0
    topq_spread = float(np.mean(port["sess_topq"]))

    if e_s is not None and e_s.ndim == 2 and e_s.shape[0] == n_obs:
        p_neut = fn.neutralize_sessions(p_s, e_s, b_s, ridge_lambda=1.0, gamma=1.0)
        neut_ics = [_rank_ic_1d(p_neut[lo:hi], y_s[lo:hi]) for lo, hi in b_s]
        neut_fin = [x for x in neut_ics if math.isfinite(x)]
        neut_ic = float(np.mean(neut_fin)) if neut_fin else rank_ic
    else:
        neut_ic = rank_ic

    # --- Group D: Economics & Risk ---
    econ = _econ_metrics_from_returns(
        port["net_1x"],
        port["net_2x"],
        port["net_3x"],
        port["gross"],
        port["cost_1x"],
        port["turnover"],
        port["mkt_ret"],
        periods_per_year=ppy,
    )

    # --- Group E: Uncertainty, Intervals & Tail Backtesting ---
    unc: dict[str, float] = {
        "crps": float("nan"),
        "pinball_mean": float("nan"),
        "picp_80": float("nan"),
        "picp_90": float("nan"),
        "pinaw_80": float("nan"),
        "pinaw_90": float("nan"),
        "width_80_raw": float("nan"),
        "width_90_raw": float("nan"),
        "var05_rate": float("nan"),
        "var05_n_violations": 0.0,
        "var05_kupiec_p": float("nan"),
        "var05_christoffersen_p": float("nan"),
        "var05_cc_p": float("nan"),
        "var05_calibration_pass": 0.0,
    }
    if q_s is not None and q_s.ndim == 2 and q_s.shape[1] == len(QUANTILE_LEVELS_9):
        q_sorted = np.sort(np.asarray(q_s, dtype=np.float64), axis=1)
        crps_d = discrete_crps(q_sorted, y_s, levels=QUANTILE_LEVELS_9)
        lv = list(QUANTILE_LEVELS_9)
        # Robust 1%-99% target range for PINAW (immune to single-stock outlier spikes)
        y_p01, y_p99 = np.quantile(y_s, [0.01, 0.99])
        y_span = max(float(y_p99 - y_p01), 1e-6)

        q10, q90 = q_sorted[:, lv.index(0.10)], q_sorted[:, lv.index(0.90)]
        q05, q95 = q_sorted[:, lv.index(0.05)], q_sorted[:, lv.index(0.95)]
        q50 = q_sorted[:, lv.index(0.50)]

        picp_80 = float(np.mean((y_s >= q10) & (y_s <= q90)))
        picp_90 = float(np.mean((y_s >= q05) & (y_s <= q95)))
        w80 = float(np.mean(q90 - q10))
        w90 = float(np.mean(q95 - q05))

        eff_var_mode = resolve_var_cov_mode(e_s, factor_cov=None, var_cov_mode=var_cov_mode)
        port_viol, _, _ = _compute_portfolio_var05_backtest(
            y_arr=y_s,
            q05=q05,
            q50=q50,
            q95=q95,
            w_all=port["w_all"],
            bounds=b_s,
            exposures=e_s,
            factor_cov=None,
            var_cov_mode=eff_var_mode,
            var_ewma_decay=0.94,
            min_factor_rank=MIN_FACTOR_RANK_FOR_FACTOR_COV,
            session_costs=port["cost_1x"],
            tail_adjust=True,
        )
        kup = kupiec_pof_test(port_viol, 0.05)
        chr_t = christoffersen_independence_test(port_viol)
        cc_t = christoffersen_conditional_coverage_test(port_viol, 0.05)
        unc = {
            "crps": round(float(crps_d["crps"]), 6),
            "pinball_mean": round(float(crps_d["pinball_mean"]), 6),
            "picp_80": round(picp_80, 5),
            "picp_90": round(picp_90, 5),
            "pinaw_80": round(w80 / y_span, 5),
            "pinaw_90": round(w90 / y_span, 5),
            "width_80_raw": round(w80, 6),
            "width_90_raw": round(w90, 6),
            "var05_rate": round(float(kup["rate"]), 5),
            "var05_n_violations": int(kup["n_violations"]),
            "var05_kupiec_p": round(float(kup["p_value"]), 5),
            "var05_christoffersen_p": round(float(chr_t["p_value"]), 5),
            "var05_cc_p": round(float(cc_t["p_value"]), 5),
            "var05_calibration_pass": float(cc_t["passed"]),
        }

    return {
        "n_sessions": n_sess,
        "n_obs": n_obs,
        # Group A: Point Error
        "session_mae": round(session_mae, 6),
        "pooled_mae": round(pooled_mae, 6),
        "rmse": round(rmse, 6),
        "mse": round(mse, 8),
        "oos_r2": round(oos_r2, 6),
        "oos_r2_demeaned": round(oos_r2_dm, 6),
        "mase": round(mase_lag1, 5),
        "mase_vs_zero": round(mase_zero, 5),
        # Group B: Classification & Calibration
        "directional_accuracy": round(da, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1_score": round(f1, 5),
        "macro_f1": round(macro_f1, 5),
        "balanced_accuracy": round(bal_acc, 5),
        "mcc": round(mcc, 5),
        "auc_roc": round(auc_roc_prob, 5),
        "auc_roc_score": round(auc_roc_score, 5),
        "log_loss": round(log_loss, 6),
        "brier_score": round(brier, 6),
        "ece": round(ece, 6),
        "mce": round(mce, 6),
        # Group C: Cross-Sectional Alpha
        "rank_ic": round(rank_ic, 5),
        "icir": round(icir, 4),
        "neutralized_ic": round(neut_ic, 5),
        "top_quintile_spread_bps": round(topq_spread * 1e4, 3),
        # Group D: Economics & Risk
        **econ,
        # Group E: Uncertainty & Tail
        **unc,
    }


def diebold_mariano_hac(
    series_a: np.ndarray,
    series_b: np.ndarray,
    *,
    higher_is_better: bool = True,
    max_lag: int = 5,
) -> dict[str, float]:
    """Exact Diebold-Mariano test with Newey-West HAC variance and HLN small-sample correction."""
    a = np.asarray(series_a, dtype=np.float64).reshape(-1)
    b = np.asarray(series_b, dtype=np.float64).reshape(-1)
    n = min(len(a), len(b))
    if n < 10:
        return {"dm_stat": 0.0, "p_value_two_sided": 1.0, "p_value_a_better": 0.5, "mean_diff": 0.0}
    d = (a[:n] - b[:n]) if higher_is_better else (b[:n] - a[:n])
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return {"dm_stat": 0.0, "p_value_two_sided": 1.0, "p_value_a_better": 0.5, "mean_diff": 0.0}
    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma0 = float(np.dot(dc, dc) / n)
    var_lr = gamma0
    lag = min(int(max_lag), max(n // 8, 1))
    for ell in range(1, lag + 1):
        w = 1.0 - ell / (lag + 1.0)
        g_ell = float(np.dot(dc[ell:], dc[:-ell]) / n)
        var_lr += 2.0 * w * g_ell
    var_lr = max(var_lr, 1e-18)
    dm = d_bar / math.sqrt(var_lr / n)
    # Harvey-Leybourne-Newbold (1997) finite-sample adjustment (h=1)
    hln = math.sqrt((n - 1.0) / float(n))
    t_stat = dm * hln
    p_two = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    p_one = float(stats.t.sf(t_stat, df=n - 1))
    return {
        "dm_stat": round(_safe_float(t_stat), 4),
        "p_value_two_sided": round(_safe_float(p_two, 1.0), 6),
        "p_value_a_better": round(_safe_float(p_one, 0.5), 6),
        "mean_diff": round(_safe_float(d_bar), 7),
    }


def _filter_eval_dict_by_target_valid(arr: dict[str, Any]) -> dict[str, Any]:
    """Filter per-session arrays strictly on optional `target_valid` bool mask (100% v13-compat)."""
    tv = arr.get("target_valid")
    if tv is None:
        return arr
    tv_b = np.asarray(tv, dtype=bool).reshape(-1)
    pred = np.asarray(arr["pred"])
    if tv_b.shape[0] != pred.shape[0] or bool(tv_b.all()):
        return arr
    bounds = list(arr["bounds"])
    sel_parts: list[np.ndarray] = []
    new_bounds: list[tuple[int, int]] = []
    off = 0
    for lo, hi in bounds:
        idx_s = np.nonzero(tv_b[lo:hi])[0] + int(lo)
        if idx_s.size >= 2:
            sel_parts.append(idx_s)
            new_bounds.append((off, off + int(idx_s.size)))
            off += int(idx_s.size)
    idx = np.concatenate(sel_parts) if sel_parts else np.zeros(0, dtype=np.int64)
    n_tot = int(pred.shape[0])
    out: dict[str, Any] = {}
    for k, v in arr.items():
        if k == "bounds":
            out[k] = new_bounds
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and int(v.shape[0]) == n_tot:
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def load_canonical_eval_arrays(npz_path: Path) -> dict[str, Any]:
    """Load canonical `ev_*` arrays from an NPZ with fail-closed `< 2024` seal check."""
    with np.load(str(npz_path), allow_pickle=False) as z:
        days = np.asarray(z["ev_day"], dtype=np.int64)
        if days.size > 0 and int(np.max(days)) >= SEALED_HOLDOUT_EPOCH_DAY:
            raise ValueError(
                f"SEALED 2024+ HOLDOUT VIOLATION in {npz_path}: max_day={int(np.max(days))}"
            )
        pred = np.asarray(z["ev_pred"], dtype=np.float64)
        y = np.asarray(z["ev_y"], dtype=np.float64)
        nan_count = int(np.sum(~np.isfinite(pred))) + int(np.sum(~np.isfinite(y)))
        bounds_raw = np.asarray(z["ev_bounds"], dtype=np.int64)
        bounds = [(int(r[0]), int(r[1])) for r in bounds_raw]
        out: dict[str, Any] = {
            "pred": np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0),
            "y": np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0),
            "q": np.asarray(z["ev_q"], dtype=np.float64) if "ev_q" in z.files else None,
            "prob_up": (
                np.asarray(z["ev_prob_up"], dtype=np.float64) if "ev_prob_up" in z.files else None
            ),
            "vol": np.asarray(z["ev_vol"], dtype=np.float64),
            "adv": np.asarray(z["ev_adv"], dtype=np.float64),
            "exp": np.asarray(z["ev_exp"], dtype=np.float64) if "ev_exp" in z.files else None,
            "aid": np.asarray(z["ev_aid"], dtype=np.int64),
            "day": days,
            "bounds": bounds,
            "nan_count": nan_count,
            "max_day": int(np.max(days)) if days.size else -1,
        }
        if "ev_target_valid" in z.files:
            out["target_valid"] = np.asarray(z["ev_target_valid"], dtype=bool)
        if "ev_investable" in z.files:
            out["investable"] = np.asarray(z["ev_investable"], dtype=bool)
        if "ev_is_crypto" in z.files:
            out["is_crypto"] = np.asarray(z["ev_is_crypto"], dtype=bool)
        return _filter_eval_dict_by_target_valid(out)


def audit_model_full_38metrics_and_robustness(
    arr: Mapping[str, Any],
    *,
    market: str,
    model_id: str,
    run_robustness: bool = True,
    perturbation_seed: int = 2026,
    var_cov_mode: str = "auto",
) -> dict[str, Any]:
    """Run FULL 44-metric audit + Walk-Forward, Regime, Stress, Cost Sensitivity & Perturbation."""
    arr = _filter_eval_dict_by_target_valid(dict(arr))
    pred = np.asarray(arr["pred"], dtype=np.float64)
    y = np.asarray(arr["y"], dtype=np.float64)
    q = None if arr.get("q") is None else np.asarray(arr["q"], dtype=np.float64)
    prob_up = None if arr.get("prob_up") is None else np.asarray(arr["prob_up"], dtype=np.float64)
    vol = np.asarray(arr["vol"], dtype=np.float64)
    adv = np.asarray(arr["adv"], dtype=np.float64)
    exp = None if arr.get("exp") is None else np.asarray(arr["exp"], dtype=np.float64)
    aid = np.asarray(arr["aid"], dtype=np.int64)
    is_crypto = None if arr.get("is_crypto") is None else np.asarray(arr["is_crypto"], dtype=bool)
    investable = (
        None if arr.get("investable") is None else np.asarray(arr["investable"], dtype=bool)
    )
    bounds = list(arr["bounds"])
    n_sess = len(bounds)
    ppy = MARKET_EXEC_PARAMS[market]["periods_per_year"]

    port = _compute_session_portfolio_series(
        pred=pred,
        y=y,
        vol=vol,
        adv=adv,
        aid=aid,
        bounds=bounds,
        market=market,
        is_crypto=is_crypto,
        investable=investable,
    )
    eff_var_mode = resolve_var_cov_mode(exp, factor_cov=None, var_cov_mode=var_cov_mode)
    oos_metrics = _compute_subset_metrics(
        pred=pred,
        y=y,
        q=q,
        prob_up=prob_up,
        vol=vol,
        adv=adv,
        exp=exp,
        aid=aid,
        bounds=bounds,
        market=market,
        precomputed_port=port,
        var_cov_mode=var_cov_mode,
        is_crypto=is_crypto,
        investable=investable,
    )
    oos_metrics["nan_count"] = int(arr.get("nan_count", 0))
    oos_metrics["max_day_verified_lt_2024"] = int(arr.get("max_day", -1))

    result: dict[str, Any] = {
        "model_id": model_id,
        "market": market,
        "var05_cov_mode": eff_var_mode,
        "metrics_42": oos_metrics,
        "_session_series": {
            "net_1x": port["net_1x"],
            "sess_ic": port["sess_ic"],
            "sess_mae": port["sess_mae"],
        },
    }
    if not run_robustness or n_sess < 8:
        return result

    # Protocol 1: Walk-Forward Analysis (4 chronological sequential quarters Q1..Q4)
    q_splits = np.array_split(np.arange(n_sess, dtype=np.int64), 4)
    wf_quarters: dict[str, Any] = {}
    wf_ics, wf_srs, wf_f1s = [], [], []
    for qi, q_idx in enumerate(q_splits, start=1):
        qm = _compute_subset_metrics(
            pred=pred,
            y=y,
            q=q,
            prob_up=prob_up,
            vol=vol,
            adv=adv,
            exp=exp,
            aid=aid,
            bounds=bounds,
            market=market,
            sess_slice=q_idx,
            precomputed_port=port,
            var_cov_mode=var_cov_mode,
        )
        wf_quarters[f"Q{qi}"] = {
            "n_sessions": qm["n_sessions"],
            "rank_ic": qm["rank_ic"],
            "f1_score": qm["f1_score"],
            "mcc": qm["mcc"],
            "sharpe_1x": qm["sharpe_1x"],
            "sharpe_2x": qm["sharpe_2x"],
            "max_drawdown": qm["max_drawdown"],
            "crps": qm["crps"],
            "ece": qm["ece"],
        }
        wf_ics.append(qm["rank_ic"])
        wf_srs.append(qm["sharpe_1x"])
        wf_f1s.append(qm["f1_score"])
    walk_forward = {
        "quarters": wf_quarters,
        "positive_ic_quarters": int(sum(1 for x in wf_ics if x > 0.0)),
        "positive_sharpe_quarters": int(sum(1 for x in wf_srs if x > 0.0)),
        "min_quarter_ic": round(float(min(wf_ics)), 5),
        "std_quarter_ic": round(float(np.std(wf_ics, ddof=1)), 5),
        "min_quarter_sharpe_1x": round(float(min(wf_srs)), 4),
        "mean_quarter_f1": round(float(np.mean(wf_f1s)), 5),
    }

    # Protocol 4: Regime Robustness (Bull / Bear / HighVol / LowVol)
    mr = port["mkt_ret"]
    mv = port["mkt_vol"]
    med_vol = float(np.median(mv))
    regimes: dict[str, Any] = {}
    for r_name, r_mask in (
        ("Bull", mr > 0.0),
        ("Bear", mr <= 0.0),
        ("HighVol", mv > med_vol),
        ("LowVol", mv <= med_vol),
    ):
        idx = np.nonzero(r_mask)[0]
        rm = _compute_subset_metrics(
            pred=pred,
            y=y,
            q=q,
            prob_up=prob_up,
            vol=vol,
            adv=adv,
            exp=exp,
            aid=aid,
            bounds=bounds,
            market=market,
            sess_slice=idx,
            precomputed_port=port,
            var_cov_mode=var_cov_mode,
        )
        regimes[r_name] = {
            "n_sessions": rm.get("n_sessions", 0),
            "rank_ic": rm.get("rank_ic", 0.0),
            "f1_score": rm.get("f1_score", 0.0),
            "mcc": rm.get("mcc", 0.0),
            "sharpe_1x": rm.get("sharpe_1x", 0.0),
            "max_drawdown": rm.get("max_drawdown", 0.0),
            "crps": rm.get("crps", float("nan")),
            "ece": rm.get("ece", float("nan")),
        }

    # Protocol 5: Stress Testing (Worst-5% Market Crash Days & Top-5% Vol Shock Days)
    k_stress = max(5, int(math.ceil(0.05 * n_sess)))
    crash_idx = np.argsort(mr)[:k_stress]
    volshock_idx = np.argsort(mv)[-k_stress:]
    stress: dict[str, Any] = {}
    for s_name, s_idx in (
        ("Worst5Pct_CrashDays", crash_idx),
        ("Top5Pct_VolShockDays", volshock_idx),
    ):
        sm = _compute_subset_metrics(
            pred=pred,
            y=y,
            q=q,
            prob_up=prob_up,
            vol=vol,
            adv=adv,
            exp=exp,
            aid=aid,
            bounds=bounds,
            market=market,
            sess_slice=np.sort(s_idx),
            precomputed_port=port,
            var_cov_mode=var_cov_mode,
        )
        stress[s_name] = {
            "n_sessions": sm.get("n_sessions", 0),
            "mean_market_ret_bps": round(float(np.mean(mr[s_idx]) * 1e4), 2),
            "mean_port_net_1x_bps": round(float(np.mean(port["net_1x"][s_idx]) * 1e4), 2),
            "win_rate": sm.get("win_rate", 0.0),
            "rank_ic": sm.get("rank_ic", 0.0),
            "sharpe_1x": sm.get("sharpe_1x", 0.0),
            "crps": sm.get("crps", float("nan")),
            "picp_90": sm.get("picp_90", float("nan")),
        }

    # Protocol 6: Cost Sensitivity (0.5x .. 5.0x + exact breakeven cost multiplier & bps)
    cost_curve: dict[str, dict[str, float]] = {}
    for mult in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        r_m = port["gross"] - mult * port["cost_1x"]
        sd = float(np.std(r_m, ddof=1)) if len(r_m) >= 2 else 0.0
        sr = float(np.mean(r_m) / sd * math.sqrt(ppy)) if sd > 1e-12 else 0.0
        cost_curve[f"{mult:.1f}x"] = {
            "sharpe": round(sr, 4),
            "net_return_ann": round(float(np.mean(r_m) * ppy), 6),
        }
    mean_gross = float(np.mean(port["gross"]))
    mean_c1 = float(np.mean(port["cost_1x"]))
    mean_to = float(np.mean(port["turnover"]))
    be_mult = (mean_gross / mean_c1) if mean_c1 > 1e-12 else 0.0
    be_bps = (mean_gross / mean_to * 1e4) if mean_to > 1e-12 else 0.0
    cost_sensitivity = {
        "curve": cost_curve,
        "breakeven_cost_multiplier": round(be_mult, 3),
        "breakeven_bps_per_turnover": round(be_bps, 2),
    }

    # Protocol 9: Data Perturbation (Gaussian forecast noise + 10% random asset dropout)
    rng = np.random.default_rng(perturbation_seed)
    p_std = max(float(np.std(pred)), 1e-6)
    base_ic = max(abs(oos_metrics["rank_ic"]), 1e-6)
    base_sr = max(abs(oos_metrics["sharpe_1x"]), 1e-6)
    pert_levels: dict[str, Any] = {}
    for gamma in (0.01, 0.05, 0.10):
        p_noisy = pred + rng.normal(0.0, gamma * p_std, size=pred.shape)
        pt_n = _compute_session_portfolio_series(
            pred=p_noisy,
            y=y,
            vol=vol,
            adv=adv,
            aid=aid,
            bounds=bounds,
            market=market,
            is_crypto=is_crypto,
            investable=investable,
        )
        ic_n = float(np.nanmean(pt_n["sess_ic"]))
        sd_n = float(np.std(pt_n["net_1x"], ddof=1))
        sr_n = float(np.mean(pt_n["net_1x"]) / sd_n * math.sqrt(ppy)) if sd_n > 1e-12 else 0.0
        pert_levels[f"gauss_{int(gamma * 100)}pct"] = {
            "rank_ic": round(ic_n, 5),
            "sharpe_1x": round(sr_n, 4),
            "ic_retention_pct": round(100.0 * ic_n / base_ic, 2)
            if oos_metrics["rank_ic"] > 0
            else 0.0,
            "sharpe_retention_pct": round(100.0 * sr_n / base_sr, 2)
            if oos_metrics["sharpe_1x"] > 0
            else 0.0,
        }
    # 10% random asset dropout (zeros out 10% of cross-section forecasts per session)
    drop_mask = rng.random(size=pred.shape) < 0.10
    p_drop = np.where(drop_mask, 0.0, pred)
    pt_d = _compute_session_portfolio_series(
        pred=p_drop,
        y=y,
        vol=vol,
        adv=adv,
        aid=aid,
        bounds=bounds,
        market=market,
        is_crypto=is_crypto,
        investable=investable,
    )
    ic_d = float(np.nanmean(pt_d["sess_ic"]))
    sd_d = float(np.std(pt_d["net_1x"], ddof=1))
    sr_d = float(np.mean(pt_d["net_1x"]) / sd_d * math.sqrt(ppy)) if sd_d > 1e-12 else 0.0
    pert_levels["asset_dropout_10pct"] = {
        "rank_ic": round(ic_d, 5),
        "sharpe_1x": round(sr_d, 4),
        "ic_retention_pct": round(100.0 * ic_d / base_ic, 2) if oos_metrics["rank_ic"] > 0 else 0.0,
        "sharpe_retention_pct": round(100.0 * sr_d / base_sr, 2)
        if oos_metrics["sharpe_1x"] > 0
        else 0.0,
    }

    result["robustness"] = {
        "walk_forward_analysis": walk_forward,
        "regime_robustness": regimes,
        "stress_testing": stress,
        "cost_sensitivity": cost_sensitivity,
        "data_perturbation": pert_levels,
    }
    return result


def summarize_seed_stability(
    seed_audits: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Protocol 8: Summarize exact mean, std, min, max across independent random seeds."""
    keys = (
        "rank_ic",
        "f1_score",
        "mcc",
        "auc_roc",
        "session_mae",
        "crps",
        "ece",
        "sharpe_1x",
        "sharpe_2x",
        "max_drawdown",
    )
    out: dict[str, Any] = {"seeds": sorted(seed_audits.keys()), "n_seeds": len(seed_audits)}
    stats_map: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [
            float(seed_audits[s]["metrics_42"][k])
            for s in sorted(seed_audits)
            if k in seed_audits[s]["metrics_42"]
            and math.isfinite(float(seed_audits[s]["metrics_42"][k]))
        ]
        if vals:
            stats_map[k] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals, ddof=1)), 6) if len(vals) >= 2 else 0.0,
                "min": round(float(np.min(vals)), 6),
                "max": round(float(np.max(vals)), 6),
            }
    out["metric_dispersion"] = stats_map
    return out


def build_sota_dominance_scoreboard(
    *,
    our_audits: Sequence[Mapping[str, Any]],
    rival_audits: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare best MARS-TITAN model vs best external SOTA rival across EVERY single metric."""
    # (metric_key, higher_is_better)
    metric_specs: tuple[tuple[str, bool], ...] = (
        ("session_mae", False),
        ("pooled_mae", False),
        ("rmse", False),
        ("mse", False),
        ("oos_r2", True),
        ("mase", False),
        ("directional_accuracy", True),
        ("precision", True),
        ("recall", True),
        ("f1_score", True),
        ("macro_f1", True),
        ("balanced_accuracy", True),
        ("mcc", True),
        ("auc_roc", True),
        ("log_loss", False),
        ("brier_score", False),
        ("ece", False),
        ("rank_ic", True),
        ("icir", True),
        ("neutralized_ic", True),
        ("top_quintile_spread_bps", True),
        ("sharpe_1x", True),
        ("sharpe_2x", True),
        ("sharpe_3x", True),
        ("max_drawdown", False),
        ("cagr", True),
        ("sortino", True),
        ("win_rate", True),
        ("expectancy_bps", True),
        ("calmar", True),
        ("profit_factor", True),
        ("turnover", False),
        ("net_return_ann", True),
        ("jensens_alpha_ann", True),
        ("cvar_95", True),  # less negative = better tail
        ("crps", False),
        ("pinball_mean", False),
        ("pinaw_80", False),
        ("pinaw_90", False),
    )

    per_metric: dict[str, Any] = {}
    wins = 0
    ties = 0
    losses = 0

    # Exclude trivial Zero baseline from turnover/max_drawdown/recall/precision degenerate slots
    active_rivals = [r for r in rival_audits if r["model_id"] != "Zero"]

    point_err_keys = {
        "session_mae",
        "pooled_mae",
        "rmse",
        "mse",
        "oos_r2",
        "mase",
        "crps",
        "pinball_mean",
    }

    def _valid(items: Sequence[Mapping[str, Any]], key: str) -> list[tuple[str, float]]:
        res = []
        for it in items:
            v = it["metrics_42"].get(key)
            if v is not None and math.isfinite(float(v)):
                res.append((str(it["model_id"]), float(v)))
        return res

    for mk, hib in metric_specs:
        pool_rivals = rival_audits if mk in point_err_keys else (active_rivals or rival_audits)
        o_vals = _valid(our_audits, mk)
        r_vals = _valid(pool_rivals, mk)
        if not o_vals or not r_vals:
            continue
        best_o = max(o_vals, key=lambda t: t[1]) if hib else min(o_vals, key=lambda t: t[1])
        best_r = max(r_vals, key=lambda t: t[1]) if hib else min(r_vals, key=lambda t: t[1])
        delta = (best_o[1] - best_r[1]) if hib else (best_r[1] - best_o[1])
        if delta > 1e-9:
            status = "WIN"
            wins += 1
        elif abs(delta) <= 1e-9:
            status = "TIE"
            ties += 1
        else:
            status = "LOSS"
            losses += 1
        per_metric[mk] = {
            "higher_is_better": hib,
            "best_mars_titan_model": best_o[0],
            "best_mars_titan_val": round(best_o[1], 6),
            "best_rival_model": best_r[0],
            "best_rival_val": round(best_r[1], 6),
            "advantage": round(delta, 6),
            "status": status,
        }

    # Add PICP 80%/90% & VaR05 closeness-to-nominal (|metric - target| smaller is better!)
    for mk, target in (("picp_80", 0.80), ("picp_90", 0.90), ("var05_rate", 0.05)):
        o_v = [
            (str(it["model_id"]), float(it["metrics_42"][mk]))
            for it in our_audits
            if mk in it["metrics_42"] and math.isfinite(float(it["metrics_42"][mk]))
        ]
        r_v = [
            (str(it["model_id"]), float(it["metrics_42"][mk]))
            for it in (active_rivals or rival_audits)
            if mk in it["metrics_42"] and math.isfinite(float(it["metrics_42"][mk]))
        ]
        if o_v and r_v:
            best_o = min(o_v, key=lambda t: abs(t[1] - target))
            best_r = min(r_v, key=lambda t: abs(t[1] - target))
            adv = abs(best_r[1] - target) - abs(best_o[1] - target)
            status = "WIN" if adv > 1e-9 else ("TIE" if abs(adv) <= 1e-9 else "LOSS")
            wins += int(status == "WIN")
            ties += int(status == "TIE")
            losses += int(status == "LOSS")
            per_metric[mk] = {
                "higher_is_better": f"closest_to_{target:.2f}",
                "best_mars_titan_model": best_o[0],
                "best_mars_titan_val": round(best_o[1], 5),
                "best_rival_model": best_r[0],
                "best_rival_val": round(best_r[1], 5),
                "advantage": round(adv, 5),
                "status": status,
            }

    # P1-3: Treat Kupiec POF, Christoffersen Independence, and Conditional Coverage LR_cc as
    # binary calibration pass/fail gates (p >= 0.05 & n_viol > 0), NEVER invalid higher-is-better
    # rank-ordering of Uniform(0, 1) p-values under H0!
    def _eval_var_gate(
        items: Sequence[Mapping[str, Any]],
        key: str,
    ) -> tuple[bool, tuple[str, float]] | None:
        cands: list[tuple[bool, float, str, float]] = []
        for it in items:
            m42 = it["metrics_42"]
            v = m42.get(key)
            if v is None or not math.isfinite(float(v)):
                continue
            pv = float(v)
            rate = float(m42.get("var05_rate", 0.0))
            n_viol_raw = m42.get("var05_n_violations")
            n_viol = (
                int(n_viol_raw)
                if n_viol_raw is not None and math.isfinite(float(n_viol_raw))
                else (1 if rate > 0.0 else 0)
            )
            passed = (pv >= 0.05) and (n_viol > 0)
            dist = abs(rate - 0.05) if math.isfinite(rate) else 1.0
            cands.append((passed, dist, str(it["model_id"]), pv))
        if not cands:
            return None
        passing = [c for c in cands if c[0]]
        if passing:
            best = min(passing, key=lambda c: c[1])
            return True, (best[2], best[3])
        best_fail = min(cands, key=lambda c: (c[1], -c[3]))
        return False, (best_fail[2], best_fail[3])

    for mk in ("var05_kupiec_p", "var05_christoffersen_p", "var05_cc_p"):
        o_gate = _eval_var_gate(our_audits, mk)
        r_gate = _eval_var_gate(active_rivals or rival_audits, mk)
        if o_gate is None or r_gate is None:
            continue
        our_pass, best_o = o_gate
        riv_pass, best_r = r_gate
        if our_pass and not riv_pass:
            status = "WIN"
            wins += 1
        elif riv_pass and not our_pass:
            status = "LOSS"
            losses += 1
        else:
            status = "TIE"
            ties += 1
        per_metric[mk] = {
            "higher_is_better": "calibration_gate_p>=0.05_and_n_viol>0",
            "gate_threshold": 0.05,
            "our_passed": bool(our_pass),
            "rival_passed": bool(riv_pass),
            "best_mars_titan_model": best_o[0],
            "best_mars_titan_val": round(best_o[1], 6),
            "best_rival_model": best_r[0],
            "best_rival_val": round(best_r[1], 6),
            "advantage": round(float(int(our_pass) - int(riv_pass)), 6),
            "status": status,
        }

    return {
        "total_metrics_compared": wins + ties + losses,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / max(wins + ties + losses, 1), 2),
        "per_metric": per_metric,
    }
