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
    QUANTILE_GRID_VERSION,
    QUANTILE_LEVEL_ATOL,
    QUANTILE_LEVELS_9,
    _compute_portfolio_var05_backtest,
    _normalize_adv_usd,
    _normalize_vol_causal,
    causal_probability_fallback,
    christoffersen_conditional_coverage_test,
    christoffersen_independence_test,
    discrete_crps,
    kupiec_pof_test,
    reorder_quantiles_to_canonical,
    validate_bool_mask,
    validate_probabilities,
    validate_quantile_levels,
    wealth_curve_stats,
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


def _normalize_vol(
    vol: np.ndarray | None,
    n: int,
    bounds: Sequence[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Vol units inferred per session (decision-time cross-section) when `bounds` is given."""
    return _normalize_vol_causal(vol, n, bounds, hi_clip=0.35)


def _target_valid_mask(target_valid: np.ndarray | None, n_rows: int) -> np.ndarray | None:
    """Return a validated bool mask aligned to `n_rows` (fail-closed on malformed masks)."""
    if target_valid is None:
        return None
    return validate_bool_mask(target_valid, n_rows, name="target_valid")


def _scored_row_view(
    mask: np.ndarray,
    bounds: Sequence[tuple[int, int]],
    *,
    min_rows: int = 2,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Row indices + bounds of the label-scored view (rows whose realized target is valid)."""
    parts: list[np.ndarray] = []
    new_b: list[tuple[int, int]] = []
    off = 0
    for lo, hi in bounds:
        idx = np.nonzero(mask[lo:hi])[0] + int(lo)
        if idx.size >= int(min_rows):
            parts.append(idx)
            new_b.append((off, off + int(idx.size)))
            off += int(idx.size)
    return (np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)), new_b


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
    target_valid: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute session-by-session gross returns, per-asset-class Almgren-Chriss costs, and weights.

    P0-2 (zero lookahead): weights `w_t` are formed ONLY from decision-time information
    (forecasts + `investable` at `t`); `target_valid` (which depends on the `t+1` print) is NEVER
    used to drop rows before alignment, centering or weighting. It is applied only when scoring
    realized outcomes: a held position whose label is unresolved keeps its frozen weight and
    trading cost, and its realized return is declared `0.0` (unresolved valuation at entry
    mark). Session IC / MAE / top-quintile spread / market return use valid-label rows only.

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

    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    n_rows = len(pred)
    n_sess = len(bounds)
    ic_mask: np.ndarray | None = None
    if is_crypto is not None:
        ic_mask = validate_bool_mask(is_crypto, n_rows, name="is_crypto")
    cr_aum_usd = cr_cfg["aum_musd"] * 1e6
    inv_mask: np.ndarray | None = (
        validate_bool_mask(investable, n_rows, name="investable")
        if investable is not None
        else None
    )
    tv_mask = _target_valid_mask(target_valid, n_rows)
    y_raw = np.asarray(y, dtype=np.float64).reshape(-1)
    if tv_mask is None:
        y_score = y_raw
    else:
        # Declared unresolved-valuation treatment: realized return 0.0 for unresolved labels.
        y_score = np.where(tv_mask, np.nan_to_num(y_raw, nan=0.0), 0.0)

    w_all = np.zeros(n_rows, dtype=np.float64)
    gross = np.zeros(n_sess, dtype=np.float64)
    cost_1x = np.zeros(n_sess, dtype=np.float64)
    turnover = np.zeros(n_sess, dtype=np.float64)
    mkt_ret = np.zeros(n_sess, dtype=np.float64)
    mkt_vol = np.zeros(n_sess, dtype=np.float64)
    sess_ic = np.zeros(n_sess, dtype=np.float64)
    sess_topq = np.full(n_sess, float("nan"), dtype=np.float64)
    sess_mae_list = np.zeros(n_sess, dtype=np.float64)
    unresolved_gross = np.zeros(n_sess, dtype=np.float64)

    vol_n = _normalize_vol(vol, n_rows, bounds)
    adv_n = _normalize_adv_usd(adv, n_rows, bounds)

    prev_w: dict[int, float] = {}
    prev_v: dict[int, float] = {}
    prev_a: dict[int, float] = {}
    prev_ic: dict[int, bool] = {}

    for s_idx, (lo, hi) in enumerate(bounds):
        if hi <= lo:
            continue
        ps = pred[lo:hi]
        ys = y_score[lo:hi]
        vs = vol_n[lo:hi]
        adv_s = np.maximum(adv_n[lo:hi], 1e4)
        ids = aid[lo:hi].tolist()
        val_s = np.ones(hi - lo, dtype=bool) if tv_mask is None else tv_mask[lo:hi]
        ps_v = ps[val_s]
        ys_v = ys[val_s]

        mkt_ret[s_idx] = float(np.mean(ys_v)) if ys_v.size else 0.0
        mkt_vol[s_idx] = float(np.median(vs))
        sess_ic[s_idx] = _rank_ic_1d(ps_v, ys_v)
        sess_mae_list[s_idx] = float(np.mean(np.abs(ps_v - ys_v))) if ys_v.size else float("nan")

        # P0-2: form top/bottom quintile baskets on FULL decision-time `ps` BEFORE target_valid,
        # then average realized returns over valid-label members of those frozen baskets.
        if len(ps) >= 10:
            q_lo, q_hi = np.quantile(ps, [0.20, 0.80])
            hi_v = (ps >= q_hi) & val_s
            lo_v = (ps <= q_lo) & val_s
            if np.any(hi_v) and np.any(lo_v):
                sess_topq[s_idx] = float(np.mean(ys[hi_v]) - np.mean(ys[lo_v]))

        # Dollar-neutral unit-L1 portfolio weights with strict `investable` weighting gate
        # P0-4: scale-relative constant-signal guard prevents FP64 mean noise from shorting!
        if inv_mask is not None:
            inv_s = inv_mask[lo:hi]
            wt = np.zeros_like(ps)
            if int(np.sum(inv_s)) >= 2:
                p_inv = ps[inv_s]
                ptp_inv = float(np.max(p_inv) - np.min(p_inv))
                sc_inv = max(1.0, float(np.max(np.abs(p_inv))))
                if ptp_inv > 1e-12 * sc_inv:
                    z_inv = p_inv - float(np.mean(p_inv))
                    l1 = float(np.sum(np.abs(z_inv)))
                    if l1 > 1e-12:
                        wt[inv_s] = z_inv / l1
        else:
            wt = np.zeros_like(ps)
            if ps.size >= 2:
                ptp_s = float(np.max(ps) - np.min(ps))
                sc_s = max(1.0, float(np.max(np.abs(ps))))
                if ptp_s > 1e-12 * sc_s:
                    z = ps - float(np.mean(ps))
                    l1 = float(np.sum(np.abs(z)))
                    if l1 > 1e-12:
                        wt = z / l1
        w_all[lo:hi] = wt
        gross[s_idx] = float(np.dot(wt, ys))
        unresolved_gross[s_idx] = float(np.sum(np.abs(wt[~val_s])))

        y_raw_s = y_raw[lo:hi]
        if ic_mask is not None:
            ic_s = ic_mask[lo:hi]
            # Causal per-session AUM: a crypto-only session uses CRYPTO AUM without peeking at
            # whether future sessions contain equities.
            sess_aum_usd = cr_aum_usd if (bool(ic_s.all()) and market != "CRYPTO") else aum_usd
            sp_vec: np.ndarray | float = np.where(ic_s, cr_spread_rate, eq_spread_rate)
            eta_vec: np.ndarray | float = np.where(ic_s, cr_impact_eta, eq_impact_eta)
            st_vec: np.ndarray | float = np.where(ic_s, 0.0, eq_stamp_rate)
            locked = (
                np.isfinite(y_raw_s) & (np.abs(y_raw_s) >= lock_thr) & (~ic_s)
                if market == "CN"
                else np.zeros(len(ys), dtype=bool)
            )
        else:
            ic_s = None
            sess_aum_usd = aum_usd
            sp_vec = eq_spread_rate
            eta_vec = eq_impact_eta
            st_vec = eq_stamp_rate
            locked = (
                np.isfinite(y_raw_s) & (np.abs(y_raw_s) >= lock_thr)
                if market == "CN"
                else np.zeros(len(ys), dtype=bool)
            )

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
            ex_part = np.clip((ex_dw * sess_aum_usd) / ex_adv, 0.0, 1.0)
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

        part = np.clip((dw_act * sess_aum_usd) / adv_s, 0.0, 1.0)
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
        "unresolved_gross": unresolved_gross,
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
    if n == 0:
        return {
            "sharpe_1x": 0.0,
            "sharpe_2x": 0.0,
            "sharpe_3x": 0.0,
            "max_drawdown": 0.0,
            "max_drawdown_additive": 0.0,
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
            "insolvent": False,
        }

    def _sr(r: np.ndarray) -> float:
        if len(r) < 2:
            return 0.0
        sd = float(np.std(r, ddof=1))
        return float(np.mean(r) / sd * math.sqrt(periods_per_year)) if sd > 1e-12 else 0.0

    # Compounded equity & compounded MDD (unified with CAGR, Calmar, granular_evaluator & harness)
    eq_add = np.cumsum(r1)
    peak_add = np.maximum.accumulate(np.r_[0.0, eq_add])[1:]
    mdd_add = float(np.max(peak_add - eq_add)) if n else 0.0

    # P1: exact log1p/expm1 compounding with explicit insolvency at r <= -1 (no -95 % clip).
    ws = wealth_curve_stats(r1, periods_per_year)
    mdd_comp = float(ws["max_drawdown"])
    cagr = float(ws["cagr"])
    net_ret_cum = float(ws["net_return_cum"])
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
    # P1: exact expectancy == mean(r1). Flat (r == 0) sessions are neither wins nor losses, so
    # `win * avg_win - (1 - win) * avg_loss` would charge them the average loss.
    expectancy = float(np.mean(r1))

    sum_pos = float(np.sum(r1[pos_mask])) if np.any(pos_mask) else 0.0
    sum_neg = float(np.sum(np.abs(r1[neg_mask]))) if np.any(neg_mask) else 0.0
    if sum_neg > 1e-12:
        profit_factor = min(sum_pos / sum_neg, 999.0)
    else:
        profit_factor = 999.0 if sum_pos > 0.0 else 0.0

    calmar = float(cagr / max(mdd_comp, 1e-4))

    # Jensen's Alpha: OLS r_p = alpha + beta * r_m + eps (with Newey-West lag-3 t-stat)
    if n < 2:
        alpha_d, beta_m, alpha_t = float(np.mean(r1)), 0.0, 0.0
    else:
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
        "cagr": (round(float(cagr), 6) if math.isfinite(cagr) else float(cagr)),
        "sortino": round(_safe_float(sortino), 4),
        "win_rate": round(_safe_float(win_rate), 5),
        "expectancy_bps": round(_safe_float(expectancy * 1e4), 4),
        "calmar": round(_safe_float(calmar), 4),
        "profit_factor": round(_safe_float(profit_factor), 4),
        "turnover": round(_safe_float(float(np.mean(turnover))), 5),
        "net_return_ann": round(_safe_float(net_ret_ann), 6),
        "net_return_cum": (
            round(float(net_ret_cum), 6) if math.isfinite(net_ret_cum) else float(net_ret_cum)
        ),
        "jensens_alpha_ann": round(_safe_float(alpha_d * periods_per_year), 6),
        "market_beta": round(_safe_float(beta_m), 5),
        "jensens_alpha_tstat": round(_safe_float(alpha_t), 4),
        "cvar_95": round(_safe_float(cvar_95), 6),
        "insolvent": bool(float(ws["insolvent"]) >= 0.5),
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


def _resolve_quantiles(
    q: np.ndarray | None,
    quantile_levels: Any,
    *,
    context: str,
    require_declared_levels: bool = False,
) -> tuple[np.ndarray | None, bool]:
    """Return quantiles in canonical level order (validated) and whether levels were declared.

    P0-1: fail-closed on non-2D or non-9-column quantile arrays; a declared grid is validated
    against `QUANTILE_LEVELS_9` and columns are resolved by level. When `require_declared_levels`
    is True, an unlabeled quantile matrix is rejected fail-closed.
    """
    if q is None:
        return None, quantile_levels is not None
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.ndim != 2:
        raise ValueError(
            f"{context}: quantiles must be 2-D (N, {len(QUANTILE_LEVELS_9)}), "
            f"got shape {q_arr.shape} (fail-closed)"
        )
    if quantile_levels is not None:
        return reorder_quantiles_to_canonical(q_arr, quantile_levels, context=context), True
    if require_declared_levels:
        raise ValueError(
            f"{context}: quantile_levels metadata is required when quantiles are present "
            "(fail-closed P0-1)"
        )
    if q_arr.shape[1] != len(QUANTILE_LEVELS_9):
        raise ValueError(
            f"{context}: quantiles has {q_arr.shape[1]} columns != "
            f"{len(QUANTILE_LEVELS_9)} canonical levels (fail-closed)"
        )
    return q_arr, False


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
    target_valid: np.ndarray | None = None,
    quantile_levels: Any = None,
    require_quantile_levels: bool = False,
) -> dict[str, Any]:
    """Compute ALL 44+ institutional metrics on full eval or any session subset.

    Portfolio economics and VaR use every decision-time row (frozen `w_t`); point, classification,
    calibration, ranking and interval metrics score only rows whose realized label is valid.
    """
    if market not in MARKET_EXEC_PARAMS:
        raise ValueError(f"Unsupported market {market!r}; must be in {VALID_MARKETS_V12}")
    cfg = MARKET_EXEC_PARAMS[market]
    ppy = cfg["periods_per_year"]
    q_can, levels_declared = _resolve_quantiles(
        q,
        quantile_levels,
        context="master_38metrics",
        require_declared_levels=require_quantile_levels,
    )
    tv_full = _target_valid_mask(target_valid, len(pred))
    prob_fallback = prob_up is None
    if prob_up is not None:
        prob_up = validate_probabilities(prob_up, context="master_38metrics prob_up")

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
        q_s = q_can[row_idx] if q_can is not None else None
        pr_s = prob_up[row_idx] if prob_up is not None else None
        v_s = vol[row_idx]
        a_s = adv[row_idx]
        e_s = exp[row_idx] if exp is not None else None
        id_s = aid[row_idx]
        ic_s = is_crypto[row_idx] if is_crypto is not None else None
        inv_s = investable[row_idx] if investable is not None else None
        tv_s = tv_full[row_idx] if tv_full is not None else None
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
            if "unresolved_gross" in precomputed_port:
                port["unresolved_gross"] = precomputed_port["unresolved_gross"][sel]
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
                target_valid=tv_s,
            )
    else:
        p_s, y_s, q_s, pr_s, v_s, a_s, e_s, id_s, b_s, ic_s, inv_s, tv_s = (
            pred,
            y,
            q_can,
            prob_up,
            vol,
            adv,
            exp,
            aid,
            bounds,
            is_crypto,
            investable,
            tv_full,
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
                target_valid=tv_s,
            )
        )

    n_rows_all = len(y_s)
    n_sess = len(b_s)
    if n_rows_all == 0 or n_sess == 0:
        return {"n_sessions": 0, "n_obs": 0}

    # Decision-time probabilities: causal fallback uses the full decision-time panel (never y).
    if pr_s is None:
        pr_s = causal_probability_fallback(p_s, list(b_s))

    # Label-scored view (rows with a matured, valid target) for every label-based metric.
    if tv_s is None:
        sc_idx = np.arange(n_rows_all, dtype=np.int64)
        sc_b = list(b_s)
        n_invalid = 0
    else:
        sc_idx, sc_b = _scored_row_view(tv_s, b_s, min_rows=1)
        n_invalid = int(np.sum(~tv_s))
    p_v = p_s[sc_idx]
    y_v = np.asarray(y_s, dtype=np.float64)[sc_idx]
    q_v = q_s[sc_idx] if q_s is not None else None
    pr_v = np.asarray(pr_s, dtype=np.float64)[sc_idx]
    id_v = id_s[sc_idx]
    n_obs = len(y_v)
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
    unresolved = np.asarray(port.get("unresolved_gross", np.zeros(0)), dtype=np.float64)
    if n_obs == 0:
        nan = float("nan")
        return {
            "n_sessions": n_sess,
            "n_obs": 0,
            "n_decision_rows": int(n_rows_all),
            "n_target_invalid_rows": int(n_invalid),
            "unresolved_gross_exposure_mean": round(float(np.mean(unresolved)), 6)
            if unresolved.size
            else 0.0,
            "quantile_levels_declared": bool(levels_declared),
            "quantile_grid_version": (
                QUANTILE_GRID_VERSION if levels_declared else "undeclared_legacy"
            ),
            "prob_up_causal_fallback": bool(prob_fallback),
            "session_mae": nan,
            "pooled_mae": nan,
            "rmse": nan,
            "mse": nan,
            "oos_r2": nan,
            "oos_r2_demeaned": nan,
            "mase": nan,
            "mase_vs_zero": nan,
            "directional_accuracy": nan,
            "precision": nan,
            "recall": nan,
            "f1_score": nan,
            "macro_f1": nan,
            "balanced_accuracy": nan,
            "mcc": nan,
            "auc_roc": nan,
            "auc_roc_score": nan,
            "log_loss": nan,
            "brier_score": nan,
            "ece": nan,
            "mce": nan,
            "rank_ic": nan,
            "icir": nan,
            "neutralized_ic": nan,
            "top_quintile_spread_bps": nan,
            **econ,
            "crps": nan,
            "pinball_mean": nan,
            "picp_80": nan,
            "picp_90": nan,
            "pinaw_80": nan,
            "pinaw_90": nan,
            "width_80_raw": nan,
            "width_90_raw": nan,
            "quantile_crossings": 0,
            "var05_rate": nan,
            "var05_n_violations": 0,
            "var05_n_risk_bearing_sessions": 0,
            "var05_n_cash_sessions": 0,
            "var05_n_unresolved_sessions": n_sess,
            "var05_kupiec_p": nan,
            "var05_christoffersen_p": nan,
            "var05_cc_p": nan,
            "var05_kupiec_testable": False,
            "var05_chr_testable": False,
            "var05_cc_testable": False,
            "var05_n00": 0,
            "var05_n01": 0,
            "var05_n10": 0,
            "var05_n11": 0,
            "var05_cc_pass": False,
            "var05_calibration_pass": 0.0,
        }

    # --- Group A: Point Error (6 metrics) ---
    err = p_v - y_v
    pooled_mae = float(np.mean(np.abs(err)))
    sess_mae_arr = np.asarray(port["sess_mae"], dtype=np.float64)
    sess_mae_fin = sess_mae_arr[np.isfinite(sess_mae_arr)]
    session_mae = float(np.mean(sess_mae_fin)) if sess_mae_fin.size else pooled_mae
    mse = float(np.mean(err * err))
    rmse = math.sqrt(max(mse, 0.0))
    denom_zero = float(np.sum(y_v * y_v))
    oos_r2 = float(1.0 - float(np.sum(err * err)) / max(denom_zero, 1e-15))
    y_dm = y_v - float(np.mean(y_v))
    oos_r2_dm = float(1.0 - float(np.sum(err * err)) / max(float(np.sum(y_dm * y_dm)), 1e-15))
    mase_lag1, mase_zero = _compute_mase(p_v, y_v, id_v, sc_b)

    # --- Group B: Classification & Calibration (10 metrics) ---
    yb = (y_v > 0.0).astype(np.int64)
    pb = (p_v > 0.0).astype(np.int64)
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

    pr = np.clip(pr_v, 1e-6, 1.0 - 1e-6)
    auc_roc_prob = _exact_auc_roc(pr, yb)
    auc_roc_score = _exact_auc_roc(p_v, yb)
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
    topq_fin = port["sess_topq"][np.isfinite(port["sess_topq"])]
    topq_spread = float(np.mean(topq_fin)) if len(topq_fin) else 0.0

    if e_s is not None and np.asarray(e_s).ndim == 2 and np.asarray(e_s).shape[0] == n_rows_all:
        # P0-2: fit factor neutralization on FULL decision-time cross-section BEFORE target_valid!
        p_neut_all = fn.neutralize_sessions(
            p_s, np.asarray(e_s, dtype=np.float64), b_s, ridge_lambda=1.0, gamma=1.0
        )
        neut_ics = []
        for lo, hi in b_s:
            val_s = np.ones(hi - lo, dtype=bool) if tv_s is None else tv_s[lo:hi]
            neut_ics.append(_rank_ic_1d(p_neut_all[lo:hi][val_s], y_s[lo:hi][val_s]))
        neut_fin = [x for x in neut_ics if math.isfinite(x)]
        neut_ic = float(np.mean(neut_fin)) if neut_fin else rank_ic
    else:
        neut_ic = rank_ic

    # --- Group E: Uncertainty, Intervals & Tail Backtesting ---
    unc: dict[str, Any] = {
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
    if q_s is not None and q_v is not None:
        # P0-1: score the ISSUED canonical columns directly (NEVER silently row-sort crossed
        # quantiles to inflate PICP); parity with granular_evaluator.
        lv = list(QUANTILE_LEVELS_9)
        i10, i90 = lv.index(0.10), lv.index(0.90)
        i05, i95, i50 = lv.index(0.05), lv.index(0.95), lv.index(0.50)
        q_issued_v = np.asarray(q_v, dtype=np.float64)
        q_xings_v = int(np.sum(np.diff(q_issued_v, axis=1) < -1e-7))
        crps_d = discrete_crps(q_issued_v, y_v, levels=QUANTILE_LEVELS_9)
        # Robust 1%-99% target range for PINAW (immune to single-stock outlier spikes)
        y_p01, y_p99 = np.quantile(y_v, [0.01, 0.99])
        y_span = max(float(y_p99 - y_p01), 1e-6)

        q10, q90 = q_issued_v[:, i10], q_issued_v[:, i90]
        q05v, q95v = q_issued_v[:, i05], q_issued_v[:, i95]
        picp_80 = float(np.mean((y_v >= q10) & (y_v <= q90)))
        picp_90 = float(np.mean((y_v >= q05v) & (y_v <= q95v)))
        w80 = float(np.mean(q90 - q10))
        w90 = float(np.mean(q95v - q05v))

        # Portfolio VaR on the FULL decision-time book (frozen w_t, same net P&L as economics).
        q_issued_all = np.asarray(q_s, dtype=np.float64)
        y_score_all = (
            np.asarray(y_s, dtype=np.float64)
            if tv_s is None
            else np.where(tv_s, np.nan_to_num(np.asarray(y_s, dtype=np.float64), nan=0.0), 0.0)
        )
        eff_var_mode = resolve_var_cov_mode(e_s, factor_cov=None, var_cov_mode=var_cov_mode)
        var_diag: dict[str, Any] = {}
        port_viol, _, _ = _compute_portfolio_var05_backtest(
            y_arr=y_score_all,
            q05=q_issued_all[:, i05],
            q50=q_issued_all[:, i50],
            q95=q_issued_all[:, i95],
            w_all=port["w_all"],
            bounds=b_s,
            exposures=e_s,
            factor_cov=None,
            var_cov_mode=eff_var_mode,
            var_ewma_decay=0.94,
            min_factor_rank=MIN_FACTOR_RANK_FOR_FACTOR_COV,
            session_costs=port["cost_1x"],
            tail_adjust=True,
            target_valid=tv_s,
            diagnostics=var_diag,
        )
        kup = kupiec_pof_test(port_viol, 0.05)
        chr_t = christoffersen_independence_test(port_viol)
        cc_t = christoffersen_conditional_coverage_test(port_viol, 0.05)
        n_rb = int(var_diag["n_risk_bearing_sessions"])
        kup_testable = bool(kup["testable"] >= 0.5)
        cc_pass = bool(cc_t["passed"] >= 0.5)
        unc = {
            "crps": round(float(crps_d["crps"]), 6),
            "pinball_mean": round(float(crps_d["pinball_mean"]), 6),
            "picp_80": round(picp_80, 5),
            "picp_90": round(picp_90, 5),
            "pinaw_80": round(w80 / y_span, 5),
            "pinaw_90": round(w90 / y_span, 5),
            "width_80_raw": round(w80, 6),
            "width_90_raw": round(w90, 6),
            "quantile_crossings": q_xings_v,
            # Unavailable (NaN) when no risk-bearing session exists (deterministic cash book).
            "var05_rate": float(kup["rate"]) if kup_testable else float("nan"),
            "var05_n_violations": int(kup["n_violations"]),
            "var05_n_risk_bearing_sessions": n_rb,
            "var05_n_cash_sessions": int(var_diag["n_cash_sessions"]),
            "var05_n_unresolved_sessions": int(var_diag["n_unresolved_sessions"]),
            # P0-5: unrounded FP64 p-values + integer transitions + testability + exact decision.
            "var05_kupiec_p": float(kup["p_value"]),
            "var05_christoffersen_p": float(chr_t["p_value"]),
            "var05_cc_p": float(cc_t["p_value"]),
            "var05_kupiec_testable": kup_testable,
            "var05_chr_testable": bool(chr_t["testable"] >= 0.5),
            "var05_cc_testable": bool(cc_t["testable"] >= 0.5),
            "var05_n00": int(cc_t["n00"]),
            "var05_n01": int(cc_t["n01"]),
            "var05_n10": int(cc_t["n10"]),
            "var05_n11": int(cc_t["n11"]),
            "var05_cc_pass": cc_pass,
            "var05_calibration_pass": float(cc_pass),
        }

    return {
        "n_sessions": n_sess,
        "n_obs": n_obs,
        "n_decision_rows": int(n_rows_all),
        "n_target_invalid_rows": int(n_invalid),
        "unresolved_gross_exposure_mean": round(float(np.mean(unresolved)), 6)
        if unresolved.size
        else 0.0,
        "quantile_levels_declared": bool(levels_declared),
        "quantile_grid_version": (
            QUANTILE_GRID_VERSION if levels_declared else "undeclared_legacy"
        ),
        "prob_up_causal_fallback": bool(prob_fallback),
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
    """LEGACY helper: drop rows whose `target_valid` is False (label-scoring views ONLY).

    P0-2: never call this before portfolio formation — `target_valid` depends on the `t+1` print,
    so dropping rows first lets tomorrow's label availability change today's weights. The master
    auditor now keeps every decision-time row and applies `target_valid` only when scoring.
    """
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


def _parse_scalar_int(raw: Any, *, name: str, allow_negative: bool = False) -> int:
    """Fail-closed parser for scalar exact integers (rejects floats, bools, multi-element)."""
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"{name}: boolean value {raw!r} is not a valid integer (fail-closed)")
    arr = np.asarray(raw)
    if arr.size != 1:
        raise ValueError(
            f"{name}: expected scalar integer (size==1), got shape={arr.shape}, size={arr.size} "
            "(fail-closed)"
        )
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"{name}: expected exact integer dtype, got dtype={arr.dtype} value={arr.tolist()!r} "
            "(fail-closed)"
        )
    val = int(arr.reshape(-1)[0])
    if not allow_negative and val < 0:
        raise ValueError(f"{name}: negative count={val} (fail-closed P0-3)")
    return val


def load_canonical_eval_arrays(
    npz_path: Path,
    *,
    require_quantile_levels: bool = True,
) -> dict[str, Any]:
    """Load canonical `ev_*` arrays from an NPZ with fail-closed `< 2024` seal check."""
    with np.load(str(npz_path), allow_pickle=False) as z:
        days_raw = np.asarray(z["ev_day"])
        if days_raw.dtype == np.bool_ or not np.issubdtype(days_raw.dtype, np.integer):
            raise ValueError(
                f"{npz_path}: ev_day must have integer dtype, got {days_raw.dtype} (fail-closed)"
            )
        days = days_raw.astype(np.int64, copy=False)
        if days.size > 0 and int(np.max(days)) >= SEALED_HOLDOUT_EPOCH_DAY:
            raise ValueError(
                f"SEALED 2024+ HOLDOUT VIOLATION in {npz_path}: max_day={int(np.max(days))}"
            )
        pred = np.asarray(z["ev_pred"], dtype=np.float64)
        y = np.asarray(z["ev_y"], dtype=np.float64)
        tv_raw = (
            validate_bool_mask(z["ev_target_valid"], y.shape[0], name=f"{npz_path}:ev_target_valid")
            if "ev_target_valid" in z.files
            else np.ones(y.shape[0], dtype=bool)
        )
        # Raw producer-side non-finite/out-of-domain counts BEFORE any sanitization: every
        # forecast/quantile/probability row, and labels only where the label is declared valid.
        nan_count = int(np.sum(~np.isfinite(pred))) + int(np.sum(~np.isfinite(y[tv_raw])))
        if "ev_q" in z.files:
            nan_count += int(np.sum(~np.isfinite(np.asarray(z["ev_q"], dtype=np.float64))))
        if "ev_prob_up" in z.files:
            pr_chk = np.asarray(z["ev_prob_up"], dtype=np.float64)
            nan_count += int(np.sum(~np.isfinite(pr_chk) | (pr_chk < 0.0) | (pr_chk > 1.0)))
        for aux_k in ("ev_vol", "ev_adv", "ev_exp"):
            if aux_k in z.files:
                nan_count += int(np.sum(~np.isfinite(np.asarray(z[aux_k], dtype=np.float64))))
        if "ev_raw_nan_count" in z.files:
            prod_ev_nan = _parse_scalar_int(
                z["ev_raw_nan_count"], name=f"{npz_path}:ev_raw_nan_count"
            )
            nan_count += prod_ev_nan
        q_raw = np.asarray(z["ev_q"], dtype=np.float64) if "ev_q" in z.files else None
        q_cols = int(q_raw.shape[1]) if (q_raw is not None and q_raw.ndim == 2) else None
        ql_top = (
            np.asarray(z["quantile_levels"], dtype=np.float64)
            if "quantile_levels" in z.files
            else None
        )
        ql_ev = (
            np.asarray(z["ev_quantile_levels"], dtype=np.float64)
            if "ev_quantile_levels" in z.files
            else None
        )
        ql_valid: list[tuple[float, ...]] = [
            validate_quantile_levels(cand, n_columns=q_cols, context=f"{npz_path} {lbl}")
            for lbl, cand in (("quantile_levels", ql_top), ("ev_quantile_levels", ql_ev))
            if cand is not None
        ]
        if len(ql_valid) == 2 and not np.allclose(
            ql_valid[0], ql_valid[1], rtol=0.0, atol=QUANTILE_LEVEL_ATOL
        ):
            raise ValueError(
                f"{npz_path}: quantile_levels {ql_valid[0]} != ev_quantile_levels "
                f"{ql_valid[1]} (fail-closed)"
            )
        if q_raw is not None and not ql_valid and require_quantile_levels:
            raise ValueError(
                f"{npz_path}: ev_q present without quantile_levels metadata (fail-closed P0-1)"
            )
        q_levels = ql_valid[0] if ql_valid else None
        bounds_raw = np.asarray(z["ev_bounds"], dtype=np.int64)
        bounds = [(int(r[0]), int(r[1])) for r in bounds_raw]
        # Preserve raw finite realized returns on ~target_valid rows so CN limit-lock slippage
        # remains invariant to t+1 target_valid toggles (P&L/scoring still mask via target_valid).
        out: dict[str, Any] = {
            "pred": np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0),
            "y": np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0),
            "q": q_raw,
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
        if q_levels is not None:
            out["quantile_levels"] = q_levels
        if "ev_target_valid" in z.files:
            out["target_valid"] = tv_raw
        if "ev_investable" in z.files:
            out["investable"] = validate_bool_mask(
                z["ev_investable"], len(pred), name=f"{npz_path}:ev_investable"
            )
        if "ev_is_crypto" in z.files:
            out["is_crypto"] = validate_bool_mask(
                z["ev_is_crypto"], len(pred), name=f"{npz_path}:ev_is_crypto"
            )
        # P0-2: NO target_valid row dropping here (decision-time universe is preserved).
        return out


def audit_model_full_38metrics_and_robustness(
    arr: Mapping[str, Any],
    *,
    market: str,
    model_id: str,
    run_robustness: bool = True,
    perturbation_seed: int = 2026,
    var_cov_mode: str = "auto",
    require_quantile_levels: bool = False,
) -> dict[str, Any]:
    """Run FULL 44-metric audit + Walk-Forward, Regime, Stress, Cost Sensitivity & Perturbation.

    P0-2: every decision-time row is kept; `target_valid` (t+1-dependent) is applied only when
    scoring labels, never before weights are formed. P0-1: `arr["quantile_levels"]` (when
    declared) is validated fail-closed against the canonical grid and columns resolved by level.
    """
    arr = dict(arr)
    pred = np.asarray(arr["pred"], dtype=np.float64)
    y_in = np.asarray(arr["y"], dtype=np.float64)
    q = None if arr.get("q") is None else np.asarray(arr["q"], dtype=np.float64)
    q_levels = arr.get("quantile_levels")
    if q is not None:
        q, _ = _resolve_quantiles(
            q,
            q_levels,
            context=f"audit[{model_id}]",
            require_declared_levels=require_quantile_levels,
        )
    q_declared = q_levels is not None
    tv = _target_valid_mask(arr.get("target_valid"), len(pred))
    prob_up = None if arr.get("prob_up") is None else np.asarray(arr["prob_up"], dtype=np.float64)
    vol = np.asarray(arr["vol"], dtype=np.float64)
    adv = np.asarray(arr["adv"], dtype=np.float64)
    exp = None if arr.get("exp") is None else np.asarray(arr["exp"], dtype=np.float64)
    # P0-3: count raw non-finite values BEFORE any normalization/sanitization on direct audits!
    raw_bad = int(np.sum(~np.isfinite(pred)))
    raw_bad += (
        int(np.sum(~np.isfinite(y_in[tv]))) if tv is not None else int(np.sum(~np.isfinite(y_in)))
    )
    if q is not None:
        raw_bad += int(np.sum(~np.isfinite(q)))
    if prob_up is not None:
        raw_bad += int(np.sum(~np.isfinite(prob_up) | (prob_up < 0.0) | (prob_up > 1.0)))
    raw_bad += int(np.sum(~np.isfinite(vol)))
    raw_bad += int(np.sum(~np.isfinite(adv)))
    if exp is not None:
        raw_bad += int(np.sum(~np.isfinite(exp)))
    supp_nan_raw = arr.get("nan_count")
    if supp_nan_raw is not None:
        supp_nan = _parse_scalar_int(supp_nan_raw, name=f"audit[{model_id}]:nan_count")
        eff_nan_count = max(supp_nan, raw_bad)
    else:
        eff_nan_count = raw_bad
    # Fail-closed < 2024 holdout seal directly on in-memory panels (never trust stale max_day!)
    day_raw = arr.get("day")
    max_day_raw = arr.get("max_day")
    if day_raw is not None:
        day_arr_raw = np.asarray(day_raw)
        if day_arr_raw.dtype == np.bool_ or not np.issubdtype(day_arr_raw.dtype, np.integer):
            raise ValueError(
                f"audit[{model_id}]: day array must have integer dtype, got {day_arr_raw.dtype} "
                "(fail-closed)"
            )
        day_arr = day_arr_raw.astype(np.int64, copy=False).reshape(-1)
        if day_arr.shape[0] != len(pred):
            raise ValueError(
                f"audit[{model_id}]: day length {day_arr.shape[0]} != pred length {len(pred)} "
                "(fail-closed)"
            )
        actual_max_day = int(np.max(day_arr)) if day_arr.size else -1
        if actual_max_day >= SEALED_HOLDOUT_EPOCH_DAY:
            raise ValueError(
                f"SEALED 2024+ HOLDOUT VIOLATION in audit[{model_id}]: "
                f"max(day)={actual_max_day} >= {SEALED_HOLDOUT_EPOCH_DAY}"
            )
        if max_day_raw is not None:
            supp_max_day = _parse_scalar_int(
                max_day_raw, name=f"audit[{model_id}]:max_day", allow_negative=True
            )
            if supp_max_day >= SEALED_HOLDOUT_EPOCH_DAY:
                raise ValueError(
                    f"SEALED 2024+ HOLDOUT VIOLATION in audit[{model_id}]: "
                    f"max_day={supp_max_day} >= {SEALED_HOLDOUT_EPOCH_DAY}"
                )
            if supp_max_day != actual_max_day:
                raise ValueError(
                    f"audit[{model_id}]: supplied max_day={supp_max_day} != max(day)="
                    f"{actual_max_day} (fail-closed)"
                )
        verified_max_day = actual_max_day
    elif max_day_raw is not None:
        supp_max_day = _parse_scalar_int(
            max_day_raw, name=f"audit[{model_id}]:max_day", allow_negative=True
        )
        if supp_max_day >= SEALED_HOLDOUT_EPOCH_DAY:
            raise ValueError(
                f"SEALED 2024+ HOLDOUT VIOLATION in audit[{model_id}]: "
                f"max_day={supp_max_day} >= {SEALED_HOLDOUT_EPOCH_DAY}"
            )
        verified_max_day = supp_max_day
    else:
        verified_max_day = -1
    y = y_in
    aid = np.asarray(arr["aid"], dtype=np.int64)
    is_crypto = (
        None
        if arr.get("is_crypto") is None
        else validate_bool_mask(arr["is_crypto"], len(pred), name=f"audit[{model_id}]:is_crypto")
    )
    investable = (
        None
        if arr.get("investable") is None
        else validate_bool_mask(arr["investable"], len(pred), name=f"audit[{model_id}]:investable")
    )
    bounds = [(int(lo), int(hi)) for lo, hi in arr["bounds"]]
    n_sess = len(bounds)
    ppy = MARKET_EXEC_PARAMS[market]["periods_per_year"]
    prob_fallback = prob_up is None
    if prob_up is None:
        # P1: strictly causal decision-time fallback computed ONCE on the full panel.
        prob_up = causal_probability_fallback(pred, bounds)
    else:
        prob_up = validate_probabilities(prob_up, context=f"audit[{model_id}] prob_up")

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
        target_valid=tv,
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
        target_valid=tv,
    )
    oos_metrics["quantile_levels_declared"] = bool(q_declared)
    oos_metrics["quantile_grid_version"] = (
        QUANTILE_GRID_VERSION if q_declared else "undeclared_legacy"
    )
    oos_metrics["prob_up_causal_fallback"] = bool(prob_fallback)
    oos_metrics["nan_count"] = eff_nan_count
    oos_metrics["max_day_verified_lt_2024"] = verified_max_day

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
            is_crypto=is_crypto,
            investable=investable,
            target_valid=tv,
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
    fin_ics = [float(x) for x in wf_ics if x is not None and math.isfinite(float(x))]
    fin_srs = [float(x) for x in wf_srs if x is not None and math.isfinite(float(x))]
    fin_f1s = [float(x) for x in wf_f1s if x is not None and math.isfinite(float(x))]
    walk_forward = {
        "quarters": wf_quarters,
        "positive_ic_quarters": int(sum(1 for x in fin_ics if x > 0.0)),
        "positive_sharpe_quarters": int(sum(1 for x in fin_srs if x > 0.0)),
        "min_quarter_ic": round(float(min(fin_ics)), 5) if fin_ics else float("nan"),
        "std_quarter_ic": (round(float(np.std(fin_ics, ddof=1)), 5) if len(fin_ics) >= 2 else 0.0),
        "min_quarter_sharpe_1x": round(float(min(fin_srs)), 4) if fin_srs else float("nan"),
        "mean_quarter_f1": round(float(np.mean(fin_f1s)), 5) if fin_f1s else float("nan"),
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
            is_crypto=is_crypto,
            investable=investable,
            target_valid=tv,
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
            is_crypto=is_crypto,
            investable=investable,
            target_valid=tv,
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

    # Protocol 9: Data Perturbation (strictly causal per-session forecast noise + 10% dropout)
    base_ic = max(abs(oos_metrics["rank_ic"]), 1e-6)
    base_sr = max(abs(oos_metrics["sharpe_1x"]), 1e-6)
    # Expanding causal per-session SD via Chan/Welford batch merge (immune to catastrophic
    # cancellation on large-offset forecasts such as 255 x 2^20 + 1 x (2^20 + 0.125)).
    causal_p_std = np.empty(len(bounds), dtype=np.float64)
    run_cnt = 0
    run_mean = 0.0
    run_m2 = 0.0
    for s_i, (lo, hi) in enumerate(bounds):
        seg = pred[lo:hi]
        fin = seg[np.isfinite(seg)]
        k = int(fin.size)
        if k > 0:
            m_b = float(np.mean(fin))
            m2_b = float(np.sum((fin - m_b) ** 2))
            if run_cnt == 0:
                run_cnt = k
                run_mean = m_b
                run_m2 = m2_b
            else:
                new_cnt = run_cnt + k
                delta = m_b - run_mean
                run_mean = run_mean + delta * (float(k) / float(new_cnt))
                run_m2 = (
                    run_m2 + m2_b + (delta * delta) * (float(run_cnt) * float(k) / float(new_cnt))
                )
                run_cnt = new_cnt
        if run_cnt >= 2:
            causal_p_std[s_i] = max(math.sqrt(max(run_m2 / float(run_cnt), 0.0)), 1e-6)
        else:
            causal_p_std[s_i] = 1e-6
    pert_levels: dict[str, Any] = {}
    for g_idx, gamma in enumerate((0.01, 0.05, 0.10)):
        rng_g = np.random.default_rng([int(perturbation_seed), g_idx + 1])
        p_noisy = pred.copy()
        for s_i, (lo, hi) in enumerate(bounds):
            if hi > lo:
                p_noisy[lo:hi] = pred[lo:hi] + rng_g.normal(
                    0.0, gamma * float(causal_p_std[s_i]), size=hi - lo
                )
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
            target_valid=tv,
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
    rng_drop = np.random.default_rng([int(perturbation_seed), 99])
    drop_mask = rng_drop.random(size=pred.shape) < 0.10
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
        target_valid=tv,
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

    # Exclude trivial Zero baseline from active-strategy metrics (NEVER fall back to lone Zero!)
    active_rivals = [
        r
        for r in rival_audits
        if not (str(r["model_id"]) == "Zero" or str(r["model_id"]).startswith("Zero__"))
    ]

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
        pool_rivals = rival_audits if mk in point_err_keys else active_rivals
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
            if mk in it["metrics_42"]
            and it["metrics_42"][mk] is not None
            and math.isfinite(float(it["metrics_42"][mk]))
        ]
        r_v = [
            (str(it["model_id"]), float(it["metrics_42"][mk]))
            for it in active_rivals
            if mk in it["metrics_42"]
            and it["metrics_42"][mk] is not None
            and math.isfinite(float(it["metrics_42"][mk]))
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
    _testable_key = {
        "var05_kupiec_p": "var05_kupiec_testable",
        "var05_christoffersen_p": "var05_chr_testable",
        "var05_cc_p": "var05_cc_testable",
    }

    def _exact_cc_p_from_counts(m42: Mapping[str, Any]) -> tuple[float, int] | None:
        if not all(
            k in m42 and m42[k] is not None
            for k in ("var05_n00", "var05_n01", "var05_n10", "var05_n11")
        ):
            return None
        n00 = _parse_scalar_int(m42["var05_n00"], name="var05_n00")
        n01 = _parse_scalar_int(m42["var05_n01"], name="var05_n01")
        n10 = _parse_scalar_int(m42["var05_n10"], name="var05_n10")
        n11 = _parse_scalar_int(m42["var05_n11"], name="var05_n11")
        # Graph-theoretic binary Markov chain constraints (Euler path on {0, 1}):
        # 1) Flow conservation: v_0 - v_{T-1} = n10 - n01 in {-1, 0, +1}.
        # 2) Connectivity: cannot have both 0->0 and 1->1 transitions with zero cross-transitions.
        diff_fl = n10 - n01
        if diff_fl not in (-1, 0, 1):
            raise ValueError(
                f"impossible Markov transition counts ({n00},{n01},{n10},{n11}): "
                f"|n10 - n01| = {abs(diff_fl)} > 1 (fail-closed P0-5)"
            )
        if n01 == 0 and n10 == 0 and n00 > 0 and n11 > 0:
            raise ValueError(
                f"impossible disconnected Markov transition counts ({n00},{n01},{n10},{n11}) "
                "(fail-closed P0-5)"
            )
        m_tr = n00 + n01 + n10 + n11
        n_obs = m_tr + 1
        n_obs_raw = m42.get("var05_n_obs")
        if n_obs_raw is not None:
            n_obs_decl = _parse_scalar_int(n_obs_raw, name="var05_n_obs")
            if n_obs_decl != n_obs:
                raise ValueError(
                    f"inconsistent var05_n_obs={n_obs_decl} vs transition counts "
                    f"({n00},{n01},{n10},{n11}) implying n_obs={n_obs} (fail-closed P0-5)"
                )
        # Exact feasible breach count set from transition topology (v_0 + n01 + n11):
        x_lo = n01 + n11
        x_hi = x_lo + 1
        if m_tr == 0:
            feasible_x: tuple[int, ...] = (0, 1)
        elif diff_fl == 1:
            # n10 == n01 + 1 uniquely forces v_0 = 1, v_{T-1} = 0 -> x = x_hi
            feasible_x = (x_hi,)
        elif diff_fl == -1:
            # n01 == n10 + 1 uniquely forces v_0 = 0, v_{T-1} = 1 -> x = x_lo
            feasible_x = (x_lo,)
        elif n01 == 0:
            # Pure self-loops: either all-0 (x=0) or all-1 (x=n11+1)
            feasible_x = (0,) if n00 > 0 else (x_hi,)
        else:
            feasible_x = (x_lo, x_hi)

        n_v_raw = m42.get("var05_n_violations")
        rate_raw = m42.get("var05_rate")
        x_nv: int | None = None
        if n_v_raw is not None:
            if isinstance(n_v_raw, (bool, np.bool_)):
                raise ValueError(f"invalid boolean var05_n_violations={n_v_raw!r}")
            nv_f = float(n_v_raw)
            if not math.isfinite(nv_f) or abs(nv_f - round(nv_f)) > 0.0:
                raise ValueError(f"non-integer var05_n_violations={n_v_raw!r}")
            x_nv = int(round(nv_f))
            if x_nv not in feasible_x:
                raise ValueError(
                    f"inconsistent var05_n_violations={x_nv} vs transition counts "
                    f"({n00},{n01},{n10},{n11}) (feasible x={feasible_x})"
                )
        x_rt: int | None = None
        if rate_raw is not None and math.isfinite(float(rate_raw)):
            rate_f = float(rate_raw)
            tol_r = min(1e-6, 0.25 / float(n_obs))
            rt_matches = [
                fx for fx in feasible_x if abs(rate_f - float(fx) / float(n_obs)) <= tol_r
            ]
            if len(rt_matches) != 1:
                raise ValueError(
                    f"inconsistent var05_rate={rate_raw} vs transition counts "
                    f"({n00},{n01},{n10},{n11}) (feasible x={feasible_x})"
                )
            x_rt = rt_matches[0]
        if x_nv is not None and x_rt is not None and x_nv != x_rt:
            raise ValueError(
                f"contradictory var05_n_violations={x_nv} vs var05_rate={rate_raw} "
                f"(implies x={x_rt} on n_obs={n_obs}) for counts ({n00},{n01},{n10},{n11})"
            )
        if x_nv is not None:
            x = x_nv
        elif x_rt is not None:
            x = x_rt
        elif len(feasible_x) == 1:
            x = feasible_x[0]
        else:
            # Initial state v[0] is genuinely ambiguous when n01 == n10 >= 1 without x or rate.
            return None
        if (n00 + n01) == 0 or (n10 + n11) == 0 or x <= 0 or x >= n_obs:
            return float("nan"), x
        from scipy.special import xlogy

        p_hat = x / n_obs
        lr_pof = max(
            0.0,
            -2.0
            * float(
                xlogy(n_obs - x, 0.95)
                + xlogy(x, 0.05)
                - xlogy(n_obs - x, 1.0 - p_hat)
                - xlogy(x, p_hat)
            ),
        )
        pi = (n01 + n11) / (n00 + n01 + n10 + n11)
        pi0 = n01 / (n00 + n01)
        pi1 = n11 / (n10 + n11)
        lr_ind = max(
            0.0,
            -2.0
            * float(
                xlogy(n00 + n10, 1.0 - pi)
                + xlogy(n01 + n11, pi)
                - xlogy(n00, 1.0 - pi0)
                - xlogy(n01, pi0)
                - xlogy(n10, 1.0 - pi1)
                - xlogy(n11, pi1)
            ),
        )
        return float(stats.chi2.sf(lr_pof + lr_ind, df=2)), x

    def _eval_var_gate(
        items: Sequence[Mapping[str, Any]],
        key: str,
    ) -> tuple[bool, tuple[str, float | None]] | None:
        """Binary gate from UNROUNDED FP64 p-values, testability, and verified decision.

        P0-5: keeps machine-readable p-values strictly UNROUNDED FP64 (and `None` when untestable,
        never `0.0`). Cross-checks transition counts without overwriting contradictory p-values,
        never drops initial `t=0` breaches, and raises `ValueError` fail-closed on contradictions.
        """
        cands: list[tuple[bool, float, str, float | None]] = []
        for it in items:
            m42 = it["metrics_42"]
            t_key = _testable_key[key]
            testable_raw = m42.get(t_key)
            if key not in m42 and testable_raw is None:
                continue
            raw_v = m42.get(key)
            pv = float("nan") if raw_v is None else float(raw_v)
            has_exact_counts = False
            exact_x: int | None = None
            if key == "var05_cc_p":
                exact_res = _exact_cc_p_from_counts(m42)
                if exact_res is not None:
                    exact_p, exact_x = exact_res
                    has_exact_counts = True
                    if math.isnan(exact_p):
                        if math.isfinite(pv) or testable_raw is True:
                            raise ValueError(
                                f"contradictory var05_cc_p={pv!r} / testable={testable_raw} "
                                f"vs degenerate transition counts for {it['model_id']}"
                            )
                        pv = exact_p
                    elif math.isfinite(pv):
                        # Never silently overwrite a contradictory p_cc (> 6-decimal rounding tol)!
                        if abs(pv - exact_p) > 1e-6:
                            raise ValueError(
                                f"contradictory var05_cc_p={pv!r} vs exact counts "
                                f"p_cc={exact_p!r} for {it['model_id']}"
                            )
                        pv = exact_p
                    else:
                        pv = exact_p
            if testable_raw is None:
                if not math.isfinite(pv):
                    continue  # legacy row without a declared test (e.g. no quantiles)
                testable = True
            else:
                testable = bool(testable_raw) and math.isfinite(pv)
            rate_raw = m42.get("var05_rate")
            rate = float("nan") if rate_raw is None else float(rate_raw)
            n_viol_raw = m42.get("var05_n_violations")
            if exact_x is not None:
                n_viol = exact_x
            elif n_viol_raw is not None and math.isfinite(float(n_viol_raw)):
                n_viol = int(n_viol_raw)
            else:
                n_viol = 1 if (math.isfinite(rate) and rate > 0.0) else 0
            # Fail-closed on unverified rounded 0.05 rows lacking exact transition counts (even if
            # var05_cc_pass=True is stamped!).
            has_bool = key == "var05_cc_p" and m42.get("var05_cc_pass") is not None
            if key == "var05_cc_p" and not has_exact_counts:
                computed_pass = testable and (pv > 0.05) and (n_viol > 0)
            else:
                computed_pass = testable and (pv >= 0.05) and (n_viol > 0)
            if has_bool:
                decl_pass = bool(m42["var05_cc_pass"])
                if decl_pass != computed_pass:
                    raise ValueError(
                        f"contradictory var05_cc_pass={decl_pass} vs computed={computed_pass} "
                        f"(p_cc={pv!r}, testable={testable}, n_viol={n_viol}) for {it['model_id']}"
                    )
                passed = decl_pass
            else:
                passed = computed_pass
            dist = abs(rate - 0.05) if math.isfinite(rate) else 1.0
            pv_out: float | None = float(pv) if (testable and math.isfinite(pv)) else None
            cands.append((passed, dist, str(it["model_id"]), pv_out))
        if not cands:
            return None
        passing = [c for c in cands if c[0]]
        if passing:
            best = min(passing, key=lambda c: c[1])
            return True, (best[2], best[3])
        best_fail = min(cands, key=lambda c: (c[1], -(c[3] if c[3] is not None else -1.0)))
        return False, (best_fail[2], best_fail[3])

    for mk in ("var05_kupiec_p", "var05_christoffersen_p", "var05_cc_p"):
        o_gate = _eval_var_gate(our_audits, mk)
        r_gate = _eval_var_gate(active_rivals, mk)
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
            "best_mars_titan_val": best_o[1],
            "best_mars_titan_val_fp64": best_o[1],
            "best_rival_model": best_r[0],
            "best_rival_val": best_r[1],
            "best_rival_val_fp64": best_r[1],
            "advantage": round(float(int(our_pass) - int(riv_pass)), 6),
            "status": status,
        }

    total_cmp = wins + ties + losses
    out_sb: dict[str, Any] = {
        "available": total_cmp > 0,
        "total_metrics_compared": total_cmp,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / max(total_cmp, 1), 2),
        "per_metric": per_metric,
    }
    if total_cmp == 0:
        out_sb["reason"] = "zero_eligible_rivals" if not rival_audits else "zero_compared_metrics"
    return out_sb
