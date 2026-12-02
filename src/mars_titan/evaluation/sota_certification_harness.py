"""Institutional Statistical Certification Harness for MARS-TITAN (Wave 5).

Zero-leakage, CPU-fast statistical certification engine covering ALL 4 independent
families (`titans_original`, `holographic_brain`, `mmarrs_titan`, `titans_cognitive_core`),
Crown-Jewel 3-Memory Causal MARS-TITAN v3/v4, Carbon-Swarm orthogonal models, and RL agents:

1. Purged & Embargoed CPCV / CSCV Probability of Backtest Overfitting (PBO)
   (Bailey et al. 2015/2017; Lopez de Prado 2018) with exact purging + embargo >= H.
2. True Cumulative-Ledger Deflated Sharpe Ratio (DSR) across ALL deduplicated trials
   from BOTH Neon XHigh + Carbon High swarms (zero cherry-picking, US/CN FM-8 separate).
3. Stationary Block-Bootstrap 95% CIs (Politis & Romano 1994; Politis-White optimal L)
   for OOS Rank-IC, Net Sharpe 1x/2x/3x, Calmar, MaxDD, CVaR_95, and CRPS.
4. Pairwise Diebold-Mariano (Newey-West HAC + HLN small-sample correction) with
   Holm-Bonferroni / BH-FDR adjustment AND Hansen (2005) SPA / White (2000) Reality Check
   / Romano-Wolf StepM via shared Stationary Bootstrap.
5. Selective Prediction / Epistemic Abstention Audit Curve at {100%, 90%, 80%, 70%}
   session and per-asset coverage using strictly causal epistemic uncertainty.
6. Multi-Metric Reliability Scorecard preventing single-metric illusions across 14
   simultaneous statistical, economic, calibration, and zero-NaN gates.

Hard Invariants:
- 2024+ holdout strictly sealed (`epoch_day < 19723`, `2024-01-01`).
- US and CN markets strictly separated (FM-8; CN 10 bps stamp duty on sells, T+1).
- Zero GPU dependency (100% deterministic CPU NumPy/SciPy).
"""

from __future__ import annotations

import argparse
import glob
import gzip
import itertools
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import optimize, stats

from mars_titan.evaluation.granular_evaluator import (
    MARKET_COST_PROFILES,
    get_market_cost_profile,
)

SEALED_HOLDOUT_EPOCH_DAY: int = 19723  # 2024-01-01 (UTC epoch day)
VALID_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")
EULER_MASCHERONI: float = 0.5772156649015329
QUANTILE_LEVELS_9: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
DEFAULT_COVERAGES: tuple[float, ...] = (1.00, 0.90, 0.80, 0.70)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PHASE2_DIR = Path(
    os.environ.get("MARS_TITAN_PHASE2_DIR", str(_REPO_ROOT / "artifacts" / "phase2_lab"))
)
DEFAULT_CARBON_DIR = Path(
    os.environ.get("MARS_TITAN_CARBON_DIR", str(_REPO_ROOT / "artifacts" / "carbon_swarm"))
)

# Deduplicated Neon XHigh JSONL.GZ ledger files
# (`wave3_stage3b_partb_cn_shard.jsonl.gz` is excluded because its 28 runs are merged
# into `wave3_stage3b_taxonomy_mup.jsonl.gz`).
NEON_LEDGER_FILES: tuple[str, ...] = (
    "round_a_us_runs.jsonl.gz",
    "round_b_iter_cn_ensemble.jsonl.gz",
    "wave3_stage2_enrichment_missingness.jsonl.gz",
    "wave3_stage3a_loops_frontier.jsonl.gz",
    "wave3_stage3a_part2_diff_loops.jsonl.gz",
    "wave3_stage3b_taxonomy_mup.jsonl.gz",
    "wave3_stage5_geometry_stage2.jsonl.gz",
    "wave4_innovations_gpu_lab.jsonl.gz",
    "wave4_dca_gpu_lab.jsonl.gz",
    "wave4_dca_cn2013_shard.jsonl.gz",
    "wave4_dca_us2015_shard.jsonl.gz",
    "wave4_mars_titan_3mem_gpu_lab.jsonl.gz",
    "wave4_mars_titan_3mem_cn2013_shard.jsonl.gz",
    "wave4_mars_titan_3mem_us2015_shard.jsonl.gz",
)


class SealedHoldoutViolationError(ValueError):
    """Raised whenever any timestamp touches the sealed >= 2024-01-01 holdout."""


class MarketSeparationViolationError(ValueError):
    """Raised on invalid market identifiers or cross-market US/CN pooling (FM-8)."""


def validate_seal_and_market(
    days: np.ndarray | Sequence[int] | None,
    market: str,
    *,
    sealed_epoch_day: int = SEALED_HOLDOUT_EPOCH_DAY,
) -> np.ndarray | None:
    """Enforce FM-8 market separation and strict pre-2024 holdout seal (fail-closed).

    Returns a canonical `int64` epoch-day array when `days` is supplied, or `None` for
    market-only checks (`days is None`).
    """
    if market not in VALID_MARKETS:
        raise MarketSeparationViolationError(
            f"Invalid market {market!r}; must be strictly one of {VALID_MARKETS} (FM-8)."
        )
    if days is None:
        return None
    from mars_titan.models.mmarrs.pareto_v12_sota import coerce_strict_pre2024_epoch_days

    return coerce_strict_pre2024_epoch_days(
        days,
        day_limit=sealed_epoch_day,
        exc_cls=SealedHoldoutViolationError,
        context=f"market={market}",
    )


def _json_clean(obj: Any) -> Any:
    """Convert nested structures to strict RFC-8259 JSON (NaN/Inf -> None)."""
    if obj is None or isinstance(obj, bool | str | int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, np.generic):
        return _json_clean(obj.item())
    if isinstance(obj, Mapping):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_clean(v) for v in obj]
    return str(obj)


@dataclass(frozen=True)
class ScorecardThresholds:
    """Simultaneous multi-metric reliability thresholds preventing single-metric illusions."""

    min_rank_ic: float = 0.030
    min_neut_ic: float = 0.025
    min_liq3_ic: float = 0.025
    min_sr_1x: float = 2.0
    min_sr_2x: float = 1.0
    max_dd_limit: float = 0.15
    max_crps: float = 0.015
    cov80_range: tuple[float, float] = (0.75, 0.85)
    cov90_range: tuple[float, float] = (0.85, 0.95)
    mz_slope_range: tuple[float, float] = (0.50, 1.50)
    max_pbo: float = 0.25
    min_dsr: float = 0.90
    max_dm_p_value: float = 0.05
    max_nan_count: int = 0


@dataclass
class SessionModelTrace:
    """Session-level OOS evaluation trace (with optional panel arrays for asset abstention)."""

    model_id: str
    market: str
    family: str
    source: str
    session_days: np.ndarray
    session_rank_ic: np.ndarray
    session_neut_ic: np.ndarray
    session_liq3_ic: np.ndarray
    session_gross_ret: np.ndarray
    session_net_ret_1x: np.ndarray
    session_net_ret_2x: np.ndarray
    session_net_ret_3x: np.ndarray
    session_turnover: np.ndarray
    session_crps: np.ndarray
    session_cov80: np.ndarray
    session_cov90: np.ndarray
    mz_slope: float
    nan_count: int
    session_uncertainty: np.ndarray | None = None
    # Optional flat panel arrays for exact per-asset selective abstention & ensembles
    ev_pred: np.ndarray | None = None
    ev_y: np.ndarray | None = None
    ev_q: np.ndarray | None = None
    ev_vol: np.ndarray | None = None
    ev_adv: np.ndarray | None = None
    ev_exp: np.ndarray | None = None
    ev_aid: np.ndarray | None = None
    ev_bounds: np.ndarray | None = None
    asset_uncertainty: np.ndarray | None = None
    cal_pred: np.ndarray | None = None
    cal_y: np.ndarray | None = None
    cal_q: np.ndarray | None = None
    cal_vol: np.ndarray | None = None
    cal_bounds: np.ndarray | None = None
    cal_uncertainty: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_seal_and_market(self.session_days, self.market)


# ---------------------------------------------------------------------------
# Fast Math & Financial Risk Primitives
# ---------------------------------------------------------------------------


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


def _neutralize_session(
    pred: np.ndarray,
    exposures: np.ndarray,
    *,
    ridge_lambda: float = 1.0,
) -> np.ndarray:
    n = len(pred)
    if n < 5 or exposures.ndim != 2 or exposures.shape[0] != n:
        return pred - float(np.mean(pred))
    x = np.nan_to_num(exposures.astype(np.float64), nan=0.0)
    x_aug = np.column_stack((np.ones(n, dtype=np.float64), x))
    k = x_aug.shape[1]
    pen = ridge_lambda * np.eye(k, dtype=np.float64)
    pen[0, 0] = 0.0  # Unpenalized intercept guarantees exact shift invariance
    gram = x_aug.T @ x_aug + pen
    try:
        beta = np.linalg.solve(gram, x_aug.T @ pred.astype(np.float64))
    except np.linalg.LinAlgError:
        return pred - float(np.mean(pred))
    return pred.astype(np.float64) - x_aug @ beta


def _normalize_adv_usd(liquidity: np.ndarray | None, n: int) -> np.ndarray:
    if liquidity is None:
        return np.full(n, 1e7, dtype=np.float64)
    l_raw = np.nan_to_num(np.asarray(liquidity, dtype=np.float64), nan=0.0)
    l_med = float(np.median(l_raw)) if len(l_raw) else 0.0
    if l_med > 50.0:
        return np.clip(l_raw, 1e4, 1e12)
    if l_med >= 6.0:
        return np.exp(np.clip(l_raw, 8.0, 25.0))
    return 1e7 * np.exp(np.clip(l_raw, -4.0, 4.0))


def _normalize_vol_daily(volatility: np.ndarray | None, n: int) -> np.ndarray:
    if volatility is None:
        return np.full(n, 0.02, dtype=np.float64)
    v_raw = np.nan_to_num(np.asarray(volatility, dtype=np.float64), nan=0.02)
    if float(np.min(v_raw)) < 0.0 or float(np.median(v_raw)) > 0.25:
        return 0.02 * np.exp(0.5 * np.clip(v_raw, -3.0, 3.0))
    return np.clip(v_raw, 0.003, 0.25)


def compute_annualized_sharpe(returns: np.ndarray, *, periods_per_year: float = 252.0) -> float:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    return float(np.mean(r) / sd * math.sqrt(periods_per_year)) if sd > 1e-12 else 0.0


def compute_max_drawdown(returns: np.ndarray) -> float:
    """Unified compounded max drawdown: max_t (1 - wealth_t / peak_t)."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return 0.0
    wealth = np.r_[1.0, np.cumprod(1.0 + np.clip(r, -0.95, 5.0))]
    peak = np.maximum.accumulate(wealth)
    dd = (peak - wealth) / np.maximum(peak, 1e-12)
    return float(np.max(dd)) if len(dd) else 0.0


def compute_calmar(returns: np.ndarray, *, periods_per_year: float = 252.0) -> float:
    """Unified compounded Calmar ratio: CAGR / max(compounded_MDD, 1e-6)."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return 0.0
    wealth = np.cumprod(1.0 + np.clip(r, -0.95, 5.0))
    final_w = float(wealth[-1])
    years = float(len(r)) / max(float(periods_per_year), 1.0)
    cagr = float(final_w ** (1.0 / max(years, 1e-6)) - 1.0) if final_w > 0.0 else -1.0
    mdd = compute_max_drawdown(r)
    return float(cagr / max(mdd, 1e-6))


def compute_cvar(returns: np.ndarray, *, alpha: float = 0.05) -> float:
    """Expected Shortfall (CVaR) at left tail `alpha` (negative = loss, e.g. -0.0040)."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return 0.0
    k = max(1, int(math.ceil(alpha * len(r))))
    sorted_r = np.sort(r)
    return float(np.mean(sorted_r[:k]))


def _compute_discrete_crps_rows(
    quantiles: np.ndarray,
    y: np.ndarray,
    levels: tuple[float, ...] = QUANTILE_LEVELS_9,
) -> np.ndarray:
    q = np.sort(np.asarray(quantiles, dtype=np.float64), axis=1)
    tau = np.asarray(levels, dtype=np.float64)[None, :]
    resid = y[:, None] - q
    pb = np.maximum(tau * resid, (tau - 1.0) * resid)
    return 2.0 * np.mean(pb, axis=1)


def _fit_causal_cal_scale_and_conformal(
    cal_pred: np.ndarray,
    cal_y: np.ndarray,
    cal_q: np.ndarray | None,
    cal_vol: np.ndarray | None,
) -> tuple[float, float, float, float]:
    """Strictly causal calibration-only F7-b Huber scale + normalized conformal radii.

    Returns `(scale_lambda, intercept, q_rad80, q_rad90)`. Touches ZERO eval rows.
    """
    p = np.asarray(cal_pred, dtype=np.float64)
    y = np.asarray(cal_y, dtype=np.float64)
    mask = np.isfinite(p) & np.isfinite(y)
    p, y = p[mask], y[mask]
    if len(p) < 20 or float(np.std(p)) <= 1e-12:
        return 1.0, 0.0, 1.281552, 1.644854

    p_c = p - float(np.mean(p))
    y_c = y - float(np.mean(y))
    delta = 0.02

    def _huber_obj(lam: float) -> float:
        r = y_c - lam * p_c
        a = np.abs(r)
        return float(np.mean(np.where(a <= delta, 0.5 * r * r, delta * (a - 0.5 * delta))))

    upper = max(1.0, float(np.std(y_c) / max(np.std(p_c), 1e-8)) * 5.0)
    res = optimize.minimize_scalar(_huber_obj, bounds=(1e-6, upper), method="bounded")
    lam = float(res.x) if res.success and math.isfinite(res.x) and res.x > 0 else 1.0
    intercept = float(np.median(y - lam * p))

    abs_err = np.abs(y - (intercept + lam * p))
    if cal_vol is not None and len(cal_vol) == len(cal_pred):
        scale = _normalize_vol_daily(cal_vol, len(cal_vol))[mask]
    elif cal_q is not None and len(cal_q) == len(cal_pred):
        q_s = np.sort(np.asarray(cal_q, dtype=np.float64)[mask], axis=1)
        scale = np.maximum(q_s[:, 6] - q_s[:, 2], 1e-4) / (2.0 * 1.281552)
    else:
        scale = np.full(len(abs_err), 0.02, dtype=np.float64)
    scores = abs_err / np.maximum(scale, 1e-4)
    n_cal = len(scores)
    lvl80 = min(math.ceil((n_cal + 1) * 0.80) / n_cal, 1.0)
    lvl90 = min(math.ceil((n_cal + 1) * 0.90) / n_cal, 1.0)
    q_rad80 = float(np.quantile(scores, lvl80))
    q_rad90 = float(np.quantile(scores, lvl90))
    return lam, intercept, q_rad80, q_rad90


def _simulate_session_portfolio(
    *,
    pred: np.ndarray,
    y: np.ndarray,
    vol: np.ndarray,
    adv_usd: np.ndarray,
    aids: np.ndarray | None,
    bounds: np.ndarray,
    market: str,
    weights_override: np.ndarray | None = None,
    spread_bps: float | None = None,
    impact_eta: float | None = None,
    aum_musd: float | None = None,
    cn_stamp_tax_bps: float | None = None,
    cn_limit_lock_threshold: float | None = None,
    cn_limit_lock_slippage_bps: float | None = None,
    is_crypto: np.ndarray | None = None,
    investable: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate dollar-neutral portfolio with Almgren-Chriss & per-asset-class costs."""
    mkt_u = str(market).strip().upper()
    prof = get_market_cost_profile(mkt_u)
    cr_prof = MARKET_COST_PROFILES["CRYPTO"]

    eff_spread = float(prof["spread_bps"] if spread_bps is None else spread_bps)
    eff_eta = float(prof["impact_eta"] if impact_eta is None else impact_eta)
    eff_aum_musd = float(prof["aum_musd"] if aum_musd is None else aum_musd)
    eff_stamp = float(prof["stamp_bps"] if cn_stamp_tax_bps is None else cn_stamp_tax_bps)
    eff_lock_thr = float(
        prof["limit_lock_thr"] if cn_limit_lock_threshold is None else cn_limit_lock_threshold
    )
    eff_lock_slip = float(
        prof["limit_lock_slip_bps"]
        if cn_limit_lock_slippage_bps is None
        else cn_limit_lock_slippage_bps
    )

    t_len = len(bounds)
    gross = np.zeros(t_len, dtype=np.float64)
    net1 = np.zeros(t_len, dtype=np.float64)
    net2 = np.zeros(t_len, dtype=np.float64)
    net3 = np.zeros(t_len, dtype=np.float64)
    turnover = np.zeros(t_len, dtype=np.float64)

    eq_spread_rate = eff_spread * 1e-4
    eq_stamp_rate = (eff_stamp * 1e-4) if mkt_u == "CN" else 0.0
    eq_lock_slip = (eff_lock_slip * 1e-4) if mkt_u == "CN" else 0.0
    cr_spread_rate = float(cr_prof["spread_bps"]) * 1e-4
    cr_eta = float(cr_prof["impact_eta"])
    aum_usd = eff_aum_musd * 1e6

    n_rows = len(pred)
    ic_mask = (
        np.asarray(is_crypto, dtype=bool).reshape(-1)
        if (is_crypto is not None and len(is_crypto) == n_rows)
        else None
    )
    inv_mask = (
        np.asarray(investable, dtype=bool).reshape(-1)
        if (investable is not None and len(investable) == n_rows)
        else None
    )

    prev_w_by_id: dict[int, float] = {}
    prev_vol_by_id: dict[int, float] = {}
    prev_adv_by_id: dict[int, float] = {}
    prev_ic_by_id: dict[int, bool] = {}
    prev_w_seg: np.ndarray | None = None

    for s_idx, (lo, hi) in enumerate(bounds):
        lo_i, hi_i = int(lo), int(hi)
        if hi_i <= lo_i:
            continue
        yt = y[lo_i:hi_i]
        vt = vol[lo_i:hi_i]
        adv_t = np.maximum(adv_usd[lo_i:hi_i], 1e4)

        if weights_override is not None:
            wt = weights_override[lo_i:hi_i].copy()
            if inv_mask is not None:
                wt[~inv_mask[lo_i:hi_i]] = 0.0
                s_abs = float(np.sum(np.abs(wt)))
                if s_abs > 1e-12:
                    wt = wt / s_abs
        else:
            pt = pred[lo_i:hi_i]
            finite_m = np.isfinite(pt) & np.isfinite(yt)
            if inv_mask is not None:
                finite_m = finite_m & inv_mask[lo_i:hi_i]
            wt = np.zeros(hi_i - lo_i, dtype=np.float64)
            if int(np.sum(finite_m)) >= 2:
                z = pt[finite_m] - float(np.mean(pt[finite_m]))
                denom = float(np.sum(np.abs(z)))
                if denom > 1e-12:
                    wt[finite_m] = z / denom

        yt_clean = np.nan_to_num(yt, nan=0.0)
        g_ret = float(np.dot(wt, yt_clean))
        if ic_mask is not None:
            ic_s = ic_mask[lo_i:hi_i]
            sp_vec = np.where(ic_s, cr_spread_rate, eq_spread_rate)
            eta_vec = np.where(ic_s, cr_eta, eff_eta)
            st_vec = np.where(ic_s, 0.0, eq_stamp_rate)
            locked = (
                (np.abs(yt_clean) >= eff_lock_thr) & (~ic_s)
                if mkt_u == "CN"
                else np.zeros(len(yt_clean), dtype=bool)
            )
        else:
            ic_s = None
            sp_vec = eq_spread_rate
            eta_vec = eff_eta
            st_vec = eq_stamp_rate
            locked = (
                (np.abs(yt_clean) >= eff_lock_thr)
                if mkt_u == "CN"
                else np.zeros(len(yt_clean), dtype=bool)
            )

        if aids is not None:
            ids_t = aids[lo_i:hi_i].tolist()
            w_prev_al = np.array([prev_w_by_id.get(int(a), 0.0) for a in ids_t], dtype=np.float64)
            dw_act = np.abs(wt - w_prev_al)
            sell_act = np.maximum(w_prev_al - wt, 0.0)
            curr_set = set(ids_t)
            ex_ids = [a for a in prev_w_by_id if a not in curr_set]
            if ex_ids:
                ex_w = np.array([prev_w_by_id[a] for a in ex_ids], dtype=np.float64)
                ex_dw = np.abs(ex_w)
                ex_sell = np.maximum(ex_w, 0.0)
                ex_vol = np.array([prev_vol_by_id.get(a, 0.02) for a in ex_ids], dtype=np.float64)
                ex_adv = np.maximum(
                    np.array([prev_adv_by_id.get(a, 1e7) for a in ex_ids], dtype=np.float64),
                    1e4,
                )
                ex_part = np.clip((ex_dw * aum_usd) / ex_adv, 0.0, 1.0)
                ex_to = float(np.sum(ex_dw))
                if ic_mask is not None:
                    ex_ic = np.array([prev_ic_by_id.get(a, False) for a in ex_ids], dtype=bool)
                    ex_sp = np.where(ex_ic, cr_spread_rate, eq_spread_rate)
                    ex_eta = np.where(ex_ic, cr_eta, eff_eta)
                    ex_st = np.where(ex_ic, 0.0, eq_stamp_rate)
                    ex_lin = float(np.sum(ex_dw * ex_sp) + np.sum(ex_sell * ex_st))
                    ex_imp = float(np.sum(ex_dw * ex_eta * ex_vol * np.sqrt(ex_part)))
                else:
                    ex_lin = float(np.sum(ex_dw) * eq_spread_rate + np.sum(ex_sell) * eq_stamp_rate)
                    ex_imp = float(np.sum(ex_dw * eff_eta * ex_vol * np.sqrt(ex_part)))
            else:
                ex_to = 0.0
                ex_lin = 0.0
                ex_imp = 0.0
            prev_w_by_id = {int(a): float(wv) for a, wv in zip(ids_t, wt, strict=True)}
            prev_vol_by_id = {int(a): float(vv) for a, vv in zip(ids_t, vt, strict=True)}
            prev_adv_by_id = {int(a): float(av) for a, av in zip(ids_t, adv_t, strict=True)}
            if ic_s is not None:
                prev_ic_by_id = {
                    int(a): bool(cv) for a, cv in zip(ids_t, ic_s.tolist(), strict=True)
                }
        else:
            same = prev_w_seg is not None and len(prev_w_seg) == len(wt)
            w_prev_al = prev_w_seg if same else np.zeros_like(wt)
            dw_act = np.abs(wt - w_prev_al)
            sell_act = np.maximum(w_prev_al - wt, 0.0)
            ex_to = 0.0
            ex_lin = 0.0
            ex_imp = 0.0

        part = np.clip((dw_act * aum_usd) / adv_t, 0.0, 1.0)
        c_lin = (
            float(np.sum(dw_act * sp_vec))
            + float(np.sum(sell_act * st_vec))
            + float(np.sum(dw_act[locked]) * eq_lock_slip)
            + ex_lin
        )
        c_imp = float(np.sum(dw_act * eta_vec * vt * np.sqrt(part))) + ex_imp
        c_tot = c_lin + c_imp

        gross[s_idx] = g_ret
        net1[s_idx] = g_ret - c_tot
        net2[s_idx] = g_ret - 2.0 * c_tot
        net3[s_idx] = g_ret - 3.0 * c_tot
        turnover[s_idx] = float(np.sum(dw_act)) + ex_to
        prev_w_seg = wt

    return gross, net1, net2, net3, turnover


def extract_session_trace_from_npz(
    npz_path: str | Path,
    *,
    model_id: str,
    market: str,
    family: str = "unknown",
    source: str = "disk",
    apply_cal_decouple: bool = False,
    spread_bps: float | None = None,
    impact_eta: float | None = None,
    aum_musd: float | None = None,
    cn_stamp_tax_bps: float | None = None,
) -> SessionModelTrace:
    """Load an `.npz` prediction archive and compute exact zero-leakage session traces."""
    z = np.load(Path(npz_path), allow_pickle=False)
    ev_pred_raw = np.asarray(z["ev_pred"], dtype=np.float64)
    ev_y = np.asarray(z["ev_y"], dtype=np.float64)
    if ev_pred_raw.ndim != 1 or ev_y.shape != ev_pred_raw.shape:
        raise SealedHoldoutViolationError(
            f"{npz_path}: invalid ev_pred/ev_y shapes {ev_pred_raw.shape} / {ev_y.shape}"
        )
    if "ev_day" not in z:
        raise SealedHoldoutViolationError(
            f"{npz_path}: missing required per-row `ev_day` array (undated archive rejected)."
        )
    ev_day_i64 = validate_seal_and_market(z["ev_day"], market)
    assert ev_day_i64 is not None
    if ev_day_i64.ndim != 1 or int(ev_day_i64.shape[0]) != int(ev_pred_raw.shape[0]):
        raise SealedHoldoutViolationError(
            f"{npz_path}: `ev_day` length {ev_day_i64.shape} != ev_pred {ev_pred_raw.shape}."
        )

    ev_q_raw = np.asarray(z["ev_q"], dtype=np.float64) if "ev_q" in z else None
    ev_vol = np.asarray(z["ev_vol"], dtype=np.float64) if "ev_vol" in z else None
    ev_adv = np.asarray(z["ev_adv"], dtype=np.float64) if "ev_adv" in z else None
    ev_exp = np.asarray(z["ev_exp"], dtype=np.float64) if "ev_exp" in z else None
    ev_aid = np.asarray(z["ev_aid"], dtype=np.int64) if "ev_aid" in z else None
    ev_bounds = np.asarray(z["ev_bounds"], dtype=np.int64)
    ev_is_crypto = np.asarray(z["ev_is_crypto"], dtype=bool) if "ev_is_crypto" in z else None
    ev_investable = np.asarray(z["ev_investable"], dtype=bool) if "ev_investable" in z else None

    cal_pred = np.asarray(z["cal_pred"], dtype=np.float64) if "cal_pred" in z else None
    cal_y = np.asarray(z["cal_y"], dtype=np.float64) if "cal_y" in z else None
    cal_q = np.asarray(z["cal_q"], dtype=np.float64) if "cal_q" in z else None
    cal_vol = np.asarray(z["cal_vol"], dtype=np.float64) if "cal_vol" in z else None
    cal_bounds = np.asarray(z["cal_bounds"], dtype=np.int64) if "cal_bounds" in z else None

    has_any_cal = any(k.startswith("cal_") for k in z.files)
    if has_any_cal:
        if "cal_day" not in z:
            raise SealedHoldoutViolationError(
                f"{npz_path}: calibration arrays present without required `cal_day`."
            )
        cal_day_i64 = validate_seal_and_market(z["cal_day"], market)
        assert cal_day_i64 is not None
        if cal_day_i64.ndim != 1 or cal_day_i64.size == 0:
            raise SealedHoldoutViolationError(
                f"{npz_path}: `cal_day` must be a non-empty 1-D array, got {cal_day_i64.shape}."
            )
        if ev_day_i64.size > 0 and int(cal_day_i64.max()) >= int(ev_day_i64.min()):
            raise SealedHoldoutViolationError(
                f"{npz_path}: calibration lookahead violation "
                f"(max cal_day={int(cal_day_i64.max())} >= min ev_day={int(ev_day_i64.min())})."
            )
        if cal_pred is not None and int(cal_day_i64.shape[0]) != int(cal_pred.shape[0]):
            raise SealedHoldoutViolationError(
                f"{npz_path}: `cal_day` shape {cal_day_i64.shape} != cal_pred {cal_pred.shape}."
            )
        if cal_y is not None and int(cal_day_i64.shape[0]) != int(cal_y.shape[0]):
            raise SealedHoldoutViolationError(
                f"{npz_path}: `cal_day` shape {cal_day_i64.shape} != cal_y {cal_y.shape}."
            )
        if cal_bounds is not None:
            for c_lo, c_hi in cal_bounds:
                clo_i, chi_i = int(c_lo), int(c_hi)
                if clo_i < 0 or chi_i < clo_i or chi_i > int(cal_day_i64.shape[0]):
                    raise SealedHoldoutViolationError(
                        f"{npz_path}: invalid cal_bounds ({clo_i}, {chi_i})."
                    )
                if chi_i > clo_i and not bool(
                    np.all(cal_day_i64[clo_i:chi_i] == cal_day_i64[clo_i])
                ):
                    raise SealedHoldoutViolationError(
                        f"{npz_path}: non-uniform cal_day within bound ({clo_i}, {chi_i})."
                    )

    nan_count = int(np.sum(~np.isfinite(ev_pred_raw)))
    if ev_q_raw is not None:
        nan_count += int(np.sum(~np.isfinite(ev_q_raw)))

    ev_vol_phys = _normalize_vol_daily(ev_vol, len(ev_pred_raw))
    ev_adv_usd = _normalize_adv_usd(ev_adv, len(ev_pred_raw))

    if apply_cal_decouple and cal_pred is not None and cal_y is not None:
        lam, intercept, q_rad80, q_rad90 = _fit_causal_cal_scale_and_conformal(
            cal_pred, cal_y, cal_q, cal_vol
        )
        ev_pred = intercept + lam * ev_pred_raw
        z9 = np.array(
            [
                -2.326348,
                -1.644854,
                -1.281552,
                -0.67449,
                0.0,
                0.67449,
                1.281552,
                1.644854,
                2.326348,
            ],
            dtype=np.float64,
        )
        rad_scale = 0.5 * (q_rad80 / 1.281552 + q_rad90 / 1.644854)
        ev_q = ev_pred[:, None] + (ev_vol_phys * rad_scale)[:, None] * z9[None, :]
        ev_q[:, 2] = ev_pred - q_rad80 * ev_vol_phys
        ev_q[:, 6] = ev_pred + q_rad80 * ev_vol_phys
        ev_q[:, 1] = ev_pred - q_rad90 * ev_vol_phys
        ev_q[:, 7] = ev_pred + q_rad90 * ev_vol_phys
        ev_q = np.sort(ev_q, axis=1)
    else:
        ev_pred = ev_pred_raw
        ev_q = np.sort(ev_q_raw, axis=1) if ev_q_raw is not None else None

    if ev_q_raw is not None:
        q_raw_s = np.sort(np.nan_to_num(ev_q_raw, nan=0.0), axis=1)
        asset_unc = np.maximum(q_raw_s[:, 6] - q_raw_s[:, 2], 1e-8)
    else:
        asset_unc = ev_vol_phys.copy()

    cal_session_unc: np.ndarray | None = None
    if "cal_uncertainty" in z:
        cal_session_unc = np.asarray(z["cal_uncertainty"], dtype=np.float64)
    elif cal_bounds is not None and len(cal_bounds) > 0:
        cal_asset_unc: np.ndarray | None = None
        if cal_q is not None:
            cq_s = np.sort(np.nan_to_num(cal_q, nan=0.0), axis=1)
            cal_asset_unc = np.maximum(cq_s[:, 6] - cq_s[:, 2], 1e-8)
        elif cal_vol is not None:
            cal_asset_unc = _normalize_vol_daily(cal_vol, len(cal_vol))
        if cal_asset_unc is not None:
            cal_session_unc = np.array(
                [
                    float(np.nanmean(cal_asset_unc[int(lo) : int(hi)]))
                    if int(hi) > int(lo)
                    else 0.0
                    for lo, hi in cal_bounds
                ],
                dtype=np.float64,
            )

    t_len = len(ev_bounds)
    session_days = np.zeros(t_len, dtype=np.int64)
    session_rank_ic = np.zeros(t_len, dtype=np.float64)
    session_neut_ic = np.zeros(t_len, dtype=np.float64)
    session_liq3_ic = np.zeros(t_len, dtype=np.float64)
    session_crps = np.zeros(t_len, dtype=np.float64)
    session_cov80 = np.zeros(t_len, dtype=np.float64)
    session_cov90 = np.zeros(t_len, dtype=np.float64)
    session_unc = np.zeros(t_len, dtype=np.float64)

    row_crps = _compute_discrete_crps_rows(ev_q, ev_y) if ev_q is not None else None

    for s_idx, (lo, hi) in enumerate(ev_bounds):
        lo_i, hi_i = int(lo), int(hi)
        if lo_i < 0 or hi_i <= lo_i or hi_i > int(ev_day_i64.shape[0]):
            raise SealedHoldoutViolationError(
                f"{npz_path}: invalid or empty ev_bounds[{s_idx}]=({lo_i}, {hi_i}) "
                f"for ev_day len={ev_day_i64.shape[0]}."
            )
        if not bool(np.all(ev_day_i64[lo_i:hi_i] == ev_day_i64[lo_i])):
            raise SealedHoldoutViolationError(
                f"{npz_path}: non-uniform ev_day inside ev_bounds[{s_idx}]=({lo_i}, {hi_i})."
            )
        session_days[s_idx] = int(ev_day_i64[lo_i])
        ps = ev_pred[lo_i:hi_i]
        ys = ev_y[lo_i:hi_i]
        session_rank_ic[s_idx] = _rank_ic_1d(ps, ys)
        if ev_exp is not None:
            ps_n = _neutralize_session(ps, ev_exp[lo_i:hi_i])
            session_neut_ic[s_idx] = _rank_ic_1d(ps_n, ys)
        else:
            session_neut_ic[s_idx] = session_rank_ic[s_idx]
        m = hi_i - lo_i
        if m >= 9:
            k_top = max(5, int(math.ceil(m / 3.0)))
            order_liq = np.argsort(ev_adv_usd[lo_i:hi_i], kind="stable")[-k_top:]
            session_liq3_ic[s_idx] = _rank_ic_1d(ps[order_liq], ys[order_liq])
        else:
            session_liq3_ic[s_idx] = session_rank_ic[s_idx]

        if row_crps is not None and ev_q is not None and hi_i > lo_i:
            session_crps[s_idx] = float(np.nanmean(row_crps[lo_i:hi_i]))
            qs = ev_q[lo_i:hi_i]
            session_cov80[s_idx] = float(np.mean((ys >= qs[:, 2]) & (ys <= qs[:, 6])))
            session_cov90[s_idx] = float(np.mean((ys >= qs[:, 1]) & (ys <= qs[:, 7])))
        session_unc[s_idx] = float(np.nanmean(asset_unc[lo_i:hi_i])) if hi_i > lo_i else 0.0

    gross, net1, net2, net3, turnover = _simulate_session_portfolio(
        pred=ev_pred,
        y=ev_y,
        vol=ev_vol_phys,
        adv_usd=ev_adv_usd,
        aids=ev_aid,
        bounds=ev_bounds,
        market=market,
        spread_bps=spread_bps,
        impact_eta=impact_eta,
        aum_musd=aum_musd,
        cn_stamp_tax_bps=cn_stamp_tax_bps,
        is_crypto=ev_is_crypto,
        investable=ev_investable,
    )

    fin_m = np.isfinite(ev_pred) & np.isfinite(ev_y)
    var_p = float(np.var(ev_pred[fin_m])) if int(np.sum(fin_m)) > 2 else 0.0
    if var_p > 1e-12:
        mz_slope = float(np.cov(ev_pred[fin_m], ev_y[fin_m], ddof=0)[0, 1] / var_p)
    else:
        mz_slope = 0.0

    return SessionModelTrace(
        model_id=model_id,
        market=market,
        family=family,
        source=source,
        session_days=session_days,
        session_rank_ic=session_rank_ic,
        session_neut_ic=session_neut_ic,
        session_liq3_ic=session_liq3_ic,
        session_gross_ret=gross,
        session_net_ret_1x=net1,
        session_net_ret_2x=net2,
        session_net_ret_3x=net3,
        session_turnover=turnover,
        session_crps=session_crps,
        session_cov80=session_cov80,
        session_cov90=session_cov90,
        mz_slope=mz_slope,
        nan_count=nan_count,
        session_uncertainty=session_unc,
        ev_pred=ev_pred,
        ev_y=ev_y,
        ev_q=ev_q,
        ev_vol=ev_vol_phys,
        ev_adv=ev_adv_usd,
        ev_exp=ev_exp,
        ev_aid=ev_aid,
        ev_bounds=ev_bounds,
        asset_uncertainty=asset_unc,
        cal_pred=cal_pred,
        cal_y=cal_y,
        cal_q=cal_q,
        cal_vol=cal_vol,
        cal_bounds=cal_bounds,
        cal_uncertainty=cal_session_unc,
        metadata={"npz_path": str(npz_path), "apply_cal_decouple": apply_cal_decouple},
    )


def build_cross_family_ensemble_trace(
    traces: Sequence[SessionModelTrace],
    *,
    model_id: str,
    disagreement_kappa: float = 2.0,
    apply_cal_decouple: bool = True,
    spread_bps: float | None = None,
    impact_eta: float | None = None,
    aum_musd: float | None = None,
    cn_stamp_tax_bps: float | None = None,
) -> SessionModelTrace:
    """Build cross-family epistemic ensemble with exact Var_f(u_f) disagreement uncertainty."""
    if len(traces) < 2:
        raise ValueError("build_cross_family_ensemble_trace requires at least 2 family traces.")
    markets = {t.market for t in traces}
    if len(markets) != 1:
        raise MarketSeparationViolationError(
            f"Refusing to blend across distinct markets {sorted(markets)} (FM-8 violation)."
        )
    market = traces[0].market
    ref = traces[0]
    if ref.ev_pred is None or ref.ev_y is None or ref.ev_bounds is None:
        raise ValueError("Panel arrays (ev_pred, ev_y, ev_bounds) required for ensemble build.")
    n_rows = len(ref.ev_pred)
    bounds = ref.ev_bounds
    for tr in traces[1:]:
        if tr.ev_pred is None or len(tr.ev_pred) != n_rows:
            raise ValueError(
                f"Mismatched eval panel lengths between {ref.model_id} and {tr.model_id}."
            )

    def _std_sessions(arr: np.ndarray, bnds: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float64)
        for lo, hi in bnds:
            lo_i, hi_i = int(lo), int(hi)
            seg = np.nan_to_num(arr[lo_i:hi_i], nan=0.0)
            sd = float(np.std(seg))
            out[lo_i:hi_i] = (seg - float(np.mean(seg))) / max(sd, 1e-8)
        return out

    u_ev = np.stack([_std_sessions(tr.ev_pred, bounds) for tr in traces], axis=0)
    raw_ens_ev = np.mean(u_ev, axis=0)
    epistemic_var_ev = np.var(u_ev, axis=0, ddof=1)
    epistemic_std_ev = np.sqrt(np.maximum(epistemic_var_ev, 1e-12))

    cal_ok = all(tr.cal_pred is not None and tr.cal_bounds is not None for tr in traces)
    u_cal: np.ndarray | None = None
    cal_session_unc: np.ndarray | None = None
    if cal_ok and ref.cal_bounds is not None and len(ref.cal_bounds) > 0:
        u_cal = np.stack(
            [_std_sessions(tr.cal_pred, ref.cal_bounds) for tr in traces],  # type: ignore[arg-type]
            axis=0,
        )
        epistemic_std_cal = np.sqrt(np.maximum(np.var(u_cal, axis=0, ddof=1), 1e-12))
        cal_session_unc = np.array(
            [
                float(np.mean(epistemic_std_cal[int(lo) : int(hi)])) if int(hi) > int(lo) else 0.0
                for lo, hi in ref.cal_bounds
            ],
            dtype=np.float64,
        )

    if apply_cal_decouple and u_cal is not None and ref.cal_y is not None:
        raw_ens_cal = np.mean(u_cal, axis=0)
        lam, intercept, q_rad80, q_rad90 = _fit_causal_cal_scale_and_conformal(
            raw_ens_cal, ref.cal_y, None, ref.cal_vol
        )
        ev_pred = intercept + lam * raw_ens_ev
    else:
        lam, intercept, q_rad80, q_rad90 = 1.0, 0.0, 1.281552, 1.644854
        ev_pred = raw_ens_ev

    ev_vol = ref.ev_vol if ref.ev_vol is not None else np.full(n_rows, 0.02, dtype=np.float64)
    ev_adv = ref.ev_adv if ref.ev_adv is not None else np.full(n_rows, 1e7, dtype=np.float64)
    ev_y = ref.ev_y

    z9 = np.array(
        [-2.326348, -1.644854, -1.281552, -0.67449, 0.0, 0.67449, 1.281552, 1.644854, 2.326348],
        dtype=np.float64,
    )
    rad_scale = 0.5 * (q_rad80 / 1.281552 + q_rad90 / 1.644854)
    ev_q = ev_pred[:, None] + (ev_vol * rad_scale)[:, None] * z9[None, :]
    ev_q[:, 2] = ev_pred - q_rad80 * ev_vol
    ev_q[:, 6] = ev_pred + q_rad80 * ev_vol
    ev_q[:, 1] = ev_pred - q_rad90 * ev_vol
    ev_q[:, 7] = ev_pred + q_rad90 * ev_vol
    ev_q = np.sort(ev_q, axis=1)

    # Disagreement-penalized weights: w_i ~ z_i / (sigma_i^2 + kappa * var_f * bar_sigma^2)
    w_all = np.zeros(n_rows, dtype=np.float64)
    for lo, hi in bounds:
        lo_i, hi_i = int(lo), int(hi)
        z = ev_pred[lo_i:hi_i] - float(np.mean(ev_pred[lo_i:hi_i]))
        vs = ev_vol[lo_i:hi_i]
        bar_v2 = float(np.mean(vs * vs))
        eff_var = vs * vs + float(disagreement_kappa) * epistemic_var_ev[lo_i:hi_i] * bar_v2
        raw_w = z / np.maximum(eff_var, 1e-8)
        raw_w = raw_w - float(np.mean(raw_w))
        denom = float(np.sum(np.abs(raw_w)))
        if denom > 1e-12:
            w_all[lo_i:hi_i] = raw_w / denom

    t_len = len(bounds)
    sess_ric = np.zeros(t_len, dtype=np.float64)
    sess_neut = np.zeros(t_len, dtype=np.float64)
    sess_liq3 = np.zeros(t_len, dtype=np.float64)
    sess_crps = np.zeros(t_len, dtype=np.float64)
    sess_cov80 = np.zeros(t_len, dtype=np.float64)
    sess_cov90 = np.zeros(t_len, dtype=np.float64)
    sess_unc = np.zeros(t_len, dtype=np.float64)
    row_crps = _compute_discrete_crps_rows(ev_q, ev_y)

    for s_idx, (lo, hi) in enumerate(bounds):
        lo_i, hi_i = int(lo), int(hi)
        ps = ev_pred[lo_i:hi_i]
        ys = ev_y[lo_i:hi_i]
        sess_ric[s_idx] = _rank_ic_1d(ps, ys)
        if ref.ev_exp is not None:
            sess_neut[s_idx] = _rank_ic_1d(_neutralize_session(ps, ref.ev_exp[lo_i:hi_i]), ys)
        else:
            sess_neut[s_idx] = sess_ric[s_idx]
        m = hi_i - lo_i
        k_top = max(5, int(math.ceil(m / 3.0)))
        ord_l = np.argsort(ev_adv[lo_i:hi_i], kind="stable")[-k_top:]
        sess_liq3[s_idx] = _rank_ic_1d(ps[ord_l], ys[ord_l])
        sess_crps[s_idx] = float(np.nanmean(row_crps[lo_i:hi_i]))
        qs = ev_q[lo_i:hi_i]
        sess_cov80[s_idx] = float(np.mean((ys >= qs[:, 2]) & (ys <= qs[:, 6])))
        sess_cov90[s_idx] = float(np.mean((ys >= qs[:, 1]) & (ys <= qs[:, 7])))
        sess_unc[s_idx] = float(np.mean(epistemic_std_ev[lo_i:hi_i]))

    gross, net1, net2, net3, turnover = _simulate_session_portfolio(
        pred=ev_pred,
        y=ev_y,
        vol=ev_vol,
        adv_usd=ev_adv,
        aids=ref.ev_aid,
        bounds=bounds,
        market=market,
        weights_override=w_all,
        spread_bps=spread_bps,
        impact_eta=impact_eta,
        aum_musd=aum_musd,
        cn_stamp_tax_bps=cn_stamp_tax_bps,
    )

    var_p = float(np.var(ev_pred))
    mz_slope = float(np.cov(ev_pred, ev_y, ddof=0)[0, 1] / var_p) if var_p > 1e-12 else 0.0
    nan_cnt = int(np.sum(~np.isfinite(ev_pred))) + int(np.sum(~np.isfinite(ev_q)))

    return SessionModelTrace(
        model_id=model_id,
        market=market,
        family="cross_family_ensemble",
        source="ensemble",
        session_days=ref.session_days.copy(),
        session_rank_ic=sess_ric,
        session_neut_ic=sess_neut,
        session_liq3_ic=sess_liq3,
        session_gross_ret=gross,
        session_net_ret_1x=net1,
        session_net_ret_2x=net2,
        session_net_ret_3x=net3,
        session_turnover=turnover,
        session_crps=sess_crps,
        session_cov80=sess_cov80,
        session_cov90=sess_cov90,
        mz_slope=mz_slope,
        nan_count=nan_cnt,
        session_uncertainty=sess_unc,
        ev_pred=ev_pred,
        ev_y=ev_y,
        ev_q=ev_q,
        ev_vol=ev_vol,
        ev_adv=ev_adv,
        ev_exp=ref.ev_exp,
        ev_aid=ref.ev_aid,
        ev_bounds=bounds,
        asset_uncertainty=epistemic_std_ev,
        cal_y=ref.cal_y,
        cal_vol=ref.cal_vol,
        cal_bounds=ref.cal_bounds,
        cal_uncertainty=cal_session_unc,
        metadata={
            "member_ids": [t.model_id for t in traces],
            "disagreement_kappa": disagreement_kappa,
            "apply_cal_decouple": apply_cal_decouple,
        },
    )


# ---------------------------------------------------------------------------
# 1. Combinatorial Purged Cross-Validation (CPCV) & Purged CSCV-PBO
# ---------------------------------------------------------------------------


def build_purged_embargoed_mask(
    n_samples: int,
    test_mask: np.ndarray,
    *,
    label_horizon: int = 1,
    embargo_sessions: int = 1,
) -> np.ndarray:
    """Build strictly purged & embargoed training mask for any contiguous/multi-block test mask.

    For every contiguous test interval `[t_start, t_end)`:
      - Purge: remove training indices `i` in `[max(0, t_start - label_horizon), t_start)`
        so no training label `[i, i + label_horizon]` overlaps `t_start`.
      - Embargo: remove training indices `i` in `[t_end, min(n_samples, t_end + embargo_sessions))`
        so autocorrelated features immediately after test end do not contaminate training.
    """
    if label_horizon < 1:
        raise ValueError(f"label_horizon must be >= 1; got {label_horizon}.")
    if embargo_sessions < 0:
        raise ValueError(f"embargo_sessions must be >= 0; got {embargo_sessions}.")
    tm = np.asarray(test_mask, dtype=bool)
    if tm.shape != (n_samples,):
        raise ValueError(f"test_mask shape {tm.shape} != ({n_samples},).")

    train_mask = ~tm.copy()
    padded = np.concatenate(([False], tm, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]

    for t_start, t_end in zip(starts, ends, strict=True):
        p_lo = max(0, int(t_start) - int(label_horizon))
        p_hi = int(t_start)
        if p_hi > p_lo:
            train_mask[p_lo:p_hi] = False
        e_lo = int(t_end)
        e_hi = min(n_samples, int(t_end) + int(embargo_sessions))
        if e_hi > e_lo:
            train_mask[e_lo:e_hi] = False

    return train_mask


def compute_purged_cpcv_pbo(
    returns_matrix: np.ndarray,
    *,
    n_groups: int = 8,
    n_test_groups: int | None = None,
    label_horizon: int = 1,
    embargo_sessions: int | None = None,
    periods_per_year: float = 252.0,
    min_train_obs: int = 10,
) -> dict[str, Any]:
    """Compute Purged & Embargoed CPCV distribution and Bailey et al. CSCV-PBO.

    Defaults to symmetric CSCV (`n_groups=8, n_test_groups=4` -> 70 splits) with exact
    purging (`label_horizon`) + embargo (`embargo_sessions >= label_horizon`).
    Passing `n_test_groups=2` computes standard de Prado CPCV split distribution.
    """
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"returns_matrix must be 2D [T, M]; got shape {mat.shape}.")
    t_len, n_strats = mat.shape
    if n_strats < 2:
        raise ValueError(f"CPCV/PBO requires >= 2 strategies; got {n_strats}.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("returns_matrix contains non-finite values.")
    if n_groups < 4:
        raise ValueError(f"n_groups must be >= 4; got {n_groups}.")

    k_test = (n_groups // 2) if n_test_groups is None else int(n_test_groups)
    if not (1 <= k_test < n_groups):
        raise ValueError(f"n_test_groups={k_test} must satisfy 1 <= k < n_groups={n_groups}.")

    eff_embargo = int(label_horizon) if embargo_sessions is None else int(embargo_sessions)
    if eff_embargo < label_horizon:
        raise ValueError(
            f"Institutional embargo ({eff_embargo}) must be >= label_horizon ({label_horizon})."
        )

    groups = np.array_split(np.arange(t_len), n_groups)
    logits: list[float] = []
    chosen_is_sr: list[float] = []
    chosen_oos_sr: list[float] = []
    train_fracs: list[float] = []
    purged_counts: list[int] = []
    oos_all_chosen_ann: list[float] = []
    # Assemble de Prado continuous backtest paths: each group `g` appears in
    # `phi = C(n_groups - 1, k_test - 1)` splits (`N - 1` paths when `k_test == 2`).
    group_oos_segments: dict[int, list[np.ndarray]] = {g: [] for g in range(n_groups)}

    sqrt_ppy = math.sqrt(periods_per_year)

    for test_g in itertools.combinations(range(n_groups), k_test):
        test_mask = np.zeros(t_len, dtype=bool)
        for g in test_g:
            test_mask[groups[g]] = True
        train_mask = build_purged_embargoed_mask(
            t_len,
            test_mask,
            label_horizon=label_horizon,
            embargo_sessions=eff_embargo,
        )
        n_tr = int(np.sum(train_mask))
        n_te = int(np.sum(test_mask))
        if n_tr < min_train_obs or n_te < 5:
            continue

        purged_counts.append(int(t_len - n_te - n_tr))
        train_fracs.append(n_tr / float(t_len))

        r_is = mat[train_mask]
        r_oos = mat[test_mask]

        sd_is = np.std(r_is, axis=0, ddof=1)
        sd_oos = np.std(r_oos, axis=0, ddof=1)
        sr_is = np.where(sd_is > 1e-12, np.mean(r_is, axis=0) / np.maximum(sd_is, 1e-12), 0.0)
        sr_oos = np.where(sd_oos > 1e-12, np.mean(r_oos, axis=0) / np.maximum(sd_oos, 1e-12), 0.0)

        best_is = int(np.argmax(sr_is))
        for g in test_g:
            group_oos_segments[g].append(mat[groups[g], best_is])
        oos_score = float(sr_oos[best_is])
        n_less = float(np.sum(sr_oos < oos_score))
        n_eq = float(np.sum(sr_oos == oos_score))
        rank = 1.0 + n_less + 0.5 * max(n_eq - 1.0, 0.0)
        omega = min(max(rank / (n_strats + 1.0), 1e-6), 1.0 - 1e-6)
        logits.append(math.log(omega / (1.0 - omega)))
        chosen_is_sr.append(float(sr_is[best_is]))
        chosen_oos_sr.append(oos_score)
        oos_all_chosen_ann.append(oos_score * sqrt_ppy)

    if not logits:
        raise ValueError(
            "No valid CPCV splits remained after purging/embargo; reduce n_groups or embargo."
        )

    l_arr = np.asarray(logits, dtype=np.float64)
    is_arr = np.asarray(chosen_is_sr, dtype=np.float64)
    oos_arr = np.asarray(chosen_oos_sr, dtype=np.float64)
    oos_ann = np.asarray(oos_all_chosen_ann, dtype=np.float64)

    n_paths = min(len(group_oos_segments[g]) for g in range(n_groups))
    path_sharpes_ann: list[float] = []
    for p_i in range(n_paths):
        full_path = np.concatenate([group_oos_segments[g][p_i] for g in range(n_groups)])
        path_sharpes_ann.append(
            compute_annualized_sharpe(full_path, periods_per_year=periods_per_year)
        )
    path_arr = np.asarray(path_sharpes_ann, dtype=np.float64)

    deg_slope, deg_intercept = (0.0, float(np.mean(oos_arr)))
    if float(np.ptp(is_arr)) > 1e-12 and len(is_arr) >= 2:
        slope, intercept = np.polyfit(is_arr, oos_arr, 1)
        deg_slope, deg_intercept = float(slope), float(intercept)

    return {
        "pbo": float(np.mean(l_arr <= 0.0)),
        "prob_oos_loss": float(np.mean(oos_arr < 0.0)),
        "logit_median": float(np.median(l_arr)),
        "logit_mean": float(np.mean(l_arr)),
        "degradation_slope": deg_slope,
        "degradation_intercept": deg_intercept,
        "oos_sharpe_ann_mean": float(np.mean(oos_ann)),
        "oos_sharpe_ann_std": float(np.std(oos_ann, ddof=1)) if len(oos_ann) > 1 else 0.0,
        "oos_sharpe_ann_min": float(np.min(oos_ann)),
        "oos_sharpe_ann_p05": float(np.percentile(oos_ann, 5)),
        "oos_sharpe_ann_p50": float(np.percentile(oos_ann, 50)),
        "oos_sharpe_ann_p95": float(np.percentile(oos_ann, 95)),
        "n_backtest_paths": int(n_paths),
        "cpcv_path_sharpe_ann_mean": float(np.mean(path_arr)) if len(path_arr) else 0.0,
        "cpcv_path_sharpe_ann_std": (float(np.std(path_arr, ddof=1)) if len(path_arr) > 1 else 0.0),
        "cpcv_path_sharpe_ann_min": float(np.min(path_arr)) if len(path_arr) else 0.0,
        "n_splits": len(logits),
        "n_groups": n_groups,
        "n_test_groups": k_test,
        "n_strategies": n_strats,
        "n_sessions": t_len,
        "label_horizon": label_horizon,
        "embargo_sessions": eff_embargo,
        "mean_train_fraction": float(np.mean(train_fracs)),
        "min_train_fraction": float(np.min(train_fracs)),
        "mean_purged_and_embargoed_obs": float(np.mean(purged_counts)),
    }


# ---------------------------------------------------------------------------
# 2. True Cumulative-Ledger Deflated Sharpe Ratio (Neon XHigh + Carbon High)
# ---------------------------------------------------------------------------


def _load_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def load_cumulative_trial_ledger(
    *,
    phase2_dir: Path = DEFAULT_PHASE2_DIR,
    carbon_dir: Path = DEFAULT_CARBON_DIR,
) -> dict[str, Any]:
    """Audit EVERY deduplicated trial across Neon XHigh + Carbon High (US/CN/CRYPTO separate)."""
    per_file_counts: dict[str, int] = {}
    counts_by_swarm_market: dict[str, int] = {
        "neon_US": 0,
        "neon_CN": 0,
        "neon_CRYPTO": 0,
        "carbon_US": 0,
        "carbon_CN": 0,
        "carbon_CRYPTO": 0,
    }
    sr_ann_by_market: dict[str, list[float]] = {"US": [], "CN": [], "CRYPTO": []}
    ic_by_market: dict[str, list[float]] = {"US": [], "CN": [], "CRYPTO": []}
    nan_total = 0

    skip_types = {
        "mechanistic_synthesis",
        "wave4_verdict_summary",
        "cka_4x4",
        "cross_family_cka_4x4",
        "summary",
        "kernel_benchmark",
        "paired_ablation_summary",
    }

    for fname in NEON_LEDGER_FILES:
        fp = phase2_dir / fname
        if not fp.is_file():
            continue
        rows = _load_jsonl_gz(fp)
        kept = 0
        for r in rows:
            rtype = str(r.get("record_type", ""))
            if rtype in skip_types or "summary" in rtype:
                continue
            sr = r.get(
                "oos_net_sharpe_1x",
                r.get("net_sr_1x", r.get("s2_net_sr_1x", r.get("net_sharpe_1x"))),
            )
            ic = r.get("oos_rank_ic", r.get("rank_ic", r.get("s2_rank_ic")))
            if sr is None and ic is None:
                continue
            reg = str(r.get("regime") or r.get("market") or "").upper()
            if "CRYPTO" in reg:
                mkt = "CRYPTO"
            elif "CN" in reg:
                mkt = "CN"
            elif "US" in reg:
                mkt = "US"
            else:
                continue
            kept += 1
            counts_by_swarm_market[f"neon_{mkt}"] += 1
            if sr is not None and math.isfinite(float(sr)):
                sr_ann_by_market[mkt].append(float(sr))
            if ic is not None and math.isfinite(float(ic)):
                ic_by_market[mkt].append(float(ic))
            nan_total += int(r.get("oos_nan_count", r.get("nan_count", 0)) or 0)
        per_file_counts[fname] = kept

    carbon_fp = carbon_dir / "carbon_experiments.jsonl.gz"
    if carbon_fp.is_file():
        c_rows = _load_jsonl_gz(carbon_fp)
        kept_c = 0
        for r in c_rows:
            if r.get("record_type") != "model_ablation_run":
                continue
            reg = str(r.get("regime") or r.get("market") or "").upper()
            mkt = (
                "CRYPTO"
                if "CRYPTO" in reg
                else ("CN" if "CN" in reg else ("US" if "US" in reg else ""))
            )
            if not mkt:
                continue
            kept_c += 1
            counts_by_swarm_market[f"carbon_{mkt}"] += 1
            sr = r.get("oos_net_sharpe_1x")
            ic = r.get("oos_rank_ic")
            if sr is not None and math.isfinite(float(sr)):
                sr_ann_by_market[mkt].append(float(sr))
            if ic is not None and math.isfinite(float(ic)):
                ic_by_market[mkt].append(float(ic))
            nan_total += int(r.get("oos_nan_count", 0) or 0)
        per_file_counts["carbon_experiments.jsonl.gz"] = kept_c

    n_us = counts_by_swarm_market["neon_US"] + counts_by_swarm_market["carbon_US"]
    n_cn = counts_by_swarm_market["neon_CN"] + counts_by_swarm_market["carbon_CN"]
    n_crypto = counts_by_swarm_market["neon_CRYPTO"] + counts_by_swarm_market["carbon_CRYPTO"]
    all_sr = sr_ann_by_market["US"] + sr_ann_by_market["CN"] + sr_ann_by_market["CRYPTO"]
    return {
        "n_trials_us": n_us,
        "n_trials_cn": n_cn,
        "n_trials_crypto": n_crypto,
        "n_trials_global": n_us + n_cn + n_crypto,
        "counts_by_swarm_market": counts_by_swarm_market,
        "per_file_counts": per_file_counts,
        "trial_sharpes_annual_us": sr_ann_by_market["US"],
        "trial_sharpes_annual_cn": sr_ann_by_market["CN"],
        "trial_sharpes_annual_crypto": sr_ann_by_market["CRYPTO"],
        "trial_sharpes_annual_global": all_sr,
        "total_nan_count": nan_total,
    }


def estimate_effective_independent_trials(returns_matrix: np.ndarray) -> float:
    """Estimate N_eff independent trials via correlation eigenvalue participation ratio."""
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] <= 1:
        return 1.0
    sd = np.std(mat, axis=0, ddof=1)
    keep = sd > 1e-12
    if int(np.sum(keep)) <= 1:
        return 1.0
    corr = np.corrcoef(mat[:, keep], rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    eigvals = np.maximum(np.linalg.eigvalsh(0.5 * (corr + corr.T)), 0.0)
    s1 = float(np.sum(eigvals))
    s2 = float(np.sum(eigvals * eigvals))
    if s2 <= 1e-15:
        return float(mat.shape[1])
    return float(max(1.0, min(float(mat.shape[1]), (s1 * s1) / s2)))


def compute_cumulative_ledger_dsr(
    returns: np.ndarray,
    *,
    n_trials: int,
    trial_sharpes_annual: Sequence[float] | np.ndarray | None = None,
    periods_per_year: float = 252.0,
    benchmark_sr_annual: float = 0.0,
    strategy_returns_matrix: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio on per-period Sharpes.

    Always computes per-period Sharpe & per-period trial spread `sigma_sr` (never passes
    annualized Sharpe into `sr_se`, preventing saturation bugs).
    Reports BOTH empirical cross-trial variance DSR (`dsr_empirical`) and analytical null
    variance DSR (`dsr_null`), plus Probabilistic Sharpe Ratio (`psr_zero`) & Sharpe haircut.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    sqrt_ppy = math.sqrt(periods_per_year)
    if n < 5 or float(np.std(r, ddof=1)) <= 1e-12:
        return {
            "n_obs": float(n),
            "sr_per_period": 0.0,
            "sr_annual": 0.0,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "n_trials": float(max(int(n_trials), 1)),
            "n_eff_trials": 1.0,
            "psr_zero": 0.5,
            "sr_threshold_emp_annual": 0.0,
            "dsr_empirical": 0.5,
            "haircut_sr_emp_annual": 0.0,
            "sr_threshold_null_annual": 0.0,
            "dsr_null": 0.5,
            "haircut_sr_null_annual": 0.0,
        }

    sr_p = float(np.mean(r) / np.std(r, ddof=1))
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    denom_var = max(1.0 - skew * sr_p + 0.25 * (kurt - 1.0) * sr_p * sr_p, 1e-6)
    sr_se = math.sqrt(denom_var / max(n - 1, 1))

    eff_n = max(int(n_trials), 1)
    ts_p = np.empty(0, dtype=np.float64)
    if trial_sharpes_annual is not None:
        ts_raw = np.asarray(trial_sharpes_annual, dtype=np.float64)
        ts_p = ts_raw[np.isfinite(ts_raw)] / sqrt_ppy
        eff_n = max(eff_n, len(ts_p))

    if eff_n > 1:
        z1 = float(stats.norm.ppf(1.0 - 1.0 / eff_n))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (eff_n * math.e)))
        e_max_z = (1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2
    else:
        e_max_z = 0.0

    bench_p = float(benchmark_sr_annual) / sqrt_ppy
    sigma_null = 1.0 / math.sqrt(max(n - 1, 1))
    # P0-2 guard: degenerate/constant trial Sharpes (e.g. [1.0]*N -> std=0) MUST fall back to
    # analytical Bailey-LdP null variance `1/(T-1)` rather than silently producing zero deflation!
    sigma_emp_raw = float(np.std(ts_p, ddof=1)) if len(ts_p) >= 2 else 0.0
    sigma_emp_fallback = not (
        len(ts_p) >= 2 and math.isfinite(sigma_emp_raw) and sigma_emp_raw > 1e-6
    )
    sigma_emp = sigma_null if sigma_emp_fallback else sigma_emp_raw

    sr_star_emp = bench_p + sigma_emp * e_max_z
    sr_star_null = bench_p + sigma_null * e_max_z

    psr_zero = float(stats.norm.cdf((sr_p - bench_p) / sr_se))
    dsr_emp = float(stats.norm.cdf((sr_p - sr_star_emp) / sr_se))
    dsr_null = float(stats.norm.cdf((sr_p - sr_star_null) / sr_se))

    n_eff_ind = (
        estimate_effective_independent_trials(strategy_returns_matrix)
        if strategy_returns_matrix is not None
        else float(eff_n)
    )

    return {
        "n_obs": float(n),
        "sr_per_period": sr_p,
        "sr_annual": sr_p * sqrt_ppy,
        "skewness": skew,
        "kurtosis": kurt,
        "n_trials": float(eff_n),
        "n_eff_trials": n_eff_ind,
        "psr_zero": psr_zero,
        "sr_std_emp_per_period": sigma_emp,
        "sr_std_emp_fallback_used": 1.0 if sigma_emp_fallback else 0.0,
        "sr_threshold_emp_annual": sr_star_emp * sqrt_ppy,
        "dsr_empirical": dsr_emp,
        "haircut_sr_emp_annual": (sr_p - sr_star_emp) * sqrt_ppy,
        "sr_threshold_null_annual": sr_star_null * sqrt_ppy,
        "dsr_null": dsr_null,
        "haircut_sr_null_annual": (sr_p - sr_star_null) * sqrt_ppy,
    }


# ---------------------------------------------------------------------------
# 3. Stationary Block-Bootstrap 95% CIs (Politis & Romano 1994)
# ---------------------------------------------------------------------------


def estimate_politis_white_block_len(series: np.ndarray) -> float:
    """Politis & White (2004) / Patton-Politis-White (2009) automatic mean block length."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 12:
        return 3.0
    xc = x - float(np.mean(x))
    gamma0 = float(np.dot(xc, xc)) / n
    if gamma0 <= 1e-15:
        return 3.0

    k_max = max(2, min(int(math.ceil(math.sqrt(n))) + 5, n // 3))
    acov = np.array(
        [gamma0] + [float(np.dot(xc[k:], xc[:-k])) / n for k in range(1, k_max + 1)],
        dtype=np.float64,
    )
    acorr = acov / gamma0
    crit = 2.0 * math.sqrt(math.log10(max(n, 10)) / n)
    kn = max(2, int(math.ceil(math.sqrt(math.log10(max(n, 10))))))
    m_hat = k_max
    for m in range(1, max(2, k_max - kn)):
        if np.all(np.abs(acorr[m : m + kn]) < crit):
            m_hat = m
            break
    m_bw = max(2, min(2 * m_hat, k_max))

    g_hat = 0.0
    d_sb = acov[0]
    for k in range(1, m_bw + 1):
        ratio = k / float(m_bw)
        lam = 1.0 if ratio <= 0.5 else 2.0 * (1.0 - ratio)
        g_hat += 2.0 * lam * k * acov[k]
        d_sb += 2.0 * lam * acov[k]
    d_sb_sq = 2.0 * (d_sb * d_sb)
    if d_sb_sq <= 1e-18 or abs(g_hat) <= 1e-18:
        b_opt = max(3.0, n ** (1.0 / 3.0))
    else:
        b_opt = ((2.0 * g_hat * g_hat) / d_sb_sq) ** (1.0 / 3.0) * (n ** (1.0 / 3.0))
    return float(np.clip(b_opt, 3.0, max(3.0, n / 4.0)))


def stationary_bootstrap_indices(
    n_obs: int,
    *,
    n_boot: int = 2000,
    mean_block_len: float = 5.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate Politis-Romano (1994) Stationary Bootstrap index matrix `[n_boot, n_obs]`."""
    if n_obs < 2:
        raise ValueError(f"n_obs must be >= 2; got {n_obs}.")
    if n_boot < 10:
        raise ValueError(f"n_boot must be >= 10; got {n_boot}.")
    p_restart = 1.0 / max(float(mean_block_len), 1.0)
    rng = np.random.default_rng(seed)

    starts = rng.integers(0, n_obs, size=(n_boot, n_obs), dtype=np.int64)
    restart = rng.random(size=(n_boot, n_obs)) < p_restart
    restart[:, 0] = True

    idx = np.empty((n_boot, n_obs), dtype=np.int64)
    idx[:, 0] = starts[:, 0]
    for t in range(1, n_obs):
        cont = (idx[:, t - 1] + 1) % n_obs
        idx[:, t] = np.where(restart[:, t], starts[:, t], cont)
    return idx


def stationary_block_bootstrap_ci(
    series: np.ndarray,
    *,
    stat: Literal["mean", "sharpe", "max_dd", "calmar", "cvar95"] = "mean",
    n_boot: int = 2000,
    mean_block_len: float | None = None,
    alpha: float = 0.05,
    periods_per_year: float = 252.0,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Stationary Block-Bootstrap 95% CI preserving financial autocorrelation."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {
            "point": 0.0,
            "boot_mean": 0.0,
            "boot_se": 0.0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
            "mean_block_len": 3.0,
            "n_boot": float(n_boot),
        }

    block_len = (
        estimate_politis_white_block_len(x)
        if mean_block_len is None
        else max(1.0, float(mean_block_len))
    )
    idx = stationary_bootstrap_indices(n, n_boot=n_boot, mean_block_len=block_len, seed=seed)
    samples = x[idx]
    sqrt_ppy = math.sqrt(periods_per_year)

    if stat == "mean":
        point = float(np.mean(x))
        b_vals = np.mean(samples, axis=1)
    elif stat == "sharpe":
        point = compute_annualized_sharpe(x, periods_per_year=periods_per_year)
        sd = np.std(samples, axis=1, ddof=1)
        b_vals = np.where(
            sd > 1e-12, np.mean(samples, axis=1) / np.maximum(sd, 1e-12) * sqrt_ppy, 0.0
        )
    elif stat == "max_dd":
        point = compute_max_drawdown(x)
        w = np.cumprod(1.0 + np.clip(samples, -0.95, 5.0), axis=1)
        ones = np.ones((n_boot, 1), dtype=np.float64)
        wc = np.concatenate([ones, w], axis=1)
        peak = np.maximum.accumulate(wc, axis=1)
        b_vals = np.max((peak - wc) / np.maximum(peak, 1e-12), axis=1)
    elif stat == "calmar":
        point = compute_calmar(x, periods_per_year=periods_per_year)
        w = np.cumprod(1.0 + np.clip(samples, -0.95, 5.0), axis=1)
        ones = np.ones((n_boot, 1), dtype=np.float64)
        wc = np.concatenate([ones, w], axis=1)
        peak = np.maximum.accumulate(wc, axis=1)
        mdds = np.maximum(np.max((peak - wc) / np.maximum(peak, 1e-12), axis=1), 1e-6)
        years = float(n) / max(float(periods_per_year), 1.0)
        final_w = np.maximum(w[:, -1], 1e-12)
        cagrs = np.power(final_w, 1.0 / max(years, 1e-6)) - 1.0
        b_vals = cagrs / mdds
    elif stat == "cvar95":
        point = compute_cvar(x, alpha=0.05)
        k_tail = max(1, int(math.ceil(0.05 * n)))
        part = np.partition(samples, k_tail - 1, axis=1)[:, :k_tail]
        b_vals = np.mean(part, axis=1)
    else:
        raise ValueError(f"Unsupported bootstrap stat {stat!r}.")

    lo = float(np.percentile(b_vals, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(b_vals, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "point": point,
        "boot_mean": float(np.mean(b_vals)),
        "boot_se": float(np.std(b_vals, ddof=1)),
        "ci_lo": lo,
        "ci_hi": hi,
        "mean_block_len": block_len,
        "n_boot": float(n_boot),
    }


def compute_trace_bootstrap_cis(
    trace: SessionModelTrace,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    periods_per_year: float | None = None,
) -> dict[str, dict[str, float]]:
    """Compute Stationary Block-Bootstrap 95% CIs across all core metrics of a trace."""
    ppy = (
        float(periods_per_year)
        if periods_per_year is not None
        else float(get_market_cost_profile(trace.market)["periods_per_year"])
    )
    return {
        "oos_rank_ic": stationary_block_bootstrap_ci(
            trace.session_rank_ic, stat="mean", n_boot=n_boot, seed=seed
        ),
        "oos_neut_ic": stationary_block_bootstrap_ci(
            trace.session_neut_ic, stat="mean", n_boot=n_boot, seed=seed + 1
        ),
        "oos_liq3_ic": stationary_block_bootstrap_ci(
            trace.session_liq3_ic, stat="mean", n_boot=n_boot, seed=seed + 2
        ),
        "oos_net_sharpe_1x": stationary_block_bootstrap_ci(
            trace.session_net_ret_1x,
            stat="sharpe",
            n_boot=n_boot,
            periods_per_year=ppy,
            seed=seed + 3,
        ),
        "oos_net_sharpe_2x": stationary_block_bootstrap_ci(
            trace.session_net_ret_2x,
            stat="sharpe",
            n_boot=n_boot,
            periods_per_year=ppy,
            seed=seed + 4,
        ),
        "oos_net_sharpe_3x": stationary_block_bootstrap_ci(
            trace.session_net_ret_3x,
            stat="sharpe",
            n_boot=n_boot,
            periods_per_year=ppy,
            seed=seed + 5,
        ),
        "oos_calmar_1x": stationary_block_bootstrap_ci(
            trace.session_net_ret_1x,
            stat="calmar",
            n_boot=n_boot,
            periods_per_year=ppy,
            seed=seed + 6,
        ),
        "oos_max_dd_1x": stationary_block_bootstrap_ci(
            trace.session_net_ret_1x, stat="max_dd", n_boot=n_boot, seed=seed + 7
        ),
        "oos_cvar_95": stationary_block_bootstrap_ci(
            trace.session_net_ret_1x, stat="cvar95", n_boot=n_boot, seed=seed + 8
        ),
        "oos_crps": stationary_block_bootstrap_ci(
            trace.session_crps, stat="mean", n_boot=n_boot, seed=seed + 9
        ),
    }


# ---------------------------------------------------------------------------
# 4. Pairwise Diebold-Mariano (Newey-West HAC + HLN) & Hansen SPA / White RC
# ---------------------------------------------------------------------------


def default_hac_lag(n_obs: int, *, horizon: int = 1) -> int:
    """Standard Newey-West lag rule matching predictive_ability.py: max(h-1, ceil(T^(1/3)))."""
    if n_obs < 1:
        return 1
    root = max(1, int(math.ceil(n_obs ** (1.0 / 3.0))))
    return max(int(horizon) - 1, root)


def newey_west_hac_variance(
    series: np.ndarray,
    *,
    lag: int | None = None,
    horizon: int = 1,
) -> tuple[float, int]:
    """Bartlett-kernel Newey-West HAC long-run variance omega^2."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return 0.0, 0
    l_used = default_hac_lag(n, horizon=horizon) if lag is None else max(0, int(lag))
    l_used = min(l_used, n - 1)
    xc = x - float(np.mean(x))
    gamma0 = float(np.dot(xc, xc)) / n
    lrv = gamma0
    for k in range(1, l_used + 1):
        w = 1.0 - k / float(l_used + 1)
        cov = float(np.dot(xc[k:], xc[:-k])) / n
        lrv += 2.0 * w * cov
    lrv = max(lrv, 1e-12 * max(gamma0, 1.0))
    return float(lrv), l_used


def diebold_mariano_hac_test(
    candidate: np.ndarray,
    benchmark: np.ndarray,
    *,
    higher_is_better: bool = True,
    horizon: int = 1,
    hac_lag: int | None = None,
) -> dict[str, float]:
    """Pairwise Diebold-Mariano (1995) + Harvey-Leybourne-Newbold (1997) HAC test.

    Positive `mean_diff` and positive `dm_hln_stat` ALWAYS mean `candidate` outperforms `benchmark`.
    `p_value_one_sided` tests H1: candidate strictly beats benchmark.
    """
    c = np.asarray(candidate, dtype=np.float64)
    b = np.asarray(benchmark, dtype=np.float64)
    if c.shape != b.shape or c.ndim != 1:
        raise ValueError(f"candidate {c.shape} and benchmark {b.shape} must be equal-length 1D.")
    mask = np.isfinite(c) & np.isfinite(b)
    d = (c[mask] - b[mask]) if higher_is_better else (b[mask] - c[mask])
    n = len(d)
    if n < 3:
        return {
            "n_obs": float(n),
            "mean_diff": 0.0,
            "hac_se": 0.0,
            "hac_lag": 0.0,
            "dm_stat": 0.0,
            "dm_hln_stat": 0.0,
            "p_value_two_sided": 1.0,
            "p_value_one_sided": 0.5,
        }

    mean_d = float(np.mean(d))
    if float(np.ptp(d)) <= 64.0 * np.finfo(np.float64).eps * max(float(np.max(np.abs(d))), 1.0):
        return {
            "n_obs": float(n),
            "mean_diff": mean_d,
            "hac_se": 0.0,
            "hac_lag": 0.0,
            "dm_stat": 0.0,
            "dm_hln_stat": 0.0,
            "p_value_two_sided": 1.0,
            "p_value_one_sided": 0.5,
        }

    lrv, l_used = newey_west_hac_variance(d, lag=hac_lag, horizon=horizon)
    se = math.sqrt(lrv / n)
    dm = mean_d / max(se, 1e-15)
    h = max(1, int(horizon))
    hln_num = n + 1.0 - 2.0 * h + (h * (h - 1.0)) / n
    hln_factor = math.sqrt(max(hln_num / n, 1e-6))
    dm_hln = dm * hln_factor
    df = n - 1
    p_two = float(2.0 * stats.t.sf(abs(dm_hln), df=df))
    p_one = float(stats.t.sf(dm_hln, df=df))
    return {
        "n_obs": float(n),
        "mean_diff": mean_d,
        "hac_se": se,
        "hac_lag": float(l_used),
        "dm_stat": dm,
        "dm_hln_stat": dm_hln,
        "p_value_two_sided": p_two,
        "p_value_one_sided": p_one,
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Exact Holm-Bonferroni FWER-adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = float(p_values[idx]) * (m - rank)
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return [float(v) for v in adj]


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    """Exact Benjamini-Hochberg FDR q-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    q = np.empty(m, dtype=np.float64)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = float(p_values[idx]) * m / float(rank + 1)
        running = min(running, val)
        q[idx] = min(1.0, max(0.0, running))
    return [float(v) for v in q]


def hansen_spa_and_reality_check(
    benchmark_series: np.ndarray,
    candidate_matrix: np.ndarray,
    *,
    higher_is_better: bool = True,
    n_boot: int = 2000,
    mean_block_len: float | None = None,
    horizon: int = 1,
    seed: int = 42,
    candidate_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Hansen (2005) SPA (Lower/Consistent/Upper), White (2000) Reality Check & Romano-Wolf StepM.

    Uses shared Politis-Romano Stationary Bootstrap indices across all `M` candidate
    models simultaneously to preserve exact cross-model correlation structure.
    H0: max_k E[d_{t,k}] <= 0 (no candidate beats the benchmark).
    Low p-value (< 0.05) rejects H0 -> genuine superior predictive ability!
    """
    b = np.asarray(benchmark_series, dtype=np.float64)
    c = np.asarray(candidate_matrix, dtype=np.float64)
    if b.ndim != 1 or c.ndim != 2 or c.shape[0] != b.shape[0]:
        raise ValueError(
            f"Expected benchmark (T,) and candidates (T, M); got {b.shape}, {c.shape}."
        )
    t_len, m = c.shape
    if t_len < 10 or m < 1:
        raise ValueError(f"SPA requires T >= 10 and M >= 1; got T={t_len}, M={m}.")

    diff = (c - b[:, None]) if higher_is_better else (b[:, None] - c)
    if not np.all(np.isfinite(diff)):
        raise ValueError("Non-finite values in SPA/RC performance differentials.")

    names = (
        list(candidate_names) if candidate_names is not None else [f"cand_{i}" for i in range(m)]
    )
    d_bar = np.mean(diff, axis=0)
    omega = np.empty(m, dtype=np.float64)
    for k in range(m):
        lrv, _ = newey_west_hac_variance(diff[:, k], horizon=horizon)
        omega[k] = math.sqrt(max(lrv, 1e-18))

    sqrt_t = math.sqrt(float(t_len))
    t_stats = np.where(omega > 1e-12, sqrt_t * d_bar / omega, 0.0)
    t_obs_stud = float(max(0.0, float(np.max(t_stats))))
    t_obs_unstud = float(max(0.0, float(np.max(sqrt_t * d_bar))))
    best_idx = int(np.argmax(t_stats))

    blk_len = (
        estimate_politis_white_block_len(diff[:, best_idx])
        if mean_block_len is None
        else max(1.0, float(mean_block_len))
    )
    idx = stationary_bootstrap_indices(t_len, n_boot=n_boot, mean_block_len=blk_len, seed=seed)

    boot_means = np.empty((n_boot, m), dtype=np.float64)
    chunk = max(1, min(n_boot, int(2_000_000 // max(t_len * m, 1))))
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        sub = diff[idx[start:end]]
        boot_means[start:end] = np.mean(sub, axis=1)

    log_log_t = math.log(max(math.log(float(t_len)), 1.0001))
    thresh_c = -omega * math.sqrt(2.0 * max(log_log_t, 1e-6) / float(t_len))

    shift_lower = np.maximum(d_bar, 0.0)
    shift_consistent = np.where(d_bar >= thresh_c, d_bar, 0.0)
    shift_upper = d_bar

    z_lower = boot_means - shift_lower[None, :]
    z_consistent = boot_means - shift_consistent[None, :]
    z_upper = boot_means - shift_upper[None, :]

    inv_omega = np.where(omega > 1e-12, 1.0 / omega, 0.0)
    stat_l = np.maximum(0.0, np.max(sqrt_t * z_lower * inv_omega[None, :], axis=1))
    stat_c = np.maximum(0.0, np.max(sqrt_t * z_consistent * inv_omega[None, :], axis=1))
    stat_u = np.maximum(0.0, np.max(sqrt_t * z_upper * inv_omega[None, :], axis=1))
    stat_rc_unstud = np.maximum(0.0, np.max(sqrt_t * z_upper, axis=1))

    p_spa_lower = float((1.0 + np.sum(stat_l >= t_obs_stud)) / (n_boot + 1.0))
    p_spa_consistent = float((1.0 + np.sum(stat_c >= t_obs_stud)) / (n_boot + 1.0))
    p_spa_upper = float((1.0 + np.sum(stat_u >= t_obs_stud)) / (n_boot + 1.0))
    p_white_rc_unstud = float((1.0 + np.sum(stat_rc_unstud >= t_obs_unstud)) / (n_boot + 1.0))

    # Romano-Wolf (2005) StepM step-down adjusted p-values (studentized)
    z_stud_u = sqrt_t * z_upper * inv_omega[None, :]
    order_desc = np.argsort(-t_stats)
    rw_pvals = np.ones(m, dtype=np.float64)
    running_p = 0.0
    for step_pos, col_idx in enumerate(order_desc):
        active_cols = order_desc[step_pos:]
        boot_max = np.max(z_stud_u[:, active_cols], axis=1)
        raw_p = float((1.0 + np.sum(boot_max >= t_stats[col_idx])) / (n_boot + 1.0))
        running_p = max(running_p, raw_p)
        rw_pvals[col_idx] = min(1.0, running_p)

    return {
        "n_obs": t_len,
        "n_candidates": m,
        "mean_block_len": blk_len,
        "n_boot": n_boot,
        "best_candidate": names[best_idx],
        "best_t_stat": float(t_stats[best_idx]),
        "spa_stat_studentized": t_obs_stud,
        "p_spa_lower": p_spa_lower,
        "p_spa_consistent": p_spa_consistent,
        "p_spa_upper_white_rc": p_spa_upper,
        "p_white_rc_unstudentized": p_white_rc_unstud,
        "romano_wolf_stepm_pvals": {names[i]: float(rw_pvals[i]) for i in range(m)},
        "candidate_t_stats": {names[i]: float(t_stats[i]) for i in range(m)},
    }


# ---------------------------------------------------------------------------
# 5. Selective Prediction / Epistemic Abstention Audit Curve
# ---------------------------------------------------------------------------


def compute_causal_abstention_mask(
    eval_unc: np.ndarray,
    coverage: float,
    *,
    cal_unc: np.ndarray | None = None,
    warmup_sessions: int = 5,
) -> tuple[np.ndarray, str, float]:
    """Compute strictly causal session keep-mask without full-eval lookahead.

    If out-of-eval `cal_unc` has >= 1 finite value, calibrates a single fixed cutoff
    `tau_cov = np.quantile(cal_unc, coverage)` strictly on `cal_unc` (`"cal_split"`).
    Otherwise falls back strictly causally to the expanding prefix `eval_unc[:t]`
    with safe warmup (`"causal_expanding"`): `keep_mask[t]` depends ONLY on
    `eval_unc[:t]` and `eval_unc[t]`, NEVER on `eval_unc[t+1:]`.
    """
    unc = np.asarray(eval_unc, dtype=np.float64)
    t_len = len(unc)
    cov = float(coverage)
    if not (0.0 < cov <= 1.0):
        raise ValueError(f"coverage must be in (0, 1]; got {cov}.")

    cal_clean = np.empty(0, dtype=np.float64)
    if cal_unc is not None:
        c_arr = np.asarray(cal_unc, dtype=np.float64)
        cal_clean = c_arr[np.isfinite(c_arr)]

    if cal_clean.size > 0:
        calibration_mode = "cal_split"
        tau_cov = float(np.quantile(cal_clean, cov))
        if cov >= 1.0 - 1e-12:
            keep_mask = np.ones(t_len, dtype=bool)
        else:
            keep_mask = np.isfinite(unc) & (unc <= tau_cov)
        return keep_mask, calibration_mode, tau_cov

    calibration_mode = "causal_expanding"
    if t_len == 0:
        return np.zeros(0, dtype=bool), calibration_mode, float("nan")
    if cov >= 1.0 - 1e-12:
        fin_u = unc[np.isfinite(unc)]
        tau_cov = float(np.max(fin_u)) if fin_u.size > 0 else float("nan")
        return np.ones(t_len, dtype=bool), calibration_mode, tau_cov

    eff_warmup = min(max(1, int(warmup_sessions)), t_len)
    keep_mask = np.zeros(t_len, dtype=bool)
    tau_hist: list[float] = []
    for t in range(t_len):
        if t < eff_warmup:
            keep_mask[t] = True
            continue
        hist = unc[:t]
        hist_fin = hist[np.isfinite(hist)]
        if hist_fin.size == 0:
            keep_mask[t] = bool(np.isfinite(unc[t]))
            continue
        tau_t = float(np.quantile(hist_fin, cov))
        tau_hist.append(tau_t)
        keep_mask[t] = bool(np.isfinite(unc[t]) and unc[t] <= tau_t)

    tau_cov = float(tau_hist[-1]) if tau_hist else float("nan")
    return keep_mask, calibration_mode, tau_cov


def selective_abstention_audit(
    trace: SessionModelTrace,
    *,
    coverages: Sequence[float] = DEFAULT_COVERAGES,
    mode: Literal["session", "asset"] = "session",
    session_uncertainty: np.ndarray | None = None,
    asset_uncertainty: np.ndarray | None = None,
    cal_unc: np.ndarray | None = None,
    warmup_sessions: int = 5,
    return_masks: bool = False,
    spread_bps: float | None = None,
    impact_eta: float | None = None,
    aum_musd: float | None = None,
    cn_stamp_tax_bps: float | None = None,
    periods_per_year: float | None = None,
) -> dict[str, Any]:
    """Evaluate Selective Prediction / Epistemic Abstention at {100%, 90%, 80%, 70%} coverage.

    Abstains strictly causally on the highest epistemic-uncertainty sessions or assets
    (calibrating `tau_cov` strictly on out-of-eval `cal_unc` when available, or strictly
    causally on the expanding prefix `unc[:t]` with safe warmup — NEVER full-eval
    `np.argsort(unc)` lookahead!) and measures OOS Rank-IC, Net Sharpe 1x/2x, MaxDD, CVaR_95.
    """
    ppy = (
        float(periods_per_year)
        if periods_per_year is not None
        else float(get_market_cost_profile(trace.market)["periods_per_year"])
    )
    cov_list = sorted({float(c) for c in coverages}, reverse=True)
    for c in cov_list:
        if not (0.10 <= c <= 1.00):
            raise ValueError(f"Coverage {c} must be in [0.10, 1.00].")

    calibration_mode: str = "causal_expanding"
    if mode == "session":
        unc = (
            np.asarray(session_uncertainty, dtype=np.float64)
            if session_uncertainty is not None
            else (
                np.asarray(trace.session_uncertainty, dtype=np.float64)
                if trace.session_uncertainty is not None
                else np.abs(trace.session_crps)
            )
        )
        t_len = len(trace.session_net_ret_1x)
        if len(unc) != t_len:
            raise ValueError(f"session_uncertainty length {len(unc)} != T={t_len}.")

        eff_cal_unc = cal_unc if cal_unc is not None else trace.cal_uncertainty
        curve: list[dict[str, Any]] = []
        for cov in cov_list:
            keep_mask, calibration_mode, tau_cov = compute_causal_abstention_mask(
                unc,
                cov,
                cal_unc=eff_cal_unc,
                warmup_sessions=warmup_sessions,
            )
            k_keep = int(np.sum(keep_mask))

            act_ic = trace.session_rank_ic[keep_mask]
            act_net1 = trace.session_net_ret_1x[keep_mask]
            act_net2 = trace.session_net_ret_2x[keep_mask]
            cal_net1 = np.where(keep_mask, trace.session_net_ret_1x, 0.0)
            cal_net2 = np.where(keep_mask, trace.session_net_ret_2x, 0.0)

            rank_ic_val = (
                float(np.nanmean(act_ic)) if (k_keep > 0 and np.any(np.isfinite(act_ic))) else 0.0
            )
            mean_unc_kept = (
                float(np.nanmean(unc[keep_mask]))
                if (k_keep > 0 and np.any(np.isfinite(unc[keep_mask])))
                else float("nan")
            )
            row: dict[str, Any] = {
                "target_coverage": cov,
                "realized_coverage": float(k_keep / max(t_len, 1)),
                "n_active_sessions": float(k_keep),
                "calibration_mode": calibration_mode,
                "tau_cov": tau_cov,
                "rank_ic": rank_ic_val,
                "active_net_sr_1x": compute_annualized_sharpe(act_net1, periods_per_year=ppy),
                "calendar_net_sr_1x": compute_annualized_sharpe(cal_net1, periods_per_year=ppy),
                "active_net_sr_2x": compute_annualized_sharpe(act_net2, periods_per_year=ppy),
                "calendar_net_sr_2x": compute_annualized_sharpe(cal_net2, periods_per_year=ppy),
                "max_dd_1x": compute_max_drawdown(cal_net1),
                "active_max_dd_1x": compute_max_drawdown(act_net1),
                "cvar_95_bps": compute_cvar(cal_net1, alpha=0.05) * 1e4,
                "active_cvar_95_bps": compute_cvar(act_net1, alpha=0.05) * 1e4,
                "mean_uncertainty_kept": mean_unc_kept,
            }
            if return_masks:
                row["keep_mask"] = keep_mask.tolist()
            curve.append(row)

        ic_corr = _rank_ic_1d(unc, -trace.session_rank_ic)
        loss_corr = _rank_ic_1d(unc, -trace.session_net_ret_1x)
        abs_ret_corr = _rank_ic_1d(unc, np.abs(trace.session_net_ret_1x))

    elif mode == "asset":
        if trace.ev_pred is None or trace.ev_y is None or trace.ev_bounds is None:
            raise ValueError("mode='asset' requires ev_pred, ev_y, and ev_bounds on trace.")
        a_unc = (
            np.asarray(asset_uncertainty, dtype=np.float64)
            if asset_uncertainty is not None
            else trace.asset_uncertainty
        )
        if a_unc is None or len(a_unc) != len(trace.ev_pred):
            raise ValueError("asset_uncertainty must match len(trace.ev_pred).")

        ev_pred = trace.ev_pred
        ev_y = trace.ev_y
        ev_vol = (
            trace.ev_vol
            if trace.ev_vol is not None
            else np.full(len(ev_pred), 0.02, dtype=np.float64)
        )
        ev_adv = (
            trace.ev_adv
            if trace.ev_adv is not None
            else np.full(len(ev_pred), 1e7, dtype=np.float64)
        )
        bounds = trace.ev_bounds
        t_len = len(bounds)
        calibration_mode = "cross_sectional_causal"
        curve = []

        for cov in cov_list:
            w_cov = np.zeros(len(ev_pred), dtype=np.float64)
            s_ics = np.zeros(t_len, dtype=np.float64)
            sess_taus: list[float] = []
            kept_total = 0
            all_total = 0
            for s_idx, (lo, hi) in enumerate(bounds):
                lo_i, hi_i = int(lo), int(hi)
                m = hi_i - lo_i
                all_total += m
                if m < 5:
                    continue
                k_keep = max(5, min(m, int(math.ceil(cov * m))))
                kept_total += k_keep
                u_s = a_unc[lo_i:hi_i]
                ord_u = np.argsort(u_s, kind="stable")[:k_keep]
                sess_taus.append(float(u_s[ord_u[-1]]))
                ps = ev_pred[lo_i:hi_i][ord_u]
                ys = ev_y[lo_i:hi_i][ord_u]
                s_ics[s_idx] = _rank_ic_1d(ps, ys)
                z = ps - float(np.mean(ps))
                denom = float(np.sum(np.abs(z)))
                if denom > 1e-12:
                    w_seg = np.zeros(m, dtype=np.float64)
                    w_seg[ord_u] = z / denom
                    w_cov[lo_i:hi_i] = w_seg

            _, net1, net2, _, to_c = _simulate_session_portfolio(
                pred=ev_pred,
                y=ev_y,
                vol=ev_vol,
                adv_usd=ev_adv,
                aids=trace.ev_aid,
                bounds=bounds,
                market=trace.market,
                weights_override=w_cov,
                spread_bps=spread_bps,
                impact_eta=impact_eta,
                aum_musd=aum_musd,
                cn_stamp_tax_bps=cn_stamp_tax_bps,
            )
            curve.append(
                {
                    "target_coverage": cov,
                    "realized_coverage": float(kept_total / max(all_total, 1)),
                    "n_active_sessions": float(t_len),
                    "calibration_mode": calibration_mode,
                    "tau_cov": float(np.mean(sess_taus)) if sess_taus else float("nan"),
                    "rank_ic": float(np.nanmean(s_ics)),
                    "active_net_sr_1x": compute_annualized_sharpe(net1, periods_per_year=ppy),
                    "calendar_net_sr_1x": compute_annualized_sharpe(net1, periods_per_year=ppy),
                    "active_net_sr_2x": compute_annualized_sharpe(net2, periods_per_year=ppy),
                    "calendar_net_sr_2x": compute_annualized_sharpe(net2, periods_per_year=ppy),
                    "max_dd_1x": compute_max_drawdown(net1),
                    "active_max_dd_1x": compute_max_drawdown(net1),
                    "cvar_95_bps": compute_cvar(net1, alpha=0.05) * 1e4,
                    "active_cvar_95_bps": compute_cvar(net1, alpha=0.05) * 1e4,
                    "turnover": float(np.mean(to_c)),
                }
            )

        abs_err = np.abs(ev_y - ev_pred)
        ic_corr = _rank_ic_1d(a_unc, abs_err)
        loss_corr = _rank_ic_1d(a_unc, np.abs(ev_y))
        abs_ret_corr = loss_corr
    else:
        raise ValueError(f"Unsupported abstention mode {mode!r}; expected 'session' or 'asset'.")

    full = curve[0]
    tight = curve[-1]
    ic_lift = float(tight["rank_ic"] - full["rank_ic"])
    sr1_lift = float(tight["calendar_net_sr_1x"] - full["calendar_net_sr_1x"])
    act_sr1_lift = float(tight["active_net_sr_1x"] - full["active_net_sr_1x"])
    mdd_red_pct = (
        float((full["max_dd_1x"] - tight["max_dd_1x"]) / max(full["max_dd_1x"], 1e-9))
        if full["max_dd_1x"] > 0
        else 0.0
    )
    cvar_imp_bps = float(tight["cvar_95_bps"] - full["cvar_95_bps"])

    cov_arr = np.array([row["realized_coverage"] for row in reversed(curve)], dtype=np.float64)
    risk_arr = np.array([-row["cvar_95_bps"] for row in reversed(curve)], dtype=np.float64)
    rc_auc = float(np.trapezoid(risk_arr, cov_arr)) if len(cov_arr) >= 2 else float(risk_arr[0])

    improves = bool(
        (mdd_red_pct > 0.05 and cvar_imp_bps > 0.0)
        or (ic_lift > 0.0 and act_sr1_lift > 0.0)
        or (sr1_lift > 0.25 and mdd_red_pct >= 0.0)
    )

    return {
        "model_id": trace.model_id,
        "market": trace.market,
        "mode": mode,
        "calibration_mode": calibration_mode,
        "curve": curve,
        "ic_lift_tight_vs_full": ic_lift,
        "calendar_sr1x_lift_tight_vs_full": sr1_lift,
        "active_sr1x_lift_tight_vs_full": act_sr1_lift,
        "maxdd_reduction_pct_tight_vs_full": mdd_red_pct,
        "cvar95_improvement_bps_tight_vs_full": cvar_imp_bps,
        "risk_coverage_auc_cvar_bps": rc_auc,
        "uncertainty_error_spearman": float(ic_corr) if math.isfinite(ic_corr) else 0.0,
        "uncertainty_loss_spearman": float(loss_corr) if math.isfinite(loss_corr) else 0.0,
        "uncertainty_tail_spearman": float(abs_ret_corr) if math.isfinite(abs_ret_corr) else 0.0,
        "abstention_improves_reliability": improves,
    }


# ---------------------------------------------------------------------------
# 5b. Factor Quality & Causal Regime Diagnostics (ml4t-evaluate-factor / regime)
# ---------------------------------------------------------------------------


def compute_quintile_monotonicity(
    pred: np.ndarray,
    y: np.ndarray,
    bounds: np.ndarray,
    *,
    n_quantiles: int = 5,
    min_assets_per_session: int = 5,
) -> dict[str, Any]:
    """Compute per-session equal-weighted Q1..Q5 buckets, Q5-Q1 spread, and monotonicity."""
    nq = int(n_quantiles)
    if nq < 2:
        raise ValueError(f"n_quantiles must be >= 2; got {nq}.")
    p_arr = np.asarray(pred, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    b_arr = np.asarray(bounds, dtype=np.int64)
    t_len = len(b_arr)
    min_m = max(nq, int(min_assets_per_session))

    q_sess = np.full((t_len, nq), np.nan, dtype=np.float64)
    valid_sessions = 0
    for s_idx, (lo, hi) in enumerate(b_arr):
        lo_i, hi_i = int(lo), int(hi)
        if hi_i <= lo_i:
            continue
        ps = p_arr[lo_i:hi_i]
        ys = y_arr[lo_i:hi_i]
        mask = np.isfinite(ps) & np.isfinite(ys)
        m = int(np.sum(mask))
        if m < min_m:
            continue
        p_s = ps[mask]
        y_s = ys[mask]
        if float(np.ptp(p_s)) <= 1e-15:
            continue
        ranks = stats.rankdata(p_s, method="average")
        buckets = np.minimum(nq - 1, np.floor((ranks - 1.0) * nq / float(m)).astype(np.int64))
        row_ok = False
        for b in range(nq):
            sel = buckets == b
            if np.any(sel):
                q_sess[s_idx, b] = float(np.mean(y_s[sel]))
                row_ok = True
        if row_ok:
            valid_sessions += 1

    if valid_sessions == 0:
        return {
            "available": False,
            "n_sessions_valid": 0,
            "n_quantiles": nq,
            "quintile_means": None,
            "q_means_list": None,
            "q5_minus_q1": None,
            "q5_minus_q1_bps": None,
            "q5_minus_q1_sharpe": None,
            "spearman_monotonicity": None,
            "spearman_p_value": None,
            "is_strictly_monotonic": False,
            "passes_monotonicity_080": False,
        }

    q_means = [
        float(np.nanmean(q_sess[:, b])) if np.any(np.isfinite(q_sess[:, b])) else float("nan")
        for b in range(nq)
    ]
    q_arr = np.asarray(q_means, dtype=np.float64)
    spread_sess = q_sess[:, nq - 1] - q_sess[:, 0]
    spread_fin = spread_sess[np.isfinite(spread_sess)]
    q5_m_q1 = (
        float(q_means[nq - 1] - q_means[0])
        if (math.isfinite(q_means[0]) and math.isfinite(q_means[nq - 1]))
        else float("nan")
    )

    if np.all(np.isfinite(q_arr)) and float(np.ptp(q_arr)) > 1e-15:
        sp = stats.spearmanr(np.arange(nq, dtype=np.float64), q_arr)
        mono = float(sp.statistic) if math.isfinite(float(sp.statistic)) else 0.0
        sp_p = float(sp.pvalue) if math.isfinite(float(sp.pvalue)) else 1.0
        strict_mono = bool(all(q_means[i] < q_means[i + 1] for i in range(nq - 1)))
    else:
        mono = 0.0
        sp_p = 1.0
        strict_mono = False

    return {
        "available": True,
        "n_sessions_valid": valid_sessions,
        "n_quantiles": nq,
        "quintile_means": {f"Q{b + 1}": q_means[b] for b in range(nq)},
        "q_means_list": q_means,
        "q5_minus_q1": q5_m_q1,
        "q5_minus_q1_bps": q5_m_q1 * 1e4 if math.isfinite(q5_m_q1) else float("nan"),
        "q5_minus_q1_sharpe": (
            compute_annualized_sharpe(spread_fin) if spread_fin.size >= 2 else 0.0
        ),
        "spearman_monotonicity": mono,
        "spearman_p_value": sp_p,
        "is_strictly_monotonic": strict_mono,
        "passes_monotonicity_080": bool(mono >= 0.80),
    }


def compute_trace_quintile_monotonicity(
    trace: SessionModelTrace,
    *,
    n_quantiles: int = 5,
    min_assets_per_session: int = 5,
) -> dict[str, Any]:
    """Compute Q1..Q5 quintile monotonicity for a trace whenever panel arrays are present."""
    if trace.ev_pred is None or trace.ev_y is None or trace.ev_bounds is None:
        return {
            "available": False,
            "n_sessions_valid": 0,
            "n_quantiles": int(n_quantiles),
            "quintile_means": None,
            "q_means_list": None,
            "q5_minus_q1": None,
            "q5_minus_q1_bps": None,
            "q5_minus_q1_sharpe": None,
            "spearman_monotonicity": None,
            "spearman_p_value": None,
            "is_strictly_monotonic": False,
            "passes_monotonicity_080": False,
        }
    return compute_quintile_monotonicity(
        trace.ev_pred,
        trace.ev_y,
        trace.ev_bounds,
        n_quantiles=n_quantiles,
        min_assets_per_session=min_assets_per_session,
    )


def compute_ic_sign_consistency(
    session_rank_ic: np.ndarray,
    session_days: np.ndarray | None = None,
    *,
    n_folds: int = 8,
    min_year_sessions: int = 5,
) -> dict[str, Any]:
    """Compute worst-fold and per-calendar-year IC sign consistency (`ml4t-evaluate-factor`)."""
    ic = np.asarray(session_rank_ic, dtype=np.float64)
    fin = np.isfinite(ic)
    n_obs = int(np.sum(fin))
    if n_obs == 0:
        return {
            "n_sessions": len(ic),
            "n_folds": 0,
            "mean_ic": 0.0,
            "ic_ir": 0.0,
            "min_fold_ic": 0.0,
            "max_fold_ic": 0.0,
            "pct_positive_folds": 0.0,
            "worst_year_ic": 0.0,
            "pct_positive_years": 0.0,
            "fold_same_sign_as_mean": False,
            "year_same_sign_as_mean": False,
            "same_sign_as_mean": False,
            "per_fold_ic": [],
            "per_year_ic": {},
        }

    mean_ic = float(np.mean(ic[fin]))
    ic_sd = float(np.std(ic[fin], ddof=1)) if n_obs > 1 else 0.0
    ic_ir = float(mean_ic / ic_sd) if ic_sd > 1e-12 else 0.0
    mean_sign = 1 if mean_ic > 0.0 else (-1 if mean_ic < 0.0 else 0)

    eff_folds = max(1, min(int(n_folds), len(ic)))
    fold_groups = np.array_split(np.arange(len(ic)), eff_folds)
    per_fold_ic: list[float] = []
    for grp in fold_groups:
        sub = ic[grp]
        sub_fin = sub[np.isfinite(sub)]
        if sub_fin.size > 0:
            per_fold_ic.append(float(np.mean(sub_fin)))

    fold_arr = np.asarray(per_fold_ic, dtype=np.float64)
    min_fold_ic = float(np.min(fold_arr)) if fold_arr.size > 0 else 0.0
    max_fold_ic = float(np.max(fold_arr)) if fold_arr.size > 0 else 0.0
    pct_pos_folds = float(np.mean(fold_arr > 0.0)) if fold_arr.size > 0 else 0.0
    fold_same_sign = bool(
        mean_sign != 0 and fold_arr.size > 0 and np.all(np.sign(fold_arr) == mean_sign)
    )

    per_year_ic: dict[str, dict[str, float | int]] = {}
    all_year_vals: list[float] = []
    eligible_year_vals: list[float] = []
    if session_days is not None and len(session_days) == len(ic):
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        days_arr = np.asarray(session_days, dtype=np.int64)
        years = np.array([(epoch + timedelta(days=int(d))).year for d in days_arr], dtype=np.int64)
        for yr in sorted(int(y_v) for y_v in np.unique(years)):
            sub = ic[(years == yr) & fin]
            if sub.size == 0:
                continue
            yr_mean = float(np.mean(sub))
            per_year_ic[str(yr)] = {"mean_ic": yr_mean, "n_sessions": int(sub.size)}
            all_year_vals.append(yr_mean)
            if sub.size >= int(min_year_sessions):
                eligible_year_vals.append(yr_mean)

    used_year_vals = eligible_year_vals or all_year_vals
    if used_year_vals:
        yr_arr = np.asarray(used_year_vals, dtype=np.float64)
        worst_year_ic = float(np.min(yr_arr))
        pct_pos_years = float(np.mean(yr_arr > 0.0))
        year_same_sign = bool(mean_sign != 0 and np.all(np.sign(yr_arr) == mean_sign))
    else:
        worst_year_ic = min_fold_ic
        pct_pos_years = pct_pos_folds
        year_same_sign = fold_same_sign

    return {
        "n_sessions": len(ic),
        "n_folds": len(per_fold_ic),
        "mean_ic": mean_ic,
        "ic_ir": ic_ir,
        "min_fold_ic": min_fold_ic,
        "max_fold_ic": max_fold_ic,
        "pct_positive_folds": pct_pos_folds,
        "worst_year_ic": worst_year_ic,
        "pct_positive_years": pct_pos_years,
        "fold_same_sign_as_mean": fold_same_sign,
        "year_same_sign_as_mean": year_same_sign,
        "same_sign_as_mean": bool(fold_same_sign and year_same_sign),
        "per_fold_ic": per_fold_ic,
        "per_year_ic": per_year_ic,
    }


def _session_cross_sectional_mean(arr: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    out = np.full(len(bounds), np.nan, dtype=np.float64)
    for s_idx, (lo, hi) in enumerate(bounds):
        lo_i, hi_i = int(lo), int(hi)
        if hi_i <= lo_i:
            continue
        seg = arr[lo_i:hi_i]
        fin = seg[np.isfinite(seg)]
        if fin.size > 0:
            out[s_idx] = float(np.mean(fin))
    return out


def _causal_trailing_vol_from_returns(
    all_returns: np.ndarray,
    *,
    window: int,
    min_obs: int,
    periods_per_year: float,
) -> np.ndarray:
    """Strictly lagged trailing realized volatility: index `idx` uses ONLY `< idx` returns."""
    r = np.asarray(all_returns, dtype=np.float64)
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    sqrt_ppy = math.sqrt(float(periods_per_year))
    eff_min = max(2, int(min_obs))
    w = max(eff_min, int(window))
    for idx in range(n):
        lo = max(0, idx - w)
        hist = r[lo:idx]
        hist_fin = hist[np.isfinite(hist)]
        if hist_fin.size >= eff_min:
            out[idx] = float(np.std(hist_fin, ddof=1)) * sqrt_ppy
    return out


def compute_vol_tertile_regime_slicing(
    trace: SessionModelTrace,
    *,
    window: int = 63,
    realized_vol: np.ndarray | None = None,
    cal_realized_vol: np.ndarray | None = None,
    market_returns: np.ndarray | None = None,
    cal_market_returns: np.ndarray | None = None,
    threshold_mode: Literal["auto", "cal_split", "causal_expanding"] = "auto",
    min_vol_obs: int = 5,
    min_tertile_obs: int = 6,
    periods_per_year: float = 252.0,
    return_labels: bool = False,
) -> dict[str, Any]:
    """Observable strictly causal trailing-63d volatility-tertile regime slicing.

    Uses strictly causal trailing `window`-session realized market volatility (never touches
    contemporaneous or future forward returns!) and strictly causal tertile thresholds
    (`"cal_split"` or `"causal_expanding"`, zero lookahead) to slice `rank_ic`, `net_sr_1x`,
    and `n_sessions` across `low_vol`, `mid_vol`, and `high_vol`.
    """
    t_len = len(trace.session_net_ret_1x)
    cal_vol_series = np.empty(0, dtype=np.float64)

    if realized_vol is not None:
        eval_vol = np.asarray(realized_vol, dtype=np.float64)
        if len(eval_vol) != t_len:
            raise ValueError(f"realized_vol length {len(eval_vol)} != T={t_len}.")
        if cal_realized_vol is not None:
            cal_vol_series = np.asarray(cal_realized_vol, dtype=np.float64)
        vol_source = "explicit_realized_vol"
    else:
        ev_ret: np.ndarray | None = None
        cal_ret: np.ndarray | None = None
        vol_source = "session_gross_ret"

        if market_returns is not None:
            ev_ret = np.asarray(market_returns, dtype=np.float64)
            if len(ev_ret) != t_len:
                raise ValueError(f"market_returns length {len(ev_ret)} != T={t_len}.")
            if cal_market_returns is not None:
                cal_ret = np.asarray(cal_market_returns, dtype=np.float64)
            vol_source = "market_returns"
        elif (
            trace.ev_y is not None and trace.ev_bounds is not None and len(trace.ev_bounds) == t_len
        ):
            cand_ev_ret = _session_cross_sectional_mean(trace.ev_y, trace.ev_bounds)
            fin_cand = cand_ev_ret[np.isfinite(cand_ev_ret)]
            if fin_cand.size >= 2 and float(np.std(fin_cand, ddof=1)) > 1e-12:
                ev_ret = cand_ev_ret
                if trace.cal_y is not None and trace.cal_bounds is not None:
                    cal_ret = _session_cross_sectional_mean(trace.cal_y, trace.cal_bounds)
                vol_source = "ev_y_ew_market"

        if ev_ret is None:
            gross_fin = trace.session_gross_ret[np.isfinite(trace.session_gross_ret)]
            if gross_fin.size >= 2 and float(np.std(gross_fin, ddof=1)) > 1e-12:
                ev_ret = np.asarray(trace.session_gross_ret, dtype=np.float64)
                vol_source = "session_gross_ret"

        if ev_ret is not None:
            t_cal = len(cal_ret) if cal_ret is not None else 0
            all_ret = (
                np.concatenate([cal_ret, ev_ret]) if (cal_ret is not None and t_cal > 0) else ev_ret
            )
            all_vol = _causal_trailing_vol_from_returns(
                all_ret,
                window=window,
                min_obs=min_vol_obs,
                periods_per_year=periods_per_year,
            )
            cal_vol_series = all_vol[:t_cal]
            eval_vol = all_vol[t_cal:]
        elif (
            trace.ev_vol is not None
            and trace.ev_bounds is not None
            and len(trace.ev_bounds) == t_len
        ):
            # Fallback when returns are degenerate: causal trailing mean of observable asset vol
            sqrt_ppy = math.sqrt(float(periods_per_year))
            ev_v_sess = _session_cross_sectional_mean(trace.ev_vol, trace.ev_bounds) * sqrt_ppy
            cal_v_sess = (
                _session_cross_sectional_mean(
                    _normalize_vol_daily(trace.cal_vol, len(trace.cal_vol)), trace.cal_bounds
                )
                * sqrt_ppy
                if (trace.cal_vol is not None and trace.cal_bounds is not None)
                else np.empty(0, dtype=np.float64)
            )
            t_cal = len(cal_v_sess)
            all_v = np.concatenate([cal_v_sess, ev_v_sess]) if t_cal > 0 else ev_v_sess
            w = max(1, int(window))
            smoothed = np.full(len(all_v), np.nan, dtype=np.float64)
            for idx in range(len(all_v)):
                seg = all_v[max(0, idx - w + 1) : idx + 1]
                seg_fin = seg[np.isfinite(seg)]
                if seg_fin.size > 0:
                    smoothed[idx] = float(np.mean(seg_fin))
            cal_vol_series = smoothed[:t_cal]
            eval_vol = smoothed[t_cal:]
            vol_source = "ev_vol_cs_mean"
        else:
            eval_vol = np.full(t_len, np.nan, dtype=np.float64)
            vol_source = "unavailable"

    cal_vol_fin = cal_vol_series[np.isfinite(cal_vol_series)]
    eff_min_tert = max(3, int(min_tertile_obs))
    if threshold_mode == "cal_split":
        use_cal_split = cal_vol_fin.size >= eff_min_tert
    elif threshold_mode == "causal_expanding":
        use_cal_split = False
    else:
        use_cal_split = (cal_realized_vol is not None) and (cal_vol_fin.size >= eff_min_tert)

    labels = np.full(t_len, "warmup", dtype=object)
    resolved_mode = "cal_split" if use_cal_split else "causal_expanding"
    if use_cal_split:
        q33 = float(np.quantile(cal_vol_fin, 1.0 / 3.0))
        q67 = float(np.quantile(cal_vol_fin, 2.0 / 3.0))
        for t in range(t_len):
            v_t = float(eval_vol[t])
            if not math.isfinite(v_t):
                continue
            if v_t < q33:
                labels[t] = "low_vol"
            elif v_t <= q67:
                labels[t] = "mid_vol"
            else:
                labels[t] = "high_vol"
    else:
        for t in range(t_len):
            v_t = float(eval_vol[t])
            if not math.isfinite(v_t):
                continue
            ev_hist = eval_vol[:t]
            ev_hist_fin = ev_hist[np.isfinite(ev_hist)]
            hist_fin = (
                np.concatenate([cal_vol_fin, ev_hist_fin]) if cal_vol_fin.size > 0 else ev_hist_fin
            )
            if hist_fin.size < eff_min_tert:
                continue
            q33_t, q67_t = np.quantile(hist_fin, [1.0 / 3.0, 2.0 / 3.0])
            if v_t < float(q33_t):
                labels[t] = "low_vol"
            elif v_t <= float(q67_t):
                labels[t] = "mid_vol"
            else:
                labels[t] = "high_vol"

    n_classified = int(np.sum(labels != "warmup"))
    slices: dict[str, dict[str, Any]] = {}
    for reg_name in ("low_vol", "mid_vol", "high_vol"):
        mask = labels == reg_name
        n_s = int(np.sum(mask))
        ic_sub = trace.session_rank_ic[mask]
        net1_sub = trace.session_net_ret_1x[mask]
        net2_sub = trace.session_net_ret_2x[mask]
        vol_sub = eval_vol[mask]
        slices[reg_name] = {
            "n_sessions": n_s,
            "fraction": float(n_s / max(n_classified, 1)),
            "rank_ic": (
                float(np.nanmean(ic_sub)) if (n_s > 0 and np.any(np.isfinite(ic_sub))) else None
            ),
            "net_sr_1x": (
                compute_annualized_sharpe(net1_sub, periods_per_year=periods_per_year)
                if n_s >= 2
                else None
            ),
            "net_sr_2x": (
                compute_annualized_sharpe(net2_sub, periods_per_year=periods_per_year)
                if n_s >= 2
                else None
            ),
            "max_dd_1x": compute_max_drawdown(net1_sub) if n_s >= 1 else None,
            "mean_realized_vol": (
                float(np.nanmean(vol_sub)) if (n_s > 0 and np.any(np.isfinite(vol_sub))) else None
            ),
        }

    result: dict[str, Any] = {
        "window": int(window),
        "vol_source": vol_source,
        "threshold_mode": resolved_mode,
        "n_sessions_total": t_len,
        "n_sessions_classified": n_classified,
        "n_sessions_warmup": t_len - n_classified,
        "slices": slices,
        "all_slices_positive_ic": bool(
            all(
                slices[k]["rank_ic"] is not None and float(slices[k]["rank_ic"]) > 0.0
                for k in ("low_vol", "mid_vol", "high_vol")
            )
        ),
    }
    if return_labels:
        result["regime_labels"] = [str(lbl) for lbl in labels.tolist()]
        result["realized_vol_series"] = eval_vol.tolist()
    return result


# ---------------------------------------------------------------------------
# 6. Multi-Metric Reliability Scorecard
# ---------------------------------------------------------------------------


def evaluate_reliability_scorecard(
    *,
    model_id: str,
    market: str,
    oos_rank_ic: float,
    oos_neut_ic: float,
    oos_liq3_ic: float,
    oos_net_sharpe_1x: float,
    oos_net_sharpe_2x: float,
    oos_max_dd: float,
    oos_crps: float,
    oos_cov80: float,
    oos_cov90: float,
    oos_mz_slope: float,
    pbo: float,
    dsr: float,
    dm_p_value: float,
    nan_count: int,
    dm_p_holm: float | None = None,
    dm_q_fdr: float | None = None,
    thresholds: ScorecardThresholds | None = None,
) -> dict[str, Any]:
    """Simultaneous 14-gate institutional scorecard preventing single-metric illusions.

    When `dm_p_holm` is provided (always populated by `certify_market_cohort`), the DM gate
    is strictly gated on Holm-Bonferroni adjusted `dm_p_holm` rather than raw `dm_p_value`,
    while recording raw `dm_p_value`, `p_holm`, and `q_fdr` for full auditability.
    """
    validate_seal_and_market(None, market)
    thr = thresholds or ScorecardThresholds(
        min_sr_2x=1.0 if market == "US" else 0.0,
    )

    def _gate(val: float | int, passed: bool, rule: str) -> dict[str, Any]:
        return {
            "value": float(val) if isinstance(val, int | float) and math.isfinite(val) else None,
            "rule": rule,
            "passed": bool(passed),
        }

    dm_gated = float(dm_p_holm) if dm_p_holm is not None else float(dm_p_value)
    dm_rule = (
        f"p_holm < {thr.max_dm_p_value:.2f}"
        if dm_p_holm is not None
        else f"< {thr.max_dm_p_value:.2f}"
    )
    dm_gate = _gate(
        dm_gated,
        math.isfinite(dm_gated) and dm_gated < thr.max_dm_p_value,
        dm_rule,
    )
    dm_gate["raw_p_value"] = float(dm_p_value) if math.isfinite(dm_p_value) else None
    dm_gate["p_holm"] = (
        float(dm_p_holm) if (dm_p_holm is not None and math.isfinite(dm_p_holm)) else None
    )
    dm_gate["q_fdr"] = (
        float(dm_q_fdr) if (dm_q_fdr is not None and math.isfinite(dm_q_fdr)) else None
    )
    dm_gate["adjusted_method"] = "holm_bonferroni" if dm_p_holm is not None else "raw_single_test"

    gates = {
        "oos_rank_ic": _gate(
            oos_rank_ic, oos_rank_ic > thr.min_rank_ic, f"> {thr.min_rank_ic:.3f}"
        ),
        "oos_neut_ic": _gate(
            oos_neut_ic, oos_neut_ic > thr.min_neut_ic, f"> {thr.min_neut_ic:.3f}"
        ),
        "oos_liq3_ic": _gate(
            oos_liq3_ic, oos_liq3_ic > thr.min_liq3_ic, f"> {thr.min_liq3_ic:.3f}"
        ),
        "oos_net_sharpe_1x": _gate(
            oos_net_sharpe_1x, oos_net_sharpe_1x > thr.min_sr_1x, f"> {thr.min_sr_1x:.2f}"
        ),
        "oos_net_sharpe_2x": _gate(
            oos_net_sharpe_2x, oos_net_sharpe_2x > thr.min_sr_2x, f"> {thr.min_sr_2x:.2f}"
        ),
        "oos_max_dd": _gate(oos_max_dd, oos_max_dd < thr.max_dd_limit, f"< {thr.max_dd_limit:.2%}"),
        "oos_crps": _gate(oos_crps, 0.0 < oos_crps < thr.max_crps, f"< {thr.max_crps:.4f}"),
        "oos_cov80": _gate(
            oos_cov80,
            thr.cov80_range[0] <= oos_cov80 <= thr.cov80_range[1],
            f"in [{thr.cov80_range[0]:.2f}, {thr.cov80_range[1]:.2f}]",
        ),
        "oos_cov90": _gate(
            oos_cov90,
            thr.cov90_range[0] <= oos_cov90 <= thr.cov90_range[1],
            f"in [{thr.cov90_range[0]:.2f}, {thr.cov90_range[1]:.2f}]",
        ),
        "oos_mz_slope": _gate(
            oos_mz_slope,
            thr.mz_slope_range[0] <= oos_mz_slope <= thr.mz_slope_range[1],
            f"in [{thr.mz_slope_range[0]:.2f}, {thr.mz_slope_range[1]:.2f}]",
        ),
        "pbo": _gate(pbo, pbo < thr.max_pbo, f"< {thr.max_pbo:.2f}"),
        "dsr": _gate(dsr, dsr > thr.min_dsr, f"> {thr.min_dsr:.2f}"),
        "dm_p_value": dm_gate,
        "nan_count": _gate(
            nan_count, int(nan_count) <= thr.max_nan_count, f"== {thr.max_nan_count}"
        ),
    }

    failed = [k for k, v in gates.items() if not v["passed"]]
    calibration_only = {"oos_cov80", "oos_cov90", "oos_mz_slope"}
    signal_and_stat_ok = all(gates[k]["passed"] for k in gates if k not in calibration_only)

    if not failed:
        verdict = "CERTIFIED_PRODUCTION"
    elif signal_and_stat_ok and set(failed).issubset(calibration_only):
        verdict = "SIGNAL_PASS_NEEDS_STAGE2_CALIBRATION"
    elif (
        gates["nan_count"]["passed"]
        and gates["oos_rank_ic"]["passed"]
        and gates["oos_net_sharpe_1x"]["passed"]
    ):
        verdict = "PROVISIONAL_GAPS_OPEN"
    else:
        verdict = "REJECTED"

    return {
        "model_id": model_id,
        "market": market,
        "verdict": verdict,
        "n_passed": len(gates) - len(failed),
        "n_total": len(gates),
        "failed_gates": failed,
        "dm_multiple_testing": {
            "raw_p_value": dm_gate["raw_p_value"],
            "p_holm": dm_gate["p_holm"],
            "q_fdr": dm_gate["q_fdr"],
            "gated_on": "p_holm" if dm_p_holm is not None else "dm_p_value",
        },
        "gates": gates,
    }


# ---------------------------------------------------------------------------
# 7. Complete Live Certification Suite Over Disk Traces (Neon + Carbon)
# ---------------------------------------------------------------------------


def certify_market_cohort(
    traces: Mapping[str, SessionModelTrace],
    *,
    market: str,
    baseline_id: str,
    cumulative_n_trials_market: int,
    cumulative_trial_sharpes_market: Sequence[float] | None,
    cumulative_n_trials_global: int,
    cumulative_trial_sharpes_global: Sequence[float] | None,
    label_horizon: int = 1,
    embargo_sessions: int = 1,
    n_boot: int = 2000,
    seed: int = 42,
    cpcv_groups: int = 8,
    periods_per_year: float | None = None,
) -> dict[str, Any]:
    """Run full 6-part institutional certification on a strictly single-market cohort."""
    validate_seal_and_market(None, market)
    ppy = (
        float(periods_per_year)
        if periods_per_year is not None
        else float(get_market_cost_profile(market)["periods_per_year"])
    )
    if baseline_id not in traces:
        raise KeyError(f"baseline_id {baseline_id!r} not in traces ({list(traces.keys())}).")
    for mid, tr in traces.items():
        if tr.market != market:
            raise MarketSeparationViolationError(
                f"Trace {mid!r} has market {tr.market!r} != cohort market {market!r} (FM-8)."
            )

    ids = list(traces.keys())
    t_len = len(traces[baseline_id].session_net_ret_1x)
    for mid in ids:
        if len(traces[mid].session_net_ret_1x) != t_len:
            raise ValueError(
                f"Trace {mid!r} has T={len(traces[mid].session_net_ret_1x)} != {t_len}."
            )

    ret_mat = np.column_stack([traces[mid].session_net_ret_1x for mid in ids])
    ic_mat = np.column_stack([traces[mid].session_rank_ic for mid in ids])

    pbo_cscv_net1 = compute_purged_cpcv_pbo(
        ret_mat,
        n_groups=cpcv_groups,
        n_test_groups=cpcv_groups // 2,
        label_horizon=label_horizon,
        embargo_sessions=embargo_sessions,
        periods_per_year=ppy,
    )
    pbo_cscv_ic = compute_purged_cpcv_pbo(
        ic_mat,
        n_groups=cpcv_groups,
        n_test_groups=cpcv_groups // 2,
        label_horizon=label_horizon,
        embargo_sessions=embargo_sessions,
        periods_per_year=ppy,
    )
    cpcv_paths_net1 = compute_purged_cpcv_pbo(
        ret_mat,
        n_groups=cpcv_groups,
        n_test_groups=2,
        label_horizon=label_horizon,
        embargo_sessions=embargo_sessions,
        periods_per_year=ppy,
    )

    cand_ids = [mid for mid in ids if mid != baseline_id]
    base_tr = traces[baseline_id]
    dm_ic: dict[str, dict[str, float]] = {}
    dm_net1: dict[str, dict[str, float]] = {}
    for mid in cand_ids:
        tr = traces[mid]
        dm_ic[mid] = diebold_mariano_hac_test(
            tr.session_rank_ic,
            base_tr.session_rank_ic,
            higher_is_better=True,
            horizon=label_horizon,
        )
        dm_net1[mid] = diebold_mariano_hac_test(
            tr.session_net_ret_1x,
            base_tr.session_net_ret_1x,
            higher_is_better=True,
            horizon=label_horizon,
        )

    holm_ic = holm_bonferroni_adjust([dm_ic[m]["p_value_one_sided"] for m in cand_ids])
    fdr_ic = benjamini_hochberg_fdr([dm_ic[m]["p_value_one_sided"] for m in cand_ids])
    holm_net1 = holm_bonferroni_adjust([dm_net1[m]["p_value_one_sided"] for m in cand_ids])
    fdr_net1 = benjamini_hochberg_fdr([dm_net1[m]["p_value_one_sided"] for m in cand_ids])
    for i, mid in enumerate(cand_ids):
        dm_ic[mid]["p_holm"] = holm_ic[i]
        dm_ic[mid]["q_fdr"] = fdr_ic[i]
        dm_net1[mid]["p_holm"] = holm_net1[i]
        dm_net1[mid]["q_fdr"] = fdr_net1[i]

    spa_ic = hansen_spa_and_reality_check(
        base_tr.session_rank_ic,
        np.column_stack([traces[m].session_rank_ic for m in cand_ids]),
        higher_is_better=True,
        n_boot=n_boot,
        horizon=label_horizon,
        seed=seed,
        candidate_names=cand_ids,
    )
    spa_net1 = hansen_spa_and_reality_check(
        base_tr.session_net_ret_1x,
        np.column_stack([traces[m].session_net_ret_1x for m in cand_ids]),
        higher_is_better=True,
        n_boot=n_boot,
        horizon=label_horizon,
        seed=seed + 100,
        candidate_names=cand_ids,
    )

    per_model: dict[str, Any] = {}
    for mid in ids:
        tr = traces[mid]
        dsr_mkt = compute_cumulative_ledger_dsr(
            tr.session_net_ret_1x,
            n_trials=cumulative_n_trials_market,
            trial_sharpes_annual=cumulative_trial_sharpes_market,
            periods_per_year=ppy,
            strategy_returns_matrix=ret_mat,
        )
        dsr_glob = compute_cumulative_ledger_dsr(
            tr.session_net_ret_1x,
            n_trials=cumulative_n_trials_global,
            trial_sharpes_annual=cumulative_trial_sharpes_global,
            periods_per_year=ppy,
            strategy_returns_matrix=ret_mat,
        )
        boot_cis = compute_trace_bootstrap_cis(tr, n_boot=n_boot, seed=seed, periods_per_year=ppy)
        abst_sess = selective_abstention_audit(tr, mode="session", periods_per_year=ppy)
        abst_asset = (
            selective_abstention_audit(tr, mode="asset", periods_per_year=ppy)
            if tr.ev_pred is not None and tr.asset_uncertainty is not None
            else None
        )

        dm_p_raw = 1.0 if mid == baseline_id else float(dm_ic[mid]["p_value_one_sided"])
        dm_p_holm = 1.0 if mid == baseline_id else float(dm_ic[mid]["p_holm"])
        dm_q_fdr = 1.0 if mid == baseline_id else float(dm_ic[mid]["q_fdr"])
        quintile_mono = compute_trace_quintile_monotonicity(tr)
        ic_consistency = compute_ic_sign_consistency(
            tr.session_rank_ic,
            tr.session_days,
            n_folds=cpcv_groups,
        )
        vol_regimes = compute_vol_tertile_regime_slicing(tr, periods_per_year=ppy)
        scorecard = evaluate_reliability_scorecard(
            model_id=mid,
            market=market,
            oos_rank_ic=float(np.nanmean(tr.session_rank_ic)),
            oos_neut_ic=float(np.nanmean(tr.session_neut_ic)),
            oos_liq3_ic=float(np.nanmean(tr.session_liq3_ic)),
            oos_net_sharpe_1x=compute_annualized_sharpe(
                tr.session_net_ret_1x, periods_per_year=ppy
            ),
            oos_net_sharpe_2x=compute_annualized_sharpe(
                tr.session_net_ret_2x, periods_per_year=ppy
            ),
            oos_max_dd=compute_max_drawdown(tr.session_net_ret_1x),
            oos_crps=float(np.nanmean(tr.session_crps)),
            oos_cov80=float(np.nanmean(tr.session_cov80)),
            oos_cov90=float(np.nanmean(tr.session_cov90)),
            oos_mz_slope=tr.mz_slope,
            pbo=float(pbo_cscv_net1["pbo"]),
            dsr=float(dsr_mkt["dsr_empirical"]),
            dm_p_value=dm_p_raw,
            dm_p_holm=dm_p_holm,
            dm_q_fdr=dm_q_fdr,
            nan_count=tr.nan_count,
        )
        per_model[mid] = {
            "family": tr.family,
            "source": tr.source,
            "n_sessions": t_len,
            "dsr_market_ledger": dsr_mkt,
            "dsr_global_ledger": dsr_glob,
            "bootstrap_95ci": boot_cis,
            "dm_vs_baseline_ic": None if mid == baseline_id else dm_ic[mid],
            "dm_vs_baseline_net1x": None if mid == baseline_id else dm_net1[mid],
            "selective_abstention_session": abst_sess,
            "selective_abstention_asset": abst_asset,
            "quintile_monotonicity": quintile_mono,
            "ic_sign_consistency": ic_consistency,
            "vol_tertile_regimes": vol_regimes,
            "scorecard": scorecard,
        }

    return {
        "market": market,
        "periods_per_year": float(ppy),
        "baseline_id": baseline_id,
        "n_models": len(ids),
        "n_sessions": t_len,
        "purged_cscv_pbo_net1x": pbo_cscv_net1,
        "purged_cscv_pbo_rank_ic": pbo_cscv_ic,
        "purged_cpcv_paths_net1x": cpcv_paths_net1,
        "hansen_spa_rank_ic": spa_ic,
        "hansen_spa_net1x": spa_net1,
        "models": per_model,
    }


def _infer_family(name: str) -> str:
    low = name.lower()
    if "f1_" in low or "titans_original" in low or "t15b" in low or "v00_dense" in low:
        return "titans_original"
    if "f2_" in low or "holographic" in low or "nb_v" in low:
        return "holographic_brain"
    if "f3_" in low or "mmarrs" in low or "v14" in low or "v13" in low:
        return "mmarrs_titan"
    if "f4_" in low or "cog" in low:
        return "titans_cognitive_core"
    return "unknown"


def run_live_disk_certification_audit(
    *,
    phase2_dir: Path = DEFAULT_PHASE2_DIR,
    carbon_dir: Path = DEFAULT_CARBON_DIR,
    n_boot: int = 1000,
    seed: int = 42,
    apply_cal_decouple: bool = True,
    out_json_path: Path | None = None,
) -> dict[str, Any]:
    """Execute full live institutional certification across ALL disk traces (US & CN separate)."""
    ledger = load_cumulative_trial_ledger(phase2_dir=phase2_dir, carbon_dir=carbon_dir)

    p2_preds = phase2_dir / "preds"
    cs_preds = carbon_dir / "results" / "preds"

    # Cohort 1: Neon XHigh 4-Family US_2013 vs v00_dense
    us_neon_specs = [
        ("us_v00_dense_sf", p2_preds / "us_f1_v00_dense_sf.npz", "titans_original"),
        ("us_f1_t15b_v2_sf", p2_preds / "us_f1_t15b_full_v2_sf.npz", "titans_original"),
        ("us_f2_nb_v2_fhrr_pi", p2_preds / "us_f2_nb_v2_fhrr_lgn_pi.npz", "holographic_brain"),
        ("us_f3_v14c_tied_cf", p2_preds / "us_f3_v14c_tied_xasset_cf_sf.npz", "mmarrs_titan"),
        ("us_f4_cog_v1_bptt1", p2_preds / "us_f4_autopsy_v1_bptt1.npz", "titans_cognitive_core"),
        ("us_f4_cog_v2_bptt1", p2_preds / "us_f4_autopsy_v2_bptt1.npz", "titans_cognitive_core"),
    ]
    us_neon_traces: dict[str, SessionModelTrace] = {}
    for mid, fp, fam in us_neon_specs:
        if fp.is_file():
            us_neon_traces[mid] = extract_session_trace_from_npz(
                fp,
                model_id=mid,
                market="US",
                family=fam,
                source="neon_stage1_cal",
                apply_cal_decouple=apply_cal_decouple,
            )

    req_us_neon = (
        "us_f1_t15b_v2_sf",
        "us_f2_nb_v2_fhrr_pi",
        "us_f3_v14c_tied_cf",
        "us_f4_cog_v1_bptt1",
    )
    if all(k in us_neon_traces for k in req_us_neon):
        us_neon_traces["us_4fam_epistemic_k2"] = build_cross_family_ensemble_trace(
            [us_neon_traces[k] for k in req_us_neon],
            model_id="us_4fam_epistemic_k2",
            disagreement_kappa=2.0,
            apply_cal_decouple=apply_cal_decouple,
        )

    # Cohort 2: Carbon High + Matched Controls on US_2013 D2+w3b (251 eval sessions)
    us_carbon_traces: dict[str, SessionModelTrace] = {}
    for fp_str in sorted(glob.glob(str(cs_preds / "cb_US_2013_*_s42.npz"))):
        fp = Path(fp_str)
        mid = fp.stem.replace("cb_US_2013_", "").replace("_base_w3b_s42", "")
        us_carbon_traces[mid] = extract_session_trace_from_npz(
            fp,
            model_id=mid,
            market="US",
            family=_infer_family(mid),
            source="carbon_w3b_cal",
            apply_cal_decouple=apply_cal_decouple,
        )
    f4_cb_best = "f4_carbon_full_v3" if "f4_carbon_full_v3" in us_carbon_traces else "f4_champ_v2"
    req_us_cb = (
        "f1_carbon_full_sota",
        "f2_carbon_ghrr_spectral_k1",
        "f3_carbon_moe_only",
        f4_cb_best,
    )
    if all(k in us_carbon_traces for k in req_us_cb):
        us_carbon_traces["us_carbon_4fam_epistemic_k2"] = build_cross_family_ensemble_trace(
            [us_carbon_traces[k] for k in req_us_cb],
            model_id="us_carbon_4fam_epistemic_k2",
            disagreement_kappa=2.0,
            apply_cal_decouple=apply_cal_decouple,
        )

    # Cohort 3: Neon XHigh CN_2013 (FM-8 separate, 10bps stamp tax)
    cn_neon_specs = [
        ("cn_v00_dense", p2_preds / "cn_f1_v00_dense.npz", "titans_original"),
        ("cn_f1_t15b_v2", p2_preds / "cn_f1_t15b_v2.npz", "titans_original"),
        ("cn_f2_nb_v2_fhrr_pi", p2_preds / "cn_f2_nb_v2_fhrr_pi.npz", "holographic_brain"),
        ("cn_f3_v14c_v2_cf", p2_preds / "cn_f3_v14c_v2_cf.npz", "mmarrs_titan"),
        ("cn_f4_cog_v2_10t", p2_preds / "cn_f4_cog_v2_10t.npz", "titans_cognitive_core"),
    ]
    cn_neon_traces: dict[str, SessionModelTrace] = {}
    for mid, fp, fam in cn_neon_specs:
        if fp.is_file():
            cn_neon_traces[mid] = extract_session_trace_from_npz(
                fp,
                model_id=mid,
                market="CN",
                family=fam,
                source="neon_stage1_cal",
                apply_cal_decouple=apply_cal_decouple,
            )
    req_cn_neon = (
        "cn_f1_t15b_v2",
        "cn_f2_nb_v2_fhrr_pi",
        "cn_f3_v14c_v2_cf",
        "cn_f4_cog_v2_10t",
    )
    if all(k in cn_neon_traces for k in req_cn_neon):
        cn_neon_traces["cn_4fam_epistemic_k2"] = build_cross_family_ensemble_trace(
            [cn_neon_traces[k] for k in req_cn_neon],
            model_id="cn_4fam_epistemic_k2",
            disagreement_kappa=2.0,
            apply_cal_decouple=apply_cal_decouple,
        )

    # Cohort 4: Carbon High + Matched Controls on CN_2013 D2+w3b (FM-8 separate)
    cn_carbon_traces: dict[str, SessionModelTrace] = {}
    for fp_str in sorted(glob.glob(str(cs_preds / "cb_CN_2013_*_s42.npz"))):
        fp = Path(fp_str)
        mid = fp.stem.replace("cb_CN_2013_", "").replace("_base_w3b_s42", "")
        cn_carbon_traces[mid] = extract_session_trace_from_npz(
            fp,
            model_id=mid,
            market="CN",
            family=_infer_family(mid),
            source="carbon_w3b_cal",
            apply_cal_decouple=apply_cal_decouple,
        )
    req_cn_cb = (
        "f1_carbon_whitened_ortho_head",
        "f2_carbon_clifford_moe_k1",
        "f3_champ_v2",
        "f4_champ_v2",
    )
    if all(k in cn_carbon_traces for k in req_cn_cb):
        cn_carbon_traces["cn_carbon_4fam_epistemic_k2"] = build_cross_family_ensemble_trace(
            [cn_carbon_traces[k] for k in req_cn_cb],
            model_id="cn_carbon_4fam_epistemic_k2",
            disagreement_kappa=2.0,
            apply_cal_decouple=apply_cal_decouple,
        )

    cohorts: dict[str, Any] = {}
    if len(us_neon_traces) >= 2 and "us_v00_dense_sf" in us_neon_traces:
        cohorts["US_2013_neon_4fam_vs_v00"] = certify_market_cohort(
            us_neon_traces,
            market="US",
            baseline_id="us_v00_dense_sf",
            cumulative_n_trials_market=ledger["n_trials_us"],
            cumulative_trial_sharpes_market=ledger["trial_sharpes_annual_us"],
            cumulative_n_trials_global=ledger["n_trials_global"],
            cumulative_trial_sharpes_global=ledger["trial_sharpes_annual_global"],
            n_boot=n_boot,
            seed=seed,
        )
    if len(us_carbon_traces) >= 2 and "f1_champ_v2" in us_carbon_traces:
        cohorts["US_2013_carbon_w3b_vs_f1_champ"] = certify_market_cohort(
            us_carbon_traces,
            market="US",
            baseline_id="f1_champ_v2",
            cumulative_n_trials_market=ledger["n_trials_us"],
            cumulative_trial_sharpes_market=ledger["trial_sharpes_annual_us"],
            cumulative_n_trials_global=ledger["n_trials_global"],
            cumulative_trial_sharpes_global=ledger["trial_sharpes_annual_global"],
            n_boot=n_boot,
            seed=seed + 10,
        )
    if len(cn_neon_traces) >= 2 and "cn_v00_dense" in cn_neon_traces:
        cohorts["CN_2013_neon_4fam_vs_v00"] = certify_market_cohort(
            cn_neon_traces,
            market="CN",
            baseline_id="cn_v00_dense",
            cumulative_n_trials_market=ledger["n_trials_cn"],
            cumulative_trial_sharpes_market=ledger["trial_sharpes_annual_cn"],
            cumulative_n_trials_global=ledger["n_trials_global"],
            cumulative_trial_sharpes_global=ledger["trial_sharpes_annual_global"],
            n_boot=n_boot,
            seed=seed + 20,
        )
    if len(cn_carbon_traces) >= 2 and "f1_champ_v2" in cn_carbon_traces:
        cohorts["CN_2013_carbon_w3b_vs_f1_champ"] = certify_market_cohort(
            cn_carbon_traces,
            market="CN",
            baseline_id="f1_champ_v2",
            cumulative_n_trials_market=ledger["n_trials_cn"],
            cumulative_trial_sharpes_market=ledger["trial_sharpes_annual_cn"],
            cumulative_n_trials_global=ledger["n_trials_global"],
            cumulative_trial_sharpes_global=ledger["trial_sharpes_annual_global"],
            n_boot=n_boot,
            seed=seed + 30,
        )

    us_srs = ledger["trial_sharpes_annual_us"]
    cn_srs = ledger["trial_sharpes_annual_cn"]
    report = {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "sealed_holdout_epoch_day": SEALED_HOLDOUT_EPOCH_DAY,
        "apply_cal_decouple": apply_cal_decouple,
        "cumulative_ledger_summary": {
            "n_trials_us": ledger["n_trials_us"],
            "n_trials_cn": ledger["n_trials_cn"],
            "n_trials_global": ledger["n_trials_global"],
            "counts_by_swarm_market": ledger["counts_by_swarm_market"],
            "per_file_counts": ledger["per_file_counts"],
            "total_nan_count": ledger["total_nan_count"],
            "us_sr1x_std_annual": float(np.std(us_srs, ddof=1)) if len(us_srs) >= 2 else 0.0,
            "cn_sr1x_std_annual": float(np.std(cn_srs, ddof=1)) if len(cn_srs) >= 2 else 0.0,
        },
        "cohorts": cohorts,
    }

    if out_json_path is not None:
        out_p = Path(out_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(_json_clean(report), indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, out_p)

    return report


def _print_compact_report(report: Mapping[str, Any]) -> None:
    led = report["cumulative_ledger_summary"]
    sw = led["counts_by_swarm_market"]
    print("=" * 96)
    print("WAVE-5 INSTITUTIONAL SOTA STATISTICAL CERTIFICATION HARNESS (2024+ SEALED, US/CN FM-8)")
    print("=" * 96)
    print(
        f"Cumulative Trials: GLOBAL={led['n_trials_global']} "
        f"(US={led['n_trials_us']} [Neon={sw['neon_US']}, Carbon={sw['carbon_US']}], "
        f"CN={led['n_trials_cn']} [Neon={sw['neon_CN']}, Carbon={sw['carbon_CN']}]) "
        f"| Total NaNs={led['total_nan_count']}"
    )
    for cname, coh in report["cohorts"].items():
        pbo1 = coh["purged_cscv_pbo_net1x"]
        pbo_ic = coh["purged_cscv_pbo_rank_ic"]
        spa_ic = coh["hansen_spa_rank_ic"]
        spa_n1 = coh["hansen_spa_net1x"]
        print(
            f"\n--- COHORT: {cname} "
            f"(M={coh['n_models']}, T={coh['n_sessions']}, base={coh['baseline_id']}) ---"
        )
        print(
            f"  Purged CSCV-PBO (H={pbo1['label_horizon']}, E={pbo1['embargo_sessions']}): "
            f"Net1x PBO={pbo1['pbo']:.3f} (med_logit={pbo1['logit_median']:+.2f}, "
            f"OOS_SR={pbo1['oos_sharpe_ann_mean']:+.2f}+/-{pbo1['oos_sharpe_ann_std']:.2f}) | "
            f"RankIC PBO={pbo_ic['pbo']:.3f}"
        )
        print(
            f"  Hansen SPA / White RC (RankIC): best={spa_ic['best_candidate']} "
            f"(t={spa_ic['best_t_stat']:+.2f}, p_SPA_c={spa_ic['p_spa_consistent']:.4f}, "
            f"p_RC={spa_ic['p_spa_upper_white_rc']:.4f}) | "
            f"(Net1x): best={spa_n1['best_candidate']} "
            f"(t={spa_n1['best_t_stat']:+.2f}, p_SPA_c={spa_n1['p_spa_consistent']:.4f}, "
            f"p_RC={spa_n1['p_spa_upper_white_rc']:.4f})"
        )
        print(
            f"  {'Model':30s} | {'IC [95% CI]':22s} | {'SR1x [95% CI]':20s} | "
            f"{'DSR_e/n(mkt)':12s} | {'DM_p(IC/N1)':13s} | {'Abst70(IC/DD%)':15s} | "
            f"{'Gates':7s} | Verdict"
        )
        for mid, info in coh["models"].items():
            ci_ic = info["bootstrap_95ci"]["oos_rank_ic"]
            ci_sr = info["bootstrap_95ci"]["oos_net_sharpe_1x"]
            dsr = info["dsr_market_ledger"]
            dm_i = info["dm_vs_baseline_ic"]
            dm_n = info["dm_vs_baseline_net1x"]
            dm_str = "baseline" if dm_i is None else f"{dm_i['p_holm']:.4f}/{dm_n['p_holm']:.4f}"
            ab = info["selective_abstention_asset"] or info["selective_abstention_session"]
            ab_str = (
                f"{ab['ic_lift_tight_vs_full']:+.4f}/{ab['maxdd_reduction_pct_tight_vs_full']:+.0%}"
            )
            sc = info["scorecard"]
            print(
                f"  {mid:30s} | "
                f"{ci_ic['point']:+.4f}[{ci_ic['ci_lo']:+.3f},{ci_ic['ci_hi']:+.3f}] | "
                f"{ci_sr['point']:+5.2f}[{ci_sr['ci_lo']:+5.2f},{ci_sr['ci_hi']:+5.2f}] | "
                f"{dsr['dsr_empirical']:.3f}/{dsr['dsr_null']:.3f}  | {dm_str:13s} | "
                f"{ab_str:15s} | {sc['n_passed']:2d}/{sc['n_total']:2d}   | {sc['verdict']}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wave-5 Institutional Statistical Certification Harness"
    )
    parser.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    parser.add_argument("--carbon-dir", type=Path, default=DEFAULT_CARBON_DIR)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cal-decouple", action="store_true")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_PHASE2_DIR / "wave5_sota_certification_report.json",
    )
    args = parser.parse_args(argv)
    report = run_live_disk_certification_audit(
        phase2_dir=args.phase2_dir,
        carbon_dir=args.carbon_dir,
        n_boot=args.n_boot,
        seed=args.seed,
        apply_cal_decouple=not args.no_cal_decouple,
        out_json_path=args.out_json,
    )
    _print_compact_report(report)
    return 0


__all__ = [
    "DEFAULT_COVERAGES",
    "NEON_LEDGER_FILES",
    "QUANTILE_LEVELS_9",
    "SEALED_HOLDOUT_EPOCH_DAY",
    "VALID_MARKETS",
    "MarketSeparationViolationError",
    "ScorecardThresholds",
    "SealedHoldoutViolationError",
    "SessionModelTrace",
    "benjamini_hochberg_fdr",
    "build_cross_family_ensemble_trace",
    "build_purged_embargoed_mask",
    "certify_market_cohort",
    "compute_annualized_sharpe",
    "compute_calmar",
    "compute_causal_abstention_mask",
    "compute_cumulative_ledger_dsr",
    "compute_cvar",
    "compute_ic_sign_consistency",
    "compute_max_drawdown",
    "compute_purged_cpcv_pbo",
    "compute_quintile_monotonicity",
    "compute_trace_bootstrap_cis",
    "compute_trace_quintile_monotonicity",
    "compute_vol_tertile_regime_slicing",
    "default_hac_lag",
    "diebold_mariano_hac_test",
    "estimate_effective_independent_trials",
    "estimate_politis_white_block_len",
    "evaluate_reliability_scorecard",
    "extract_session_trace_from_npz",
    "hansen_spa_and_reality_check",
    "holm_bonferroni_adjust",
    "load_cumulative_trial_ledger",
    "newey_west_hac_variance",
    "run_live_disk_certification_audit",
    "selective_abstention_audit",
    "stationary_block_bootstrap_ci",
    "stationary_bootstrap_indices",
    "validate_seal_and_market",
]

if __name__ == "__main__":
    raise SystemExit(main())
