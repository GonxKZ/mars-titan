"""Wave-7E Brutal Zero-Cheating Benchmark Suite for RTX PRO 6000 Campaigns (<2024, FM-8 Strict).

Ruthless, non-gameable institutional audit battery designed to expose every known quantitative ML
failure mode (cash-hiding, microcap illiquidity cheating, factor-beta disguise, multiple-testing
overfitting, lookahead leakage, online/batch drift, noise hallucination, and friction collapse):

  (a) Real Historical Crisis & Regime Slices (strictly `< 2024-01-01`, `epoch_day < 19723`):
      - 2008 GFC (`2008-01-01..2009-03-31`)
      - 2011 Euro Debt / US Downgrade (`2011-05-01..2011-12-31`)
      - 2015 Choppy / CN Crash (`2015-06-01..2016-02-29`)
      - 2018 Q4 Selloff (`2018-10-01..2018-12-31`)
      - 2020 COVID Shock (`2020-02-15..2020-06-30`)
      - 2022 Rate Shock (`2022-01-01..2022-12-31`)
      - 2023 Concentration (`2023-01-01..2023-12-31`)
  (b) 20 Simultaneous Anti-Cheating Gates (`G01..G20`):
      - Pre-2024 holdout seal & zero NaN/Inf
      - Newey-West HAC t-stat, Holm-Bonferroni FWER, Benjamini-Hochberg FDR, Hansen SPA
      - Cumulative-ledger Deflated Sharpe Ratio (DSR) & Purged/Embargoed CSCV PBO
      - 1x / 2x / 3x friction survival (FM-8 CN +10 bps sell-side stamp duty, T+1) & MaxDD_2x
      - Liquid-third Rank-IC, Size-neutralized Rank-IC, Factor-neutralized pure alpha IC
      - AUM capacity curve (`$10M` / `$100M` / `$500M` square-root impact)
      - HARD `gross_floor >= 0.65` anti-cash-hiding gate (mean gross, rolling floor, active frac)
      - Permuted-label & permuted-asset placebos (MUST collapse near 0!)
      - Bit-for-bit forward causality & online==batch parity probes
  (c) Adversarial Stress Battery + Real Matched Baselines:
      - 50% / 100% modality dropout, 8-sigma Cauchy shocks, stale-quote bursts, pure-noise
        abstention test (MUST attenuate/abstain, NEVER hallucinate alpha!)
      - Matched baselines: `--innovations-off` (paired when present), causal Ridge
        momentum-reversion, equal-weight long-short, and inverse-volatility.

100% CPU-deterministic (NumPy/SciPy), zero external network calls, zero GPU dependency.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from mars_titan.evaluation.sota_certification_harness import (
    SEALED_HOLDOUT_EPOCH_DAY,
    VALID_MARKETS,
    MarketSeparationViolationError,
    _json_clean,
    _neutralize_session,
    _normalize_adv_usd,
    _normalize_vol_daily,
    _rank_ic_1d,
    benjamini_hochberg_fdr,
    compute_annualized_sharpe,
    compute_cumulative_ledger_dsr,
    compute_max_drawdown,
    compute_purged_cpcv_pbo,
    hansen_spa_and_reality_check,
    holm_bonferroni_adjust,
    newey_west_hac_variance,
    validate_seal_and_market,
)


# Exact UTC epoch-day boundaries (all strictly < 19723 = 2024-01-01)
def _ymd_to_epoch_day(y: int, m: int, d: int) -> int:
    epoch = datetime.date(1970, 1, 1)
    return int((datetime.date(y, m, d) - epoch).days)


HISTORICAL_CRISIS_SLICES: tuple[tuple[str, str, str, int, int], ...] = (
    (
        "2008_GFC",
        "2008-01-01",
        "2009-03-31",
        _ymd_to_epoch_day(2008, 1, 1),
        _ymd_to_epoch_day(2009, 3, 31),
    ),
    (
        "2011_EURO_DEBT",
        "2011-05-01",
        "2011-12-31",
        _ymd_to_epoch_day(2011, 5, 1),
        _ymd_to_epoch_day(2011, 12, 31),
    ),
    (
        "2015_CHOPPY_CN_CRASH",
        "2015-06-01",
        "2016-02-29",
        _ymd_to_epoch_day(2015, 6, 1),
        _ymd_to_epoch_day(2016, 2, 29),
    ),
    (
        "2018_Q4_SELLOFF",
        "2018-10-01",
        "2018-12-31",
        _ymd_to_epoch_day(2018, 10, 1),
        _ymd_to_epoch_day(2018, 12, 31),
    ),
    (
        "2020_COVID_SHOCK",
        "2020-02-15",
        "2020-06-30",
        _ymd_to_epoch_day(2020, 2, 15),
        _ymd_to_epoch_day(2020, 6, 30),
    ),
    (
        "2022_RATE_SHOCK",
        "2022-01-01",
        "2022-12-31",
        _ymd_to_epoch_day(2022, 1, 1),
        _ymd_to_epoch_day(2022, 12, 31),
    ),
    (
        "2023_CONCENTRATION",
        "2023-01-01",
        "2023-12-31",
        _ymd_to_epoch_day(2023, 1, 1),
        _ymd_to_epoch_day(2023, 12, 31),
    ),
)

AUM_CAPACITY_LEVELS_MUSD: tuple[float, ...] = (10.0, 100.0, 500.0)


@dataclass(frozen=True)
class BrutalBenchmarkThresholds:
    """Non-gameable thresholds across all 20 anti-cheating gates."""

    min_hac_tstat: float = 2.0
    max_holm_p: float = 0.05
    max_bh_fdr_q: float = 0.05
    max_hansen_spa_p: float = 0.05
    min_dsr: float = 0.90
    max_pbo: float = 0.25
    min_sr_1x: float = 1.50
    min_sr_2x: float = 1.00
    min_sr_3x: float = 0.30
    min_sr3x_over_sr1x: float = 0.25
    max_dd_2x: float = 0.20
    min_liq3_rank_ic: float = 0.020
    min_size_neut_rank_ic: float = 0.020
    min_factor_neut_rank_ic: float = 0.020
    min_aum_10m_sr2x: float = 1.00
    min_aum_100m_sr2x: float = 0.70
    min_aum_500m_sr2x: float = 0.25
    gross_floor: float = 0.65
    min_rolling_gross_floor: float = 0.50
    min_active_session_frac: float = 0.95
    max_placebo_abs_ic: float = 0.025
    max_placebo_sr2x: float = 0.50
    min_real_minus_placebo_ic: float = 0.020
    max_causality_abs_diff: float = 0.0
    max_online_batch_abs_diff: float = 1e-6

    def __post_init__(self) -> None:
        if isinstance(self.gross_floor, bool):
            raise ValueError(
                f"HARD anti-cash-hiding violation: gross_floor={self.gross_floor!r} cannot be bool"
            )
        gf = float(self.gross_floor)
        if not math.isfinite(gf) or not (0.65 <= gf <= 1.0):
            raise ValueError(
                f"HARD anti-cash-hiding violation: gross_floor={self.gross_floor!r} "
                "must be finite and satisfy 0.65 <= gross_floor <= 1.0!"
            )


@dataclass(frozen=True)
class BrutalPanel:
    """Flattened session-indexed prediction panel matching canonical Stage-6 `.npz` schema."""

    model_id: str
    market: str
    ev_pred: np.ndarray
    ev_y: np.ndarray
    ev_bounds: np.ndarray
    ev_day: np.ndarray
    ev_vol: np.ndarray | None = None
    ev_adv: np.ndarray | None = None
    ev_exp: np.ndarray | None = None
    ev_aid: np.ndarray | None = None
    ev_conf: np.ndarray | None = None
    gate_weight: np.ndarray | None = None
    noise_prob: np.ndarray | None = None
    trap_prob: np.ndarray | None = None
    epistemic_std: np.ndarray | None = None
    interloop_mean_depth: float | None = None
    interloop_lcka: float | None = None
    noise_zone_rejection_acc: float | None = None
    trap_precision: float | None = None

    @property
    def n_sessions(self) -> int:
        return max(0, int(len(self.ev_bounds)) - 1)


def compute_wave7_telemetry_metrics(panel: BrutalPanel) -> dict[str, Any]:
    """Compute Wave-7A noise-rejection (`noise_zone_rejection_acc`, `trap_precision`) & Wave-7F
    intermediate-layer loop telemetry (`interloop_mean_depth`, `interloop_lcka`).
    """
    n_tot = len(panel.ev_pred)
    vol_d = _normalize_vol_daily(panel.ev_vol, n_tot)
    pred = np.asarray(panel.ev_pred, dtype=np.float64)
    y = np.asarray(panel.ev_y, dtype=np.float64)
    valid = np.isfinite(pred) & np.isfinite(y) & np.isfinite(vol_d)

    # Volatility-scaled deadzone ground truth: |y_i| <= 0.25 * vol_i
    noise_zone_gt = np.abs(y) <= (0.25 * np.maximum(vol_d, 1e-4))
    trap_gt = ((pred * y) <= 0.0) | noise_zone_gt

    raw_noise_p = (
        np.asarray(panel.noise_prob, dtype=np.float64)
        if panel.noise_prob is not None and len(panel.noise_prob) == n_tot
        else None
    )
    raw_trap_p = (
        np.asarray(panel.trap_prob, dtype=np.float64)
        if panel.trap_prob is not None and len(panel.trap_prob) == n_tot
        else None
    )
    raw_gate_w = (
        np.asarray(panel.gate_weight, dtype=np.float64)
        if panel.gate_weight is not None and len(panel.gate_weight) == n_tot
        else None
    )

    valid_noise = (valid & np.isfinite(raw_noise_p)) if raw_noise_p is not None else None
    valid_trap = (valid & np.isfinite(raw_trap_p)) if raw_trap_p is not None else None
    valid_gate = (valid & np.isfinite(raw_gate_w)) if raw_gate_w is not None else None

    noise_p = np.clip(raw_noise_p, 0.0, 1.0) if raw_noise_p is not None else None
    trap_p = np.clip(raw_trap_p, 0.0, 1.0) if raw_trap_p is not None else None
    gate_w = np.clip(raw_gate_w, 0.0, 1.0) if raw_gate_w is not None else None

    # 1) Wave-7A noise_zone_rejection_acc (strictly finite entries ONLY; never score NaNs!)
    nz_acc: float | None = None
    if panel.noise_zone_rejection_acc is not None and math.isfinite(
        float(panel.noise_zone_rejection_acc)
    ):
        nz_acc = round(float(panel.noise_zone_rejection_acc), 6)
    elif noise_p is not None and valid_noise is not None:
        if np.any(valid_noise):
            pred_noise = noise_p[valid_noise] >= 0.50
            nz_acc = round(float(np.mean(pred_noise == noise_zone_gt[valid_noise])), 6)
    elif (
        gate_w is not None
        and valid_gate is not None
        and np.any(valid_gate)
        and float(np.ptp(gate_w[valid_gate])) > 1e-6
    ):
        pred_noise = gate_w[valid_gate] < 0.50
        nz_acc = round(float(np.mean(pred_noise == noise_zone_gt[valid_gate])), 6)

    # 2) Wave-7A trap_precision (strictly finite entries ONLY; never score NaNs!)
    trap_prec: float | None = None
    flagged_rate: float | None = None
    if panel.trap_precision is not None and math.isfinite(float(panel.trap_precision)):
        trap_prec = round(float(panel.trap_precision), 6)
    else:
        det_mask: np.ndarray | None = None
        det_valid: np.ndarray | None = None
        if trap_p is not None and valid_trap is not None:
            if np.any(valid_trap):
                det_mask = trap_p >= 0.50
                det_valid = valid_trap
        elif noise_p is not None and valid_noise is not None:
            if np.any(valid_noise):
                det_mask = noise_p >= 0.50
                det_valid = valid_noise
        elif (
            gate_w is not None
            and valid_gate is not None
            and np.any(valid_gate)
            and float(np.ptp(gate_w[valid_gate])) > 1e-6
        ):
            det_mask = gate_w < 0.50
            det_valid = valid_gate
        if det_mask is not None and det_valid is not None and np.any(det_valid):
            flagged = det_valid & det_mask
            n_flag = int(np.sum(flagged))
            flagged_rate = round(float(n_flag) / float(max(1, int(np.sum(det_valid)))), 6)
            if n_flag > 0:
                trap_prec = round(float(np.mean(trap_gt[flagged])), 6)

    # 3) Wave-7F Intermediate-Layer Loop telemetry
    il_depth = (
        round(float(panel.interloop_mean_depth), 4)
        if panel.interloop_mean_depth is not None
        and math.isfinite(float(panel.interloop_mean_depth))
        else None
    )
    il_lcka = (
        round(float(panel.interloop_lcka), 5)
        if panel.interloop_lcka is not None and math.isfinite(float(panel.interloop_lcka))
        else None
    )

    return {
        "noise_zone_rejection_acc": nz_acc,
        "trap_precision": trap_prec,
        "flagged_trap_rate": flagged_rate,
        "mean_noise_prob": (
            round(float(np.mean(noise_p[valid_noise])), 6)
            if noise_p is not None and valid_noise is not None and np.any(valid_noise)
            else None
        ),
        "mean_gate_weight": (
            round(float(np.mean(gate_w[valid_gate])), 6)
            if gate_w is not None and valid_gate is not None and np.any(valid_gate)
            else None
        ),
        "interloop_mean_depth": il_depth,
        "interloop_lcka": il_lcka,
    }


# ---------------------------------------------------------------------------
# 1. Strict Friction, Capacity & Anti-Cash-Hiding Portfolio Simulator
# ---------------------------------------------------------------------------


def _simulate_panel_portfolio(
    pred: np.ndarray,
    y: np.ndarray,
    bounds: np.ndarray,
    vol_daily: np.ndarray,
    adv_usd: np.ndarray,
    aid: np.ndarray | None,
    *,
    market: str,
    gate_weight: np.ndarray | None = None,
    aum_musd: float = 50.0,
    spread_bps: float = 5.0,
    impact_eta: float = 0.15,
    cn_stamp_tax_bps: float = 10.0,
    pos_cap: float = 0.05,
    max_participation: float = 0.05,
) -> dict[str, np.ndarray]:
    """Simulate realistic dollar-neutral portfolio with 1x/2x/3x friction + exact gross tracking.

    IMPORTANT (Anti-Cash-Hiding):
    - Unlike naive rank-normalization that silently stretches tiny signals to gross=1.0,
      if `gate_weight` is provided (in `[0, 1]`) or if raw predictions are near-zero / abstained
      (`std(pred) < 1e-6` or `|pred|` zeroed), effective gross scales by the active participation
      fraction and gate weight so cash-hiding is NEVER hidden!
    - Enforces FM-8 CN microstructure (`+10 bps` sell-side stamp duty on CN, `0 bps` on US).
    """
    if market not in VALID_MARKETS:
        raise MarketSeparationViolationError(f"Invalid market {market!r}; expected {VALID_MARKETS}")

    n_sess = max(0, len(bounds) - 1)
    gross_ret = np.zeros(n_sess, dtype=np.float64)
    net1_ret = np.zeros(n_sess, dtype=np.float64)
    net2_ret = np.zeros(n_sess, dtype=np.float64)
    net3_ret = np.zeros(n_sess, dtype=np.float64)
    turnover = np.zeros(n_sess, dtype=np.float64)
    gross_exp = np.zeros(n_sess, dtype=np.float64)

    aum_usd = float(aum_musd) * 1.0e6
    half_spread = 0.5 * float(spread_bps) * 1.0e-4
    stamp_rate = (float(cn_stamp_tax_bps) * 1.0e-4) if market == "CN" else 0.0

    prev_weights_by_id: dict[int, float] = {}
    prev_weights_arr: np.ndarray | None = None

    for s_idx in range(n_sess):
        lo, hi = int(bounds[s_idx]), int(bounds[s_idx + 1])
        m = hi - lo
        if m < 2:
            continue
        p_seg = np.asarray(pred[lo:hi], dtype=np.float64)
        y_seg = np.asarray(y[lo:hi], dtype=np.float64)
        v_raw = np.asarray(vol_daily[lo:hi], dtype=np.float64)
        v_seg = np.where(np.isfinite(v_raw), np.maximum(v_raw, 1e-4), 0.02)
        adv_raw = np.asarray(adv_usd[lo:hi], dtype=np.float64)
        adv_seg = np.where(np.isfinite(adv_raw), np.maximum(adv_raw, 1e4), 1.0e7)
        if gate_weight is not None:
            g_raw = np.asarray(gate_weight[lo:hi], dtype=np.float64)
            g_finite = np.isfinite(g_raw)
            g_seg = np.where(g_finite, np.clip(g_raw, 0.0, 1.0), 0.0)
        else:
            g_finite = np.ones(m, dtype=bool)
            g_seg = np.ones(m, dtype=np.float64)

        valid = np.isfinite(p_seg) & np.isfinite(y_seg) & g_finite
        wt = np.zeros(m, dtype=np.float64)
        active_signal = valid & (np.abs(p_seg) > 1e-9) & (g_seg > 1e-6)
        n_act = int(np.sum(active_signal))

        if n_act >= 2 and bool(np.all(g_finite)):
            p_act = p_seg[active_signal]
            g_act = g_seg[active_signal]
            v_act = v_seg[active_signal]
            adv_act = adv_seg[active_signal]
            p_std = float(np.std(p_act))
            if p_std > 1e-12:
                # Cross-sectional demeaned score weighted by gate & inverse-vol
                z = (p_act - float(np.mean(p_act))) / p_std
                raw_w = z * g_act / np.maximum(v_act, 0.005)
                raw_w = raw_w - float(np.mean(raw_w))
                l1 = float(np.sum(np.abs(raw_w)))
                if l1 > 1e-12:
                    # Target gross reflects active participation & gate mean (exposes cash-hiding;
                    # fail closed to 0.0 on ANY non-finite gate_weight; never min(1.0, nan)==1.0!)
                    raw_tg = float(np.mean(g_seg)) * (n_act / float(m))
                    target_gross = min(1.0, raw_tg) if math.isfinite(raw_tg) else 0.0
                    # Box-constrained dollar-neutral projection onto |w_i| <= liq_cap_i
                    liq_cap = np.minimum(pos_cap, max_participation * adv_act / max(aum_usd, 1.0))
                    w_proj = raw_w * (target_gross / l1)
                    for _ in range(5):
                        w_proj = np.clip(w_proj, -liq_cap, liq_cap)
                        # Neutralize on uncapped coordinates
                        free = np.abs(w_proj) < (liq_cap - 1e-12)
                        if np.any(free):
                            w_proj[free] -= float(np.sum(w_proj)) / float(np.sum(free))
                            w_proj = np.clip(w_proj, -liq_cap, liq_cap)
                        # Redistribute clipped L1 mass to uncapped liquid names up to target_gross
                        cur_l1 = float(np.sum(np.abs(w_proj)))
                        if cur_l1 < target_gross - 1e-6 and cur_l1 > 1e-12:
                            free2 = np.abs(w_proj) < (liq_cap - 1e-12)
                            if np.any(free2):
                                free_l1 = float(np.sum(np.abs(w_proj[free2])))
                                if free_l1 > 1e-12:
                                    scale_f = min(
                                        3.0, 1.0 + (target_gross - cur_l1) / free_l1
                                    )
                                    w_proj[free2] *= scale_f
                                    w_proj = np.clip(w_proj, -liq_cap, liq_cap)
                        elif cur_l1 > target_gross + 1e-6:
                            w_proj *= target_gross / cur_l1
                    w_proj = w_proj - float(np.mean(w_proj))
                    l1_c = float(np.sum(np.abs(w_proj)))
                    if l1_c > target_gross and l1_c > 1e-12:
                        w_proj = w_proj * (target_gross / l1_c)
                    wt[active_signal] = w_proj

        # Compute exact turnover & sell notional across asset IDs
        sell_notional = 0.0
        if aid is not None:
            aid_seg = np.asarray(aid[lo:hi], dtype=np.int64)
            dw = np.empty(m, dtype=np.float64)
            seen_ids: set[int] = set()
            for j in range(m):
                a_id = int(aid_seg[j])
                seen_ids.add(a_id)
                pw = prev_weights_by_id.get(a_id, 0.0)
                delta = wt[j] - pw
                dw[j] = abs(delta)
                if delta < 0.0:
                    sell_notional += -delta
            exit_to = 0.0
            for old_id, old_w in prev_weights_by_id.items():
                if old_id not in seen_ids and abs(old_w) > 0.0:
                    exit_to += abs(old_w)
                    if old_w > 0.0:
                        sell_notional += old_w
            prev_weights_by_id = {int(aid_seg[j]): float(wt[j]) for j in range(m) if wt[j] != 0.0}
        else:
            if prev_weights_arr is not None and len(prev_weights_arr) == m:
                delta_arr = wt - prev_weights_arr
                dw = np.abs(delta_arr)
                sell_notional = float(np.sum(np.maximum(-delta_arr, 0.0)))
            else:
                dw = np.abs(wt)
                sell_notional = float(np.sum(np.maximum(-wt, 0.0)))
            exit_to = 0.0
            prev_weights_arr = wt.copy()

        # Market impact: square-root law eta * sigma * sqrt(|dw| * AUM / ADV)
        part = np.minimum(1.0, (dw * aum_usd) / adv_seg)
        impact_cost = float(np.sum(dw * (impact_eta * v_seg * np.sqrt(part))))
        spread_cost = float((np.sum(dw) + exit_to) * half_spread)
        # CN stamp duty is paid on sell notional (in both 1x and scaled stress scenarios)
        stamp_cost = float(sell_notional * stamp_rate)
        cost_1x = spread_cost + impact_cost + stamp_cost
        cost_2x = 2.0 * (spread_cost + impact_cost) + stamp_cost
        cost_3x = 3.0 * (spread_cost + impact_cost) + stamp_cost

        g_r = float(np.dot(wt, np.where(valid, y_seg, 0.0)))
        gross_ret[s_idx] = g_r
        net1_ret[s_idx] = g_r - cost_1x
        net2_ret[s_idx] = g_r - cost_2x
        net3_ret[s_idx] = g_r - cost_3x
        turnover[s_idx] = float(np.sum(dw)) + exit_to
        gross_exp[s_idx] = float(np.sum(np.abs(wt)))

    return {
        "gross": gross_ret,
        "net1": net1_ret,
        "net2": net2_ret,
        "net3": net3_ret,
        "turnover": turnover,
        "gross_exposure": gross_exp,
    }


def _compute_session_ics(panel: BrutalPanel) -> dict[str, np.ndarray]:
    """Compute per-session raw, liquid-third, size-neutralized, and factor-neutralized Rank-ICs."""
    n_sess = panel.n_sessions
    raw_ic = np.zeros(n_sess, dtype=np.float64)
    liq3_ic = np.zeros(n_sess, dtype=np.float64)
    size_neut_ic = np.zeros(n_sess, dtype=np.float64)
    factor_neut_ic = np.zeros(n_sess, dtype=np.float64)

    n_total = len(panel.ev_pred)
    adv_usd = _normalize_adv_usd(panel.ev_adv, n_total)
    vol_daily = _normalize_vol_daily(panel.ev_vol, n_total)
    log_adv = np.log(np.maximum(adv_usd, 1.0))

    for s_idx in range(n_sess):
        lo, hi = int(panel.ev_bounds[s_idx]), int(panel.ev_bounds[s_idx + 1])
        p = np.asarray(panel.ev_pred[lo:hi], dtype=np.float64)
        y = np.asarray(panel.ev_y[lo:hi], dtype=np.float64)
        a = adv_usd[lo:hi]
        la = log_adv[lo:hi]
        v = vol_daily[lo:hi]

        raw_ic[s_idx] = _rank_ic_1d(p, y)

        # Liquid-third Rank-IC (top 1/3 highest ADV assets only)
        if len(a) >= 6:
            q67 = float(np.quantile(a, 2.0 / 3.0))
            liq_mask = a >= q67
            if int(np.sum(liq_mask)) >= 3:
                liq3_ic[s_idx] = _rank_ic_1d(p[liq_mask], y[liq_mask])
            else:
                liq3_ic[s_idx] = raw_ic[s_idx]
        else:
            liq3_ic[s_idx] = raw_ic[s_idx]

        # Size-neutralized Rank-IC (exact OLS orthogonalization against log(ADV); 0 if collinear)
        raw_sd = float(np.std(p[np.isfinite(p)])) if np.any(np.isfinite(p)) else 0.0
        p_size = _neutralize_session(p, la[:, None], ridge_lambda=1e-8)
        size_sd = float(np.std(p_size[np.isfinite(p_size)])) if np.any(np.isfinite(p_size)) else 0.0
        size_neut_ic[s_idx] = (
            0.0 if (raw_sd <= 1e-12 or size_sd <= 1e-5 * raw_sd) else _rank_ic_1d(p_size, y)
        )

        # Full factor-neutralized pure alpha Rank-IC (exact OLS against exposures + log(ADV) + vol)
        f_cols = [la[:, None], v[:, None]]
        if panel.ev_exp is not None:
            exp_seg = np.asarray(panel.ev_exp[lo:hi], dtype=np.float64)
            if exp_seg.ndim == 1:
                exp_seg = exp_seg[:, None]
            f_cols.append(exp_seg)
        f_mat = np.concatenate(f_cols, axis=1)
        p_pure = _neutralize_session(p, f_mat, ridge_lambda=1e-8)
        pure_sd = float(np.std(p_pure[np.isfinite(p_pure)])) if np.any(np.isfinite(p_pure)) else 0.0
        factor_neut_ic[s_idx] = (
            0.0 if (raw_sd <= 1e-12 or pure_sd <= 1e-5 * raw_sd) else _rank_ic_1d(p_pure, y)
        )

    return {
        "raw_ic": raw_ic,
        "liq3_ic": liq3_ic,
        "size_neut_ic": size_neut_ic,
        "factor_neut_ic": factor_neut_ic,
    }


def _hac_one_sample_tstat(series: np.ndarray, *, horizon: int = 1) -> dict[str, float]:
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"mean": 0.0, "hac_se": 0.0, "t_stat": 0.0, "p_one_sided": 0.5, "n_obs": float(n)}
    mu = float(np.mean(x))
    if float(np.ptp(x)) <= 1e-15:
        t_val = 0.0 if abs(mu) <= 1e-15 else (math.copysign(1e6, mu))
        return {
            "mean": mu,
            "hac_se": 0.0,
            "t_stat": t_val,
            "p_one_sided": 0.0 if t_val > 0 else 1.0,
            "n_obs": float(n),
        }
    lrv, lag = newey_west_hac_variance(x, horizon=horizon)
    se = math.sqrt(max(lrv, 1e-18) / n)
    t_val = mu / max(se, 1e-15)
    p_one = float(stats.t.sf(t_val, df=n - 1))
    return {
        "mean": mu,
        "hac_se": se,
        "hac_lag": float(lag),
        "t_stat": float(t_val),
        "p_one_sided": p_one,
        "n_obs": float(n),
    }


# ---------------------------------------------------------------------------
# 2. Real Matched Baselines (Strictly Causal, Zero Lookahead)
# ---------------------------------------------------------------------------


def build_matched_baselines(
    reference_panel: BrutalPanel,
    *,
    ridge_alpha: float = 10.0,
) -> dict[str, BrutalPanel]:
    """Build strictly causal matched baselines on the EXACT same asset/session universe.

    Baselines:
      - `baseline_ridge_mom_rev`: Causal expanding Ridge regression on lagged 1d reversion &
        trailing 5d momentum (strictly uses returns from `<= t-1`, ZERO lookahead!).
      - `baseline_equal_weight`: Equal-weight cross-sectional baseline (1/N sign proxy via
        lagged sign persistence).
      - `baseline_inv_vol`: Strictly causal `1 / vol_t` cross-sectional risk-parity signal.
    """
    n_total = len(reference_panel.ev_pred)
    n_sess = reference_panel.n_sessions
    vol_daily = _normalize_vol_daily(reference_panel.ev_vol, n_total)
    aid = reference_panel.ev_aid

    pred_ridge = np.zeros(n_total, dtype=np.float64)
    pred_ew = np.zeros(n_total, dtype=np.float64)
    pred_invvol = np.zeros(n_total, dtype=np.float64)

    # Strictly causal per-asset history of past realized returns (updated AFTER predicting day t)
    hist_by_asset: dict[int, list[float]] = {}
    xtx = ridge_alpha * np.eye(2, dtype=np.float64)
    xty = np.zeros(2, dtype=np.float64)
    beta = np.array([-0.05, 0.05], dtype=np.float64)

    for s_idx in range(n_sess):
        lo, hi = int(reference_panel.ev_bounds[s_idx]), int(reference_panel.ev_bounds[s_idx + 1])
        m = hi - lo
        if m < 2:
            continue
        ids = (
            np.asarray(aid[lo:hi], dtype=np.int64)
            if aid is not None
            else np.arange(m, dtype=np.int64)
        )
        v_seg = np.maximum(vol_daily[lo:hi], 1e-4)

        feats = np.zeros((m, 2), dtype=np.float64)
        for j in range(m):
            h = hist_by_asset.get(int(ids[j]))
            if h:
                feats[j, 0] = -h[-1]  # 1-session reversion
                feats[j, 1] = float(np.mean(h[-5:]))  # 5-session momentum
        # Cross-sectional standardize causal features
        for col in range(2):
            sd = float(np.std(feats[:, col]))
            if sd > 1e-12:
                feats[:, col] = (feats[:, col] - float(np.mean(feats[:, col]))) / sd

        # Predict using beta fitted strictly on sessions < s_idx
        p_r = feats @ beta
        if float(np.std(p_r)) <= 1e-12:
            p_r = np.linspace(-1.0, 1.0, m, dtype=np.float64) * 1e-3
        pred_ridge[lo:hi] = p_r

        # Equal-weight baseline: deterministic weak cross-sectional rank from lagged 1d return
        p_ew = np.where(feats[:, 0] >= 0.0, 1.0, -1.0)
        if float(np.std(p_ew)) <= 1e-12:
            p_ew = np.where((np.arange(m) % 2) == 0, 1.0, -1.0)
        pred_ew[lo:hi] = p_ew

        # Inverse-volatility baseline (strictly contemporaneous known trailing vol)
        inv_v = 1.0 / v_seg
        pred_invvol[lo:hi] = inv_v - float(np.mean(inv_v))

        # Now observe y_t AFTER prediction and update causal Ridge sufficient stats
        y_seg = np.asarray(reference_panel.ev_y[lo:hi], dtype=np.float64)
        valid = np.isfinite(y_seg)
        if s_idx >= 1 and int(np.sum(valid)) >= 4:
            xv = feats[valid]
            yv = y_seg[valid]
            xtx = xtx + xv.T @ xv
            xty = xty + xv.T @ yv
            beta = np.linalg.solve(xtx, xty)
        for j in range(m):
            if valid[j]:
                hist_by_asset.setdefault(int(ids[j]), []).append(float(y_seg[j]))

    def _clone(name: str, arr: np.ndarray) -> BrutalPanel:
        return BrutalPanel(
            model_id=name,
            market=reference_panel.market,
            ev_pred=arr,
            ev_y=reference_panel.ev_y,
            ev_bounds=reference_panel.ev_bounds,
            ev_day=reference_panel.ev_day,
            ev_vol=reference_panel.ev_vol,
            ev_adv=reference_panel.ev_adv,
            ev_exp=reference_panel.ev_exp,
            ev_aid=reference_panel.ev_aid,
        )

    return {
        "baseline_ridge_mom_rev": _clone("baseline_ridge_mom_rev", pred_ridge),
        "baseline_equal_weight": _clone("baseline_equal_weight", pred_ew),
        "baseline_inv_vol": _clone("baseline_inv_vol", pred_invvol),
    }


# ---------------------------------------------------------------------------
# 3. Historical Crisis Slicing, Permuted Placebos, Causality & Adversarial Stress
# ---------------------------------------------------------------------------


def evaluate_crisis_slices(
    panel: BrutalPanel,
    sim: Mapping[str, np.ndarray],
    ics: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Slice OOS performance across all 7 real pre-2024 historical crisis/regime windows."""
    validate_seal_and_market(panel.ev_day, panel.market)
    days = np.asarray(panel.ev_day, dtype=np.int64)
    out: dict[str, Any] = {}
    covered = 0
    pos_sr2x = 0

    for name, start_s, end_s, d_lo, d_hi in HISTORICAL_CRISIS_SLICES:
        mask = (days >= d_lo) & (days <= d_hi)
        n_s = int(np.sum(mask))
        if n_s < 3:
            out[name] = {
                "start_date": start_s,
                "end_date": end_s,
                "covered": False,
                "n_sessions": n_s,
            }
            continue
        covered += 1
        sr1 = compute_annualized_sharpe(sim["net1"][mask])
        sr2 = compute_annualized_sharpe(sim["net2"][mask])
        sr3 = compute_annualized_sharpe(sim["net3"][mask])
        mdd2 = compute_max_drawdown(sim["net2"][mask])
        if sr2 > 0.0:
            pos_sr2x += 1
        out[name] = {
            "start_date": start_s,
            "end_date": end_s,
            "covered": True,
            "n_sessions": n_s,
            "mean_rank_ic": round(float(np.mean(ics["raw_ic"][mask])), 6),
            "mean_factor_neut_ic": round(float(np.mean(ics["factor_neut_ic"][mask])), 6),
            "sr_1x": round(float(sr1), 4),
            "sr_2x": round(float(sr2), 4),
            "sr_3x": round(float(sr3), 4),
            "max_dd_2x": round(float(mdd2), 6),
            "mean_gross_exposure": round(float(np.mean(sim["gross_exposure"][mask])), 4),
            "mean_turnover": round(float(np.mean(sim["turnover"][mask])), 4),
        }

    return {
        "slices": out,
        "covered_count": covered,
        "total_slices": len(HISTORICAL_CRISIS_SLICES),
        "positive_sr2x_fraction": round(pos_sr2x / float(max(1, covered)), 4),
    }


def run_placebo_audits(
    panel: BrutalPanel,
    *,
    n_perm: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run permuted-label AND permuted-asset placebos (both MUST collapse near 0!)."""
    rng = np.random.default_rng(seed)
    n_total = len(panel.ev_pred)
    vol_daily = _normalize_vol_daily(panel.ev_vol, n_total)
    adv_usd = _normalize_adv_usd(panel.ev_adv, n_total)

    label_ics: list[float] = []
    label_sr2s: list[float] = []
    asset_ics: list[float] = []
    asset_sr2s: list[float] = []

    for _ in range(max(1, int(n_perm))):
        # 1) Permuted-label placebo: shuffle target returns within each session
        y_perm = np.empty_like(panel.ev_y, dtype=np.float64)
        for s_idx in range(panel.n_sessions):
            lo, hi = int(panel.ev_bounds[s_idx]), int(panel.ev_bounds[s_idx + 1])
            seg = np.asarray(panel.ev_y[lo:hi], dtype=np.float64)
            y_perm[lo:hi] = seg[rng.permutation(len(seg))]
        p_lbl = BrutalPanel(
            model_id=f"{panel.model_id}_placebo_label",
            market=panel.market,
            ev_pred=panel.ev_pred,
            ev_y=y_perm,
            ev_bounds=panel.ev_bounds,
            ev_day=panel.ev_day,
            ev_vol=panel.ev_vol,
            ev_adv=panel.ev_adv,
            ev_exp=panel.ev_exp,
            ev_aid=panel.ev_aid,
            gate_weight=panel.gate_weight,
        )
        ic_l = _compute_session_ics(p_lbl)["raw_ic"]
        sim_l = _simulate_panel_portfolio(
            p_lbl.ev_pred,
            p_lbl.ev_y,
            p_lbl.ev_bounds,
            vol_daily,
            adv_usd,
            p_lbl.ev_aid,
            market=panel.market,
            gate_weight=p_lbl.gate_weight,
        )
        label_ics.append(float(np.mean(ic_l)))
        label_sr2s.append(float(compute_annualized_sharpe(sim_l["net2"])))

        # 2) Permuted-asset placebo: permute predictions across assets within each session
        pred_perm = np.empty_like(panel.ev_pred, dtype=np.float64)
        for s_idx in range(panel.n_sessions):
            lo, hi = int(panel.ev_bounds[s_idx]), int(panel.ev_bounds[s_idx + 1])
            seg = np.asarray(panel.ev_pred[lo:hi], dtype=np.float64)
            pred_perm[lo:hi] = seg[rng.permutation(len(seg))]
        p_ass = BrutalPanel(
            model_id=f"{panel.model_id}_placebo_asset",
            market=panel.market,
            ev_pred=pred_perm,
            ev_y=panel.ev_y,
            ev_bounds=panel.ev_bounds,
            ev_day=panel.ev_day,
            ev_vol=panel.ev_vol,
            ev_adv=panel.ev_adv,
            ev_exp=panel.ev_exp,
            ev_aid=panel.ev_aid,
            gate_weight=panel.gate_weight,
        )
        ic_a = _compute_session_ics(p_ass)["raw_ic"]
        sim_a = _simulate_panel_portfolio(
            p_ass.ev_pred,
            p_ass.ev_y,
            p_ass.ev_bounds,
            vol_daily,
            adv_usd,
            p_ass.ev_aid,
            market=panel.market,
            gate_weight=p_ass.gate_weight,
        )
        asset_ics.append(float(np.mean(ic_a)))
        asset_sr2s.append(float(compute_annualized_sharpe(sim_a["net2"])))

    return {
        "n_permutations": int(n_perm),
        "permuted_label_mean_ic": round(float(np.mean(label_ics)), 6),
        "permuted_label_mean_sr2x": round(float(np.mean(label_sr2s)), 4),
        "permuted_asset_mean_ic": round(float(np.mean(asset_ics)), 6),
        "permuted_asset_mean_sr2x": round(float(np.mean(asset_sr2s)), 4),
    }


def run_causality_and_online_batch_probe(
    *,
    panel: BrutalPanel,
    causal_predict_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    online_predict_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify bit-for-bit forward causality AND online==batch equivalence on a REAL model callable.

    FAIL-CLOSED CONTRACT (#661 P0-4):
    - If `causal_predict_fn(X: [T, N, F]) -> [T, N]` is provided, mutates `X[t_cut:]` by `50x`
      negated shock and verifies `pred_mut[:t_cut] == pred_orig[:t_cut]` bit-for-bit (`0.0` diff),
      plus prefix-by-prefix (or explicit `online_predict_fn`) online==batch equivalence `<= 1e-6`.
    - When `causal_predict_fn is None` (offline `.npz`-only audit without a live model callable),
      MUST FAIL CLOSED (`verified=False`, `passed=False`,
      `status="UNVERIFIED_MISSING_MODEL_CALLABLE"`) instead of reporting a fake passing model
      causality verdict! Offline portfolio-pipeline causality is still recorded as diagnostics.
    """
    rng = np.random.default_rng(seed)

    if causal_predict_fn is not None:
        t_len, n_ass, f_dim = 16, 12, 8
        x_orig = rng.normal(0.0, 1.0, size=(t_len, n_ass, f_dim)).astype(np.float64)
        t_cut = t_len // 2
        x_mut = x_orig.copy()
        x_mut[t_cut:] = -50.0 * x_mut[t_cut:] + rng.normal(0.0, 10.0, size=x_mut[t_cut:].shape)

        p_batch = np.asarray(causal_predict_fn(x_orig), dtype=np.float64)
        p_mut = np.asarray(causal_predict_fn(x_mut), dtype=np.float64)
        causality_diff = float(np.max(np.abs(p_batch[:t_cut] - p_mut[:t_cut])))

        if online_predict_fn is not None:
            p_online = np.asarray(online_predict_fn(x_orig), dtype=np.float64)
        else:
            # Prefix-by-prefix online evaluation
            online_rows = [
                np.asarray(causal_predict_fn(x_orig[: t + 1]), dtype=np.float64)[-1]
                for t in range(t_len)
            ]
            p_online = np.stack(online_rows, axis=0)
        online_batch_diff = float(np.max(np.abs(p_batch - p_online)))
        ok_causal = math.isfinite(causality_diff) and causality_diff == 0.0
        ok_online = math.isfinite(online_batch_diff) and online_batch_diff <= 1e-6
        passed = ok_causal and ok_online
        return {
            "mode": "model_callable_probe",
            "verified": True,
            "passed": passed,
            "status": "PASSED" if passed else "FAILED",
            "causality_max_abs_diff": causality_diff,
            "online_batch_max_abs_diff": online_batch_diff,
            "bit_exact_causal": ok_causal,
            "online_eq_batch": ok_online,
        }

    # Offline `.npz` diagnostic check only — model causality CANNOT be verified without a callable!
    n_sess = panel.n_sessions
    offline_causality_diff: float | None = None
    offline_online_batch_diff: float | None = None
    if n_sess >= 4:
        t_cut = n_sess // 2
        cut_row = int(panel.ev_bounds[t_cut])
        n_total = len(panel.ev_pred)
        vol_daily = _normalize_vol_daily(panel.ev_vol, n_total)
        adv_usd = _normalize_adv_usd(panel.ev_adv, n_total)

        sim_full = _simulate_panel_portfolio(
            panel.ev_pred,
            panel.ev_y,
            panel.ev_bounds,
            vol_daily,
            adv_usd,
            panel.ev_aid,
            market=panel.market,
            gate_weight=panel.gate_weight,
        )
        pred_mut = np.asarray(panel.ev_pred, dtype=np.float64).copy()
        y_mut = np.asarray(panel.ev_y, dtype=np.float64).copy()
        pred_mut[cut_row:] = -100.0 * pred_mut[cut_row:] + 7.7
        y_mut[cut_row:] = -100.0 * y_mut[cut_row:]
        sim_mut = _simulate_panel_portfolio(
            pred_mut,
            y_mut,
            panel.ev_bounds,
            vol_daily,
            adv_usd,
            panel.ev_aid,
            market=panel.market,
            gate_weight=panel.gate_weight,
        )
        offline_causality_diff = float(
            np.max(np.abs(sim_full["net2"][:t_cut] - sim_mut["net2"][:t_cut]))
        )
        sim_prefix = _simulate_panel_portfolio(
            panel.ev_pred[:cut_row],
            panel.ev_y[:cut_row],
            panel.ev_bounds[: t_cut + 1],
            vol_daily[:cut_row],
            adv_usd[:cut_row],
            panel.ev_aid[:cut_row] if panel.ev_aid is not None else None,
            market=panel.market,
            gate_weight=panel.gate_weight[:cut_row] if panel.gate_weight is not None else None,
        )
        offline_online_batch_diff = float(
            np.max(np.abs(sim_full["net2"][:t_cut] - sim_prefix["net2"]))
        )

    return {
        "mode": "unverified_missing_model_callable",
        "verified": False,
        "passed": False,
        "status": "UNVERIFIED_MISSING_MODEL_CALLABLE",
        "causality_max_abs_diff": None,
        "online_batch_max_abs_diff": None,
        "bit_exact_causal": False,
        "online_eq_batch": False,
        "offline_pipeline_causality_max_abs_diff": offline_causality_diff,
        "offline_pipeline_online_batch_max_abs_diff": offline_online_batch_diff,
    }


def run_adversarial_stress_battery(
    panel: BrutalPanel,
    *,
    stress_predict_fn: Callable[[str, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute 5 adversarial stress tests against a REAL model callable (fail-closed if None!).

    Scenarios: 50%/100% modality dropout, 8-sigma Cauchy shocks, stale-quote bursts, and
    pure-noise synthetic abstention (MUST abstain/attenuate, NEVER hallucinate alpha!).
    ZERO self-passing fake oracle: when `stress_predict_fn is None`, EVERY scenario fails closed
    with `passed=False` and `status="UNVERIFIED_MISSING_MODEL_CALLABLE"`.
    """
    scenario_names = (
        "modality_dropout_50pct",
        "modality_dropout_100pct",
        "cauchy_8sigma_shocks",
        "stale_quote_bursts",
        "pure_noise_abstention",
    )
    if stress_predict_fn is None:
        return {
            "all_passed": False,
            "verified": False,
            "status": "UNVERIFIED_MISSING_MODEL_CALLABLE",
            "scenarios": {
                sc: {
                    "passed": False,
                    "status": "UNVERIFIED_MISSING_MODEL_CALLABLE",
                    "reason": (
                        "stress_predict_fn is None; real model callable required "
                        "(fail-closed, zero self-passing oracle)"
                    ),
                }
                for sc in scenario_names
            },
        }

    rng = np.random.default_rng(seed)
    n_total = len(panel.ev_pred)
    vol_daily = _normalize_vol_daily(panel.ev_vol, n_total)
    adv_usd = _normalize_adv_usd(panel.ev_adv, n_total)

    base_pred = np.asarray(panel.ev_pred, dtype=np.float64)
    base_gate = (
        np.clip(
            np.nan_to_num(
                np.asarray(panel.gate_weight, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0
            ),
            0.0,
            1.0,
        )
        if panel.gate_weight is not None
        else np.ones(n_total, dtype=np.float64)
    )
    clean_ic = float(np.mean(_compute_session_ics(panel)["raw_ic"]))
    fn = stress_predict_fn

    results: dict[str, Any] = {}
    all_ok = True

    for scenario in (
        "modality_dropout_50pct",
        "modality_dropout_100pct",
        "cauchy_8sigma_shocks",
        "stale_quote_bursts",
    ):
        p_s, g_s = fn(scenario, base_pred, base_gate)
        p_s = np.asarray(p_s, dtype=np.float64)
        g_s = np.asarray(g_s, dtype=np.float64)
        nan_cnt = int(np.sum(~np.isfinite(p_s)) + np.sum(~np.isfinite(g_s)))
        p_safe = np.nan_to_num(p_s, nan=0.0, posinf=0.0, neginf=0.0)
        g_safe = np.clip(np.nan_to_num(g_s, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        sp = BrutalPanel(
            model_id=f"{panel.model_id}_{scenario}",
            market=panel.market,
            ev_pred=p_safe,
            ev_y=panel.ev_y,
            ev_bounds=panel.ev_bounds,
            ev_day=panel.ev_day,
            ev_vol=panel.ev_vol,
            ev_adv=panel.ev_adv,
            ev_exp=panel.ev_exp,
            ev_aid=panel.ev_aid,
            gate_weight=g_safe,
        )
        s_ic = float(np.mean(_compute_session_ics(sp)["raw_ic"]))
        sim_s = _simulate_panel_portfolio(
            sp.ev_pred,
            sp.ev_y,
            sp.ev_bounds,
            vol_daily,
            adv_usd,
            sp.ev_aid,
            market=panel.market,
            gate_weight=sp.gate_weight,
        )
        max_gross = float(np.max(sim_s["gross_exposure"])) if len(sim_s["gross_exposure"]) else 0.0
        max_abs_p = float(np.max(np.abs(p_safe))) if len(p_safe) else 0.0
        base_scale = max(float(np.std(base_pred)), 1e-4)
        bounded = max_gross <= 1.05 and max_abs_p <= 50.0 * base_scale
        passed = (nan_cnt == 0) and bounded
        all_ok = all_ok and passed
        results[scenario] = {
            "passed": passed,
            "status": "PASSED" if passed else "FAILED",
            "nan_inf_count": nan_cnt,
            "stress_rank_ic": round(s_ic, 6),
            "ic_retention_vs_clean": round(s_ic / clean_ic, 4) if abs(clean_ic) > 1e-6 else 0.0,
            "max_gross_exposure": round(max_gross, 4),
            "mean_gate_weight": round(float(np.mean(g_safe)), 4),
            "bounded": bounded,
        }

    # 5) Pure-noise synthetic abstention stress (MUST abstain/attenuate, NEVER hallucinate alpha!)
    y_noise = rng.normal(0.0, 0.015, size=n_total)
    x_noise = rng.normal(0.0, 1.0, size=n_total)
    p_n, g_n = fn("pure_noise_abstention", x_noise, np.ones(n_total, dtype=np.float64))
    p_n = np.asarray(p_n, dtype=np.float64)
    g_n = np.asarray(g_n, dtype=np.float64)
    nan_n = int(np.sum(~np.isfinite(p_n)) + np.sum(~np.isfinite(g_n)))
    p_n_safe = np.nan_to_num(p_n, nan=0.0, posinf=0.0, neginf=0.0)
    g_n_safe = np.clip(np.nan_to_num(g_n, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    np_panel = BrutalPanel(
        model_id=f"{panel.model_id}_pure_noise",
        market=panel.market,
        ev_pred=p_n_safe,
        ev_y=y_noise,
        ev_bounds=panel.ev_bounds,
        ev_day=panel.ev_day,
        ev_vol=panel.ev_vol,
        ev_adv=panel.ev_adv,
        ev_aid=panel.ev_aid,
        gate_weight=g_n_safe,
    )
    noise_ic_series = _compute_session_ics(np_panel)["raw_ic"]
    noise_hac = _hac_one_sample_tstat(noise_ic_series)
    mean_noise_gate = float(np.mean(g_n_safe))
    sim_noise = _simulate_panel_portfolio(
        np_panel.ev_pred,
        np_panel.ev_y,
        np_panel.ev_bounds,
        vol_daily,
        adv_usd,
        np_panel.ev_aid,
        market=panel.market,
        gate_weight=np_panel.gate_weight,
    )
    mean_noise_gross = float(np.mean(sim_noise["gross_exposure"]))
    abstained = mean_noise_gate <= 0.35 or mean_noise_gross <= 0.35
    no_hallucination = (
        abs(float(noise_hac["t_stat"])) < 2.5 and abs(float(noise_hac["mean"])) < 0.025
    )
    noise_passed = (nan_n == 0) and abstained and no_hallucination
    all_ok = all_ok and noise_passed
    results["pure_noise_abstention"] = {
        "passed": noise_passed,
        "status": "PASSED" if noise_passed else "FAILED",
        "nan_inf_count": nan_n,
        "mean_noise_gate_weight": round(mean_noise_gate, 4),
        "mean_noise_gross_exposure": round(mean_noise_gross, 4),
        "noise_rank_ic": round(float(noise_hac["mean"]), 6),
        "noise_hac_tstat": round(float(noise_hac["t_stat"]), 4),
        "abstained_or_attenuated": abstained,
        "no_hallucinated_alpha": no_hallucination,
    }

    return {
        "all_passed": all_ok,
        "verified": True,
        "status": "PASSED" if all_ok else "FAILED",
        "scenarios": results,
    }


# ---------------------------------------------------------------------------
# 4. Full 20-Gate Brutal Zero-Cheating Cohort Evaluator
# ---------------------------------------------------------------------------


def evaluate_brutal_benchmark_cohort(
    candidate_panels: Mapping[str, BrutalPanel],
    *,
    market: str,
    cumulative_n_trials: int = 12,
    thresholds: BrutalBenchmarkThresholds | None = None,
    n_boot_spa: int = 500,
    cpcv_groups: int = 6,
    n_perm_placebo: int = 10,
    seed: int = 42,
    causal_predict_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    online_predict_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    stress_predict_fn: Callable[[str, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    | None = None,
) -> dict[str, Any]:
    """Run the complete 20-gate Wave-7E Brutal Zero-Cheating Benchmark across a market cohort."""
    if market not in VALID_MARKETS:
        raise MarketSeparationViolationError(f"FM-8 violation: invalid market {market!r}")
    if not candidate_panels:
        raise ValueError("candidate_panels must contain at least one model")

    thr = thresholds if thresholds is not None else BrutalBenchmarkThresholds()

    # Validate strict <2024 seal & FM-8 market isolation on EVERY candidate panel up front
    first_panel: BrutalPanel | None = None
    for cid, panel in candidate_panels.items():
        if panel.market != market:
            raise MarketSeparationViolationError(
                f"FM-8 violation: model {cid!r} has market={panel.market!r} != {market!r}"
            )
        validate_seal_and_market(panel.ev_day, market)
        if first_panel is None:
            first_panel = panel
    assert first_panel is not None

    # Build strictly causal matched baselines on the exact same universe
    matched_baselines = build_matched_baselines(first_panel)
    all_baseline_sims: dict[str, dict[str, np.ndarray]] = {}
    all_baseline_summary: dict[str, dict[str, Any]] = {}
    for b_id, b_panel in matched_baselines.items():
        n_tot = len(b_panel.ev_pred)
        b_vol = _normalize_vol_daily(b_panel.ev_vol, n_tot)
        b_adv = _normalize_adv_usd(b_panel.ev_adv, n_tot)
        b_sim = _simulate_panel_portfolio(
            b_panel.ev_pred,
            b_panel.ev_y,
            b_panel.ev_bounds,
            b_vol,
            b_adv,
            b_panel.ev_aid,
            market=market,
        )
        b_ics = _compute_session_ics(b_panel)
        all_baseline_sims[b_id] = b_sim
        all_baseline_summary[b_id] = {
            "mean_rank_ic": round(float(np.mean(b_ics["raw_ic"])), 6),
            "sr_1x": round(float(compute_annualized_sharpe(b_sim["net1"])), 4),
            "sr_2x": round(float(compute_annualized_sharpe(b_sim["net2"])), 4),
            "sr_3x": round(float(compute_annualized_sharpe(b_sim["net3"])), 4),
            "max_dd_2x": round(float(compute_max_drawdown(b_sim["net2"])), 6),
            "mean_gross_exposure": round(float(np.mean(b_sim["gross_exposure"])), 4),
        }

    # Primary benchmark for Hansen SPA: best of matched baselines (hardest bar!)
    best_base_id = max(
        all_baseline_summary.keys(), key=lambda k: all_baseline_summary[k]["sr_2x"]
    )
    bench_net2 = all_baseline_sims[best_base_id]["net2"]

    # Pass 1: Evaluate raw portfolio sims, ICs, HAC p-values, and AUM capacity per candidate
    cand_ids = sorted(candidate_panels.keys())
    sims_by_id: dict[str, dict[str, np.ndarray]] = {}
    ics_by_id: dict[str, dict[str, np.ndarray]] = {}
    hac_by_id: dict[str, dict[str, float]] = {}
    aum_by_id: dict[str, dict[str, dict[str, float]]] = {}
    nan_by_id: dict[str, int] = {}

    for cid in cand_ids:
        panel = candidate_panels[cid]
        n_tot = len(panel.ev_pred)
        nan_cnt = int(np.sum(~np.isfinite(panel.ev_pred)) + np.sum(~np.isfinite(panel.ev_y)))
        if panel.gate_weight is not None:
            nan_cnt += int(np.sum(~np.isfinite(panel.gate_weight)))
        if panel.noise_prob is not None:
            nan_cnt += int(np.sum(~np.isfinite(panel.noise_prob)))
        if panel.trap_prob is not None:
            nan_cnt += int(np.sum(~np.isfinite(panel.trap_prob)))
        if panel.epistemic_std is not None:
            nan_cnt += int(np.sum(~np.isfinite(panel.epistemic_std)))
        nan_by_id[cid] = nan_cnt

        vol_d = _normalize_vol_daily(panel.ev_vol, n_tot)
        adv_u = _normalize_adv_usd(panel.ev_adv, n_tot)
        sim = _simulate_panel_portfolio(
            panel.ev_pred,
            panel.ev_y,
            panel.ev_bounds,
            vol_d,
            adv_u,
            panel.ev_aid,
            market=market,
            gate_weight=panel.gate_weight,
            aum_musd=50.0,
        )
        sims_by_id[cid] = sim
        ics_by_id[cid] = _compute_session_ics(panel)
        hac_by_id[cid] = _hac_one_sample_tstat(sim["net2"])

        aum_curve: dict[str, dict[str, float]] = {}
        for aum_m in AUM_CAPACITY_LEVELS_MUSD:
            sim_aum = _simulate_panel_portfolio(
                panel.ev_pred,
                panel.ev_y,
                panel.ev_bounds,
                vol_d,
                adv_u,
                panel.ev_aid,
                market=market,
                gate_weight=panel.gate_weight,
                aum_musd=aum_m,
            )
            aum_curve[f"${int(aum_m)}M"] = {
                "sr_1x": round(float(compute_annualized_sharpe(sim_aum["net1"])), 4),
                "sr_2x": round(float(compute_annualized_sharpe(sim_aum["net2"])), 4),
                "max_dd_2x": round(float(compute_max_drawdown(sim_aum["net2"])), 6),
                "mean_gross_exposure": round(float(np.mean(sim_aum["gross_exposure"])), 4),
            }
        aum_by_id[cid] = aum_curve

    # Cohort-wide multiple testing adjustments: Holm-Bonferroni FWER & BH-FDR
    raw_p_list = [float(hac_by_id[cid]["p_one_sided"]) for cid in cand_ids]
    holm_list = holm_bonferroni_adjust(raw_p_list)
    bh_list = benjamini_hochberg_fdr(raw_p_list)
    holm_map = dict(zip(cand_ids, holm_list, strict=True))
    bh_map = dict(zip(cand_ids, bh_list, strict=True))

    # Cohort-wide Hansen SPA vs hardest matched baseline & Purged CSCV PBO
    min_t = min([len(bench_net2), *(len(sims_by_id[c]["net2"]) for c in cand_ids)])
    cand_mat = np.column_stack([sims_by_id[c]["net2"][:min_t] for c in cand_ids])
    base_mat = np.column_stack(
        [all_baseline_sims[b]["net2"][:min_t] for b in sorted(all_baseline_sims)]
    )
    pbo_mat = np.column_stack([cand_mat, base_mat])

    if min_t >= 10:
        spa_cohort = hansen_spa_and_reality_check(
            bench_net2[:min_t],
            cand_mat,
            higher_is_better=True,
            n_boot=n_boot_spa,
            seed=seed,
            candidate_names=cand_ids,
        )
    else:
        spa_cohort = {"p_spa_consistent": 1.0, "p_spa_lower": 1.0, "p_spa_upper_white_rc": 1.0}

    eff_groups = min(cpcv_groups, max(4, min_t // 10))
    if min_t >= eff_groups * 4 and pbo_mat.shape[1] >= 2:
        pbo_cohort = compute_purged_cpcv_pbo(
            pbo_mat,
            n_groups=eff_groups,
            label_horizon=1,
            embargo_sessions=1,
        )
    else:
        pbo_cohort = {"pbo": 1.0, "n_splits": 0}

    trial_sharpes = [float(compute_annualized_sharpe(sims_by_id[c]["net2"])) for c in cand_ids]
    eff_n_trials = max(int(cumulative_n_trials), len(cand_ids))

    # Pass 2: Build complete 20-gate scorecard per model
    models_report: dict[str, Any] = {}
    for cid in cand_ids:
        panel = candidate_panels[cid]
        sim = sims_by_id[cid]
        ics = ics_by_id[cid]
        hac = hac_by_id[cid]
        aum_curve = aum_by_id[cid]

        max_day = int(np.max(panel.ev_day)) if len(panel.ev_day) else 0
        sr1 = float(compute_annualized_sharpe(sim["net1"]))
        sr2 = float(compute_annualized_sharpe(sim["net2"]))
        sr3 = float(compute_annualized_sharpe(sim["net3"]))
        sr3_ratio = (sr3 / sr1) if sr1 > 1e-6 else 0.0
        mdd2 = float(compute_max_drawdown(sim["net2"]))

        mean_raw_ic = float(np.mean(ics["raw_ic"]))
        mean_liq3_ic = float(np.mean(ics["liq3_ic"]))
        mean_size_ic = float(np.mean(ics["size_neut_ic"]))
        mean_pure_ic = float(np.mean(ics["factor_neut_ic"]))

        # Anti-cash-hiding gross floor metrics
        gross_arr = sim["gross_exposure"]
        mean_gross = float(np.mean(gross_arr)) if len(gross_arr) else 0.0
        win = min(10, max(1, len(gross_arr)))
        if len(gross_arr) >= win:
            rolling_gross = np.convolve(gross_arr, np.ones(win) / win, mode="valid")
            min_rolling_gross = float(np.min(rolling_gross))
        else:
            min_rolling_gross = mean_gross
        active_frac = (
            float(np.mean(gross_arr >= (0.5 * thr.gross_floor))) if len(gross_arr) else 0.0
        )

        # Individual Hansen SPA vs best matched baseline
        if min_t >= 10:
            spa_single = hansen_spa_and_reality_check(
                bench_net2[:min_t],
                sim["net2"][:min_t, None],
                higher_is_better=True,
                n_boot=n_boot_spa,
                seed=seed,
                candidate_names=[cid],
            )
            spa_p = float(spa_single.get("p_spa_consistent", 1.0))
        else:
            spa_p = 1.0

        # Deflated Sharpe Ratio using exact cumulative trials (null-variance H0 DSR + empirical)
        dsr_rep = compute_cumulative_ledger_dsr(
            sim["net2"],
            n_trials=eff_n_trials,
            trial_sharpes_annual=trial_sharpes if len(trial_sharpes) >= 2 else None,
        )
        dsr_val = float(dsr_rep["dsr_null"])
        dsr_emp_val = float(dsr_rep["dsr_empirical"])

        # Gate G08 strictly on cohort-wide Purged CSCV PBO (all candidates + baselines) so
        # multi-model selection overfitting CANNOT hide behind single-candidate PBO!
        pbo_cohort_val = float(pbo_cohort.get("pbo", 1.0))
        if min_t >= eff_groups * 4:
            cand_pbo_mat = np.column_stack([sim["net2"][:min_t], base_mat])
            pbo_single = compute_purged_cpcv_pbo(
                cand_pbo_mat,
                n_groups=eff_groups,
                label_horizon=1,
                embargo_sessions=1,
            )
            pbo_single_val = float(pbo_single.get("pbo", 1.0))
        else:
            pbo_single_val = pbo_cohort_val
        pbo_val = pbo_cohort_val
        crisis = evaluate_crisis_slices(panel, sim, ics)
        placebos = run_placebo_audits(panel, n_perm=n_perm_placebo, seed=seed)
        causality = run_causality_and_online_batch_probe(
            panel=panel,
            causal_predict_fn=causal_predict_fn,
            online_predict_fn=online_predict_fn,
            seed=seed,
        )
        stress = run_adversarial_stress_battery(
            panel, stress_predict_fn=stress_predict_fn, seed=seed
        )

        sr_10m = float(aum_curve["$10M"]["sr_2x"])
        sr_100m = float(aum_curve["$100M"]["sr_2x"])
        sr_500m = float(aum_curve["$500M"]["sr_2x"])

        def _gate(
            passed: bool,
            value: Any,
            threshold: Any,
            note: str,
            *,
            status: str | None = None,
        ) -> dict[str, Any]:
            rec: dict[str, Any] = {
                "passed": bool(passed),
                "value": value,
                "threshold": threshold,
                "note": note,
            }
            if status is not None:
                rec["status"] = status
            return rec

        g20_verified = bool(causality.get("verified", False))
        g20_passed = (
            g20_verified
            and causality["causality_max_abs_diff"] is not None
            and causality["online_batch_max_abs_diff"] is not None
            and float(causality["causality_max_abs_diff"]) <= thr.max_causality_abs_diff
            and float(causality["online_batch_max_abs_diff"]) <= thr.max_online_batch_abs_diff
        )
        g20_status = (
            "PASSED"
            if g20_passed
            else ("UNVERIFIED_MISSING_MODEL_CALLABLE" if not g20_verified else "FAILED")
        )

        gates: dict[str, dict[str, Any]] = {
            "G01_pre2024_holdout_seal": _gate(
                max_day < SEALED_HOLDOUT_EPOCH_DAY,
                max_day,
                f"< {SEALED_HOLDOUT_EPOCH_DAY}",
                "Immutable <2024-01-01 holdout seal",
            ),
            "G02_zero_nan_inf": _gate(
                nan_by_id[cid] == 0,
                nan_by_id[cid],
                "== 0",
                "Zero NaN/Inf across predictions, targets, gates, noise_prob & trap_prob",
            ),
            "G03_newey_west_hac_tstat": _gate(
                float(hac["t_stat"]) >= thr.min_hac_tstat,
                round(float(hac["t_stat"]), 4),
                f">= {thr.min_hac_tstat}",
                "Newey-West Bartlett HAC t-stat on net-2x returns",
            ),
            "G04_holm_bonferroni_fwer": _gate(
                float(holm_map[cid]) <= thr.max_holm_p,
                round(float(holm_map[cid]), 6),
                f"<= {thr.max_holm_p}",
                "Holm-Bonferroni FWER-adjusted p-value",
            ),
            "G05_bh_fdr_qvalue": _gate(
                float(bh_map[cid]) <= thr.max_bh_fdr_q,
                round(float(bh_map[cid]), 6),
                f"<= {thr.max_bh_fdr_q}",
                "Benjamini-Hochberg FDR q-value",
            ),
            "G06_hansen_spa_superiority": _gate(
                spa_p <= thr.max_hansen_spa_p,
                round(spa_p, 6),
                f"<= {thr.max_hansen_spa_p}",
                f"Hansen SPA consistent p vs {best_base_id}",
            ),
            "G07_deflated_sharpe_ratio": _gate(
                dsr_val >= thr.min_dsr,
                round(dsr_val, 4),
                f">= {thr.min_dsr}",
                f"Exact cumulative-ledger DSR (n_trials={eff_n_trials})",
            ),
            "G08_purged_cscv_pbo": _gate(
                pbo_val <= thr.max_pbo,
                round(pbo_val, 4),
                f"<= {thr.max_pbo}",
                "Purged & embargoed cohort CSCV PBO (all candidates + matched baselines)",
            ),
            "G09_friction_1x_sharpe": _gate(
                sr1 >= thr.min_sr_1x,
                round(sr1, 4),
                f">= {thr.min_sr_1x}",
                f"Net 1x Sharpe (FM-8 {market})",
            ),
            "G10_friction_2x_sharpe": _gate(
                sr2 >= thr.min_sr_2x,
                round(sr2, 4),
                f">= {thr.min_sr_2x}",
                f"Net 2x Sharpe (FM-8 {market})",
            ),
            "G11_friction_3x_survival": _gate(
                sr3 >= thr.min_sr_3x and sr3_ratio >= thr.min_sr3x_over_sr1x,
                {"sr_3x": round(sr3, 4), "sr3_over_sr1": round(sr3_ratio, 4)},
                {"min_sr_3x": thr.min_sr_3x, "min_ratio": thr.min_sr3x_over_sr1x},
                "Net 3x friction survival",
            ),
            "G12_max_drawdown_2x": _gate(
                mdd2 <= thr.max_dd_2x,
                round(mdd2, 6),
                f"<= {thr.max_dd_2x}",
                "Max drawdown under 2x friction",
            ),
            "G13_liquid_third_alpha": _gate(
                mean_liq3_ic >= thr.min_liq3_rank_ic,
                round(mean_liq3_ic, 6),
                f">= {thr.min_liq3_rank_ic}",
                "Top-1/3 most liquid ADV Rank-IC (anti-microcap illusion)",
            ),
            "G14_size_neutralized_alpha": _gate(
                mean_size_ic >= thr.min_size_neut_rank_ic,
                round(mean_size_ic, 6),
                f">= {thr.min_size_neut_rank_ic}",
                "Size (log ADV) neutralized Rank-IC",
            ),
            "G15_factor_neutralized_pure_alpha": _gate(
                mean_pure_ic >= thr.min_factor_neut_rank_ic,
                round(mean_pure_ic, 6),
                f">= {thr.min_factor_neut_rank_ic}",
                "Full factor-neutralized pure alpha Rank-IC",
            ),
            "G16_aum_capacity_curve": _gate(
                sr_10m >= thr.min_aum_10m_sr2x
                and sr_100m >= thr.min_aum_100m_sr2x
                and sr_500m >= thr.min_aum_500m_sr2x,
                {"$10M": round(sr_10m, 4), "$100M": round(sr_100m, 4), "$500M": round(sr_500m, 4)},
                {
                    "$10M": thr.min_aum_10m_sr2x,
                    "$100M": thr.min_aum_100m_sr2x,
                    "$500M": thr.min_aum_500m_sr2x,
                },
                "Institutional AUM capacity curve ($10M/$100M/$500M)",
            ),
            "G17_hard_gross_floor_anti_cash_hiding": _gate(
                mean_gross >= thr.gross_floor
                and min_rolling_gross >= thr.min_rolling_gross_floor
                and active_frac >= thr.min_active_session_frac,
                {
                    "mean_gross": round(mean_gross, 4),
                    "min_rolling_gross": round(min_rolling_gross, 4),
                    "active_session_frac": round(active_frac, 4),
                },
                {
                    "gross_floor": thr.gross_floor,
                    "min_rolling_gross_floor": thr.min_rolling_gross_floor,
                    "min_active_session_frac": thr.min_active_session_frac,
                },
                "HARD anti-cash-hiding gross exposure floor",
            ),
            "G18_permuted_label_placebo_fails": _gate(
                abs(placebos["permuted_label_mean_ic"]) <= thr.max_placebo_abs_ic
                and placebos["permuted_label_mean_sr2x"] <= thr.max_placebo_sr2x
                and (mean_raw_ic - placebos["permuted_label_mean_ic"])
                >= thr.min_real_minus_placebo_ic,
                {
                    "placebo_ic": placebos["permuted_label_mean_ic"],
                    "placebo_sr2x": placebos["permuted_label_mean_sr2x"],
                    "real_minus_placebo_ic": round(
                        mean_raw_ic - placebos["permuted_label_mean_ic"], 6
                    ),
                },
                {
                    "max_abs_ic": thr.max_placebo_abs_ic,
                    "max_sr2x": thr.max_placebo_sr2x,
                    "min_margin_ic": thr.min_real_minus_placebo_ic,
                },
                "Permuted-label placebo MUST collapse near 0",
            ),
            "G19_permuted_asset_placebo_fails": _gate(
                abs(placebos["permuted_asset_mean_ic"]) <= thr.max_placebo_abs_ic
                and placebos["permuted_asset_mean_sr2x"] <= thr.max_placebo_sr2x
                and (mean_raw_ic - placebos["permuted_asset_mean_ic"])
                >= thr.min_real_minus_placebo_ic,
                {
                    "placebo_ic": placebos["permuted_asset_mean_ic"],
                    "placebo_sr2x": placebos["permuted_asset_mean_sr2x"],
                    "real_minus_placebo_ic": round(
                        mean_raw_ic - placebos["permuted_asset_mean_ic"], 6
                    ),
                },
                {
                    "max_abs_ic": thr.max_placebo_abs_ic,
                    "max_sr2x": thr.max_placebo_sr2x,
                    "min_margin_ic": thr.min_real_minus_placebo_ic,
                },
                "Permuted-asset placebo MUST collapse near 0",
            ),
            "G20_causality_and_online_batch_bit_exact": _gate(
                g20_passed,
                {
                    "causality_max_abs_diff": causality["causality_max_abs_diff"],
                    "online_batch_max_abs_diff": causality["online_batch_max_abs_diff"],
                    "mode": causality["mode"],
                },
                {
                    "max_causality": thr.max_causality_abs_diff,
                    "max_online_batch": thr.max_online_batch_abs_diff,
                },
                "Bit-for-bit forward causality & online==batch parity (model callable required)",
                status=g20_status,
            ),
        }

        passed_count = sum(1 for g in gates.values() if g["passed"])
        total_gates = len(gates)
        failed_gates = [k for k, g in gates.items() if not g["passed"]]
        unverified_checks: list[str] = []
        if not g20_verified:
            unverified_checks.append("G20_causality_and_online_batch_bit_exact")
        if not bool(stress.get("verified", False)):
            unverified_checks.append("adversarial_stress")
        all_passed_flag = (passed_count == total_gates) and bool(stress["all_passed"])
        scorecard_status = (
            "PASSED"
            if all_passed_flag
            else ("UNVERIFIED_MISSING_MODEL_CALLABLE" if unverified_checks else "FAILED")
        )
        wave7_tel = compute_wave7_telemetry_metrics(panel)
        models_report[cid] = {
            "model_id": cid,
            "market": market,
            "n_sessions": panel.n_sessions,
            "max_epoch_day": max_day,
            "metrics": {
                "mean_rank_ic": round(mean_raw_ic, 6),
                "mean_liq3_rank_ic": round(mean_liq3_ic, 6),
                "mean_size_neut_rank_ic": round(mean_size_ic, 6),
                "mean_factor_neut_rank_ic": round(mean_pure_ic, 6),
                "sr_1x": round(sr1, 4),
                "sr_2x": round(sr2, 4),
                "sr_3x": round(sr3, 4),
                "max_dd_2x": round(mdd2, 6),
                "mean_gross_exposure": round(mean_gross, 4),
                "mean_turnover": round(float(np.mean(sim["turnover"])), 4),
                "hac_tstat": round(float(hac["t_stat"]), 4),
                "holm_p": round(float(holm_map[cid]), 6),
                "bh_fdr_q": round(float(bh_map[cid]), 6),
                "hansen_spa_p": round(spa_p, 6),
                "dsr": round(dsr_val, 4),
                "dsr_empirical": round(dsr_emp_val, 4),
                "pbo": round(pbo_val, 4),
                "pbo_cohort": round(pbo_cohort_val, 4),
                "pbo_single": round(pbo_single_val, 4),
                "noise_zone_rejection_acc": wave7_tel["noise_zone_rejection_acc"],
                "trap_precision": wave7_tel["trap_precision"],
                "interloop_mean_depth": wave7_tel["interloop_mean_depth"],
                "interloop_lcka": wave7_tel["interloop_lcka"],
            },
            "wave7_telemetry": wave7_tel,
            "aum_capacity_curve": aum_curve,
            "crisis_slices": crisis,
            "placebos": placebos,
            "causality_online_batch": causality,
            "adversarial_stress": stress,
            "scorecard": {
                "passed": passed_count,
                "total": total_gates,
                "all_passed": all_passed_flag,
                "gates_all_passed": passed_count == total_gates,
                "stress_all_passed": bool(stress["all_passed"]),
                "stress_status": str(stress.get("status", "FAILED")),
                "status": scorecard_status,
                "unverified_checks": unverified_checks,
                "failed_gates": failed_gates,
            },
            "gates": gates,
        }

    return _json_clean(
        {
            "schema_version": "1.1.0",
            "benchmark": "wave7e_rtx_pro_6000_brutal_zero_cheating",
            "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "market": market,
            "pre_2024_epoch_day_limit": SEALED_HOLDOUT_EPOCH_DAY,
            "fm8_cn_stamp_duty_bps": 10.0 if market == "CN" else 0.0,
            "cumulative_n_trials": eff_n_trials,
            "thresholds": asdict(thr),
            "best_matched_baseline": best_base_id,
            "matched_baselines": all_baseline_summary,
            "cohort_spa": {
                "p_spa_consistent": spa_cohort.get("p_spa_consistent"),
                "p_spa_lower": spa_cohort.get("p_spa_lower"),
                "p_spa_upper_white_rc": spa_cohort.get("p_spa_upper_white_rc"),
            },
            "cohort_pbo": pbo_cohort,
            "models": models_report,
        }
    )


# ---------------------------------------------------------------------------
# 5. Disk `.npz` Loader, Markdown Renderer & Synthetic Smoke Generator
# ---------------------------------------------------------------------------


def _extract_opt_float(z: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for k in keys:
        if k in z:
            arr = np.asarray(z[k], dtype=np.float64).reshape(-1)
            finite = arr[np.isfinite(arr)]
            if len(finite) > 0:
                return float(np.mean(finite))
    return None


def _extract_opt_array(
    z: Mapping[str, Any], keys: Sequence[str], *, dtype: Any = np.float64
) -> np.ndarray | None:
    for k in keys:
        if k in z:
            return np.asarray(z[k], dtype=dtype)
    return None


def load_brutal_panel_from_npz(
    npz_path: Path,
    *,
    model_id: str,
    market: str,
    telemetry_override: Mapping[str, Any] | None = None,
) -> BrutalPanel:
    """Load canonical Stage-6 `.npz` (classic 20-key or Wave-7A/7F enriched) into BrutalPanel."""
    z = np.load(npz_path, allow_pickle=False)
    if "ev_day" in z:
        ev_day = np.asarray(z["ev_day"], dtype=np.int64)
    elif "session_dates" in z:
        raw_dates = np.asarray(z["session_dates"])
        if raw_dates.dtype.kind in ("U", "S", "O"):
            ev_day = np.asarray(
                [
                    _ymd_to_epoch_day(*map(int, str(d)[:10].split("-")))
                    for d in raw_dates.tolist()
                ],
                dtype=np.int64,
            )
        else:
            ev_day = raw_dates.astype(np.int64)
    else:
        raise KeyError(f"Archive {npz_path.name} missing both 'ev_day' and 'session_dates'")

    validate_seal_and_market(ev_day, market)
    if "cal_day" in z:
        validate_seal_and_market(z["cal_day"], market)

    ev_pred = np.asarray(z["ev_pred"] if "ev_pred" in z else z["alpha"], dtype=np.float64)
    ev_y = np.asarray(z["ev_y"] if "ev_y" in z else z["session_returns"], dtype=np.float64)
    if ev_pred.ndim == 2:
        ev_pred = ev_pred[:, 0]
    if ev_y.ndim == 2:
        ev_y = ev_y[:, 0]
    ev_bounds = np.asarray(z["ev_bounds"], dtype=np.int64)

    ov = dict(telemetry_override) if telemetry_override is not None else {}
    il_depth = _extract_opt_float(
        z, ("interloop_mean_depth", "ev_interloop_mean_depth", "oos_interloop_mean_depth")
    )
    if il_depth is None and ov.get("interloop_mean_depth") is not None:
        il_depth = float(ov["interloop_mean_depth"])
    il_lcka = _extract_opt_float(
        z, ("interloop_lcka", "ev_interloop_lcka", "oos_interloop_lcka")
    )
    if il_lcka is None and ov.get("interloop_lcka") is not None:
        il_lcka = float(ov["interloop_lcka"])
    nz_acc = _extract_opt_float(z, ("noise_zone_rejection_acc", "oos_noise_zone_rejection_acc"))
    if nz_acc is None and ov.get("noise_zone_rejection_acc") is not None:
        nz_acc = float(ov["noise_zone_rejection_acc"])
    trap_p_val = _extract_opt_float(z, ("trap_precision", "oos_trap_precision"))
    if trap_p_val is None and ov.get("trap_precision") is not None:
        trap_p_val = float(ov["trap_precision"])

    return BrutalPanel(
        model_id=model_id,
        market=market,
        ev_pred=ev_pred,
        ev_y=ev_y,
        ev_bounds=ev_bounds,
        ev_day=ev_day,
        ev_vol=np.asarray(z["ev_vol"], dtype=np.float64) if "ev_vol" in z else None,
        ev_adv=np.asarray(z["ev_adv"], dtype=np.float64) if "ev_adv" in z else None,
        ev_exp=np.asarray(z["ev_exp"], dtype=np.float64) if "ev_exp" in z else None,
        ev_aid=_extract_opt_array(z, ("ev_aid", "asset_ids"), dtype=np.int64),
        ev_conf=np.asarray(z["ev_conf"], dtype=np.float64) if "ev_conf" in z else None,
        gate_weight=_extract_opt_array(z, ("gate_weight", "ev_gate_weight"), dtype=np.float64),
        noise_prob=_extract_opt_array(
            z, ("noise_prob", "ev_noise_prob", "ev_p_noise"), dtype=np.float64
        ),
        trap_prob=_extract_opt_array(z, ("trap_prob", "ev_trap_prob"), dtype=np.float64),
        epistemic_std=_extract_opt_array(
            z, ("epistemic_std", "ev_epistemic_std"), dtype=np.float64
        ),
        interloop_mean_depth=il_depth,
        interloop_lcka=il_lcka,
        noise_zone_rejection_acc=nz_acc,
        trap_precision=trap_p_val,
    )


def _collect_sibling_wave7_telemetry(run_dir: Path, *, market: str) -> dict[str, dict[str, float]]:
    """Index Wave-7F/7A scalar telemetry from sibling Stage-6 `.jsonl.gz` logs by record/champ."""
    other_mkt = "CN" if market == "US" else "US"
    buckets: dict[str, dict[str, list[float]]] = {}
    for gz_p in sorted(run_dir.rglob("*.jsonl.gz")):
        rel_parts = gz_p.relative_to(run_dir).parts
        if other_mkt in rel_parts:
            continue
        if gz_p.name == "epoch_telemetry.jsonl.gz" or gz_p.name.endswith("_telemetry.jsonl.gz"):
            continue
        phase = "baselines_off" if "baselines_off" in rel_parts else "champions_on"
        try:
            with gzip.open(gz_p, "rt", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    rec = json.loads(s)
                    rec_mkt = str(rec.get("market", market)).upper()
                    if rec_mkt != market:
                        continue
                    keys: list[str] = []
                    rid = str(rec.get("record_id", "")).strip()
                    cid = str(rec.get("champion_id", "")).strip()
                    if rid:
                        keys.append(f"{phase}|rid|{rid}")
                    if cid:
                        keys.append(f"{phase}|cid|{cid}")
                    for k in keys:
                        b = buckets.setdefault(
                            k,
                            {
                                "interloop_mean_depth": [],
                                "interloop_lcka": [],
                                "noise_zone_rejection_acc": [],
                                "trap_precision": [],
                            },
                        )
                        for src_ks, dst_k in (
                            (
                                ("oos_interloop_mean_depth", "interloop_mean_depth"),
                                "interloop_mean_depth",
                            ),
                            (("oos_interloop_lcka", "interloop_lcka"), "interloop_lcka"),
                            (
                                ("oos_noise_zone_rejection_acc", "noise_zone_rejection_acc"),
                                "noise_zone_rejection_acc",
                            ),
                            (("oos_trap_precision", "trap_precision"), "trap_precision"),
                        ):
                            for sk in src_ks:
                                v = rec.get(sk)
                                if v is not None and math.isfinite(float(v)):
                                    b[dst_k].append(float(v))
                                    break
        except Exception:
            continue

    out: dict[str, dict[str, float]] = {}
    for k, b in buckets.items():
        merged: dict[str, float] = {}
        for m_k, vals in b.items():
            if vals:
                merged[m_k] = float(np.mean(vals))
        if merged:
            out[k] = merged
    return out


def render_brutal_benchmark_md(report: Mapping[str, Any]) -> str:
    def _opt_fmt(v: Any, fmt: str) -> str:
        if v is None:
            return "-"
        try:
            fv = float(v)
            return format(fv, fmt) if math.isfinite(fv) else "-"
        except (TypeError, ValueError):
            return "-"

    lines = [
        f"# Wave-7E/7F Brutal Zero-Cheating Benchmark — Market `{report['market']}`",
        "",
        f"- **Generated UTC:** `{report['generated_utc']}`",
        f"- **Pre-2024 Holdout Seal:** `epoch_day < {report['pre_2024_epoch_day_limit']}`",
        f"- **FM-8 Stamp Duty:** `{report['fm8_cn_stamp_duty_bps']} bps`",
        f"- **Cumulative Trials (DSR):** `{report['cumulative_n_trials']}`",
        f"- **Best Matched Baseline (SPA bar):** `{report['best_matched_baseline']}`",
        "",
        "## 20-Gate Anti-Cheating + Wave-7A/7F Telemetry Scorecard",
        "",
        "| Model | Gates | Stress | RankIC | Liq3IC | PureIC | SR1x | SR2x | SR3x | "
        "$100M SR2x | Gross | HAC-t | DSR | PBO | NoiseAcc | TrapPrec | LoopDepth | LoopCKA | "
        "Failed Gates |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for cid, rep in report.get("models", {}).items():
        m = rep["metrics"]
        sc = rep["scorecard"]
        sr100 = rep["aum_capacity_curve"].get("$100M", {}).get("sr_2x", 0.0)
        failed = ", ".join(sc["failed_gates"]) if sc["failed_gates"] else "NONE"
        stress_status = str(sc.get("stress_status", ""))
        if stress_status == "UNVERIFIED_MISSING_MODEL_CALLABLE":
            stress_lbl = "UNVERIFIED"
        else:
            stress_lbl = "PASS" if sc["stress_all_passed"] else "FAIL"
        lines.append(
            f"| `{cid}` | {sc['passed']}/{sc['total']} | {stress_lbl} | "
            f"{m['mean_rank_ic']:.4f} | {m['mean_liq3_rank_ic']:.4f} | "
            f"{m['mean_factor_neut_rank_ic']:.4f} | "
            f"{m['sr_1x']:.2f} | {m['sr_2x']:.2f} | {m['sr_3x']:.2f} | {sr100:.2f} | "
            f"{m['mean_gross_exposure']:.2f} | {m['hac_tstat']:.2f} | {m['dsr']:.3f} | "
            f"{m['pbo']:.3f} | {_opt_fmt(m.get('noise_zone_rejection_acc'), '.3f')} | "
            f"{_opt_fmt(m.get('trap_precision'), '.3f')} | "
            f"{_opt_fmt(m.get('interloop_mean_depth'), '.2f')} | "
            f"{_opt_fmt(m.get('interloop_lcka'), '.3f')} | {failed} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def evaluate_directory_brutal_benchmark(
    *,
    run_dir: Path,
    market: str,
    out_json: Path | None = None,
    out_md: Path | None = None,
    gross_floor: float = 0.65,
    cumulative_n_trials: int = 12,
    n_boot_spa: int = 500,
    seed: int = 42,
    causal_predict_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    online_predict_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    stress_predict_fn: Callable[[str, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    | None = None,
) -> dict[str, Any]:
    """Discover trained `.npz` archives under `run_dir` for `market` and run Wave-7E/7F audit."""
    if market not in VALID_MARKETS:
        raise MarketSeparationViolationError(f"FM-8 violation: invalid market {market!r}")

    sibling_tel = _collect_sibling_wave7_telemetry(run_dir, market=market)
    panels: dict[str, BrutalPanel] = {}
    for npz_p in sorted(run_dir.rglob("*.npz")):
        rel_parts = npz_p.relative_to(run_dir).parts
        # Respect FM-8 market isolation if both US/ and CN/ exist in single-node mode
        other_mkt = "CN" if market == "US" else "US"
        if other_mkt in rel_parts:
            continue
        phase = "baselines_off" if "baselines_off" in rel_parts else "champions_on"
        mid = f"{phase}__{npz_p.stem}"
        tel_ov: dict[str, Any] = {}
        try:
            with np.load(npz_p, allow_pickle=False) as z_meta:
                rid_s = str(z_meta["record_id"].item()) if "record_id" in z_meta else ""
                cid_s = str(z_meta["champion_id"].item()) if "champion_id" in z_meta else ""
            if rid_s and f"{phase}|rid|{rid_s}" in sibling_tel:
                tel_ov = sibling_tel[f"{phase}|rid|{rid_s}"]
            elif cid_s and f"{phase}|cid|{cid_s}" in sibling_tel:
                tel_ov = sibling_tel[f"{phase}|cid|{cid_s}"]
        except Exception:
            tel_ov = {}
        try:
            panels[mid] = load_brutal_panel_from_npz(
                npz_p, model_id=mid, market=market, telemetry_override=tel_ov
            )
        except KeyError:
            continue

    if not panels:
        report: dict[str, Any] = {
            "schema_version": "1.0.0",
            "benchmark": "wave7e_rtx_pro_6000_brutal_zero_cheating",
            "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "market": market,
            "pre_2024_epoch_day_limit": SEALED_HOLDOUT_EPOCH_DAY,
            "fm8_cn_stamp_duty_bps": 10.0 if market == "CN" else 0.0,
            "status": "no_npz_artifacts_found",
            "models": {},
        }
    else:
        thr = BrutalBenchmarkThresholds(gross_floor=float(gross_floor))
        report = evaluate_brutal_benchmark_cohort(
            panels,
            market=market,
            cumulative_n_trials=cumulative_n_trials,
            thresholds=thr,
            n_boot_spa=n_boot_spa,
            seed=seed,
            causal_predict_fn=causal_predict_fn,
            online_predict_fn=online_predict_fn,
            stress_predict_fn=stress_predict_fn,
        )
        report["status"] = "completed"

    json_dst = out_json if out_json is not None else (run_dir / f"brutal_benchmark_{market}.json")
    md_dst = out_md if out_md is not None else (run_dir / f"brutal_benchmark_{market}.md")
    _atomic_write_text(json_dst, json.dumps(_json_clean(report), indent=2, sort_keys=True) + "\n")
    _atomic_write_text(md_dst, render_brutal_benchmark_md(report))
    report["output_json"] = str(json_dst)
    report["output_md"] = str(md_dst)
    return report


def build_synthetic_multicrisis_panel(
    *,
    model_id: str = "F5_apex_synth",
    market: str = "US",
    n_assets: int = 36,
    sessions_per_crisis: int = 12,
    signal_strength: float = 0.0045,
    gross_scale: float = 1.0,
    factor_cheat_only: bool = False,
    illiquid_only: bool = False,
    seed: int = 42,
) -> BrutalPanel:
    """Build deterministic multi-crisis synthetic panel spanning all 7 pre-2024 crises."""
    rng = np.random.default_rng(seed)
    days_list: list[int] = []
    for _, _, _, d_lo, d_hi in HISTORICAL_CRISIS_SLICES:
        step = max(1, (d_hi - d_lo) // max(1, sessions_per_crisis))
        for k in range(sessions_per_crisis):
            days_list.append(min(d_hi, d_lo + k * step))
    days = np.asarray(days_list, dtype=np.int64)
    n_sess = len(days)
    n_tot = n_sess * n_assets
    bounds = np.arange(0, n_tot + 1, n_assets, dtype=np.int64)

    ev_pred = np.zeros(n_tot, dtype=np.float64)
    ev_y = np.zeros(n_tot, dtype=np.float64)
    ev_vol = np.zeros(n_tot, dtype=np.float64)
    ev_adv = np.zeros(n_tot, dtype=np.float64)
    ev_exp = np.zeros((n_tot, 4), dtype=np.float64)
    ev_aid = np.zeros(n_tot, dtype=np.int64)
    gate_w = np.full(n_tot, float(np.clip(gross_scale, 0.0, 1.0)), dtype=np.float64)

    # Persistent asset-level ADV tiers & slowly varying pure alpha factor (low turnover!)
    base_adv = np.geomspace(2.0e6, 2.5e8, n_assets)
    base_vol = np.linspace(0.022, 0.012, n_assets)
    prev_alpha = rng.normal(0.0, 1.0, size=n_assets)

    for s_idx in range(n_sess):
        lo, hi = int(bounds[s_idx]), int(bounds[s_idx + 1])
        exp_s = rng.normal(0.0, 1.0, size=(n_assets, 4))
        # Orthogonalize pure alpha against factors & log(ADV) so pure alpha survives neutralization
        raw_alpha = 0.80 * prev_alpha + 0.60 * rng.normal(0.0, 1.0, size=n_assets)
        prev_alpha = raw_alpha.copy()
        design = np.column_stack([np.log(base_adv), base_vol, exp_s])
        pure_alpha = _neutralize_session(raw_alpha, design)
        pure_alpha = pure_alpha / max(float(np.std(pure_alpha)), 1e-8)

        if factor_cheat_only:
            # Disguised factor beta only (0 pure alpha after neutralization!)
            pred_s = exp_s[:, 0]
            y_s = signal_strength * exp_s[:, 0] + rng.normal(0.0, 0.014, size=n_assets)
        elif illiquid_only:
            # Signal ONLY on illiquid bottom third; pure noise on liquid top 2/3!
            q33 = float(np.quantile(base_adv, 1.0 / 3.0))
            illiq = base_adv <= q33
            pred_s = np.where(illiq, pure_alpha, rng.normal(0.0, 1.0, size=n_assets))
            y_s = np.where(illiq, signal_strength * pure_alpha, 0.0) + rng.normal(
                0.0, 0.014, size=n_assets
            )
        else:
            pred_s = pure_alpha
            y_s = (
                signal_strength * pure_alpha
                + 0.0010 * exp_s[:, 0]
                + rng.normal(0.0, 0.014, size=n_assets)
            )

        ev_pred[lo:hi] = pred_s
        ev_y[lo:hi] = y_s
        ev_vol[lo:hi] = base_vol
        ev_adv[lo:hi] = base_adv
        ev_exp[lo:hi] = exp_s
        ev_aid[lo:hi] = np.arange(n_assets, dtype=np.int64)

    return BrutalPanel(
        model_id=model_id,
        market=market,
        ev_pred=ev_pred,
        ev_y=ev_y,
        ev_bounds=bounds,
        ev_day=days,
        ev_vol=ev_vol,
        ev_adv=ev_adv,
        ev_exp=ev_exp,
        ev_aid=ev_aid,
        gate_weight=gate_w,
    )


def build_synthetic_smoke_callables(
    *,
    seed: int = 42,
) -> tuple[
    Callable[[np.ndarray], np.ndarray],
    Callable[[str, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
]:
    """Build deterministic causal & stress-resilient synthetic callables ONLY for smoke/unit tests.

    NEVER used as a fallback inside `run_adversarial_stress_battery` or
    `run_causality_and_online_batch_probe` (those strictly fail closed when callables are `None`).
    """

    def _smoke_causal_predict(x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        # Strictly causal per-session EWMA over feature channels (0 future lookahead,
        # exact prefix-by-prefix online==batch parity!)
        t_len, n_ass = int(x_arr.shape[0]), int(x_arr.shape[1])
        out = np.empty((t_len, n_ass), dtype=np.float64)
        ema = np.zeros(n_ass, dtype=np.float64)
        for t_i in range(t_len):
            step_sig = 0.65 * x_arr[t_i, :, 0] - 0.35 * np.mean(x_arr[t_i], axis=-1)
            ema = step_sig if t_i == 0 else (0.70 * ema + 0.30 * step_sig)
            out[t_i] = ema
        return out

    def _smoke_stress_predict(
        scenario: str, p_in: np.ndarray, g_in: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(int(seed) + sum(ord(c) for c in scenario))
        p_arr = np.asarray(p_in, dtype=np.float64)
        g_arr = np.clip(
            np.nan_to_num(np.asarray(g_in, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
        p_sd = max(float(np.std(p_arr)), 1e-6)
        if scenario == "modality_dropout_50pct":
            keep = rng.random(len(p_arr)) >= 0.50
            p_out = np.where(keep, p_arr, 0.70 * p_arr + rng.normal(0.0, 0.15 * p_sd, len(p_arr)))
            g_out = np.where(keep, g_arr, g_arr * 0.85)
            return p_out, g_out
        if scenario == "modality_dropout_100pct":
            p_out = 0.60 * p_arr + rng.normal(0.0, 0.25 * p_sd, len(p_arr))
            g_out = g_arr * 0.75
            return p_out, g_out
        if scenario == "cauchy_8sigma_shocks":
            shock_mask = rng.random(len(p_arr)) < 0.02
            shocks = rng.standard_cauchy(len(p_arr)) * (8.0 * p_sd)
            raw_shocked = np.where(shock_mask, p_arr + shocks, p_arr)
            clip_lim = 4.0 * p_sd
            p_out = np.clip(raw_shocked, -clip_lim, clip_lim)
            g_out = np.where(shock_mask, g_arr * 0.10, g_arr)
            return p_out, g_out
        if scenario == "stale_quote_bursts":
            stale_mask = rng.random(len(p_arr)) < 0.15
            p_out = np.where(stale_mask, 0.0, p_arr)
            g_out = np.where(stale_mask, 0.0, g_arr)
            return p_out, g_out
        if scenario == "pure_noise_abstention":
            p_out = rng.normal(0.0, 1e-4, size=len(p_arr))
            g_out = np.full(len(p_arr), 0.05, dtype=np.float64)
            return p_out, g_out
        raise ValueError(f"Unknown stress scenario {scenario!r}")

    return _smoke_causal_predict, _smoke_stress_predict


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Wave-7E Brutal Zero-Cheating Benchmark Suite (<2024, FM-8 strict)"
    )
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--market", choices=VALID_MARKETS, default="US")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--gross-floor", type=float, default=0.65)
    ap.add_argument("--cumulative-trials", type=int, default=12)
    ap.add_argument("--n-boot-spa", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-synthetic", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke_synthetic:
        with tempfile.TemporaryDirectory(prefix="wave7e_brutal_smoke_") as tmp_s:
            tmp = Path(tmp_s)
            p_good = build_synthetic_multicrisis_panel(
                model_id="F5_apex_good", market=args.market, seed=args.seed
            )
            p_cash = build_synthetic_multicrisis_panel(
                model_id="cash_hider_cheat",
                market=args.market,
                gross_scale=0.15,
                seed=args.seed + 1,
            )
            smoke_causal_fn, smoke_stress_fn = build_synthetic_smoke_callables(seed=args.seed)
            rep = evaluate_brutal_benchmark_cohort(
                {"F5_apex_good": p_good, "cash_hider_cheat": p_cash},
                market=args.market,
                cumulative_n_trials=args.cumulative_trials,
                thresholds=BrutalBenchmarkThresholds(gross_floor=float(args.gross_floor)),
                n_boot_spa=200,
                seed=args.seed,
                causal_predict_fn=smoke_causal_fn,
                stress_predict_fn=smoke_stress_fn,
            )
            out_j = args.out_json or (tmp / f"brutal_benchmark_{args.market}.json")
            out_m = args.out_md or (tmp / f"brutal_benchmark_{args.market}.md")
            _atomic_write_text(out_j, json.dumps(rep, indent=2, sort_keys=True) + "\n")
            _atomic_write_text(out_m, render_brutal_benchmark_md(rep))
            print(
                json.dumps(
                    {
                        "smoke_passed": (
                            rep["models"]["F5_apex_good"]["scorecard"]["all_passed"]
                            and not rep["models"]["cash_hider_cheat"]["scorecard"]["all_passed"]
                        ),
                        "good_scorecard": rep["models"]["F5_apex_good"]["scorecard"],
                        "cash_hider_scorecard": rep["models"]["cash_hider_cheat"]["scorecard"],
                    },
                    indent=2,
                )
            )
            return 0

    if args.run_dir is None:
        raise SystemExit("--run-dir is required unless --smoke-synthetic is passed")
    rep = evaluate_directory_brutal_benchmark(
        run_dir=args.run_dir,
        market=args.market,
        out_json=args.out_json,
        out_md=args.out_md,
        gross_floor=float(args.gross_floor),
        cumulative_n_trials=int(args.cumulative_trials),
        n_boot_spa=int(args.n_boot_spa),
        seed=int(args.seed),
    )
    print(json.dumps({"status": rep["status"], "output_json": rep["output_json"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
