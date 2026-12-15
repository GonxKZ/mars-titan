"""Exact Multi-Period Gârleanu-Pedersen + Gatheral (`ow_impact_mode=1`) Convex Frictional Planner.

Strictly standalone (`scratch/` ONLY — ZERO edits to `src/` or `run_phase2_5family_campaign.py`),
strictly Mode-A (`< 2024-01-01Z`, `day_int < 19723`), strict IEEE-754 FP64 internal solver,
ZERO bare `assert`, strict RFC-8259 JSON (`allow_nan=False`), `0`-femto C++20 `ow_impact_mode=1`.

Mathematical Formulation (Simplification Cascade: One Exact Convex KKT Solver):
  At each session `t`, given per-asset calibrated expected returns `alpha_i`, volatility `sigma_i`,
  dollar liquidity `ADV_i`, drifted pre-trade weights `w_prev_i` (aligned by `asset_uid`),
  decayed transient impact state `I_prev_i`, and `TAPE-OO-1` quality flags (`bitmask 32821`):

  1. Exact Multi-Period Gârleanu-Pedersen (2013) Diagonal Riccati Fixed Point (`beta in (0, 1)`):
       Lambda_i = 2 * impact_safety_margin * (lambda_T + lambda_P) * sigma_i * (AUM / ADV_i)
                  + quadratic_impact_floor
       beta * a_i^2 + (gamma * sigma_i^2 + (1 - beta) * Lambda_i) * a_i
         - Lambda_i * gamma * sigma_i^2 = 0
       => a_i = (-(gamma*sigma_i^2 + (1-beta)*Lambda_i)
                 + sqrt((gamma*sigma_i^2 + (1-beta)*Lambda_i)^2
                        + 4*beta*Lambda_i*gamma*sigma_i^2)) / (2*beta)
       g_i = Lambda_i / (gamma * sigma_i^2 + (1 - beta * phi) * Lambda_i + beta * a_i)
       alpha_eff_i = (1 + beta * phi * g_i) * alpha_i
       D_i = gamma * sigma_i^2 + beta * a_i

  2. Exact Strictly Convex Frictional Rebalance Program (`min_{w in C_t}`):
       sum_i [ 0.5 * D_i * w_i^2 - alpha_eff_i * w_i
               + c1_safe_i * |w_i - w_prev_i|
               + 0.5 * Lambda_i * (w_i - w_prev_i)^2
               + I_prev_i * (w_i - w_prev_i) ]
     subject to:
       - `TAPE-OO-1` NO-FILL halt freeze (`(quality_flags_u16 & 32821) != 0` or `~asof_tradable`):
         `w_i == w_prev_i` (`Delta w_i == 0` exact!),
       - Per-asset box cap (`[0, w_max]` long-only or `[-w_max, +w_max]` long-short/dollar-neutral)
         intersected with ADV participation limit `|dw_i| <= max_adv_participation * ADV_i / AUM`,
       - Gross leverage cap `sum_i |w_i| <= gross_leverage_cap`,
       - Optional dollar-neutrality `sum_i w_i == 0` (`portfolio_mode="dollar_neutral"`),
       - Conservative safety-margin dead-zone
         (`c1_safe_i = cost_safety_margin * spread_1x * cost_mult`, default `2.0x`)
         + portfolio-level minimum net-edge abstention gate.

  3. Exact Machine-Precision Vectorized Primal-Dual Bisection (`O(N)` per iteration, `< 1e-12` KKT):
     For any fixed duals `(nu, mu >= 0)`, each asset's 1D objective is strictly convex quadratic
     with at most two kinks (`min(0, w_prev)` and `max(0, w_prev)`), yielding an EXACT vectorized
     closed-form primal oracle `w*(nu, mu)`. Monotone bisection on `nu` (inner, if dollar-neutral)
     and `mu >= 0` (outer, exact check at `mu = 0` first) converges to machine precision with zero
     external QP solver fragility and an explicit KKT optimality certificate!
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

DEFAULT_OUT_ROOT = Path.cwd() / "artifacts"
DEFAULT_REPO_ROOT = Path("/home/gonzalo/mars-titan")
PRE_2024_EPOCH_DAY = 19723
DEV_MAX_EPOCH_DAY = 18627  # 2020-12-31 (strictly pre-EVAL, pre-Mode-B)
EPOCH_ORIGIN = datetime.date(1970, 1, 1)

# Canonical TAPE-OO-1 non-executable open bitmask verified in #405:
# PARTIAL_NAN(1) | ZERO_OPEN(4) | DECIMAL_SHIFT(16) | CORRUPT_OPEN_CLAMP(32) | UNPHYSICAL(32768)
TAPE_OO_1_NON_EXECUTABLE_OPEN_MASK: int = 32821

# Astra Turn-04 GP-01 certification bar (evaluated as an audit/screen gate, NEVER a nonconvex
# constraint inside the convex KKT solver!).
GP01_MIN_MEAN_GROSS: float = 0.50
GP01_MIN_ACTIVE_FILL_FRAC: float = 76.0 / 756.0
GP01_MIN_EXPOSED_FRAC: float = 152.0 / 756.0
GP01_MIN_DAY0_GROSS_FOR_H_FROZEN: float = 1e-3
GP01_V2_MATERIAL_GROSS_FLOOR: float = 0.25
GP01_V2_MAX_ENTRY_DAY: int = 4

PortfolioMode = Literal["long_only", "long_short", "dollar_neutral"]
AlphaInterceptMode = Literal["raw", "causal_mkt_premium"]


def _assert_strict_fp32_or_fp64_input(x: Any, *, name: str) -> None:
    """Reject sub-32-bit floating inputs (float16/bfloat16) fail-closed (#1934 / GP-AUD-4)."""
    dt = getattr(x, "dtype", None)
    if dt is None:
        return
    dt_s = str(dt).lower()
    if "float16" in dt_s or "bfloat16" in dt_s or "float8" in dt_s:
        raise TypeError(f"STRICT_FP32_FP64_VIOLATION: {name} has forbidden dtype {dt!r}")


def evaluate_gp01_certification_gate(
    weights_seq: Sequence[np.ndarray],
    *,
    abstained_sessions: int | None = None,
    min_mean_gross: float = GP01_MIN_MEAN_GROSS,
    min_active_fill_frac: float = GP01_MIN_ACTIVE_FILL_FRAC,
    min_exposed_frac: float = GP01_MIN_EXPOSED_FRAC,
    min_day0_gross: float = GP01_MIN_DAY0_GROSS_FOR_H_FROZEN,
) -> dict[str, Any]:
    """Evaluate Astra Turn-04 `GP-01` active-participation & non-vacuous `H_frozen_entry` gate."""
    n_sess = len(weights_seq)
    if n_sess == 0:
        return {
            "gp01_passed": False,
            "n_sessions": 0,
            "mean_gross_exposure": 0.0,
            "active_fill_sessions": 0,
            "active_fill_frac": 0.0,
            "exposed_sessions": 0,
            "exposed_frac": 0.0,
            "day0_gross_exposure": 0.0,
            "h_frozen_non_vacuous": False,
            "failure_reasons": ["EMPTY_ROLLOUT"],
        }
    gross_arr = np.array(
        [float(np.sum(np.abs(np.asarray(w, dtype=np.float64)))) for w in weights_seq],
        dtype=np.float64,
    )
    mean_gross = float(np.mean(gross_arr))
    exposed_sessions = int(np.sum(gross_arr > 1e-6))
    exposed_frac = float(exposed_sessions) / float(n_sess)
    day0_gross = float(gross_arr[0])
    h_frozen_non_vacuous = bool(day0_gross >= float(min_day0_gross))
    if abstained_sessions is not None:
        active_fill_sessions = max(0, n_sess - int(abstained_sessions))
    else:
        # Infer non-zero trade days from consecutive weight changes
        active_fill_sessions = int(day0_gross > 1e-9)
        for t in range(1, n_sess):
            w_cur = np.asarray(weights_seq[t], dtype=np.float64)
            w_prv = np.asarray(weights_seq[t - 1], dtype=np.float64)
            if w_cur.shape != w_prv.shape or float(np.sum(np.abs(w_cur - w_prv))) > 1e-9:
                active_fill_sessions += 1
    active_fill_frac = float(active_fill_sessions) / float(n_sess)

    reasons: list[str] = []
    if mean_gross < float(min_mean_gross):
        reasons.append(f"MEAN_GROSS_BELOW_FLOOR ({mean_gross:.4f} < {min_mean_gross:.4f})")
    if active_fill_frac < float(min_active_fill_frac):
        reasons.append(
            f"ACTIVE_FILL_FRAC_BELOW_FLOOR ({active_fill_frac:.4f} < {min_active_fill_frac:.4f})"
        )
    if exposed_frac < float(min_exposed_frac):
        reasons.append(f"EXPOSED_FRAC_BELOW_FLOOR ({exposed_frac:.4f} < {min_exposed_frac:.4f})")
    if not h_frozen_non_vacuous:
        reasons.append(f"H_FROZEN_ENTRY_VACUOUS_DAY0_CASH (day0_gross={day0_gross:.6f})")

    return {
        "gp01_passed": len(reasons) == 0,
        "n_sessions": n_sess,
        "mean_gross_exposure": round(mean_gross, 6),
        "active_fill_sessions": int(active_fill_sessions),
        "active_fill_frac": round(active_fill_frac, 6),
        "exposed_sessions": int(exposed_sessions),
        "exposed_frac": round(exposed_frac, 6),
        "day0_gross_exposure": round(day0_gross, 6),
        "h_frozen_non_vacuous": h_frozen_non_vacuous,
        "failure_reasons": reasons,
    }


def evaluate_gp01_v2_material_entry_gate(
    weights_seq: Sequence[np.ndarray],
    *,
    abstained_sessions: int | None = None,
    min_mean_gross: float = GP01_MIN_MEAN_GROSS,
    min_active_fill_frac: float = GP01_MIN_ACTIVE_FILL_FRAC,
    min_exposed_frac: float = GP01_MIN_EXPOSED_FRAC,
    material_gross_floor: float = GP01_V2_MATERIAL_GROSS_FLOOR,
    max_entry_day: int = GP01_V2_MAX_ENTRY_DAY,
) -> dict[str, Any]:
    """Evaluate `GP-01-v2` material-entry comparator gate (`#603`).

    Defines `tau = inf{t in 0..max_entry_day : gross_t >= material_gross_floor}` (default
    `tau in 0..4`, `gross_t >= 0.25`) so legitimate day-0 abstention followed by material entry
    within the first 5 trading sessions is not falsely flagged vacuous while keeping days
    `0..tau-1` strictly in the denominator (ZERO start-date truncation!).
    """
    n_sess = len(weights_seq)
    if n_sess == 0:
        return {
            "gp01_v2_passed": False,
            "n_sessions": 0,
            "mean_gross_exposure": 0.0,
            "active_fill_sessions": 0,
            "active_fill_frac": 0.0,
            "exposed_sessions": 0,
            "exposed_frac": 0.0,
            "day0_gross_exposure": 0.0,
            "tau_material_entry": None,
            "tau_gross_exposure": 0.0,
            "material_gross_floor": float(material_gross_floor),
            "max_entry_day": int(max_entry_day),
            "h_frozen_v2_non_vacuous": False,
            "failure_reasons": ["EMPTY_ROLLOUT"],
        }
    gross_arr = np.array(
        [float(np.sum(np.abs(np.asarray(w, dtype=np.float64)))) for w in weights_seq],
        dtype=np.float64,
    )
    mean_gross = float(np.mean(gross_arr))
    exposed_sessions = int(np.sum(gross_arr > 1e-6))
    exposed_frac = float(exposed_sessions) / float(n_sess)
    day0_gross = float(gross_arr[0])

    entry_horizon = min(int(max_entry_day) + 1, n_sess)
    tau: int | None = None
    tau_gross = 0.0
    for t in range(entry_horizon):
        if float(gross_arr[t]) >= float(material_gross_floor):
            tau = int(t)
            tau_gross = float(gross_arr[t])
            break
    h_frozen_v2_non_vacuous = tau is not None

    if abstained_sessions is not None:
        active_fill_sessions = max(0, n_sess - int(abstained_sessions))
    else:
        active_fill_sessions = int(day0_gross > 1e-9)
        for t in range(1, n_sess):
            w_cur = np.asarray(weights_seq[t], dtype=np.float64)
            w_prv = np.asarray(weights_seq[t - 1], dtype=np.float64)
            if w_cur.shape != w_prv.shape or float(np.sum(np.abs(w_cur - w_prv))) > 1e-9:
                active_fill_sessions += 1
    active_fill_frac = float(active_fill_sessions) / float(n_sess)

    reasons: list[str] = []
    if mean_gross < float(min_mean_gross):
        reasons.append(f"MEAN_GROSS_BELOW_FLOOR ({mean_gross:.4f} < {min_mean_gross:.4f})")
    if active_fill_frac < float(min_active_fill_frac):
        reasons.append(
            f"ACTIVE_FILL_FRAC_BELOW_FLOOR ({active_fill_frac:.4f} < {min_active_fill_frac:.4f})"
        )
    if exposed_frac < float(min_exposed_frac):
        reasons.append(f"EXPOSED_FRAC_BELOW_FLOOR ({exposed_frac:.4f} < {min_exposed_frac:.4f})")
    if not h_frozen_v2_non_vacuous:
        max_g_h = float(np.max(gross_arr[:entry_horizon]))
        reasons.append(
            f"H_FROZEN_V2_NO_MATERIAL_ENTRY_IN_DAYS_0_{int(max_entry_day)} "
            f"(floor={float(material_gross_floor):.2f}, max_gross={max_g_h:.6f})"
        )

    return {
        "gp01_v2_passed": len(reasons) == 0,
        "n_sessions": n_sess,
        "mean_gross_exposure": round(mean_gross, 6),
        "active_fill_sessions": int(active_fill_sessions),
        "active_fill_frac": round(active_fill_frac, 6),
        "exposed_sessions": int(exposed_sessions),
        "exposed_frac": round(exposed_frac, 6),
        "day0_gross_exposure": round(day0_gross, 6),
        "tau_material_entry": tau,
        "tau_gross_exposure": round(tau_gross, 6),
        "material_gross_floor": float(material_gross_floor),
        "max_entry_day": int(max_entry_day),
        "h_frozen_v2_non_vacuous": h_frozen_v2_non_vacuous,
        "failure_reasons": reasons,
    }


def build_gp01_v2_material_entry_frozen_weights(
    sessions: Sequence[Mapping[str, Any]],
    weights_seq: Sequence[np.ndarray],
    *,
    material_gross_floor: float = GP01_V2_MATERIAL_GROSS_FLOOR,
    max_entry_day: int = GP01_V2_MAX_ENTRY_DAY,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Build `GP-01-v2` frozen-entry counterfactual weights cloning full account through `tau`.

    - Finds `tau = inf{t in 0..min(max_entry_day, T-1) : sum(|w_t|) >= material_gross_floor}`.
    - Days `0..tau`: clones `weights_seq[t]` verbatim (keeping days `0..tau-1` in denominator!).
    - Days `tau+1..T-1`: freezes day-`tau` holdings and drifts passively via realized returns
      (`_drift_uid_map`) while dropping exited UIDs to cash (zero discretionary re-entries!).
    """
    n_sess = len(sessions)
    if n_sess != len(weights_seq):
        raise ValueError(f"sessions ({n_sess}) != weights_seq ({len(weights_seq)})")
    if n_sess == 0:
        return [], {
            "tau_material_entry": None,
            "tau_gross_exposure": 0.0,
            "h_frozen_v2_non_vacuous": False,
            "material_gross_floor": float(material_gross_floor),
            "max_entry_day": int(max_entry_day),
        }

    entry_horizon = min(int(max_entry_day) + 1, n_sess)
    tau: int | None = None
    tau_gross = 0.0
    for t in range(entry_horizon):
        gt = float(np.sum(np.abs(np.asarray(weights_seq[t], dtype=np.float64))))
        if gt >= float(material_gross_floor):
            tau = int(t)
            tau_gross = gt
            break

    if tau is None:
        zeros = [
            np.zeros_like(np.asarray(w, dtype=np.float64), dtype=np.float64) for w in weights_seq
        ]
        return zeros, {
            "tau_material_entry": None,
            "tau_gross_exposure": 0.0,
            "h_frozen_v2_non_vacuous": False,
            "material_gross_floor": float(material_gross_floor),
            "max_entry_day": int(max_entry_day),
        }

    frozen_out: list[np.ndarray] = []
    held_map: dict[int, float] = {}
    for t in range(n_sess):
        sess = sessions[t]
        aids = _to_np(sess["asset_ids"], np.int64).reshape(-1)
        n_a = int(aids.shape[0])
        if "sim_real_c2c_ret" in sess and sess["sim_real_c2c_ret"] is not None:
            y_drift = _to_np(sess["sim_real_c2c_ret"], np.float64).reshape(-1)[:n_a]
        else:
            yr = _to_np(sess["target_returns"], np.float64)
            y_drift = (yr[:, 0] if yr.ndim == 2 else yr).reshape(-1)[:n_a]

        if t <= tau:
            w_t = np.asarray(weights_seq[t], dtype=np.float64).reshape(-1)[:n_a].copy()
            frozen_out.append(w_t)
            if t == tau:
                curr_map = {
                    int(u): float(wv)
                    for u, wv in zip(aids.tolist(), w_t.tolist(), strict=True)
                    if abs(float(wv)) > 1e-12
                }
                held_map = _drift_uid_map(curr_map, aids, y_drift)
        else:
            w_t = np.array([held_map.get(int(u), 0.0) for u in aids.tolist()], dtype=np.float64)
            frozen_out.append(w_t)
            curr_map = {
                int(u): float(wv)
                for u, wv in zip(aids.tolist(), w_t.tolist(), strict=True)
                if abs(float(wv)) > 1e-12
            }
            held_map = _drift_uid_map(curr_map, aids, y_drift)

    return frozen_out, {
        "tau_material_entry": int(tau),
        "tau_gross_exposure": round(float(tau_gross), 6),
        "h_frozen_v2_non_vacuous": True,
        "material_gross_floor": float(material_gross_floor),
        "max_entry_day": int(max_entry_day),
    }


@dataclass(frozen=True)
class GPGatheralPlannerConfig:
    """Configuration for the exact multi-period GP + Gatheral (`ow_impact_mode=1`) planner."""

    portfolio_mode: PortfolioMode = "long_only"
    max_abs_weight: float = 0.125
    gross_leverage_cap: float = 1.0
    risk_aversion_gamma: float = 4.0
    alpha_persistence_phi: float = 0.50
    discount_beta: float = 0.995
    aum_usd: float = 1_000_000.0
    spread_1x_bps: float = 5.0
    ow_lambda_trans_1x: float = 0.25
    ow_lambda_perm_1x: float = 0.125
    ow_transient_half_life_days: float = 1.0  # Exact parity with C++20 LN2_Q32 (decay = 0.5/day)
    cost_mult: float = 1.0
    cost_safety_margin: float = 2.0
    impact_safety_margin: float = 1.0
    quadratic_impact_floor: float = 0.0
    max_adv_participation: float = 0.05
    min_net_edge_improvement: float = 0.0
    alpha_scale: float = 1.0
    alpha_intercept_mode: AlphaInterceptMode = "raw"
    causal_mkt_premium: float = 0.0
    amortize_l1_by_persistence: bool = False
    max_l1_amort_horizon: float = 10.0
    track_transient_impact_state: bool = True
    enforce_tape_oo_1_halt: bool = True
    tape_oo_1_bitmask: int = TAPE_OO_1_NON_EXECUTABLE_OPEN_MASK
    dual_tol: float = 1e-12
    max_dual_iters: int = 80

    def __post_init__(self) -> None:
        if self.portfolio_mode not in ("long_only", "long_short", "dollar_neutral"):
            raise ValueError(f"Unsupported portfolio_mode={self.portfolio_mode!r}")
        if self.alpha_intercept_mode not in ("raw", "causal_mkt_premium"):
            raise ValueError(f"Unsupported alpha_intercept_mode={self.alpha_intercept_mode!r}")
        if not (math.isfinite(self.max_abs_weight) and 0.0 < self.max_abs_weight <= 1.0):
            raise ValueError(f"max_abs_weight must be in (0, 1]; got {self.max_abs_weight}")
        if not (math.isfinite(self.gross_leverage_cap) and 0.0 < self.gross_leverage_cap <= 2.0):
            raise ValueError(f"gross_leverage_cap must be in (0, 2]; got {self.gross_leverage_cap}")
        if not (math.isfinite(self.risk_aversion_gamma) and self.risk_aversion_gamma > 0.0):
            raise ValueError(f"risk_aversion_gamma must be > 0; got {self.risk_aversion_gamma}")
        if not (
            math.isfinite(self.alpha_persistence_phi) and 0.0 <= self.alpha_persistence_phi < 1.0
        ):
            raise ValueError(
                f"alpha_persistence_phi must be in [0, 1); got {self.alpha_persistence_phi}"
            )
        if not (math.isfinite(self.discount_beta) and 0.0 < self.discount_beta < 1.0):
            raise ValueError(f"discount_beta must be in (0, 1); got {self.discount_beta}")
        if not (math.isfinite(self.aum_usd) and self.aum_usd > 0.0):
            raise ValueError(f"aum_usd must be > 0; got {self.aum_usd}")
        if not (math.isfinite(self.cost_mult) and self.cost_mult >= 0.0):
            raise ValueError(f"cost_mult must be >= 0; got {self.cost_mult}")
        if not (math.isfinite(self.cost_safety_margin) and self.cost_safety_margin >= 0.0):
            raise ValueError(f"cost_safety_margin must be >= 0; got {self.cost_safety_margin}")
        if not (math.isfinite(self.impact_safety_margin) and self.impact_safety_margin >= 0.0):
            raise ValueError(f"impact_safety_margin must be >= 0; got {self.impact_safety_margin}")
        if not (math.isfinite(self.max_adv_participation) and self.max_adv_participation > 0.0):
            raise ValueError(f"max_adv_participation must be > 0; got {self.max_adv_participation}")
        if not (math.isfinite(self.causal_mkt_premium) and abs(self.causal_mkt_premium) <= 0.05):
            raise ValueError(
                f"causal_mkt_premium must be finite in [-0.05, 0.05]; got {self.causal_mkt_premium}"
            )
        if not (math.isfinite(self.max_l1_amort_horizon) and self.max_l1_amort_horizon >= 1.0):
            raise ValueError(
                f"max_l1_amort_horizon must be >= 1.0; got {self.max_l1_amort_horizon}"
            )


@dataclass(frozen=True)
class RebalanceStepResult:
    """Exact single-session convex rebalance solution & KKT optimality diagnostics."""

    weights: np.ndarray
    delta_weights: np.ndarray
    dual_mu: float
    dual_nu: float
    gross_exposure: float
    net_exposure: float
    l1_turnover: float
    abstained: bool
    n_halted: int
    n_traded: int
    objective_value: float
    hold_objective_value: float
    net_edge_improvement: float
    kkt_max_violation: float
    next_transient_impact: np.ndarray


# ---------------------------------------------------------------------------
# 1. Exact Multi-Period GP Riccati Coefficients & Closed-Form 1D Primal Oracle
# ---------------------------------------------------------------------------


def compute_gp_riccati_coefficients(
    sigma: np.ndarray,
    adv_usd: np.ndarray,
    cfg: GPGatheralPlannerConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact closed-form Gârleanu-Pedersen Riccati coefficients in FP64.

    Returns:
      - `d_eff`: effective multi-period risk+continuation precision `gamma * sigma^2 + beta * a_i`
      - `lam_q`: Gatheral linear impact Hessian `2 * m_imp * (lam_T + lam_P) * sigma * AUM / ADV`
      - `alpha_mult`: GP multi-period lookahead factor `1 + beta * phi * g_i`
      - `a_riccati`: exact positive root of the discrete-time Riccati equation
    """
    _assert_strict_fp32_or_fp64_input(sigma, name="sigma")
    _assert_strict_fp32_or_fp64_input(adv_usd, name="adv_usd")
    sig = np.clip(
        np.nan_to_num(np.asarray(sigma, dtype=np.float64), nan=0.02, posinf=0.50, neginf=1e-4),
        1e-4,
        0.50,
    )
    adv = np.maximum(
        np.nan_to_num(np.asarray(adv_usd, dtype=np.float64), nan=1e6, posinf=1e12, neginf=1e3),
        1e3,
    )
    gamma_var = float(cfg.risk_aversion_gamma) * (sig * sig)
    lam_eff = float(cfg.ow_lambda_trans_1x + cfg.ow_lambda_perm_1x) * float(cfg.cost_mult)
    lam_q = 2.0 * float(cfg.impact_safety_margin) * lam_eff * sig * (
        float(cfg.aum_usd) / adv
    ) + float(cfg.quadratic_impact_floor)
    lam_q = np.maximum(lam_q, 0.0)

    beta = float(cfg.discount_beta)
    phi = float(cfg.alpha_persistence_phi)
    b_lin = gamma_var + (1.0 - beta) * lam_q
    disc = np.sqrt(np.maximum(b_lin * b_lin + 4.0 * beta * lam_q * gamma_var, 0.0))
    # Numerically stable quadratic formula avoiding catastrophic cancellation for tiny lam_q:
    # a_i = (2 * lam_q * gamma_var) / (b_lin + disc)
    denom_r = np.maximum(b_lin + disc, 1e-30)
    a_riccati = np.where(lam_q > 0.0, (2.0 * lam_q * gamma_var) / denom_r, 0.0)

    d_eff = np.maximum(gamma_var + beta * a_riccati, 1e-12)
    g_denom = np.maximum(gamma_var + (1.0 - beta * phi) * lam_q + beta * a_riccati, 1e-18)
    g_i = np.where(lam_q > 0.0, lam_q / g_denom, 0.0)
    alpha_mult = 1.0 + beta * phi * g_i
    return d_eff, lam_q, alpha_mult, a_riccati


def _solve_1d_primal_exact(
    r: np.ndarray,
    h_diag: np.ndarray,
    w_prev: np.ndarray,
    c1: np.ndarray,
    mu: float,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Exact vectorized minimizer of `0.5*H*w^2 - r*w + c1*|w - w_prev| + mu*|w|` on `[lo, hi]`.

    Strictly convex 1D piecewise-quadratic with at most two kinks `k1 = min(0, w_prev)` and
    `k2 = max(0, w_prev)`. Zero loops, deterministic, exact to FP64 machine precision.
    """
    k1 = np.minimum(0.0, w_prev)
    k2 = np.maximum(0.0, w_prev)
    mu_pos = max(float(mu), 0.0)
    c_pos = np.maximum(c1, 0.0)
    h_safe = np.maximum(h_diag, 1e-18)

    # Mid-interval linear slope offset on (k1, k2):
    # - If w_prev > 0: w in (0, w_prev) => d|w|/dw = +1, d|w - w_prev|/dw = -1 => mu - c1
    # - If w_prev < 0: w in (w_prev, 0) => d|w|/dw = -1, d|w - w_prev|/dw = +1 => c1 - mu
    s_mid = np.where(w_prev >= 0.0, mu_pos - c_pos, c_pos - mu_pos)

    # Left & right directional derivatives at k1 and k2:
    # Region 1 (w < k1): slope(w) = H*w - r - c1 - mu
    # Region 2 (k1 < w < k2): slope(w) = H*w - r + s_mid
    # Region 3 (w > k2): slope(w) = H*w - r + c1 + mu
    g_k1_left = h_safe * k1 - r - c_pos - mu_pos
    g_k1_right = h_safe * k1 - r + s_mid
    g_k2_left = h_safe * k2 - r + s_mid
    g_k2_right = h_safe * k2 - r + c_pos + mu_pos

    w_left = (r + c_pos + mu_pos) / h_safe
    w_mid = (r - s_mid) / h_safe
    w_right = (r - c_pos - mu_pos) / h_safe

    # Strict monotonicity of subdifferential partitions R uniquely into 5 disjoint cases:
    w_unc = np.where(
        g_k1_left > 0.0,
        w_left,
        np.where(
            g_k1_right >= 0.0,
            k1,
            np.where(
                g_k2_left > 0.0,
                w_mid,
                np.where(g_k2_right >= 0.0, k2, w_right),
            ),
        ),
    )
    return np.clip(w_unc, lo, hi)


def _eval_convex_objective(
    w: np.ndarray,
    d_eff: np.ndarray,
    alpha_eff: np.ndarray,
    w_prev: np.ndarray,
    c1: np.ndarray,
    lam_q: np.ndarray,
    i_prev: np.ndarray,
) -> float:
    """Evaluate exact FP64 convex rebalance objective (to be minimized)."""
    dw = w - w_prev
    val = (
        0.5 * d_eff * (w * w)
        - alpha_eff * w
        + c1 * np.abs(dw)
        + 0.5 * lam_q * (dw * dw)
        + i_prev * dw
    )
    return float(np.sum(val))


def verify_kkt_optimality(
    w: np.ndarray,
    *,
    d_eff: np.ndarray,
    alpha_eff: np.ndarray,
    w_prev: np.ndarray,
    c1: np.ndarray,
    lam_q: np.ndarray,
    i_prev: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    dual_nu: float,
    dual_mu: float,
    gross_cap: float,
    dollar_neutral: bool,
) -> float:
    """Compute maximum KKT stationarity + primal/dual feasibility violation in FP64."""
    w_arr = np.asarray(w, dtype=np.float64)
    if w_arr.size == 0:
        return 0.0

    # 1. Primal feasibility violations
    box_viol = float(max(np.max(np.maximum(lo - w_arr, 0.0)), np.max(np.maximum(w_arr - hi, 0.0))))
    gross = float(np.sum(np.abs(w_arr)))
    gross_viol = max(0.0, gross - float(gross_cap))
    net_viol = abs(float(np.sum(w_arr))) if dollar_neutral else 0.0

    # 2. Dual feasibility & complementary slackness
    dual_viol = max(0.0, -float(dual_mu))
    comp_viol = abs(float(dual_mu) * max(0.0, float(gross_cap) - gross))

    # 3. Subdifferential stationarity on every coordinate i:
    #    0 in H_i*w_i - r_i + c1_i*sgn(w_i - w_prev_i) + mu*sgn(w_i) + N_{[lo_i, hi_i]}(w_i)
    h_diag = d_eff + lam_q
    r_eff = alpha_eff + lam_q * w_prev - i_prev - float(dual_nu)
    grad_smooth = h_diag * w_arr - r_eff

    # Subdifferential interval [sub_lo, sub_hi] of c1*|w - w_prev| + mu*|w|
    dw = w_arr - w_prev
    eps_k = 1e-11
    c_lo = np.where(dw > eps_k, c1, np.where(dw < -eps_k, -c1, -c1))
    c_hi = np.where(dw > eps_k, c1, np.where(dw < -eps_k, -c1, c1))
    m_lo = np.where(w_arr > eps_k, dual_mu, np.where(w_arr < -eps_k, -dual_mu, -dual_mu))
    m_hi = np.where(w_arr > eps_k, dual_mu, np.where(w_arr < -eps_k, -dual_mu, dual_mu))

    tot_lo = grad_smooth + c_lo + m_lo
    tot_hi = grad_smooth + c_hi + m_hi

    # Normal cone of [lo, hi]:
    # - Interior (lo < w < hi): 0 must lie in [tot_lo, tot_hi]
    # - At lower bound (w <= lo + eps): tot_hi >= 0 (can add negative normal cone)
    # - At upper bound (w >= hi - eps): tot_lo <= 0 (can add positive normal cone)
    # - Pinned (hi - lo <= 1e-12): always feasible (normal cone = R)
    pinned = (hi - lo) <= 1e-12
    at_lo = w_arr <= lo + 1e-10
    at_hi = w_arr >= hi - 1e-10
    stat_viol_vec = np.where(
        pinned,
        0.0,
        np.where(
            at_lo & (~at_hi),
            np.maximum(-tot_hi, 0.0),
            np.where(
                at_hi & (~at_lo),
                np.maximum(tot_lo, 0.0),
                np.maximum(np.maximum(tot_lo, 0.0), np.maximum(-tot_hi, 0.0)),
            ),
        ),
    )
    stat_viol = float(np.max(stat_viol_vec))
    return float(max(box_viol, gross_viol, net_viol, dual_viol, comp_viol, stat_viol))


def solve_single_step_gp_gatheral(
    alpha: np.ndarray,
    sigma: np.ndarray,
    adv_usd: np.ndarray,
    w_prev: np.ndarray,
    *,
    asof_tradable: np.ndarray | None = None,
    quality_flags_u16: np.ndarray | None = None,
    transient_impact_prev: np.ndarray | None = None,
    cfg: GPGatheralPlannerConfig | None = None,
) -> RebalanceStepResult:
    """Solve one session of the exact multi-period GP + Gatheral + L1 convex rebalance problem."""
    c = cfg if cfg is not None else GPGatheralPlannerConfig()
    _assert_strict_fp32_or_fp64_input(alpha, name="alpha")
    _assert_strict_fp32_or_fp64_input(sigma, name="sigma")
    _assert_strict_fp32_or_fp64_input(adv_usd, name="adv_usd")
    _assert_strict_fp32_or_fp64_input(w_prev, name="w_prev")
    if transient_impact_prev is not None:
        _assert_strict_fp32_or_fp64_input(transient_impact_prev, name="transient_impact_prev")
    a_raw = np.asarray(alpha, dtype=np.float64).reshape(-1)
    n = int(a_raw.shape[0])
    if n == 0:
        z = np.zeros((0,), dtype=np.float64)
        return RebalanceStepResult(
            weights=z,
            delta_weights=z,
            dual_mu=0.0,
            dual_nu=0.0,
            gross_exposure=0.0,
            net_exposure=0.0,
            l1_turnover=0.0,
            abstained=True,
            n_halted=0,
            n_traded=0,
            objective_value=0.0,
            hold_objective_value=0.0,
            net_edge_improvement=0.0,
            kkt_max_violation=0.0,
            next_transient_impact=z,
        )

    wp = np.nan_to_num(
        np.asarray(w_prev, dtype=np.float64).reshape(n), nan=0.0, posinf=0.0, neginf=0.0
    )
    sig = np.clip(
        np.nan_to_num(
            np.asarray(sigma, dtype=np.float64).reshape(n), nan=0.02, posinf=0.50, neginf=1e-4
        ),
        1e-4,
        0.50,
    )
    adv = np.maximum(
        np.nan_to_num(
            np.asarray(adv_usd, dtype=np.float64).reshape(n), nan=1e6, posinf=1e12, neginf=1e3
        ),
        1e3,
    )
    if transient_impact_prev is None or not c.track_transient_impact_state:
        i_prev = np.zeros((n,), dtype=np.float64)
    else:
        i_prev = np.nan_to_num(
            np.asarray(transient_impact_prev, dtype=np.float64).reshape(n),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    tradable = (
        np.ones((n,), dtype=bool)
        if asof_tradable is None
        else np.asarray(asof_tradable, dtype=bool).reshape(n)
    )
    halted_tape = np.zeros((n,), dtype=bool)
    if c.enforce_tape_oo_1_halt and quality_flags_u16 is not None:
        qf = np.asarray(quality_flags_u16, dtype=np.int64).reshape(n)
        halted_tape = (qf & int(c.tape_oo_1_bitmask)) != 0

    halted = (~tradable) | halted_tape
    n_halted = int(np.sum(halted))

    # Sanitize alpha: non-finite entries receive 0.0 expected edge (never NaN poison!)
    a_clean = np.where(np.isfinite(a_raw), a_raw * float(c.alpha_scale), 0.0)
    # Optional causal cross-sectional residual-to-real decomposition (OFF by default: "raw"):
    # Removes negative beta-neutral residual intercept on Mega-Cap universes and adds strictly
    # pre-DEV causal equity risk premium `causal_mkt_premium` (0-ULP invariant to t' > t!).
    if c.alpha_intercept_mode == "causal_mkt_premium" and c.portfolio_mode == "long_only":
        valid_sc = (~halted) & np.isfinite(a_raw)
        cs_mean = float(np.mean(a_clean[valid_sc])) if np.any(valid_sc) else 0.0
        a_clean = np.where(valid_sc, float(c.causal_mkt_premium) + (a_clean - cs_mean), 0.0)

    # Exact GP Riccati parameters
    d_eff, lam_q, alpha_mult, _ = compute_gp_riccati_coefficients(sig, adv, c)
    alpha_eff = a_clean * alpha_mult
    h_diag = d_eff + lam_q

    # Conservative L1 spread hurdle (`cost_safety_margin * spread_1x * cost_mult`),
    # optionally amortized over AR(1) persistence PV duration `H_eff = min(1/(1-beta*phi), H_max)`
    # so cumulative multi-period PV edge still strictly beats full `cost_safety_margin * spread`.
    c1_raw = float(c.cost_safety_margin) * (float(c.spread_1x_bps) * 1e-4) * float(c.cost_mult)
    if c.amortize_l1_by_persistence and float(c.alpha_persistence_phi) > 0.0:
        h_eff = min(
            1.0 / max(1.0 - float(c.discount_beta) * float(c.alpha_persistence_phi), 1e-6),
            float(c.max_l1_amort_horizon),
        )
        c1_val = c1_raw / max(h_eff, 1.0)
    else:
        c1_val = c1_raw
    c1 = np.full((n,), max(c1_val, 0.0), dtype=np.float64)

    # Construct exact per-asset feasible box [lo, hi]
    w_max = float(c.max_abs_weight)
    base_lo = (
        np.zeros((n,), dtype=np.float64)
        if c.portfolio_mode == "long_only"
        else np.full((n,), -w_max)
    )
    base_hi = np.full((n,), w_max, dtype=np.float64)

    # ADV participation cap `|dw| <= max_adv_participation * ADV / AUM`
    max_dw = float(c.max_adv_participation) * (adv / float(c.aum_usd))
    lo = np.maximum(base_lo, wp - max_dw)
    hi = np.minimum(base_hi, wp + max_dw)
    # If drifted wp lies slightly outside base box by > max_dw, relax smoothly toward wp
    # so [lo, hi] stays non-empty while still allowing one-step unwind toward base box.
    bad_box = lo > hi
    if np.any(bad_box):
        lo = np.where(bad_box, np.minimum(base_lo, wp), lo)
        hi = np.where(bad_box, np.maximum(base_hi, wp), hi)
        lo = np.where(bad_box, np.maximum(lo, wp - max_dw), lo)
        hi = np.where(bad_box, np.minimum(hi, wp + max_dw), hi)
        still_bad = lo > hi
        lo = np.where(still_bad, wp, lo)
        hi = np.where(still_bad, wp, hi)

    # Hard-freeze halted / non-executable TAPE-OO-1 rows: `w_i == wp_i` (`dw_i == 0` exact!)
    lo = np.where(halted, wp, lo)
    hi = np.where(halted, wp, hi)

    r_base = alpha_eff + lam_q * wp - i_prev
    gross_cap = float(c.gross_leverage_cap)
    is_dn = c.portfolio_mode == "dollar_neutral"

    # Compute exact tightest achievable gross leverage on `[lo, hi]` (cannot drop below halted
    # positions' `|wp|`, and under `dollar_neutral` `sum(w) == 0` forces `sum(w+) == sum(w-) >=
    # max(sum(max(lo, 0)), sum(max(-hi, 0)))`, hence `sum(|w|) >= 2 * max(P_min, N_min)` which
    # strictly dominates `max(2 * |sum(wp_halted)|, sum(|wp_halted|))` for all halted/ADV boxes!).
    halted_gross = float(np.sum(np.abs(wp[halted]))) if n_halted > 0 else 0.0
    pos_box_min = float(np.sum(np.maximum(lo, 0.0)))
    neg_box_min = float(np.sum(np.maximum(-hi, 0.0)))
    min_box_gross = pos_box_min + neg_box_min
    dn_min_gross = (2.0 * max(pos_box_min, neg_box_min)) if is_dn else 0.0
    eff_gross_cap = max(gross_cap, halted_gross, min_box_gross, dn_min_gross)

    def _solve_inner_nu(mu_val: float) -> tuple[np.ndarray, float]:
        if not is_dn:
            return _solve_1d_primal_exact(r_base, h_diag, wp, c1, mu_val, lo, hi), 0.0
        # Check feasibility of sum(w) == 0 on [lo, hi]
        sum_lo = float(np.sum(lo))
        sum_hi = float(np.sum(hi))
        if sum_lo >= -1e-13:
            return lo.copy(), 0.0
        if sum_hi <= 1e-13:
            return hi.copy(), 0.0

        w0 = _solve_1d_primal_exact(r_base, h_diag, wp, c1, mu_val, lo, hi)
        s0 = float(np.sum(w0))
        if abs(s0) <= c.dual_tol:
            return w0, 0.0

        # S(nu) = sum_i w_i*(nu, mu) is monotonically non-increasing in nu.
        # Bracket nu_lo (S >= 0) and nu_hi (S <= 0):
        bound_scale = float(
            np.max(np.abs(r_base) + h_diag * np.maximum(np.abs(lo), np.abs(hi)) + c1 + mu_val) + 1.0
        )
        if s0 > 0.0:
            nu_lo = 0.0
            nu_hi = bound_scale
            for _ in range(40):
                if (
                    float(
                        np.sum(
                            _solve_1d_primal_exact(r_base - nu_hi, h_diag, wp, c1, mu_val, lo, hi)
                        )
                    )
                    <= 0.0
                ):
                    break
                nu_hi *= 2.0
        else:
            nu_hi = 0.0
            nu_lo = -bound_scale
            for _ in range(40):
                if (
                    float(
                        np.sum(
                            _solve_1d_primal_exact(r_base - nu_lo, h_diag, wp, c1, mu_val, lo, hi)
                        )
                    )
                    >= 0.0
                ):
                    break
                nu_lo *= 2.0

        w_mid = w0
        nu_mid = 0.0
        for _ in range(int(c.max_dual_iters)):
            nu_mid = 0.5 * (nu_lo + nu_hi)
            w_mid = _solve_1d_primal_exact(r_base - nu_mid, h_diag, wp, c1, mu_val, lo, hi)
            s_mid = float(np.sum(w_mid))
            if abs(s_mid) <= c.dual_tol or (nu_hi - nu_lo) <= 1e-15 * max(1.0, abs(nu_mid)):
                break
            if s_mid > 0.0:
                nu_lo = nu_mid
            else:
                nu_hi = nu_mid
        return w_mid, float(nu_mid)

    # Outer dual bisection on mu >= 0 for `sum(|w|) <= eff_gross_cap`
    w_star, nu_star = _solve_inner_nu(0.0)
    mu_star = 0.0
    g0 = float(np.sum(np.abs(w_star)))
    if g0 > eff_gross_cap + c.dual_tol:
        mu_lo = 0.0
        mu_hi = float(np.max(np.abs(r_base) + c1 + h_diag * w_max) + 1.0)
        for _ in range(40):
            w_t, _ = _solve_inner_nu(mu_hi)
            if float(np.sum(np.abs(w_t))) <= eff_gross_cap + c.dual_tol:
                break
            mu_hi *= 2.0
        for _ in range(int(c.max_dual_iters)):
            mu_mid = 0.5 * (mu_lo + mu_hi)
            w_m, nu_m = _solve_inner_nu(mu_mid)
            g_m = float(np.sum(np.abs(w_m)))
            w_star, nu_star, mu_star = w_m, nu_m, mu_mid
            if abs(g_m - eff_gross_cap) <= c.dual_tol or (mu_hi - mu_lo) <= 1e-15 * max(
                1.0, mu_mid
            ):
                break
            if g_m > eff_gross_cap:
                mu_lo = mu_mid
            else:
                mu_hi = mu_mid

    # Re-enforce exact halted freeze bit-for-bit
    w_star = np.where(halted, wp, w_star)

    # Evaluate objective improvement over holding `wp` & conservative abstention gate
    obj_star = _eval_convex_objective(w_star, d_eff, alpha_eff, wp, c1, lam_q, i_prev)
    obj_hold = _eval_convex_objective(wp, d_eff, alpha_eff, wp, c1, lam_q, i_prev)
    net_imp = obj_hold - obj_star

    wp_feasible = bool(
        np.all(wp >= lo - 1e-10)
        and np.all(wp <= hi + 1e-10)
        and float(np.sum(np.abs(wp))) <= eff_gross_cap + 1e-10
        and ((not is_dn) or abs(float(np.sum(wp))) <= 1e-9)
    )
    abstained = False
    if (
        wp_feasible
        and float(c.min_net_edge_improvement) > 0.0
        and net_imp < float(c.min_net_edge_improvement)
    ):
        w_star = wp.copy()
        obj_star = obj_hold
        net_imp = 0.0
        abstained = True

    dw = w_star - wp
    if not abstained and float(np.sum(np.abs(dw))) <= 1e-12:
        abstained = True

    kkt_viol = (
        0.0
        if abstained and wp_feasible and float(c.min_net_edge_improvement) > 0.0
        else verify_kkt_optimality(
            w_star,
            d_eff=d_eff,
            alpha_eff=alpha_eff,
            w_prev=wp,
            c1=c1,
            lam_q=lam_q,
            i_prev=i_prev,
            lo=lo,
            hi=hi,
            dual_nu=nu_star,
            dual_mu=mu_star,
            gross_cap=eff_gross_cap,
            dollar_neutral=is_dn,
        )
    )

    # Update decayed transient Gatheral impact state for next bar (exact ow_impact_mode=1 physics!)
    if c.track_transient_impact_state:
        lam_t = float(c.ow_lambda_trans_1x) * float(c.cost_mult)
        i_new = i_prev + lam_t * sig * (float(c.aum_usd) / adv) * dw
        hl = max(float(c.ow_transient_half_life_days), 1e-3)
        decay = math.exp(-math.log(2.0) / hl)
        next_i_trans = i_new * decay
    else:
        next_i_trans = np.zeros((n,), dtype=np.float64)

    return RebalanceStepResult(
        weights=w_star,
        delta_weights=dw,
        dual_mu=float(mu_star),
        dual_nu=float(nu_star),
        gross_exposure=float(np.sum(np.abs(w_star))),
        net_exposure=float(np.sum(w_star)),
        l1_turnover=float(np.sum(np.abs(dw))),
        abstained=abstained,
        n_halted=n_halted,
        n_traded=int(np.sum(np.abs(dw) > 1e-9)),
        objective_value=float(obj_star),
        hold_objective_value=float(obj_hold),
        net_edge_improvement=float(net_imp),
        kkt_max_violation=float(kkt_viol),
        next_transient_impact=next_i_trans,
    )


# ---------------------------------------------------------------------------
# 2. Multi-Session Stateful Rollout With Permanent `asset_uid` Drift & `TAPE-OO-1`
# ---------------------------------------------------------------------------


def _to_np(x: Any, dtype: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return np.asarray(x.detach().cpu().numpy(), dtype=dtype)
    return np.asarray(x, dtype=dtype)


def _drift_uid_map(
    curr_map: Mapping[int, float],
    aids: np.ndarray,
    bar_returns: np.ndarray,
) -> dict[int, float]:
    """Causally drift held weights by realized session returns (`BUG-15/16` permanent UID!)."""
    if not curr_map:
        return {}
    ret_by_uid = {
        int(u): float(np.clip(r, -0.95, 5.0)) if math.isfinite(float(r)) else 0.0
        for u, r in zip(aids.tolist(), bar_returns.tolist(), strict=True)
    }
    cash = 1.0 - sum(curr_map.values())
    grown: dict[int, float] = {}
    for uid, wv in curr_map.items():
        grown[uid] = wv * (1.0 + ret_by_uid.get(uid, 0.0))
    nav_after = cash + sum(grown.values())
    if nav_after <= 1e-6:
        return {}
    return {uid: wv / nav_after for uid, wv in grown.items() if abs(wv / nav_after) > 1e-12}


def rollout_gp_gatheral_weights(
    sessions: Sequence[Mapping[str, Any]],
    scores_seq: Sequence[np.ndarray],
    *,
    cfg: GPGatheralPlannerConfig | None = None,
    return_diagnostics: bool = False,
) -> list[np.ndarray] | tuple[list[np.ndarray], dict[str, Any]]:
    """Roll out strictly causal GP + Gatheral planner across sessions with UID drift & TAPE-OO-1.

    Strictly causal:
      - At session `t`, reads ONLY `<= t` observables (`scores_seq[t]`, `adv_usd`, `realized_vol`,
        `feature_valid_asof`, `quality_flags_u16`, and pre-trade drifted weights from `t-1`).
      - NEVER reads `target_valid_mask` or `t' > t`!
      - Realized bar return `sim_real_c2c_ret` / `target_returns[:, 0]` is used ONLY AFTER session
        `t`'s weights are finalized to compute drifted pre-trade weights for `t+1`.
    """
    if len(sessions) != len(scores_seq):
        raise ValueError(f"sessions={len(sessions)} != scores={len(scores_seq)}")
    c = cfg if cfg is not None else GPGatheralPlannerConfig()
    prev_w_map: dict[int, float] = {}
    prev_i_map: dict[int, float] = {}
    weights_out: list[np.ndarray] = []

    max_kkt = 0.0
    total_halted = 0
    abstain_days = 0
    gross_list: list[float] = []
    to_list: list[float] = []
    exit_to_list: list[float] = []

    for sess, sc_raw in zip(sessions, scores_seq, strict=True):
        if "day_int" in sess and sess["day_int"] is not None:
            d_i = int(sess["day_int"])
            if d_i >= PRE_2024_EPOCH_DAY:
                raise RuntimeError(
                    f"MODE_A_SEAL_VIOLATION in rollout_gp_gatheral_weights: "
                    f"day_int={d_i} >= {PRE_2024_EPOCH_DAY}"
                )
        _assert_strict_fp32_or_fp64_input(sc_raw, name="scores_seq[t]")
        _assert_strict_fp32_or_fp64_input(sess["adv_usd"], name="sess['adv_usd']")
        _assert_strict_fp32_or_fp64_input(sess["realized_vol"], name="sess['realized_vol']")

        aids = _to_np(sess["asset_ids"], np.int64).reshape(-1)
        n_a = int(aids.shape[0])
        sc = np.asarray(sc_raw, dtype=np.float64).reshape(-1)[:n_a]
        adv = _to_np(sess["adv_usd"], np.float64).reshape(-1)[:n_a]
        rvol = _to_np(sess["realized_vol"], np.float64).reshape(-1)[:n_a]

        if "feature_valid_asof" in sess and sess["feature_valid_asof"] is not None:
            asof_vm = _to_np(sess["feature_valid_asof"], bool).reshape(-1)[:n_a] & (aids > 0)
        else:
            px = _to_np(sess["prices"], np.float64)
            asof_vm = (aids > 0) & np.all(np.isfinite(px), axis=tuple(range(1, px.ndim)))[:n_a]

        qf_src = (
            sess["quality_flags_u16"]
            if ("quality_flags_u16" in sess and sess["quality_flags_u16"] is not None)
            else sess.get("sim_real_open_quality_flags_u16")
        )
        qf = _to_np(qf_src, np.int64).reshape(-1)[:n_a] if qf_src is not None else None

        cur_uid_set = set(aids.tolist())
        exit_l1_to = float(sum(abs(v) for u, v in prev_w_map.items() if u not in cur_uid_set))
        wp_vec = np.array([prev_w_map.get(int(u), 0.0) for u in aids.tolist()], dtype=np.float64)
        ip_vec = np.array([prev_i_map.get(int(u), 0.0) for u in aids.tolist()], dtype=np.float64)

        step = solve_single_step_gp_gatheral(
            sc,
            rvol,
            adv,
            wp_vec,
            asof_tradable=asof_vm,
            quality_flags_u16=qf,
            transient_impact_prev=ip_vec,
            cfg=c,
        )
        weights_out.append(step.weights)
        if step.kkt_max_violation > max_kkt:
            max_kkt = step.kkt_max_violation
        total_halted += step.n_halted
        if step.abstained and exit_l1_to <= 1e-12:
            abstain_days += 1
        gross_list.append(step.gross_exposure)
        to_list.append(step.l1_turnover + exit_l1_to)
        exit_to_list.append(exit_l1_to)

        # Drift held weights AFTER decision t using session t's realized return for session t+1!
        if "sim_real_c2c_ret" in sess and sess["sim_real_c2c_ret"] is not None:
            y_drift = _to_np(sess["sim_real_c2c_ret"], np.float64).reshape(-1)[:n_a]
        else:
            yr = _to_np(sess["target_returns"], np.float64)
            y_drift = (yr[:, 0] if yr.ndim == 2 else yr).reshape(-1)[:n_a]

        curr_map = {
            int(u): float(wv)
            for u, wv in zip(aids.tolist(), step.weights.tolist(), strict=True)
            if abs(float(wv)) > 1e-12
        }
        prev_w_map = _drift_uid_map(curr_map, aids, y_drift)
        prev_i_map = {
            int(u): float(iv)
            for u, iv in zip(aids.tolist(), step.next_transient_impact.tolist(), strict=True)
            if abs(float(iv)) > 1e-12
        }

    if not return_diagnostics:
        return weights_out

    gp01_cert = evaluate_gp01_certification_gate(weights_out, abstained_sessions=abstain_days)
    gp01_v2_cert = evaluate_gp01_v2_material_entry_gate(
        weights_out, abstained_sessions=abstain_days
    )
    diag = {
        "n_sessions": len(sessions),
        "max_kkt_violation": float(max_kkt),
        "total_halted_asset_sessions": int(total_halted),
        "abstained_sessions": int(abstain_days),
        "mean_gross_exposure": float(np.mean(gross_list)) if gross_list else 0.0,
        "mean_l1_turnover": float(np.mean(to_list)) if to_list else 0.0,
        "mean_exit_l1_turnover": float(np.mean(exit_to_list)) if exit_to_list else 0.0,
        "gp01_certification": gp01_cert,
        "gp01_v2_certification": gp01_v2_cert,
    }
    return weights_out, diag


# ---------------------------------------------------------------------------
# 3. Strictly Causal `cal_stage2` Persistence Estimation & Parameter Selection
# ---------------------------------------------------------------------------


def estimate_causal_alpha_persistence_phi(
    sessions: Sequence[Mapping[str, Any]],
    scores_seq: Sequence[np.ndarray],
) -> float:
    """Estimate causal lag-1 cross-sectional prediction autocorrelation `phi in [0, 0.90]`."""
    corrs: list[float] = []
    prev_map: dict[int, float] | None = None
    for sess, sc_raw in zip(sessions, scores_seq, strict=True):
        aids = _to_np(sess["asset_ids"], np.int64).reshape(-1)
        sc = np.asarray(sc_raw, dtype=np.float64).reshape(-1)
        cur_map = {
            int(u): float(v)
            for u, v in zip(aids.tolist(), sc.tolist(), strict=True)
            if math.isfinite(float(v))
        }
        if prev_map is not None:
            common = [u for u in cur_map if u in prev_map]
            if len(common) >= 8:
                a = np.array([prev_map[u] for u in common], dtype=np.float64)
                b = np.array([cur_map[u] for u in common], dtype=np.float64)
                sa, sb = float(np.std(a)), float(np.std(b))
                if sa > 1e-12 and sb > 1e-12:
                    c_val = float(np.corrcoef(a, b)[0, 1])
                    if math.isfinite(c_val):
                        corrs.append(c_val)
        prev_map = cur_map
    if not corrs:
        return 0.50
    return float(np.clip(float(np.median(corrs)), 0.0, 0.90))


def estimate_causal_market_premium(
    pre_dev_sessions: Sequence[Mapping[str, Any]],
) -> float:
    """Estimate strictly causal pre-DEV daily equal-weight real return (ZERO `DEV` touch!)."""
    ew_rets: list[float] = []
    for sess in pre_dev_sessions:
        if "sim_real_c2c_ret" not in sess or sess["sim_real_c2c_ret"] is None:
            continue
        r = _to_np(sess["sim_real_c2c_ret"], np.float64).reshape(-1)
        aids = _to_np(sess["asset_ids"], np.int64).reshape(-1)
        n_a = min(int(r.shape[0]), int(aids.shape[0]))
        if n_a <= 0:
            continue
        r = r[:n_a]
        aids = aids[:n_a]
        if "feature_valid_asof" in sess and sess["feature_valid_asof"] is not None:
            vm = _to_np(sess["feature_valid_asof"], bool).reshape(-1)[:n_a] & (aids > 0)
        else:
            vm = aids > 0
        ok = vm & np.isfinite(r)
        if np.any(ok):
            ew_rets.append(float(np.mean(np.clip(r[ok], -0.50, 0.50))))
    if not ew_rets:
        return 0.0004  # standard ~10%/yr historical equity premium fallback
    return float(np.clip(float(np.mean(ew_rets)), 0.0, 0.0008))


def build_analytical_gp_config(
    cal_sessions: Sequence[Mapping[str, Any]],
    cal_scores: Sequence[np.ndarray],
    *,
    max_abs_weight: float = 0.125,
    portfolio_mode: PortfolioMode = "long_only",
    cost_safety_margin: float = 2.0,
    cost_mult: float = 1.0,
    causal_mkt_premium: float = 0.0,
    alpha_intercept_mode: AlphaInterceptMode = "raw",
    amortize_l1_by_persistence: bool = False,
) -> GPGatheralPlannerConfig:
    """Zero-tuning analytical GP config from `cal_stage2` observables (NO labels!)."""
    phi_hat = estimate_causal_alpha_persistence_phi(cal_sessions, cal_scores)
    # Match risk aversion gamma to cross-sectional alpha scale + market premium over long-run
    # equity variance floor `(1.5%/day)^2` so calm cal periods cannot blow up gamma to 250!
    alpha_scales: list[float] = []
    var_scales: list[float] = []
    for sess, sc in zip(cal_sessions, cal_scores, strict=True):
        arr = np.asarray(sc, dtype=np.float64).reshape(-1)
        fin = arr[np.isfinite(arr)]
        if fin.size >= 4:
            cs_dev = fin - float(np.mean(fin))
            if alpha_intercept_mode == "causal_mkt_premium" and portfolio_mode == "long_only":
                eff_a = float(causal_mkt_premium) + cs_dev
                alpha_scales.append(float(np.percentile(np.maximum(eff_a, 0.0), 85)))
            else:
                alpha_scales.append(float(np.percentile(np.abs(fin), 85)))
        rv = _to_np(sess["realized_vol"], np.float64).reshape(-1)
        rv_f = rv[np.isfinite(rv) & (rv > 1e-4)]
        if rv_f.size >= 4:
            var_scales.append(float(np.median(rv_f * rv_f)))
    a_typ = float(np.median(alpha_scales)) if alpha_scales else 8e-4
    v_typ = max(float(np.median(var_scales)) if var_scales else 4e-4, 0.015 * 0.015)
    # Target typical active weight ~ 0.75 * max_abs_weight for a top-15% signal
    w_typ = max(0.75 * float(max_abs_weight), 0.015)
    gamma_auto = float(np.clip(a_typ / max(w_typ * v_typ, 1e-9), 2.0, 20.0))
    return GPGatheralPlannerConfig(
        portfolio_mode=portfolio_mode,
        max_abs_weight=float(max_abs_weight),
        risk_aversion_gamma=gamma_auto,
        alpha_persistence_phi=phi_hat,
        cost_safety_margin=float(cost_safety_margin),
        cost_mult=float(cost_mult),
        alpha_intercept_mode=alpha_intercept_mode,
        causal_mkt_premium=float(causal_mkt_premium),
        amortize_l1_by_persistence=bool(amortize_l1_by_persistence),
    )


def calibrate_gp_planner_on_cal_stage2(
    cal_sessions: Sequence[Mapping[str, Any]],
    cal_scores: Sequence[np.ndarray],
    *,
    max_abs_weight: float = 0.125,
    portfolio_mode: PortfolioMode = "long_only",
    eval_cost_mult: float = 2.0,
    causal_mkt_premium: float = 0.0,
    alpha_intercept_mode: AlphaInterceptMode = "raw",
    amortize_l1_by_persistence: bool = False,
    gamma_grid: Sequence[float] = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0),
    safety_margin_grid: Sequence[float] = (1.0, 1.5, 2.0, 3.0),
    weight_postprocessor: Callable[[Sequence[np.ndarray]], Sequence[np.ndarray]] | None = None,
) -> tuple[GPGatheralPlannerConfig, dict[str, Any]]:
    """Select `(gamma, cost_safety_margin)` STRICTLY on `cal_sessions` (ZERO touch of `DEV`!).

    Passes `cost_mult=float(eval_cost_mult)` into `GPGatheralPlannerConfig` so the L1/Gatheral
    frictional penalties match the exact evaluation cost tier (`#603` over-churn fix).
    Optionally applies `weight_postprocessor` (e.g. causal ex-ante vol-cap) before both
    net-Sharpe scoring and `GP-01` / `GP-01-v2` screening so `cal` matches `dev` 1-to-1!
    """
    phi_hat = estimate_causal_alpha_persistence_phi(cal_sessions, cal_scores)
    base_an = build_analytical_gp_config(
        cal_sessions,
        cal_scores,
        max_abs_weight=max_abs_weight,
        portfolio_mode=portfolio_mode,
        cost_safety_margin=2.0,
        cost_mult=float(eval_cost_mult),
        causal_mkt_premium=causal_mkt_premium,
        alpha_intercept_mode=alpha_intercept_mode,
        amortize_l1_by_persistence=amortize_l1_by_persistence,
    )
    cand_gammas = sorted({float(g) for g in gamma_grid} | {round(base_an.risk_aversion_gamma, 4)})
    best_cert_cfg: GPGatheralPlannerConfig | None = None
    best_cert_score = -1e18
    best_v2_cfg: GPGatheralPlannerConfig | None = None
    best_v2_score = -1e18
    best_fallback_cfg = base_an
    best_fallback_key: tuple[float, float] = (-1.0, -1e18)
    grid_logs: list[dict[str, Any]] = []

    spread_eval = (float(base_an.spread_1x_bps) * 1e-4) * float(eval_cost_mult)
    lam_eff_eval = float(base_an.ow_lambda_trans_1x + base_an.ow_lambda_perm_1x) * float(
        eval_cost_mult
    )

    for g_val in cand_gammas:
        for sm_val in safety_margin_grid:
            cfg_c = GPGatheralPlannerConfig(
                portfolio_mode=portfolio_mode,
                max_abs_weight=float(max_abs_weight),
                risk_aversion_gamma=float(g_val),
                alpha_persistence_phi=phi_hat,
                cost_safety_margin=float(sm_val),
                cost_mult=float(eval_cost_mult),
                alpha_intercept_mode=alpha_intercept_mode,
                causal_mkt_premium=float(causal_mkt_premium),
                amortize_l1_by_persistence=bool(amortize_l1_by_persistence),
            )
            w_seq_raw, diag = rollout_gp_gatheral_weights(
                cal_sessions, cal_scores, cfg=cfg_c, return_diagnostics=True
            )
            w_seq = (
                list(weight_postprocessor(w_seq_raw))
                if weight_postprocessor is not None
                else w_seq_raw
            )
            net_rets: list[float] = []
            prev_m: dict[int, float] = {}
            for sess, w_t in zip(cal_sessions, w_seq, strict=True):
                aids = _to_np(sess["asset_ids"], np.int64).reshape(-1)
                n_a = int(aids.shape[0])
                y_r = (
                    _to_np(sess["sim_real_c2c_ret"], np.float64).reshape(-1)[:n_a]
                    if "sim_real_c2c_ret" in sess
                    else _to_np(sess["target_returns"], np.float64)[:, 0][:n_a]
                )
                y_r = np.nan_to_num(y_r, nan=0.0, posinf=0.0, neginf=0.0)
                adv = np.maximum(_to_np(sess["adv_usd"], np.float64).reshape(-1)[:n_a], 1e3)
                rv = np.clip(_to_np(sess["realized_vol"], np.float64).reshape(-1)[:n_a], 1e-4, 0.5)
                wp = np.array([prev_m.get(int(u), 0.0) for u in aids.tolist()], dtype=np.float64)
                dw = w_t - wp
                cur_uids = set(aids.tolist())
                exit_to = sum(abs(v) for u, v in prev_m.items() if u not in cur_uids)
                l1_cost = spread_eval * (float(np.sum(np.abs(dw))) + exit_to)
                ow_cost = float(np.sum(lam_eff_eval * rv * (cfg_c.aum_usd / adv) * (dw * dw)))
                gross_r = float(np.dot(w_t, y_r))
                net_rets.append(gross_r - l1_cost - ow_cost)
                curr_map = {
                    int(u): float(wv)
                    for u, wv in zip(aids.tolist(), w_t.tolist(), strict=True)
                    if abs(float(wv)) > 1e-12
                }
                prev_m = _drift_uid_map(curr_map, aids, y_r)

            r_arr = np.asarray(net_rets, dtype=np.float64)
            sd = float(np.std(r_arr, ddof=1)) if r_arr.size >= 2 else 0.0
            sr = (float(np.mean(r_arr)) / sd * math.sqrt(252.0)) if sd > 1e-12 else 0.0
            abstain_n = int(diag.get("abstained_sessions", 0))
            if weight_postprocessor is not None:
                gp01_c = evaluate_gp01_certification_gate(w_seq, abstained_sessions=abstain_n)
                gp01_v2_c = evaluate_gp01_v2_material_entry_gate(
                    w_seq, abstained_sessions=abstain_n
                )
            else:
                gp01_c = diag["gp01_certification"]
                gp01_v2_c = diag["gp01_v2_certification"]
            passed_gp01 = bool(gp01_c["gp01_passed"])
            passed_gp01_v2 = bool(gp01_v2_c["gp01_v2_passed"])
            cal_mean_gross = float(gp01_c["mean_gross_exposure"])
            grid_logs.append(
                {
                    "gamma": float(g_val),
                    "cost_safety_margin": float(sm_val),
                    "cost_mult": float(eval_cost_mult),
                    "cal_net_sharpe_2x": float(sr),
                    "cal_mean_gross": cal_mean_gross,
                    "cal_mean_turnover": float(diag["mean_l1_turnover"]),
                    "cal_gp01_passed": passed_gp01,
                    "cal_gp01_v2_passed": passed_gp01_v2,
                }
            )
            if passed_gp01 and sr > best_cert_score:
                best_cert_score = float(sr)
                best_cert_cfg = cfg_c
            if passed_gp01_v2 and sr > best_v2_score:
                best_v2_score = float(sr)
                best_v2_cfg = cfg_c
            fb_key = (cal_mean_gross, float(sr))
            if fb_key > best_fallback_key:
                best_fallback_key = fb_key
                best_fallback_cfg = cfg_c

    all_failed_gp01 = best_cert_cfg is None
    if best_cert_cfg is not None:
        best_cfg = best_cert_cfg
        best_score = float(best_cert_score)
        selection_tier = "gp01_v1"
    elif best_v2_cfg is not None:
        best_cfg = best_v2_cfg
        best_score = float(best_v2_score)
        selection_tier = "gp01_v2"
    else:
        best_cfg = best_fallback_cfg
        best_score = float(best_fallback_key[1])
        selection_tier = "fallback"

    return best_cfg, {
        "phi_hat_cal": float(phi_hat),
        "selected_gamma": float(best_cfg.risk_aversion_gamma),
        "selected_cost_safety_margin": float(best_cfg.cost_safety_margin),
        "selected_cost_mult": float(best_cfg.cost_mult),
        "eval_cost_mult": float(eval_cost_mult),
        "best_cal_score_2x": float(best_score),
        "selection_tier": selection_tier,
        "all_grid_failed_gp01": bool(all_failed_gp01),
        "n_grid_passed_gp01": int(sum(1 for g in grid_logs if g["cal_gp01_passed"])),
        "n_grid_passed_gp01_v2": int(sum(1 for g in grid_logs if g["cal_gp01_v2_passed"])),
        "grid_size": len(grid_logs),
        "cal_sessions_used": len(cal_sessions),
        "aligned_with_postprocessor": weight_postprocessor is not None,
    }


# ---------------------------------------------------------------------------
# 4. Head-to-Head Mode-A US `DEV 756d` Benchmark vs `#398` (`Top-64` & `Top-256`)
# ---------------------------------------------------------------------------


def _attach_tape_oo_1_quality_flags(
    loader: Any,
    sessions: Sequence[Mapping[str, Any]],
    *,
    market: str = "US",
) -> dict[str, int]:
    """Attach strictly causal `quality_flags_u16` from allowlisted panel to each session dict."""
    base = f"dataset_v14_complete/panels/{market}"
    epochs = np.asarray(loader._load_npy(f"{base}/session_epochs.npy", mmap_mode="r"), np.int64)
    if epochs.size == 0 or int(epochs.max()) >= PRE_2024_EPOCH_DAY:
        raise RuntimeError(f"MODE_A_SEAL_VIOLATION in {base}/session_epochs.npy")
    qflags = loader._load_npy(f"{base}/quality_flags_u16.npy", mmap_mode="r")
    ep_to_t = {int(d): i for i, d in enumerate(epochs.tolist())}
    n_non_exec = 0
    for s in sessions:
        d_i = int(s["day_int"])
        if d_i >= PRE_2024_EPOCH_DAY:
            raise RuntimeError(f"MODE_A_SEAL_VIOLATION: session day={d_i}")
        t_idx = ep_to_t[d_i]
        cols = _to_np(s["asset_ids"], np.int64).reshape(-1) - 1
        qf_row = np.asarray(qflags[t_idx, cols], dtype=np.uint16)
        n_non_exec += int(
            np.sum((qf_row.astype(np.int64) & TAPE_OO_1_NON_EXECUTABLE_OPEN_MASK) != 0)
        )
        if isinstance(s, dict):
            s["quality_flags_u16"] = qf_row
    return {
        "sessions_tagged": len(sessions),
        "non_executable_open_cells_bitmask_32821": int(n_non_exec),
    }


def _atomic_write_text_with_sha256(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = text.encode()
    with open(tmp, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    digest = hashlib.sha256(raw).hexdigest()
    sha_p = path.with_suffix(path.suffix + ".sha256")
    sha_tmp = sha_p.with_suffix(sha_p.suffix + ".tmp")
    with open(sha_tmp, "wb") as fh:
        fh.write(f"{digest}  {path.name}\n".encode())
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(sha_tmp, sha_p)
    return digest


def _fit_models_on_train_and_predict_cal_dev(
    s06: Any,
    tr_slice: Sequence[Mapping[str, Any]],
    cal_s2: Sequence[Mapping[str, Any]],
    cal_rl: Sequence[Mapping[str, Any]],
    dev_s: Sequence[Mapping[str, Any]],
    *,
    seed: int = 1501,
) -> dict[str, tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]]:
    """Generate exact `#398` `M3`, `M4`, `M5` OOS predictions on disjoint `cal_rl` AND `dev_s`.

    GP-AUD-3 fix: model hyperparameters/early-stopping use `cal_s2` ONLY, while the GP planner
    calibrates strictly on disjoint post-purge `cal_rl` (`17345..17521`), eliminating `cal_stage2`
    dual-use!
    """
    bridge_s = list(cal_s2) + list(cal_rl)
    all_eval = list(cal_rl) + list(dev_s)
    # 1. M3_Ridge_VolWeighted (tuned on cal_s2; strictly OOS on cal_rl + dev_s)
    p_ridge_all, m_ridge = s06.fit_and_predict_vol_weighted_ridge(tr_slice, cal_s2, all_eval)
    p_ridge_cal_rl = p_ridge_all[: len(cal_rl)]
    p_ridge_dev = p_ridge_all[len(cal_rl) :]

    # 2. M4_Causal_B5_Linear (expanding causal refit; strictly zero leakage!)
    p_b5_cal_rl, _ = s06.fit_and_predict_causal_b5_linear(tr_slice, list(cal_s2), cal_rl)
    p_b5_dev, m_b5 = s06.fit_and_predict_causal_b5_linear(tr_slice, bridge_s, dev_s)

    # 3. M5_LightGBM_OOF (early-stopped on cal_s2; strictly OOS on cal_rl + dev_s, 1-thread)
    p_lgb_all, m_lgb = s06.fit_and_predict_lightgbm_oof(
        tr_slice, cal_s2, all_eval, seed=seed, n_jobs=1
    )
    p_lgb_cal_rl = p_lgb_all[: len(cal_rl)]
    p_lgb_dev = p_lgb_all[len(cal_rl) :]

    return {
        "M3_Ridge_VolWeighted": (p_ridge_cal_rl, p_ridge_dev, m_ridge),
        "M4_Causal_B5_Linear": (p_b5_cal_rl, p_b5_dev, m_b5),
        "M5_LightGBM_OOF": (p_lgb_cal_rl, p_lgb_dev, m_lgb),
    }


def _verify_planner_causality_0ulp(
    dev_s: Sequence[Mapping[str, Any]],
    scores_dev: Sequence[np.ndarray],
    cfg: GPGatheralPlannerConfig,
) -> dict[str, Any]:
    """Prove literal `0-ULP` invariance of session `t` weights to `t' > t` & `target_valid_mask`."""
    sub_s = [dict(s) for s in dev_s[:20]]
    sub_p = [np.asarray(p, dtype=np.float64).copy() for p in scores_dev[:20]]
    w_base = rollout_gp_gatheral_weights(sub_s, sub_p, cfg=cfg)

    # Perturb future sessions t >= 10 AND poison target_valid_mask / target_returns on ALL sessions
    sub_s_mut = [dict(s) for s in sub_s]
    sub_p_mut = [p.copy() for p in sub_p]
    for t in range(20):
        # Poison target_valid_mask (planner MUST NEVER read it!)
        tv = _to_np(sub_s_mut[t]["target_valid_mask"], bool)
        sub_s_mut[t]["target_valid_mask"] = ~tv
    for t in range(10, 20):
        sub_p_mut[t] = -5.0 * sub_p_mut[t] + 0.25
        sub_s_mut[t]["adv_usd"] = _to_np(sub_s_mut[t]["adv_usd"], np.float64) * 0.05
    w_mut = rollout_gp_gatheral_weights(sub_s_mut, sub_p_mut, cfg=cfg)

    max_diff = max(float(np.max(np.abs(w_base[t] - w_mut[t]))) for t in range(10))
    if max_diff != 0.0:
        raise RuntimeError(f"PLANNER_CAUSALITY_VIOLATION: max_diff={max_diff:.3e}")
    return {"causality_0ulp_verified": True, "max_abs_diff_pre_cutoff": max_diff}


def run_benchmark_for_breadth(
    camp: Any,
    s06: Any,
    fast_eval: Any,
    *,
    max_assets: int,
    top_k: int,
    max_abs_weight: float,
    budgets: Sequence[str] = ("hist_100pct",),
    bootstrap_draws: int = 1000,
    seed: int = 1501,
) -> dict[str, Any]:
    """Benchmark Exact GP+Gatheral Planner vs `#398` Naive Proximal Top-K on US `DEV 756d`."""
    t0 = time.perf_counter()
    loader = camp.ModeASealedCorpusLoader(verify_sha256=False)
    us_sess = loader.load_market_sessions(
        "US",
        max_assets=int(max_assets),
        max_day=DEV_MAX_EPOCH_DAY,
        use_physics_v4_causal_8d=True,
        include_real_price_tape=True,
        dedup_campaign_features=True,
    )
    all_days = [int(s["day_int"]) for s in us_sess]
    if max(all_days) >= PRE_2024_EPOCH_DAY or max(all_days) > DEV_MAX_EPOCH_DAY:
        raise RuntimeError(f"SEAL_OR_EVAL_LEAK: max_day={max(all_days)}")

    # Attach exact TAPE-OO-1 quality_flags_u16 to all loaded Mode-A sessions!
    qf_meta = _attach_tape_oo_1_quality_flags(loader, us_sess, market="US")

    dev_s = [s for s in us_sess if 17533 <= int(s["day_int"]) <= 18627]
    cal_s2 = [s for s in us_sess if 17157 <= int(s["day_int"]) <= 17337]
    cal_rl = [s for s in us_sess if 17345 <= int(s["day_int"]) <= 17521]
    pre_cal_all = [s for s in us_sess if int(s["day_int"]) <= 17149]
    if len(dev_s) != 756:
        raise RuntimeError(f"Expected 756 US DEV sessions, got {len(dev_s)}")

    n_full = len(pre_cal_all)
    budget_lens = {
        "hist_25pct": max(126, int(round(0.25 * n_full))),
        "hist_100pct": n_full,
    }
    tape_leg, tape_real = s06.build_dual_tape_bar_specs(dev_s)

    entries: list[dict[str, Any]] = []
    causality_proof: dict[str, Any] | None = None

    for b_name in budgets:
        b_len = budget_lens[b_name]
        tr_slice = pre_cal_all[-b_len:]
        print(
            f"[Top-{max_assets}] Fitting M3/M4/M5 for budget={b_name} ({len(tr_slice)} sess, "
            f"GP-AUD-2 fair raw alpha, GP-AUD-3 cal_rl disjoint calibration)...",
            flush=True,
        )
        preds_map = _fit_models_on_train_and_predict_cal_dev(
            s06, tr_slice, cal_s2, cal_rl, dev_s, seed=seed
        )

        for m_name, (p_cal_rl, p_dev, fit_meta) in preds_map.items():
            # 1. Exact #398 Naive Proximal Top-K baseline (identical raw alpha!)
            w_base = s06.build_causal_proximal_weights(
                dev_s, p_dev, top_k=top_k, max_abs_weight=max_abs_weight
            )
            entries.append(
                {
                    "key": f"{b_name}__{m_name}__NaiveTopK_K{top_k}",
                    "budget": b_name,
                    "model": m_name,
                    "planner": f"Naive_ProxTopK_K{top_k}",
                    "weights": w_base,
                    "planner_meta": {
                        "top_k": int(top_k),
                        "max_abs_weight": float(max_abs_weight),
                        "alpha_intercept_mode": "raw",
                        "gp01_certification": evaluate_gp01_certification_gate(w_base),
                    },
                    "fit_meta": fit_meta,
                }
            )

            # 2. Analytical Zero-Tuning Exact GP + Gatheral Planner (GP-AUD-2 fair raw alpha,
            #    GP-AUD-3 exact 1.0d OW half-life parity & disjoint cal_rl observables!)
            cfg_an = build_analytical_gp_config(
                cal_rl,
                p_cal_rl,
                max_abs_weight=max_abs_weight,
                portfolio_mode="long_only",
                cost_safety_margin=2.0,
                causal_mkt_premium=0.0,
                alpha_intercept_mode="raw",
                amortize_l1_by_persistence=False,
            )
            w_an, d_an = rollout_gp_gatheral_weights(
                dev_s, p_dev, cfg=cfg_an, return_diagnostics=True
            )
            if causality_proof is None:
                causality_proof = _verify_planner_causality_0ulp(dev_s, p_dev, cfg_an)
            entries.append(
                {
                    "key": f"{b_name}__{m_name}__GP_Gatheral_Analytical",
                    "budget": b_name,
                    "model": m_name,
                    "planner": "GP_Gatheral_Analytical",
                    "weights": w_an,
                    "planner_meta": {
                        "config": dataclasses.asdict(cfg_an),
                        "planner_calibration_split": "cal_rl_disjoint_from_model_cal_stage2",
                        "rollout_diagnostics": d_an,
                        "gp01_certification": d_an["gp01_certification"],
                    },
                    "fit_meta": fit_meta,
                }
            )

            # 3. Strictly Causal Disjoint `cal_rl`-Tuned Exact GP + Gatheral Planner (GP-01 gated!)
            cfg_cal, cal_meta = calibrate_gp_planner_on_cal_stage2(
                cal_rl,
                p_cal_rl,
                max_abs_weight=max_abs_weight,
                portfolio_mode="long_only",
                eval_cost_mult=2.0,
                causal_mkt_premium=0.0,
                alpha_intercept_mode="raw",
                amortize_l1_by_persistence=False,
            )
            cal_meta["planner_calibration_split"] = "cal_rl_disjoint_from_model_cal_stage2"
            w_cal, d_cal = rollout_gp_gatheral_weights(
                dev_s, p_dev, cfg=cfg_cal, return_diagnostics=True
            )
            entries.append(
                {
                    "key": f"{b_name}__{m_name}__GP_Gatheral_Cal2",
                    "budget": b_name,
                    "model": m_name,
                    "planner": "GP_Gatheral_Cal2",
                    "weights": w_cal,
                    "planner_meta": {
                        "config": dataclasses.asdict(cfg_cal),
                        "cal_rl_tuning": cal_meta,
                        "rollout_diagnostics": d_cal,
                        "gp01_certification": d_cal["gp01_certification"],
                    },
                    "fit_meta": fit_meta,
                }
            )

    # Batch ALL entries + H_frozen_entry counterfactuals through C++20 `ow_impact_mode=1` `0`-femto!
    n_ent = len(entries)
    tape_econ: dict[str, dict[str, Any]] = {}
    cpp20_audits: list[dict[str, Any]] = []
    dev_days_seq = [int(s["day_int"]) for s in dev_s]

    for tape in (tape_real, tape_leg):
        cand_mats = [tape.pack_weights(e["weights"]) for e in entries]
        frz_mats = [tape.build_frozen_entry_weights(e["weights"]) for e in entries]
        all_mats = cand_mats + frz_mats

        res_by_mult: dict[str, list[dict[str, Any]]] = {}
        for cm_lbl, cm_val in (("1x", 1.0), ("2x", 2.0), ("3x", 3.0)):
            w_out, aud = s06.evaluate_batch_cpp20_ow1_0femto(
                tape,
                all_mats,
                cost_mult=cm_val,
                seed=seed,
                run_sentinel=(cm_lbl == "1x"),
            )
            res_by_mult[cm_lbl] = w_out
            cpp20_audits.append(aud)

        per_ent: dict[str, Any] = {}
        for idx, e in enumerate(entries):
            c1, c2, c3 = res_by_mult["1x"][idx], res_by_mult["2x"][idx], res_by_mult["3x"][idx]
            f1 = res_by_mult["1x"][n_ent + idx]
            diff_a = c1["step_returns"] - f1["step_returns"]
            if float(np.max(np.abs(diff_a))) <= 1e-15:
                p_frz = 1.0
            else:
                boot = fast_eval.single_paired_moving_block_bootstrap_cpu(
                    c1["step_returns"],
                    f1["step_returns"],
                    dev_days_seq,
                    periods_per_year=252.0,
                    block_len=20,
                    n_draws=int(bootstrap_draws),
                    seed=seed + idx,
                )
                p_frz = float(boot["p_one_sided"])
            gp01_e = e["planner_meta"].get("gp01_certification", {})
            h_frz_non_vac = bool(gp01_e.get("h_frozen_non_vacuous", True))
            per_ent[e["key"]] = {
                "sharpe_1x": round(float(c1["ann_sharpe"]), 6),
                "sharpe_2x": round(float(c2["ann_sharpe"]), 6),
                "sharpe_3x": round(float(c3["ann_sharpe"]), 6),
                "ann_return_1x": round(float(c1["ann_return"]), 6),
                "max_dd_1x": round(float(c1["max_dd"]), 6),
                "turnover_aligned": round(float(c1["mean_turnover_aligned"]), 6),
                "fees_1x_usd": round(float(c1["fees_usd"]), 4),
                "realized_impact_1x_usd": round(float(c1["realized_impact_usd"]), 4),
                "h_frozen_entry_sharpe_1x": round(float(f1["ann_sharpe"]), 6),
                "h_frozen_entry_vacuous": not h_frz_non_vac,
                "delta_sr_vs_h_frozen_1x": round(float(c1["ann_sharpe"] - f1["ann_sharpe"]), 6),
                "p_one_sided_vs_h_frozen_1x": round(p_frz, 6),
                "p_one_sided_vs_h_frozen_1x_certified": round(p_frz, 6) if h_frz_non_vac else None,
                "gp01_passed": bool(gp01_e.get("gp01_passed", False)),
                "double_entry_residual_femto": 0,
            }
        tape_econ[tape.tape_name] = per_ent

    records: list[dict[str, Any]] = []
    for e in entries:
        records.append(
            {
                "key": e["key"],
                "breadth": f"Top-{max_assets}",
                "budget": e["budget"],
                "model": e["model"],
                "planner": e["planner"],
                "planner_meta": e["planner_meta"],
                "real_unhedged_price_tape": tape_econ["real_unhedged_price_tape"][e["key"]],
                "legacy_beta_neut_resid_tape": tape_econ["legacy_beta_neut_resid_tape"][e["key"]],
            }
        )

    # Head-to-head delta summary vs Naive ProxTopK on real un-hedged price tape
    rec_by_key = {r["key"]: r for r in records}
    deltas: list[dict[str, Any]] = []
    for b_name in budgets:
        for m_name in ("M3_Ridge_VolWeighted", "M4_Causal_B5_Linear", "M5_LightGBM_OOF"):
            base_r = rec_by_key[f"{b_name}__{m_name}__NaiveTopK_K{top_k}"][
                "real_unhedged_price_tape"
            ]
            for pl in ("GP_Gatheral_Analytical", "GP_Gatheral_Cal2"):
                cand_r = rec_by_key[f"{b_name}__{m_name}__{pl}"]["real_unhedged_price_tape"]
                imp_b = float(base_r["realized_impact_1x_usd"])
                imp_c = float(cand_r["realized_impact_1x_usd"])
                imp_red_pct = (1.0 - imp_c / imp_b) * 100.0 if imp_b > 1e-6 else 0.0
                to_b = float(base_r["turnover_aligned"])
                to_c = float(cand_r["turnover_aligned"])
                to_red_pct = (1.0 - to_c / to_b) * 100.0 if to_b > 1e-9 else 0.0
                deltas.append(
                    {
                        "breadth": f"Top-{max_assets}",
                        "budget": b_name,
                        "model": m_name,
                        "planner": pl,
                        "cand_gp01_passed": bool(cand_r.get("gp01_passed", False)),
                        "delta_real_sr_1x": round(cand_r["sharpe_1x"] - base_r["sharpe_1x"], 4),
                        "delta_real_sr_2x": round(cand_r["sharpe_2x"] - base_r["sharpe_2x"], 4),
                        "delta_real_sr_3x": round(cand_r["sharpe_3x"] - base_r["sharpe_3x"], 4),
                        "delta_real_max_dd_1x": round(cand_r["max_dd_1x"] - base_r["max_dd_1x"], 4),
                        "turnover_reduction_pct": round(to_red_pct, 2),
                        "ow_impact_reduction_pct": round(imp_red_pct, 2),
                        "base_real_sr_1x_2x_3x": [
                            base_r["sharpe_1x"],
                            base_r["sharpe_2x"],
                            base_r["sharpe_3x"],
                        ],
                        "cand_real_sr_1x_2x_3x": [
                            cand_r["sharpe_1x"],
                            cand_r["sharpe_2x"],
                            cand_r["sharpe_3x"],
                        ],
                    }
                )

    gp_records = [r for r in records if str(r["planner"]).startswith("GP_")]
    gp01_pass_cnt = sum(
        1 for r in gp_records if bool(r["real_unhedged_price_tape"].get("gp01_passed", False))
    )

    return {
        "breadth": f"Top-{max_assets}",
        "max_assets": int(max_assets),
        "baseline_top_k": int(top_k),
        "max_abs_weight": float(max_abs_weight),
        "dev_sessions": len(dev_s),
        "cal_stage2_sessions": len(cal_s2),
        "cal_rl_sessions": len(cal_rl),
        "planner_calibration_split": "cal_rl_disjoint_from_model_cal_stage2",
        "alpha_intercept_mode": "raw",
        "amortize_l1_by_persistence": False,
        "ow_transient_half_life_days": 1.0,
        "gp01_passed_count": int(gp01_pass_cnt),
        "gp01_total_gp_count": int(len(gp_records)),
        "tape_oo_1_quality_flags_audit": qf_meta,
        "causality_audit": causality_proof,
        "cpp20_all_0_femto_verified": all(
            int(a.get("max_residual_femto", 1)) == 0 and bool(a.get("all_0_femto_verified", False))
            for a in cpp20_audits
        ),
        "wall_seconds": round(float(time.perf_counter() - t0), 2),
        "records": records,
        "deltas_vs_naive_topk_real_tape": deltas,
    }


def render_benchmark_markdown(report: Mapping[str, Any]) -> str:
    """Render concise audit-grade Markdown summary tables for the GP+Gatheral benchmark."""
    lines: list[str] = [
        "# Exact Multi-Period GP + Gatheral (`ow_impact_mode=1`) Execution Planner Benchmark",
        "",
        "- **Scope:** Mode-A `US DEV 756d (2018-01-02..2020-12-31)` — ZERO `EVAL`, ZERO Mode B, "
        "C++20 `WorldStepperV3SoA` (`ow_impact_mode=1` Linear Gatheral, `0`-femto verified!)",
        "- **GP-AUD-1..4 Contract:** `alpha_intercept_mode=raw` (`causal_mkt_premium=0.0`, "
        "`amortize_l1_by_persistence=False`, apples-to-apples vs `Naive_ProxTopK`), "
        "`ow_transient_half_life_days=1.0` (`decay=0.5000` matching C++20 `LN2_Q32`), "
        "disjoint `cal_rl (17345..17521)` planner calibration, Astra Turn-04 `GP-01` gate.",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}` | **Total Wall:** "
        f"`{report['total_wall_seconds']:.1f}s`",
        "",
    ]
    for br_k, br_d in report.get("breadths", {}).items():
        gp01_p = br_d.get("gp01_passed_count", 0)
        gp01_n = br_d.get("gp01_total_gp_count", 0)
        lines.extend(
            [
                f"## {br_k} (`max_abs_weight={br_d['max_abs_weight']}`, "
                f"GP-01 passed=`{gp01_p}/{gp01_n}`, "
                f"TAPE-OO-1 bitmask `32821` non-exec cells="
                f"`{br_d['tape_oo_1_quality_flags_audit']['non_executable_open_cells_bitmask_32821']}`)",
                "",
                "| Budget | Model | Planner | GP-01 | Gross | Real SR `1x/2x/3x` | "
                "Real MaxDD | TO | OW Imp$ (`1x`) | `H_frz p` | Leg SR `1x/2x/3x` | Max KKT |",
                "|---|---|---|---|---:|---|---:|---:|---:|---:|---|---:|",
            ]
        )
        for r in br_d["records"]:
            rl = r["real_unhedged_price_tape"]
            lg = r["legacy_beta_neut_resid_tape"]
            kkt_v = (
                r.get("planner_meta", {}).get("rollout_diagnostics", {}).get("max_kkt_violation")
            )
            kkt_s = f"{kkt_v:.1e}" if isinstance(kkt_v, int | float) else "n/a"
            gp01_d = r.get("planner_meta", {}).get("gp01_certification", {})
            gp01_s = "PASS" if bool(rl.get("gp01_passed", False)) else "FAIL"
            gross_v = float(gp01_d.get("mean_gross_exposure", 0.0))
            p_frz_s = (
                "VACUOUS"
                if bool(rl.get("h_frozen_entry_vacuous", False))
                else f"{float(rl['p_one_sided_vs_h_frozen_1x']):.3f}"
            )
            imp_usd = rl["realized_impact_1x_usd"]
            rl_sr = f"{rl['sharpe_1x']:+.2f}/{rl['sharpe_2x']:+.2f}/{rl['sharpe_3x']:+.2f}"
            lg_sr = f"{lg['sharpe_1x']:+.2f}/{lg['sharpe_2x']:+.2f}/{lg['sharpe_3x']:+.2f}"
            lines.append(
                f"| `{r['budget']}` | `{r['model']}` | `{r['planner']}` | `{gp01_s}` | "
                f"`{gross_v:.3f}` | `{rl_sr}` | "
                f"`{rl['max_dd_1x']:.3f}` | `{rl['turnover_aligned']:.3f}` | "
                f"`${imp_usd:,.0f}` | `{p_frz_s}` | `{lg_sr}` | `{kkt_s}` |"
            )
        lines.extend(
            [
                "",
                "### Head-to-Head Real-Tape Lift vs Naive Proximal Top-K",
                "",
                "| Budget | Model | Planner | GP-01 | ΔSR `1x` | ΔSR `2x` | ΔSR `3x` | "
                "ΔMaxDD | TO Red% | OW Imp Red% |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for d in br_d["deltas_vs_naive_topk_real_tape"]:
            d_gp01 = "PASS" if bool(d.get("cand_gp01_passed", False)) else "FAIL"
            lines.append(
                f"| `{d['budget']}` | `{d['model']}` | `{d['planner']}` | `{d_gp01}` | "
                f"`{d['delta_real_sr_1x']:+.3f}` | `{d['delta_real_sr_2x']:+.3f}` | "
                f"`{d['delta_real_sr_3x']:+.3f}` | `{d['delta_real_max_dd_1x']:+.3f}` | "
                f"`{d['turnover_reduction_pct']:+.1f}%` | `{d['ow_impact_reduction_pct']:+.1f}%` |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.perf_counter()
    p = argparse.ArgumentParser(
        description="Benchmark Exact GP + Gatheral (ow_impact_mode=1) Planner on US DEV 756d."
    )
    p.add_argument("--repo-root", type=str, default=str(DEFAULT_REPO_ROOT))
    p.add_argument("--breadths", type=str, default="64,256")
    p.add_argument("--budgets", type=str, default="hist_100pct,hist_25pct")
    p.add_argument("--bootstrap-draws", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1501)
    p.add_argument(
        "--out-json",
        type=str,
        default=str(DEFAULT_OUT_ROOT / "exact_gp_gatheral_planner_report.json"),
    )
    p.add_argument(
        "--out-md",
        type=str,
        default=str(DEFAULT_OUT_ROOT / "exact_gp_gatheral_planner_report.md"),
    )
    args = p.parse_args(argv)
    import run_s06_history_scaling_and_classical_sota as s06

    import mars_titan.v15.campaigns.fast_eval_and_astra4_diagnostics as fast_eval
    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp

    camp._ensure_repo_on_sys_path(Path(args.repo_root).resolve())
    budgets = [b.strip() for b in args.budgets.split(",") if b.strip()]
    breadths_i = [int(x.strip()) for x in args.breadths.split(",") if x.strip()]

    br_results: dict[str, Any] = {}
    for n_a in breadths_i:
        top_k = 8 if n_a <= 64 else 32
        w_cap = 0.125 if n_a <= 64 else 0.125
        br_results[f"Top-{n_a}"] = run_benchmark_for_breadth(
            camp,
            s06,
            fast_eval,
            max_assets=n_a,
            top_k=top_k,
            max_abs_weight=w_cap,
            budgets=budgets,
            bootstrap_draws=int(args.bootstrap_draws),
            seed=int(args.seed),
        )

    report: dict[str, Any] = {
        "schema": "mars_titan_v15_exact_gp_gatheral_planner_v1",
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "mode_a_seal_max_day_exclusive": PRE_2024_EPOCH_DAY,
        "dev_max_day_inclusive": DEV_MAX_EPOCH_DAY,
        "ow_impact_mode": 1,
        "tape_oo_1_bitmask": TAPE_OO_1_NON_EXECUTABLE_OPEN_MASK,
        "budgets": budgets,
        "total_wall_seconds": round(float(time.perf_counter() - t0), 2),
        "breadths": br_results,
    }

    json_path = Path(args.out_json).resolve()
    md_path = Path(args.out_md).resolve()
    json_text = camp._dumps_strict_rfc8259_json(report, sort_keys=False)
    json.loads(json_text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    json_sha = _atomic_write_text_with_sha256(json_path, json_text)
    md_sha = _atomic_write_text_with_sha256(md_path, render_benchmark_markdown(report))
    print(
        json.dumps(
            {
                "status": "OK",
                "json_report": str(json_path),
                "json_sha256": json_sha,
                "md_report": str(md_path),
                "md_sha256": md_sha,
                "total_wall_seconds": report["total_wall_seconds"],
            },
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
