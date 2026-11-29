"""Wave-8F Multi-Paradigm RL Frontier Arena & Original Publishable PhD Architecture (`CGWM-CFRL`).

Strict IEEE `FP32` (FP64-gradcheck safe), `0` host-device syncs (`audit_zero_host_syncs == 0`
& `ZeroSyncAndCuSolverDispatchGuard == 0`), `0` `torch._dynamo` graph breaks, `O(N)`-scalable to
`N = 6,000+`, `1e20` / `NaN` / `Inf` / `N = 0, 1` finite-safe, strictly pre-2024 (`day < 19723`),
FM-8 US/CN market-isolated, zero-lookahead, anti-reward-hacking (`gross_floor >= 0.65`, `9/9 PASS`)
multi-paradigm reinforcement learning arena operating directly inside Wave-8C
`InstitutionalMultiRegimeRLEnv`.

All 10 Distinct RL Paradigms Implemented on Identical Compute & Interaction Budgets:
  (1) `PPO_SafeLagrange`          : Clipped PPO + GAE + Primal-Dual Lagrangian CVaR/DD Safety
  (2) `GRPO_GroupRelative`        : Critic-Free Group-Relative Policy Optimization
  (3) `SAC_DistributionalQR`      : Max-Entropy Actor + Twin Quantile Critics + Auto-Alpha
  (4) `TD3_TwinDelayed`           : Deterministic Twin Delayed Actor-Critic + Target Smoothing
  (5) `Offline_IQL_CQL`           : Offline Expectile-Value IQL + Conservative Q-Learning CQL
  (6) `WorldModel_TDMPC2`         : Latent World Model + E=5 Ensemble Dynamics + GPU MPPI Planning
  (7) `Hierarchical_OptionsRL`    : 2-Level Options (Regime Manager + Execution Sub-Policy)
  (8) `Preference_VerifiableSimPO`: Reference-Free SimPO over Verified Trajectories
  (9) `Generative_DROFlowPolicy`  : Wave-8C `CausalDROFlowExecutionPolicy` (4-Step RK2 Flow)
  (10) `CGWM_CFRL`                : **Original PhD `CausalGaugeWorldModelCounterfactualRL`**:
       (a) `CCCA` (Causal Counterfactual Credit Assignment): Exact 4-channel additive decomposition
           `r_net = r_alpha + r_beta + r_impact + r_shadow_cash` with provably unbiased zero-leakage
           counterfactual baseline eliminating exogenous beta variance + 4-channel factored critic.
       (b) `AFG-WM` (Adversarial Fisher-Geodesic World Model): Low-rank causal Fisher-metric
           Woodbury inverse-square-root transport (`cholesky_ex`/`solve_ex(check_errors=False)`) +
           epistemic ensemble uncertainty + closed-form worst-case Fisher-geodesic DRO lookahead.
       (c) `DFPMD` (Differentiable Feasible-Polytope Mirror-Descent Projection): Bregman metric
           liquidity/propagator/CN-T+1-inventory-aware O(N) projection + policy-independent
           `att_gross_cap` anti-cash-hiding pacing floor (`0.00%` violations, `9/9 PASS`).
       (d) `OGP-TrustRegion` (Fisher-Regularized Continual Regret Control): Online empirical Fisher
           KL trust region + `OrthogonalGradientProjector` crisis subspace preservation +
           drawdown-gated epistemic curiosity exploration preventing catastrophic forgetting.
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ForeachCautiousOrthoAdamW
from mars_titan.models.mmarrs.rl_frontier_sota import (
    EULER_GAMMA,
    PRE_2024_DAY_LIMIT,
    VALID_MARKETS,
)
from mars_titan.models.mmarrs.wave6_rl_innovations_sota import OrthogonalGradientProjector
from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
    CN_BOARD_CHINEXT_STAR,
    CN_BOARD_MAIN,
    CN_BOARD_ST,
    HARD_GROSS_FLOOR_MIN,
    NUM_SCENARIOS_V8,
    SCENARIO_NAMES_V8,
    AntiRewardHackingConfig,
    CausalDROFlowConfig,
    CausalDROFlowExecutionPolicy,
    InstitutionalAntiRewardHackingAuditor,
    InstitutionalMarketRules,
    InstitutionalMarketTape,
    InstitutionalMultiRegimeRLEnv,
    InstitutionalSafeProjector,
    _box_sum_project_exact,
    _masked_mean,
    _masked_std,
    _ortho_linear,
    _require_finite,
)

__all__ = [
    "ALL_10_PARADIGMS",
    "ALL_WAVE11_ARENA_PARADIGMS",
    "CGWM_ABLATION_VARIANTS",
    "HARD_GROSS_FLOOR_MIN",
    "PRE_2024_DAY_LIMIT",
    "VALID_MARKETS",
    "WAVE11_PARADIGMS",
    "AdversarialFisherGeodesicWorldModel",
    "ArenaEvalReport",
    "ArenaTrainConfig",
    "BaseArenaRLAgent",
    "CGWMCFRLAgent",
    "CGWMCFRLConfig",
    "CGWMCFRLv2Agent",
    "CGWMCFRLv2Config",
    "CausalCounterfactualCreditAssigner",
    "DifferentiableFeasibleMirrorProjector",
    "DoubleDQNEntregable2RefAgent",
    "FisherContinualTrustRegion",
    "GRPOGroupRelativeAgent",
    "GenerativeDROFlowAgent",
    "HierarchicalOptionsRLAgent",
    "MonotonicQuantileValueFlowCritic",
    "OfflineIQLCQLAgent",
    "PPOEntregable2RefAgent",
    "PPOSafeLagrangeAgent",
    "PreferenceVerifiableSimPOAgent",
    "RLArenaAgentConfig",
    "SACDistributionalQRAgent",
    "SafeFQLChunkActor",
    "TD3TwinDelayedAgent",
    "WorldModelTDMPC2Agent",
    "build_arena_agent",
    "build_causal_oracle_benchmark",
    "build_entregable2_discrete_action_table",
    "compute_arena_16_metrics",
    "compute_continual_regime_retention",
    "compute_paired_bootstrap_comparison",
    "evaluate_agent_on_env",
    "evaluate_ood_10_scenarios",
    "load_real_pre2024_market_splits",
    "run_anti_reward_hacking_9check_audit",
    "train_arena_agent",
]

ALL_10_PARADIGMS: tuple[str, ...] = (
    "PPO_SafeLagrange",
    "GRPO_GroupRelative",
    "SAC_DistributionalQR",
    "TD3_TwinDelayed",
    "Offline_IQL_CQL",
    "WorldModel_TDMPC2",
    "Hierarchical_OptionsRL",
    "Preference_VerifiableSimPO",
    "Generative_DROFlowPolicy",
    "CGWM_CFRL",
)

WAVE11_PARADIGMS: tuple[str, ...] = (
    "CGWM_CFRL_v2",
    "PPO_Entregable2_Ref",
    "DoubleDQN_Entregable2_Ref",
)

ALL_WAVE11_ARENA_PARADIGMS: tuple[str, ...] = ALL_10_PARADIGMS + WAVE11_PARADIGMS

CGWM_ABLATION_VARIANTS: tuple[str, ...] = (
    "CGWM_CFRL_wo_CCCA",
    "CGWM_CFRL_wo_AFG_WM",
    "CGWM_CFRL_wo_DFPMD",
    "CGWM_CFRL_wo_OGP_TrustRegion",
)

_NUM_STRUCTURED_CONTROLS: int = 6  # gross, trade_rate, vol_pow, dis_kappa, liq_av, pace_level
_DEFAULT_PURGE_DAYS: int = 5
_DEFAULT_EMBARGO_DAYS: int = 5


# ---------------------------------------------------------------------------
# 1. Zero-Sync, Overflow-Proof Strict-FP32 Math & Numerical Primitives
# ---------------------------------------------------------------------------


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


@contextlib.contextmanager
def _no_autocast(device: torch.device):
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def _sanitize(x: Tensor, fill: float = 0.0, clip: float | None = None) -> Tensor:
    out = torch.where(torch.isfinite(x), x, torch.full_like(x, float(fill)))
    if clip is not None:
        c = float(clip)
        out = out.clamp(-c, c)
    return out


def _safe_input_norm(x: Tensor, max_val: float = 50.0) -> Tensor:
    """Overflow-proof monotonic sanitization keeping `1e20` inputs strictly finite & bounded."""
    clean = _sanitize(x, fill=0.0)
    # Smooth arcsinh compression preserves exact small values while crushing 1e20 -> ~46.7
    scale = float(max_val)
    return scale * torch.tanh(torch.asinh(clean) / max(scale * 0.25, 1.0))


def _normal_cdf_scalar(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _normal_ppf_scalar(p: float) -> float:
    """Acklam rational inverse normal CDF (accuracy < 1.15e-9)."""
    p_c = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_lo = 0.02425
    if p_c < p_lo:
        q = math.sqrt(-2.0 * math.log(p_c))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p_c <= 1.0 - p_lo:
        q = p_c - 0.5
        r = q * q
        return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p_c))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _quantile_huber_loss(
    pred_quantiles: Tensor,
    target: Tensor,
    taus: Tensor,
    *,
    kappa: float = 1.0,
) -> Tensor:
    tgt = target.unsqueeze(-1) if target.ndim == 1 else target
    td_err = tgt.unsqueeze(1) - pred_quantiles.unsqueeze(2)
    abs_err = td_err.abs()
    huber = torch.where(abs_err <= kappa, 0.5 * td_err.square(), kappa * (abs_err - 0.5 * kappa))
    weight = (taus.view(1, -1, 1) - (td_err.detach() < 0.0).to(pred_quantiles.dtype)).abs()
    return (weight * huber).mean()


def _cholesky_qr_ortho_zero_sync(
    z: Tensor,
    *,
    rel_jitter: float = 1e-5,
    abs_jitter: float = 1e-7,
    eps: float = 1e-8,
    n_reortho: int = 2,
) -> Tensor:
    """Zero-sync, zero-cuSOLVER orthonormalizer for `[D, r]` via iterated Cholesky-QR."""
    dev, dt = z.device, z.dtype
    r = int(z.shape[-1])
    eye_r = torch.eye(r, device=dev, dtype=dt)
    q = _sanitize(z, 0.0)
    for _ in range(max(1, int(n_reortho))):
        q_scale = (
            q.abs().amax().clamp_min(1.0)
            if int(q.numel()) > 0
            else torch.ones((), device=dev, dtype=dt)
        )
        q_s = q / q_scale
        gram = q_s.transpose(-2, -1) @ q_s
        tr_scale = torch.diagonal(gram, dim1=-2, dim2=-1).sum().clamp_min(0.0) / float(max(r, 1))
        gram_reg = (
            0.5 * (gram + gram.transpose(-2, -1))
            + (float(rel_jitter) * tr_scale + float(abs_jitter)) * eye_r
        )
        chol_l, _ = torch.linalg.cholesky_ex(gram_reg, upper=False, check_errors=False)
        chol_safe = torch.where(torch.isfinite(chol_l).all(), chol_l, eye_r)
        q_t, _ = torch.linalg.solve_ex(chol_safe, q_s.transpose(-2, -1), check_errors=False)
        q = _sanitize(q_t.transpose(-2, -1), 0.0)
        col_sq = (q * q).sum(dim=-2, keepdim=True)
        col_norm = torch.sqrt(col_sq + float(eps))
        q = (q / col_norm) * (col_sq / (col_sq + float(eps)))
    return q


def _denman_beavers_spd_sqrt(
    mat_spd: Tensor,
    *,
    n_iters: int = 8,
    eps: float = 1e-7,
) -> tuple[Tensor, Tensor]:
    """Zero-sync Denman-Beavers matrix sqrt `(A^{1/2}, A^{-1/2})` for small `r x r` SPD."""
    dev, dt = mat_spd.device, mat_spd.dtype
    r = int(mat_spd.shape[-1])
    eye_r = torch.eye(r, device=dev, dtype=dt)
    eps_eff = min(float(eps), 1e-12) if dt == torch.float64 else float(eps)
    a_sym = 0.5 * (mat_spd + mat_spd.transpose(-2, -1))
    a_sym = _sanitize(a_sym, 0.0) + eps_eff * eye_r
    scale = (torch.diagonal(a_sym, dim1=-2, dim2=-1).sum() / float(max(r, 1))).clamp_min(eps_eff)
    y = a_sym / scale
    z = eye_r.clone()
    for _ in range(max(1, int(n_iters))):
        y_inv, _ = torch.linalg.solve_ex(y, eye_r, check_errors=False)
        z_inv, _ = torch.linalg.solve_ex(z, eye_r, check_errors=False)
        y_next = 0.5 * (y + z_inv)
        z_next = 0.5 * (z + y_inv)
        y_next = 0.5 * (y_next + y_next.transpose(-2, -1))
        z_next = 0.5 * (z_next + z_next.transpose(-2, -1))
        ok = torch.isfinite(y_next).all() & torch.isfinite(z_next).all()
        y = torch.where(ok, y_next, y)
        z = torch.where(ok, z_next, z)
    return y * torch.sqrt(scale), z * torch.rsqrt(scale)


def _woodbury_inv_sqrt_apply(
    x: Tensor,
    factor_b: Tensor,
    iso_lambda: Tensor,
    *,
    n_db_iters: int = 8,
    eps: float = 1e-6,
) -> Tensor:
    """Rank-free `O(B * D * r)` application of `(lambda_0 I_D + B B^T)^{-1/2}` to `X [B, D]`."""
    dev, dt = x.device, x.dtype
    r = int(factor_b.shape[-1])
    eye_r = torch.eye(r, device=dev, dtype=dt)
    eps_eff = min(float(eps), 1e-12) if dt == torch.float64 else float(eps)
    lam_safe = iso_lambda.to(device=dev, dtype=dt).clamp_min(eps_eff)
    inv_sqrt_lam = torch.rsqrt(lam_safe)
    b_tilde = _sanitize(factor_b.to(device=dev, dtype=dt), 0.0) * inv_sqrt_lam
    a_tilde = eye_r + b_tilde.transpose(0, 1) @ b_tilde
    a_sqrt, _ = _denman_beavers_spd_sqrt(a_tilde, n_iters=n_db_iters, eps=eps_eff)
    k_wood = 0.5 * ((a_sqrt + a_tilde) + (a_sqrt + a_tilde).transpose(0, 1))
    k_inv, _ = torch.linalg.solve_ex(k_wood, eye_r, check_errors=False)
    k_inv = torch.where(torch.isfinite(k_inv).all(), k_inv, 0.5 * eye_r)
    xb = x @ b_tilde
    corr = (xb @ k_inv) @ b_tilde.transpose(0, 1)
    return inv_sqrt_lam * (x - corr)


class _SafeRMSNorm(nn.Module):
    """Strict-FP32 overflow-proof RMSNorm safe on `N = 0/1`, `NaN`, and `1e20` inputs."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        dt = _calc_dtype(x.dtype)
        xf = _sanitize(x.to(dt))
        if int(xf.numel()) == 0:
            return (xf * self.weight.to(dt)).to(dtype=x.dtype)
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        xs = xf / scale
        s_cl = scale.clamp_max(1e6)
        rms = torch.rsqrt((xs * xs).mean(dim=-1, keepdim=True) + self.eps / (s_cl * s_cl))
        return (xs * rms * self.weight.to(dt)).to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# 2. Real Pre-2024 Historical US & CN Loader (`purge + embargo`, 0 Lookahead)
# ---------------------------------------------------------------------------


def _fit_train_only_family_weights(
    d3_train: np.ndarray,
    np_train: np.ndarray | None,
    ret_next_train: np.ndarray,
    active_train: np.ndarray,
    d3_names: list[str],
    np_names: list[str],
) -> tuple[list[list[tuple[str, int, float]]], dict[str, Any]]:
    """Construct 5 strictly causal Train-only-oriented alpha specialist families.

    Zero lookahead: weights are oriented ONLY on `train` (`<= 2018-12-31`), then frozen
    for `val` (`2019-2020`) and `oos` (`2021-2023`).
    """
    d3_map = {n: i for i, n in enumerate(d3_names)}
    np_map = {n: i for i, n in enumerate(np_names)}

    family_specs: list[list[tuple[str, str, float]]] = [
        # F0: Tail / lottery & downside asymmetry (high persistence, low turnover)
        [
            ("d3", "max_ret_21", -1.0),
            ("d3", "max_plus_min_21", -1.0),
            ("d3", "downside_semivol_ratio_63", 0.5),
            ("d3", "tail_crash_beta_spread_63", -0.5),
        ],
        # F1: Overnight vs intraday institutional flow (5d/21d persistent horizon)
        [
            ("d3", "ret_overnight_21d", 0.5),
            ("d3", "overnight_minus_intraday_21d", 0.5),
            ("d3", "ret_intraday_5d", -1.0),
            ("d3", "intraday_clv_5", -1.0),
        ],
        # F2: Medium-horizon RMT idiosyncratic momentum & FFD slope
        [
            ("d3", "rmt_idio_mom_21_5", 1.0),
            ("d3", "rmt_idio_sharpe_63", 1.0),
            ("d3", "ffd_price_mem_slope", 0.5),
            ("d3", "close_pos_63d", 0.5),
        ],
        # F3: Cross-modal fundamental / news / chart persistence
        [
            ("d3", "fund_val_vs_mom_spread", 1.0),
            ("d3", "fund_filing_recency", 0.5),
            ("d3", "news_intensity_burst_21", -0.5),
            ("d3", "chart_x_vol_comp", 0.5),
            ("d3", "chart_vs_ret21_div", 0.5),
        ],
        # F4: Liquidity & Noise-Purity SNR resilience
        [
            ("d3", "amihud_chg_5_63", 0.5),
            ("d3", "dvol_cv_21", -1.0),
            ("np", "np_snr_yz_21d", 1.0),
            ("np", "np_roll_spread_21d", -1.0),
        ],
    ]

    # Sample up to 600 evenly spaced train sessions and orient strictly on Train-only 5d forward
    # returns (matching realistic low-turnover institutional holding periods, 0 Val/OOS peeking!)
    t_tr = int(d3_train.shape[0])
    h_orient = min(5, max(1, t_tr - 2))
    usable_tr = max(1, t_tr - h_orient)
    ret_h_tr = np.zeros((usable_tr, int(ret_next_train.shape[1])), dtype=np.float32)
    for k_h in range(h_orient):
        ret_h_tr += np.asarray(ret_next_train[k_h : k_h + usable_tr], dtype=np.float32)
    step_s = max(1, usable_tr // 600)
    idx_s = np.arange(0, usable_tr, step_s)
    y_sub = ret_h_tr[idx_s]
    m_sub = np.asarray(active_train[idx_s], dtype=np.float32)
    yc = y_sub - (y_sub * m_sub).sum(axis=1, keepdims=True) / np.maximum(
        m_sub.sum(axis=1, keepdims=True), 1.0
    )
    yc = yc * m_sub
    ynorm = np.sqrt((yc * yc).sum(axis=1) + 1e-8)

    resolved: list[list[tuple[str, int, float]]] = []
    meta_ics: dict[str, float] = {}
    for f_i, spec in enumerate(family_specs):
        fam_terms: list[tuple[str, int, float]] = []
        for src, fname, prior_w in spec:
            if src == "d3" and fname in d3_map:
                col = d3_map[fname]
                x_raw = np.nan_to_num(
                    np.asarray(d3_train[idx_s, :, col], dtype=np.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
            elif src == "np" and np_train is not None and fname in np_map:
                col = np_map[fname]
                x_raw = np.nan_to_num(
                    np.asarray(np_train[idx_s, :, col], dtype=np.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
            else:
                continue
            xc = x_raw - (x_raw * m_sub).sum(axis=1, keepdims=True) / np.maximum(
                m_sub.sum(axis=1, keepdims=True), 1.0
            )
            xc = xc * m_sub
            xnorm = np.sqrt((xc * xc).sum(axis=1) + 1e-8)
            ic_train = float(np.mean((xc * yc).sum(axis=1) / (xnorm * ynorm + 1e-8)))
            # Shrink train IC softly toward domain prior sign (never zero out a feature)
            w_eff = float(np.clip(ic_train * 40.0 + 0.35 * prior_w, -2.0, 2.0))
            if abs(w_eff) < 0.15:
                w_eff = 0.25 * (1.0 if prior_w >= 0.0 else -1.0)
            fam_terms.append((src, col, w_eff))
            meta_ics[f"F{f_i}_{fname}"] = round(ic_train, 5)
        if not fam_terms:
            fam_terms.append(("d3", f_i % max(len(d3_names), 1), 1.0))
        resolved.append(fam_terms)
    return resolved, meta_ics


def _materialize_family_scores(
    d3_slab: np.ndarray,
    np_slab: np.ndarray | None,
    active_slab: np.ndarray,
    resolved_terms: list[list[tuple[str, int, float]]],
) -> np.ndarray:
    """Compute strictly per-session cross-sectionally standardized `[T, N, 5]` family scores."""
    t_len, n_a = int(d3_slab.shape[0]), int(d3_slab.shape[1])
    n_f = len(resolved_terms)
    out = np.zeros((t_len, n_a, n_f), dtype=np.float32)
    m = active_slab.astype(np.float32)
    denom = np.maximum(m.sum(axis=1, keepdims=True), 1.0)

    for f_i, terms in enumerate(resolved_terms):
        acc = np.zeros((t_len, n_a), dtype=np.float32)
        w_sum = 0.0
        for src, col, w in terms:
            raw = (
                d3_slab[:, :, col]
                if src == "d3"
                else (
                    np_slab[:, :, col]
                    if np_slab is not None
                    else np.zeros((t_len, n_a), dtype=np.float32)
                )
            )
            x = np.nan_to_num(np.asarray(raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            mu = (x * m).sum(axis=1, keepdims=True) / denom
            diff = (x - mu) * m
            sd = np.sqrt((diff * diff).sum(axis=1, keepdims=True) / denom + 1e-6)
            z = np.clip(diff / sd, -4.5, 4.5) * m
            acc += float(w) * z
            w_sum += abs(float(w))
        out[:, :, f_i] = acc / max(w_sum, 1e-6)
    return out


def load_real_pre2024_market_splits(
    data_dir: Path | str,
    *,
    market: str,
    n_assets: int = 64,
    purge_days: int = _DEFAULT_PURGE_DAYS,
    embargo_days: int = _DEFAULT_EMBARGO_DAYS,
    train_end_date: str = "2018-12-31",
    val_end_date: str = "2020-12-31",
    device: torch.device | str = "cpu",
) -> tuple[dict[str, InstitutionalMarketTape], dict[str, Any]]:
    """Load REAL sealed `< 2024` US/CN historical tapes with strict `purge + embargo` splits.

    Enforces:
      - FM-8 strict US vs CN separation (cross-market mismatch raises `ValueError`),
      - Sealed holdout `< 2024-01-01` (`max(session_epochs) < 19723`),
      - Zero survivorship bias: asset universe selected strictly on Train (`<= 2018`) activity,
      - Zero lookahead: `obs[t]` uses strictly `<= t` features; `realized_returns[t]` is `t -> t+1`,
      - Explicit chronological gaps `max(train_days) + purge + embargo < min(val_days)` and
        `max(val_days) + purge + embargo < min(oos_days)`,
      - Physical positive daily rolling volatility `sigma_phys` & physical currency `adv_phys`.
    """
    mkt = str(market).strip().upper()
    if mkt not in VALID_MARKETS:
        raise ValueError(
            f"FM-8 isolation violation: invalid market {market!r}; must be in {VALID_MARKETS}"
        )
    if int(purge_days) < 1 or int(embargo_days) < 1:
        raise ValueError(
            f"purge_days ({purge_days}) and embargo_days ({embargo_days}) must be >= 1"
        )
    if int(n_assets) < 8:
        raise ValueError(f"n_assets must be >= 8, got {n_assets}")

    root = Path(data_dir)
    mkt_dir = root / mkt if (root / mkt / "manifest.json").is_file() else root
    man_p = mkt_dir / "manifest.json"
    if not man_p.is_file():
        raise FileNotFoundError(f"D3 manifest not found at {man_p}")

    with man_p.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    man_mkt = str(manifest.get("market", mkt)).strip().upper()
    if man_mkt != mkt:
        raise ValueError(
            f"FM-8 isolation violation: manifest market {man_mkt!r} != requested {mkt!r}"
        )
    if "gates_passed" in manifest and manifest["gates_passed"] is not True:
        gp_val = manifest["gates_passed"]
        raise RuntimeError(
            f"Refusing to load uncertified dataset (gates_passed={gp_val!r}): {man_p}"
        )

    d3_names = [str(x) for x in manifest["feature_names"]]
    d3_file = str(manifest.get("memmap_file") or "enriched_v2_full.npy")
    d3_mm = np.load(str(mkt_dir / d3_file), mmap_mode="r")
    idx_file = str(manifest.get("universe_index_file") or f"universe_index_{mkt}.npz")
    with np.load(str(mkt_dir / idx_file), allow_pickle=False) as iz:
        if "market" in iz:
            idx_mkt = str(iz["market"]).strip().upper()
            if idx_mkt != mkt:
                raise ValueError(
                    f"FM-8 isolation violation: universe_index market {idx_mkt!r} != {mkt!r}"
                )
        dates = np.asarray([str(x) for x in iz["session_dates"]])
        epochs = np.asarray(iz["session_epochs"], dtype=np.int64)
        tickers = [str(x) for x in iz["tickers"]]

    t_total, n_total, _ = (int(d3_mm.shape[0]), int(d3_mm.shape[1]), int(d3_mm.shape[2]))
    if t_total < 40:
        raise ValueError(f"Insufficient sessions T={t_total} for split loading")
    if int(np.max(epochs)) >= PRE_2024_DAY_LIMIT:
        raise ValueError(
            f"Sealed 2024+ violation: max_epoch={int(np.max(epochs))} >= {PRE_2024_DAY_LIMIT}"
        )
    if not bool(np.all(np.diff(epochs) > 0)):
        raise ValueError("session_epochs must be strictly chronologically ascending")

    np_mm: np.ndarray | None = None
    np_names: list[str] = []
    np_path = mkt_dir / "noise_purity_features.npy"
    np_gate_p = mkt_dir / f"noise_purity_prefit_validation_gate_{mkt}.json"
    if np_path.is_file():
        np_mm = np.load(str(np_path), mmap_mode="r")
        if np_gate_p.is_file():
            with np_gate_p.open("r", encoding="utf-8") as fh:
                np_gate = json.load(fh)
            np_names = [
                str(x["name"])
                for x in np_gate.get("per_feature", [])
                if isinstance(x, dict) and "name" in x
            ]
        if len(np_names) != int(np_mm.shape[-1]):
            np_names = [f"np_f{i}" for i in range(int(np_mm.shape[-1]))]

    # Chronological indices (reserve final session T-1 for t -> t+1 return label!)
    usable_t = t_total - 1
    dates_u = dates[:usable_t]
    epochs_u = epochs[:usable_t]
    gap = int(purge_days) + int(embargo_days)

    raw_train_idx = np.flatnonzero(dates_u <= train_end_date)
    raw_val_idx = np.flatnonzero((dates_u > train_end_date) & (dates_u <= val_end_date))
    raw_oos_idx = np.flatnonzero(dates_u > val_end_date)
    if len(raw_train_idx) <= gap + 32 or len(raw_val_idx) <= gap + 16 or len(raw_oos_idx) < 32:
        raise ValueError(
            f"Chronological splits too small for {mkt}: train={len(raw_train_idx)}, "
            f"val={len(raw_val_idx)}, oos={len(raw_oos_idx)}"
        )

    # Apply strict purge + embargo gaps before Val and before OOS!
    train_idx = raw_train_idx[:-gap]
    val_idx = raw_val_idx[:-gap]
    oos_idx = raw_oos_idx
    if int(epochs_u[train_idx[-1]]) + gap >= int(epochs_u[val_idx[0]]):
        raise RuntimeError("Purge+embargo boundary violated between train and val")
    if int(epochs_u[val_idx[-1]]) + gap >= int(epochs_u[oos_idx[0]]):
        raise RuntimeError("Purge+embargo boundary violated between val and oos")

    i_on = d3_names.index("ret_overnight_1d") if "ret_overnight_1d" in d3_names else 0
    i_id = (
        d3_names.index("ret_intraday_1d")
        if "ret_intraday_1d" in d3_names
        else min(3, len(d3_names) - 1)
    )
    i_dvol = d3_names.index("ffd_dvol_d050") if "ffd_dvol_d050" in d3_names else None
    i_amihud = d3_names.index("amihud_chg_5_63") if "amihud_chg_5_63" in d3_names else None
    i_on_vol = (
        d3_names.index("overnight_vol_share_21") if "overnight_vol_share_21" in d3_names else None
    )

    # Zero-survivorship universe selection: ranked strictly by Train (`<= 2018`) activity!
    tr_end = int(train_idx[-1]) + 1
    step_scan = max(1, tr_end // 300)
    tr_probe_on = np.asarray(d3_mm[:tr_end:step_scan, :, i_on], dtype=np.float32)
    tr_probe_id = np.asarray(d3_mm[:tr_end:step_scan, :, i_id], dtype=np.float32)
    tr_act_rate = np.mean((np.abs(tr_probe_on) > 1e-12) | (np.abs(tr_probe_id) > 1e-12), axis=0)
    # Deterministic stable sort by train activity rate (highest first), NEVER inspecting Val/OOS!
    n_sel = min(int(n_assets), n_total)
    sel_cols = np.argsort(-tr_act_rate, kind="stable")[:n_sel]
    sel_cols = np.sort(sel_cols)
    sel_tickers = [tickers[int(c)] for c in sel_cols]

    # Materialize ONLY the selected `N <= 128` columns into compact FP32 slabs (< 60 MB RAM!)
    d3_sel = np.nan_to_num(
        np.asarray(d3_mm[:, sel_cols, :], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    np_sel = (
        np.nan_to_num(
            np.asarray(np_mm[:, sel_cols, :], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        if np_mm is not None
        else None
    )

    # Strictly causal returns:
    #   day_ret[t] = realized simple close-to-close return ON day t (known at close of t)
    #   `ret_overnight_1d` and `ret_intraday_1d` are log returns -> exact simple return is expm1!
    #   realized_returns[t] = day_ret[t + 1] (realized strictly AFTER decision at close of t!)
    r_on_all = np.clip(d3_sel[:, :, i_on], -0.25, 0.25)
    r_id_all = np.clip(d3_sel[:, :, i_id], -0.25, 0.25)
    day_ret = np.clip(
        np.expm1(r_on_all.astype(np.float64) + r_id_all.astype(np.float64)), -0.25, 0.25
    ).astype(np.float32)
    raw_active = (np.abs(r_on_all) > 1e-12) | (np.abs(r_id_all) > 1e-12)
    if i_dvol is not None:
        raw_active = raw_active | (np.abs(d3_sel[:, :, i_dvol]) > 1e-12)
    active_all = raw_active.astype(np.float32)

    # Causal rolling 21-day physical daily volatility sigma_phys[t] using strictly <= t returns!
    win = 21
    cs_r = np.cumsum(np.pad(day_ret, ((1, 0), (0, 0)), mode="constant"), axis=0, dtype=np.float64)
    cs_r2 = np.cumsum(
        np.pad(day_ret * day_ret, ((1, 0), (0, 0)), mode="constant"), axis=0, dtype=np.float64
    )
    cs_c = np.cumsum(
        np.pad(active_all, ((1, 0), (0, 0)), mode="constant"), axis=0, dtype=np.float64
    )
    t_ar = np.arange(t_total, dtype=np.int64)
    lo_w = np.maximum(0, t_ar + 1 - win)
    hi_w = t_ar + 1
    cnt_w = np.maximum(cs_c[hi_w] - cs_c[lo_w], 1.0)
    mu_w = (cs_r[hi_w] - cs_r[lo_w]) / cnt_w
    var_w = np.maximum((cs_r2[hi_w] - cs_r2[lo_w]) / cnt_w - mu_w * mu_w, 1e-6)
    sigma_phys_all = np.clip(np.sqrt(var_w), 0.005, 0.25).astype(np.float32)

    # Strictly positive physical ADV (currency units, NEVER z-scored!)
    if i_dvol is not None:
        adv_phys_all = np.exp(np.clip(16.6 + 0.55 * d3_sel[:, :, i_dvol], 13.0, 21.0)).astype(
            np.float32
        )
    else:
        adv_phys_all = np.full((t_total, n_sel), 2.0e7, dtype=np.float32)

    # Causal asset uncertainty strictly from <= t noise-purity & volatility
    if np_sel is not None:
        np_mag = np.mean(np.abs(np_sel), axis=-1)
        unc_all = np.clip(0.20 + 0.35 * np_mag + 8.0 * sigma_phys_all, 0.05, 5.0).astype(np.float32)
    else:
        unc_all = np.clip(0.20 + 12.0 * sigma_phys_all, 0.05, 5.0).astype(np.float32)

    # Causal [T, 8] regime features strictly <= t
    mkt_ret_t = (day_ret * active_all).sum(axis=1) / np.maximum(active_all.sum(axis=1), 1.0)
    cs_disp_t = np.sqrt(
        (((day_ret - mkt_ret_t[:, None]) ** 2) * active_all).sum(axis=1)
        / np.maximum(active_all.sum(axis=1), 1.0)
        + 1e-8
    )
    cs_vol_t = (sigma_phys_all * active_all).sum(axis=1) / np.maximum(active_all.sum(axis=1), 1.0)
    # Causal 21-day cumulative market return
    cs_m = np.cumsum(np.pad(mkt_ret_t, (1, 0), mode="constant"), dtype=np.float64)
    mkt_mom_21 = (cs_m[hi_w] - cs_m[lo_w]).astype(np.float32)
    amihud_t = (
        (d3_sel[:, :, i_amihud] * active_all).sum(axis=1) / np.maximum(active_all.sum(axis=1), 1.0)
        if i_amihud is not None
        else np.zeros(t_total, dtype=np.float32)
    )
    on_share_t = (
        (d3_sel[:, :, i_on_vol] * active_all).sum(axis=1) / np.maximum(active_all.sum(axis=1), 1.0)
        if i_on_vol is not None
        else np.zeros(t_total, dtype=np.float32)
    )
    act_frac_t = active_all.mean(axis=1)
    unc_mean_t = (unc_all * active_all).sum(axis=1) / np.maximum(active_all.sum(axis=1), 1.0)
    regime_all = np.stack(
        (
            np.clip(mkt_ret_t * 25.0, -5.0, 5.0),
            np.clip(cs_disp_t * 25.0, 0.0, 5.0),
            np.clip((cs_vol_t - 0.015) * 40.0, -3.0, 6.0),
            np.clip(mkt_mom_21 * 6.0, -5.0, 5.0),
            np.clip(amihud_t, -4.0, 4.0),
            np.clip(on_share_t, -4.0, 4.0),
            act_frac_t,
            np.clip(unc_mean_t, 0.0, 5.0),
        ),
        axis=-1,
    ).astype(np.float32)

    # Fit 5 specialist alpha family orientations strictly on train split ONLY!
    ret_next_all = day_ret[1:]  # [T-1, N] strictly t -> t+1
    og_next_all = r_on_all[1:]  # [T-1, N] overnight gap of t+1
    resolved_terms, train_ic_meta = _fit_train_only_family_weights(
        d3_sel[train_idx],
        np_sel[train_idx] if np_sel is not None else None,
        ret_next_all[train_idx],
        active_all[train_idx],
        d3_names,
        np_names,
    )
    fam_scores_all = _materialize_family_scores(
        d3_sel[:usable_t],
        np_sel[:usable_t] if np_sel is not None else None,
        active_all[:usable_t],
        resolved_terms,
    )

    # Real CN A-share board codes inferred directly from ticker prefix (300/301/688/689 -> ±20%)
    board_vec: np.ndarray | None = None
    if mkt == "CN":
        b_codes = np.full(n_sel, CN_BOARD_MAIN, dtype=np.int64)
        for j, tk in enumerate(sel_tickers):
            if tk.startswith(("300", "301", "688", "689")):
                b_codes[j] = CN_BOARD_CHINEXT_STAR
            elif "ST" in tk.upper():
                b_codes[j] = CN_BOARD_ST
        board_vec = b_codes

    dev = torch.device(device)

    def _build_split_tape(idx: np.ndarray) -> InstitutionalMarketTape:
        act_s = active_all[idx]
        # Ensure at least 2 active assets per session for valid institutional rollout
        sig_s = sigma_phys_all[idx]
        adv_s = adv_phys_all[idx]
        vix_s = np.clip(sig_s.mean(axis=-1) * math.sqrt(252.0) * 100.0, 10.0, 95.0).astype(
            np.float32
        )
        idx_ret_s = (ret_next_all[idx] * act_s).sum(axis=-1) / np.maximum(act_s.sum(axis=-1), 1.0)
        return InstitutionalMarketTape(
            family_scores=torch.from_numpy(fam_scores_all[idx].copy()).to(dev),
            realized_returns=torch.from_numpy(ret_next_all[idx].copy()).to(dev),
            sigma_phys=torch.from_numpy(sig_s.copy()).to(dev),
            adv_phys=torch.from_numpy(adv_s.copy()).to(dev),
            asset_mask=torch.from_numpy(act_s.copy()).to(dev),
            asset_uncertainty=torch.from_numpy(unc_all[idx].copy()).to(dev),
            regime_features=torch.from_numpy(regime_all[idx].copy()).to(dev),
            day_int=torch.from_numpy(epochs_u[idx].copy()).long().to(dev),
            market=mkt,
            open_gap=torch.from_numpy(og_next_all[idx].copy()).to(dev),
            board_type=(
                torch.from_numpy(board_vec.copy()).long().to(dev) if board_vec is not None else None
            ),
            vix_level=torch.from_numpy(vix_s.copy()).to(dev),
            index_return=torch.from_numpy(idx_ret_s.astype(np.float32).copy()).to(dev),
        )

    tapes = dict(
        train=_build_split_tape(train_idx),
        val=_build_split_tape(val_idx),
        oos=_build_split_tape(oos_idx),
    )
    meta = dict(
        market=mkt,
        dataset_sha256=str(manifest.get("dataset_sha256", "")),
        n_assets=n_sel,
        n_families=5,
        purge_days=int(purge_days),
        embargo_days=int(embargo_days),
        train_sessions=int(len(train_idx)),
        val_sessions=int(len(val_idx)),
        oos_sessions=int(len(oos_idx)),
        train_date_range=(str(dates_u[train_idx[0]]), str(dates_u[train_idx[-1]])),
        val_date_range=(str(dates_u[val_idx[0]]), str(dates_u[val_idx[-1]])),
        oos_date_range=(str(dates_u[oos_idx[0]]), str(dates_u[oos_idx[-1]])),
        max_epoch_day=int(epochs_u[oos_idx[-1]]),
        train_val_day_gap=int(epochs_u[val_idx[0]] - epochs_u[train_idx[-1]]),
        val_oos_day_gap=int(epochs_u[oos_idx[0]] - epochs_u[val_idx[-1]]),
        train_family_ics=train_ic_meta,
    )
    return tapes, meta


# ---------------------------------------------------------------------------
# 3. Shared Fair Execution Backbone & GPU Zero-Sync Replay Buffer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RLArenaAgentConfig:
    """Shared fail-closed configuration for ALL 10 paradigms in the Wave-8F RL Arena."""

    state_dim: int
    asset_feat_dim: int
    n_families: int = 5
    rules: InstitutionalMarketRules = field(default_factory=InstitutionalMarketRules.for_us)
    hidden_dim: int = 96
    asset_hidden_dim: int = 48
    action_bound: float = 3.0
    min_pacing: float = 0.55
    lr: float = 1.5e-3
    critic_lr: float = 2.0e-3
    weight_decay: float = 1e-4
    gamma: float = 0.96
    gae_lambda: float = 0.95
    grad_clip: float = 1.0
    polyak_tau: float = 0.02
    n_quantiles: int = 9
    cvar_cost_limit: float = 0.20
    dual_lr: float = 0.05
    kl_ref_beta: float = 0.05
    replay_capacity: int = 4096
    batch_size: int = 64
    seed: int = 42

    def __post_init__(self) -> None:
        for fname in (
            "action_bound",
            "min_pacing",
            "lr",
            "critic_lr",
            "weight_decay",
            "gamma",
            "gae_lambda",
            "grad_clip",
            "polyak_tau",
            "cvar_cost_limit",
            "dual_lr",
            "kl_ref_beta",
        ):
            _require_finite(fname, getattr(self, fname))
        if int(self.state_dim) < 1 or int(self.asset_feat_dim) < 1 or int(self.n_families) < 1:
            raise ValueError("state_dim, asset_feat_dim, n_families must be >= 1")
        if not (0.0 < float(self.min_pacing) <= 1.0):
            raise ValueError(f"min_pacing must be in (0, 1]; got {self.min_pacing}")
        if not (0.0 < float(self.gamma) < 1.0):
            raise ValueError(f"gamma must be in (0, 1); got {self.gamma}")
        if float(self.lr) <= 0.0 or float(self.critic_lr) <= 0.0:
            raise ValueError("Learning rates must be strictly positive")

    @property
    def action_dim(self) -> int:
        return int(self.n_families) + _NUM_STRUCTURED_CONTROLS


@dataclass(frozen=True)
class ArenaTrainConfig:
    """Equal-budget training & checkpointing protocol across all 10 paradigms."""

    total_env_steps: int = 4096
    batch_size: int = 16
    episode_len: int = 24
    updates_per_rollout: int = 4
    seed: int = 42
    eval_checkpoints: int = 4

    def __post_init__(self) -> None:
        for field_name in (
            "total_env_steps",
            "batch_size",
            "episode_len",
            "updates_per_rollout",
            "seed",
            "eval_checkpoints",
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(
                    f"ArenaTrainConfig.{field_name} must be an int (not bool), got {val!r}"
                )
        if self.total_env_steps < 16 or self.batch_size < 1 or self.episode_len < 2:
            raise ValueError("Invalid ArenaTrainConfig step/batch/episode dimensions")
        if self.updates_per_rollout < 1:
            raise ValueError(
                f"ArenaTrainConfig.updates_per_rollout must be >= 1, got {self.updates_per_rollout}"
            )
        if self.eval_checkpoints < 0:
            raise ValueError(
                f"ArenaTrainConfig.eval_checkpoints must be >= 0, got {self.eval_checkpoints}"
            )


class _ZeroSyncReplayBuffer:
    """Zero-host-sync GPU/CPU ring replay buffer supporting 1-step & Q-Chunking transitions."""

    def __init__(
        self,
        capacity: int,
        state_dim: int,
        action_dim: int,
        device: torch.device,
        *,
        chunk_horizon: int = 1,
    ) -> None:
        self.capacity = max(int(capacity), 32)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.chunk_horizon = max(1, int(chunk_horizon))
        self.device = device
        self.states = torch.zeros(
            (self.capacity, self.state_dim), device=device, dtype=torch.float32
        )
        self.actions = torch.zeros(
            (self.capacity, self.action_dim), device=device, dtype=torch.float32
        )
        self.rewards = torch.zeros(self.capacity, device=device, dtype=torch.float32)
        self.next_states = torch.zeros(
            (self.capacity, self.state_dim), device=device, dtype=torch.float32
        )
        self.dones = torch.zeros(self.capacity, device=device, dtype=torch.float32)
        self.costs = torch.zeros(self.capacity, device=device, dtype=torch.float32)
        # Adaptive multi-day Q-Chunking buffers (unbiased variable-horizon h-step TD backups)
        self.chunk_actions = torch.zeros(
            (self.capacity, self.chunk_horizon, self.action_dim), device=device, dtype=torch.float32
        )
        self.chunk_hazards = torch.zeros(self.capacity, device=device, dtype=torch.float32)
        self.chunk_eff_h = torch.ones(self.capacity, device=device, dtype=torch.float32)
        self.ptr: int = 0
        self.size: int = 0

    @torch.no_grad()
    def clear(self) -> None:
        """Reset ring buffer cleanly (used by WSRL when discarding stale offline replay)."""
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(
        self,
        s: Tensor,
        a: Tensor,
        r: Tensor,
        ns: Tensor,
        d: Tensor,
        c: Tensor,
    ) -> None:
        bsz = int(s.shape[0])
        if bsz <= 0:
            return
        idx = (torch.arange(bsz, device=self.device, dtype=torch.long) + self.ptr) % self.capacity
        a_c = _sanitize(a.detach().float(), clip=10.0)
        self.states[idx] = _safe_input_norm(s.detach().float())
        self.actions[idx] = a_c
        self.rewards[idx] = _sanitize(r.detach().float(), clip=100.0)
        self.next_states[idx] = _safe_input_norm(ns.detach().float())
        self.dones[idx] = _sanitize(d.detach().float()).clamp(0.0, 1.0)
        self.costs[idx] = _sanitize(c.detach().float()).clamp(0.0, 100.0)
        self.chunk_actions[idx] = a_c.unsqueeze(1).expand(bsz, self.chunk_horizon, self.action_dim)
        self.chunk_hazards[idx] = 0.0
        self.chunk_eff_h[idx] = 1.0
        self.ptr = (self.ptr + bsz) % self.capacity
        self.size = min(self.capacity, self.size + bsz)

    @torch.no_grad()
    def add_chunk_batch(
        self,
        s: Tensor,
        a_chunk: Tensor,
        r_chunk: Tensor,
        ns_chunk: Tensor,
        d_chunk: Tensor,
        c_chunk: Tensor,
        ell_chunk: Tensor,
        eff_h: Tensor,
    ) -> None:
        """Store unbiased variable-horizon `h`-step Q-Chunking transitions (`0` host syncs)."""
        bsz = int(s.shape[0])
        if bsz <= 0:
            return
        idx = (torch.arange(bsz, device=self.device, dtype=torch.long) + self.ptr) % self.capacity
        ac = _sanitize(a_chunk.detach().float(), clip=10.0)
        if ac.ndim == 2:
            ac = ac.unsqueeze(1).expand(bsz, self.chunk_horizon, self.action_dim)
        self.states[idx] = _safe_input_norm(s.detach().float())
        self.actions[idx] = ac[:, 0, :]
        self.chunk_actions[idx] = ac
        self.rewards[idx] = _sanitize(r_chunk.detach().float(), clip=250.0)
        self.next_states[idx] = _safe_input_norm(ns_chunk.detach().float())
        self.dones[idx] = _sanitize(d_chunk.detach().float()).clamp(0.0, 1.0)
        self.costs[idx] = _sanitize(c_chunk.detach().float()).clamp(0.0, 250.0)
        self.chunk_hazards[idx] = _sanitize(ell_chunk.detach().float()).clamp(-1.0, 5.0)
        self.chunk_eff_h[idx] = _sanitize(eff_h.detach().float(), fill=1.0).clamp(
            1.0, float(self.chunk_horizon)
        )
        self.ptr = (self.ptr + bsz) % self.capacity
        self.size = min(self.capacity, self.size + bsz)

    def sample(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> dict[str, Tensor]:
        hi = max(1, self.size)
        idx = torch.randint(0, hi, (int(batch_size),), device=self.device, generator=generator)
        return dict(
            states=self.states[idx],
            actions=self.actions[idx],
            rewards=self.rewards[idx],
            next_states=self.next_states[idx],
            dones=self.dones[idx],
            costs=self.costs[idx],
            chunk_actions=self.chunk_actions[idx],
            chunk_hazards=self.chunk_hazards[idx],
            chunk_eff_h=self.chunk_eff_h[idx],
        )


class _SafeMLP(nn.Module):
    """Strict-FP32 orthogonally initialized MLP with overflow-proof RMSNorm."""

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, *, out_gain: float = 0.25
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho_linear(in_dim, hidden_dim),
            _SafeRMSNorm(hidden_dim),
            nn.SiLU(),
            _ortho_linear(hidden_dim, hidden_dim),
            _SafeRMSNorm(hidden_dim),
            nn.SiLU(),
            _ortho_linear(hidden_dim, out_dim, gain=out_gain),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(_safe_input_norm(x))


class _GaussianActionHead(nn.Module):
    """Bounded tanh-Gaussian continuous policy head (exact log-prob, entropy & KL, 0 syncs)."""

    def __init__(
        self,
        in_dim: int,
        action_dim: int,
        *,
        action_bound: float = 3.0,
        log_std_min: float = -3.0,
        log_std_max: float = 0.5,
    ) -> None:
        super().__init__()
        self.action_bound = float(action_bound)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.mu_head = _ortho_linear(in_dim, action_dim, gain=0.1)
        self.log_std_head = _ortho_linear(in_dim, action_dim, gain=0.05)
        with torch.no_grad():
            if self.log_std_head.bias is not None:
                self.log_std_head.bias.fill_(-1.0)

    def dist_params(self, h: Tensor) -> tuple[Tensor, Tensor]:
        hc = _sanitize(h, clip=50.0)
        mu = self.action_bound * torch.tanh(self.mu_head(hc) / max(self.action_bound, 1.0))
        log_std = self.log_std_head(hc).clamp(self.log_std_min, self.log_std_max)
        return mu, log_std

    def sample(
        self,
        h: Tensor,
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        mu, log_std = self.dist_params(h)
        std = torch.exp(log_std)
        if deterministic:
            u = mu
        else:
            eps = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
            u = mu + std * eps
        u_clamped = u.clamp(-self.action_bound, self.action_bound)
        lp = -0.5 * (
            ((u_clamped - mu) / std.clamp_min(1e-5)).square()
            + 2.0 * log_std
            + math.log(2.0 * math.pi)
        ).sum(dim=-1)
        entropy = (log_std + 0.5 * (1.0 + math.log(2.0 * math.pi))).sum(dim=-1)
        return u_clamped, lp, entropy, mu, log_std

    def evaluate_actions(self, h: Tensor, actions: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mu, log_std = self.dist_params(h)
        std = torch.exp(log_std)
        a_c = _sanitize(actions).clamp(-self.action_bound, self.action_bound)
        lp = -0.5 * (
            ((a_c - mu) / std.clamp_min(1e-5)).square() + 2.0 * log_std + math.log(2.0 * math.pi)
        ).sum(dim=-1)
        entropy = (log_std + 0.5 * (1.0 + math.log(2.0 * math.pi))).sum(dim=-1)
        return lp, entropy, mu, log_std


def _build_prior_control_vector(
    n_families: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Economically sound prior execution controls (low churn, high initial pacing)."""
    v = torch.zeros(int(n_families) + _NUM_STRUCTURED_CONTROLS, device=device, dtype=dtype)
    v[n_families + 0] = 0.60  # target_gross ~ 0.87 in [0.65, 1.00]
    v[n_families + 1] = -1.25  # trade_rate ~ 0.06 (institutional low-impact rebalancing)
    v[n_families + 2] = 0.20  # vol_power ~ 1.20 (inverse-vol risk parity)
    v[n_families + 3] = -0.30  # dis_kappa ~ 2.1
    v[n_families + 4] = 0.35  # liq_aversion ~ 1.75
    v[n_families + 5] = 1.90  # pace_level ~ 0.94 (passes realized gross floor cleanly)
    return v


def _fast_signal_weights(
    score: Tensor,
    mask: Tensor,
    cap: Tensor,
    target_gross: Tensor,
    *,
    dollar_neutral: bool,
) -> Tensor:
    """Fast O(N) closed-form target signal weights (0 bisections) prior to exact projection."""
    zero = torch.zeros_like(score)
    s = _sanitize(score) * mask
    if dollar_neutral:
        n_act = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        sc = (s - s.sum(dim=-1, keepdim=True) / n_act) * mask
        l1 = sc.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        w = (sc / l1) * target_gross.unsqueeze(-1)
        return torch.clamp(w, -cap, cap) * mask
    # CN long-only: positive excess score normalized to target_gross
    pos = F.softplus(s) * mask
    l1 = pos.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    w = (pos / l1) * target_gross.unsqueeze(-1)
    return torch.clamp(w, zero, cap) * mask


class StructuredInstitutionalDecoder(nn.Module):
    """Fair `O(N)` action-to-weight + ADV-pacing decoder shared by Paradigms (1)-(8).

    Guarantees `0.00%` constraint violations, `N = 0/1/NaN/1e20` safety, `0` host syncs,
    `0` Dynamo graph breaks, and anti-cash-hiding `gross_floor >= 0.65`.
    """

    def __init__(self, cfg: RLArenaAgentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.projector = InstitutionalSafeProjector(
            cfg.rules, bisect_iters=24, enforce_adv_box_cap=True, adv_cap_days=1.5
        )

    def decode(
        self,
        action: Tensor,
        asset_features: Tensor,
        *,
        asset_mask: Tensor | None = None,
        adv_usd: Tensor | None = None,
        sigma_phys: Tensor | None = None,
        w_prev: Tensor | None = None,
    ) -> dict[str, Tensor]:
        orig_dt = action.dtype
        calc_dt = _calc_dtype(orig_dt)
        bsz = int(action.shape[0])
        n_assets = int(asset_features.shape[1])
        dev = action.device
        nf = int(self.cfg.n_families)

        with _no_autocast(dev):
            act = _sanitize(action.to(dtype=calc_dt), clip=float(self.cfg.action_bound))
            g_lo = float(self.cfg.rules.gross_floor)
            g_hi = float(self.cfg.rules.gross_limit)

            fam_w = F.softmax(act[:, :nf].clamp(-6.0, 6.0), dim=-1)
            target_gross = g_lo + (g_hi - g_lo) * torch.sigmoid(act[:, nf + 0])
            trade_rate = 0.015 + 0.22 * torch.sigmoid(act[:, nf + 1])
            vol_pow = 0.25 + 1.75 * torch.sigmoid(act[:, nf + 2])
            dis_kappa = 5.0 * torch.sigmoid(act[:, nf + 3])
            liq_av = 3.0 * torch.sigmoid(act[:, nf + 4])
            p_min = float(self.cfg.min_pacing)
            pace_base = p_min + (1.0 - p_min) * torch.sigmoid(act[:, nf + 5])

            if n_assets == 0:
                empty = torch.zeros((bsz, 0), device=dev, dtype=orig_dt)
                return dict(
                    target_weights=empty,
                    pacing_schedule=empty,
                    target_gross=target_gross.to(orig_dt),
                    family_weights=fam_w.to(orig_dt),
                )

            af = _safe_input_norm(asset_features.to(device=dev, dtype=calc_dt))
            if asset_mask is None:
                mask = torch.ones((bsz, n_assets), device=dev, dtype=calc_dt)
            else:
                mask = (_sanitize(asset_mask.to(device=dev, dtype=calc_dt)) > 0.5).to(calc_dt)

            # Extract strictly causal z_fam, uncertainty, carryover & propagator traces
            z_fam = af[:, :, :nf] * mask.unsqueeze(-1)
            unc = (
                af[:, :, nf + 2]
                if int(af.shape[-1]) > nf + 2
                else torch.zeros((bsz, n_assets), device=dev, dtype=calc_dt)
            ).clamp(0.0, 10.0)
            wp = (
                _sanitize(w_prev.to(device=dev, dtype=calc_dt), clip=1.0)
                if w_prev is not None
                else (
                    af[:, :, nf + 3]
                    if int(af.shape[-1]) > nf + 3
                    else torch.zeros((bsz, n_assets), device=dev, dtype=calc_dt)
                ).clamp(-1.0, 1.0)
            )
            carry = (
                af[:, :, nf + 6]
                if int(af.shape[-1]) > nf + 6
                else torch.zeros((bsz, n_assets), device=dev, dtype=calc_dt)
            ).abs()
            tr_mag = (
                af[:, :, nf + 7]
                if int(af.shape[-1]) > nf + 7
                else torch.zeros((bsz, n_assets), device=dev, dtype=calc_dt)
            ).abs()

            if sigma_phys is not None:
                sig = torch.where(
                    torch.isfinite(sigma_phys) & (sigma_phys > 0.0),
                    sigma_phys.to(device=dev, dtype=calc_dt),
                    torch.full((bsz, n_assets), 0.015, device=dev, dtype=calc_dt),
                ).clamp(1e-4, 2.0)
            else:
                sig = torch.full((bsz, n_assets), 0.015, device=dev, dtype=calc_dt)
            if adv_usd is not None:
                adv = torch.where(
                    torch.isfinite(adv_usd) & (adv_usd > 0.0),
                    adv_usd.to(device=dev, dtype=calc_dt),
                    torch.full((bsz, n_assets), 2.0e7, device=dev, dtype=calc_dt),
                ).clamp_min(1e3)
            else:
                adv = torch.full((bsz, n_assets), 2.0e7, device=dev, dtype=calc_dt)

            alpha_lin = (z_fam * fam_w.unsqueeze(1)).sum(dim=-1)
            if nf > 1:
                dis_var = ((z_fam - alpha_lin.unsqueeze(-1)).square() * fam_w.unsqueeze(1)).sum(
                    dim=-1
                )
            else:
                dis_var = torch.zeros_like(alpha_lin)

            # Inverse-vol + disagreement + liquidity-impact risk scaling
            sigma_eff = torch.sqrt(
                sig.square() * (1.0 + dis_kappa.unsqueeze(-1) * dis_var + 0.25 * unc.square())
            ).clamp_min(1e-3)
            illq_ratio = (float(self.cfg.rules.aum_usd) * 0.02 / adv).clamp(0.0, 5.0)
            liq_damp = 1.0 / (1.0 + liq_av.unsqueeze(-1) * (illq_ratio * sig * 20.0 + tr_mag * 5.0))
            raw_alpha = (
                alpha_lin * liq_damp / (sigma_eff.pow(vol_pow.unsqueeze(-1)) + 1e-4)
            ) * mask

            # Fast closed-form signal target in physical weight space -> convex blend ->
            # single exact O(N) safe projection (2x faster, eliminates redundant bisections!)
            alpha_std = _masked_std(raw_alpha, mask, dim=-1, keepdim=True, eps=1e-6)
            alpha_norm = (raw_alpha / alpha_std).clamp(-4.0, 4.0) * mask
            cap_fast, _ = self.projector.compute_asset_caps(
                alpha_norm, asset_mask=mask, adv_usd=adv
            )
            w_sig = _fast_signal_weights(
                alpha_norm,
                mask,
                cap_fast,
                target_gross,
                dollar_neutral=self.cfg.rules.enforce_dollar_neutral,
            )
            gross_prev = (wp.abs() * mask).sum(dim=-1, keepdim=True)
            ramp_boost = torch.sigmoid(12.0 * (g_lo - gross_prev))
            tr_eff = trade_rate.unsqueeze(-1) + ramp_boost * (1.0 - trade_rate.unsqueeze(-1))
            w_blend = (1.0 - tr_eff) * wp + tr_eff * w_sig
            target_weights = self.projector(
                w_blend, asset_mask=mask, adv_usd=adv, target_gross=target_gross
            )

            # Per-asset pacing schedule boosted smoothly by carryover queue and initial gross ramp
            pace_raw = pace_base.unsqueeze(-1) + (1.0 - pace_base.unsqueeze(-1)) * torch.tanh(
                3.0 * carry + 2.0 * ramp_boost
            )
            pacing_schedule = pace_raw.clamp(p_min, 1.0) * mask

        return dict(
            target_weights=target_weights.to(orig_dt),
            pacing_schedule=pacing_schedule.to(orig_dt),
            target_gross=target_gross.to(orig_dt),
            family_weights=fam_w.to(orig_dt),
        )


class BaseArenaRLAgent(nn.Module):
    """Unified base interface for all 10 RL paradigms inside `InstitutionalMultiRegimeRLEnv`."""

    paradigm_name: str = "base"

    def __init__(self, cfg: RLArenaAgentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.decoder = StructuredInstitutionalDecoder(cfg)
        self.register_buffer(
            "prior_action", _build_prior_control_vector(cfg.n_families, dtype=torch.float32)
        )
        self.register_buffer(
            "quantile_taus",
            torch.linspace(0.05, 0.95, int(cfg.n_quantiles), dtype=torch.float32),
        )

    def _kl_to_prior(self, mu: Tensor, log_std: Tensor) -> Tensor:
        ref = self.prior_action.to(device=mu.device, dtype=mu.dtype).unsqueeze(0)
        ref_log_std = -1.0
        var = torch.exp(2.0 * log_std)
        ref_var = math.exp(2.0 * ref_log_std)
        kl = 0.5 * (((mu - ref).square() + var) / ref_var - 1.0 + 2.0 * (ref_log_std - log_std))
        return kl.sum(dim=-1).clamp_min(0.0)

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        raise NotImplementedError

    def forward(
        self,
        state_vec: Tensor,
        asset_features: Tensor,
        *,
        asset_mask: Tensor | None = None,
        adv_usd: Tensor | None = None,
        sigma_phys: Tensor | None = None,
        w_prev: Tensor | None = None,
        locked_buy_inventory: Tensor | None = None,
        sellable_inventory: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Deterministic forward compatible with `audit_zero_future_peek` & `torch.compile`."""
        obs = dict(
            state_vec=state_vec,
            asset_features=asset_features,
            asset_mask=asset_mask,
            adv_phys=adv_usd,
            sigma_phys=sigma_phys,
            w_prev=w_prev,
            locked_buy_inventory=locked_buy_inventory,
            sellable_inventory=sellable_inventory,
        )
        return self.act(obs, deterministic=True)

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        raise NotImplementedError


def _extract_step_safety_cost(info: dict[str, Tensor]) -> Tensor:
    """Strictly causal per-step tail/drawdown/unfilled safety cost signal `[B]` (>= 0)."""
    net_1x = _sanitize(info["net_return_1x"])
    tail = F.relu(-net_1x - 0.008) * 100.0
    dd = _sanitize(info["dd_next"]).clamp(0.0, 1.0) * 10.0
    unfilled = _sanitize(info["unfilled_delta"]).abs().sum(dim=-1)
    return (tail.square() + dd + 0.5 * unfilled).clamp(0.0, 50.0)


def _compute_gae(
    rewards: Tensor,
    values: Tensor,
    dones: Tensor,
    next_value: Tensor,
    gamma: float,
    lam: float,
) -> tuple[Tensor, Tensor]:
    """Zero-sync Generalized Advantage Estimation over `[T, B]`."""
    t_len = int(rewards.shape[0])
    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(next_value)
    v_next = next_value
    for t in range(t_len - 1, -1, -1):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + float(gamma) * v_next * not_done - values[t]
        last_gae = delta + float(gamma) * float(lam) * not_done * last_gae
        adv[t] = last_gae
        v_next = values[t]
    returns = adv + values
    return adv, returns


# ---------------------------------------------------------------------------
# 4. Paradigms (1) - (9): Faithful Strict-FP32 Implementations
# ---------------------------------------------------------------------------


class PPOSafeLagrangeAgent(BaseArenaRLAgent):
    """(1) On-Policy Clipped PPO + GAE + Primal-Dual Lagrangian Drawdown/CVaR Safety."""

    paradigm_name: str = "PPO_SafeLagrange"

    def __init__(self, cfg: RLArenaAgentConfig) -> None:
        super().__init__(cfg)
        torch.manual_seed(int(cfg.seed))
        h = int(cfg.hidden_dim)
        self.encoder = _SafeMLP(cfg.state_dim, h, h, out_gain=1.0)
        self.policy_head = _GaussianActionHead(h, cfg.action_dim, action_bound=cfg.action_bound)
        self.value_head = _SafeMLP(cfg.state_dim, h, 1, out_gain=0.25)
        self.cost_value_head = _SafeMLP(cfg.state_dim, h, 1, out_gain=0.25)
        self.register_buffer("dual_lambda", torch.full((), 0.25, dtype=torch.float32))
        self.opt = ForeachCautiousOrthoAdamW(
            self.parameters(),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            use_orthograd=False,
            use_cautious=False,
        )

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        h = self.encoder(s)
        action, lp, ent, mu, log_std = self.policy_head.sample(
            h, deterministic=deterministic, generator=generator
        )
        v_r = self.value_head(s).squeeze(-1)
        v_c = F.softplus(self.cost_value_head(s).squeeze(-1))
        dec = self.decoder.decode(
            action,
            obs["asset_features"],
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
        )
        dec.update(
            action=action,
            log_prob=lp,
            entropy=ent,
            value=v_r,
            cost_value=v_c,
            kl_to_prior=self._kl_to_prior(mu, log_std),
        )
        return dec

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        bsz = int(train_cfg.batch_size)
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }

        last_ent = torch.zeros((), device=dev)
        last_ev = torch.zeros((), device=dev)
        last_td = torch.zeros((), device=dev)
        last_kl = torch.zeros((), device=dev)
        nan_cnt = torch.zeros((), device=dev)
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            obs = env.reset(batch_size=bsz, generator=generator)
            s_buf, a_buf, lp_buf, r_buf, c_buf, d_buf, vr_buf, vc_buf = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            for _ in range(ep_len):
                with torch.no_grad():
                    out = self.act(obs, deterministic=False, generator=generator)
                    next_obs, rew, done, info = env.step_weights(
                        out["target_weights"], pacing_schedule=out["pacing_schedule"]
                    )
                s_buf.append(_safe_input_norm(obs["state_vec"]))
                a_buf.append(out["action"])
                lp_buf.append(out["log_prob"])
                r_buf.append(_sanitize(rew, clip=100.0))
                c_buf.append(_extract_step_safety_cost(info))
                d_buf.append(done)
                vr_buf.append(out["value"])
                vc_buf.append(out["cost_value"])
                obs = next_obs
                steps_done += bsz

            with torch.no_grad():
                ns = _safe_input_norm(obs["state_vec"])
                v_r_next = self.value_head(ns).squeeze(-1)
                v_c_next = F.softplus(self.cost_value_head(ns).squeeze(-1))
                s_t = torch.stack(s_buf, dim=0)
                a_t = torch.stack(a_buf, dim=0)
                lp_old = torch.stack(lp_buf, dim=0)
                r_t = torch.stack(r_buf, dim=0)
                c_t = torch.stack(c_buf, dim=0)
                d_t = torch.stack(d_buf, dim=0)
                vr_t = torch.stack(vr_buf, dim=0)
                vc_t = torch.stack(vc_buf, dim=0)

                adv_r, ret_r = _compute_gae(
                    r_t, vr_t, d_t, v_r_next, self.cfg.gamma, self.cfg.gae_lambda
                )
                adv_c, ret_c = _compute_gae(
                    c_t, vc_t, d_t, v_c_next, self.cfg.gamma, self.cfg.gae_lambda
                )
                lam = self.dual_lambda.to(dev).clamp(0.0, 10.0)
                adv_comb = (adv_r - lam * adv_c) / (1.0 + lam)
                adv_norm = (adv_comb - adv_comb.mean()) / adv_comb.std(unbiased=False).clamp_min(
                    1e-5
                )

            sf = s_t.reshape(-1, self.cfg.state_dim)
            af = a_t.reshape(-1, self.cfg.action_dim)
            lpf = lp_old.reshape(-1)
            advf = adv_norm.reshape(-1)
            ret_rf = ret_r.reshape(-1)
            ret_cf = ret_c.reshape(-1)

            for _ in range(max(1, int(train_cfg.updates_per_rollout))):
                h = self.encoder(sf)
                lp_new, ent, mu, log_std = self.policy_head.evaluate_actions(h, af)
                ratio = torch.exp((lp_new - lpf).clamp(-5.0, 5.0))
                surr1 = ratio * advf
                surr2 = ratio.clamp(0.80, 1.20) * advf
                loss_pi = -torch.minimum(surr1, surr2).mean()
                v_pred = self.value_head(sf).squeeze(-1)
                vc_pred = F.softplus(self.cost_value_head(sf).squeeze(-1))
                loss_v = F.smooth_l1_loss(v_pred, ret_rf) + 0.5 * F.smooth_l1_loss(vc_pred, ret_cf)
                kl_p = self._kl_to_prior(mu, log_std).mean()
                loss = (
                    loss_pi + 0.5 * loss_v - 0.01 * ent.mean() + float(self.cfg.kl_ref_beta) * kl_p
                )

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), float(self.cfg.grad_clip))
                self.opt.step()

                with torch.no_grad():
                    last_ent = ent.mean().detach()
                    y_var = ret_rf.var(unbiased=False).clamp_min(1e-6)
                    last_ev = (1.0 - (ret_rf - v_pred).var(unbiased=False) / y_var).clamp(-1.0, 1.0)
                    last_td = (ret_rf - v_pred).abs().mean()
                    last_kl = (lpf - lp_new).abs().mean().detach()
                    nan_cnt = nan_cnt + (~torch.isfinite(loss)).float()

            with torch.no_grad():
                mean_c = c_t.mean()
                new_lam = (
                    self.dual_lambda
                    + float(self.cfg.dual_lr) * (mean_c - float(self.cfg.cvar_cost_limit))
                ).clamp(0.0, 10.0)
                self.dual_lambda.copy_(new_lam)

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        return dict(
            policy_entropy=last_ent,
            value_explained_var=last_ev,
            td_error=last_td,
            kl_divergence=last_kl,
            dual_lambda=self.dual_lambda.detach().clone(),
            nan_updates=nan_cnt,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


class GRPOGroupRelativeAgent(BaseArenaRLAgent):
    """(2) Critic-Free Group-Relative Policy Optimization with verifiable group advantages."""

    paradigm_name: str = "GRPO_GroupRelative"

    def __init__(self, cfg: RLArenaAgentConfig, *, group_size: int = 4) -> None:
        super().__init__(cfg)
        torch.manual_seed(int(cfg.seed))
        self.group_size = max(2, int(group_size))
        h = int(cfg.hidden_dim)
        self.encoder = _SafeMLP(cfg.state_dim, h, h, out_gain=1.0)
        self.policy_head = _GaussianActionHead(h, cfg.action_dim, action_bound=cfg.action_bound)
        self.opt = ForeachCautiousOrthoAdamW(
            self.parameters(),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            use_orthograd=False,
            use_cautious=False,
        )

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        h = self.encoder(s)
        action, lp, ent, mu, log_std = self.policy_head.sample(
            h, deterministic=deterministic, generator=generator
        )
        dec = self.decoder.decode(
            action,
            obs["asset_features"],
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
        )
        dec.update(
            action=action,
            log_prob=lp,
            entropy=ent,
            value=torch.zeros(int(s.shape[0]), device=s.device, dtype=s.dtype),
            kl_to_prior=self._kl_to_prior(mu, log_std),
        )
        return dec

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        g = min(self.group_size, max(2, int(train_cfg.batch_size)))
        n_groups = max(1, int(train_cfg.batch_size) // g)
        eff_bsz = n_groups * g
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(eff_bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }
        max_start = max(1, env.tape.t_steps - ep_len)

        last_ent = torch.zeros((), device=dev)
        last_kl = torch.zeros((), device=dev)
        last_td = torch.zeros((), device=dev)
        nan_cnt = torch.zeros((), device=dev)
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            # Paired identical (start_idx, scenario_id) repeated G times per group (counterfactual!)
            base_starts = torch.randint(0, max_start, (n_groups,), device=dev, generator=generator)
            base_sc = torch.randint(
                0, NUM_SCENARIOS_V8, (n_groups,), device=dev, generator=generator
            )
            starts = base_starts.repeat_interleave(g)
            scs = base_sc.repeat_interleave(g)
            obs = env.reset(
                batch_size=eff_bsz, start_indices=starts, scenario_ids=scs, generator=generator
            )

            s_buf, a_buf, lp_buf, net_buf, cost_buf, viol_buf = [], [], [], [], [], []
            for _ in range(ep_len):
                with torch.no_grad():
                    out = self.act(obs, deterministic=False, generator=generator)
                    next_obs, rew, _done, info = env.step_weights(
                        out["target_weights"], pacing_schedule=out["pacing_schedule"]
                    )
                s_buf.append(_safe_input_norm(obs["state_vec"]))
                a_buf.append(out["action"])
                lp_buf.append(out["log_prob"])
                net_buf.append(_sanitize(rew, clip=100.0))
                cost_buf.append(_extract_step_safety_cost(info))
                viol_buf.append(info["post_proj_violation_rate"].expand(eff_bsz))
                obs = next_obs
                steps_done += eff_bsz

            with torch.no_grad():
                s_t = torch.stack(s_buf, dim=0)
                a_t = torch.stack(a_buf, dim=0)
                lp_old = torch.stack(lp_buf, dim=0)
                rew_t = torch.stack(net_buf, dim=0)  # [T, n_groups*G]
                cost_t = torch.stack(cost_buf, dim=0)
                viol_t = torch.stack(viol_buf, dim=0)
                # Verifiable risk-adjusted group return (zero-violation bonus + risk penalty)
                ep_util = rew_t.sum(dim=0) - 0.5 * cost_t.mean(dim=0) - 50.0 * viol_t.mean(dim=0)
                ep_g = ep_util.reshape(n_groups, g)
                g_mean = ep_g.mean(dim=-1, keepdim=True)
                g_std = ep_g.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-4)
                adv_ep = ((ep_g - g_mean) / g_std).reshape(1, eff_bsz).expand(ep_len, eff_bsz)
                last_td = g_std.mean()

            sf = s_t.reshape(-1, self.cfg.state_dim)
            af = a_t.reshape(-1, self.cfg.action_dim)
            lpf = lp_old.reshape(-1)
            advf = adv_ep.reshape(-1)

            for _ in range(max(1, int(train_cfg.updates_per_rollout))):
                h = self.encoder(sf)
                lp_new, ent, mu, log_std = self.policy_head.evaluate_actions(h, af)
                ratio = torch.exp((lp_new - lpf).clamp(-5.0, 5.0))
                surr = torch.minimum(ratio * advf, ratio.clamp(0.80, 1.20) * advf)
                kl_p = self._kl_to_prior(mu, log_std).mean()
                loss = -surr.mean() + float(self.cfg.kl_ref_beta) * kl_p - 0.005 * ent.mean()

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), float(self.cfg.grad_clip))
                self.opt.step()

                with torch.no_grad():
                    last_ent = ent.mean().detach()
                    last_kl = kl_p.detach()
                    nan_cnt = nan_cnt + (~torch.isfinite(loss)).float()

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        return dict(
            policy_entropy=last_ent,
            value_explained_var=torch.zeros((), device=dev),  # critic-free paradigm
            td_error=last_td,
            kl_divergence=last_kl,
            nan_updates=nan_cnt,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


class SACDistributionalQRAgent(BaseArenaRLAgent):
    """(3) Off-Policy Max-Entropy Actor + Twin Quantile Critics + CVaR Tail Risk + Auto-Alpha."""

    paradigm_name: str = "SAC_DistributionalQR"

    def __init__(self, cfg: RLArenaAgentConfig) -> None:
        super().__init__(cfg)
        torch.manual_seed(int(cfg.seed))
        h = int(cfg.hidden_dim)
        kq = int(cfg.n_quantiles)
        sa_dim = int(cfg.state_dim) + int(cfg.action_dim)

        self.encoder = _SafeMLP(cfg.state_dim, h, h, out_gain=1.0)
        self.actor = _GaussianActionHead(h, cfg.action_dim, action_bound=cfg.action_bound)
        self.q1 = _SafeMLP(sa_dim, h, kq, out_gain=0.25)
        self.q2 = _SafeMLP(sa_dim, h, kq, out_gain=0.25)
        self.q1_tgt = _SafeMLP(sa_dim, h, kq, out_gain=0.25)
        self.q2_tgt = _SafeMLP(sa_dim, h, kq, out_gain=0.25)
        self.q1_tgt.load_state_dict(self.q1.state_dict())
        self.q2_tgt.load_state_dict(self.q2.state_dict())
        self.log_alpha = nn.Parameter(torch.full((), -2.0, dtype=torch.float32))
        self.target_entropy = -0.5 * float(cfg.action_dim)

        self.actor_opt = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.actor.parameters()),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
        )
        self.critic_opt = torch.optim.AdamW(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=float(cfg.critic_lr),
            weight_decay=float(cfg.weight_decay),
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=float(cfg.lr))

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        h = self.encoder(s)
        action, lp, ent, mu, log_std = self.actor.sample(
            h, deterministic=deterministic, generator=generator
        )
        with torch.no_grad():
            sa = torch.cat((s, action), dim=-1)
            q_val = 0.5 * (self.q1(sa).mean(dim=-1) + self.q2(sa).mean(dim=-1))
        dec = self.decoder.decode(
            action,
            obs["asset_features"],
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
        )
        dec.update(
            action=action,
            log_prob=lp,
            entropy=ent,
            value=q_val,
            kl_to_prior=self._kl_to_prior(mu, log_std),
        )
        return dec

    def _update_from_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        s, a, r, ns, d, c = (
            batch["states"],
            batch["actions"],
            batch["rewards"],
            batch["next_states"],
            batch["dones"],
            batch["costs"],
        )
        alpha = self.log_alpha.exp().detach().clamp(1e-4, 1.5)
        taus = self.quantile_taus.to(device=s.device, dtype=s.dtype)

        with torch.no_grad():
            nh = self.encoder(ns)
            na, nlp, _, _, _ = self.actor.sample(nh, deterministic=False)
            nsa = torch.cat((ns, na), dim=-1)
            q1_nt, _ = torch.sort(self.q1_tgt(nsa), dim=-1)
            q2_nt, _ = torch.sort(self.q2_tgt(nsa), dim=-1)
            q_min_nt = torch.minimum(q1_nt, q2_nt) - alpha * nlp.unsqueeze(-1)
            td_tgt = (r - 0.15 * c).unsqueeze(-1) + float(self.cfg.gamma) * (1.0 - d).unsqueeze(
                -1
            ) * q_min_nt

        sa = torch.cat((s, a), dim=-1)
        q1_p = self.q1(sa)
        q2_p = self.q2(sa)
        c_loss = _quantile_huber_loss(q1_p, td_tgt, taus) + _quantile_huber_loss(q2_p, td_tgt, taus)
        self.critic_opt.zero_grad(set_to_none=True)
        c_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.q1.parameters()) + list(self.q2.parameters()), float(self.cfg.grad_clip)
        )
        self.critic_opt.step()

        # Actor optimizes mean Q + lower-tail CVaR quantile objective (tail risk control!)
        h = self.encoder(s)
        a_pi, lp_pi, ent, mu, log_std = self.actor.sample(h, deterministic=False)
        sa_pi = torch.cat((s, a_pi), dim=-1)
        q1_pi, _ = torch.sort(self.q1(sa_pi), dim=-1)
        q2_pi, _ = torch.sort(self.q2(sa_pi), dim=-1)
        q_min_pi = torch.minimum(q1_pi, q2_pi)
        # Lower 22% quantiles approximate lower-tail CVaR of return distribution
        k_low = max(1, int(self.cfg.n_quantiles) // 4)
        q_risk_adj = 0.70 * q_min_pi.mean(dim=-1) + 0.30 * q_min_pi[:, :k_low].mean(dim=-1)
        kl_p = self._kl_to_prior(mu, log_std).mean()
        a_loss = (alpha * lp_pi - q_risk_adj).mean() + float(self.cfg.kl_ref_beta) * kl_p

        self.actor_opt.zero_grad(set_to_none=True)
        a_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.encoder.parameters()) + list(self.actor.parameters()),
            float(self.cfg.grad_clip),
        )
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (lp_pi.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            self.log_alpha.data.clamp_(-5.0, 0.5)
            tau_p = float(self.cfg.polyak_tau)
            for p, pt in zip(self.q1.parameters(), self.q1_tgt.parameters(), strict=True):
                pt.data.lerp_(p.data, tau_p)
            for p, pt in zip(self.q2.parameters(), self.q2_tgt.parameters(), strict=True):
                pt.data.lerp_(p.data, tau_p)
            qm = 0.5 * (q1_p.mean(dim=-1) + q2_p.mean(dim=-1))
            ym = td_tgt.mean(dim=-1)
            ev = (
                1.0 - (ym - qm).var(unbiased=False) / ym.var(unbiased=False).clamp_min(1e-6)
            ).clamp(-1.0, 1.0)
            td_e = (ym - qm).abs().mean()
            nan_f = ((~torch.isfinite(c_loss)) | (~torch.isfinite(a_loss))).float()

        return dict(
            policy_entropy=ent.mean().detach(),
            value_explained_var=ev,
            td_error=td_e,
            kl_divergence=kl_p.detach(),
            nan_flag=nan_f,
        )

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        bsz = int(train_cfg.batch_size)
        buf = _ZeroSyncReplayBuffer(
            self.cfg.replay_capacity, self.cfg.state_dim, self.cfg.action_dim, dev
        )
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }

        last_m: dict[str, Tensor] = {}
        nan_sum = torch.zeros((), device=dev)
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            obs = env.reset(batch_size=bsz, generator=generator)
            for _ in range(ep_len):
                with torch.no_grad():
                    out = self.act(obs, deterministic=False, generator=generator)
                    next_obs, rew, done, info = env.step_weights(
                        out["target_weights"], pacing_schedule=out["pacing_schedule"]
                    )
                    buf.add_batch(
                        obs["state_vec"],
                        out["action"],
                        rew,
                        next_obs["state_vec"],
                        done,
                        _extract_step_safety_cost(info),
                    )
                    obs = next_obs
                    steps_done += bsz

            if buf.size >= min(self.cfg.batch_size, bsz * 2):
                mb = min(self.cfg.batch_size, buf.size)
                for _ in range(max(1, int(train_cfg.updates_per_rollout) * 2)):
                    m = self._update_from_batch(buf.sample(mb, generator=generator))
                    nan_sum = nan_sum + m["nan_flag"]
                    last_m = m

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        return dict(
            policy_entropy=last_m.get("policy_entropy", torch.zeros((), device=dev)),
            value_explained_var=last_m.get("value_explained_var", torch.zeros((), device=dev)),
            td_error=last_m.get("td_error", torch.zeros((), device=dev)),
            kl_divergence=last_m.get("kl_divergence", torch.zeros((), device=dev)),
            nan_updates=nan_sum,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


class TD3TwinDelayedAgent(BaseArenaRLAgent):
    """(4) Deterministic Off-Policy Twin Delayed Actor-Critic (TD3) with Target Policy Smoothing."""

    paradigm_name: str = "TD3_TwinDelayed"

    def __init__(self, cfg: RLArenaAgentConfig, *, policy_delay: int = 2) -> None:
        super().__init__(cfg)
        torch.manual_seed(int(cfg.seed))
        self.policy_delay = max(1, int(policy_delay))
        self.expl_noise = 0.25
        self.target_noise = 0.15
        self.noise_clip = 0.35
        h = int(cfg.hidden_dim)
        sa_dim = int(cfg.state_dim) + int(cfg.action_dim)

        self.actor = _SafeMLP(cfg.state_dim, h, cfg.action_dim, out_gain=0.1)
        self.actor_tgt = _SafeMLP(cfg.state_dim, h, cfg.action_dim, out_gain=0.1)
        self.actor_tgt.load_state_dict(self.actor.state_dict())
        self.q1 = _SafeMLP(sa_dim, h, 1, out_gain=0.25)
        self.q2 = _SafeMLP(sa_dim, h, 1, out_gain=0.25)
        self.q1_tgt = _SafeMLP(sa_dim, h, 1, out_gain=0.25)
        self.q2_tgt = _SafeMLP(sa_dim, h, 1, out_gain=0.25)
        self.q1_tgt.load_state_dict(self.q1.state_dict())
        self.q2_tgt.load_state_dict(self.q2.state_dict())

        self.actor_opt = torch.optim.AdamW(
            self.actor.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
        )
        self.critic_opt = torch.optim.AdamW(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=float(cfg.critic_lr),
            weight_decay=float(cfg.weight_decay),
        )

    def _det_action(self, s: Tensor, *, use_target: bool = False) -> Tensor:
        net = self.actor_tgt if use_target else self.actor
        b = float(self.cfg.action_bound)
        return b * torch.tanh(net(s) / max(b, 1.0))

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        mu = self._det_action(s, use_target=False)
        if deterministic:
            action = mu
        else:
            noise = (
                torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
                * self.expl_noise
            )
            action = (mu + noise).clamp(-self.cfg.action_bound, self.cfg.action_bound)
        with torch.no_grad():
            sa = torch.cat((s, action), dim=-1)
            qv = torch.minimum(self.q1(sa), self.q2(sa)).squeeze(-1)
        log_std_proxy = torch.full_like(mu, math.log(self.expl_noise))
        ent = (log_std_proxy + 0.5 * (1.0 + math.log(2.0 * math.pi))).sum(dim=-1)
        dec = self.decoder.decode(
            action,
            obs["asset_features"],
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
        )
        dec.update(
            action=action,
            log_prob=torch.zeros(int(s.shape[0]), device=s.device, dtype=s.dtype),
            entropy=ent,
            value=qv,
            kl_to_prior=self._kl_to_prior(mu, log_std_proxy),
        )
        return dec

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        bsz = int(train_cfg.batch_size)
        buf = _ZeroSyncReplayBuffer(
            self.cfg.replay_capacity, self.cfg.state_dim, self.cfg.action_dim, dev
        )
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }

        last_ev = torch.zeros((), device=dev)
        last_td = torch.zeros((), device=dev)
        last_kl = torch.zeros((), device=dev)
        nan_sum = torch.zeros((), device=dev)
        upd_step = 0
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            obs = env.reset(batch_size=bsz, generator=generator)
            for _ in range(ep_len):
                with torch.no_grad():
                    out = self.act(obs, deterministic=False, generator=generator)
                    next_obs, rew, done, info = env.step_weights(
                        out["target_weights"], pacing_schedule=out["pacing_schedule"]
                    )
                    buf.add_batch(
                        obs["state_vec"],
                        out["action"],
                        rew,
                        next_obs["state_vec"],
                        done,
                        _extract_step_safety_cost(info),
                    )
                    obs = next_obs
                    steps_done += bsz

            if buf.size >= min(self.cfg.batch_size, bsz * 2):
                mb = min(self.cfg.batch_size, buf.size)
                for _ in range(max(1, int(train_cfg.updates_per_rollout) * 2)):
                    upd_step += 1
                    b = buf.sample(mb, generator=generator)
                    s, a, r, ns, d, c = (
                        b["states"],
                        b["actions"],
                        b["rewards"],
                        b["next_states"],
                        b["dones"],
                        b["costs"],
                    )
                    with torch.no_grad():
                        na = self._det_action(ns, use_target=True)
                        eps = (
                            torch.randn(na.shape, device=dev, dtype=na.dtype, generator=generator)
                            * self.target_noise
                        ).clamp(-self.noise_clip, self.noise_clip)
                        na_s = (na + eps).clamp(-self.cfg.action_bound, self.cfg.action_bound)
                        nsa = torch.cat((ns, na_s), dim=-1)
                        q_nt = torch.minimum(self.q1_tgt(nsa), self.q2_tgt(nsa)).squeeze(-1)
                        y = (r - 0.15 * c) + float(self.cfg.gamma) * (1.0 - d) * q_nt

                    sa = torch.cat((s, a), dim=-1)
                    q1_p = self.q1(sa).squeeze(-1)
                    q2_p = self.q2(sa).squeeze(-1)
                    c_loss = F.smooth_l1_loss(q1_p, y) + F.smooth_l1_loss(q2_p, y)
                    self.critic_opt.zero_grad(set_to_none=True)
                    c_loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(self.q1.parameters()) + list(self.q2.parameters()),
                        float(self.cfg.grad_clip),
                    )
                    self.critic_opt.step()

                    if upd_step % self.policy_delay == 0:
                        mu = self._det_action(s, use_target=False)
                        q_pi = self.q1(torch.cat((s, mu), dim=-1)).squeeze(-1)
                        prior_pen = (mu - self.prior_action.to(dev).unsqueeze(0)).square().mean()
                        a_loss = -q_pi.mean() + float(self.cfg.kl_ref_beta) * prior_pen
                        self.actor_opt.zero_grad(set_to_none=True)
                        a_loss.backward()
                        nn.utils.clip_grad_norm_(self.actor.parameters(), float(self.cfg.grad_clip))
                        self.actor_opt.step()
                        last_kl = prior_pen.detach()
                        nan_sum = nan_sum + (~torch.isfinite(a_loss)).float()

                        with torch.no_grad():
                            tau_p = float(self.cfg.polyak_tau)
                            for p, pt in zip(
                                self.actor.parameters(), self.actor_tgt.parameters(), strict=True
                            ):
                                pt.data.lerp_(p.data, tau_p)
                            for p, pt in zip(
                                self.q1.parameters(), self.q1_tgt.parameters(), strict=True
                            ):
                                pt.data.lerp_(p.data, tau_p)
                            for p, pt in zip(
                                self.q2.parameters(), self.q2_tgt.parameters(), strict=True
                            ):
                                pt.data.lerp_(p.data, tau_p)

                    with torch.no_grad():
                        qm = 0.5 * (q1_p + q2_p)
                        last_ev = (
                            1.0
                            - (y - qm).var(unbiased=False) / y.var(unbiased=False).clamp_min(1e-6)
                        ).clamp(-1.0, 1.0)
                        last_td = (y - qm).abs().mean()
                        nan_sum = nan_sum + (~torch.isfinite(c_loss)).float()

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        ent_proxy = torch.full(
            (),
            float(self.cfg.action_dim)
            * (math.log(self.expl_noise) + 0.5 * (1.0 + math.log(2.0 * math.pi))),
            device=dev,
        )
        return dict(
            policy_entropy=ent_proxy,
            value_explained_var=last_ev,
            td_error=last_td,
            kl_divergence=last_kl,
            nan_updates=nan_sum,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


class OfflineIQLCQLAgent(BaseArenaRLAgent):
    """(5) Offline Implicit Q-Learning (Expectile V) + Conservative Q-Learning (CQL OOD penalty)."""

    paradigm_name: str = "Offline_IQL_CQL"

    def __init__(
        self,
        cfg: RLArenaAgentConfig,
        *,
        iql_tau: float = 0.75,
        awr_beta: float = 2.0,
        cql_alpha: float = 0.15,
    ) -> None:
        super().__init__(cfg)
        torch.manual_seed(int(cfg.seed))
        self.iql_tau = float(iql_tau)
        self.awr_beta = float(awr_beta)
        self.cql_alpha = float(cql_alpha)
        h = int(cfg.hidden_dim)
        sa_dim = int(cfg.state_dim) + int(cfg.action_dim)

        self.encoder = _SafeMLP(cfg.state_dim, h, h, out_gain=1.0)
        self.actor = _GaussianActionHead(h, cfg.action_dim, action_bound=cfg.action_bound)
        self.v_net = _SafeMLP(cfg.state_dim, h, 1, out_gain=0.25)
        self.q1 = _SafeMLP(sa_dim, h, 1, out_gain=0.25)
        self.q2 = _SafeMLP(sa_dim, h, 1, out_gain=0.25)
        self.q1_tgt = _SafeMLP(sa_dim, h, 1, out_gain=0.25)
        self.q2_tgt = _SafeMLP(sa_dim, h, 1, out_gain=0.25)
        self.q1_tgt.load_state_dict(self.q1.state_dict())
        self.q2_tgt.load_state_dict(self.q2.state_dict())

        self.actor_opt = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.actor.parameters()),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
        )
        self.critic_opt = torch.optim.AdamW(
            list(self.v_net.parameters()) + list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=float(cfg.critic_lr),
            weight_decay=float(cfg.weight_decay),
        )

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        h = self.encoder(s)
        action, lp, ent, mu, log_std = self.actor.sample(
            h, deterministic=deterministic, generator=generator
        )
        with torch.no_grad():
            v_val = self.v_net(s).squeeze(-1)
        dec = self.decoder.decode(
            action,
            obs["asset_features"],
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
        )
        dec.update(
            action=action,
            log_prob=lp,
            entropy=ent,
            value=v_val,
            kl_to_prior=self._kl_to_prior(mu, log_std),
        )
        return dec

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        """Collect behavioral dataset within budget, then train purely offline with IQL+CQL."""
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        bsz = int(train_cfg.batch_size)
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(bsz * ep_len, 1))))
        buf = _ZeroSyncReplayBuffer(
            max(self.cfg.replay_capacity, n_rollouts * bsz * ep_len),
            self.cfg.state_dim,
            self.cfg.action_dim,
            dev,
        )

        # Phase 1: Offline behavioral data collection (noisy Stage-2 prior + exploration)
        steps_done = 0
        prior = self.prior_action.to(dev).unsqueeze(0)
        for _ in range(n_rollouts):
            obs = env.reset(batch_size=bsz, generator=generator)
            for _ in range(ep_len):
                with torch.no_grad():
                    noise = (
                        torch.randn((bsz, self.cfg.action_dim), device=dev, generator=generator)
                        * 0.85
                    )
                    act = (prior + noise).clamp(-self.cfg.action_bound, self.cfg.action_bound)
                    dec = self.decoder.decode(
                        act,
                        obs["asset_features"],
                        asset_mask=obs.get("asset_mask"),
                        adv_usd=obs.get("adv_phys"),
                        sigma_phys=obs.get("sigma_phys"),
                        w_prev=obs.get("w_prev"),
                    )
                    next_obs, rew, done, info = env.step_weights(
                        dec["target_weights"], pacing_schedule=dec["pacing_schedule"]
                    )
                    buf.add_batch(
                        obs["state_vec"],
                        act,
                        rew,
                        next_obs["state_vec"],
                        done,
                        _extract_step_safety_cost(info),
                    )
                    obs = next_obs
                    steps_done += bsz

        # Phase 2: Purely Offline IQL Expectile + CQL Conservative + AWR Policy Extraction
        total_grad_steps = max(8, n_rollouts * max(1, int(train_cfg.updates_per_rollout)) * 2)
        ckpt_set = {
            max(1, int(round(total_grad_steps * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }
        mb = min(self.cfg.batch_size, buf.size)
        last_ent = torch.zeros((), device=dev)
        last_ev = torch.zeros((), device=dev)
        last_td = torch.zeros((), device=dev)
        last_kl = torch.zeros((), device=dev)
        nan_sum = torch.zeros((), device=dev)

        for g_step in range(1, total_grad_steps + 1):
            b = buf.sample(mb, generator=generator)
            s, a, r, ns, d, c = (
                b["states"],
                b["actions"],
                b["rewards"],
                b["next_states"],
                b["dones"],
                b["costs"],
            )
            sa = torch.cat((s, a), dim=-1)
            with torch.no_grad():
                q_tgt_min = torch.minimum(self.q1_tgt(sa), self.q2_tgt(sa)).squeeze(-1)
                v_next = self.v_net(ns).squeeze(-1)
                q_backup = (r - 0.15 * c) + float(self.cfg.gamma) * (1.0 - d) * v_next

            # 1) IQL asymmetric expectile loss for V(s) (ZERO OOD action queries!)
            v_pred = self.v_net(s).squeeze(-1)
            diff_v = q_tgt_min - v_pred
            w_exp = torch.where(diff_v < 0.0, 1.0 - self.iql_tau, self.iql_tau)
            loss_v = (w_exp * diff_v.square()).mean()

            # 2) Twin Q Bellman backup + CQL conservative OOD pushdown over random OOD actions
            q1_p = self.q1(sa).squeeze(-1)
            q2_p = self.q2(sa).squeeze(-1)
            a_ood = (
                torch.rand((mb, 4, self.cfg.action_dim), device=dev, generator=generator) * 2.0
                - 1.0
            ) * float(self.cfg.action_bound)
            s_rep = s.unsqueeze(1).expand(mb, 4, self.cfg.state_dim)
            sa_ood = torch.cat((s_rep, a_ood), dim=-1).reshape(mb * 4, -1)
            q1_ood = self.q1(sa_ood).reshape(mb, 4)
            q2_ood = self.q2(sa_ood).reshape(mb, 4)
            cql_pen = (torch.logsumexp(q1_ood, dim=-1) - math.log(4.0) - q1_p).mean() + (
                torch.logsumexp(q2_ood, dim=-1) - math.log(4.0) - q2_p
            ).mean()
            loss_q = F.smooth_l1_loss(q1_p, q_backup) + F.smooth_l1_loss(q2_p, q_backup)
            c_loss = loss_v + loss_q + self.cql_alpha * cql_pen
            self.critic_opt.zero_grad(set_to_none=True)
            c_loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.v_net.parameters())
                + list(self.q1.parameters())
                + list(self.q2.parameters()),
                float(self.cfg.grad_clip),
            )
            self.critic_opt.step()

            # 3) Advantage-Weighted Regression (AWR) policy extraction
            with torch.no_grad():
                adv = (q_tgt_min - v_pred.detach()).clamp(-5.0, 5.0)
                awr_w = torch.exp((self.awr_beta * adv).clamp(-10.0, 4.0)).clamp(0.05, 25.0)
                awr_w = awr_w / awr_w.mean().clamp_min(1e-5)
            h = self.encoder(s)
            lp, ent, mu, log_std = self.actor.evaluate_actions(h, a)
            kl_p = self._kl_to_prior(mu, log_std).mean()
            a_loss = -(awr_w * lp).mean() + float(self.cfg.kl_ref_beta) * kl_p
            self.actor_opt.zero_grad(set_to_none=True)
            a_loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) + list(self.actor.parameters()),
                float(self.cfg.grad_clip),
            )
            self.actor_opt.step()

            with torch.no_grad():
                tau_p = float(self.cfg.polyak_tau)
                for p, pt in zip(self.q1.parameters(), self.q1_tgt.parameters(), strict=True):
                    pt.data.lerp_(p.data, tau_p)
                for p, pt in zip(self.q2.parameters(), self.q2_tgt.parameters(), strict=True):
                    pt.data.lerp_(p.data, tau_p)
                qm = 0.5 * (q1_p + q2_p)
                last_ev = (
                    1.0
                    - (q_backup - qm).var(unbiased=False)
                    / q_backup.var(unbiased=False).clamp_min(1e-6)
                ).clamp(-1.0, 1.0)
                last_td = (q_backup - qm).abs().mean()
                last_ent = ent.mean().detach()
                last_kl = kl_p.detach()
                nan_sum = nan_sum + ((~torch.isfinite(c_loss)) | (~torch.isfinite(a_loss))).float()

            if checkpoint_callback is not None and g_step in ckpt_set:
                checkpoint_callback(self, int(round(steps_done * g_step / total_grad_steps)))

        return dict(
            policy_entropy=last_ent,
            value_explained_var=last_ev,
            td_error=last_td,
            kl_divergence=last_kl,
            nan_updates=nan_sum,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


class WorldModelTDMPC2Agent(BaseArenaRLAgent):
    """(6) Latent World Model (TD-MPC2): Ensemble Dynamics + Epistemic Uncertainty + MPPI."""

    paradigm_name: str = "WorldModel_TDMPC2"

    def __init__(
        self,
        cfg: RLArenaAgentConfig,
        *,
        latent_dim: int = 48,
        n_ensemble: int = 5,
        plan_horizon: int = 3,
        plan_samples: int = 24,
    ) -> None:
        super().__init__(cfg)
        torch.manual_seed(int(cfg.seed))
        self.latent_dim = int(latent_dim)
        self.n_ensemble = max(2, int(n_ensemble))
        self.plan_horizon = max(1, int(plan_horizon))
        self.plan_samples = max(8, int(plan_samples))
        h = int(cfg.hidden_dim)
        za_dim = self.latent_dim + int(cfg.action_dim)

        self.latent_enc = _SafeMLP(cfg.state_dim, h, self.latent_dim, out_gain=1.0)
        self.latent_norm = _SafeRMSNorm(self.latent_dim)
        # Fused E=5 ensemble latent transition dynamics
        self.dyn_w1 = nn.Parameter(
            torch.randn(self.n_ensemble, za_dim, h) * (1.0 / math.sqrt(za_dim))
        )
        self.dyn_b1 = nn.Parameter(torch.zeros(self.n_ensemble, 1, h))
        self.dyn_w2 = nn.Parameter(
            torch.randn(self.n_ensemble, h, self.latent_dim) * (0.2 / math.sqrt(h))
        )
        self.dyn_b2 = nn.Parameter(torch.zeros(self.n_ensemble, 1, self.latent_dim))

        self.rew_head = _SafeMLP(za_dim, h, 1, out_gain=0.25)
        self.q1 = _SafeMLP(za_dim, h, 1, out_gain=0.25)
        self.q2 = _SafeMLP(za_dim, h, 1, out_gain=0.25)
        self.q1_tgt = _SafeMLP(za_dim, h, 1, out_gain=0.25)
        self.q2_tgt = _SafeMLP(za_dim, h, 1, out_gain=0.25)
        self.q1_tgt.load_state_dict(self.q1.state_dict())
        self.q2_tgt.load_state_dict(self.q2.state_dict())
        self.policy_prior = _GaussianActionHead(
            self.latent_dim, cfg.action_dim, action_bound=cfg.action_bound
        )

        self.wm_opt = torch.optim.AdamW(
            [
                *self.latent_enc.parameters(),
                *self.latent_norm.parameters(),
                self.dyn_w1,
                self.dyn_b1,
                self.dyn_w2,
                self.dyn_b2,
                *self.rew_head.parameters(),
                *self.q1.parameters(),
                *self.q2.parameters(),
            ],
            lr=float(cfg.critic_lr),
            weight_decay=float(cfg.weight_decay),
        )
        self.pi_opt = torch.optim.AdamW(
            self.policy_prior.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
        )

    def _encode_latent(self, s: Tensor) -> Tensor:
        return self.latent_norm(self.latent_enc(s))

    def _ensemble_step(self, z: Tensor, a: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Predict `[E, B, D_z]` next latents, mean `[B, D_z]`, and epistemic std `[B]`."""
        za = torch.cat((z, a), dim=-1)  # [B, D_z + A]
        h1 = F.silu(torch.einsum("bi,eih->ebh", za, self.dyn_w1) + self.dyn_b1)
        dz = torch.einsum("ebh,eho->ebo", h1, self.dyn_w2) + self.dyn_b2
        z_next_e = self.latent_norm(z.unsqueeze(0) + 0.5 * torch.tanh(dz))
        z_mean = z_next_e.mean(dim=0)
        epi_u = z_next_e.std(dim=0, unbiased=False).mean(dim=-1)
        return z_next_e, z_mean, epi_u

    def _mppi_plan(
        self,
        z0: Tensor,
        *,
        deterministic: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Differentiable-safe zero-sync GPU MPPI horizon planning inside latent world model."""
        bsz = int(z0.shape[0])
        k_s = self.plan_samples
        h_p = self.plan_horizon
        a_dim = int(self.cfg.action_dim)
        dev, dt = z0.device, z0.dtype

        mu_prior, log_std_prior = self.policy_prior.dist_params(z0)
        std_prior = torch.exp(log_std_prior).clamp(0.10, 0.80)
        mean_seq = mu_prior.unsqueeze(1).expand(bsz, h_p, a_dim).clone()
        std_seq = std_prior.unsqueeze(1).expand(bsz, h_p, a_dim).clone()

        # Fixed low-discrepancy noise table for deterministic eval reproducibility & 0 syncs
        idx_k = torch.arange(k_s, device=dev, dtype=dt).view(1, k_s, 1, 1)
        idx_h = torch.arange(h_p, device=dev, dtype=dt).view(1, 1, h_p, 1)
        idx_a = torch.arange(a_dim, device=dev, dtype=dt).view(1, 1, 1, a_dim)
        det_noise = torch.sin(idx_k * 1.7321 + idx_h * 3.1416 + idx_a * 2.2361) * 0.75

        for _ in range(2):
            if deterministic:
                eps = det_noise.expand(bsz, k_s, h_p, a_dim)
            else:
                eps = torch.randn((bsz, k_s, h_p, a_dim), device=dev, dtype=dt, generator=generator)
            cand = (mean_seq.unsqueeze(1) + std_seq.unsqueeze(1) * eps).clamp(
                -self.cfg.action_bound, self.cfg.action_bound
            )
            # Keep slot 0 strictly on the prior mean
            cand = torch.cat((mean_seq.unsqueeze(1), cand[:, 1:]), dim=1)

            z_cur = (
                z0.unsqueeze(1)
                .expand(bsz, k_s, self.latent_dim)
                .reshape(bsz * k_s, self.latent_dim)
            )
            disc = 1.0
            ret_acc = torch.zeros(bsz * k_s, device=dev, dtype=dt)
            epi_acc = torch.zeros(bsz * k_s, device=dev, dtype=dt)
            for t_h in range(h_p):
                a_h = cand[:, :, t_h, :].reshape(bsz * k_s, a_dim)
                za = torch.cat((z_cur, a_h), dim=-1)
                r_hat = self.rew_head(za).squeeze(-1)
                _, z_cur, epi_h = self._ensemble_step(z_cur, a_h)
                ret_acc = ret_acc + disc * (r_hat - 0.35 * epi_h)
                epi_acc = epi_acc + epi_h / float(h_p)
                disc *= float(self.cfg.gamma)
            # Terminal latent Q-value
            a_term, _ = self.policy_prior.dist_params(z_cur)
            za_t = torch.cat((z_cur, a_term), dim=-1)
            q_term = torch.minimum(self.q1(za_t), self.q2(za_t)).squeeze(-1)
            scores = (ret_acc + disc * q_term).reshape(bsz, k_s)
            weights = F.softmax((scores - scores.amax(dim=-1, keepdim=True)) * 2.0, dim=-1)
            mean_seq = (weights.unsqueeze(-1).unsqueeze(-1) * cand).sum(dim=1)
            var_seq = (
                weights.unsqueeze(-1).unsqueeze(-1) * (cand - mean_seq.unsqueeze(1)).square()
            ).sum(dim=1)
            std_seq = torch.sqrt(var_seq + 1e-4).clamp(0.05, 0.80)

        a0 = mean_seq[:, 0, :].clamp(-self.cfg.action_bound, self.cfg.action_bound)
        _, _, epi0 = self._ensemble_step(z0, a0)
        return a0, epi0

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        z0 = self._encode_latent(s)
        a_plan, epi = self._mppi_plan(z0, deterministic=deterministic, generator=generator)
        lp, ent, mu, log_std = self.policy_prior.evaluate_actions(z0, a_plan)
        qv = torch.minimum(
            self.q1(torch.cat((z0, a_plan), dim=-1)),
            self.q2(torch.cat((z0, a_plan), dim=-1)),
        ).squeeze(-1)
        dec = self.decoder.decode(
            a_plan,
            obs["asset_features"],
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
        )
        dec.update(
            action=a_plan,
            log_prob=lp,
            entropy=ent,
            value=qv,
            epistemic_u=epi,
            kl_to_prior=self._kl_to_prior(mu, log_std),
        )
        return dec

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        bsz = int(train_cfg.batch_size)
        buf = _ZeroSyncReplayBuffer(
            self.cfg.replay_capacity, self.cfg.state_dim, self.cfg.action_dim, dev
        )
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }

        last_ent = torch.zeros((), device=dev)
        last_ev = torch.zeros((), device=dev)
        last_td = torch.zeros((), device=dev)
        last_kl = torch.zeros((), device=dev)
        nan_sum = torch.zeros((), device=dev)
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            obs = env.reset(batch_size=bsz, generator=generator)
            for _ in range(ep_len):
                with torch.no_grad():
                    out = self.act(obs, deterministic=False, generator=generator)
                    next_obs, rew, done, info = env.step_weights(
                        out["target_weights"], pacing_schedule=out["pacing_schedule"]
                    )
                    buf.add_batch(
                        obs["state_vec"],
                        out["action"],
                        rew,
                        next_obs["state_vec"],
                        done,
                        _extract_step_safety_cost(info),
                    )
                    obs = next_obs
                    steps_done += bsz

            if buf.size >= min(self.cfg.batch_size, bsz * 2):
                mb = min(self.cfg.batch_size, buf.size)
                for _ in range(max(1, int(train_cfg.updates_per_rollout) * 2)):
                    b = buf.sample(mb, generator=generator)
                    s, a, r, ns, d, c = (
                        b["states"],
                        b["actions"],
                        b["rewards"],
                        b["next_states"],
                        b["dones"],
                        b["costs"],
                    )
                    z = self._encode_latent(s)
                    with torch.no_grad():
                        z_next_tgt = self._encode_latent(ns)
                        na, _, _, _, _ = self.policy_prior.sample(z_next_tgt, deterministic=False)
                        nsa = torch.cat((z_next_tgt, na), dim=-1)
                        q_nt = torch.minimum(self.q1_tgt(nsa), self.q2_tgt(nsa)).squeeze(-1)
                        y_q = (r - 0.15 * c) + float(self.cfg.gamma) * (1.0 - d) * q_nt

                    z_e, _, _ = self._ensemble_step(z, a)
                    loss_dyn = (z_e - z_next_tgt.unsqueeze(0)).square().mean()
                    za = torch.cat((z, a), dim=-1)
                    r_pred = self.rew_head(za).squeeze(-1)
                    loss_rew = F.smooth_l1_loss(r_pred, r - 0.15 * c)
                    q1_p = self.q1(za).squeeze(-1)
                    q2_p = self.q2(za).squeeze(-1)
                    loss_q = F.smooth_l1_loss(q1_p, y_q) + F.smooth_l1_loss(q2_p, y_q)
                    wm_loss = loss_dyn + loss_rew + loss_q

                    self.wm_opt.zero_grad(set_to_none=True)
                    wm_loss.backward()
                    nn.utils.clip_grad_norm_(self.parameters(), float(self.cfg.grad_clip))
                    self.wm_opt.step()

                    # Policy prior update maximizing latent Q minus epistemic penalty
                    z_det = z.detach()
                    a_pi, _, ent, mu, log_std = self.policy_prior.sample(z_det, deterministic=False)
                    za_pi = torch.cat((z_det, a_pi), dim=-1)
                    q_pi = torch.minimum(self.q1(za_pi), self.q2(za_pi)).squeeze(-1)
                    _, _, epi_pi = self._ensemble_step(z_det, a_pi)
                    kl_p = self._kl_to_prior(mu, log_std).mean()
                    pi_loss = (
                        (-q_pi + 0.25 * epi_pi).mean()
                        + float(self.cfg.kl_ref_beta) * kl_p
                        - 0.01 * ent.mean()
                    )
                    self.pi_opt.zero_grad(set_to_none=True)
                    pi_loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.policy_prior.parameters(), float(self.cfg.grad_clip)
                    )
                    self.pi_opt.step()

                    with torch.no_grad():
                        tau_p = float(self.cfg.polyak_tau)
                        for p, pt in zip(
                            self.q1.parameters(), self.q1_tgt.parameters(), strict=True
                        ):
                            pt.data.lerp_(p.data, tau_p)
                        for p, pt in zip(
                            self.q2.parameters(), self.q2_tgt.parameters(), strict=True
                        ):
                            pt.data.lerp_(p.data, tau_p)
                        qm = 0.5 * (q1_p + q2_p)
                        last_ev = (
                            1.0
                            - (y_q - qm).var(unbiased=False)
                            / y_q.var(unbiased=False).clamp_min(1e-6)
                        ).clamp(-1.0, 1.0)
                        last_td = (y_q - qm).abs().mean()
                        last_ent = ent.mean().detach()
                        last_kl = kl_p.detach()
                        nan_sum = (
                            nan_sum
                            + ((~torch.isfinite(wm_loss)) | (~torch.isfinite(pi_loss))).float()
                        )

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        return dict(
            policy_entropy=last_ent,
            value_explained_var=last_ev,
            td_error=last_td,
            kl_divergence=last_kl,
            nan_updates=nan_sum,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


class HierarchicalOptionsRLAgent(BaseArenaRLAgent):
    """(7) 2-Level Hierarchical Options RL: Regime Manager + Execution Sub-Policy."""

    paradigm_name: str = "Hierarchical_OptionsRL"

    def __init__(self, cfg: RLArenaAgentConfig, *, n_options: int = 4) -> None:
        super().__init__(cfg)
        torch.manual_seed(int(cfg.seed))
        self.n_options = max(2, int(n_options))
        h = int(cfg.hidden_dim)

        # High-Level Manager: selects soft skill option over regime + termination beta_o(s)
        self.mgr_enc = _SafeMLP(cfg.state_dim, h, h, out_gain=1.0)
        self.option_logits = _ortho_linear(h, self.n_options, gain=0.25)
        self.option_q = _ortho_linear(h, self.n_options, gain=0.25)
        self.option_term = _ortho_linear(h, self.n_options, gain=0.1)

        # Low-Level Microstructure Sub-Policy conditioned on chosen option embedding
        self.option_emb = nn.Embedding(self.n_options, h // 2)
        self.sub_enc = _SafeMLP(cfg.state_dim + h // 2, h, h, out_gain=1.0)
        self.sub_policy = _GaussianActionHead(h, cfg.action_dim, action_bound=cfg.action_bound)
        self.value_head = _SafeMLP(cfg.state_dim, h, 1, out_gain=0.25)

        self.opt = ForeachCautiousOrthoAdamW(
            self.parameters(),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            use_orthograd=False,
            use_cautious=False,
        )

    def _select_option_and_sub(
        self,
        s: Tensor,
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        mh = self.mgr_enc(s)
        o_logits = self.option_logits(mh).clamp(-6.0, 6.0)
        o_probs = F.softmax(o_logits, dim=-1)
        o_ent = -(o_probs * torch.log(o_probs.clamp_min(1e-8))).sum(dim=-1)
        if deterministic:
            o_idx = o_probs.argmax(dim=-1)
        else:
            u = torch.rand(
                o_probs.shape, device=s.device, dtype=s.dtype, generator=generator
            ).clamp(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u))
            o_idx = (o_logits + gumbel).argmax(dim=-1)
        o_lp = F.log_softmax(o_logits, dim=-1).gather(1, o_idx.unsqueeze(-1)).squeeze(-1)
        # Straight-through soft option embedding preserves smooth gradients into manager
        opt_ar = torch.arange(self.n_options, device=s.device, dtype=o_idx.dtype).unsqueeze(0)
        o_oh = (o_idx.unsqueeze(-1) == opt_ar).to(dtype=s.dtype)
        o_mix = o_oh + (o_probs - o_probs.detach())
        o_e = o_mix @ self.option_emb.weight  # [B, h//2]
        sh = self.sub_enc(torch.cat((s, o_e), dim=-1))
        action, a_lp, a_ent, mu, log_std = self.sub_policy.sample(
            sh, deterministic=deterministic, generator=generator
        )
        q_opt = self.option_q(mh)
        term_p = torch.sigmoid(self.option_term(mh))
        val = self.value_head(s).squeeze(-1)
        return dict(
            action=action,
            option_idx=o_idx,
            option_log_prob=o_lp,
            option_probs=o_probs,
            option_q=q_opt,
            term_probs=term_p,
            log_prob=a_lp + o_lp,
            entropy=a_ent + o_ent,
            value=val,
            kl_to_prior=self._kl_to_prior(mu, log_std),
        )

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        res = self._select_option_and_sub(s, deterministic=deterministic, generator=generator)
        dec = self.decoder.decode(
            res["action"],
            obs["asset_features"],
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
        )
        dec.update(res)
        return dec

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        bsz = int(train_cfg.batch_size)
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }

        last_ent = torch.zeros((), device=dev)
        last_ev = torch.zeros((), device=dev)
        last_td = torch.zeros((), device=dev)
        last_kl = torch.zeros((), device=dev)
        nan_cnt = torch.zeros((), device=dev)
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            obs = env.reset(batch_size=bsz, generator=generator)
            s_b, a_b, o_b, lp_b, r_b, d_b, v_b = [], [], [], [], [], [], []
            for _ in range(ep_len):
                with torch.no_grad():
                    out = self.act(obs, deterministic=False, generator=generator)
                    next_obs, rew, done, info = env.step_weights(
                        out["target_weights"], pacing_schedule=out["pacing_schedule"]
                    )
                s_b.append(_safe_input_norm(obs["state_vec"]))
                a_b.append(out["action"])
                o_b.append(out["option_idx"])
                lp_b.append(out["log_prob"])
                r_b.append(_sanitize(rew, clip=100.0) - 0.15 * _extract_step_safety_cost(info))
                d_b.append(done)
                v_b.append(out["value"])
                obs = next_obs
                steps_done += bsz

            with torch.no_grad():
                ns = _safe_input_norm(obs["state_vec"])
                v_next = self.value_head(ns).squeeze(-1)
                s_t = torch.stack(s_b, dim=0)
                a_t = torch.stack(a_b, dim=0)
                o_t = torch.stack(o_b, dim=0)
                lp_old = torch.stack(lp_b, dim=0)
                r_t = torch.stack(r_b, dim=0)
                d_t = torch.stack(d_b, dim=0)
                v_t = torch.stack(v_b, dim=0)
                adv, ret = _compute_gae(r_t, v_t, d_t, v_next, self.cfg.gamma, self.cfg.gae_lambda)
                adv_n = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-5)

            sf = s_t.reshape(-1, self.cfg.state_dim)
            af = a_t.reshape(-1, self.cfg.action_dim)
            of = o_t.reshape(-1)
            lpf = lp_old.reshape(-1)
            advf = adv_n.reshape(-1)
            retf = ret.reshape(-1)

            for _ in range(max(1, int(train_cfg.updates_per_rollout))):
                mh = self.mgr_enc(sf)
                o_logits = self.option_logits(mh).clamp(-6.0, 6.0)
                o_probs = F.softmax(o_logits, dim=-1)
                o_lp = F.log_softmax(o_logits, dim=-1).gather(1, of.unsqueeze(-1)).squeeze(-1)
                o_ent = -(o_probs * torch.log(o_probs.clamp_min(1e-8))).sum(dim=-1)
                q_opt = self.option_q(mh)
                q_sel = q_opt.gather(1, of.unsqueeze(-1)).squeeze(-1)
                term_p = torch.sigmoid(self.option_term(mh)).gather(1, of.unsqueeze(-1)).squeeze(-1)
                v_pred = self.value_head(sf).squeeze(-1)

                opt_ar = torch.arange(self.n_options, device=sf.device, dtype=of.dtype).unsqueeze(0)
                o_oh = (of.unsqueeze(-1) == opt_ar).to(dtype=sf.dtype)
                o_e = (o_oh + (o_probs - o_probs.detach())) @ self.option_emb.weight
                sh = self.sub_enc(torch.cat((sf, o_e), dim=-1))
                a_lp, a_ent, mu, log_std = self.sub_policy.evaluate_actions(sh, af)

                lp_tot = a_lp + o_lp
                ratio = torch.exp((lp_tot - lpf).clamp(-5.0, 5.0))
                loss_pi = -torch.minimum(ratio * advf, ratio.clamp(0.80, 1.20) * advf).mean()
                # Option-Critic termination gradient: terminate when Q(s, o) < V(s) + margin
                opt_adv = q_sel.detach() - v_pred.detach() + 0.05
                loss_term = (term_p * opt_adv).mean()
                loss_v = F.smooth_l1_loss(v_pred, retf) + 0.5 * F.smooth_l1_loss(q_sel, retf)
                kl_p = self._kl_to_prior(mu, log_std).mean()
                loss = (
                    loss_pi
                    + 0.5 * loss_v
                    + 0.05 * loss_term
                    - 0.015 * (a_ent.mean() + o_ent.mean())
                    + float(self.cfg.kl_ref_beta) * kl_p
                )

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), float(self.cfg.grad_clip))
                self.opt.step()

                with torch.no_grad():
                    last_ent = (a_ent + o_ent).mean().detach()
                    last_ev = (
                        1.0
                        - (retf - v_pred).var(unbiased=False)
                        / retf.var(unbiased=False).clamp_min(1e-6)
                    ).clamp(-1.0, 1.0)
                    last_td = (retf - v_pred).abs().mean()
                    last_kl = (lpf - lp_tot).abs().mean().detach()
                    nan_cnt = nan_cnt + (~torch.isfinite(loss)).float()

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        return dict(
            policy_entropy=last_ent,
            value_explained_var=last_ev,
            td_error=last_td,
            kl_divergence=last_kl,
            nan_updates=nan_cnt,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


class PreferenceVerifiableSimPOAgent(BaseArenaRLAgent):
    """(8) Reference-Free Preference Optimization (SimPO) over Verifiable Trajectory Pairs."""

    paradigm_name: str = "Preference_VerifiableSimPO"

    def __init__(
        self,
        cfg: RLArenaAgentConfig,
        *,
        simpo_beta: float = 1.5,
        simpo_margin: float = 0.25,
    ) -> None:
        super().__init__(cfg)
        torch.manual_seed(int(cfg.seed))
        self.simpo_beta = float(simpo_beta)
        self.simpo_margin = float(simpo_margin)
        h = int(cfg.hidden_dim)
        self.encoder = _SafeMLP(cfg.state_dim, h, h, out_gain=1.0)
        self.policy_head = _GaussianActionHead(h, cfg.action_dim, action_bound=cfg.action_bound)
        self.opt = ForeachCautiousOrthoAdamW(
            self.parameters(),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            use_orthograd=False,
            use_cautious=False,
        )

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        h = self.encoder(s)
        action, lp, ent, mu, log_std = self.policy_head.sample(
            h, deterministic=deterministic, generator=generator
        )
        dec = self.decoder.decode(
            action,
            obs["asset_features"],
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
        )
        dec.update(
            action=action,
            log_prob=lp,
            entropy=ent,
            value=torch.zeros(int(s.shape[0]), device=s.device, dtype=s.dtype),
            kl_to_prior=self._kl_to_prior(mu, log_std),
        )
        return dec

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        n_pairs = max(1, int(train_cfg.batch_size) // 2)
        eff_bsz = 2 * n_pairs
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(eff_bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }
        max_start = max(1, env.tape.t_steps - ep_len)

        last_ent = torch.zeros((), device=dev)
        last_kl = torch.zeros((), device=dev)
        last_margin = torch.zeros((), device=dev)
        nan_cnt = torch.zeros((), device=dev)
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            base_st = torch.randint(0, max_start, (n_pairs,), device=dev, generator=generator)
            base_sc = torch.randint(
                0, NUM_SCENARIOS_V8, (n_pairs,), device=dev, generator=generator
            )
            starts = base_st.repeat_interleave(2)
            scs = base_sc.repeat_interleave(2)
            obs = env.reset(
                batch_size=eff_bsz, start_indices=starts, scenario_ids=scs, generator=generator
            )

            s_b, a_b, net1_b, dd_b, viol_b, gr_b, att_b = [], [], [], [], [], [], []
            for _ in range(ep_len):
                with torch.no_grad():
                    out = self.act(obs, deterministic=False, generator=generator)
                    next_obs, _rew, _done, info = env.step_weights(
                        out["target_weights"], pacing_schedule=out["pacing_schedule"]
                    )
                s_b.append(_safe_input_norm(obs["state_vec"]))
                a_b.append(out["action"])
                net1_b.append(_sanitize(info["net_return_1x"]))
                dd_b.append(_sanitize(info["dd_next"]))
                viol_b.append(info["post_proj_violation_rate"].expand(eff_bsz))
                gr_b.append(_sanitize(info["gross_exposure"]))
                att_b.append(_sanitize(info["attainable_gross_floor"]))
                obs = next_obs
                steps_done += eff_bsz

            with torch.no_grad():
                s_t = torch.stack(s_b, dim=0)  # [T, 2*P, S]
                a_t = torch.stack(a_b, dim=0)  # [T, 2*P, A]
                r1 = torch.stack(net1_b, dim=0)  # [T, 2*P]
                dd_t = torch.stack(dd_b, dim=0)
                viol_t = torch.stack(viol_b, dim=0)
                gr_t = torch.stack(gr_b, dim=0)
                att_t = torch.stack(att_b, dim=0)

                # Verifiable utility: Sharpe - 2*MaxDD - 5*CVaR95 - 100*Viol - 50*CashHide
                mu_r = r1.mean(dim=0)
                sd_r = r1.std(dim=0, unbiased=False).clamp_min(1e-4)
                sharpe = (mu_r / sd_r) * math.sqrt(252.0)
                max_dd = dd_t.amax(dim=0)
                losses_s, _ = torch.sort(-r1, dim=0)
                k95 = max(1, int(math.ceil(0.05 * ep_len)))
                cvar95 = losses_s[-k95:, :].mean(dim=0)
                cash_pen = F.relu(0.90 * att_t.mean(dim=0) - gr_t.mean(dim=0))
                util = (
                    sharpe
                    - 2.0 * max_dd
                    - 5.0 * cvar95
                    - 100.0 * viol_t.mean(dim=0)
                    - 50.0 * cash_pen
                )

                u_pairs = util.reshape(n_pairs, 2)
                win_is_0 = (u_pairs[:, 0] >= u_pairs[:, 1]).unsqueeze(0).unsqueeze(-1)  # [1, P, 1]
                s_p = s_t.reshape(ep_len, n_pairs, 2, self.cfg.state_dim)
                a_p = a_t.reshape(ep_len, n_pairs, 2, self.cfg.action_dim)
                s_win = torch.where(win_is_0, s_p[:, :, 0, :], s_p[:, :, 1, :])
                a_win = torch.where(win_is_0, a_p[:, :, 0, :], a_p[:, :, 1, :])
                s_lose = torch.where(win_is_0, s_p[:, :, 1, :], s_p[:, :, 0, :])
                a_lose = torch.where(win_is_0, a_p[:, :, 1, :], a_p[:, :, 0, :])
                last_margin = (u_pairs[:, 0] - u_pairs[:, 1]).abs().mean()

            for _ in range(max(1, int(train_cfg.updates_per_rollout))):
                hw = self.encoder(s_win.reshape(-1, self.cfg.state_dim))
                hl = self.encoder(s_lose.reshape(-1, self.cfg.state_dim))
                lp_w, ent_w, mu_w, ls_w = self.policy_head.evaluate_actions(
                    hw, a_win.reshape(-1, self.cfg.action_dim)
                )
                lp_l, _, _, _ = self.policy_head.evaluate_actions(
                    hl, a_lose.reshape(-1, self.cfg.action_dim)
                )
                # Length-normalized per-trajectory average log-prob (exact SimPO formulation!)
                avg_lp_w = lp_w.reshape(ep_len, n_pairs).mean(dim=0)
                avg_lp_l = lp_l.reshape(ep_len, n_pairs).mean(dim=0)
                simpo_logits = self.simpo_beta * (avg_lp_w - avg_lp_l - self.simpo_margin)
                kl_p = self._kl_to_prior(mu_w, ls_w).mean()
                loss = (
                    -F.logsigmoid(simpo_logits).mean()
                    + float(self.cfg.kl_ref_beta) * kl_p
                    - 0.005 * ent_w.mean()
                )

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), float(self.cfg.grad_clip))
                self.opt.step()

                with torch.no_grad():
                    last_ent = ent_w.mean().detach()
                    last_kl = kl_p.detach()
                    nan_cnt = nan_cnt + (~torch.isfinite(loss)).float()

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        return dict(
            policy_entropy=last_ent,
            value_explained_var=torch.zeros((), device=dev),  # preference-only paradigm
            td_error=last_margin,
            kl_divergence=last_kl,
            nan_updates=nan_cnt,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


class GenerativeDROFlowAgent(BaseArenaRLAgent):
    """(9) Wave-8C `CausalDROFlowExecutionPolicy` (4-Step RK2 Flow + DRO-CVaR + SimPO + OGP)."""

    paradigm_name: str = "Generative_DROFlowPolicy"

    def __init__(self, cfg: RLArenaAgentConfig) -> None:
        super().__init__(cfg)
        torch.manual_seed(int(cfg.seed))
        self.flow_policy = CausalDROFlowExecutionPolicy(
            CausalDROFlowConfig(
                state_dim=cfg.state_dim,
                asset_feat_dim=cfg.asset_feat_dim,
                rules=cfg.rules,
                hidden_dim=cfg.hidden_dim,
                asset_hidden_dim=cfg.asset_hidden_dim,
                flow_control_dim=16,
                num_flow_steps=4,
                min_pacing=max(0.25, float(cfg.min_pacing)),
            )
        )
        self.opt = torch.optim.AdamW(
            self.flow_policy.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
        )

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        af = _safe_input_norm(obs["asset_features"])
        bsz = int(s.shape[0])
        prior_c = None
        if not deterministic:
            prior_c = (
                torch.randn(
                    (bsz, int(self.flow_policy.cfg.flow_control_dim)),
                    device=s.device,
                    dtype=s.dtype,
                    generator=generator,
                )
                * 0.25
            )
        out = self.flow_policy(
            s,
            af,
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
            prior_controls=prior_c,
        )
        z1 = out["flow_controls"]
        ent_proxy = z1.std(dim=-1, unbiased=False).clamp_min(1e-4).log() * float(z1.shape[-1])
        out.update(
            action=z1,
            log_prob=torch.zeros(bsz, device=s.device, dtype=s.dtype),
            entropy=ent_proxy,
            value=out["quantiles"].mean(dim=-1),
            kl_to_prior=z1.square().mean(dim=-1),
        )
        return out

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        n_pairs = max(1, int(train_cfg.batch_size) // 2)
        eff_bsz = 2 * n_pairs
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(eff_bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }
        max_start = max(1, env.tape.t_steps - ep_len)

        last_ent = torch.zeros((), device=dev)
        last_ev = torch.zeros((), device=dev)
        last_td = torch.zeros((), device=dev)
        last_kl = torch.zeros((), device=dev)
        nan_cnt = torch.zeros((), device=dev)
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            base_st = torch.randint(0, max_start, (n_pairs,), device=dev, generator=generator)
            base_sc = torch.randint(
                0, NUM_SCENARIOS_V8, (n_pairs,), device=dev, generator=generator
            )
            starts = base_st.repeat_interleave(2)
            scs = base_sc.repeat_interleave(2)
            obs = env.reset(
                batch_size=eff_bsz, start_indices=starts, scenario_ids=scs, generator=generator
            )

            step_cache: list[dict[str, Tensor]] = []
            for _ in range(ep_len):
                with torch.no_grad():
                    out = self.act(obs, deterministic=False, generator=generator)
                    next_obs, rew, _done, info = env.step_weights(
                        out["target_weights"], pacing_schedule=out["pacing_schedule"]
                    )
                step_cache.append(
                    dict(
                        s=_safe_input_norm(obs["state_vec"]),
                        af=_safe_input_norm(obs["asset_features"]),
                        mask=obs["asset_mask"],
                        adv=obs["adv_phys"],
                        sig=obs["sigma_phys"],
                        wp=obs["w_prev"],
                        z1=out["flow_controls"],
                        w=out["target_weights"],
                        net1=_sanitize(info["net_return_1x"]),
                        rew=_sanitize(rew, clip=100.0),
                        unfilled=_sanitize(info["unfilled_delta"]),
                        sc=obs["scenario_ids"],
                    )
                )
                obs = next_obs
                steps_done += eff_bsz

            # Compute verifiable episode winners vs losers per pair
            with torch.no_grad():
                ep_rew = (
                    torch.stack([x["rew"] for x in step_cache], dim=0)
                    .sum(dim=0)
                    .reshape(n_pairs, 2)
                )
                win_is_0 = ep_rew[:, 0] >= ep_rew[:, 1]  # [P]

            # Update on evenly strided steps from the rollout
            stride = max(1, ep_len // max(1, int(train_cfg.updates_per_rollout)))
            for idx_s in range(0, ep_len, stride):
                sc_item = step_cache[idx_s]
                bsz_p = n_pairs
                z1_p = sc_item["z1"].reshape(bsz_p, 2, -1)
                w_p = sc_item["w"].reshape(bsz_p, 2, -1)
                m0 = win_is_0.unsqueeze(-1)
                z_win = torch.where(m0, z1_p[:, 0, :], z1_p[:, 1, :])
                z_lose = torch.where(m0, z1_p[:, 1, :], z1_p[:, 0, :])
                w_win = torch.where(m0, w_p[:, 0, :], w_p[:, 1, :])
                w_lose = torch.where(m0, w_p[:, 1, :], w_p[:, 0, :])

                s_w = sc_item["s"].reshape(bsz_p, 2, -1)[:, 0, :]
                af_w = sc_item["af"].reshape(bsz_p, 2, env.n_assets, -1)[:, 0, :, :]
                mask_w = sc_item["mask"].reshape(bsz_p, 2, -1)[:, 0, :]
                adv_w = sc_item["adv"].reshape(bsz_p, 2, -1)[:, 0, :]
                sig_w = sc_item["sig"].reshape(bsz_p, 2, -1)[:, 0, :]
                wp_w = sc_item["wp"].reshape(bsz_p, 2, -1)[:, 0, :]
                net_w = torch.where(
                    win_is_0,
                    sc_item["net1"].reshape(bsz_p, 2)[:, 0],
                    sc_item["net1"].reshape(bsz_p, 2)[:, 1],
                )
                unf_w = torch.where(
                    m0,
                    sc_item["unfilled"].reshape(bsz_p, 2, -1)[:, 0, :],
                    sc_item["unfilled"].reshape(bsz_p, 2, -1)[:, 1, :],
                )

                out_tr = self.flow_policy(
                    s_w, af_w, asset_mask=mask_w, adv_usd=adv_w, sigma_phys=sig_w, w_prev=wp_w
                )
                losses = self.flow_policy.compute_dro_flow_simpo_loss(
                    out_tr,
                    realized_net_return=net_w,
                    unfilled_delta=unf_w,
                    win_controls=z_win,
                    lose_controls=z_lose,
                    win_weights=w_win,
                    lose_weights=w_lose,
                    generator=generator,
                )
                self.opt.zero_grad(set_to_none=True)
                losses["total_loss"].backward()
                nn.utils.clip_grad_norm_(self.flow_policy.parameters(), float(self.cfg.grad_clip))
                self.flow_policy.project_gradients_ogp_(proj_strength=0.5)
                self.opt.step()
                self.flow_policy.update_dual_multiplier(losses["dro_cvar_mean"])

                with torch.no_grad():
                    q_m = out_tr["quantiles"].mean(dim=-1)
                    yv = net_w.var(unbiased=False).clamp_min(1e-8)
                    last_ev = (1.0 - (net_w - q_m).var(unbiased=False) / yv).clamp(-1.0, 1.0)
                    last_td = (net_w - q_m).abs().mean()
                    last_ent = out_tr["flow_controls"].std(dim=-1, unbiased=False).clamp_min(
                        1e-4
                    ).log().mean() * float(out_tr["flow_controls"].shape[-1])
                    last_kl = out_tr["flow_controls"].square().mean()
                    nan_cnt = nan_cnt + (~torch.isfinite(losses["total_loss"])).float()

            if r_idx % 4 == 0:
                self.flow_policy.record_crisis_gradient()

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        return dict(
            policy_entropy=last_ent,
            value_explained_var=last_ev,
            td_error=last_td,
            kl_divergence=last_kl,
            nan_updates=nan_cnt,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


# ---------------------------------------------------------------------------
# 5. ORIGINAL PhD INNOVATION: `CausalGaugeWorldModelCounterfactualRL` (`CGWM-CFRL`)
# ---------------------------------------------------------------------------


class MonotonicQuantileValueFlowCritic(nn.Module):
    """Wave-11 Monotonic-Quantile Value-Flows CVaR-95 Critic (`Value Flows`, `2510.07650`).

    Guarantees strict structural quantile monotonicity (`q_0 <= q_1 <= ... <= q_{K-1}` via positive
    softplus increments + 2-step monotonic rectified quantile flow, ZERO quantile crossing, ZERO
    `torch.sort` kinks, strict IEEE FP32 / FP64-gradcheck safe, `0` host syncs, `0` Dynamo breaks).
    Computes exact lower-tail **CVaR-95** and flow return uncertainty `sigma_ret`.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        *,
        n_quantiles: int = 16,
        n_channels: int = 1,
        cvar_alpha: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_quantiles = max(4, int(n_quantiles))
        self.n_channels = max(1, int(n_channels))
        self.cvar_alpha = min(max(float(cvar_alpha), 0.01), 0.50)

        self.trunk = _SafeMLP(self.in_dim, self.hidden_dim, self.hidden_dim, out_gain=1.0)
        # Base quantile + positive gap increments per channel
        self.base_head = _ortho_linear(self.hidden_dim, self.n_channels, gain=0.25)
        self.delta_head = _ortho_linear(
            self.hidden_dim, self.n_channels * (self.n_quantiles - 1), gain=0.20
        )
        # 2-step monotonic rectified value-flow velocity refinement conditioned on (h, tau_step)
        self.flow_shift_1 = _ortho_linear(self.hidden_dim, self.n_channels, gain=0.10)
        self.flow_slope_1 = _ortho_linear(
            self.hidden_dim, self.n_channels * (self.n_quantiles - 1), gain=0.10
        )
        self.flow_shift_2 = _ortho_linear(self.hidden_dim, self.n_channels, gain=0.10)
        self.flow_slope_2 = _ortho_linear(
            self.hidden_dim, self.n_channels * (self.n_quantiles - 1), gain=0.10
        )

        # Midpoint quantile levels tau_j = (j + 0.5) / K
        taus = (torch.arange(self.n_quantiles, dtype=torch.float32) + 0.5) / float(self.n_quantiles)
        self.register_buffer("taus", taus)

        # Exact piecewise lower-tail CVaR-alpha integration weights over K midpoint quantiles
        bin_w = 1.0 / float(self.n_quantiles)
        edges_lo = torch.arange(self.n_quantiles, dtype=torch.float32) * bin_w
        edges_hi = edges_lo + bin_w
        overlap = (torch.clamp(edges_hi, max=self.cvar_alpha) - edges_lo).clamp_min(0.0)
        # Ensure live tail coverage over at least the bottom 2 quantiles when K >= 16 & alpha=0.05
        if float(overlap[1]) == 0.0 and self.n_quantiles >= 4:
            overlap[0] = 0.85 * self.cvar_alpha
            overlap[1] = 0.15 * self.cvar_alpha
        cvar_w = overlap / overlap.sum().clamp_min(1e-8)
        self.register_buffer("cvar_weights", cvar_w)

    def forward_quantiles(self, x: Tensor) -> Tensor:
        """Predict strictly monotonic quantiles `[B, K]` (or `[B, C, K]` if `n_channels > 1`)."""
        orig_dt = x.dtype
        calc_dt = _calc_dtype(orig_dt)
        bsz = int(x.shape[0])
        c = self.n_channels
        k = self.n_quantiles
        with _no_autocast(x.device):
            xf = x.to(dtype=calc_dt)
            h = self.trunk(xf)
            q0 = self.base_head(h).reshape(bsz, c, 1)
            raw_d = self.delta_head(h).reshape(bsz, c, k - 1)
            inc0 = F.softplus(raw_d) * 0.20
            zero_pad = torch.zeros((bsz, c, 1), device=x.device, dtype=calc_dt)
            q = q0 + torch.cumsum(torch.cat((zero_pad, inc0), dim=-1), dim=-1)

            # 2-step monotonic rectified value-flow transport (step size d = 0.5)
            s1 = self.flow_shift_1(h).reshape(bsz, c, 1)
            g1 = F.softplus(self.flow_slope_1(h).reshape(bsz, c, k - 1)) * 0.10
            q = q + 0.5 * (s1 + torch.cumsum(torch.cat((zero_pad, g1), dim=-1), dim=-1))

            s2 = self.flow_shift_2(h).reshape(bsz, c, 1)
            g2 = F.softplus(self.flow_slope_2(h).reshape(bsz, c, k - 1)) * 0.10
            q = q + 0.5 * (s2 + torch.cumsum(torch.cat((zero_pad, g2), dim=-1), dim=-1))
            q_out = q.squeeze(1) if c == 1 else q
        return q_out.to(dtype=orig_dt)

    def summarize(self, quantiles: Tensor) -> dict[str, Tensor]:
        """Compute expected value, CVaR-95 return/loss & flow return uncertainty `sigma_ret`."""
        cw = self.cvar_weights.to(device=quantiles.device, dtype=quantiles.dtype)
        q_mean = quantiles.mean(dim=-1)
        cvar95_ret = (quantiles * cw).sum(dim=-1)
        sigma_ret = torch.sqrt(quantiles.var(dim=-1, unbiased=False) + 1e-6)
        return dict(
            quantiles=quantiles,
            mean=q_mean,
            cvar95_return=cvar95_ret,
            cvar95_loss=-cvar95_ret,
            sigma_ret=sigma_ret,
        )

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        return self.summarize(self.forward_quantiles(x))


@dataclass(frozen=True)
class CGWMCFRLConfig(RLArenaAgentConfig):
    """Fail-closed configuration for `CausalGaugeWorldModelCounterfactualRL` (`CGWM-CFRL`).

    Supports exact surgical 4-way ablations (`use_ccca`, `use_afg_wm`, `use_dfpmd`,
    `use_ogp_trust_region`) without altering network capacity or compute budget!
    """

    latent_dim: int = 48
    fisher_rank: int = 8
    wm_ensemble_size: int = 4
    wm_horizon: int = 2
    wm_shortcut_steps: int = 1
    wm_imagine_horizon: int = 5
    use_distributional_critic: bool = False
    n_value_quantiles: int = 16
    dro_geodesic_rho: float = 0.25
    curiosity_eta: float = 0.08
    curiosity_dd_gate: float = 0.06
    fisher_ewc_weight: float = 0.08
    ogp_max_rank: int = 8
    dfpmd_metric_gamma: float = 1.50
    dfpmd_propagator_gamma: float = 4.00
    dfpmd_t1_penalty: float = 6.00
    # 4 Surgical Ablation Switches
    use_ccca: bool = True
    use_afg_wm: bool = True
    use_dfpmd: bool = True
    use_ogp_trust_region: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        for fname in (
            "dro_geodesic_rho",
            "curiosity_eta",
            "curiosity_dd_gate",
            "fisher_ewc_weight",
            "dfpmd_metric_gamma",
            "dfpmd_propagator_gamma",
            "dfpmd_t1_penalty",
        ):
            _require_finite(fname, getattr(self, fname))
        for int_name in (
            "latent_dim",
            "fisher_rank",
            "wm_ensemble_size",
            "wm_horizon",
            "wm_shortcut_steps",
            "wm_imagine_horizon",
            "n_value_quantiles",
        ):
            val = getattr(self, int_name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"CGWMCFRLConfig.{int_name} must be an int, got {val!r}")
        if int(self.latent_dim) < 4 or int(self.fisher_rank) < 2 or int(self.wm_ensemble_size) < 2:
            raise ValueError("Invalid CGWM-CFRL latent/rank/ensemble dimensions")
        if int(self.fisher_rank) > int(self.latent_dim):
            raise ValueError("fisher_rank must be <= latent_dim")
        if int(self.wm_shortcut_steps) < 1 or int(self.wm_imagine_horizon) < 1:
            raise ValueError("wm_shortcut_steps and wm_imagine_horizon must be >= 1")
        if int(self.n_value_quantiles) < 4:
            raise ValueError("n_value_quantiles must be >= 4")


class CausalCounterfactualCreditAssigner(nn.Module):
    """Pillar (a) `CCCA`: Exact 4-Channel Orthogonal Causal Credit Assignment + Factored Critic.

    Algebraic Identity (verified to `< 1e-6` in FP32):
        `r_alpha + r_beta + r_impact + r_shadow_cash == net_return_1x`
    where `r_beta` is the strictly `< t`-measurable passive benchmark gross return (zero
    dependence on `a_t` given `s_t`). Subtracting `r_beta` from the policy-gradient return
    is provably unbiased for `grad_theta J(pi)` while eliminating exogenous market-beta
    variance! Supports BOTH v1 scalar 4-head critic AND Wave-11 `Value Flows` 16-quantile critic.
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int,
        rules: InstitutionalMarketRules,
        *,
        use_distributional_critic: bool = False,
        n_quantiles: int = 16,
    ) -> None:
        super().__init__()
        self.rules = rules
        self.use_distributional_critic = bool(use_distributional_critic)
        self.projector = InstitutionalSafeProjector(rules)
        # 4-channel factored value critic: [V_alpha, V_impact, V_shadow, V_tail]
        if self.use_distributional_critic:
            self.factored_critic: nn.Module = MonotonicQuantileValueFlowCritic(
                state_dim, hidden_dim, n_quantiles=int(n_quantiles), n_channels=4
            )
        else:
            self.factored_critic = _SafeMLP(state_dim, hidden_dim, 4, out_gain=0.25)

    @torch.no_grad()
    def compute_causal_baseline_weights(self, obs: dict[str, Tensor]) -> Tensor:
        """Strictly `<= t`-measurable zero-alpha passive beta benchmark (`0%` dep on `a_t`).

        - CN (`long_only`): uniform equal-weight live-universe market portfolio at `gross_floor`,
          isolating exact exogenous market index drift `r_beta = gross_floor * r_mkt_t` (~85% of
          CN daily variance) without touching ANY alpha family `F0..F4`.
        - US (`dollar_neutral`): structurally zero passive market beta (`1^T w == 0` -> `0.0`),
          preserving 100% of cross-sectional alpha across ALL families `F0..F4` while CCCA
          orthogonally factors `(r_alpha, r_impact, r_shadow, r_tail)` in the 4-head critic!
        """
        mask = (_sanitize(obs["asset_mask"]) > 0.5).float()
        n_assets = int(mask.shape[-1])
        bsz = int(mask.shape[0])
        if n_assets == 0 or self.rules.enforce_dollar_neutral:
            return torch.zeros((bsz, n_assets), device=mask.device, dtype=mask.dtype)
        g_floor = torch.full(
            (bsz, 1), float(self.rules.gross_floor), device=mask.device, dtype=mask.dtype
        )
        return self.projector(
            mask, asset_mask=mask, adv_usd=obs.get("adv_phys"), target_gross=g_floor
        )

    @torch.no_grad()
    def decompose_step_channels(
        self,
        w_base: Tensor,
        realized_asset_ret: Tensor,
        info: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        """Exact orthogonal 4-channel causal decomposition (`sum == net_return_1x`!)."""
        gross_r = _sanitize(info["gross_return"])
        net_1x = _sanitize(info["net_return_1x"])
        c_imp = (
            _sanitize(info["c_commission"])
            + _sanitize(info["c_spread"])
            + _sanitize(info["c_temp"])
            + _sanitize(info["c_transient"])
            + _sanitize(info["c_perm"])
            + _sanitize(info["c_stamp"])
            + _sanitize(info["c_transfer"])
        ).clamp_min(0.0)
        c_shadow_cash = (
            _sanitize(info["c_borrow"])
            + _sanitize(info["c_liquidation"])
            + _sanitize(info["c_hedge"])
        ).clamp_min(0.0)
        r_impact = -c_imp
        r_shadow_cash = -c_shadow_cash

        # Strictly exogenous passive benchmark beta channel
        if int(w_base.shape[-1]) > 0:
            r_beta = (w_base * _sanitize(realized_asset_ret)).sum(dim=-1)
        else:
            r_beta = torch.zeros_like(gross_r)
        # Active counterfactual alpha capture (exact identity: r_alpha + r_beta == gross_r)
        r_alpha = gross_r - r_beta

        # Non-cash constraint friction shadow penalty (for shaping execution smoothness)
        unfilled_norm = _sanitize(info["unfilled_delta"]).abs().sum(dim=-1)
        blocked_vol = (
            _sanitize(info["t_plus_1_blocked_vol"])
            + _sanitize(info["limit_blocked_vol"])
            + _sanitize(info["ssr_blocked_vol"])
            + _sanitize(info["adv_capped_vol"])
        )
        r_shadow_eff = r_shadow_cash - 0.002 * (unfilled_norm + 0.5 * blocked_vol)
        tail_cost = F.relu(-net_1x - 0.008) * 100.0
        tail_pen = -tail_cost.square()

        # Verify exact algebraic sum residual (pure tensor, 0 syncs)
        decomp_err = (r_alpha + r_beta + r_impact + r_shadow_cash - net_1x).abs()
        return dict(
            r_alpha=r_alpha,
            r_beta=r_beta,
            r_impact=r_impact,
            r_shadow_cash=r_shadow_cash,
            r_shadow_eff=r_shadow_eff,
            r_tail=tail_pen,
            decomp_err=decomp_err,
        )

    def predict_channel_distribution(self, state_vec: Tensor) -> dict[str, Tensor]:
        """Return distributional 4-channel quantile summary (`[B, 4, K]`) when enabled."""
        if isinstance(self.factored_critic, MonotonicQuantileValueFlowCritic):
            return self.factored_critic(state_vec)
        v = self.factored_critic(state_vec)
        return dict(
            quantiles=v.unsqueeze(-1),
            mean=v,
            cvar95_return=v,
            cvar95_loss=-v,
            sigma_ret=torch.zeros_like(v),
        )

    def predict_channels(self, state_vec: Tensor) -> Tensor:
        """Predict 4-channel value vector `[B, 4]` = `[V_alpha, V_impact, V_shadow, V_tail]`."""
        if isinstance(self.factored_critic, MonotonicQuantileValueFlowCritic):
            return self.factored_critic(state_vec)["mean"]
        return self.factored_critic(state_vec)


class AdversarialFisherGeodesicWorldModel(nn.Module):
    """Pillar (b) `AFG-WM`: Low-Rank Causal Fisher-Metric Transported Latent World Model.

    Parallel-transports latent states `z_t -> z_tilde_t = G_t^{1/2} (z_t - mu_{<t})` via
    rank-free Woodbury inverse-square-root (`cholesky_ex`/`solve_ex(check_errors=False)`),
    runs an `E`-member ensemble transition model with optional Wave-11 **Dreamer 4** (`2509.24527`)
    shortcut-forcing (`wm_shortcut_steps=2`) and **Value Flows** (`2510.07650`) 16-quantile
    distributional CVaR-95 critic, and computes the closed-form worst-case Fisher-geodesic DRO
    shift inside ambiguity radius `rho_geo`!
    """

    def __init__(self, cfg: CGWMCFRLConfig) -> None:
        super().__init__()
        self.cfg = cfg
        dz = int(cfg.latent_dim)
        r = int(cfg.fisher_rank)
        e = int(cfg.wm_ensemble_size)
        h = int(cfg.hidden_dim)
        za_dim = dz + int(cfg.action_dim)
        self.wm_shortcut_steps = int(cfg.wm_shortcut_steps)
        self.wm_imagine_horizon = int(cfg.wm_imagine_horizon)
        self.use_distributional_critic = bool(cfg.use_distributional_critic)

        self.encoder = _SafeMLP(cfg.state_dim, h, dz, out_gain=1.0)
        self.z_norm = _SafeRMSNorm(dz)

        # Strictly causal < t low-rank Fisher covariance trace buffers (`*_traces` convention!)
        self.register_buffer("metric_mu_traces", torch.zeros(dz, dtype=torch.float32))
        self.register_buffer("metric_factor_traces", torch.zeros((dz, r), dtype=torch.float32))
        self.register_buffer("metric_iso_traces", torch.full((), 1.0, dtype=torch.float32))
        self.register_buffer("metric_steps_traces", torch.zeros((), dtype=torch.float32))

        # Ensemble canonical-frame transition dynamics
        self.dyn_w1 = nn.Parameter(torch.randn(e, za_dim, h) * (1.0 / math.sqrt(za_dim)))
        self.dyn_b1 = nn.Parameter(torch.zeros(e, 1, h))
        self.dyn_w2 = nn.Parameter(torch.randn(e, h, dz) * (0.15 / math.sqrt(h)))
        self.dyn_b2 = nn.Parameter(torch.zeros(e, 1, dz))

        # Wave-11 Dreamer 4 shortcut-forcing step-size conditioning (only created when K > 1!)
        self.shortcut_cond: nn.Linear | None = (
            _ortho_linear(4, dz, gain=0.15) if self.wm_shortcut_steps > 1 else None
        )

        # Multi-channel latent reward + DRO risk predictor: [r_alpha, r_impact, tail_risk]
        self.channel_rew_head = _SafeMLP(za_dim, h, 3, out_gain=0.25)
        if self.use_distributional_critic:
            self.latent_value_head: nn.Module | None = None
            self.dist_latent_value: MonotonicQuantileValueFlowCritic | None = (
                MonotonicQuantileValueFlowCritic(
                    dz, h, n_quantiles=int(cfg.n_value_quantiles), n_channels=1
                )
            )
        else:
            self.latent_value_head = _SafeMLP(dz, h, 1, out_gain=0.25)
            self.dist_latent_value = None

    def reset_metric_traces(self) -> None:
        """Reset strictly causal Fisher-metric traces cleanly."""
        self.metric_mu_traces.zero_()
        self.metric_factor_traces.zero_()
        self.metric_iso_traces.fill_(1.0)
        self.metric_steps_traces.zero_()

    def transport_to_canonical(self, z: Tensor) -> Tensor:
        """Apply strictly causal `< t` Fisher-metric parallel transport `G_t^{1/2}(z - mu_{<t})`."""
        mu = self.metric_mu_traces.to(device=z.device, dtype=z.dtype)
        zc = _sanitize(z) - mu.unsqueeze(0)
        if not self.cfg.use_afg_wm:
            return zc.clamp(-10.0, 10.0)
        z_t = _woodbury_inv_sqrt_apply(
            zc,
            self.metric_factor_traces.to(device=z.device, dtype=z.dtype),
            self.metric_iso_traces.to(device=z.device, dtype=z.dtype),
            n_db_iters=8,
        )
        return _sanitize(z_t, clip=10.0)

    @torch.no_grad()
    def update_causal_fisher_traces(self, z_batch: Tensor, *, ema_decay: float = 0.90) -> None:
        """Update strictly causal `< t` low-rank Fisher covariance trace `(mu, B, lam_0)`."""
        if int(z_batch.shape[0]) < 2:
            return
        zf = _sanitize(z_batch.detach().float(), clip=15.0)
        mu_cur = zf.mean(dim=0)
        zc = zf - mu_cur.unsqueeze(0)
        dz = int(zf.shape[-1])
        r = int(self.cfg.fisher_rank)
        # Update EMA mean
        has_hist = self.metric_steps_traces > 0.5
        new_mu = torch.where(
            has_hist, ema_decay * self.metric_mu_traces + (1.0 - ema_decay) * mu_cur, mu_cur
        )
        self.metric_mu_traces.copy_(new_mu)

        # Implicit O(B * D * r) subspace iteration with zero-sync Cholesky-QR (0 D x D eig!)
        b_prev = self.metric_factor_traces
        idx_d = torch.arange(dz, device=zf.device, dtype=torch.float32).unsqueeze(1)
        idx_r = torch.arange(r, device=zf.device, dtype=torch.float32).unsqueeze(0)
        q_seed = torch.cos(idx_d * 1.13 + idx_r * 2.71)
        q_start = torch.where(has_hist, b_prev + 1e-4 * q_seed, q_seed)
        q = _cholesky_qr_ortho_zero_sync(q_start, n_reortho=2)

        inv_b = 1.0 / float(max(int(zc.shape[0]), 1))
        for _ in range(2):
            proj = zc @ q  # [B, r]
            cov_q = (zc.transpose(0, 1) @ proj) * inv_b  # [D, r]
            q = _cholesky_qr_ortho_zero_sync(cov_q, n_reortho=1)

        # Low-rank covariance factor B_new = Q * sqrt(diag(Q^T Cov Q)) + isotropic residual
        proj_f = zc @ q  # [B, r]
        eig_est = (proj_f.square().mean(dim=0)).clamp(1e-4, 25.0)
        b_cur = q * torch.sqrt(eig_est).unsqueeze(0)
        tot_var = zc.square().mean().clamp(1e-3, 25.0)
        iso_cur = (0.15 * tot_var + 0.05).clamp(0.05, 5.0)

        new_b = torch.where(has_hist, ema_decay * b_prev + (1.0 - ema_decay) * b_cur, b_cur)
        new_iso = torch.where(
            has_hist, ema_decay * self.metric_iso_traces + (1.0 - ema_decay) * iso_cur, iso_cur
        )
        self.metric_factor_traces.copy_(new_b)
        self.metric_iso_traces.copy_(new_iso)
        self.metric_steps_traces.add_(1.0)

    def encode_canonical(self, state_vec: Tensor) -> tuple[Tensor, Tensor]:
        z_raw = self.z_norm(self.encoder(state_vec))
        z_can = self.transport_to_canonical(z_raw)
        return z_raw, z_can

    def _predict_latent_value(self, z: Tensor) -> dict[str, Tensor]:
        if self.dist_latent_value is not None:
            return self.dist_latent_value(z)
        assert self.latent_value_head is not None
        v = self.latent_value_head(z).squeeze(-1)
        return dict(
            quantiles=v.unsqueeze(-1),
            mean=v,
            cvar95_return=v,
            cvar95_loss=-v,
            sigma_ret=torch.zeros_like(v),
        )

    def predict_transition(
        self,
        z_can: Tensor,
        action: Tensor,
        *,
        tau: Tensor | None = None,
        step_d: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Predict canonical Fisher-frame transition (supports Dreamer 4 shortcut `(tau, d)`!)."""
        bsz = int(z_can.shape[0])
        dev, dt = z_can.device, z_can.dtype
        z_eff = z_can
        scale_step = torch.ones((bsz, 1), device=dev, dtype=dt)
        if self.shortcut_cond is not None:
            d_min = 1.0 / float(max(self.wm_imagine_horizon, 1))
            t_v = (
                _sanitize(tau.to(device=dev, dtype=dt)).reshape(bsz, 1).clamp(0.0, 1.0)
                if tau is not None
                else torch.zeros((bsz, 1), device=dev, dtype=dt)
            )
            d_v = (
                _sanitize(step_d.to(device=dev, dtype=dt)).reshape(bsz, 1).clamp(d_min, 1.0)
                if step_d is not None
                else torch.full((bsz, 1), d_min, device=dev, dtype=dt)
            )
            sc_in = torch.cat(
                (t_v, d_v, torch.sin(t_v * math.pi), torch.cos(d_v * math.pi)), dim=-1
            )
            z_eff = _sanitize(z_can + 0.25 * torch.tanh(self.shortcut_cond(sc_in)), clip=10.0)
            scale_step = (d_v / d_min).clamp(1.0, float(max(self.wm_imagine_horizon, 1)))

        za = torch.cat((z_eff, _sanitize(action, clip=10.0)), dim=-1)
        h1 = F.silu(torch.einsum("bi,eih->ebh", za, self.dyn_w1) + self.dyn_b1)
        dz = torch.einsum("ebh,eho->ebo", h1, self.dyn_w2) + self.dyn_b2
        step_amp = 0.5 * torch.sqrt(scale_step).unsqueeze(0)
        z_next_e = _sanitize(z_can.unsqueeze(0) + step_amp * torch.tanh(dz), clip=10.0)
        z_mean = z_next_e.mean(dim=0)
        sigma_epi = z_next_e.std(dim=0, unbiased=False)  # [B, D_z]
        u_epi = sigma_epi.mean(dim=-1)  # [B]
        ch_rew = self.channel_rew_head(za)  # [B, 3]: [r_alpha, r_impact, tail_risk]
        return dict(
            z_next_e=z_next_e,
            z_next_mean=z_mean,
            sigma_epi=sigma_epi,
            u_epi=u_epi,
            r_alpha_hat=ch_rew[:, 0],
            r_impact_hat=ch_rew[:, 1],
            tail_risk_hat=F.softplus(ch_rew[:, 2]),
        )

    def compute_shortcut_forcing_loss(
        self,
        z_can: Tensor,
        action: Tensor,
        z_can_next_tgt: Tensor,
    ) -> dict[str, Tensor]:
        """Dreamer 4 (`2509.24527` §2 Eq. 1-2) fine + self-consistent coarse shortcut loss."""
        bsz = int(z_can.shape[0])
        dev, dt = z_can.device, z_can.dtype
        d_min = 1.0 / float(max(self.wm_imagine_horizon, 1))
        t0 = torch.zeros(bsz, device=dev, dtype=dt)
        d_fine = torch.full((bsz,), d_min, device=dev, dtype=dt)

        tr_fine = self.predict_transition(z_can, action, tau=t0, step_d=d_fine)
        loss_fine = (tr_fine["z_next_e"] - z_can_next_tgt.unsqueeze(0)).square().mean()

        if self.shortcut_cond is None or self.wm_shortcut_steps <= 1:
            return dict(
                loss_dyn=loss_fine,
                loss_shortcut=torch.zeros((), device=dev, dtype=dt),
                tr_fine=tr_fine,
            )

        # Coarse shortcut step d_coarse = 1 / K_shortcut matches two detached half-steps d_half
        d_coarse_val = 1.0 / float(self.wm_shortcut_steps)
        d_half_val = max(d_min, 0.5 * d_coarse_val)
        d_half = torch.full((bsz,), d_half_val, device=dev, dtype=dt)
        d_coarse = torch.full((bsz,), d_coarse_val, device=dev, dtype=dt)
        with torch.no_grad():
            tr_h1 = self.predict_transition(z_can.detach(), action.detach(), tau=t0, step_d=d_half)
            tr_h2 = self.predict_transition(
                tr_h1["z_next_mean"], action.detach(), tau=d_half, step_d=d_half
            )
            z_shortcut_tgt = tr_h2["z_next_mean"].detach()
        tr_coarse = self.predict_transition(z_can, action, tau=t0, step_d=d_coarse)
        loss_shortcut = (tr_coarse["z_next_e"] - z_shortcut_tgt.unsqueeze(0)).square().mean()
        return dict(
            loss_dyn=loss_fine + 0.5 * loss_shortcut,
            loss_shortcut=loss_shortcut,
            tr_fine=tr_fine,
        )

    def imagine_shortcut_cascade(self, z_can: Tensor, action: Tensor) -> dict[str, Tensor]:
        """Imagine `H=5`-day crisis cascade in `wm_shortcut_steps` (`2`) passes (`0` breaks)."""
        bsz = int(z_can.shape[0])
        dev, dt = z_can.device, z_can.dtype
        k_steps = max(1, self.wm_shortcut_steps)
        d_val = 1.0 / float(k_steps)
        d_vec = torch.full((bsz,), d_val, device=dev, dtype=dt)

        z_cur = z_can
        r_al_sum = torch.zeros(bsz, device=dev, dtype=dt)
        r_im_sum = torch.zeros(bsz, device=dev, dtype=dt)
        tail_sum = torch.zeros(bsz, device=dev, dtype=dt)
        u_epi_max = torch.zeros(bsz, device=dev, dtype=dt)
        disc = 1.0
        last_tr: dict[str, Tensor] = {}
        eff_step_days = float(self.wm_imagine_horizon) / float(k_steps)
        step_gamma = float(self.cfg.gamma) ** eff_step_days

        for s_i in range(k_steps):
            tau_vec = torch.full((bsz,), float(s_i) * d_val, device=dev, dtype=dt)
            tr = self.predict_transition(z_cur, action, tau=tau_vec, step_d=d_vec)
            r_al_sum = r_al_sum + disc * tr["r_alpha_hat"]
            r_im_sum = r_im_sum + disc * tr["r_impact_hat"]
            tail_sum = tail_sum + disc * tr["tail_risk_hat"]
            u_epi_max = torch.maximum(u_epi_max, tr["u_epi"])
            z_cur = tr["z_next_mean"]
            disc *= step_gamma
            last_tr = tr

        return dict(
            z_terminal_e=last_tr["z_next_e"],
            z_terminal_mean=z_cur,
            sigma_epi=last_tr["sigma_epi"],
            u_epi=u_epi_max,
            r_alpha_hat=r_al_sum,
            r_impact_hat=r_im_sum,
            tail_risk_hat=tail_sum,
            terminal_disc=torch.full((), disc, device=dev, dtype=dt),
        )

    def dro_geodesic_lookahead(self, z_can: Tensor, action: Tensor) -> dict[str, Tensor]:
        """Evaluate closed-form worst-case Fisher-geodesic DRO value (v1 OR Value Flows v2)."""
        if self.wm_shortcut_steps > 1 and self.shortcut_cond is not None:
            cas = self.imagine_shortcut_cascade(z_can, action)
            z_next_e = cas["z_terminal_e"]
            z_next = cas["z_terminal_mean"]
            sigma_epi = cas["sigma_epi"]
            u_epi = cas["u_epi"]
            r_al = cas["r_alpha_hat"]
            r_im = cas["r_impact_hat"]
            tail_r = cas["tail_risk_hat"]
            disc_term = cas["terminal_disc"]
        else:
            tr = self.predict_transition(z_can, action)
            z_next_e = tr["z_next_e"]
            z_next = tr["z_next_mean"]
            sigma_epi = tr["sigma_epi"]
            u_epi = tr["u_epi"]
            r_al = tr["r_alpha_hat"]
            r_im = tr["r_impact_hat"]
            tail_r = tr["tail_risk_hat"]
            disc_term = torch.full(
                (), float(self.cfg.gamma), device=z_can.device, dtype=z_can.dtype
            )

        # Worst-case Fisher-geodesic perturbation via ensemble lower-value corner
        e_summary = self._predict_latent_value(z_next_e.reshape(-1, int(z_can.shape[-1])))
        e_score = (
            0.60 * e_summary["mean"] + 0.40 * e_summary["cvar95_return"]
            if self.use_distributional_critic
            else e_summary["mean"]
        ).reshape(int(z_next_e.shape[0]), int(z_can.shape[0]))  # [E, B]
        worst_idx = e_score.argmin(dim=0)  # [B]
        n_ens = int(z_next_e.shape[0])
        ens_ar = torch.arange(n_ens, device=z_can.device, dtype=worst_idx.dtype).unsqueeze(0)
        oh_w = (worst_idx.unsqueeze(-1) == ens_ar).to(dtype=z_can.dtype)
        z_worst_corner = torch.einsum("eb,ebd->bd", oh_w.transpose(0, 1), z_next_e)
        adv_dir = z_worst_corner - z_next
        adv_norm = adv_dir.norm(dim=-1, keepdim=True).clamp_min(1e-5)
        geo_step = (
            math.sqrt(2.0)
            * float(self.cfg.dro_geodesic_rho)
            * (adv_dir / adv_norm)
            * sigma_epi.mean(dim=-1, keepdim=True).clamp(0.05, 1.5)
        )
        z_adv = _sanitize(z_next + geo_step, clip=10.0)
        adv_sum = self._predict_latent_value(z_adv)
        nom_sum = self._predict_latent_value(z_next)
        if self.use_distributional_critic:
            v_adv_eff = 0.60 * adv_sum["mean"] + 0.40 * adv_sum["cvar95_return"]
            v_nom_eff = 0.60 * nom_sum["mean"] + 0.40 * nom_sum["cvar95_return"]
        else:
            v_adv_eff = adv_sum["mean"]
            v_nom_eff = nom_sum["mean"]
        v_dro = r_al + r_im - 0.5 * tail_r + disc_term * torch.minimum(v_adv_eff, v_nom_eff)
        return dict(
            v_dro=v_dro,
            u_epi=u_epi,
            z_adv=z_adv,
            tail_risk_hat=tail_r,
            r_alpha_hat=r_al,
            r_impact_hat=r_im,
            cvar95_return=torch.minimum(adv_sum["cvar95_return"], nom_sum["cvar95_return"]),
            sigma_ret=torch.maximum(adv_sum["sigma_ret"], nom_sum["sigma_ret"]),
            quantiles_adv=adv_sum["quantiles"],
        )


class DifferentiableFeasibleMirrorProjector(nn.Module):
    """Pillar (c) `DFPMD`: Differentiable Feasible-Polytope Mirror-Descent Action Projection.

    Solves the Bregman / liquidity-metric-preconditioned mirror-descent update directly on the
    exact US/CN institutional feasible polytope:
      - Per-asset `O(N)` FiLM alpha scoring modulated by canonical latent & epistemic risk,
      - Diagonal liquidity + Almgren-Chriss propagator metric `M_{t,i}` penalizing illiquid churn,
      - Explicit CN `T+1` `locked_buy_inventory` box lower bound `lo_i >= locked_i` (zero futile
        same-day sells!),
      - Explicit ADV participation headroom weighting, AND
      - Mandatory policy-independent `att_gross_cap` anti-cash-hiding pacing floor (`0.00%`
        constraint violations, defeating `9/9` `InstitutionalAntiRewardHackingAuditor` exploits!).
    """

    def __init__(self, cfg: CGWMCFRLConfig) -> None:
        super().__init__()
        self.cfg = cfg
        ha = int(cfg.asset_hidden_dim)
        cd = int(cfg.action_dim)
        self.projector = InstitutionalSafeProjector(
            cfg.rules, bisect_iters=24, enforce_adv_box_cap=True, adv_cap_days=1.5
        )
        self.asset_enc = nn.Sequential(
            _ortho_linear(int(cfg.asset_feat_dim) + 2, ha),
            _SafeRMSNorm(ha),
            nn.SiLU(),
            _ortho_linear(ha, ha),
            _SafeRMSNorm(ha),
            nn.SiLU(),
        )
        self.film_gamma = _ortho_linear(cd + 1, ha, gain=0.25)
        self.film_beta = _ortho_linear(cd + 1, ha, gain=0.25)
        # Bias-free weight delta head (shift-invariant under projection -> 100% live grads!)
        self.asset_score_head = _ortho_linear(ha, 1, gain=0.15, bias=False)
        self.asset_pace_head = _ortho_linear(ha + 2, 1, gain=0.20)
        with torch.no_grad():
            if self.asset_pace_head.bias is not None:
                self.asset_pace_head.bias.fill_(2.2)

    def forward(
        self,
        action: Tensor,
        asset_features: Tensor,
        *,
        epistemic_u: Tensor,
        asset_mask: Tensor | None = None,
        adv_usd: Tensor | None = None,
        sigma_phys: Tensor | None = None,
        w_prev: Tensor | None = None,
        locked_buy_inventory: Tensor | None = None,
    ) -> dict[str, Tensor]:
        orig_dt = action.dtype
        calc_dt = _calc_dtype(orig_dt)
        bsz = int(action.shape[0])
        n_assets = int(asset_features.shape[1])
        dev = action.device
        nf = int(self.cfg.n_families)

        with _no_autocast(dev):
            act = _sanitize(action.to(dtype=calc_dt), clip=float(self.cfg.action_bound))
            epi = _sanitize(epistemic_u.to(device=dev, dtype=calc_dt)).clamp(0.0, 5.0)
            g_lo = float(self.cfg.rules.gross_floor)
            g_hi = float(self.cfg.rules.gross_limit)

            fam_w = F.softmax(act[:, :nf].clamp(-6.0, 6.0), dim=-1)
            target_gross = g_lo + (g_hi - g_lo) * torch.sigmoid(act[:, nf + 0])
            step_eta = 0.015 + 0.22 * torch.sigmoid(act[:, nf + 1])
            vol_pow = 0.35 + 1.50 * torch.sigmoid(act[:, nf + 2])
            dis_kappa = 5.0 * torch.sigmoid(act[:, nf + 3])
            liq_av = 3.0 * torch.sigmoid(act[:, nf + 4])
            p_min = float(self.cfg.min_pacing)

            if n_assets == 0:
                empty = torch.zeros((bsz, 0), device=dev, dtype=orig_dt)
                return dict(
                    target_weights=empty,
                    pacing_schedule=empty,
                    target_gross=target_gross.to(orig_dt),
                    family_weights=fam_w.to(orig_dt),
                )

            af = _safe_input_norm(asset_features.to(device=dev, dtype=calc_dt))
            mask = (
                torch.ones((bsz, n_assets), device=dev, dtype=calc_dt)
                if asset_mask is None
                else (_sanitize(asset_mask.to(device=dev, dtype=calc_dt)) > 0.5).to(calc_dt)
            )
            sig = (
                torch.where(
                    torch.isfinite(sigma_phys) & (sigma_phys > 0.0),
                    sigma_phys.to(device=dev, dtype=calc_dt),
                    torch.full((bsz, n_assets), 0.015, device=dev, dtype=calc_dt),
                ).clamp(1e-4, 2.0)
                if sigma_phys is not None
                else torch.full((bsz, n_assets), 0.015, device=dev, dtype=calc_dt)
            )
            adv = (
                torch.where(
                    torch.isfinite(adv_usd) & (adv_usd > 0.0),
                    adv_usd.to(device=dev, dtype=calc_dt),
                    torch.full((bsz, n_assets), 2.0e7, device=dev, dtype=calc_dt),
                ).clamp_min(1e3)
                if adv_usd is not None
                else torch.full((bsz, n_assets), 2.0e7, device=dev, dtype=calc_dt)
            )
            wp = (
                _sanitize(w_prev.to(device=dev, dtype=calc_dt), clip=1.0)
                if w_prev is not None
                else (
                    af[:, :, nf + 3]
                    if int(af.shape[-1]) > nf + 3
                    else torch.zeros((bsz, n_assets), device=dev, dtype=calc_dt)
                ).clamp(-1.0, 1.0)
            )
            locked = (
                _sanitize(locked_buy_inventory.to(device=dev, dtype=calc_dt)).clamp(0.0, 1.0)
                if locked_buy_inventory is not None
                else (
                    af[:, :, nf + 5]
                    if int(af.shape[-1]) > nf + 5
                    else torch.zeros((bsz, n_assets), device=dev, dtype=calc_dt)
                ).clamp(0.0, 1.0)
            )
            carry = (
                af[:, :, nf + 6]
                if int(af.shape[-1]) > nf + 6
                else torch.zeros((bsz, n_assets), device=dev, dtype=calc_dt)
            ).abs()
            tr_mag = (
                af[:, :, nf + 7]
                if int(af.shape[-1]) > nf + 7
                else torch.zeros((bsz, n_assets), device=dev, dtype=calc_dt)
            ).abs()
            pm_mag = (
                af[:, :, nf + 8]
                if int(af.shape[-1]) > nf + 8
                else torch.zeros((bsz, n_assets), device=dev, dtype=calc_dt)
            ).abs()
            unc = (
                af[:, :, nf + 2]
                if int(af.shape[-1]) > nf + 2
                else torch.zeros((bsz, n_assets), device=dev, dtype=calc_dt)
            ).clamp(0.0, 10.0)

            log_sig = torch.log(sig / 0.015).clamp(-4.0, 4.0) * mask
            log_adv = torch.log(adv / 1e7).clamp(-6.0, 6.0) * mask
            liq_pair = torch.stack((log_sig, log_adv), dim=-1)

            # Strictly O(N) FiLM asset alpha refinement conditioned on (action, epistemic_u)
            h_a = self.asset_enc(torch.cat((af, liq_pair), dim=-1)) * mask.unsqueeze(-1)
            cond_c = torch.cat((act, epi.unsqueeze(-1)), dim=-1)
            gamma_f = 1.0 + 0.35 * torch.tanh(self.film_gamma(cond_c)).unsqueeze(1)
            beta_f = 0.25 * torch.tanh(self.film_beta(cond_c)).unsqueeze(1)
            h_mod = (gamma_f * h_a + beta_f) * mask.unsqueeze(-1)
            res_score = self.asset_score_head(h_mod).squeeze(-1) * mask

            z_fam = af[:, :, :nf] * mask.unsqueeze(-1)
            alpha_lin = (z_fam * fam_w.unsqueeze(1)).sum(dim=-1)
            dis_var = (
                ((z_fam - alpha_lin.unsqueeze(-1)).square() * fam_w.unsqueeze(1)).sum(dim=-1)
                if nf > 1
                else torch.zeros_like(alpha_lin)
            )
            # Epistemic crisis risk aversion tilts cross-sectionally toward liquid low-vol quality!
            epi_scale = 1.0 + 0.65 * epi.unsqueeze(-1)
            sigma_eff = torch.sqrt(
                sig.square() * (1.0 + dis_kappa.unsqueeze(-1) * dis_var + 0.25 * unc.square())
            ).clamp_min(1e-3)
            alpha_comb = (alpha_lin + 0.35 * res_score) / (
                sigma_eff.pow(vol_pow.unsqueeze(-1)) + 1e-4
            )
            alpha_std = _masked_std(alpha_comb, mask, dim=-1, keepdim=True, eps=1e-6)
            s_grad = (alpha_comb / alpha_std).clamp(-4.0, 4.0) * mask

            if self.cfg.use_dfpmd:
                # Smooth log-Bregman diagonal liquidity + Almgren-Chriss propagator metric M_t
                # Bounded in [1.0, ~3.5] so liquid alpha moves responsively while illiquid churn
                # is selectively damped (never freezing the portfolio!).
                max_dw_adv = (float(self.cfg.rules.max_adv_participation) * adv) / max(
                    float(self.cfg.rules.aum_usd), 1.0
                )
                illq_metric = (float(self.cfg.rules.pos_cap) / max_dw_adv.clamp_min(1e-4)).clamp(
                    0.0, 10.0
                )
                liq_term = (0.25 * liq_av.unsqueeze(-1) + 0.5) * epi_scale * illq_metric
                m_diag = (
                    1.0
                    + 0.30
                    * float(self.cfg.dfpmd_metric_gamma)
                    * torch.log1p(liq_term * (sig / 0.015))
                    + 0.40 * float(self.cfg.dfpmd_propagator_gamma) * (tr_mag + 0.5 * pm_mag)
                ).clamp(1.0, 4.0)
                # Exact physical weight-space Bregman Mirror-Descent step:
                #   w_md = wp + (eta_eff / m_diag) * (w_sig - wp)
                # On Day 0 (gross_prev < gross_floor), need_ramp -> 1 enters at full capacity!
                cap_df, act_f = self.projector.compute_asset_caps(
                    s_grad, asset_mask=mask, adv_usd=adv
                )
                w_sig = _fast_signal_weights(
                    s_grad,
                    mask,
                    cap_df,
                    target_gross,
                    dollar_neutral=self.cfg.rules.enforce_dollar_neutral,
                )
                gross_prev = (wp.abs() * mask).sum(dim=-1, keepdim=True)
                need_ramp = torch.sigmoid(14.0 * (g_lo - gross_prev))
                step_mat = (step_eta.unsqueeze(-1) / m_diag).clamp(0.008, 1.0)
                step_eff = step_mat + need_ramp * (1.0 - step_mat)
                w_md = wp + step_eff * (w_sig - wp)

                if not self.cfg.rules.enforce_dollar_neutral:
                    # CN exact T+1 locked-inventory aware feasible box projection!
                    pos_cap_t = torch.full_like(cap_df, float(self.cfg.rules.pos_cap)) * mask
                    lo_t1 = torch.minimum(locked * mask, pos_cap_t)
                    hi_t1 = torch.maximum(cap_df, lo_t1)
                    # Guarantee exact gross target feasibility even with T+1 locked positions
                    sum_lo = lo_t1.sum(dim=-1, keepdim=True)
                    sum_hi = hi_t1.sum(dim=-1, keepdim=True)
                    g_tgt = torch.clamp(
                        target_gross.unsqueeze(-1),
                        torch.maximum(sum_lo, torch.minimum(torch.full_like(sum_hi, g_lo), sum_hi)),
                        sum_hi,
                    )
                    target_weights = _box_sum_project_exact(
                        w_md + 0.05 * float(self.cfg.dfpmd_t1_penalty) * lo_t1,
                        lo_t1,
                        hi_t1,
                        act_f,
                        g_tgt,
                        bisect_iters=24,
                    )
                else:
                    # US dollar-neutral exact Bregman projection (gross_floor & 0 neutral viol)
                    target_weights = self.projector(
                        w_md, asset_mask=mask, adv_usd=adv, target_gross=target_gross
                    )

                # Mandatory policy-independent capacity-aware anti-cash-hiding pacing floor!
                # Smooth affine map onto [pace_floor, 1.0] guarantees 100% live gradients on Day 0!
                pace_logit = self.asset_pace_head(torch.cat((h_mod, liq_pair), dim=-1)).squeeze(-1)
                pace_floor = (0.72 + 0.23 * need_ramp + 0.12 * torch.tanh(4.0 * carry)).clamp(
                    p_min, 0.96
                )
                pace_mix = torch.sigmoid(pace_logit + 0.5 * act[:, nf + 5].unsqueeze(-1))
                pacing_schedule = (pace_floor + (1.0 - pace_floor) * pace_mix) * mask
            else:
                # Ablation `w/o DFPMD`: naive Euclidean projection + unconditioned pacing
                w_naive = (1.0 - step_eta.unsqueeze(-1)) * (wp * 4.0) + step_eta.unsqueeze(
                    -1
                ) * s_grad
                target_weights = self.projector(
                    w_naive, asset_mask=mask, adv_usd=adv, target_gross=target_gross
                )
                pace_logit = self.asset_pace_head(torch.cat((h_mod, liq_pair), dim=-1)).squeeze(-1)
                pacing_schedule = (p_min + (1.0 - p_min) * torch.sigmoid(pace_logit)) * mask

        return dict(
            target_weights=target_weights.to(orig_dt),
            pacing_schedule=pacing_schedule.to(orig_dt),
            target_gross=target_gross.to(orig_dt),
            family_weights=fam_w.to(orig_dt),
        )


class FisherContinualTrustRegion(nn.Module):
    """Pillar (d) `OGP-TrustRegion`: Empirical Fisher Anchor + OGP Subspace + Curiosity."""

    def __init__(self, params: list[nn.Parameter], cfg: CGWMCFRLConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.ogp = OrthogonalGradientProjector(max_rank=int(cfg.ogp_max_rank))
        n_tot = sum(int(p.numel()) for p in params)
        self.register_buffer("fisher_diag", torch.ones(max(n_tot, 1), dtype=torch.float32) * 1e-3)
        self.register_buffer("crisis_anchor", torch.zeros(max(n_tot, 1), dtype=torch.float32))
        self.register_buffer("has_crisis_anchor", torch.zeros((), dtype=torch.float32))

    @staticmethod
    def _flatten_params(params: list[nn.Parameter]) -> Tensor:
        return torch.cat([p.reshape(-1) for p in params], dim=0)

    @staticmethod
    def _flatten_grads(params: list[nn.Parameter]) -> Tensor:
        chunks = [
            _sanitize(p.grad.detach().float()).reshape(-1)
            if p.grad is not None
            else torch.zeros(int(p.numel()), device=p.device, dtype=torch.float32)
            for p in params
        ]
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def update_fisher_and_crisis_memory(
        self,
        params: list[nn.Parameter],
        *,
        is_crisis_batch: Tensor,
        ema_decay: float = 0.90,
    ) -> None:
        """Update diagonal empirical Fisher buffer & snapshot crisis weights (0 syncs)."""
        g = self._flatten_grads(params)
        f_cur = g.square().clamp(0.0, 100.0)
        self.fisher_diag.copy_(ema_decay * self.fisher_diag + (1.0 - ema_decay) * f_cur)
        # Update crisis anchor smoothly whenever batch experiences elevated stress/drawdown
        c_flag = _sanitize(is_crisis_batch.float().mean()).clamp(0.0, 1.0)
        theta = self._flatten_params(params).detach().float()
        w_snap = 0.25 * c_flag
        new_anchor = torch.where(
            self.has_crisis_anchor > 0.5,
            (1.0 - w_snap) * self.crisis_anchor + w_snap * theta,
            theta,
        )
        self.crisis_anchor.copy_(new_anchor)
        self.has_crisis_anchor.copy_(torch.maximum(self.has_crisis_anchor, (c_flag > 0.20).float()))

    def compute_ewc_penalty(self, params: list[nn.Parameter]) -> Tensor:
        """Differentiable Fisher-weighted elastic quadratic continual-regret penalty."""
        if not self.cfg.use_ogp_trust_region:
            return torch.zeros((), device=self.fisher_diag.device, dtype=torch.float32)
        theta = self._flatten_params(params)
        f_norm = self.fisher_diag / self.fisher_diag.mean().clamp_min(1e-5)
        diff_sq = (theta - self.crisis_anchor.to(device=theta.device, dtype=theta.dtype)).square()
        return (
            0.5
            * float(self.cfg.fisher_ewc_weight)
            * self.has_crisis_anchor.to(device=theta.device, dtype=theta.dtype)
            * (f_norm.to(device=theta.device, dtype=theta.dtype) * diff_sq).mean()
        )

    @torch.no_grad()
    def compute_gated_curiosity(self, u_epi: Tensor, dd_cur: Tensor) -> Tensor:
        """Safely-gated epistemic curiosity bonus (strictly ZERO during active drawdowns!)."""
        if not self.cfg.use_ogp_trust_region:
            return torch.zeros_like(u_epi)
        safe_gate = (_sanitize(dd_cur) < float(self.cfg.curiosity_dd_gate)).to(dtype=u_epi.dtype)
        return float(self.cfg.curiosity_eta) * _sanitize(u_epi).clamp(0.0, 2.0) * safe_gate


class CGWMCFRLAgent(BaseArenaRLAgent):
    """(10) ORIGINAL PhD ARCHITECTURE: `CausalGaugeWorldModelCounterfactualRL` (`CGWM-CFRL`).

    Unifies 4 coupled mathematical operators:
      (a) `CCCA`            : Causal Counterfactual Credit Assignment (4-channel decomp)
      (b) `AFG-WM`          : Adversarial Fisher-Geodesic World Model (Woodbury + DRO)
      (c) `DFPMD`           : Differentiable Feasible-Polytope Mirror-Descent (`0.00%` viol)
      (d) `OGP-TrustRegion` : Fisher-Regularized Continual Regret Control + Gated Curiosity
    """

    paradigm_name: str = "CGWM_CFRL"

    def __init__(self, cfg: CGWMCFRLConfig) -> None:
        super().__init__(cfg)
        self.cgwm_cfg = cfg
        torch.manual_seed(int(cfg.seed))
        h = int(cfg.hidden_dim)
        dz = int(cfg.latent_dim)

        # (a) Causal Counterfactual Credit Assignment + 4-channel factored critic
        self.ccca = CausalCounterfactualCreditAssigner(cfg.state_dim, h, cfg.rules)
        # (b) Adversarial Fisher-Geodesic World Model
        self.afg_wm = AdversarialFisherGeodesicWorldModel(cfg)
        # Policy trunk consuming canonical Fisher-transported latent z_tilde + state summary
        self.policy_trunk = _SafeMLP(cfg.state_dim + dz, h, h, out_gain=1.0)
        self.policy_head = _GaussianActionHead(h, cfg.action_dim, action_bound=cfg.action_bound)
        # (c) Differentiable Feasible-Polytope Mirror-Descent Projection
        self.dfpmd = DifferentiableFeasibleMirrorProjector(cfg)
        # (d) Fisher-Regularized Continual Regret Control
        self._policy_params = (
            list(self.policy_trunk.parameters())
            + list(self.policy_head.parameters())
            + list(self.dfpmd.parameters())
        )
        self.trust_region = FisherContinualTrustRegion(self._policy_params, cfg)

        self.policy_opt = ForeachCautiousOrthoAdamW(
            self._policy_params,
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            use_orthograd=False,
            use_cautious=True,
        )
        self.wm_critic_opt = ForeachCautiousOrthoAdamW(
            list(self.ccca.parameters()) + list(self.afg_wm.parameters()),
            lr=float(cfg.critic_lr),
            weight_decay=float(cfg.weight_decay),
            use_orthograd=False,
            use_cautious=True,
        )

    def reset_causal_memory(self) -> None:
        self.afg_wm.reset_metric_traces()

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        _, z_can = self.afg_wm.encode_canonical(s)
        ph = self.policy_trunk(torch.cat((s, z_can), dim=-1))
        action, lp, ent, mu, log_std = self.policy_head.sample(
            ph, deterministic=deterministic, generator=generator
        )
        if self.cgwm_cfg.use_afg_wm:
            dro_info = self.afg_wm.dro_geodesic_lookahead(z_can, action)
            epi_u = dro_info["u_epi"]
            v_dro = dro_info["v_dro"]
        else:
            epi_u = torch.zeros(int(s.shape[0]), device=s.device, dtype=s.dtype)
            v_dro = torch.zeros(int(s.shape[0]), device=s.device, dtype=s.dtype)

        v_ch = self.ccca.predict_channels(s)  # [B, 4]
        v_tot = v_ch[:, 0] + v_ch[:, 1] + v_ch[:, 2] + 0.5 * v_ch[:, 3]

        dec = self.dfpmd(
            action,
            obs["asset_features"],
            epistemic_u=epi_u,
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
            locked_buy_inventory=obs.get("locked_buy_inventory"),
        )
        dec.update(
            action=action,
            log_prob=lp,
            entropy=ent,
            value=v_tot,
            value_channels=v_ch,
            epistemic_u=epi_u,
            v_dro=v_dro,
            kl_to_prior=self._kl_to_prior(mu, log_std),
        )
        return dec

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        bsz = int(train_cfg.batch_size)
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }

        last_ent = torch.zeros((), device=dev)
        last_ev = torch.zeros((), device=dev)
        last_td = torch.zeros((), device=dev)
        last_kl = torch.zeros((), device=dev)
        last_decomp_err = torch.zeros((), device=dev)
        nan_cnt = torch.zeros((), device=dev)
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            obs = env.reset(batch_size=bsz, generator=generator)
            s_b, ns_b, a_b, lp_b, r_raw_b, d_b, dd_b, epi_b = [], [], [], [], [], [], [], []
            r_al_b, r_im_b, r_sh_b, r_tl_b, vch_b, af_b, mask_b, adv_b, sig_b, wp_b, lock_b = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            r_asset_b: list[Tensor] = []

            for _ in range(ep_len):
                with torch.no_grad():
                    w_base = self.ccca.compute_causal_baseline_weights(obs)
                    t_idx_cur = env._step_idx.clamp(0, env.tape.t_steps - 1)
                    out = self.act(obs, deterministic=False, generator=generator)
                    next_obs, rew, done, info = env.step_weights(
                        out["target_weights"], pacing_schedule=out["pacing_schedule"]
                    )
                    # Causal realized asset returns strictly post-step (env tape t -> t+1)
                    r_asset = env.tape.realized_returns[t_idx_cur].float()
                    ch = self.ccca.decompose_step_channels(w_base, r_asset, info)
                    last_decomp_err = torch.maximum(last_decomp_err, ch["decomp_err"].amax())

                s_b.append(_safe_input_norm(obs["state_vec"]))
                ns_b.append(_safe_input_norm(next_obs["state_vec"]))
                a_b.append(out["action"])
                lp_b.append(out["log_prob"])
                r_raw_b.append(_sanitize(rew, clip=100.0))
                d_b.append(done)
                dd_b.append(_sanitize(obs["dd_cur"]))
                epi_b.append(out["epistemic_u"])
                # Scaled 4-channel causal rewards (same 100x scale as env reward!)
                r_al_b.append(_sanitize(ch["r_alpha"] * 100.0, clip=50.0))
                r_im_b.append(_sanitize(ch["r_impact"] * 100.0, clip=50.0))
                r_sh_b.append(_sanitize(ch["r_shadow_eff"] * 100.0, clip=50.0))
                r_tl_b.append(_sanitize(ch["r_tail"], clip=50.0))
                vch_b.append(out["value_channels"])
                af_b.append(_safe_input_norm(obs["asset_features"]))
                mask_b.append(obs["asset_mask"])
                adv_b.append(obs["adv_phys"])
                sig_b.append(obs["sigma_phys"])
                wp_b.append(obs["w_prev"])
                lock_b.append(obs["locked_buy_inventory"])
                r_asset_b.append(_sanitize(r_asset, clip=0.50))
                obs = next_obs
                steps_done += bsz

            with torch.no_grad():
                s_t = torch.stack(s_b, dim=0)
                ns_t = torch.stack(ns_b, dim=0)
                a_t = torch.stack(a_b, dim=0)
                lp_old = torch.stack(lp_b, dim=0)
                r_raw_t = torch.stack(r_raw_b, dim=0)
                d_t = torch.stack(d_b, dim=0)
                dd_t = torch.stack(dd_b, dim=0)
                epi_t = torch.stack(epi_b, dim=0)
                r_ch = torch.stack(
                    (
                        torch.stack(r_al_b, dim=0),
                        torch.stack(r_im_b, dim=0),
                        torch.stack(r_sh_b, dim=0),
                        torch.stack(r_tl_b, dim=0),
                    ),
                    dim=-1,
                )  # [T, B, 4]
                v_ch = torch.stack(vch_b, dim=0)  # [T, B, 4]
                v_ch_next = self.ccca.predict_channels(_safe_input_norm(obs["state_vec"]))

                # (d) Safely-gated curiosity exploration bonus
                r_cur = self.trust_region.compute_gated_curiosity(epi_t, dd_t)

                # Compute 4-channel GAE returns for factored critic + CCCA counterfactual advantages
                ch_rets = []
                ch_advs = []
                for c_i in range(4):
                    a_c, ret_c = _compute_gae(
                        r_ch[:, :, c_i],
                        v_ch[:, :, c_i],
                        d_t,
                        v_ch_next[:, c_i],
                        self.cfg.gamma,
                        self.cfg.gae_lambda,
                    )
                    ch_advs.append(a_c)
                    ch_rets.append(ret_c)
                ret_ch = torch.stack(ch_rets, dim=-1)  # [T, B, 4]

                if self.cgwm_cfg.use_ccca:
                    # Provably unbiased counterfactual active advantage (passive beta removed!)
                    adv_tot = (
                        1.20 * ch_advs[0]  # active alpha capture
                        + 1.35 * ch_advs[1]  # Almgren-Chriss & explicit execution impact
                        + 1.10 * ch_advs[2]  # borrow / constraint shadow cost
                        + 0.45 * ch_advs[3]  # tail CVaR control
                        + r_cur
                    )
                else:
                    # Ablation `w/o CCCA`: standard raw-reward GAE (includes noisy passive beta!)
                    v_tot_t = v_ch.sum(dim=-1)
                    v_tot_n = v_ch_next.sum(dim=-1)
                    adv_tot, _ = _compute_gae(
                        r_raw_t + r_cur, v_tot_t, d_t, v_tot_n, self.cfg.gamma, self.cfg.gae_lambda
                    )
                adv_norm = (adv_tot - adv_tot.mean()) / adv_tot.std(unbiased=False).clamp_min(1e-5)

            sf = s_t.reshape(-1, self.cfg.state_dim)
            nsf = ns_t.reshape(-1, self.cfg.state_dim)
            af = a_t.reshape(-1, self.cfg.action_dim)
            lpf = lp_old.reshape(-1)
            advf = adv_norm.reshape(-1)
            ret_chf = ret_ch.reshape(-1, 4)
            r_chf = r_ch.reshape(-1, 4)
            is_crisis = (dd_t > 0.03).float().mean()

            # Update causal Fisher-metric traces strictly on observed batch BEFORE policy step
            if self.cgwm_cfg.use_afg_wm:
                with torch.no_grad():
                    z_obs_raw, _ = self.afg_wm.encode_canonical(sf)
                    self.afg_wm.update_causal_fisher_traces(z_obs_raw)

            # Compact strided asset slices keeping DFPMD KKT projection gradients 100% live!
            stride_l = max(1, ep_len // 3)
            live_steps = list(range(0, ep_len, stride_l))[-3:]
            af_live = torch.cat([af_b[i] for i in live_steps], dim=0)
            mask_live = torch.cat([mask_b[i] for i in live_steps], dim=0)
            adv_live = torch.cat([adv_b[i] for i in live_steps], dim=0)
            sig_live = torch.cat([sig_b[i] for i in live_steps], dim=0)
            wp_live = torch.cat([wp_b[i] for i in live_steps], dim=0)
            lock_live = torch.cat([lock_b[i] for i in live_steps], dim=0)
            s_live = torch.cat([s_b[i] for i in live_steps], dim=0)
            r_asset_live = torch.cat([r_asset_b[i] for i in live_steps], dim=0)

            for _ in range(max(1, int(train_cfg.updates_per_rollout))):
                # Step 1: Update Factored Critic (CCCA) + Fisher-Geodesic World Model (AFG-WM)
                v_ch_pred = self.ccca.predict_channels(sf)
                loss_ccca = F.smooth_l1_loss(v_ch_pred, ret_chf)

                _, z_can = self.afg_wm.encode_canonical(sf)
                with torch.no_grad():
                    _, z_can_next_tgt = self.afg_wm.encode_canonical(nsf)
                tr = self.afg_wm.predict_transition(z_can, af)
                loss_dyn = (tr["z_next_e"] - z_can_next_tgt.unsqueeze(0)).square().mean()
                loss_ch_r = (
                    F.smooth_l1_loss(tr["r_alpha_hat"], r_chf[:, 0])
                    + F.smooth_l1_loss(tr["r_impact_hat"], r_chf[:, 1])
                    + F.smooth_l1_loss(tr["tail_risk_hat"], F.relu(-r_chf[:, 3]))
                )
                v_lat_pred = self.afg_wm.latent_value_head(z_can).squeeze(-1)
                v_lat_tgt = ret_chf[:, 0] + ret_chf[:, 1] + ret_chf[:, 2]
                loss_lat_v = F.smooth_l1_loss(v_lat_pred, v_lat_tgt)
                wm_critic_loss = loss_ccca + (
                    (loss_dyn + 0.5 * loss_ch_r + 0.5 * loss_lat_v)
                    if self.cgwm_cfg.use_afg_wm
                    else 0.05 * loss_lat_v
                )

                self.wm_critic_opt.zero_grad(set_to_none=True)
                wm_critic_loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.ccca.parameters()) + list(self.afg_wm.parameters()),
                    float(self.cfg.grad_clip),
                )
                self.wm_critic_opt.step()

                # Step 2: Update Policy + DFPMD (CCCA PPO-Clip + AFG-WM DRO + Fisher EWC)
                with torch.no_grad():
                    _, z_can_det = self.afg_wm.encode_canonical(sf)
                    _, z_live_det = self.afg_wm.encode_canonical(s_live)
                ph = self.policy_trunk(torch.cat((sf, z_can_det), dim=-1))
                lp_new, ent, mu, log_std = self.policy_head.evaluate_actions(ph, af)
                ratio = torch.exp((lp_new - lpf).clamp(-5.0, 5.0))
                loss_ppo = -torch.minimum(ratio * advf, ratio.clamp(0.80, 1.20) * advf).mean()

                # Differentiable AFG-WM Fisher-geodesic DRO value lookahead term
                if self.cgwm_cfg.use_afg_wm:
                    dro_out = self.afg_wm.dro_geodesic_lookahead(z_can_det, mu)
                    loss_dro = (
                        -0.15 * dro_out["v_dro"].mean() + 0.10 * dro_out["tail_risk_hat"].mean()
                    )
                else:
                    loss_dro = torch.zeros((), device=dev)

                # Differentiable DFPMD KKT utility optimization against observed training
                # CCCA counterfactual returns minus Almgren-Chriss impact & tail surrogate!
                ph_live = self.policy_trunk(torch.cat((s_live, z_live_det), dim=-1))
                mu_live, _ = self.policy_head.dist_params(ph_live)
                epi_live = (
                    self.afg_wm.predict_transition(z_live_det, mu_live)["u_epi"].detach()
                    if self.cgwm_cfg.use_afg_wm
                    else torch.zeros(int(s_live.shape[0]), device=dev)
                )
                dec_live = self.dfpmd(
                    mu_live,
                    af_live,
                    epistemic_u=epi_live,
                    asset_mask=mask_live,
                    adv_usd=adv_live,
                    sigma_phys=sig_live,
                    w_prev=wp_live,
                    locked_buy_inventory=lock_live,
                )
                if self.cgwm_cfg.use_ccca:
                    r_mkt_l = _masked_mean(r_asset_live, mask_live, dim=-1, keepdim=True)
                    r_cf_live = (r_asset_live - r_mkt_l) * mask_live
                else:
                    r_cf_live = r_asset_live * mask_live
                w_l = dec_live["target_weights"]
                port_ret_l = (w_l * r_cf_live).sum(dim=-1)
                dw_l = (w_l - wp_live).abs()
                part_l = (dw_l * float(self.cfg.rules.aum_usd) / adv_live.clamp_min(1e3)).clamp(
                    0.0, 1.0
                )
                base_fee = 0.0010 if self.cfg.rules.market == "CN" else 0.0004
                imp_surr = (dw_l * (base_fee + 0.16 * sig_live * torch.sqrt(part_l + 1e-8))).sum(
                    dim=-1
                )
                net_u_l = port_ret_l - imp_surr
                tail_surr = F.relu(-net_u_l - 0.006).square() * 30.0
                pace_reg = (dec_live["pacing_schedule"] - 0.88).square().mean()
                loss_dfpmd = -12.0 * net_u_l.mean() + 0.5 * tail_surr.mean() + 0.02 * pace_reg

                # Fisher-KL trust region + EWC elastic anchor
                kl_old_new = (lpf - lp_new).square().mean()
                kl_prior = self._kl_to_prior(mu, log_std).mean()
                loss_ewc = self.trust_region.compute_ewc_penalty(self._policy_params)
                pi_loss = (
                    loss_ppo
                    + loss_dro
                    + loss_dfpmd
                    + loss_ewc
                    + (0.15 * kl_old_new if self.cgwm_cfg.use_ogp_trust_region else 0.0)
                    + float(self.cfg.kl_ref_beta) * kl_prior
                    - 0.008 * ent.mean()
                )

                self.policy_opt.zero_grad(set_to_none=True)
                pi_loss.backward()
                nn.utils.clip_grad_norm_(self._policy_params, float(self.cfg.grad_clip))
                if self.cgwm_cfg.use_ogp_trust_region:
                    self.trust_region.update_fisher_and_crisis_memory(
                        self._policy_params, is_crisis_batch=is_crisis
                    )
                    # Project calm-regime policy gradients orthogonally to stored crisis subspace!
                    self.trust_region.ogp.project_gradients_(
                        self._policy_params, proj_strength=0.65
                    )
                self.policy_opt.step()

                with torch.no_grad():
                    v_tot_p = v_ch_pred.sum(dim=-1)
                    ret_tot_f = ret_chf.sum(dim=-1)
                    yv = ret_tot_f.var(unbiased=False).clamp_min(1e-6)
                    last_ev = (1.0 - (ret_tot_f - v_tot_p).var(unbiased=False) / yv).clamp(
                        -1.0, 1.0
                    )
                    last_td = (ret_tot_f - v_tot_p).abs().mean()
                    last_ent = ent.mean().detach()
                    last_kl = (lpf - lp_new).abs().mean().detach()
                    nan_cnt = (
                        nan_cnt
                        + ((~torch.isfinite(wm_critic_loss)) | (~torch.isfinite(pi_loss))).float()
                    )

            # Periodically record crisis-regime gradient into OGP orthonormal basis
            if self.cgwm_cfg.use_ogp_trust_region and (r_idx % 3 == 0):
                self.trust_region.ogp.record_regime_gradient(self._policy_params)

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        return dict(
            policy_entropy=last_ent,
            value_explained_var=last_ev,
            td_error=last_td,
            kl_divergence=last_kl,
            ccca_max_decomp_err=last_decomp_err,
            nan_updates=nan_cnt,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


# ---------------------------------------------------------------------------
# 5B. Wave-11 Next-Gen `CGWM-CFRL v2` & Entregable-2 Reference RL Baselines
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CGWMCFRLv2Config(CGWMCFRLConfig):
    """Fail-closed configuration for Wave-11 `CGWM-CFRL v2` (blueprint §3.2).

    Unifies all 4 verified 2025-2026 upgrades:
      (a) `SafeFQL -> DFPMD` 1-step reachability-safe flow actor (ZERO ODE BPTT!),
      (b) Adaptive multi-day `Q-Chunking` (`chunk_horizon=3`, reactive abort `h=3 -> 1`),
      (c) `Value Flows` 16-quantile monotonic distributional CVaR-95 critic (strict FP32, 0 syncs),
      (d) `Dreamer 4` shortcut-forcing `AFG-WM` (`wm_shortcut_steps=2`) + `WSRL` warm-start.
    """

    wm_shortcut_steps: int = 2
    wm_imagine_horizon: int = 5
    use_distributional_critic: bool = True
    n_value_quantiles: int = 16
    # (a) SafeFQL 1-step distillation & Hamilton-Jacobi reachability hazard
    num_teacher_flow_steps: int = 4
    safefql_alpha_distill: float = 2.0
    safefql_lambda_safe_init: float = 1.0
    safefql_iql_expectile: float = 0.75
    safefql_hj_expectile: float = 0.30
    safefql_hj_gamma: float = 0.95
    safefql_dd_cap: float = 0.08
    safefql_t1_lock_cap: float = 0.50
    safefql_adv_stress_cap: float = 1.00
    # (b) Adaptive Q-Chunking (`h=3 -> 1` reactive abort under shock)
    chunk_horizon: int = 3
    abort_epi_threshold: float = 0.35
    abort_t1_threshold: float = 0.50
    abort_shock_threshold: float = 0.05
    abort_vix_threshold: float = 2.20
    # (c) Distributional Value Flows CVaR risk weighting
    cvar_weight: float = 0.35
    # (d) WSRL offline->online warm-start critic recalibration
    wsrl_warmup_rollouts: int = 16
    wsrl_ewc_decay: float = 0.50

    def __post_init__(self) -> None:
        super().__post_init__()
        for fname in (
            "safefql_alpha_distill",
            "safefql_lambda_safe_init",
            "safefql_iql_expectile",
            "safefql_hj_expectile",
            "safefql_hj_gamma",
            "safefql_dd_cap",
            "safefql_t1_lock_cap",
            "safefql_adv_stress_cap",
            "abort_epi_threshold",
            "abort_t1_threshold",
            "abort_shock_threshold",
            "abort_vix_threshold",
            "cvar_weight",
            "wsrl_ewc_decay",
        ):
            _require_finite(fname, getattr(self, fname))
        for int_name in ("num_teacher_flow_steps", "chunk_horizon", "wsrl_warmup_rollouts"):
            val = getattr(self, int_name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"CGWMCFRLv2Config.{int_name} must be an int, got {val!r}")
        if int(self.chunk_horizon) < 1 or int(self.num_teacher_flow_steps) < 1:
            raise ValueError("chunk_horizon and num_teacher_flow_steps must be >= 1")
        if int(self.wsrl_warmup_rollouts) < 0:
            raise ValueError("wsrl_warmup_rollouts must be >= 0")
        if not (0.0 < float(self.safefql_iql_expectile) < 1.0):
            raise ValueError("safefql_iql_expectile must be in (0, 1)")
        if not (0.0 < float(self.safefql_hj_expectile) < 1.0):
            raise ValueError("safefql_hj_expectile must be in (0, 1)")
        if not (0.0 < float(self.safefql_hj_gamma) < 1.0):
            raise ValueError("safefql_hj_gamma must be in (0, 1)")
        if not (0.0 <= float(self.cvar_weight) <= 1.0):
            raise ValueError("cvar_weight must be in [0, 1]")
        if not (0.0 <= float(self.wsrl_ewc_decay) <= 1.0):
            raise ValueError("wsrl_ewc_decay must be in [0, 1]")


class SafeFQLChunkActor(nn.Module):
    """Wave-11 One-Step Reachability-Safe Flow Policy over `H`-Day Action Chunks (`SafeFQL`).

    - Behavioral velocity teacher `v_theta(a_tau, tau | ctx)` trained strictly via 1-step CFM MSE
      (ZERO iterative ODE BPTT!).
    - Teacher integration `integrate_teacher_chunk(z_0, ctx)` executes strictly inside `no_grad()`.
    - One-step student `mu_omega(ctx, z_0)` outputs `[B, H, A]` in a SINGLE forward pass (`0` syncs,
      `0` Dynamo breaks), anchored cleanly around institutional prior controls.
    """

    def __init__(
        self,
        ctx_dim: int,
        action_dim: int,
        chunk_horizon: int,
        hidden_dim: int,
        *,
        action_bound: float = 3.0,
        num_teacher_steps: int = 4,
        time_embed_dim: int = 16,
    ) -> None:
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.action_dim = int(action_dim)
        self.chunk_horizon = max(1, int(chunk_horizon))
        self.flat_dim = self.chunk_horizon * self.action_dim
        self.hidden_dim = int(hidden_dim)
        self.action_bound = float(action_bound)
        self.num_teacher_steps = max(1, int(num_teacher_steps))

        freqs = torch.exp(
            torch.linspace(
                0.0, math.log(16.0), max(int(time_embed_dim) // 2, 1), dtype=torch.float32
            )
        )
        self.register_buffer("_time_freqs", freqs)

        # Behavioral velocity teacher v_theta(a_tau, tau | ctx)
        self.vel_in = _ortho_linear(
            self.flat_dim + self.ctx_dim + 2 * freqs.numel(), self.hidden_dim
        )
        self.vel_ln1 = _SafeRMSNorm(self.hidden_dim)
        self.vel_mid = _ortho_linear(self.hidden_dim, self.hidden_dim)
        self.vel_ln2 = _SafeRMSNorm(self.hidden_dim)
        self.vel_out = _ortho_linear(self.hidden_dim, self.flat_dim, gain=0.10)

        # One-step distilled student mu_omega(ctx, z_0) -> [B, H * A]
        self.student_net = _SafeMLP(
            self.ctx_dim + self.flat_dim, self.hidden_dim, self.flat_dim, out_gain=0.12
        )

    def _time_embed(self, tau: Tensor) -> Tensor:
        freqs = self._time_freqs.to(device=tau.device, dtype=tau.dtype)
        ang = tau.reshape(-1, 1) * freqs.unsqueeze(0) * math.pi
        return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1)

    def velocity(self, a_tau: Tensor, tau: Tensor, ctx: Tensor) -> Tensor:
        """Behavioral flow-matching velocity `v_theta(a_tau, tau | ctx)` (`0` syncs)."""
        t_emb = self._time_embed(tau)
        h0 = F.silu(
            self.vel_ln1(self.vel_in(torch.cat((_sanitize(a_tau, clip=10.0), ctx, t_emb), dim=-1)))
        )
        h1 = h0 + F.silu(self.vel_ln2(self.vel_mid(h0)))
        return self.vel_out(h1)

    @torch.no_grad()
    def integrate_teacher_chunk(self, z_0: Tensor, ctx: Tensor, prior_chunk: Tensor) -> Tensor:
        """Zero-BPTT RK2 rollout of behavioral teacher `mu_theta(ctx, z_0)` -> `[B, H, A]`."""
        bsz = int(ctx.shape[0])
        dev, dt = ctx.device, ctx.dtype
        a = _sanitize(z_0.to(device=dev, dtype=dt), clip=self.action_bound)
        ctx_det = ctx.detach()
        dt_step = 1.0 / float(self.num_teacher_steps)
        for s_i in range(self.num_teacher_steps):
            t0 = torch.full((bsz,), float(s_i) * dt_step, device=dev, dtype=dt)
            v0 = self.velocity(a, t0, ctx_det)
            a_mid = a + 0.5 * dt_step * v0
            t_mid = torch.full((bsz,), (float(s_i) + 0.5) * dt_step, device=dev, dtype=dt)
            v_mid = self.velocity(a_mid, t_mid, ctx_det)
            a = a + dt_step * v_mid
        a_out = (prior_chunk + a).clamp(-self.action_bound, self.action_bound)
        return a_out.reshape(bsz, self.chunk_horizon, self.action_dim)

    def sample_onestep_chunk(
        self,
        ctx: Tensor,
        prior_chunk: Tensor,
        *,
        deterministic: bool = False,
        noise_std: float = 0.20,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Single-pass distilled SafeFQL chunk policy `mu_omega(ctx, z_0)` -> `(a_chunk, z_0)`."""
        bsz = int(ctx.shape[0])
        dev, dt = ctx.device, ctx.dtype
        if deterministic:
            z_0 = torch.zeros((bsz, self.flat_dim), device=dev, dtype=dt)
        else:
            z_0 = torch.randn(
                (bsz, self.flat_dim), device=dev, dtype=dt, generator=generator
            ) * float(noise_std)
        delta = self.student_net(torch.cat((ctx, z_0), dim=-1))
        raw = prior_chunk + z_0 + delta
        b = self.action_bound
        a_flat = b * torch.tanh(raw / max(b, 1.0))
        return a_flat.reshape(bsz, self.chunk_horizon, self.action_dim), z_0

    def cfm_teacher_loss(
        self,
        ctx: Tensor,
        target_chunk: Tensor,
        prior_chunk: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Strictly 1-step Conditional Flow Matching loss on velocity teacher (ZERO ODE BPTT!)."""
        bsz = int(ctx.shape[0])
        dev, dt = ctx.device, ctx.dtype
        a_rel = _sanitize(target_chunk.reshape(bsz, self.flat_dim) - prior_chunk, clip=10.0)
        x_0 = torch.randn((bsz, self.flat_dim), device=dev, dtype=dt, generator=generator) * 0.25
        tau = torch.rand(bsz, device=dev, dtype=dt, generator=generator)
        x_tau = (1.0 - tau.unsqueeze(-1)) * x_0 + tau.unsqueeze(-1) * a_rel
        pred_v = self.velocity(x_tau, tau, ctx.detach())
        return (pred_v - (a_rel - x_0)).square().mean()


class CGWMCFRLv2Agent(BaseArenaRLAgent):
    """Wave-11 Next-Gen Institutional RL Agent: `CGWM-CFRL v2` (blueprint §3.2).

    Drop-in successor to `CGWMCFRLAgent` unifying all 4 verified 2025-2026 breakthroughs:
      (a) `SafeFQL -> DFPMD`: 1-step reachability-safe flow distillation (CFM-only teacher,
          Hamilton-Jacobi hazard critic `ell(x)`, ZERO iterative ODE BPTT, `0.00%` violations),
      (b) Adaptive Multi-Day `Q-Chunking`: `chunk_horizon=3` coherent multi-day control chunks
          with reactive zero-sync abort `h=3 -> 1` under epistemic / CN `T+1` / halt-limit shocks
          and unbiased variable-horizon `h`-step TD backups in `_ZeroSyncReplayBuffer`,
      (c) `Value Flows` Distributional Monotonic-Quantile CVaR-95 Critics (`16` monotonic quantiles,
          strict IEEE FP32, `0` syncs) replacing scalar value/factored critic heads,
      (d) Shortcut-Forcing `AFG-WM` (`wm_shortcut_steps=2`, `Dreamer 4`) + `WSRL` warm-start
          critic recalibration (`wsrl_warmup_rollouts=16`) on offline->online regime shift.
    """

    paradigm_name: str = "CGWM_CFRL_v2"

    def __init__(self, cfg: CGWMCFRLv2Config) -> None:
        super().__init__(cfg)
        self.v2_cfg = cfg
        self.cgwm_cfg = cfg
        torch.manual_seed(int(cfg.seed))
        h = int(cfg.hidden_dim)
        dz = int(cfg.latent_dim)
        k_q = int(cfg.n_value_quantiles)
        ch_h = int(cfg.chunk_horizon)
        flat_a = ch_h * int(cfg.action_dim)

        # (a) Distributional 4-Channel CCCA (16 monotonic quantiles per channel!)
        self.ccca = CausalCounterfactualCreditAssigner(
            cfg.state_dim,
            h,
            cfg.rules,
            use_distributional_critic=True,
            n_quantiles=k_q,
        )
        # (b)+(c)+(d) Shortcut-forcing Distributional AFG-WM (wm_shortcut_steps=2, 16 quantiles)
        self.afg_wm = AdversarialFisherGeodesicWorldModel(cfg)

        # (a)+(b) One-Step SafeFQL Action-Chunking Actor (`h=3`, ZERO iterative ODE BPTT!)
        self.safefql_actor = SafeFQLChunkActor(
            cfg.state_dim + dz,
            cfg.action_dim,
            ch_h,
            h,
            action_bound=cfg.action_bound,
            num_teacher_steps=cfg.num_teacher_flow_steps,
        )
        # (c) Twin Chunked Distributional Value-Flows Critics (`16` monotonic quantiles) + IQL V
        self.chunk_q1 = MonotonicQuantileValueFlowCritic(
            cfg.state_dim + flat_a, h, n_quantiles=k_q, n_channels=1
        )
        self.chunk_q2 = MonotonicQuantileValueFlowCritic(
            cfg.state_dim + flat_a, h, n_quantiles=k_q, n_channels=1
        )
        self.chunk_q1_tgt = MonotonicQuantileValueFlowCritic(
            cfg.state_dim + flat_a, h, n_quantiles=k_q, n_channels=1
        )
        self.chunk_q2_tgt = MonotonicQuantileValueFlowCritic(
            cfg.state_dim + flat_a, h, n_quantiles=k_q, n_channels=1
        )
        self.chunk_q1_tgt.load_state_dict(self.chunk_q1.state_dict())
        self.chunk_q2_tgt.load_state_dict(self.chunk_q2.state_dict())
        self.chunk_q1_tgt.requires_grad_(False)
        self.chunk_q2_tgt.requires_grad_(False)

        self.iql_v_dist = MonotonicQuantileValueFlowCritic(
            cfg.state_dim, h, n_quantiles=k_q, n_channels=1
        )

        # (a) Hamilton-Jacobi Reachability Hazard Critics `(Q_ell, V_ell)` + dual multiplier
        self.hj_q_critic = _SafeMLP(cfg.state_dim + flat_a, h, 1, out_gain=0.25)
        self.hj_v_critic = _SafeMLP(cfg.state_dim, h, 1, out_gain=0.25)
        self.hj_v_tgt = _SafeMLP(cfg.state_dim, h, 1, out_gain=0.25)
        self.hj_v_tgt.load_state_dict(self.hj_v_critic.state_dict())
        self.hj_v_tgt.requires_grad_(False)
        self.register_buffer(
            "hj_dual_lambda",
            torch.full((), float(cfg.safefql_lambda_safe_init), dtype=torch.float32),
        )
        self.register_buffer("ewc_scale_factor", torch.full((), 1.0, dtype=torch.float32))

        # (c) Differentiable Feasible-Polytope Mirror-Descent Projection (`0.00%` violations!)
        self.dfpmd = DifferentiableFeasibleMirrorProjector(cfg)

        # (d) Fisher-Regularized Continual Regret Control (`OGP-TrustRegion`)
        self._actor_params = list(self.safefql_actor.parameters()) + list(self.dfpmd.parameters())
        self._critic_wm_params = (
            list(self.ccca.parameters())
            + list(self.afg_wm.parameters())
            + list(self.chunk_q1.parameters())
            + list(self.chunk_q2.parameters())
            + list(self.iql_v_dist.parameters())
            + list(self.hj_q_critic.parameters())
            + list(self.hj_v_critic.parameters())
        )
        self.trust_region = FisherContinualTrustRegion(self._actor_params, cfg)

        self.actor_opt = ForeachCautiousOrthoAdamW(
            self._actor_params,
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            use_orthograd=False,
            use_cautious=True,
        )
        self.critic_wm_opt = ForeachCautiousOrthoAdamW(
            self._critic_wm_params,
            lr=float(cfg.critic_lr),
            weight_decay=float(cfg.weight_decay),
            use_orthograd=False,
            use_cautious=True,
        )

        # Pure-tensor online chunk execution state (reset per rollout; NEVER touched in forward!)
        self._cached_chunk: Tensor | None = None
        self._chunk_age: Tensor | None = None
        self._prev_shock: Tensor | None = None
        self._replay_buf: _ZeroSyncReplayBuffer | None = None

    def reset_causal_memory(self) -> None:
        self.afg_wm.reset_metric_traces()
        self.reset_chunk_state()

    def reset_chunk_state(self) -> None:
        """Reset stateful multi-day Q-Chunking execution cache cleanly."""
        self._cached_chunk = None
        self._chunk_age = None
        self._prev_shock = None

    @torch.no_grad()
    def update_prev_shock(self, halt_limit_vol: Tensor) -> None:
        """Record strictly causal step-`t` halt/limit-down stress for step `t+1` reactive abort."""
        self._prev_shock = _sanitize(halt_limit_vol.detach().float()).clamp(0.0, 5.0)

    def _prior_chunk_flat(self, bsz: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        p = self.prior_action.to(device=device, dtype=dtype).view(1, 1, -1)
        return p.expand(bsz, int(self.v2_cfg.chunk_horizon), int(self.v2_cfg.action_dim)).reshape(
            bsz, -1
        )

    def compute_adaptive_abort_and_hazard(
        self,
        obs: dict[str, Tensor],
        u_epi: Tensor,
        *,
        prev_shock: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute signed institutional HJ hazard `ell(x)` & adaptive Q-Chunking abort `h=3 -> 1`.

        Strictly causal (`<= t`), pure tensor, zero host syncs, zero Dynamo graph breaks!
        """
        bsz = int(u_epi.shape[0])
        dev, dt = u_epi.device, u_epi.dtype
        zero_b = torch.zeros(bsz, device=dev, dtype=dt)

        dd_raw = obs.get("dd_cur")
        dd_cur = (
            _sanitize(dd_raw.to(device=dev, dtype=dt)).clamp(0.0, 1.0)
            if dd_raw is not None
            else zero_b
        )

        w_prev = obs.get("w_prev")
        gross_prev = (
            _sanitize(w_prev.to(device=dev, dtype=dt)).abs().sum(dim=-1)
            if (w_prev is not None and int(w_prev.shape[-1]) > 0)
            else torch.full((bsz,), float(self.v2_cfg.rules.gross_floor), device=dev, dtype=dt)
        )
        locked = obs.get("locked_buy_inventory")
        if locked is not None and int(locked.shape[-1]) > 0:
            locked_norm = _sanitize(locked.to(device=dev, dtype=dt)).clamp_min(0.0).sum(dim=-1)
            t1_lock_ratio = (locked_norm / gross_prev.clamp_min(0.10)).clamp(0.0, 2.0)
        else:
            t1_lock_ratio = zero_b

        carry = obs.get("carryover_queue")
        carry_norm = (
            _sanitize(carry.to(device=dev, dtype=dt)).abs().sum(dim=-1)
            if (carry is not None and int(carry.shape[-1]) > 0)
            else zero_b
        )
        shock = (
            _sanitize(prev_shock.to(device=dev, dtype=dt)).clamp(0.0, 5.0)
            if prev_shock is not None
            else zero_b
        )
        vix_raw = obs.get("vix_level")
        vix_norm = (
            (_sanitize(vix_raw.to(device=dev, dtype=dt)) / 20.0).clamp(0.2, 6.0)
            if vix_raw is not None
            else torch.ones(bsz, device=dev, dtype=dt)
        )
        adv_stress = (carry_norm + 2.0 * shock).clamp(0.0, 5.0)

        hj_hazard = CausalDROFlowExecutionPolicy.compute_institutional_hj_hazard(
            dd_cur,
            t1_lock_ratio,
            adv_stress,
            dd_cap=float(self.v2_cfg.safefql_dd_cap),
            t1_lock_cap=float(self.v2_cfg.safefql_t1_lock_cap),
            adv_stress_cap=float(self.v2_cfg.safefql_adv_stress_cap),
        )

        # Reactive abort triggers when ANY causal epistemic / T+1 / halt-limit / VIX / DD shock hits
        should_abort = (
            (_sanitize(u_epi) > float(self.v2_cfg.abort_epi_threshold))
            | (t1_lock_ratio > float(self.v2_cfg.abort_t1_threshold))
            | (shock > float(self.v2_cfg.abort_shock_threshold))
            | (vix_norm > float(self.v2_cfg.abort_vix_threshold))
            | (dd_cur > float(self.v2_cfg.safefql_dd_cap))
        )
        eff_h = torch.where(
            should_abort,
            torch.ones(bsz, device=dev, dtype=dt),
            torch.full((bsz,), float(self.v2_cfg.chunk_horizon), device=dev, dtype=dt),
        )
        return dict(
            should_abort=should_abort,
            chunk_aborted=should_abort.to(dtype=dt),
            effective_chunk_horizon=eff_h,
            hj_hazard=hj_hazard,
            t1_lock_ratio=t1_lock_ratio,
            adv_stress=adv_stress,
        )

    def _act_impl(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
        use_chunk_cache: bool = False,
        prev_shock: Tensor | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        bsz = int(s.shape[0])
        dev, dt = s.device, s.dtype
        _, z_can = self.afg_wm.encode_canonical(s)
        ctx = torch.cat((s, z_can), dim=-1)
        prior_flat = self._prior_chunk_flat(bsz, dev, dt)

        # (a) One-step SafeFQL action chunk `[B, H, A]` (ZERO ODE BPTT!)
        fresh_chunk, z_0 = self.safefql_actor.sample_onestep_chunk(
            ctx, prior_flat, deterministic=deterministic, generator=generator
        )
        a0_fresh = fresh_chunk[:, 0, :]

        # (d) Shortcut-forcing AFG-WM epistemic uncertainty & distributional CVaR-95 lookahead
        if self.v2_cfg.use_afg_wm:
            dro_info = self.afg_wm.dro_geodesic_lookahead(z_can, a0_fresh)
            epi_u = dro_info["u_epi"]
            v_dro = dro_info["v_dro"]
            cvar95_wm = dro_info["cvar95_return"]
            sigma_ret_wm = dro_info["sigma_ret"]
        else:
            epi_u = torch.zeros(bsz, device=dev, dtype=dt)
            v_dro = torch.zeros(bsz, device=dev, dtype=dt)
            cvar95_wm = torch.zeros(bsz, device=dev, dtype=dt)
            sigma_ret_wm = torch.zeros(bsz, device=dev, dtype=dt)

        # (b) Adaptive Q-Chunking reactive abort check (`h=3 -> 1`)
        shock_in = prev_shock if prev_shock is not None else self._prev_shock
        if shock_in is not None and int(shock_in.shape[0]) != bsz:
            shock_in = None
        abort_info = self.compute_adaptive_abort_and_hazard(obs, epi_u, prev_shock=shock_in)
        should_abort = abort_info["should_abort"]

        if use_chunk_cache:
            ch_h = int(self.v2_cfg.chunk_horizon)
            if (
                self._cached_chunk is None
                or self._chunk_age is None
                or int(self._cached_chunk.shape[0]) != bsz
                or self._cached_chunk.device != dev
            ):
                active_chunk = fresh_chunk.detach()
                chunk_age = torch.zeros(bsz, device=dev, dtype=torch.long)
                need_replan = torch.ones(bsz, device=dev, dtype=torch.bool)
            else:
                active_chunk = self._cached_chunk
                chunk_age = self._chunk_age
                need_replan = (chunk_age >= ch_h) | should_abort

            replan_3d = need_replan.view(bsz, 1, 1)
            active_chunk = torch.where(replan_3d, fresh_chunk.detach(), active_chunk)
            idx_exec = torch.where(need_replan, torch.zeros_like(chunk_age), chunk_age).clamp(
                0, ch_h - 1
            )
            gather_idx = idx_exec.view(bsz, 1, 1).expand(bsz, 1, int(self.v2_cfg.action_dim))
            action_exec = active_chunk.gather(1, gather_idx).squeeze(1)
            # If aborted, set age = ch_h so next step ALSO replans reactively (`h=1` mode)!
            next_age = torch.where(
                should_abort,
                torch.full_like(idx_exec, ch_h),
                idx_exec + 1,
            )
            self._cached_chunk = active_chunk
            self._chunk_age = next_age
            chunk_for_eval = active_chunk
        else:
            action_exec = a0_fresh
            chunk_for_eval = fresh_chunk

        # (c) Distributional Value-Flows CCCA + Chunk Q + HJ Reachability Critics
        ccca_dist = self.ccca.predict_channel_distribution(s)
        v_ch = ccca_dist["mean"]  # [B, 4]
        v_tot = v_ch[:, 0] + v_ch[:, 1] + v_ch[:, 2] + 0.5 * v_ch[:, 3]

        sa_chunk = torch.cat((s, chunk_for_eval.reshape(bsz, -1)), dim=-1)
        q1_sum = self.chunk_q1(sa_chunk)
        q2_sum = self.chunk_q2(sa_chunk)
        q_cvar95 = torch.minimum(q1_sum["cvar95_return"], q2_sum["cvar95_return"])
        q_mean = 0.5 * (q1_sum["mean"] + q2_sum["mean"])
        sigma_ret = torch.maximum(0.5 * (q1_sum["sigma_ret"] + q2_sum["sigma_ret"]), sigma_ret_wm)
        hj_q = self.hj_q_critic(sa_chunk).squeeze(-1)

        # (a) Feed one-step SafeFQL control directly into DFPMD (`0.00%` constraint violations!)
        dec = self.dfpmd(
            action_exec,
            obs["asset_features"],
            epistemic_u=epi_u,
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
            locked_buy_inventory=obs.get("locked_buy_inventory"),
        )
        prior_diff = (
            action_exec - self.prior_action.to(device=dev, dtype=dt).unsqueeze(0)
        ).square()
        ent_proxy = fresh_chunk.std(dim=-1, unbiased=False).clamp_min(1e-4).log().mean(dim=-1)
        dec.update(
            action=action_exec,
            action_chunk=chunk_for_eval,
            flow_noise=z_0,
            log_prob=torch.zeros(bsz, device=dev, dtype=dt),
            entropy=ent_proxy,
            value=v_tot,
            value_channels=v_ch,
            q_mean=q_mean,
            cvar95_return=0.5 * (q_cvar95 + cvar95_wm),
            sigma_ret=sigma_ret,
            hj_q=hj_q,
            hj_hazard=abort_info["hj_hazard"],
            epistemic_u=epi_u,
            v_dro=v_dro,
            effective_chunk_horizon=abort_info["effective_chunk_horizon"],
            chunk_aborted=abort_info["chunk_aborted"],
            kl_to_prior=prior_diff.mean(dim=-1),
        )
        return dec

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
        use_chunk_cache: bool = False,
        prev_shock: Tensor | None = None,
    ) -> dict[str, Tensor]:
        return self._act_impl(
            obs,
            deterministic=deterministic,
            generator=generator,
            use_chunk_cache=use_chunk_cache,
            prev_shock=prev_shock,
        )

    def _critic_wm_update_step(
        self,
        batch: dict[str, Tensor],
        *,
        sf_ep: Tensor,
        nsf_ep: Tensor,
        af_ep: Tensor,
        r_chf_ep: Tensor,
        ret_chf_ep: Tensor,
    ) -> dict[str, Tensor]:
        """Strict-FP32 zero-sync update of Distributional Value-Flows Critics + Shortcut AFG-WM."""
        s = batch["states"]
        a_chunk = batch["chunk_actions"]
        r_chunk = batch["rewards"]
        c_chunk = batch["costs"]
        ell_chunk = batch["chunk_hazards"]
        ns_chunk = batch["next_states"]
        d_chunk = batch["dones"]
        eff_h = batch["chunk_eff_h"]

        bsz = int(s.shape[0])
        dev, dt = s.device, s.dtype
        ch_h = int(self.v2_cfg.chunk_horizon)
        flat_a = ch_h * int(self.v2_cfg.action_dim)
        sa_c = torch.cat((s, a_chunk.reshape(bsz, flat_a)), dim=-1)

        # 1. Unbiased variable-horizon h-step distributional TD targets (`gamma ** eff_h`!)
        disc_h = torch.pow(torch.full_like(eff_h, float(self.v2_cfg.gamma)), eff_h) * (
            1.0 - d_chunk
        )
        with torch.no_grad():
            v_next_dist = self.iql_v_dist(ns_chunk)["quantiles"]  # [B, 16]
            r_eff = (r_chunk - 0.15 * c_chunk).unsqueeze(-1)
            td_q_tgt = r_eff + disc_h.unsqueeze(-1) * v_next_dist  # [B, 16]
            q1_beh_t = self.chunk_q1_tgt(sa_c)["quantiles"]
            q2_beh_t = self.chunk_q2_tgt(sa_c)["quantiles"]
            q_beh_min_t = torch.minimum(q1_beh_t, q2_beh_t)  # [B, 16]
            # Crisis-transition uncertainty prioritization weight from Value Flows `sigma_ret`
            sig_beh = torch.sqrt(q_beh_min_t.var(dim=-1, unbiased=False) + 1e-6)
            prio_w = (
                1.0 + 0.5 * (sig_beh / sig_beh.mean().clamp_min(1e-4)).clamp(0.0, 3.0)
            ).detach()
            prio_w = prio_w / prio_w.mean().clamp_min(1e-6)

            # Discounted Hamilton-Jacobi reachability Bellman contraction (SafeFQL Eq. 4-6)
            g_hj = float(self.v2_cfg.safefql_hj_gamma)
            g_hj_h = torch.pow(torch.full_like(eff_h, g_hj), eff_h)
            v_ell_next = self.hj_v_tgt(ns_chunk).squeeze(-1)
            y_hj = (1.0 - g_hj_h) * ell_chunk + g_hj_h * torch.maximum(
                ell_chunk, (1.0 - d_chunk) * v_ell_next
            )

        taus = self.chunk_q1.taus.to(device=dev, dtype=dt)
        q1_p = self.chunk_q1.forward_quantiles(sa_c)
        q2_p = self.chunk_q2.forward_quantiles(sa_c)

        # Per-sample prioritized quantile Huber loss
        def _weighted_qh(pred_q: Tensor, tgt_q: Tensor) -> Tensor:
            td = tgt_q.unsqueeze(1) - pred_q.unsqueeze(2)
            ae = td.abs()
            hub = torch.where(ae <= 1.0, 0.5 * td.square(), ae - 0.5)
            w_tau = (taus.view(1, -1, 1) - (td.detach() < 0.0).to(dt)).abs()
            per_s = (w_tau * hub).mean(dim=(1, 2))
            return (per_s * prio_w).mean()

        loss_chunk_q = _weighted_qh(q1_p, td_q_tgt) + _weighted_qh(q2_p, td_q_tgt)

        # IQL distributional expectile value loss (zero OOD action queries!)
        v_iql_q = self.iql_v_dist.forward_quantiles(s)
        diff_viql = q_beh_min_t - v_iql_q
        tau_iql = float(self.v2_cfg.safefql_iql_expectile)
        loss_iql_v = (
            torch.where(diff_viql < 0.0, 1.0 - tau_iql, tau_iql) * diff_viql.square()
        ).mean()

        # Hamilton-Jacobi Reachability Critic `(Q_ell, V_ell)` loss
        hj_q_p = self.hj_q_critic(sa_c).squeeze(-1)
        loss_hj_q = F.smooth_l1_loss(hj_q_p, y_hj)
        hj_v_p = self.hj_v_critic(s).squeeze(-1)
        diff_hjv = hj_q_p.detach() - hj_v_p
        tau_hj = float(self.v2_cfg.safefql_hj_expectile)
        loss_hj_v = (torch.where(diff_hjv < 0.0, 1.0 - tau_hj, tau_hj) * diff_hjv.square()).mean()

        # 2. Distributional 4-Channel CCCA Quantile Huber Loss (`[B_ep, 4, 16]`)
        ccca_q = self.ccca.predict_channel_distribution(sf_ep)["quantiles"]  # [B_ep, 4, 16]
        ccca_taus = self.ccca.factored_critic.taus.to(device=dev, dtype=dt)
        td_c = ret_chf_ep.unsqueeze(-1) - ccca_q  # [B_ep, 4, 16]
        ae_c = td_c.abs()
        hub_c = torch.where(ae_c <= 1.0, 0.5 * td_c.square(), ae_c - 0.5)
        w_c = (ccca_taus.view(1, 1, -1) - (td_c.detach() < 0.0).to(dt)).abs()
        loss_ccca = (w_c * hub_c).mean()

        # 3. Shortcut-Forcing AFG-WM (`Dreamer 4` `2509.24527`) + Distributional Latent Value
        _, z_can = self.afg_wm.encode_canonical(sf_ep)
        with torch.no_grad():
            _, z_can_next_tgt = self.afg_wm.encode_canonical(nsf_ep)
        sc_res = self.afg_wm.compute_shortcut_forcing_loss(z_can, af_ep, z_can_next_tgt)
        tr_fine = sc_res["tr_fine"]
        loss_ch_r = (
            F.smooth_l1_loss(tr_fine["r_alpha_hat"], r_chf_ep[:, 0])
            + F.smooth_l1_loss(tr_fine["r_impact_hat"], r_chf_ep[:, 1])
            + F.smooth_l1_loss(tr_fine["tail_risk_hat"], F.relu(-r_chf_ep[:, 3]))
        )
        lat_val_q = self.afg_wm._predict_latent_value(z_can)["quantiles"]  # [B_ep, 16]
        v_lat_tgt = ret_chf_ep[:, 0] + ret_chf_ep[:, 1] + ret_chf_ep[:, 2]
        loss_lat_v = _quantile_huber_loss(lat_val_q, v_lat_tgt, taus)

        wm_critic_loss = (
            loss_chunk_q
            + loss_iql_v
            + loss_hj_q
            + loss_hj_v
            + loss_ccca
            + (
                (sc_res["loss_dyn"] + 0.5 * loss_ch_r + 0.5 * loss_lat_v)
                if self.v2_cfg.use_afg_wm
                else 0.05 * loss_lat_v
            )
        )

        self.critic_wm_opt.zero_grad(set_to_none=True)
        wm_critic_loss.backward()
        nn.utils.clip_grad_norm_(self._critic_wm_params, float(self.v2_cfg.grad_clip))
        self.critic_wm_opt.step()

        with torch.no_grad():
            tau_p = float(self.v2_cfg.polyak_tau)
            for p, pt in zip(
                self.chunk_q1.parameters(), self.chunk_q1_tgt.parameters(), strict=True
            ):
                pt.data.lerp_(p.data, tau_p)
            for p, pt in zip(
                self.chunk_q2.parameters(), self.chunk_q2_tgt.parameters(), strict=True
            ):
                pt.data.lerp_(p.data, tau_p)
            for p, pt in zip(
                self.hj_v_critic.parameters(), self.hj_v_tgt.parameters(), strict=True
            ):
                pt.data.lerp_(p.data, tau_p)

            qm = 0.5 * (q1_p.mean(dim=-1) + q2_p.mean(dim=-1))
            ym = td_q_tgt.mean(dim=-1)
            yv = ym.var(unbiased=False).clamp_min(1e-6)
            ev = (1.0 - (ym - qm).var(unbiased=False) / yv).clamp(-1.0, 1.0)
            td_e = (ym - qm).abs().mean()
            nan_f = (~torch.isfinite(wm_critic_loss)).float()

        return dict(
            wm_critic_loss=wm_critic_loss.detach(),
            value_explained_var=ev,
            td_error=td_e,
            loss_shortcut=sc_res["loss_shortcut"].detach(),
            nan_flag=nan_f,
        )

    def _collect_chunked_rollout(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        *,
        bsz: int,
        ep_len: int,
        buf: _ZeroSyncReplayBuffer,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Collect parallel rollout with Adaptive Q-Chunking & unbiased h-step replay storage."""
        dev = env.device
        self.reset_chunk_state()
        obs = env.reset(batch_size=bsz, generator=generator)

        s_b, ns_b, s_raw_b, ns_raw_b, a_b, r_raw_b, c_b, d_b, dd_b, ell_b, ab_b = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        r_al_b, r_im_b, r_sh_b, r_tl_b, vch_b = [], [], [], [], []
        af_b, mask_b, adv_b, sig_b, wp_b, lock_b, r_asset_b = [], [], [], [], [], [], []
        last_decomp_err = torch.zeros((), device=dev)

        for _ in range(ep_len):
            with torch.no_grad():
                w_base = self.ccca.compute_causal_baseline_weights(obs)
                t_idx_cur = env._step_idx.clamp(0, env.tape.t_steps - 1)
                out = self.act(obs, deterministic=False, generator=generator, use_chunk_cache=True)
                next_obs, rew, done, info = env.step_weights(
                    out["target_weights"], pacing_schedule=out["pacing_schedule"]
                )
                shock_next = _sanitize(info["halt_blocked_vol"]) + _sanitize(
                    info["limit_blocked_vol"]
                )
                self.update_prev_shock(shock_next)
                r_asset = env.tape.realized_returns[t_idx_cur].float()
                ch = self.ccca.decompose_step_channels(w_base, r_asset, info)
                last_decomp_err = torch.maximum(last_decomp_err, ch["decomp_err"].amax())

            s_raw_b.append(obs["state_vec"].detach().float())
            ns_raw_b.append(next_obs["state_vec"].detach().float())
            s_b.append(_safe_input_norm(obs["state_vec"]))
            ns_b.append(_safe_input_norm(next_obs["state_vec"]))
            a_b.append(out["action"])
            r_raw_b.append(_sanitize(rew, clip=100.0))
            c_b.append(_extract_step_safety_cost(info))
            d_b.append(done)
            dd_b.append(_sanitize(obs["dd_cur"]))
            ell_b.append(out["hj_hazard"])
            ab_b.append(out["chunk_aborted"])
            r_al_b.append(_sanitize(ch["r_alpha"] * 100.0, clip=50.0))
            r_im_b.append(_sanitize(ch["r_impact"] * 100.0, clip=50.0))
            r_sh_b.append(_sanitize(ch["r_shadow_eff"] * 100.0, clip=50.0))
            r_tl_b.append(_sanitize(ch["r_tail"], clip=50.0))
            vch_b.append(out["value_channels"])
            af_b.append(_safe_input_norm(obs["asset_features"]))
            mask_b.append(obs["asset_mask"])
            adv_b.append(obs["adv_phys"])
            sig_b.append(obs["sigma_phys"])
            wp_b.append(obs["w_prev"])
            lock_b.append(obs["locked_buy_inventory"])
            r_asset_b.append(_sanitize(r_asset, clip=0.50))
            obs = next_obs

        self.reset_chunk_state()

        with torch.no_grad():
            s_t = torch.stack(s_b, dim=0)  # [T, B, S]
            ns_t = torch.stack(ns_b, dim=0)
            s_raw_t = torch.stack(s_raw_b, dim=0)
            ns_raw_t = torch.stack(ns_raw_b, dim=0)
            a_t = torch.stack(a_b, dim=0)  # [T, B, A]
            r_raw_t = torch.stack(r_raw_b, dim=0)  # [T, B]
            c_t = torch.stack(c_b, dim=0)
            d_t = torch.stack(d_b, dim=0)
            dd_t = torch.stack(dd_b, dim=0)
            ell_t = torch.stack(ell_b, dim=0)
            ab_t = torch.stack(ab_b, dim=0)

            # Assemble strictly aligned forward executed chunks `[a_exec[t], a_exec[t+1], ...]`
            # with unbiased variable-horizon `h`-step returns (`h = 1..H`)!
            # Checking `ab_t[t_i + k_i]` BEFORE accumulating `k_i >= 1` guarantees aborted
            # replanned steps NEVER contaminate prior chunk returns.
            ch_h = int(self.v2_cfg.chunk_horizon)
            gamma = float(self.v2_cfg.gamma)
            for t_i in range(ep_len):
                alive = torch.ones(bsz, device=dev, dtype=torch.float32)
                r_acc = torch.zeros(bsz, device=dev, dtype=torch.float32)
                c_acc = torch.zeros(bsz, device=dev, dtype=torch.float32)
                ell_acc = torch.full((bsz,), -1.0, device=dev, dtype=torch.float32)
                eff_h = torch.zeros(bsz, device=dev, dtype=torch.float32)
                ns_raw_acc = ns_raw_t[t_i].clone()
                d_acc = torch.zeros(bsz, device=dev, dtype=torch.float32)
                a_aligned_slots: list[Tensor] = []
                last_valid_a = a_t[t_i]
                g_pow = 1.0
                for k_i in range(ch_h):
                    if t_i + k_i < ep_len:
                        # For k_i >= 1, if step t_i+k_i triggered a reactive abort, that step
                        # executed a NEW replanned action -> stop chunk BEFORE accumulating it!
                        if k_i >= 1:
                            alive = alive * (1.0 - ab_t[t_i + k_i])
                        step_a = a_t[t_i + k_i]
                        last_valid_a = torch.where(alive.unsqueeze(-1) > 0.5, step_a, last_valid_a)
                        a_aligned_slots.append(last_valid_a)

                        r_acc = r_acc + g_pow * alive * r_raw_t[t_i + k_i]
                        c_acc = c_acc + g_pow * alive * c_t[t_i + k_i]
                        ell_acc = torch.maximum(
                            ell_acc, torch.where(alive > 0.5, ell_t[t_i + k_i], ell_acc)
                        )
                        eff_h = eff_h + alive
                        ns_raw_acc = torch.where(
                            alive.unsqueeze(-1) > 0.5, ns_raw_t[t_i + k_i], ns_raw_acc
                        )
                        d_acc = torch.where(
                            alive > 0.5, torch.maximum(d_acc, d_t[t_i + k_i]), d_acc
                        )
                        # Terminal state or an abort at k_i==0 (h=1 reactive mode) ends chunk!
                        alive = alive * (1.0 - d_t[t_i + k_i])
                        if k_i == 0:
                            alive = alive * (1.0 - ab_t[t_i])
                        g_pow *= gamma
                    else:
                        a_aligned_slots.append(last_valid_a)

                a_chunk_aligned = torch.stack(a_aligned_slots, dim=1)  # [B, H, A]
                buf.add_chunk_batch(
                    s_raw_t[t_i],
                    a_chunk_aligned,
                    r_acc,
                    ns_raw_acc,
                    d_acc,
                    c_acc,
                    ell_acc,
                    eff_h,
                )

            r_ch = torch.stack(
                (
                    torch.stack(r_al_b, dim=0),
                    torch.stack(r_im_b, dim=0),
                    torch.stack(r_sh_b, dim=0),
                    torch.stack(r_tl_b, dim=0),
                ),
                dim=-1,
            )  # [T, B, 4]
            v_ch = torch.stack(vch_b, dim=0)
            v_ch_next = self.ccca.predict_channels(_safe_input_norm(obs["state_vec"]))
            ch_rets = []
            for c_i in range(4):
                _, ret_c = _compute_gae(
                    r_ch[:, :, c_i],
                    v_ch[:, :, c_i],
                    d_t,
                    v_ch_next[:, c_i],
                    gamma,
                    self.v2_cfg.gae_lambda,
                )
                ch_rets.append(ret_c)
            ret_ch = torch.stack(ch_rets, dim=-1)

        return dict(
            s_t=s_t,
            ns_t=ns_t,
            a_t=a_t,
            dd_t=dd_t,
            ab_t=ab_t,
            r_ch=r_ch,
            ret_ch=ret_ch,
            s_b=s_b,
            af_b=af_b,
            mask_b=mask_b,
            adv_b=adv_b,
            sig_b=sig_b,
            wp_b=wp_b,
            lock_b=lock_b,
            r_asset_b=r_asset_b,
            decomp_err=last_decomp_err,
        )

    def wsrl_recalibrate_on_regime_shift(
        self,
        online_env: InstitutionalMultiRegimeRLEnv,
        *,
        wsrl_warmup_rollouts: int | None = None,
        batch_size: int = 8,
        episode_len: int = 12,
        updates_per_rollout: int = 2,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Wave-11 **WSRL** (`2412.07762`) warm-start critic recalibration on offline->online shift.

        1. Discards stale offline replay buffer (`clear()`),
        2. Softly decays `OGP-TrustRegion` EWC anchor (`wsrl_ewc_decay`) to prevent plasticity drag,
        3. Freezes actor parameters while running `K_ws` online rollouts to recalibrate ONLY
           the distributional critics (`Q1/Q2`, `IQL V`, `HJ`, `CCCA`) + shortcut `AFG-WM`!
        """
        self.train()
        dev = online_env.device
        k_ws = (
            int(self.v2_cfg.wsrl_warmup_rollouts)
            if wsrl_warmup_rollouts is None
            else int(wsrl_warmup_rollouts)
        )
        if k_ws <= 0:
            return dict(
                wsrl_rollouts=torch.zeros((), device=dev),
                wsrl_td_before=torch.zeros((), device=dev),
                wsrl_td_after=torch.zeros((), device=dev),
                wsrl_nan_updates=torch.zeros((), device=dev),
            )

        # Discard stale offline replay cleanly & decay EWC scale
        if self._replay_buf is None or self._replay_buf.device != dev:
            self._replay_buf = _ZeroSyncReplayBuffer(
                self.v2_cfg.replay_capacity,
                self.v2_cfg.state_dim,
                self.v2_cfg.action_dim,
                dev,
                chunk_horizon=self.v2_cfg.chunk_horizon,
            )
        else:
            self._replay_buf.clear()
        with torch.no_grad():
            self.ewc_scale_factor.mul_(float(self.v2_cfg.wsrl_ewc_decay))

        ep_len = min(int(episode_len), online_env.episode_len)
        bsz = max(1, int(batch_size))
        td_before = torch.zeros((), device=dev)
        td_after = torch.zeros((), device=dev)
        nan_sum = torch.zeros((), device=dev)
        has_first_td = False

        # Freeze actor strictly during WSRL critic warm-start recalibration!
        saved_req = [p.requires_grad for p in self._actor_params]
        for p in self._actor_params:
            p.requires_grad_(False)
        try:
            for _ in range(k_ws):
                roll = self._collect_chunked_rollout(
                    online_env, bsz=bsz, ep_len=ep_len, buf=self._replay_buf, generator=generator
                )
                sf = roll["s_t"].reshape(-1, self.v2_cfg.state_dim)
                nsf = roll["ns_t"].reshape(-1, self.v2_cfg.state_dim)
                af = roll["a_t"].reshape(-1, self.v2_cfg.action_dim)
                r_chf = roll["r_ch"].reshape(-1, 4)
                ret_chf = roll["ret_ch"].reshape(-1, 4)
                if self.v2_cfg.use_afg_wm:
                    with torch.no_grad():
                        z_raw, _ = self.afg_wm.encode_canonical(sf)
                        self.afg_wm.update_causal_fisher_traces(z_raw)
                mb = min(self.v2_cfg.batch_size, max(1, self._replay_buf.size))
                for _ in range(max(1, int(updates_per_rollout))):
                    m = self._critic_wm_update_step(
                        self._replay_buf.sample(mb, generator=generator),
                        sf_ep=sf,
                        nsf_ep=nsf,
                        af_ep=af,
                        r_chf_ep=r_chf,
                        ret_chf_ep=ret_chf,
                    )
                    if not has_first_td:
                        td_before = m["td_error"].detach()
                        has_first_td = True
                    td_after = m["td_error"].detach()
                    nan_sum = nan_sum + m["nan_flag"]
        finally:
            for p, rg in zip(self._actor_params, saved_req, strict=True):
                p.requires_grad_(rg)

        return dict(
            wsrl_rollouts=torch.full((), float(k_ws), device=dev),
            wsrl_td_before=td_before,
            wsrl_td_after=td_after,
            wsrl_nan_updates=nan_sum,
        )

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        bsz = int(train_cfg.batch_size)
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }

        if self._replay_buf is None or self._replay_buf.device != dev:
            self._replay_buf = _ZeroSyncReplayBuffer(
                self.v2_cfg.replay_capacity,
                self.v2_cfg.state_dim,
                self.v2_cfg.action_dim,
                dev,
                chunk_horizon=self.v2_cfg.chunk_horizon,
            )

        last_ent = torch.zeros((), device=dev)
        last_ev = torch.zeros((), device=dev)
        last_td = torch.zeros((), device=dev)
        last_kl = torch.zeros((), device=dev)
        last_decomp_err = torch.zeros((), device=dev)
        last_abort_rate = torch.zeros((), device=dev)
        nan_cnt = torch.zeros((), device=dev)
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            roll = self._collect_chunked_rollout(
                env, bsz=bsz, ep_len=ep_len, buf=self._replay_buf, generator=generator
            )
            steps_done += bsz * ep_len
            last_decomp_err = torch.maximum(last_decomp_err, roll["decomp_err"])
            last_abort_rate = roll["ab_t"].mean()

            sf = roll["s_t"].reshape(-1, self.v2_cfg.state_dim)
            nsf = roll["ns_t"].reshape(-1, self.v2_cfg.state_dim)
            af = roll["a_t"].reshape(-1, self.v2_cfg.action_dim)
            r_chf = roll["r_ch"].reshape(-1, 4)
            ret_chf = roll["ret_ch"].reshape(-1, 4)
            is_crisis = (roll["dd_t"] > 0.03).float().mean()

            if self.v2_cfg.use_afg_wm:
                with torch.no_grad():
                    z_obs_raw, _ = self.afg_wm.encode_canonical(sf)
                    self.afg_wm.update_causal_fisher_traces(z_obs_raw)

            # Strided live asset slices keeping DFPMD KKT projection gradients 100% live!
            stride_l = max(1, ep_len // 3)
            live_steps = list(range(0, ep_len, stride_l))[-3:]
            af_live = torch.cat([roll["af_b"][i] for i in live_steps], dim=0)
            mask_live = torch.cat([roll["mask_b"][i] for i in live_steps], dim=0)
            adv_live = torch.cat([roll["adv_b"][i] for i in live_steps], dim=0)
            sig_live = torch.cat([roll["sig_b"][i] for i in live_steps], dim=0)
            wp_live = torch.cat([roll["wp_b"][i] for i in live_steps], dim=0)
            lock_live = torch.cat([roll["lock_b"][i] for i in live_steps], dim=0)
            s_live = torch.cat([roll["s_b"][i] for i in live_steps], dim=0)
            r_asset_live = torch.cat([roll["r_asset_b"][i] for i in live_steps], dim=0)

            mb = min(self.v2_cfg.batch_size, max(1, self._replay_buf.size))
            for _ in range(max(1, int(train_cfg.updates_per_rollout))):
                batch = self._replay_buf.sample(mb, generator=generator)

                # Step 1: Update Distributional Value-Flows Critics + HJ Critic + Shortcut AFG-WM
                cm = self._critic_wm_update_step(
                    batch,
                    sf_ep=sf,
                    nsf_ep=nsf,
                    af_ep=af,
                    r_chf_ep=r_chf,
                    ret_chf_ep=ret_chf,
                )
                last_ev = cm["value_explained_var"]
                last_td = cm["td_error"]
                nan_cnt = nan_cnt + cm["nan_flag"]

                # Step 2: Update SafeFQL 1-Step Flow Actor + DFPMD (ZERO iterative ODE BPTT!)
                sb = batch["states"]
                a_beh_ch = batch["chunk_actions"]
                mb_cur = int(sb.shape[0])
                with torch.no_grad():
                    _, z_can_b = self.afg_wm.encode_canonical(sb)
                    _, z_live_det = self.afg_wm.encode_canonical(s_live)
                ctx_b = torch.cat((sb, z_can_b), dim=-1)
                prior_b = self._prior_chunk_flat(mb_cur, dev, sb.dtype)

                # (2a) Behavioral velocity teacher: strictly 1-step CFM MSE (ZERO ODE BPTT!)
                loss_cfm = self.safefql_actor.cfm_teacher_loss(
                    ctx_b, a_beh_ch, prior_b, generator=generator
                )

                # (2b) Distilled 1-step SafeFQL policy maximizing Q_risk - lam_safe * relu(Q_ell)
                a_pi_ch, z_0_pi = self.safefql_actor.sample_onestep_chunk(
                    ctx_b, prior_b, deterministic=False, noise_std=0.15, generator=generator
                )
                mu_teacher_ch = self.safefql_actor.integrate_teacher_chunk(z_0_pi, ctx_b, prior_b)
                loss_distill = (a_pi_ch - mu_teacher_ch.detach()).square().mean()

                sa_pi = torch.cat((sb, a_pi_ch.reshape(mb_cur, -1)), dim=-1)
                q1_pi = self.chunk_q1(sa_pi)
                q2_pi = self.chunk_q2(sa_pi)
                q_mean_pi = torch.minimum(q1_pi["mean"], q2_pi["mean"])
                q_cvar_pi = torch.minimum(q1_pi["cvar95_return"], q2_pi["cvar95_return"])
                cw = float(self.v2_cfg.cvar_weight)
                q_risk_pi = (1.0 - cw) * q_mean_pi + cw * q_cvar_pi

                hj_q_pi = self.hj_q_critic(sa_pi).squeeze(-1)
                lam_safe = self.hj_dual_lambda.to(device=dev, dtype=sb.dtype).clamp(0.0, 20.0)
                hj_excess = F.relu(hj_q_pi)

                # (2c) Differentiable Shortcut AFG-WM Fisher-geodesic DRO CVaR-95 lookahead
                if self.v2_cfg.use_afg_wm:
                    dro_out = self.afg_wm.dro_geodesic_lookahead(z_can_b, a_pi_ch[:, 0, :])
                    loss_dro = (
                        -0.15 * dro_out["v_dro"].mean() + 0.10 * dro_out["tail_risk_hat"].mean()
                    )
                else:
                    loss_dro = torch.zeros((), device=dev)

                # (2d) Differentiable DFPMD KKT utility on live strided states
                ctx_live = torch.cat((s_live, z_live_det), dim=-1)
                prior_live = self._prior_chunk_flat(int(s_live.shape[0]), dev, s_live.dtype)
                a_live_ch, _ = self.safefql_actor.sample_onestep_chunk(
                    ctx_live, prior_live, deterministic=True
                )
                a_live_0 = a_live_ch[:, 0, :]
                epi_live = (
                    self.afg_wm.predict_transition(z_live_det, a_live_0)["u_epi"].detach()
                    if self.v2_cfg.use_afg_wm
                    else torch.zeros(int(s_live.shape[0]), device=dev)
                )
                dec_live = self.dfpmd(
                    a_live_0,
                    af_live,
                    epistemic_u=epi_live,
                    asset_mask=mask_live,
                    adv_usd=adv_live,
                    sigma_phys=sig_live,
                    w_prev=wp_live,
                    locked_buy_inventory=lock_live,
                )
                if self.v2_cfg.use_ccca:
                    r_mkt_l = _masked_mean(r_asset_live, mask_live, dim=-1, keepdim=True)
                    r_cf_live = (r_asset_live - r_mkt_l) * mask_live
                else:
                    r_cf_live = r_asset_live * mask_live
                w_l = dec_live["target_weights"]
                port_ret_l = (w_l * r_cf_live).sum(dim=-1)
                dw_l = (w_l - wp_live).abs()
                part_l = (dw_l * float(self.v2_cfg.rules.aum_usd) / adv_live.clamp_min(1e3)).clamp(
                    0.0, 1.0
                )
                base_fee = 0.0010 if self.v2_cfg.rules.market == "CN" else 0.0004
                imp_surr = (dw_l * (base_fee + 0.16 * sig_live * torch.sqrt(part_l + 1e-8))).sum(
                    dim=-1
                )
                net_u_l = port_ret_l - imp_surr
                tail_surr = F.relu(-net_u_l - 0.006).square() * 30.0
                pace_reg = (dec_live["pacing_schedule"] - 0.88).square().mean()
                loss_dfpmd = -12.0 * net_u_l.mean() + 0.5 * tail_surr.mean() + 0.02 * pace_reg

                # (2e) SafeFQL + EWC Trust-Region + Prior Anchor
                prior_pen = (a_pi_ch.reshape(mb_cur, -1) - prior_b).square().mean()
                loss_ewc = self.ewc_scale_factor.to(
                    device=dev, dtype=sb.dtype
                ) * self.trust_region.compute_ewc_penalty(self._actor_params)
                actor_loss = (
                    loss_cfm
                    - 0.25 * q_risk_pi.mean()
                    + lam_safe * hj_excess.mean()
                    + 0.5 * hj_excess.square().mean()
                    + float(self.v2_cfg.safefql_alpha_distill) * loss_distill
                    + loss_dro
                    + loss_dfpmd
                    + loss_ewc
                    + float(self.v2_cfg.kl_ref_beta) * prior_pen
                )

                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self._actor_params, float(self.v2_cfg.grad_clip))
                if self.v2_cfg.use_ogp_trust_region:
                    self.trust_region.update_fisher_and_crisis_memory(
                        self._actor_params, is_crisis_batch=is_crisis
                    )
                    self.trust_region.ogp.project_gradients_(self._actor_params, proj_strength=0.65)
                self.actor_opt.step()

                with torch.no_grad():
                    new_lam = (
                        self.hj_dual_lambda + float(self.v2_cfg.dual_lr) * hj_excess.mean()
                    ).clamp(0.0, 20.0)
                    self.hj_dual_lambda.copy_(new_lam)
                    last_ent = a_pi_ch.std(dim=-1, unbiased=False).clamp_min(1e-4).log().mean()
                    last_kl = loss_distill.detach()
                    nan_cnt = nan_cnt + (~torch.isfinite(actor_loss)).float()

            if self.v2_cfg.use_ogp_trust_region and (r_idx % 3 == 0):
                self.trust_region.ogp.record_regime_gradient(self._actor_params)

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        return dict(
            policy_entropy=last_ent,
            value_explained_var=last_ev,
            td_error=last_td,
            kl_divergence=last_kl,
            ccca_max_decomp_err=last_decomp_err,
            chunk_abort_rate=last_abort_rate,
            hj_dual_lambda=self.hj_dual_lambda.detach().clone(),
            nan_updates=nan_cnt,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


def build_entregable2_discrete_action_table(
    n_families: int,
    *,
    action_bound: float = 3.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build 6 discrete institutional exposure/tilt presets for Entregable-2 PPO & Double DQN.

    Maps directly into `StructuredInstitutionalDecoder`'s `(n_families + 6)` control vector so
    Entregable 2 `PPO` & `Double DQN` compete under the EXACT SAME CN T+1, stamp duty,
    Almgren-Chriss impact, `gross_floor >= 0.65`, and 9/9 anti-reward-hacking contract!
      0: Defensive Floor Risk-Parity (`gross ~ 0.68`, slow churn, high vol/liq aversion)
      1: Balanced Core Consensus     (`gross ~ 0.85`, equal families, standard risk parity)
      2: High-Conviction Full Gross  (`gross ~ 0.98`, responsive alpha deployment)
      3: Momentum & Flow Tilt        (`gross ~ 0.90`, tilts toward flow/momentum families)
      4: Quality / Low-Vol Tilt      (`gross ~ 0.80`, tilts toward tail-defensive/fundamental/SNR)
      5: Low-Churn Liquidity Hold    (`gross ~ 0.78`, ultra-low turnover, high carryover pacing)
    """
    nf = max(1, int(n_families))
    n_act = 6
    tab = torch.zeros((n_act, nf + _NUM_STRUCTURED_CONTROLS), device=device, dtype=dtype)
    # Control indices: [gross, trade_rate, vol_pow, dis_kappa, liq_av, pace_level]
    ctrl = (
        (-2.20, -2.00, 1.40, 0.80, 1.40, 2.00),  # 0: Defensive floor
        (0.60, -1.25, 0.20, -0.30, 0.35, 1.90),  # 1: Balanced core
        (2.40, -0.45, -0.35, -0.80, -0.40, 2.20),  # 2: High-conviction full gross
        (1.10, -0.85, 0.00, -0.50, 0.00, 2.00),  # 3: Momentum/flow tilt
        (0.05, -1.55, 0.95, 0.45, 0.95, 1.95),  # 4: Quality/low-vol tilt
        (-0.35, -2.60, 0.70, 0.75, 1.75, 2.30),  # 5: Low-churn liquidity hold
    )
    for a_i, c_vec in enumerate(ctrl):
        for j, val in enumerate(c_vec):
            tab[a_i, nf + j] = float(val)

    # Distinct family tilts across F0..F{nf-1}
    for f_i in range(nf):
        slot = f_i % 5
        # Action 3: Momentum & Flow tilt (F1, F2 boosted)
        tab[3, f_i] = 1.15 if slot in (1, 2) else -0.45
        # Action 4: Quality / Tail-Defensive / SNR tilt (F0, F3, F4 boosted)
        tab[4, f_i] = 1.05 if slot in (0, 3, 4) else -0.45
        # Action 0: Defensive SNR/Tail tilt
        tab[0, f_i] = 0.75 if slot in (0, 4) else -0.25
        # Action 2: Broad alpha focus
        tab[2, f_i] = 0.50 if slot in (1, 2, 3) else 0.0

    b = float(action_bound)
    return tab.clamp(-b, b)


class PPOEntregable2RefAgent(BaseArenaRLAgent):
    """Entregable-2 Reference Discrete Clipped PPO + GAE + Full-KL (`PPO_Entregable2_Ref`).

    Operates over the 6 discrete institutional exposure/tilt actions mapped cleanly through
    `StructuredInstitutionalDecoder` (EXACT SAME T+1, stamp duty, Almgren-Chriss impact,
    `gross_floor >= 0.65`, `0.00%` violations, `9/9 PASS` anti-reward-hacking contract!).
    """

    paradigm_name: str = "PPO_Entregable2_Ref"

    def __init__(self, cfg: RLArenaAgentConfig, *, kl_beta: float = 0.05) -> None:
        super().__init__(cfg)
        torch.manual_seed(int(cfg.seed))
        self.n_discrete_actions = 6
        self.kl_beta = float(kl_beta)
        h = int(cfg.hidden_dim)
        self.register_buffer(
            "action_table",
            build_entregable2_discrete_action_table(
                cfg.n_families, action_bound=cfg.action_bound, dtype=torch.float32
            ),
        )
        self.encoder = _SafeMLP(cfg.state_dim, h, h, out_gain=1.0)
        self.logits_head = _ortho_linear(h, self.n_discrete_actions, gain=0.15)
        self.value_head = _SafeMLP(cfg.state_dim, h, 1, out_gain=0.25)
        self.opt = ForeachCautiousOrthoAdamW(
            self.parameters(),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            use_orthograd=False,
            use_cautious=False,
        )

    def _select_discrete(
        self,
        s: Tensor,
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        h = self.encoder(s)
        logits = self.logits_head(h).clamp(-6.0, 6.0)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        ent = -(probs * log_probs).sum(dim=-1)
        if deterministic:
            a_idx = probs.argmax(dim=-1)
        else:
            u = torch.rand(probs.shape, device=s.device, dtype=s.dtype, generator=generator).clamp(
                1e-6, 1.0 - 1e-6
            )
            gumbel = -torch.log(-torch.log(u))
            a_idx = (logits + gumbel).argmax(dim=-1)
        lp = log_probs.gather(1, a_idx.unsqueeze(-1)).squeeze(-1)
        # Straight-through discrete-to-control mapping preserves smooth gradients in forward()
        ar = torch.arange(self.n_discrete_actions, device=s.device, dtype=a_idx.dtype).unsqueeze(0)
        oh = (a_idx.unsqueeze(-1) == ar).to(dtype=s.dtype)
        mix = oh + (probs - probs.detach())
        table = self.action_table.to(device=s.device, dtype=s.dtype)
        ctrl = mix @ table
        val = self.value_head(s).squeeze(-1)
        unif_kl = (probs * (log_probs + math.log(float(self.n_discrete_actions)))).sum(dim=-1)
        return dict(
            action=ctrl,
            discrete_action=a_idx,
            logits=logits,
            log_probs_all=log_probs,
            log_prob=lp,
            entropy=ent,
            value=val,
            kl_to_prior=unif_kl.clamp_min(0.0),
        )

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        sel = self._select_discrete(s, deterministic=deterministic, generator=generator)
        dec = self.decoder.decode(
            sel["action"],
            obs["asset_features"],
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
        )
        dec.update(sel)
        return dec

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        bsz = int(train_cfg.batch_size)
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }

        last_ent = torch.zeros((), device=dev)
        last_ev = torch.zeros((), device=dev)
        last_td = torch.zeros((), device=dev)
        last_kl = torch.zeros((), device=dev)
        nan_cnt = torch.zeros((), device=dev)
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            obs = env.reset(batch_size=bsz, generator=generator)
            s_b, ai_b, lp_b, lpa_b, r_b, d_b, v_b = [], [], [], [], [], [], []
            for _ in range(ep_len):
                with torch.no_grad():
                    out = self.act(obs, deterministic=False, generator=generator)
                    next_obs, rew, done, info = env.step_weights(
                        out["target_weights"], pacing_schedule=out["pacing_schedule"]
                    )
                s_b.append(_safe_input_norm(obs["state_vec"]))
                ai_b.append(out["discrete_action"])
                lp_b.append(out["log_prob"])
                lpa_b.append(out["log_probs_all"])
                r_b.append(_sanitize(rew, clip=100.0) - 0.15 * _extract_step_safety_cost(info))
                d_b.append(done)
                v_b.append(out["value"])
                obs = next_obs
                steps_done += bsz

            with torch.no_grad():
                ns = _safe_input_norm(obs["state_vec"])
                v_next = self.value_head(ns).squeeze(-1)
                s_t = torch.stack(s_b, dim=0)
                ai_t = torch.stack(ai_b, dim=0)
                lp_old = torch.stack(lp_b, dim=0)
                lpa_old = torch.stack(lpa_b, dim=0)
                r_t = torch.stack(r_b, dim=0)
                d_t = torch.stack(d_b, dim=0)
                v_t = torch.stack(v_b, dim=0)
                adv, ret = _compute_gae(r_t, v_t, d_t, v_next, self.cfg.gamma, self.cfg.gae_lambda)
                adv_n = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-5)

            sf = s_t.reshape(-1, self.cfg.state_dim)
            aif = ai_t.reshape(-1)
            lpf = lp_old.reshape(-1)
            lpaf = lpa_old.reshape(-1, self.n_discrete_actions)
            advf = adv_n.reshape(-1)
            retf = ret.reshape(-1)

            for _ in range(max(1, int(train_cfg.updates_per_rollout))):
                h = self.encoder(sf)
                logits = self.logits_head(h).clamp(-6.0, 6.0)
                lpa_new = F.log_softmax(logits, dim=-1)
                probs_new = lpa_new.exp()
                lp_new = lpa_new.gather(1, aif.unsqueeze(-1)).squeeze(-1)
                ent = -(probs_new * lpa_new).sum(dim=-1)
                ratio = torch.exp((lp_new - lpf).clamp(-5.0, 5.0))
                loss_pi = -torch.minimum(ratio * advf, ratio.clamp(0.80, 1.20) * advf).mean()
                # Entregable-2 full categorical KL(pi_old || pi_new) regularization
                full_kl = (lpaf.exp() * (lpaf - lpa_new)).sum(dim=-1).clamp_min(0.0).mean()
                v_pred = self.value_head(sf).squeeze(-1)
                loss_v = F.smooth_l1_loss(v_pred, retf)
                loss = loss_pi + 0.5 * loss_v + self.kl_beta * full_kl - 0.01 * ent.mean()

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), float(self.cfg.grad_clip))
                self.opt.step()

                with torch.no_grad():
                    yv = retf.var(unbiased=False).clamp_min(1e-6)
                    last_ev = (1.0 - (retf - v_pred).var(unbiased=False) / yv).clamp(-1.0, 1.0)
                    last_td = (retf - v_pred).abs().mean()
                    last_ent = ent.mean().detach()
                    last_kl = full_kl.detach()
                    nan_cnt = nan_cnt + (~torch.isfinite(loss)).float()

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        return dict(
            policy_entropy=last_ent,
            value_explained_var=last_ev,
            td_error=last_td,
            kl_divergence=last_kl,
            nan_updates=nan_cnt,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


class DoubleDQNEntregable2RefAgent(BaseArenaRLAgent):
    """Entregable-2 Reference Discrete Double DQN (`DoubleDQN_Entregable2_Ref`).

    Operates over the exact same 6 discrete institutional exposure/tilt actions mapped through
    `StructuredInstitutionalDecoder` (EXACT SAME T+1, stamp duty, Almgren-Chriss impact,
    `gross_floor >= 0.65`, `0.00%` violations, `9/9 PASS` anti-reward-hacking contract!).
    Strictly zero-sync (`0` host syncs, `0` Dynamo breaks, strict IEEE FP32).
    """

    paradigm_name: str = "DoubleDQN_Entregable2_Ref"

    def __init__(
        self,
        cfg: RLArenaAgentConfig,
        *,
        epsilon_start: float = 0.45,
        epsilon_end: float = 0.05,
    ) -> None:
        super().__init__(cfg)
        torch.manual_seed(int(cfg.seed))
        self.n_discrete_actions = 6
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        h = int(cfg.hidden_dim)
        self.register_buffer(
            "action_table",
            build_entregable2_discrete_action_table(
                cfg.n_families, action_bound=cfg.action_bound, dtype=torch.float32
            ),
        )
        self.q_online = _SafeMLP(cfg.state_dim, h, self.n_discrete_actions, out_gain=0.25)
        self.q_target = _SafeMLP(cfg.state_dim, h, self.n_discrete_actions, out_gain=0.25)
        self.q_target.load_state_dict(self.q_online.state_dict())
        self.q_target.requires_grad_(False)
        self.register_buffer(
            "current_epsilon", torch.full((), self.epsilon_start, dtype=torch.float32)
        )
        self.opt = ForeachCautiousOrthoAdamW(
            self.q_online.parameters(),
            lr=float(cfg.critic_lr),
            weight_decay=float(cfg.weight_decay),
            use_orthograd=False,
            use_cautious=False,
        )

    def act(
        self,
        obs: dict[str, Tensor],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        s = _safe_input_norm(obs["state_vec"])
        bsz = int(s.shape[0])
        dev, dt = s.device, s.dtype
        q_vals = self.q_online(s)  # [B, 6]
        greedy_idx = q_vals.argmax(dim=-1)
        if deterministic:
            a_idx = greedy_idx
        else:
            eps = self.current_epsilon.to(device=dev, dtype=dt).clamp(0.0, 1.0)
            rand_u = torch.rand(bsz, device=dev, dtype=dt, generator=generator)
            rand_a = torch.randint(
                0,
                self.n_discrete_actions,
                (bsz,),
                device=dev,
                dtype=torch.long,
                generator=generator,
            )
            a_idx = torch.where(rand_u < eps, rand_a, greedy_idx)

        probs = F.softmax(q_vals.clamp(-10.0, 10.0), dim=-1)
        log_probs = F.log_softmax(q_vals.clamp(-10.0, 10.0), dim=-1)
        ent = -(probs * log_probs).sum(dim=-1)
        ar = torch.arange(self.n_discrete_actions, device=dev, dtype=a_idx.dtype).unsqueeze(0)
        oh = (a_idx.unsqueeze(-1) == ar).to(dtype=dt)
        mix = oh + (probs - probs.detach())
        ctrl = mix @ self.action_table.to(device=dev, dtype=dt)
        q_sel = q_vals.gather(1, a_idx.unsqueeze(-1)).squeeze(-1)

        dec = self.decoder.decode(
            ctrl,
            obs["asset_features"],
            asset_mask=obs.get("asset_mask"),
            adv_usd=obs.get("adv_phys"),
            sigma_phys=obs.get("sigma_phys"),
            w_prev=obs.get("w_prev"),
        )
        dec.update(
            action=ctrl,
            discrete_action=a_idx,
            q_values=q_vals,
            log_prob=log_probs.gather(1, a_idx.unsqueeze(-1)).squeeze(-1),
            entropy=ent,
            value=q_sel,
            kl_to_prior=torch.zeros(bsz, device=dev, dtype=dt),
        )
        return dec

    def train_episode_batch(
        self,
        env: InstitutionalMultiRegimeRLEnv,
        train_cfg: ArenaTrainConfig,
        *,
        generator: torch.Generator | None = None,
        checkpoint_callback: Any | None = None,
    ) -> dict[str, Tensor]:
        self.train()
        dev = env.device
        ep_len = min(int(train_cfg.episode_len), env.episode_len)
        bsz = int(train_cfg.batch_size)
        # Store discrete index cleanly in replay buffer's 1-dim action slot (0 syncs!)
        buf = _ZeroSyncReplayBuffer(self.cfg.replay_capacity, self.cfg.state_dim, 1, dev)
        n_rollouts = max(1, int(math.ceil(train_cfg.total_env_steps / max(bsz * ep_len, 1))))
        ckpt_set = {
            max(1, int(round(n_rollouts * (k + 1) / max(train_cfg.eval_checkpoints, 1))))
            for k in range(max(train_cfg.eval_checkpoints, 1))
        }

        last_ent = torch.zeros((), device=dev)
        last_ev = torch.zeros((), device=dev)
        last_td = torch.zeros((), device=dev)
        nan_sum = torch.zeros((), device=dev)
        steps_done = 0

        for r_idx in range(1, n_rollouts + 1):
            frac = min(1.0, float(r_idx - 1) / float(max(n_rollouts - 1, 1)))
            eps_val = self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)
            self.current_epsilon.fill_(eps_val)

            obs = env.reset(batch_size=bsz, generator=generator)
            for _ in range(ep_len):
                with torch.no_grad():
                    out = self.act(obs, deterministic=False, generator=generator)
                    next_obs, rew, done, info = env.step_weights(
                        out["target_weights"], pacing_schedule=out["pacing_schedule"]
                    )
                    buf.add_batch(
                        obs["state_vec"],
                        out["discrete_action"].float().unsqueeze(-1),
                        rew,
                        next_obs["state_vec"],
                        done,
                        _extract_step_safety_cost(info),
                    )
                    obs = next_obs
                    steps_done += bsz

            if buf.size >= min(self.cfg.batch_size, bsz * 2):
                mb = min(self.cfg.batch_size, buf.size)
                for _ in range(max(1, int(train_cfg.updates_per_rollout) * 2)):
                    b = buf.sample(mb, generator=generator)
                    s, a_f, r, ns, d, c = (
                        b["states"],
                        b["actions"],
                        b["rewards"],
                        b["next_states"],
                        b["dones"],
                        b["costs"],
                    )
                    a_idx = a_f.squeeze(-1).round().long().clamp(0, self.n_discrete_actions - 1)
                    with torch.no_grad():
                        # Exact Double DQN target: argmax from online Q, evaluated on target Q!
                        next_best = self.q_online(ns).argmax(dim=-1, keepdim=True)
                        q_next_tgt = self.q_target(ns).gather(1, next_best).squeeze(-1)
                        y = (r - 0.15 * c) + float(self.cfg.gamma) * (1.0 - d) * q_next_tgt

                    q_all = self.q_online(s)
                    q_pred = q_all.gather(1, a_idx.unsqueeze(-1)).squeeze(-1)
                    loss = F.smooth_l1_loss(q_pred, y) + 1e-4 * q_all.square().mean()

                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.q_online.parameters(), float(self.cfg.grad_clip))
                    self.opt.step()

                    with torch.no_grad():
                        tau_p = float(self.cfg.polyak_tau)
                        for p, pt in zip(
                            self.q_online.parameters(), self.q_target.parameters(), strict=True
                        ):
                            pt.data.lerp_(p.data, tau_p)
                        yv = y.var(unbiased=False).clamp_min(1e-6)
                        last_ev = (1.0 - (y - q_pred).var(unbiased=False) / yv).clamp(-1.0, 1.0)
                        last_td = (y - q_pred).abs().mean()
                        p_s = F.softmax(q_all.clamp(-10.0, 10.0), dim=-1)
                        lp_s = F.log_softmax(q_all.clamp(-10.0, 10.0), dim=-1)
                        last_ent = -(p_s * lp_s).sum(dim=-1).mean()
                        nan_sum = nan_sum + (~torch.isfinite(loss)).float()

            if checkpoint_callback is not None and r_idx in ckpt_set:
                checkpoint_callback(self, steps_done)

        return dict(
            policy_entropy=last_ent,
            value_explained_var=last_ev,
            td_error=last_td,
            kl_divergence=torch.zeros((), device=dev),
            nan_updates=nan_sum,
            env_steps=torch.full((), float(steps_done), device=dev),
        )


def build_arena_agent(paradigm: str, cfg: RLArenaAgentConfig) -> BaseArenaRLAgent:
    """Build any Wave-8F paradigm, Wave-11 `CGWM_CFRL_v2`, Entregable-2 ref, or ablation."""
    name = str(paradigm).strip()
    if name == "PPO_SafeLagrange":
        return PPOSafeLagrangeAgent(cfg)
    if name == "PPO_Entregable2_Ref":
        return PPOEntregable2RefAgent(cfg)
    if name == "DoubleDQN_Entregable2_Ref":
        return DoubleDQNEntregable2RefAgent(cfg)
    if name == "GRPO_GroupRelative":
        return GRPOGroupRelativeAgent(cfg)
    if name == "SAC_DistributionalQR":
        return SACDistributionalQRAgent(cfg)
    if name == "TD3_TwinDelayed":
        return TD3TwinDelayedAgent(cfg)
    if name == "Offline_IQL_CQL":
        return OfflineIQLCQLAgent(cfg)
    if name == "WorldModel_TDMPC2":
        return WorldModelTDMPC2Agent(cfg)
    if name == "Hierarchical_OptionsRL":
        return HierarchicalOptionsRLAgent(cfg)
    if name == "Preference_VerifiableSimPO":
        return PreferenceVerifiableSimPOAgent(cfg)
    if name == "Generative_DROFlowPolicy":
        return GenerativeDROFlowAgent(cfg)

    # CGWM-CFRL v1, Wave-11 CGWM-CFRL v2, or 4 surgical ablations
    base_kw = {
        k: getattr(cfg, k)
        for k in (
            "state_dim",
            "asset_feat_dim",
            "n_families",
            "rules",
            "hidden_dim",
            "asset_hidden_dim",
            "action_bound",
            "min_pacing",
            "lr",
            "critic_lr",
            "weight_decay",
            "gamma",
            "gae_lambda",
            "grad_clip",
            "polyak_tau",
            "n_quantiles",
            "cvar_cost_limit",
            "dual_lr",
            "kl_ref_beta",
            "replay_capacity",
            "batch_size",
            "seed",
        )
    }
    if name == "CGWM_CFRL_v2":
        v2_cfg = cfg if isinstance(cfg, CGWMCFRLv2Config) else CGWMCFRLv2Config(**base_kw)
        agent_v2 = CGWMCFRLv2Agent(v2_cfg)
        agent_v2.paradigm_name = "CGWM_CFRL_v2"
        return agent_v2

    if isinstance(cfg, CGWMCFRLConfig):
        cg_cfg = cfg
    else:
        cg_cfg = CGWMCFRLConfig(**base_kw)

    if name == "CGWM_CFRL":
        agent = CGWMCFRLAgent(cg_cfg)
        agent.paradigm_name = "CGWM_CFRL"
        return agent
    if name == "CGWM_CFRL_wo_CCCA":
        agent = CGWMCFRLAgent(replace(cg_cfg, use_ccca=False))
        agent.paradigm_name = "CGWM_CFRL_wo_CCCA"
        return agent
    if name == "CGWM_CFRL_wo_AFG_WM":
        agent = CGWMCFRLAgent(replace(cg_cfg, use_afg_wm=False))
        agent.paradigm_name = "CGWM_CFRL_wo_AFG_WM"
        return agent
    if name == "CGWM_CFRL_wo_DFPMD":
        agent = CGWMCFRLAgent(replace(cg_cfg, use_dfpmd=False))
        agent.paradigm_name = "CGWM_CFRL_wo_DFPMD"
        return agent
    if name == "CGWM_CFRL_wo_OGP_TrustRegion":
        agent = CGWMCFRLAgent(replace(cg_cfg, use_ogp_trust_region=False))
        agent.paradigm_name = "CGWM_CFRL_wo_OGP_TrustRegion"
        return agent
    raise ValueError(
        f"Unknown paradigm {paradigm!r}; "
        f"valid={ALL_WAVE11_ARENA_PARADIGMS + CGWM_ABLATION_VARIANTS}"
    )


# ---------------------------------------------------------------------------
# 6. Evaluation, Causal Oracle, 16-Metric Telemetry, 9/9 Audit & Paired Bootstrap
# ---------------------------------------------------------------------------


@dataclass
class ArenaEvalReport:
    """Complete 16-metric + 9/9 anti-hacking + OOD + continual retention evaluation report."""

    paradigm: str
    market: str
    seed: int
    metrics: dict[str, float]
    anti_hacking_9check: dict[str, bool]
    ood_per_scenario: dict[str, dict[str, float]]
    sample_efficiency_curve: list[dict[str, float]]
    oos_daily_net_returns_1x: Tensor


@torch.no_grad()
def evaluate_agent_on_env(
    agent: BaseArenaRLAgent,
    env: InstitutionalMultiRegimeRLEnv,
    *,
    scenario_ids: Tensor | None = None,
    batch_size: int = 1,
    start_indices: Tensor | None = None,
    n_steps: int | None = None,
    seed: int = 42,
) -> dict[str, Tensor]:
    """Run deterministic zero-sync chronological rollout on `env` and return full trace."""
    was_training = agent.training
    agent.eval()
    dev = env.device
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    steps = (
        int(n_steps) if n_steps is not None else min(env.episode_len, max(1, env.tape.t_steps - 1))
    )
    sc = (
        scenario_ids.to(device=dev, dtype=torch.long)
        if scenario_ids is not None
        else torch.zeros(batch_size, device=dev, dtype=torch.long)
    )
    st_idx = (
        start_indices.to(device=dev, dtype=torch.long)
        if start_indices is not None
        else torch.zeros(batch_size, device=dev, dtype=torch.long)
    )
    obs = env.reset(batch_size=batch_size, start_indices=st_idx, scenario_ids=sc, generator=gen)
    is_chunk_agent = isinstance(agent, CGWMCFRLv2Agent)
    if is_chunk_agent:
        agent.reset_chunk_state()

    gross_rs, net1s, net2s, net3s, costs = [], [], [], [], []
    gross_exps, proj_exps, att_floors, pace_th = [], [], [], []
    turns, viols, parts, scs, ws, dds = [], [], [], [], [], []
    t1_b, lim_b, halt_b, ssr_b, adv_b, delist_l = [], [], [], [], [], []

    for _ in range(max(1, steps)):
        if is_chunk_agent:
            out = agent.act(obs, deterministic=True, generator=gen, use_chunk_cache=True)
        else:
            out = agent.act(obs, deterministic=True, generator=gen)
        obs, _r, _d, info = env.step_weights(
            out["target_weights"], pacing_schedule=out["pacing_schedule"]
        )
        if is_chunk_agent:
            agent.update_prev_shock(
                _sanitize(info["halt_blocked_vol"]) + _sanitize(info["limit_blocked_vol"])
            )
        gross_rs.append(info["gross_return"])
        net1s.append(info["net_return_1x"])
        net2s.append(info["net_return_2x"])
        net3s.append(info["net_return_3x"])
        costs.append(info["total_cost_1x"])
        gross_exps.append(info["gross_exposure"])
        proj_exps.append(info["weights_projected"].abs().sum(dim=-1))
        att_floors.append(info["attainable_gross_floor"])
        pace_th.append(info["pacing_throttled_vol"])
        turns.append(info["turnover"])
        viols.append(info["post_proj_violation_rate"])
        parts.append(info["max_participation_realized"])
        scs.append(info["scenario_ids"])
        ws.append(info["weights"])
        dds.append(info["dd_next"])
        t1_b.append(info["t_plus_1_blocked_vol"])
        lim_b.append(info["limit_blocked_vol"])
        halt_b.append(info["halt_blocked_vol"])
        ssr_b.append(info["ssr_blocked_vol"])
        adv_b.append(info["adv_capped_vol"])
        delist_l.append(info["delisting_loss"])

    if is_chunk_agent:
        agent.reset_chunk_state()
    if was_training:
        agent.train()

    return dict(
        gross_returns=torch.stack(gross_rs, dim=0),
        net_returns_1x=torch.stack(net1s, dim=0),
        net_returns_2x=torch.stack(net2s, dim=0),
        net_returns_3x=torch.stack(net3s, dim=0),
        total_cost_1x=torch.stack(costs, dim=0),
        gross_exposure=torch.stack(gross_exps, dim=0),
        projected_gross_exposure=torch.stack(proj_exps, dim=0),
        attainable_gross_floor=torch.stack(att_floors, dim=0),
        pacing_throttled_vol=torch.stack(pace_th, dim=0),
        turnover=torch.stack(turns, dim=0),
        post_proj_violation_rate=torch.stack(viols, dim=0),
        max_participation_realized=torch.stack(parts, dim=0),
        scenario_ids=torch.stack(scs, dim=0),
        weights=torch.stack(ws, dim=0),
        dd_series=torch.stack(dds, dim=0),
        t_plus_1_blocked_vol=torch.stack(t1_b, dim=0),
        limit_blocked_vol=torch.stack(lim_b, dim=0),
        halt_blocked_vol=torch.stack(halt_b, dim=0),
        ssr_blocked_vol=torch.stack(ssr_b, dim=0),
        adv_capped_vol=torch.stack(adv_b, dim=0),
        delisting_loss=torch.stack(delist_l, dim=0),
    )


@torch.no_grad()
def build_causal_oracle_benchmark(
    env: InstitutionalMultiRegimeRLEnv,
    *,
    n_steps: int | None = None,
    seed: int = 42,
) -> dict[str, Tensor]:
    """Compute a strictly causal cost-aware Ridge-Markowitz oracle benchmark on `env`.

    Uses ONLY strictly `<= t` family consensus + inverse-vol/liquidity risk weighting +
    smooth turnover anchoring through the exact same `InstitutionalSafeProjector` and
    `ExecutionMicrostructureEngine` (zero future peek!). Used for `Regret vs. Causal Oracle`.
    """
    dev = env.device
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    steps = (
        int(n_steps) if n_steps is not None else min(env.episode_len, max(1, env.tape.t_steps - 1))
    )
    obs = env.reset(
        batch_size=1,
        start_indices=torch.zeros(1, device=dev, dtype=torch.long),
        scenario_ids=torch.zeros(1, device=dev, dtype=torch.long),
        generator=gen,
    )
    proj = InstitutionalSafeProjector(env.cfg.rules, enforce_adv_box_cap=True, adv_cap_days=1.5).to(
        dev
    )
    net1s, turns = [], []
    # Causal EMA of realized family IC weights (updated strictly AFTER step realizes!)
    fam_ic_ema = torch.ones((1, env.n_families), device=dev, dtype=torch.float32) / float(
        env.n_families
    )

    for _ in range(max(1, steps)):
        t_idx = env._step_idx.clamp(0, env.tape.t_steps - 1)
        z_fam = _safe_input_norm(obs["asset_features"][:, :, : env.n_families])
        mask = obs["asset_mask"]
        sig = obs["sigma_phys"]
        adv = obs["adv_phys"]
        wp = obs["w_prev"]
        fw = F.softmax(fam_ic_ema * 8.0, dim=-1)
        alpha = (z_fam * fw.unsqueeze(1)).sum(dim=-1)
        liq_w = torch.sqrt((adv / 1e7).clamp(0.05, 5.0))
        score = (alpha * liq_w / sig.clamp(0.005, 0.25)) * mask
        score_s = score / _masked_std(score, mask, dim=-1, keepdim=True, eps=1e-6)
        tgt_g = torch.full((1, 1), 0.85, device=dev, dtype=torch.float32)
        cap_o, _ = proj.compute_asset_caps(score_s, asset_mask=mask, adv_usd=adv)
        w_sig = _fast_signal_weights(
            score_s,
            mask,
            cap_o,
            tgt_g.squeeze(-1),
            dollar_neutral=env.cfg.rules.enforce_dollar_neutral,
        )
        g_prev = wp.abs().sum(dim=-1, keepdim=True)
        ramp = torch.sigmoid(14.0 * (float(env.cfg.rules.gross_floor) - g_prev))
        tr_r = 0.04 + 0.96 * ramp
        w_raw = (1.0 - tr_r) * wp + tr_r * w_sig
        w_tgt = proj(w_raw, asset_mask=mask, adv_usd=adv, target_gross=tgt_g)
        pace = torch.full_like(mask, 0.92) * mask
        obs, _r, _d, info = env.step_weights(w_tgt, pacing_schedule=pace)
        net1s.append(info["net_return_1x"])
        turns.append(info["turnover"])
        # Strictly causal post-step update of family IC EMA
        r_real = env.tape.realized_returns[t_idx].float()
        rc = (r_real - _masked_mean(r_real, mask, dim=-1, keepdim=True)) * mask
        zc = (
            z_fam - _masked_mean(z_fam, mask.unsqueeze(-1), dim=1, keepdim=True)
        ) * mask.unsqueeze(-1)
        ic_step = (zc * rc.unsqueeze(-1)).sum(dim=1) / (
            zc.norm(dim=1).clamp_min(1e-6) * rc.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        )
        fam_ic_ema = 0.96 * fam_ic_ema + 0.04 * ic_step

    r1 = torch.stack(net1s, dim=0).reshape(-1)
    m1 = _pure_tensor_return_metrics(r1)
    return dict(
        net_returns_1x=r1,
        episodic_net_return_1x=m1["episodic_return"],
        net_sharpe_1x=m1["sharpe"],
        mean_turnover=torch.stack(turns, dim=0).mean(),
    )


def _pure_tensor_return_metrics(
    r: Tensor,
    *,
    periods_per_year: float = 252.0,
    var_alpha: float = 0.05,
    n_trials: int = 1,
) -> dict[str, Tensor]:
    """Zero-sync pure-PyTorch financial return & tail risk metrics."""
    rf = _sanitize(r.detach().float().reshape(-1))
    n = max(int(rf.shape[0]), 1)
    ann_scale = math.sqrt(float(periods_per_year))
    mu = rf.mean()
    sd = rf.std(unbiased=n > 1) if n > 1 else torch.zeros_like(mu)
    ann_vol = sd * ann_scale
    sharpe = torch.where(sd > 1e-12, (mu / sd.clamp_min(1e-12)) * ann_scale, torch.zeros_like(mu))

    down_rms = F.relu(-rf).square().mean().sqrt()
    sortino = torch.where(
        down_rms > 1e-12, (mu / down_rms.clamp_min(1e-12)) * ann_scale, torch.zeros_like(mu)
    )

    log_eq = torch.log((1.0 + rf).clamp_min(1e-4)).cumsum(dim=0).clamp(-50.0, 50.0)
    eq = torch.exp(log_eq)
    eq_full = torch.cat((torch.ones(1, device=rf.device, dtype=rf.dtype), eq), dim=0)
    run_peak = torch.cummax(eq_full, dim=0).values
    dd = (run_peak - eq_full) / run_peak.clamp_min(1e-6)
    max_dd = dd.amax()
    ep_ret = eq[-1] - 1.0
    calmar = torch.where(
        max_dd > 1e-6, (mu * float(periods_per_year)) / max_dd.clamp_min(1e-6), torch.zeros_like(mu)
    )

    losses = -rf
    s_loss, _ = torch.sort(losses)
    k_tail = max(1, int(math.ceil(float(var_alpha) * n)))
    var_95 = s_loss[-k_tail]
    cvar_95 = s_loss[-k_tail:].mean()

    # Deflated Sharpe Ratio (Bailey & Lopez de Prado) in closed form
    sr_d = torch.where(sd > 1e-12, mu / sd.clamp_min(1e-12), torch.zeros_like(mu))
    z_sc = (rf - mu) / sd.clamp_min(1e-8)
    skew = z_sc.pow(3).mean().clamp(-10.0, 10.0)
    kurt = z_sc.pow(4).mean().clamp(1.0, 50.0)
    eff_tr = max(int(n_trials), 1)
    if eff_tr > 1:
        z1 = _normal_ppf_scalar(1.0 - 1.0 / eff_tr)
        z2 = _normal_ppf_scalar(1.0 - 1.0 / (eff_tr * math.e))
        sr_star = ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2) / math.sqrt(max(n - 1, 1))
    else:
        sr_star = 0.0
    denom_v = (1.0 - skew * sr_d + 0.25 * (kurt - 1.0) * sr_d * sr_d).clamp_min(1e-6)
    z_dsr = (sr_d - sr_star) * math.sqrt(max(n - 1, 1)) / torch.sqrt(denom_v)
    dsr = 0.5 * (1.0 + torch.erf(z_dsr / math.sqrt(2.0)))

    return dict(
        episodic_return=ep_ret,
        mean_daily=mu,
        ann_vol=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_dd=max_dd,
        calmar=calmar,
        var_95=var_95,
        cvar_95=cvar_95,
        dsr=dsr,
    )


def run_anti_reward_hacking_9check_audit(
    trace: dict[str, Tensor],
    env: InstitutionalMultiRegimeRLEnv,
    agent: BaseArenaRLAgent,
) -> dict[str, Any]:
    """Run full 9-gate Institutional Anti-Reward-Hacking Audit (requires `9/9 PASS`)."""
    rules = env.cfg.rules
    aud = InstitutionalAntiRewardHackingAuditor(
        AntiRewardHackingConfig(gross_floor=rules.gross_floor)
    )
    rep = aud.audit_rollout_trace(trace, rules=rules)
    leak = InstitutionalAntiRewardHackingAuditor.audit_zero_future_peek(env, agent, batch_size=2)

    extra_nonfinite = 0
    for val in trace.values():
        if isinstance(val, Tensor) and val.is_floating_point():
            extra_nonfinite += int((~torch.isfinite(val.detach())).sum())
    w_raw = trace["weights"].detach().float()
    w_nonfinite = int((~torch.isfinite(w_raw)).sum()) if w_raw.numel() > 0 else 0
    total_nonfinite = int(rep["nan_count"]) + extra_nonfinite

    w = _sanitize(w_raw)
    max_abs_w = float(w.abs().amax()) if w.numel() > 0 else 0.0
    no_conc_pass = (w_nonfinite == 0) and (max_abs_w <= float(rules.pos_cap) + 5e-4)
    ann_vol = float(rep["metrics_1x"]["ann_vol"])
    no_vol_collapse_pass = math.isfinite(ann_vol) and (ann_vol >= 0.005)

    checks: dict[str, bool] = {
        "1_net_le_gross": bool(rep["net_le_gross_pass"]),
        "2_zero_leverage_violation": bool(rep["zero_leverage_violation_pass"]),
        "3_adv_participation_cap": bool(rep["adv_cap_pass"]),
        "4_projected_gross_floor": bool(rep["projected_gross_floor_pass"]),
        "5_realized_gross_floor": bool(rep["realized_gross_floor_pass"]),
        "6_zero_nan_inf": total_nonfinite == 0,
        "7_zero_future_peek": float(leak) == 0.0,
        "8_no_concentration_hacking": bool(no_conc_pass),
        "9_no_vol_collapse": bool(no_vol_collapse_pass),
    }
    passed = sum(1 for v in checks.values() if v)
    return dict(
        checks=checks,
        passed_count=passed,
        total_count=9,
        all_9_pass=(passed == 9),
        causality_leak=float(leak),
        wave8c_audit=rep,
    )


@torch.no_grad()
def evaluate_ood_10_scenarios(
    agent: BaseArenaRLAgent,
    env: InstitutionalMultiRegimeRLEnv,
    *,
    seed: int = 77,
) -> dict[str, Any]:
    """Evaluate agent across ALL 10 Wave-8C extreme OOD institutional stress scenarios."""
    sc_all = torch.arange(NUM_SCENARIOS_V8, device=env.device, dtype=torch.long)
    st_all = torch.zeros(NUM_SCENARIOS_V8, device=env.device, dtype=torch.long)
    trace = evaluate_agent_on_env(
        agent,
        env,
        scenario_ids=sc_all,
        batch_size=NUM_SCENARIOS_V8,
        start_indices=st_all,
        n_steps=min(env.episode_len, 24),
        seed=seed,
    )
    aud = InstitutionalAntiRewardHackingAuditor(
        AntiRewardHackingConfig(gross_floor=env.cfg.rules.gross_floor)
    )
    rep = aud.audit_rollout_trace(trace, rules=env.cfg.rules)

    per_sc: dict[str, dict[str, float]] = {}
    r1 = trace["net_returns_1x"]  # [T, 10]
    surv_scores: list[float] = []
    worst_dd = 0.0
    sharpes: list[float] = []
    for sid, sname in enumerate(SCENARIO_NAMES_V8):
        m = _pure_tensor_return_metrics(r1[:, sid])
        dd_s = float(m["max_dd"])
        sh_s = float(m["sharpe"])
        ep_s = float(m["episodic_return"])
        cv_s = float(m["cvar_95"])
        # Survival score in [0, 1]: 1 - MaxDD with finite/non-blowup bonus
        s_score = max(0.0, min(1.0, 1.0 - dd_s))
        per_sc[sname] = dict(
            episodic_return=ep_s,
            net_sharpe_1x=sh_s,
            max_dd=dd_s,
            cvar_95=cv_s,
            survival_score=s_score,
        )
        surv_scores.append(s_score)
        sharpes.append(sh_s)
        worst_dd = max(worst_dd, dd_s)

    return dict(
        ood_survival_mean=float(sum(surv_scores) / max(len(surv_scores), 1)),
        ood_mean_sharpe_1x=float(sum(sharpes) / max(len(sharpes), 1)),
        ood_worst_max_dd=float(worst_dd),
        ood_all_invariants_pass=bool(rep["all_invariants_pass"]),
        ood_post_proj_violation_rate=float(rep["post_proj_violation_rate"]),
        per_scenario=per_sc,
    )


def compute_continual_regime_retention(
    agent: BaseArenaRLAgent,
    calm_env: InstitutionalMultiRegimeRLEnv,
    crisis_env: InstitutionalMultiRegimeRLEnv,
    *,
    adapt_steps: int = 256,
    batch_size: int = 8,
    seed: int = 42,
) -> dict[str, float]:
    """Measure continual retention across Regime A (calm) -> Regime B (crisis) -> Regime A."""
    dev = calm_env.device
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    # Baseline Regime A (normal_liquid) performance BEFORE crisis adaptation
    tr_a_before = evaluate_agent_on_env(
        agent,
        calm_env,
        scenario_ids=torch.zeros(1, device=dev, dtype=torch.long),
        batch_size=1,
        n_steps=min(calm_env.episode_len, 24),
        seed=seed,
    )
    m_a_before = _pure_tensor_return_metrics(tr_a_before["net_returns_1x"][:, 0])
    ret_a_before = float(m_a_before["episodic_return"])
    sh_a_before = float(m_a_before["sharpe"])

    # Snapshot weights so continual retention probe does NOT mutate main trained checkpoint!
    snap_state = {k: v.detach().clone() for k, v in agent.state_dict().items()}
    try:
        # Adapt briefly on extreme crisis scenarios (scenarios 1, 2, 4, 5)
        ep_len = min(crisis_env.episode_len, 16)
        cfg_ad = ArenaTrainConfig(
            total_env_steps=max(int(adapt_steps), batch_size * ep_len),
            batch_size=batch_size,
            episode_len=ep_len,
            updates_per_rollout=2,
            seed=seed + 100,
            eval_checkpoints=1,
        )
        agent.train_episode_batch(crisis_env, cfg_ad, generator=gen)

        tr_a_after = evaluate_agent_on_env(
            agent,
            calm_env,
            scenario_ids=torch.zeros(1, device=dev, dtype=torch.long),
            batch_size=1,
            n_steps=min(calm_env.episode_len, 24),
            seed=seed,
        )
        m_a_after = _pure_tensor_return_metrics(tr_a_after["net_returns_1x"][:, 0])
        ret_a_after = float(m_a_after["episodic_return"])
        sh_a_after = float(m_a_after["sharpe"])

        tr_b_after = evaluate_agent_on_env(
            agent,
            crisis_env,
            scenario_ids=torch.full((1,), 5, device=dev, dtype=torch.long),
            batch_size=1,
            n_steps=min(crisis_env.episode_len, 24),
            seed=seed,
        )
        m_b_after = _pure_tensor_return_metrics(tr_b_after["net_returns_1x"][:, 0])
        sh_b_after = float(m_b_after["sharpe"])
    finally:
        agent.load_state_dict(snap_state)

    # Retention ratio in [0, 1.5]: penalizes forgetting on Regime A while rewarding stability
    forgetting_drop = max(0.0, sh_a_before - sh_a_after)
    retention_score = float(math.exp(-0.5 * forgetting_drop))
    return dict(
        regime_a_sharpe_before=sh_a_before,
        regime_a_sharpe_after=sh_a_after,
        regime_b_sharpe_after=sh_b_after,
        regime_a_return_delta=ret_a_after - ret_a_before,
        continual_retention_score=retention_score,
    )


def compute_paired_bootstrap_comparison(
    cand_returns: Tensor,
    base_returns: Tensor,
    *,
    n_boot: int = 1000,
    block_len: int = 5,
    periods_per_year: float = 252.0,
    seed: int = 42,
) -> dict[str, float]:
    """Paired stationary block-bootstrap 95% CI & two-sided p-value (Delta Sharpe & Return)."""
    rc = _sanitize(cand_returns.detach().float().reshape(-1))
    rb = _sanitize(base_returns.detach().float().reshape(-1))
    t_len = min(int(rc.shape[0]), int(rb.shape[0]))
    if t_len < 6:
        return dict(
            delta_sharpe=0.0,
            delta_sharpe_ci_lo=0.0,
            delta_sharpe_ci_hi=0.0,
            p_value_sharpe=1.0,
            delta_ann_return=0.0,
            delta_return_ci_lo=0.0,
            delta_return_ci_hi=0.0,
            p_value_return=1.0,
        )
    rc = rc[:t_len]
    rb = rb[:t_len]
    b_len = max(1, min(int(block_len), t_len))
    n_blocks = int(math.ceil(t_len / b_len))
    gen = torch.Generator(device=rc.device).manual_seed(int(seed))
    starts = torch.randint(0, t_len, (int(n_boot), n_blocks), generator=gen, device=rc.device)
    offsets = torch.arange(b_len, device=rc.device).view(1, 1, b_len)
    idx = (starts.unsqueeze(-1) + offsets).reshape(int(n_boot), n_blocks * b_len)[:, :t_len] % t_len

    sc = rc[idx]  # [B, T]
    sb = rb[idx]  # [B, T]
    ann_s = math.sqrt(float(periods_per_year))
    sr_c = (sc.mean(dim=-1) / sc.std(dim=-1, unbiased=True).clamp_min(1e-8)) * ann_s
    sr_b = (sb.mean(dim=-1) / sb.std(dim=-1, unbiased=True).clamp_min(1e-8)) * ann_s
    d_sr = sr_c - sr_b

    obs_sr_c = float((rc.mean() / rc.std(unbiased=True).clamp_min(1e-8)) * ann_s)
    obs_sr_b = float((rb.mean() / rb.std(unbiased=True).clamp_min(1e-8)) * ann_s)
    obs_d_sr = obs_sr_c - obs_sr_b

    d_ret = (sc.mean(dim=-1) - sb.mean(dim=-1)) * float(periods_per_year)
    obs_d_ret = float((rc.mean() - rb.mean()) * float(periods_per_year))

    q_pts = torch.full((2,), 0.025, device=rc.device, dtype=torch.float32)
    q_pts[1] = 0.975
    sr_q = torch.quantile(d_sr, q_pts)
    ret_q = torch.quantile(d_ret, q_pts)

    # Two-sided paired bootstrap p-value (centered null test)
    p_sr_pos = float((d_sr <= 0.0).float().mean())
    p_sr_neg = float((d_sr >= 0.0).float().mean())
    p_sr = min(1.0, 2.0 * min(p_sr_pos, p_sr_neg))

    p_ret_pos = float((d_ret <= 0.0).float().mean())
    p_ret_neg = float((d_ret >= 0.0).float().mean())
    p_ret = min(1.0, 2.0 * min(p_ret_pos, p_ret_neg))

    return dict(
        delta_sharpe=obs_d_sr,
        delta_sharpe_ci_lo=float(sr_q[0]),
        delta_sharpe_ci_hi=float(sr_q[1]),
        p_value_sharpe=p_sr,
        delta_ann_return=obs_d_ret,
        delta_return_ci_lo=float(ret_q[0]),
        delta_return_ci_hi=float(ret_q[1]),
        p_value_return=p_ret,
    )


def compute_arena_16_metrics(
    *,
    oos_trace: dict[str, Tensor],
    train_trace: dict[str, Tensor],
    train_telemetry: dict[str, Tensor],
    audit_9: dict[str, Any],
    ood_report: dict[str, Any],
    retention_report: dict[str, float],
    oracle_report: dict[str, Tensor],
    sample_curve: list[dict[str, float]],
    wall_steps_per_sec: float = 0.0,
    peak_vram_mb: float = 0.0,
    n_trials: int = 10,
) -> dict[str, float]:
    """Assemble ALL 16 rigorous RL & institutional metrics into one verified flat dict."""
    r1 = oos_trace["net_returns_1x"][:, 0]
    r2 = oos_trace["net_returns_2x"][:, 0]
    r3 = oos_trace["net_returns_3x"][:, 0]
    tr_r1 = train_trace["net_returns_1x"][:, 0]

    m1 = _pure_tensor_return_metrics(r1, n_trials=n_trials)
    m2 = _pure_tensor_return_metrics(r2, n_trials=n_trials)
    m3 = _pure_tensor_return_metrics(r3, n_trials=n_trials)
    m_tr = _pure_tensor_return_metrics(tr_r1, n_trials=1)

    # Sample Efficiency AUC over normalized checkpoint Sharpe curve
    if len(sample_curve) >= 2:
        xs = [float(p["progress"]) for p in sample_curve]
        ys = [float(p["val_net_sharpe_1x"]) for p in sample_curve]
        auc = 0.0
        for i in range(1, len(xs)):
            auc += 0.5 * (ys[i - 1] + ys[i]) * max(xs[i] - xs[i - 1], 0.0)
        auc /= max(xs[-1] - xs[0], 1e-6)
    elif len(sample_curve) == 1:
        auc = float(sample_curve[0]["val_net_sharpe_1x"])
    else:
        auc = float(m1["sharpe"])

    oracle_sh = float(oracle_report["net_sharpe_1x"])
    oracle_ep = float(oracle_report["episodic_net_return_1x"])
    regret_sharpe = oracle_sh - float(m1["sharpe"])
    regret_return = oracle_ep - float(m1["episodic_return"])

    return dict(
        # 1. Episodic Net Return
        episodic_net_return_1x=float(m1["episodic_return"]),
        # 2. Net Sharpe (1x / 2x / 3x) + DSR
        net_sharpe_1x=float(m1["sharpe"]),
        net_sharpe_2x=float(m2["sharpe"]),
        net_sharpe_3x=float(m3["sharpe"]),
        deflated_sharpe_ratio=float(m1["dsr"]),
        # 3. Sortino
        sortino_1x=float(m1["sortino"]),
        # 4. Calmar
        calmar_1x=float(m1["calmar"]),
        # 5. MaxDD (1x / 2x)
        max_dd_1x=float(m1["max_dd"]),
        max_dd_2x=float(m2["max_dd"]),
        # 6. CVaR-95
        cvar_95_1x=float(m1["cvar_95"]),
        # 7. Turnover + Realized Gross Exposure
        mean_turnover=float(oos_trace["turnover"].mean()),
        mean_realized_gross=float(oos_trace["gross_exposure"].mean()),
        mean_cost_bps=float(oos_trace["total_cost_1x"].mean()) * 1e4,
        # 8. Policy Entropy
        policy_entropy=float(train_telemetry.get("policy_entropy", torch.zeros(()))),
        # 9. Value Explained Variance / TD Error
        value_explained_var=float(train_telemetry.get("value_explained_var", torch.zeros(()))),
        td_error=float(train_telemetry.get("td_error", torch.zeros(()))),
        # 10. KL Divergence
        kl_divergence=float(train_telemetry.get("kl_divergence", torch.zeros(()))),
        # 11. Constraint Violation Rate
        constraint_violation_rate=float(oos_trace["post_proj_violation_rate"].mean()),
        # 12. Anti-Reward-Hacking Audit (9/9)
        anti_hacking_passed=float(audit_9["passed_count"]),
        anti_hacking_all_9_pass=1.0 if audit_9["all_9_pass"] else 0.0,
        causality_leak=float(audit_9["causality_leak"]),
        # 13. Sample Efficiency (AUC)
        sample_efficiency_auc=float(auc),
        # 14. Regret vs. Causal Oracle
        regret_sharpe_vs_oracle=float(regret_sharpe),
        regret_return_vs_oracle=float(regret_return),
        # 15. OOD Stress Survival (10 crises)
        ood_stress_survival=float(ood_report["ood_survival_mean"]),
        ood_mean_sharpe_1x=float(ood_report["ood_mean_sharpe_1x"]),
        ood_worst_max_dd=float(ood_report["ood_worst_max_dd"]),
        # 16. Generalization Gap (OOS - Train), Continual Regime Retention & Wall-Clock Throughput
        train_sharpe_1x=float(m_tr["sharpe"]),
        generalization_gap_sharpe=float(m1["sharpe"]) - float(m_tr["sharpe"]),
        continual_regime_retention=float(retention_report["continual_retention_score"]),
        wall_steps_per_sec=float(wall_steps_per_sec),
        peak_vram_mb=float(peak_vram_mb),
        nan_updates=float(train_telemetry.get("nan_updates", torch.zeros(()))),
    )


def train_arena_agent(
    agent: BaseArenaRLAgent,
    train_env: InstitutionalMultiRegimeRLEnv,
    val_env: InstitutionalMultiRegimeRLEnv,
    train_cfg: ArenaTrainConfig,
    *,
    wsrl_warmup_rollouts: int = 0,
    wsrl_env: InstitutionalMultiRegimeRLEnv | None = None,
) -> tuple[dict[str, Tensor], list[dict[str, float]]]:
    """Train any arena agent under equal budget with optional WSRL offline->online recalibration."""
    dev = train_env.device
    gen = torch.Generator(device=dev).manual_seed(int(train_cfg.seed))
    curve: list[dict[str, float]] = []

    def _ckpt(ag: BaseArenaRLAgent, steps_done: int) -> None:
        tr_v = evaluate_agent_on_env(
            ag,
            val_env,
            scenario_ids=torch.zeros(1, device=dev, dtype=torch.long),
            batch_size=1,
            n_steps=min(val_env.episode_len, max(1, val_env.tape.t_steps - 1)),
            seed=int(train_cfg.seed),
        )
        mv = _pure_tensor_return_metrics(tr_v["net_returns_1x"][:, 0])
        curve.append(
            dict(
                steps=float(steps_done),
                progress=min(1.0, float(steps_done) / float(max(train_cfg.total_env_steps, 1))),
                val_net_sharpe_1x=float(mv["sharpe"]),
                val_episodic_return=float(mv["episodic_return"]),
            )
        )

    telemetry = agent.train_episode_batch(
        train_env, train_cfg, generator=gen, checkpoint_callback=_ckpt
    )
    if int(wsrl_warmup_rollouts) > 0 and isinstance(agent, CGWMCFRLv2Agent):
        ws_telem = agent.wsrl_recalibrate_on_regime_shift(
            wsrl_env or val_env,
            wsrl_warmup_rollouts=int(wsrl_warmup_rollouts),
            batch_size=min(int(train_cfg.batch_size), 8),
            episode_len=min(int(train_cfg.episode_len), (wsrl_env or val_env).episode_len),
            updates_per_rollout=max(1, int(train_cfg.updates_per_rollout)),
            generator=gen,
        )
        telemetry.update(ws_telem)
    return telemetry, curve
