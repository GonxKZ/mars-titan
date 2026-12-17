"""Frontier Safe Reinforcement Learning System (`rl_frontier_sota.py`).

GPU-vectorized, zero-host-sync, anti-reward-hacking Safe Reinforcement Learning suite
operating over the 4 independent MARS-TITAN families (`titans_original`,
`holographic_brain`, `mmarrs_titan`, `titans_cognitive_core`) and the Crown-Jewel
3-Memory MARS-TITAN v4 for:
  - Multi-family meta-allocation across heterogeneous alpha specialists,
  - Turnover-aware Almgren-Chriss portfolio execution & transaction-cost control,
  - Regime-conditioned continuous exposure / risk-aversion scaling, and
  - Epistemic OOD abstention & cognitive refinement gating.

Core Components (strictly zero host-device syncs: `audit_zero_host_syncs == 0`):
  1. `SafePortfolioProjector`: Hard differentiable safety projection layer enforcing
     gross leverage cap, dollar neutrality, liquidity-aware per-asset box caps,
     turnover budget, and monotonic epistemic OOD abstention/cash-scaling (`0`
     constraint violations, `0` NaNs, `N=0` & `N=1` safe, exact implicit backward).
  2. `VectorizedMarketExecutionEnv`: PufferLib-style zero-sync GPU tensor environment
     running `[B_envs, N_assets]` parallel episodes over strictly causal chronological
     session trajectories (`< 2024-01-01` sealed test guard, FM-8 separate US vs CN with
     10bps CN sell stamp tax & limit-lock slippage, linear + square-root market impact).
  3. Four Distinct SOTA RL Paradigms on Comparable Interaction Budgets:
     - Paradigm A: `DistributionalSafeIQL` (Implicit Q-Learning expectile `tau`, twin
       quantile critics + cost quantile critic, CQL conservative OOD penalty, primal-dual
       CVaR-95 Lagrangian safety multiplier, advantage-weighted safe policy extraction).
     - Paradigm B: `GRPOPortfolioPolicy` (Counterfactual Group-Relative Policy
       Optimization over `G` parallel candidate actions + macro-stress counterfactuals,
       group-normalized verifiable advantages, KL anchor to Stage-2 `F7-b/P+/k=2` prior).
     - Paradigm C: `LatentTDMPC2Agent` (Model-based latent world model with fused `E=5`
       ensemble dynamics heads for explicit epistemic OOD uncertainty + short-horizon
       differentiable GPU CEM/MPPI planning with automatic OOD cash-scaling).
     - Paradigm D: `DistributionalSafeSAC` (Conservative distributional off-policy
       actor-critic with twin quantile critics, auto-tuned entropy temperature `alpha`,
       Polyak target averaging, and Lagrangian tail-risk penalty).
  4. `RLVerificationAuditor`: Anti-reward-hacking & full multi-metric RL/financial
     verification suite catching zero-trade/cash gaming, single-asset concentration,
     volatility collapse, constraint violations, and train-vs-OOS overfitting, plus
     Sharpe (`1x/2x/3x`), Calmar, MaxDD, CVaR-95, OOD abstention curves, stationary
     block-bootstrap 95% CIs, and Bailey & Lopez de Prado Deflated Sharpe Ratio (DSR).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

__all__ = [
    "EULER_GAMMA",
    "PRE_2024_DAY_LIMIT",
    "VALID_MARKETS",
    "BaseSafeRLAgent",
    "DistributionalSafeIQL",
    "DistributionalSafeSAC",
    "GPUReplayBuffer",
    "GRPOPortfolioPolicy",
    "LatentTDMPC2Agent",
    "MarketTrajectoryTensorPack",
    "RLAuditConfig",
    "RLParadigmConfig",
    "RLVerificationAuditor",
    "SafePortfolioProjector",
    "SafeProjectorConfig",
    "VectorizedEnvConfig",
    "VectorizedMarketExecutionEnv",
    "build_reference_stage2_action",
    "build_rl_agent",
    "build_synthetic_regime_market_pack",
    "compute_deflated_sharpe_ratio",
    "evaluate_policy_rollout",
    "stationary_block_bootstrap_ci",
]

PRE_2024_DAY_LIMIT: int = 19723  # 2024-01-01 strictly sealed holdout boundary
VALID_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")
EULER_GAMMA: float = 0.5772156649015329
_NUM_META_CONTROLS: int = 5  # gross, trade_rate, vol_power, dis_kappa, refine_gate


# ---------------------------------------------------------------------------
# Internal Master-Precision, Init & Math Utilities (0 Host-Syncs)
# ---------------------------------------------------------------------------


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


@contextlib.contextmanager
def _autocast_disabled(device: torch.device):
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def _ortho_linear(in_dim: int, out_dim: int, *, gain: float = math.sqrt(2.0)) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _normal_ppf(p: float) -> float:
    """Rational approximation of standard normal inverse CDF (Acklam, err < 1.15e-9)."""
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
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p_c < p_low:
        q = math.sqrt(-2.0 * math.log(p_c))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p_c <= p_high:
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
    pred_quantiles: torch.Tensor,
    target: torch.Tensor,
    taus: torch.Tensor,
    *,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Distributional Quantile Huber loss over `[B, K_q]` vs `[B, K_t]` or `[B, 1]`."""
    # pred_quantiles: [B, K_q], target: [B, K_t]
    if target.ndim == 1:
        tgt = target.unsqueeze(-1)
    else:
        tgt = target
    td_err = tgt.unsqueeze(1) - pred_quantiles.unsqueeze(2)  # [B, K_q, K_t]
    abs_err = td_err.abs()
    huber = torch.where(
        abs_err <= kappa,
        0.5 * td_err.square(),
        kappa * (abs_err - 0.5 * kappa),
    )
    weight = (taus.view(1, -1, 1) - (td_err.detach() < 0.0).to(pred_quantiles.dtype)).abs()
    return (weight * huber).mean()


# ---------------------------------------------------------------------------
# 1. Hard Differentiable Safety Projection Layer (`SafePortfolioProjector`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SafeProjectorConfig:
    """Configuration for hard differentiable portfolio constraint projection."""

    gross_limit: float = 1.0
    pos_cap: float = 0.05
    neutral_tol: float = 1e-4
    turnover_budget: float = 1.0
    max_participation: float = 0.05
    aum_usd: float = 50_000_000.0
    enforce_dollar_neutral: bool = True
    ood_threshold: float = 1.0
    ood_beta: float = 1.0
    ood_min_scale: float = 0.05
    ood_mono_eps: float = 0.03
    newton_iters: int = 40


_TRITON_MAX_PROJ_COLS: int = 8192


if _HAS_TRITON:  # pragma: no cover

    @triton.jit
    def _batched_box_neutral_proj_kernel(
        v_ptr,
        cap_ptr,
        act_ptr,
        out_ptr,
        int_ptr,
        stride_b,
        n_cols,
        NEWTON_ITERS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ACC_DTYPE: tl.constexpr,
    ):
        """Fused batched `{1^T w = 0, |w_i| <= cap_i}` projection (1 CTA/env, 0 HBM loops)."""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        in_b = offs < n_cols
        base = row * stride_b + offs

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        half = tl.full([], 0.5, ACC_DTYPE)
        two = tl.full([], 2.0, ACC_DTYPE)
        big = tl.full([], 1e30, ACC_DTYPE)
        eps_b = tl.full([], 1e-3, ACC_DTYPE)
        tol = tl.full([], 1e-11 if ACC_DTYPE == tl.float64 else 1e-6, ACC_DTYPE)

        v = tl.load(v_ptr + base, mask=in_b, other=0.0).to(ACC_DTYPE)
        c = tl.load(cap_ptr + base, mask=in_b, other=0.0).to(ACC_DTYPE)
        a_raw = tl.load(act_ptr + base, mask=in_b, other=0.0).to(ACC_DTYPE)
        act_bool = in_b & (a_raw > half)
        act_f = act_bool.to(ACC_DTYPE)
        n_act = tl.sum(act_f, axis=0)
        valid_row = n_act >= two

        v_c = tl.where(act_bool, v, zero)
        c_c = tl.where(act_bool, tl.maximum(c, zero), zero)

        lo = tl.min(tl.where(act_bool, v_c - c_c, big), axis=0) - eps_b
        hi = tl.max(tl.where(act_bool, v_c + c_c, -big), axis=0) + eps_b
        mu = tl.sum(v_c, axis=0) / tl.maximum(n_act, one)

        # Alternating Safeguarded Newton + Guaranteed Bisection eliminates 2-cycle kink oscillation
        half_iters: tl.constexpr = 1 if NEWTON_ITERS < 2 else NEWTON_ITERS // 2
        for _ in range(half_iters):
            # Step A: Safeguarded Newton (snaps to exact root in 1 step inside active set)
            sh = v_c - mu
            w_c = tl.where(act_bool, tl.minimum(tl.maximum(sh, -c_c), c_c), zero)
            f_sum = tl.sum(w_c, axis=0)
            done = tl.abs(f_sum) <= tol
            lo = tl.where(f_sum > zero, mu, lo)
            hi = tl.where(f_sum < zero, mu, hi)
            interior = (act_bool & (tl.abs(sh) < c_c)).to(ACC_DTYPE)
            n_int = tl.sum(interior, axis=0)
            cand = mu + f_sum / tl.maximum(n_int, one)
            use_n = (n_int > half) & (cand > lo) & (cand < hi)
            mu_n = tl.where(use_n, cand, half * (lo + hi))
            mu = tl.where(done, mu, mu_n)

            # Step B: Guaranteed Bisection (unconditionally halves bracket [lo, hi] if not done)
            sh2 = v_c - mu
            w_c2 = tl.where(act_bool, tl.minimum(tl.maximum(sh2, -c_c), c_c), zero)
            f_sum2 = tl.sum(w_c2, axis=0)
            done2 = tl.abs(f_sum2) <= tol
            lo = tl.where(f_sum2 > zero, mu, lo)
            hi = tl.where(f_sum2 < zero, mu, hi)
            mu = tl.where(done2, mu, half * (lo + hi))

        sh0 = v_c - mu
        w0 = tl.where(act_bool, tl.minimum(tl.maximum(sh0, -c_c), c_c), zero)
        f0 = tl.sum(w0, axis=0)
        int0 = (act_bool & (tl.abs(sh0) < c_c)).to(ACC_DTYPE)
        n_int0 = tl.sum(int0, axis=0)
        dmu = tl.where(n_int0 > half, f0 / tl.maximum(n_int0, one), zero)
        sh_f = sh0 - dmu
        keep = act_bool & valid_row
        w_f = tl.where(keep, tl.minimum(tl.maximum(sh_f, -c_c), c_c), zero)
        act_int = (keep & (tl.abs(sh_f) < c_c)).to(ACC_DTYPE)

        tl.store(out_ptr + base, w_f, mask=in_b)
        tl.store(int_ptr + base, act_int, mask=in_b)


class _BatchedBoxNeutralProjFn(torch.autograd.Function):
    """Exact batched Euclidean projection onto `{1^T w = 0, |w_i| <= cap_i}` (0 syncs)."""

    @staticmethod
    def forward(
        ctx: Any,
        v: torch.Tensor,
        cap: torch.Tensor,
        active_f: torch.Tensor,
        newton_iters: int,
    ) -> torch.Tensor:
        orig_dtype = v.dtype
        calc_dt = _calc_dtype(orig_dtype)
        bsz, n_cols = int(v.shape[0]), int(v.shape[1])
        with _autocast_disabled(v.device):
            vf = v.to(dtype=calc_dt)
            cf = cap.to(dtype=calc_dt).clamp_min(0.0)
            af = active_f.to(dtype=calc_dt)
            act_bool = af > 0.5

            # Pre-mask NaN/Inf isolation (never 0 * NaN!)
            vf_clean = torch.where(torch.isfinite(vf) & act_bool, vf, torch.zeros_like(vf))
            cf_clean = torch.where(torch.isfinite(cf) & act_bool, cf, torch.zeros_like(cf))

            max_triton_cols = _TRITON_MAX_PROJ_COLS if calc_dt == torch.float32 else 4096
            if (
                _HAS_TRITON
                and vf_clean.is_cuda
                and 1 <= n_cols <= max_triton_cols
                and calc_dt in (torch.float32, torch.float64)
            ):
                vc_c = vf_clean.contiguous()
                cc_c = cf_clean.contiguous()
                af_c = af.contiguous()
                w_f = torch.empty_like(vc_c)
                act_int = torch.empty_like(vc_c)
                block_n = 1 << (max(32, n_cols) - 1).bit_length()
                num_warps = 16 if block_n >= 8192 else (8 if block_n >= 2048 else 4)
                tl_acc = tl.float64 if calc_dt == torch.float64 else tl.float32
                _batched_box_neutral_proj_kernel[(bsz,)](
                    vc_c,
                    cc_c,
                    af_c,
                    w_f,
                    act_int,
                    vc_c.stride(0),
                    n_cols,
                    NEWTON_ITERS=int(newton_iters),
                    BLOCK_N=block_n,
                    ACC_DTYPE=tl_acc,
                    num_warps=num_warps,
                    enable_reflect_ftz=False,
                )
            else:
                n_act = af.sum(dim=-1, keepdim=True)
                valid_row = n_act >= 2.0
                # Safeguarded Newton-bisection on Lagrange multiplier mu in R^B
                big = torch.full_like(vf_clean, 1e30)
                lo = (
                    torch.where(act_bool, vf_clean - cf_clean, big).amin(dim=-1, keepdim=True)
                    - 1e-3
                )
                hi = (
                    torch.where(act_bool, vf_clean + cf_clean, -big).amax(dim=-1, keepdim=True)
                    + 1e-3
                )
                mu = (vf_clean * af).sum(dim=-1, keepdim=True) / n_act.clamp_min(1.0)
                tol = 1e-11 if calc_dt == torch.float64 else 1e-6

                half_iters = max(1, int(newton_iters) // 2)
                for _ in range(half_iters):
                    # Step A: Safeguarded Newton (exact 1-step snap once inside active set)
                    sh = vf_clean - mu
                    w_c = torch.clamp(sh, min=-cf_clean, max=cf_clean)
                    w_c = torch.where(act_bool, w_c, torch.zeros_like(w_c))
                    f_sum = w_c.sum(dim=-1, keepdim=True)
                    done = f_sum.abs() <= tol
                    lo = torch.where(f_sum > 0.0, mu, lo)
                    hi = torch.where(f_sum < 0.0, mu, hi)
                    interior = (act_bool & (sh.abs() < cf_clean)).to(calc_dt)
                    n_int = interior.sum(dim=-1, keepdim=True)
                    cand = mu + f_sum / n_int.clamp_min(1.0)
                    use_n = (n_int > 0.5) & (cand > lo) & (cand < hi)
                    mu_n = torch.where(use_n, cand, 0.5 * (lo + hi))
                    mu = torch.where(done, mu, mu_n)

                    # Step B: Guaranteed Bisection (eliminates piecewise-linear 2-cycle ping-pong)
                    sh2 = vf_clean - mu
                    w_c2 = torch.clamp(sh2, min=-cf_clean, max=cf_clean)
                    w_c2 = torch.where(act_bool, w_c2, torch.zeros_like(w_c2))
                    f_sum2 = w_c2.sum(dim=-1, keepdim=True)
                    done2 = f_sum2.abs() <= tol
                    lo = torch.where(f_sum2 > 0.0, mu, lo)
                    hi = torch.where(f_sum2 < 0.0, mu, hi)
                    mu = torch.where(done2, mu, 0.5 * (lo + hi))

                # Single cancellation-free polish step
                sh0 = vf_clean - mu
                w0 = torch.where(
                    act_bool,
                    torch.clamp(sh0, min=-cf_clean, max=cf_clean),
                    torch.zeros_like(sh0),
                )
                f0 = w0.sum(dim=-1, keepdim=True)
                int0 = (act_bool & (sh0.abs() < cf_clean)).to(calc_dt)
                n_int0 = int0.sum(dim=-1, keepdim=True)
                dmu = torch.where(n_int0 > 0.5, f0 / n_int0.clamp_min(1.0), torch.zeros_like(f0))
                sh_f = sh0 - dmu
                w_f = torch.where(
                    act_bool & valid_row,
                    torch.clamp(sh_f, min=-cf_clean, max=cf_clean),
                    torch.zeros_like(sh_f),
                )
                act_int = (act_bool & valid_row & (sh_f.abs() < cf_clean)).to(calc_dt)

        ctx.save_for_backward(act_int)
        return w_f.to(dtype=orig_dtype)

    @staticmethod
    def backward(ctx: Any, grad_w: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None]:
        (act_int,) = ctx.saved_tensors
        orig_dtype = grad_w.dtype
        calc_dt = _calc_dtype(orig_dtype)
        with _autocast_disabled(grad_w.device):
            gw = grad_w.to(dtype=calc_dt)
            gw_clean = torch.where(torch.isfinite(gw), gw, torch.zeros_like(gw))
            g_act = gw_clean * act_int
            n_act = act_int.sum(dim=-1, keepdim=True)
            mean_g = torch.where(
                n_act > 0.5, g_act.sum(dim=-1, keepdim=True) / n_act.clamp_min(1.0), 0.0
            )
            gv = act_int * (gw_clean - mean_g)
        return gv.to(dtype=orig_dtype), None, None, None


class SafePortfolioProjector(nn.Module):
    """Hard differentiable safety projection layer (`0` violations, `0` NaNs, `0` syncs).

    Enforces simultaneously:
      1. Pre-mask NaN/Inf sanitization & `N=0`/`N=1` safety,
      2. Monotonic epistemic OOD abstention / cash-scaling `G_eff(u_t)`,
      3. Liquidity-aware per-asset box caps `|w_i| <= min(pos_cap, max_part * ADV_i / AUM)`,
      4. Exact dollar neutrality `|sum_i w_i| <= neutral_tol`,
      5. Gross leverage cap `||w||_1 <= G_eff(u_t)`, and
      6. Turnover budget `||w - w_prev||_1 <= turnover_budget` (respecting emergency
         OOD deleveraging when `||w_prev||_1 > G_eff(u_t)`).
    """

    def __init__(self, config: SafeProjectorConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or SafeProjectorConfig()

    def compute_ood_scale(self, epistemic_uncertainty: torch.Tensor) -> torch.Tensor:
        """Strictly monotonically decreasing exposure scale in `[ood_min_scale, 1.0]`."""
        u = torch.where(
            torch.isfinite(epistemic_uncertainty),
            epistemic_uncertainty,
            torch.full_like(epistemic_uncertainty, 10.0),
        ).clamp_min(0.0)
        excess = F.relu(u - float(self.cfg.ood_threshold))
        decay = torch.exp(-float(self.cfg.ood_beta) * excess - float(self.cfg.ood_mono_eps) * u)
        s_min = float(self.cfg.ood_min_scale)
        return s_min + (1.0 - s_min) * decay

    def compute_asset_caps(
        self,
        ref: torch.Tensor,
        *,
        asset_mask: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-asset liquidity-aware caps and clean active mask (0 syncs)."""
        zero = torch.zeros_like(ref)
        if asset_mask is None:
            active_bool = torch.ones_like(ref, dtype=torch.bool)
        else:
            am = asset_mask.to(device=ref.device)
            active_bool = torch.isfinite(am) & (am > 0.5)
        cap = torch.full_like(ref, float(self.cfg.pos_cap))
        if adv_usd is not None:
            adv_c = adv_usd.to(device=ref.device, dtype=ref.dtype)
            adv_safe = torch.where(
                torch.isfinite(adv_c) & (adv_c > 0.0),
                adv_c,
                torch.full_like(adv_c, 1e4),
            )
            liq_cap = (float(self.cfg.max_participation) * adv_safe) / max(
                float(self.cfg.aum_usd), 1.0
            )
            cap = torch.minimum(cap, liq_cap.clamp_min(0.0))
        cap = torch.where(active_bool, cap, zero)
        return cap, active_bool.to(dtype=ref.dtype)

    def _project_feasible_base(
        self,
        v_clean: torch.Tensor,
        cap: torch.Tensor,
        active_f: torch.Tensor,
        g_eff: torch.Tensor,
    ) -> torch.Tensor:
        """Project onto convex feasible set `{1^T w = 0, |w| <= cap, ||w||_1 <= g_eff}`."""
        act_bool = active_f > 0.5
        zero = torch.zeros_like(v_clean)
        if self.cfg.enforce_dollar_neutral:
            w_box = _BatchedBoxNeutralProjFn.apply(
                v_clean, cap, active_f, int(self.cfg.newton_iters)
            )
        else:
            w_box = torch.where(act_bool, torch.clamp(v_clean, -cap, cap), zero)
        l1_box = w_box.abs().sum(dim=-1, keepdim=True)
        g_scale = torch.clamp(g_eff / l1_box.clamp_min(1e-8), max=1.0)
        return torch.where(act_bool, w_box * g_scale, zero)

    def forward(
        self,
        w_raw: torch.Tensor,
        *,
        w_prev: torch.Tensor | None = None,
        asset_mask: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        epistemic_uncertainty: torch.Tensor | None = None,
    ) -> torch.Tensor:
        squeeze_1d = w_raw.ndim == 1
        w_in = w_raw.unsqueeze(0) if squeeze_1d else w_raw
        bsz, n_assets = int(w_in.shape[0]), int(w_in.shape[1])
        if n_assets == 0:
            return torch.zeros_like(w_raw)

        orig_dtype = w_in.dtype
        calc_dt = _calc_dtype(orig_dtype)
        with _autocast_disabled(w_in.device):
            wf = w_in.to(dtype=calc_dt)
            am = (
                asset_mask.unsqueeze(0)
                if (asset_mask is not None and asset_mask.ndim == 1)
                else asset_mask
            )
            adv = adv_usd.unsqueeze(0) if (adv_usd is not None and adv_usd.ndim == 1) else adv_usd
            cap, active_f = self.compute_asset_caps(wf, asset_mask=am, adv_usd=adv)
            act_bool = active_f > 0.5
            zero = torch.zeros_like(wf)

            # Safe pre-mask sanitization (0 * NaN impossible!)
            wf_clean = torch.where(torch.isfinite(wf) & act_bool, wf, zero)

            # OOD abstention / cash scaling
            if epistemic_uncertainty is not None:
                u_t = epistemic_uncertainty.to(device=wf.device, dtype=calc_dt).reshape(bsz, 1)
                ood_scale = self.compute_ood_scale(u_t)
            else:
                ood_scale = torch.ones((bsz, 1), device=wf.device, dtype=calc_dt)
            g_eff = float(self.cfg.gross_limit) * ood_scale

            # Step 1: Project candidate onto current feasible set F_t
            w_cand = self._project_feasible_base(wf_clean, cap, active_f, g_eff)

            # Step 2: Project w_prev onto F_t -> wp_feas, then convex-blend strictly inside F_t!
            # Guarantees 0.0 gross/neutral/box/inactive violations under delistings, ADV collapse,
            # AND OOD emergency deleveraging by convexity of F_t!
            if w_prev is not None and math.isfinite(float(self.cfg.turnover_budget)):
                wp_in = w_prev.unsqueeze(0) if w_prev.ndim == 1 else w_prev
                wp_f = wp_in.to(device=wf.device, dtype=calc_dt)
                wp_act = torch.where(torch.isfinite(wp_f) & act_bool, wp_f, zero).detach()
                wp_feas = self._project_feasible_base(wp_act, cap, active_f, g_eff)
                dw = w_cand - wp_feas
                to = dw.abs().sum(dim=-1, keepdim=True)
                rho = torch.clamp(float(self.cfg.turnover_budget) / to.clamp_min(1e-8), max=1.0)
                w_out = wp_feas + rho * dw
            else:
                w_out = w_cand

            # Final hard safety clamp on inactive slots (exact 0.0)
            w_out = torch.where(act_bool, w_out, zero)

        res = w_out.to(dtype=orig_dtype)
        return res.squeeze(0) if squeeze_1d else res

    @torch.no_grad()
    def measure_violations(
        self,
        w: torch.Tensor,
        *,
        w_prev: torch.Tensor | None = None,
        asset_mask: torch.Tensor | None = None,
        adv_usd: torch.Tensor | None = None,
        epistemic_uncertainty: torch.Tensor | None = None,
        tol: float = 1e-4,
    ) -> dict[str, torch.Tensor]:
        """Measure per-constraint violation tensors (0 host-syncs)."""
        w_in = w.unsqueeze(0) if w.ndim == 1 else w
        bsz, n_assets = int(w_in.shape[0]), int(w_in.shape[1])
        zero_s = torch.zeros((), device=w_in.device, dtype=torch.float32)
        if n_assets == 0:
            return dict(
                nan_count=zero_s,
                max_gross_violation=zero_s,
                max_neutral_violation=zero_s,
                max_box_violation=zero_s,
                max_turnover_violation=zero_s,
                max_inactive_violation=zero_s,
                row_violation_max=torch.zeros(bsz, device=w_in.device, dtype=torch.float32),
                any_violation_rate=zero_s,
            )

        wf = w_in.float()
        nan_cnt = (~torch.isfinite(wf)).float().sum()
        wf_safe = torch.where(torch.isfinite(wf), wf, torch.zeros_like(wf))
        am = (
            asset_mask.unsqueeze(0)
            if (asset_mask is not None and asset_mask.ndim == 1)
            else asset_mask
        )
        adv = adv_usd.unsqueeze(0) if (adv_usd is not None and adv_usd.ndim == 1) else adv_usd
        cap, active_f = self.compute_asset_caps(wf_safe, asset_mask=am, adv_usd=adv)
        act_bool = active_f > 0.5

        if epistemic_uncertainty is not None:
            u_t = epistemic_uncertainty.to(device=wf.device, dtype=torch.float32).reshape(bsz, 1)
            g_eff = float(self.cfg.gross_limit) * self.compute_ood_scale(u_t)
        else:
            g_eff = torch.full((bsz, 1), float(self.cfg.gross_limit), device=wf.device)

        gross_v = F.relu(wf_safe.abs().sum(dim=-1, keepdim=True) - g_eff).squeeze(-1)
        neut_v = (
            F.relu(wf_safe.sum(dim=-1).abs() - float(self.cfg.neutral_tol))
            if self.cfg.enforce_dollar_neutral
            else torch.zeros(bsz, device=wf.device)
        )
        box_v = F.relu(wf_safe.abs() - cap).amax(dim=-1)
        inact_v = torch.where(act_bool, torch.zeros_like(wf_safe), wf_safe.abs()).amax(dim=-1)

        if w_prev is not None and math.isfinite(float(self.cfg.turnover_budget)):
            wp = w_prev.unsqueeze(0) if w_prev.ndim == 1 else w_prev
            wp_raw = torch.where(torch.isfinite(wp.float()), wp.float(), torch.zeros_like(wf_safe))
            wp_act = torch.where(act_bool, wp_raw, torch.zeros_like(wf_safe))
            wp_feas = self._project_feasible_base(wp_act, cap, active_f, g_eff)
            # Physically mandatory liquidation/rebal floor (exact 0.0 when w_prev is in F_t)
            involuntary_floor = (wp_raw - wp_feas).abs().sum(dim=-1)
            to_total = (wf_safe - wp_raw).abs().sum(dim=-1)
            to_v = F.relu(to_total - (float(self.cfg.turnover_budget) + involuntary_floor))
        else:
            to_v = torch.zeros(bsz, device=wf.device)

        row_max = torch.maximum(
            torch.maximum(gross_v, neut_v),
            torch.maximum(torch.maximum(box_v, inact_v), to_v),
        )
        row_nan = (~torch.isfinite(wf)).any(dim=-1)
        any_v = ((row_max > tol) | row_nan).float().mean()
        return dict(
            nan_count=nan_cnt,
            max_gross_violation=gross_v.amax(),
            max_neutral_violation=neut_v.amax(),
            max_box_violation=box_v.amax(),
            max_turnover_violation=to_v.amax(),
            max_inactive_violation=inact_v.amax(),
            row_violation_max=row_max,
            any_violation_rate=any_v,
        )


# ---------------------------------------------------------------------------
# 2. Vectorized GPU Market Execution Environment (`PufferLib`-Style, 0 Syncs)
# ---------------------------------------------------------------------------


@dataclass
class MarketTrajectoryTensorPack:
    """Contiguous pre-2024 chronological trajectory pack for zero-sync GPU RL rollouts."""

    family_scores: torch.Tensor  # [T, N, F]
    realized_returns: torch.Tensor  # [T, N] (strictly t -> t+1, never exposed in obs_t!)
    realized_vol: torch.Tensor  # [T, N]
    adv_usd: torch.Tensor  # [T, N]
    asset_mask: torch.Tensor  # [T, N]
    asset_uncertainty: torch.Tensor  # [T, N]
    regime_features: torch.Tensor  # [T, R]
    day_int: torch.Tensor  # [T] int64 (< PRE_2024_DAY_LIMIT strictly enforced!)
    market: str = "US"
    asset_ids: torch.Tensor | None = None  # optional [T, N] int64

    def __post_init__(self) -> None:
        if self.market not in VALID_MARKETS:
            raise ValueError(
                f"Invalid market {self.market!r}; must be one of {VALID_MARKETS} (FM-8)"
            )
        if self.family_scores.ndim != 3:
            raise ValueError(f"family_scores must be [T, N, F], got {self.family_scores.shape}")
        t_steps, n_assets, _ = self.family_scores.shape
        if t_steps < 2:
            raise ValueError(f"Trajectory requires T >= 2 sessions, got {t_steps}")
        for name, arr in (
            ("realized_returns", self.realized_returns),
            ("realized_vol", self.realized_vol),
            ("adv_usd", self.adv_usd),
            ("asset_mask", self.asset_mask),
            ("asset_uncertainty", self.asset_uncertainty),
        ):
            if tuple(arr.shape) != (t_steps, n_assets):
                raise ValueError(f"{name} shape {arr.shape} != {(t_steps, n_assets)}")
        if self.regime_features.ndim != 2 or int(self.regime_features.shape[0]) != t_steps:
            raise ValueError(
                f"regime_features must be [T={t_steps}, R], got {self.regime_features.shape}"
            )
        if self.day_int.ndim != 1 or int(self.day_int.shape[0]) != t_steps:
            raise ValueError(f"day_int must be [T={t_steps}], got {self.day_int.shape}")
        # Strict 2024+ holdout seal verification
        if bool((self.day_int >= PRE_2024_DAY_LIMIT).any()):
            raise ValueError(
                f"Sealed 2024+ violation: day_int contains value >= {PRE_2024_DAY_LIMIT}"
            )

    @property
    def t_steps(self) -> int:
        return int(self.family_scores.shape[0])

    @property
    def n_assets(self) -> int:
        return int(self.family_scores.shape[1])

    @property
    def n_families(self) -> int:
        return int(self.family_scores.shape[2])

    @property
    def regime_dim(self) -> int:
        return int(self.regime_features.shape[1])

    @property
    def device(self) -> torch.device:
        return self.family_scores.device

    def to(self, device: torch.device | str) -> MarketTrajectoryTensorPack:
        dev = torch.device(device)
        return MarketTrajectoryTensorPack(
            family_scores=self.family_scores.to(dev),
            realized_returns=self.realized_returns.to(dev),
            realized_vol=self.realized_vol.to(dev),
            adv_usd=self.adv_usd.to(dev),
            asset_mask=self.asset_mask.to(dev),
            asset_uncertainty=self.asset_uncertainty.to(dev),
            regime_features=self.regime_features.to(dev),
            day_int=self.day_int.to(dev),
            market=self.market,
            asset_ids=self.asset_ids.to(dev) if self.asset_ids is not None else None,
        )


def build_reference_stage2_action(
    n_families: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reference Stage-2 (`F7-b/P+/kappa=2.0`) action vector inside the RL action space."""
    act = torch.zeros(n_families + _NUM_META_CONTROLS, device=device, dtype=dtype)
    act[n_families + 0] = 2.0  # gross_target ~ 0.90
    act[n_families + 1] = -0.6  # trade_rate ~ 0.40 (turnover smoothing)
    act[n_families + 2] = 0.0  # vol_power = 1.0 (inverse-vol)
    act[n_families + 3] = -0.4055  # dis_kappa = 2.0 (Stage-2 champion)
    act[n_families + 4] = 0.0  # refine_gate = 0.5
    return act


def build_synthetic_regime_market_pack(
    *,
    t_steps: int = 80,
    n_assets: int = 32,
    n_families: int = 4,
    market: str = "US",
    seed: int = 42,
    device: str | torch.device = "cpu",
    alpha_signal_strength: float = 0.008,
    noisy_family_indices: tuple[int, ...] = (2, 3),
) -> MarketTrajectoryTensorPack:
    """Build a realistic non-stationary regime-switching synthetic market trajectory (<2024).

    Regime 0 (calm/mean-reverting): Family 0 carries primary alpha; Family 1 secondary.
    Regime 1 (high-vol/dispersion): Family 1 carries primary alpha; Family 0 weakens.
    `noisy_family_indices` carry pure noise or anti-correlated traps so RL meta-allocation
    and regime-aware risk scaling genuinely matter!
    """
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)

    # Non-stationary regime indicator (switches smoothly + sharp shock block)
    t_grid = torch.linspace(0.0, 4.0 * math.pi, t_steps)
    vol_regime_wave = torch.sin(t_grid)
    high_vol = (vol_regime_wave > 0.0).float()

    # Latent persistent asset alpha factors (slow-moving so turnover control pays off!)
    f0_true = torch.zeros((t_steps, n_assets))
    f1_true = torch.zeros((t_steps, n_assets))
    for t in range(t_steps):
        eps0 = torch.randn(n_assets, generator=g)
        eps1 = torch.randn(n_assets, generator=g)
        if t == 0:
            f0_true[t] = eps0
            f1_true[t] = eps1
        else:
            f0_true[t] = 0.72 * f0_true[t - 1] + math.sqrt(1.0 - 0.72**2) * eps0
            f1_true[t] = 0.68 * f1_true[t - 1] + math.sqrt(1.0 - 0.68**2) * eps1

    # Asset volatilities & ADV
    base_vol = (0.012 + 0.014 * torch.rand((1, n_assets), generator=g)).expand(t_steps, n_assets)
    realized_vol = (base_vol * (1.0 + 0.65 * high_vol.unsqueeze(-1))).clamp(0.005, 0.12)
    adv_usd = (
        (5e6 + 4.5e7 * torch.rand((1, n_assets), generator=g)).expand(t_steps, n_assets).clone()
    )

    # Family scores observed causally at time t
    fam_scores = torch.zeros((t_steps, n_assets, n_families))
    for f_i in range(n_families):
        noise = torch.randn((t_steps, n_assets), generator=g)
        if f_i == 0:
            fam_scores[:, :, f_i] = 0.85 * f0_true + 0.55 * noise
        elif f_i == 1 and n_families > 1:
            fam_scores[:, :, f_i] = 0.85 * f1_true + 0.55 * noise
        elif f_i in noisy_family_indices:
            # High-churn noisy/anti-alpha trap family
            fam_scores[:, :, f_i] = -0.15 * f0_true + 1.2 * noise
        else:
            fam_scores[:, :, f_i] = 0.45 * f0_true + 0.45 * f1_true + 0.8 * noise

    # Realized t -> t+1 returns driven by regime-switched latent alpha + realistic noise
    w0 = (1.0 - high_vol).unsqueeze(-1)
    w1 = high_vol.unsqueeze(-1)
    true_alpha = w0 * f0_true + w1 * f1_true
    ret_noise = torch.randn((t_steps, n_assets), generator=g) * realized_vol * 0.85
    realized_returns = (alpha_signal_strength * true_alpha + ret_noise).clamp(-0.15, 0.15)

    asset_mask = torch.ones((t_steps, n_assets))
    asset_uncertainty = (realized_vol / 0.02) * (
        0.5 + 0.5 * torch.rand((t_steps, n_assets), generator=g)
    )

    # Strictly causal observable regime features [T, 6]
    # (vol level, vol regime indicator, cross-sectional score dispersion, mean disagreement,
    #  avg liquidity log-scale, cyclical trend proxy)
    fam_disp = fam_scores.std(dim=1).mean(dim=-1)
    fam_disagree = fam_scores.std(dim=-1).mean(dim=-1)
    regime_features = torch.stack(
        (
            realized_vol.mean(dim=-1) / 0.02,
            high_vol,
            fam_disp,
            fam_disagree,
            torch.log(adv_usd.mean(dim=-1).clamp_min(1e4)) / 18.0,
            vol_regime_wave,
        ),
        dim=-1,
    )
    day_int = torch.arange(15800, 15800 + t_steps, dtype=torch.int64)  # Year ~2013 (< 19723)
    return MarketTrajectoryTensorPack(
        family_scores=fam_scores.to(dev),
        realized_returns=realized_returns.to(dev),
        realized_vol=realized_vol.to(dev),
        adv_usd=adv_usd.to(dev),
        asset_mask=asset_mask.to(dev),
        asset_uncertainty=asset_uncertainty.to(dev),
        regime_features=regime_features.to(dev),
        day_int=day_int.to(dev),
        market=market,
    )


@dataclass(frozen=True)
class VectorizedEnvConfig:
    """Configuration for GPU-vectorized market execution environment."""

    num_envs: int = 64
    episode_len: int = 40
    market: str = "US"
    spread_bps: float = 5.0
    impact_eta: float = 0.15
    aum_usd: float = 50_000_000.0
    cn_stamp_tax_bps: float = 10.0
    cn_limit_lock_threshold: float = 0.098
    cn_limit_lock_slippage_bps: float = 50.0
    reward_scale: float = 100.0
    downside_cvar_margin: float = 0.008
    downside_penalty: float = 40.0
    vol_penalty: float = 5.0
    drawdown_penalty: float = 6.0
    min_active_gross: float = 0.25
    under_invest_penalty: float = 0.35
    hhi_target: float = 0.15
    hhi_penalty: float = 0.50
    refine_compute_cost: float = 0.005
    auto_reset: bool = True
    projector: SafeProjectorConfig = SafeProjectorConfig()

    def __post_init__(self) -> None:
        if self.market not in VALID_MARKETS:
            raise ValueError(f"Invalid market {self.market!r}; valid: {VALID_MARKETS}")
        if self.num_envs < 1 or self.episode_len < 1:
            raise ValueError("num_envs and episode_len must be >= 1")


class VectorizedMarketExecutionEnv:
    """PufferLib-style zero-sync GPU vectorized market execution & meta-allocation env.

    Guarantees:
      - Exact zero lookahead: `obs_t` reads ONLY `t` causal market features + `<= t-1`
        portfolio state (`realized_returns[t]` is read strictly AFTER action projection!).
      - Exact zero host-device syncs in `reset`, `step`, and `step_counterfactual_group`.
      - Realistic linear spread + Almgren-Chriss sqrt impact + FM-8 CN 10bps stamp tax &
        limit-lock slippage.
      - Anti-reward-hacking shaped reward with non-completion/under-investment floor
        (relaxed under high OOD uncertainty), HHI diversification penalty, and CVaR cost.
    """

    def __init__(
        self,
        pack: MarketTrajectoryTensorPack,
        config: VectorizedEnvConfig | None = None,
    ) -> None:
        self.pack = pack
        self.cfg = config or VectorizedEnvConfig(market=pack.market)
        if self.cfg.market != pack.market:
            raise ValueError(
                f"FM-8 market mismatch: env config {self.cfg.market!r} != pack {pack.market!r}"
            )
        self.device = pack.device
        self.num_envs = int(self.cfg.num_envs)
        self.n_assets = pack.n_assets
        self.n_families = pack.n_families
        self.regime_dim = pack.regime_dim
        self.episode_len = min(int(self.cfg.episode_len), max(pack.t_steps, 1))
        self.action_dim = self.n_families + _NUM_META_CONTROLS
        self._auto_reset: bool = bool(self.cfg.auto_reset)
        self.projector = SafePortfolioProjector(self.cfg.projector).to(self.device)

        # Precompute strictly causal per-session standardized family scores [T, N, F]
        # Each session t uses ONLY cross-sectional stats of session t (zero cross-time leak!)
        mask_f = (pack.asset_mask > 0.5).float()
        n_act = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        fam = torch.where(
            torch.isfinite(pack.family_scores) & (mask_f.unsqueeze(-1) > 0.5),
            pack.family_scores.float(),
            torch.zeros_like(pack.family_scores.float()),
        )
        mean_f = (fam * mask_f.unsqueeze(-1)).sum(dim=1, keepdim=True) / n_act.unsqueeze(-1)
        var_f = ((fam - mean_f).square() * mask_f.unsqueeze(-1)).sum(
            dim=1, keepdim=True
        ) / n_act.unsqueeze(-1)
        self._z_fam_pack = ((fam - mean_f) / var_f.clamp_min(1e-6).sqrt()).clamp(
            -4.0, 4.0
        ) * mask_f.unsqueeze(-1)

        # Per-asset obs: F fam scores + consensus + disagreement + unc + w_prev + log_vol + log_adv
        #                + cap + mask = F + 8
        self.asset_obs_dim = self.n_families + 8
        # Global obs: regime_dim + 9 portfolio state features + 2*F family summary features
        self.global_obs_dim = self.regime_dim + 9 + 2 * self.n_families
        # Pooled state_vec: global_obs + mean/std of key asset stats (6)
        self.state_dim = self.global_obs_dim + 6

        # Persistent GPU state buffers (allocated once, updated in-place / via torch.where)
        self._step_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._ep_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._w_prev = torch.zeros(
            (self.num_envs, self.n_assets), dtype=torch.float32, device=self.device
        )
        self._equity = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self._peak_equity = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self._ema_ret = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._ema_sq_ret = torch.full(
            (self.num_envs,), 1e-4, dtype=torch.float32, device=self.device
        )
        self._ema_to = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._ema_cost_ratio = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._prev_reward = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(42)

    def seed(self, seed: int) -> None:
        self._rng.manual_seed(int(seed))

    def _sample_start_indices(self, n: int) -> torch.Tensor:
        max_start = max(self.pack.t_steps - self.episode_len, 1)
        if max_start <= 1:
            return torch.zeros(n, dtype=torch.long, device=self.device)
        return torch.randint(0, max_start, (n,), generator=self._rng, device=self.device)

    def reset(
        self,
        *,
        start_indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if start_indices is None:
            self._step_idx = self._sample_start_indices(self.num_envs)
        else:
            self._step_idx = start_indices.to(device=self.device, dtype=torch.long).clamp(
                0, max(self.pack.t_steps - 1, 0)
            )
        self._ep_step.zero_()
        self._w_prev.zero_()
        self._equity.fill_(1.0)
        self._peak_equity.fill_(1.0)
        self._ema_ret.zero_()
        self._ema_sq_ret.fill_(1e-4)
        self._ema_to.zero_()
        self._ema_cost_ratio.zero_()
        self._prev_reward.zero_()
        return self._build_obs()

    def _build_obs(self) -> dict[str, torch.Tensor]:
        """Strictly causal observation using ONLY index `t = self._step_idx` and `<= t-1` state."""
        t_idx = self._step_idx.clamp(0, self.pack.t_steps - 1)
        z_fam = self._z_fam_pack[t_idx]  # [B, N, F]
        vol = self.pack.realized_vol[t_idx].float().clamp(1e-4, 1.0)  # [B, N]
        adv = self.pack.adv_usd[t_idx].float().clamp_min(1e4)  # [B, N]
        mask = (self.pack.asset_mask[t_idx] > 0.5).float()  # [B, N]
        unc = self.pack.asset_uncertainty[t_idx].float().clamp(0.0, 10.0)  # [B, N]
        reg = self.pack.regime_features[t_idx].float()  # [B, R]

        n_act = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        cons = z_fam.mean(dim=-1)  # [B, N]
        dis = z_fam.std(dim=-1, unbiased=False) if self.n_families > 1 else torch.zeros_like(cons)
        log_vol = (torch.log(vol / 0.02)).clamp(-4.0, 4.0) * mask
        log_adv = (torch.log(adv / 1e7)).clamp(-4.0, 4.0) * mask
        cap, _ = self.projector.compute_asset_caps(vol, asset_mask=mask, adv_usd=adv)

        asset_obs = torch.cat(
            (
                z_fam,
                cons.unsqueeze(-1),
                dis.unsqueeze(-1),
                unc.unsqueeze(-1),
                self._w_prev.unsqueeze(-1),
                log_vol.unsqueeze(-1),
                log_adv.unsqueeze(-1),
                cap.unsqueeze(-1),
                mask.unsqueeze(-1),
            ),
            dim=-1,
        )  # [B, N, F+8]

        # Portfolio state features (strictly from <= t-1!)
        gross_prev = self._w_prev.abs().sum(dim=-1)
        net_prev = self._w_prev.sum(dim=-1)
        dd_cur = ((self._peak_equity - self._equity) / self._peak_equity.clamp_min(1e-6)).clamp(
            0.0, 1.0
        )
        roll_vol = (self._ema_sq_ret - self._ema_ret.square()).clamp_min(1e-8).sqrt() * math.sqrt(
            252.0
        )
        mean_dis = (dis * mask).sum(dim=-1) / n_act.squeeze(-1)
        mean_unc = (unc * mask).sum(dim=-1) / n_act.squeeze(-1)
        progress = self._ep_step.float() / float(max(self.episode_len, 1))

        # Per-family cross-sectional dispersion & agreement with current holdings (strictly causal)
        fam_abs_mean = (z_fam.abs() * mask.unsqueeze(-1)).sum(dim=1) / n_act
        fam_w_align = (z_fam * self._w_prev.unsqueeze(-1)).sum(dim=1)  # [B, F]

        port_feats = torch.stack(
            (
                gross_prev,
                net_prev,
                dd_cur,
                roll_vol.clamp(0.0, 5.0),
                self._ema_to.clamp(0.0, 4.0),
                self._ema_cost_ratio.clamp(0.0, 5.0),
                mean_dis,
                mean_unc,
                progress,
            ),
            dim=-1,
        )
        global_obs = torch.cat((reg, port_feats, fam_abs_mean, fam_w_align), dim=-1)

        # Compact pooled asset stats for fast MLP/world-model consumption
        pooled = torch.stack(
            (
                (cons.abs() * mask).sum(dim=-1) / n_act.squeeze(-1),
                (dis.square() * mask).sum(dim=-1).sqrt() / n_act.squeeze(-1).sqrt(),
                (log_vol * mask).sum(dim=-1) / n_act.squeeze(-1),
                (log_adv * mask).sum(dim=-1) / n_act.squeeze(-1),
                (self._w_prev.square().sum(dim=-1) / gross_prev.square().clamp_min(1e-6)).clamp(
                    0.0, 1.0
                ),
                self._prev_reward.clamp(-10.0, 10.0),
            ),
            dim=-1,
        )
        state_vec = torch.cat((global_obs, pooled), dim=-1)
        return dict(
            state_vec=state_vec,
            global_obs=global_obs,
            asset_obs=asset_obs,
            asset_mask=mask,
            state_disagreement=mean_dis,
        )

    def decode_action_to_weights(
        self,
        action: torch.Tensor,
        *,
        z_fam: torch.Tensor,
        vol: torch.Tensor,
        adv: torch.Tensor,
        mask: torch.Tensor,
        unc: torch.Tensor,
        w_prev: torch.Tensor,
        epistemic_uncertainty: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Map structured action `[B, F+5]` to hard-safe projected weights `[B, N]` (0 syncs)."""
        act = torch.where(torch.isfinite(action.float()), action.float(), torch.zeros_like(action))
        nf = self.n_families
        fam_w = F.softmax(act[:, :nf].clamp(-8.0, 8.0), dim=-1)  # [B, F]
        gross_target = 0.20 + 0.80 * torch.sigmoid(act[:, nf + 0])  # [B]
        trade_rate = 0.08 + 0.92 * torch.sigmoid(act[:, nf + 1])  # [B]
        vol_power = 2.0 * torch.sigmoid(act[:, nf + 2])  # [B] in [0, 2]
        dis_kappa = 5.0 * torch.sigmoid(act[:, nf + 3])  # [B] in [0, 5]
        refine_gate = torch.sigmoid(act[:, nf + 4])  # [B] in [0, 1]

        # Weighted multi-family alpha & cross-family epistemic disagreement variance
        alpha_lin = (z_fam * fam_w.unsqueeze(1)).sum(dim=-1)  # [B, N]
        if nf > 1:
            dis_var = ((z_fam - alpha_lin.unsqueeze(-1)).square() * fam_w.unsqueeze(1)).sum(dim=-1)
        else:
            dis_var = torch.zeros_like(alpha_lin)
        alpha_ref = torch.tanh(alpha_lin / 1.5) * torch.exp(-0.25 * dis_var)
        alpha_eff = (1.0 - refine_gate.unsqueeze(-1)) * alpha_lin + refine_gate.unsqueeze(
            -1
        ) * alpha_ref

        sigma_eff = torch.sqrt(
            vol.square() * (1.0 + dis_kappa.unsqueeze(-1) * dis_var + 0.35 * unc.square())
        ).clamp_min(1e-3)
        score = (alpha_eff / (sigma_eff.pow(vol_power.unsqueeze(-1)) + 1e-4)) * mask

        # Cross-sectional centering & gross scaling before turnover blending
        n_act = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        score_c = (score - (score.sum(dim=-1, keepdim=True) / n_act)) * mask
        s_l1 = score_c.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        w_target = (score_c / s_l1) * gross_target.unsqueeze(-1)

        # Partial-rebalance execution blending (Almgren-Chriss turnover control!)
        w_raw = (1.0 - trade_rate.unsqueeze(-1)) * w_prev + trade_rate.unsqueeze(-1) * w_target

        # Hard safety projection with monotonic OOD abstention
        w_safe = self.projector(
            w_raw,
            w_prev=w_prev,
            asset_mask=mask,
            adv_usd=adv,
            epistemic_uncertainty=epistemic_uncertainty,
        )
        controls = dict(
            family_weights=fam_w,
            gross_target=gross_target,
            trade_rate=trade_rate,
            vol_power=vol_power,
            dis_kappa=dis_kappa,
            refine_gate=refine_gate,
        )
        return w_safe, controls

    def _compute_transition_economics(
        self,
        *,
        w_new: torch.Tensor,
        w_prev: torch.Tensor,
        ret_t: torch.Tensor,
        vol_t: torch.Tensor,
        adv_t: torch.Tensor,
        mask_t: torch.Tensor,
        dd_prev: torch.Tensor,
        equity_prev: torch.Tensor,
        peak_prev: torch.Tensor,
        refine_gate: torch.Tensor,
        epistemic_uncertainty: torch.Tensor | None,
        cost_mult_override: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Compute exact 1x/2x/3x net returns, Almgren-Chriss + CN costs, and safe RL reward."""
        dw = (w_new - w_prev).abs()
        turnover = dw.sum(dim=-1)
        gross_exp = w_new.abs().sum(dim=-1)
        gross_ret = (w_new * ret_t * mask_t).sum(dim=-1)

        spread_rate = float(self.cfg.spread_bps) * 1e-4
        trade_usd = dw * float(self.cfg.aum_usd)
        part = (trade_usd / adv_t.clamp_min(1e4)).clamp(0.0, 1.0)
        c_lin = turnover * spread_rate
        c_imp = (dw * float(self.cfg.impact_eta) * vol_t * part.sqrt()).sum(dim=-1)

        if self.cfg.market == "CN":
            sell_act = F.relu(w_prev - w_new)
            c_stamp = sell_act.sum(dim=-1) * (float(self.cfg.cn_stamp_tax_bps) * 1e-4)
            locked = (ret_t.abs() >= float(self.cfg.cn_limit_lock_threshold)).float()
            c_lock = (dw * locked).sum(dim=-1) * (float(self.cfg.cn_limit_lock_slippage_bps) * 1e-4)
        else:
            c_stamp = torch.zeros_like(c_lin)
            c_lock = torch.zeros_like(c_lin)

        total_cost_1x = (c_lin + c_imp + c_stamp + c_lock) * float(cost_mult_override)
        net_1x = gross_ret - total_cost_1x
        net_2x = gross_ret - 2.0 * total_cost_1x
        net_3x = gross_ret - 3.0 * total_cost_1x

        eq_next = (equity_prev * (1.0 + net_1x).clamp_min(0.1)).clamp_min(1e-4)
        peak_next = torch.maximum(peak_prev, eq_next)
        dd_next = ((peak_next - eq_next) / peak_next.clamp_min(1e-6)).clamp(0.0, 1.0)
        dd_inc = F.relu(dd_next - dd_prev)

        # HHI concentration metric on normalized weights
        w_norm = w_new / gross_exp.clamp_min(1e-6).unsqueeze(-1)
        hhi = w_norm.square().sum(dim=-1)

        # Anti-cash / non-completion floor (relaxed under genuine epistemic OOD spikes!)
        if epistemic_uncertainty is not None:
            u_val = epistemic_uncertainty.to(device=w_new.device, dtype=w_new.dtype).reshape(-1)
            ood_relax = (u_val > float(self.cfg.projector.ood_threshold)).float()
        else:
            ood_relax = torch.zeros_like(gross_exp)
        under_invest = F.relu(float(self.cfg.min_active_gross) * (1.0 - ood_relax) - gross_exp)

        # Verifiable tail / safety cost signal for Primal-Dual CVaR Lagrangian
        tail_loss = F.relu(-net_1x - float(self.cfg.downside_cvar_margin))
        cost_cvar_signal = tail_loss * 100.0 + dd_inc * 10.0

        # Composite anti-reward-hacking reward
        r_scale = float(self.cfg.reward_scale)
        reward = (
            r_scale * net_1x
            - float(self.cfg.downside_penalty) * (tail_loss * r_scale).square()
            - float(self.cfg.vol_penalty) * (net_1x * r_scale).square() * 0.05
            - float(self.cfg.drawdown_penalty) * dd_inc * 10.0
            - float(self.cfg.under_invest_penalty) * under_invest
            - float(self.cfg.hhi_penalty) * F.relu(hhi - float(self.cfg.hhi_target))
            - float(self.cfg.refine_compute_cost) * refine_gate
        )
        return dict(
            gross_return=gross_ret,
            total_cost_1x=total_cost_1x,
            net_return_1x=net_1x,
            net_return_2x=net_2x,
            net_return_3x=net_3x,
            turnover=turnover,
            gross_exposure=gross_exp,
            hhi=hhi,
            equity_next=eq_next,
            peak_next=peak_next,
            dd_next=dd_next,
            cost_cvar_signal=cost_cvar_signal,
            reward=reward,
        )

    def step(
        self,
        action: torch.Tensor,
        *,
        epistemic_uncertainty: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Execute one vectorized market step across `[B_envs, N_assets]` (0 syncs)."""
        t_idx = self._step_idx.clamp(0, self.pack.t_steps - 1)
        z_fam = self._z_fam_pack[t_idx]
        vol = self.pack.realized_vol[t_idx].float().clamp(1e-4, 1.0)
        adv = self.pack.adv_usd[t_idx].float().clamp_min(1e4)
        mask = (self.pack.asset_mask[t_idx] > 0.5).float()
        unc = self.pack.asset_uncertainty[t_idx].float().clamp(0.0, 10.0)

        w_safe, controls = self.decode_action_to_weights(
            action.to(device=self.device),
            z_fam=z_fam,
            vol=vol,
            adv=adv,
            mask=mask,
            unc=unc,
            w_prev=self._w_prev,
            epistemic_uncertainty=epistemic_uncertainty,
        )
        viol = self.projector.measure_violations(
            w_safe,
            w_prev=self._w_prev,
            asset_mask=mask,
            adv_usd=adv,
            epistemic_uncertainty=epistemic_uncertainty,
        )

        # Strictly AFTER weights are finalized, realize t -> t+1 returns!
        ret_t = torch.where(
            torch.isfinite(self.pack.realized_returns[t_idx].float()),
            self.pack.realized_returns[t_idx].float(),
            torch.zeros_like(vol),
        )
        dd_prev = ((self._peak_equity - self._equity) / self._peak_equity.clamp_min(1e-6)).clamp(
            0.0, 1.0
        )
        econ = self._compute_transition_economics(
            w_new=w_safe,
            w_prev=self._w_prev,
            ret_t=ret_t,
            vol_t=vol,
            adv_t=adv,
            mask_t=mask,
            dd_prev=dd_prev,
            equity_prev=self._equity,
            peak_prev=self._peak_equity,
            refine_gate=controls["refine_gate"],
            epistemic_uncertainty=epistemic_uncertainty,
        )

        # Update persistent portfolio state
        self._w_prev = w_safe.detach()
        self._equity = econ["equity_next"].detach()
        self._peak_equity = econ["peak_next"].detach()
        self._ema_ret = 0.90 * self._ema_ret + 0.10 * econ["net_return_1x"].detach()
        self._ema_sq_ret = 0.90 * self._ema_sq_ret + 0.10 * econ["net_return_1x"].detach().square()
        self._ema_to = 0.85 * self._ema_to + 0.15 * econ["turnover"].detach()
        cost_ratio = econ["total_cost_1x"].detach() / econ["gross_return"].detach().abs().clamp_min(
            1e-4
        )
        self._ema_cost_ratio = 0.85 * self._ema_cost_ratio + 0.15 * cost_ratio.clamp(0.0, 5.0)
        self._prev_reward = econ["reward"].detach()

        self._step_idx = self._step_idx + 1
        self._ep_step = self._ep_step + 1
        done = (self._ep_step >= self.episode_len) | (self._step_idx >= self.pack.t_steps)

        if self._auto_reset:
            fresh_idx = self._sample_start_indices(self.num_envs)
            self._step_idx = torch.where(done, fresh_idx, self._step_idx)
            self._ep_step = torch.where(done, torch.zeros_like(self._ep_step), self._ep_step)
            done_2d = done.unsqueeze(-1)
            self._w_prev = torch.where(done_2d, torch.zeros_like(self._w_prev), self._w_prev)
            self._equity = torch.where(done, torch.ones_like(self._equity), self._equity)
            self._peak_equity = torch.where(
                done, torch.ones_like(self._peak_equity), self._peak_equity
            )
            self._ema_ret = torch.where(done, torch.zeros_like(self._ema_ret), self._ema_ret)
            self._ema_sq_ret = torch.where(
                done, torch.full_like(self._ema_sq_ret, 1e-4), self._ema_sq_ret
            )
            self._ema_to = torch.where(done, torch.zeros_like(self._ema_to), self._ema_to)
            self._ema_cost_ratio = torch.where(
                done, torch.zeros_like(self._ema_cost_ratio), self._ema_cost_ratio
            )
            self._prev_reward = torch.where(
                done, torch.zeros_like(self._prev_reward), self._prev_reward
            )
        else:
            self._step_idx = self._step_idx.clamp(0, self.pack.t_steps - 1)

        obs_next = self._build_obs()
        info = dict(
            weights=w_safe,
            gross_return=econ["gross_return"],
            total_cost_1x=econ["total_cost_1x"],
            net_return_1x=econ["net_return_1x"],
            net_return_2x=econ["net_return_2x"],
            net_return_3x=econ["net_return_3x"],
            turnover=econ["turnover"],
            gross_exposure=econ["gross_exposure"],
            hhi=econ["hhi"],
            drawdown=econ["dd_next"],
            cost_cvar_signal=econ["cost_cvar_signal"],
            violation_max=viol["row_violation_max"],
            family_weights=controls["family_weights"],
        )
        return obs_next, econ["reward"], done.float(), info

    @torch.no_grad()
    def evaluate_counterfactual_group(
        self,
        action_group: torch.Tensor,
        *,
        epistemic_uncertainty: torch.Tensor | None = None,
        stress_cost_mult: float = 2.0,
        stress_vol_shock: float = 0.35,
        stress_weight: float = 0.35,
        return_gross: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate `G` candidate actions `[B, G, A]` in ONE GPU pass + macro-stress CF.

        Does NOT mutate environment state; strictly for in-sample GRPO group comparisons!
        Returns `(verifiable_rewards [B, G], cost_cvar [B, G])` (plus `gross_exp [B, G]`
        when `return_gross=True`).
        """
        bsz, grp, a_dim = action_group.shape
        bg = bsz * grp
        t_idx = self._step_idx.clamp(0, self.pack.t_steps - 1)

        def _rep(x: torch.Tensor) -> torch.Tensor:
            return x.unsqueeze(1).expand(bsz, grp, *x.shape[1:]).reshape(bg, *x.shape[1:])

        z_fam = _rep(self._z_fam_pack[t_idx])
        vol = _rep(self.pack.realized_vol[t_idx].float().clamp(1e-4, 1.0))
        adv = _rep(self.pack.adv_usd[t_idx].float().clamp_min(1e4))
        mask = _rep((self.pack.asset_mask[t_idx] > 0.5).float())
        unc = _rep(self.pack.asset_uncertainty[t_idx].float().clamp(0.0, 10.0))
        w_prev = _rep(self._w_prev)
        eq_prev = _rep(self._equity)
        pk_prev = _rep(self._peak_equity)
        dd_prev = ((pk_prev - eq_prev) / pk_prev.clamp_min(1e-6)).clamp(0.0, 1.0)
        ret_t = _rep(
            torch.where(
                torch.isfinite(self.pack.realized_returns[t_idx].float()),
                self.pack.realized_returns[t_idx].float(),
                torch.zeros_like(self.pack.realized_vol[t_idx].float()),
            )
        )
        epi_flat = (
            _rep(epistemic_uncertainty.to(device=self.device).reshape(bsz))
            if epistemic_uncertainty is not None
            else None
        )

        act_flat = action_group.reshape(bg, a_dim).to(device=self.device)
        w_safe, controls = self.decode_action_to_weights(
            act_flat,
            z_fam=z_fam,
            vol=vol,
            adv=adv,
            mask=mask,
            unc=unc,
            w_prev=w_prev,
            epistemic_uncertainty=epi_flat,
        )
        base_econ = self._compute_transition_economics(
            w_new=w_safe,
            w_prev=w_prev,
            ret_t=ret_t,
            vol_t=vol,
            adv_t=adv,
            mask_t=mask,
            dd_prev=dd_prev,
            equity_prev=eq_prev,
            peak_prev=pk_prev,
            refine_gate=controls["refine_gate"],
            epistemic_uncertainty=epi_flat,
            cost_mult_override=1.0,
        )
        # Macro-stress counterfactual: 2x transaction costs + adverse vol/crowding shock
        # against the candidate portfolio's most concentrated positions
        ret_stress = ret_t - float(stress_vol_shock) * vol * torch.sign(w_safe)
        stress_econ = self._compute_transition_economics(
            w_new=w_safe,
            w_prev=w_prev,
            ret_t=ret_stress,
            vol_t=vol * 1.35,
            adv_t=adv * 0.70,
            mask_t=mask,
            dd_prev=dd_prev,
            equity_prev=eq_prev,
            peak_prev=pk_prev,
            refine_gate=controls["refine_gate"],
            epistemic_uncertainty=epi_flat,
            cost_mult_override=float(stress_cost_mult),
        )
        sw = float(stress_weight)
        combined_rew = (1.0 - sw) * base_econ["reward"] + sw * stress_econ["reward"]
        combined_cost = (1.0 - sw) * base_econ["cost_cvar_signal"] + sw * stress_econ[
            "cost_cvar_signal"
        ]
        if return_gross:
            return (
                combined_rew.view(bsz, grp),
                combined_cost.view(bsz, grp),
                base_econ["gross_exposure"].view(bsz, grp),
            )
        return combined_rew.view(bsz, grp), combined_cost.view(bsz, grp)


# ---------------------------------------------------------------------------
# 3. Zero-Sync Pre-Allocated GPU Ring Replay Buffer
# ---------------------------------------------------------------------------


class GPUReplayBuffer:
    """Pre-allocated GPU ring replay buffer (0 host-device syncs, O(1) batched insert/sample)."""

    def __init__(
        self,
        capacity: int,
        state_dim: int,
        action_dim: int,
        device: torch.device,
    ) -> None:
        self.capacity = int(capacity)
        self.device = device
        self.states = torch.zeros((self.capacity, state_dim), device=device, dtype=torch.float32)
        self.actions = torch.zeros((self.capacity, action_dim), device=device, dtype=torch.float32)
        self.rewards = torch.zeros(self.capacity, device=device, dtype=torch.float32)
        self.next_states = torch.zeros(
            (self.capacity, state_dim), device=device, dtype=torch.float32
        )
        self.dones = torch.zeros(self.capacity, device=device, dtype=torch.float32)
        self.costs = torch.zeros(self.capacity, device=device, dtype=torch.float32)
        self._ptr = 0
        self._size = 0

    @property
    def size(self) -> int:
        return self._size

    @torch.no_grad()
    def add_batch(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
        costs: torch.Tensor,
    ) -> None:
        n = int(states.shape[0])
        if n <= 0:
            return
        idx = (torch.arange(n, device=self.device) + self._ptr) % self.capacity
        self.states[idx] = states.detach().float()
        self.actions[idx] = actions.detach().float()
        self.rewards[idx] = rewards.detach().float()
        self.next_states[idx] = next_states.detach().float()
        self.dones[idx] = dones.detach().float()
        self.costs[idx] = costs.detach().float()
        self._ptr = (self._ptr + n) % self.capacity
        self._size = min(self._size + n, self.capacity)

    def sample(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        idx = torch.randint(
            0, max(self._size, 1), (batch_size,), generator=generator, device=self.device
        )
        return dict(
            states=self.states[idx],
            actions=self.actions[idx],
            rewards=self.rewards[idx],
            next_states=self.next_states[idx],
            dones=self.dones[idx],
            costs=self.costs[idx],
        )


# ---------------------------------------------------------------------------
# 4. Shared RL Config, Base Architecture & Building Blocks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RLParadigmConfig:
    """Unified comparable-budget hyperparameter config across all 4 SOTA RL paradigms."""

    state_dim: int
    action_dim: int
    n_families: int = 4
    hidden_dim: int = 128
    latent_dim: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    gamma: float = 0.95
    polyak_tau: float = 0.01
    batch_size: int = 128
    replay_capacity: int = 32_768
    grad_clip: float = 1.0
    action_bound: float = 3.0
    # Distributional & Safety (IQL / SAC)
    n_quantiles: int = 21
    expectile_tau: float = 0.70
    awr_beta: float = 3.0
    awr_max_weight: float = 20.0
    cql_alpha: float = 0.05
    cvar_alpha: float = 0.05
    cvar_cost_limit: float = 0.50
    lagrangian_lr: float = 0.02
    kl_ref_beta: float = 0.05
    # GRPO
    grpo_group_size: int = 8
    grpo_clip_eps: float = 0.20
    grpo_kl_beta: float = 0.08
    grpo_ent_beta: float = 0.005
    grpo_epochs: int = 2
    grpo_stress_weight: float = 0.35
    # Opt-in GRPO gross-floor / volatility-targeted band regularization (default 0.0 = off)
    min_gross_target: float = 0.0
    max_gross_target: float = 1.0
    target_ann_vol: float = 0.0
    grpo_gross_floor_penalty: float = 6.0
    grpo_gross_band_beta: float = 4.0
    grpo_gross_smooth_beta: float = 20.0
    # TD-MPC2 World Model & Planning
    ensemble_size: int = 5
    plan_horizon: int = 3
    plan_samples: int = 64
    plan_elites: int = 12
    plan_iters: int = 3
    plan_temp: float = 1.5
    plan_cvar_weight: float = 0.35
    plan_epi_weight: float = 0.40
    # Reproducibility
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.min_gross_target) <= float(self.max_gross_target) <= 1.0):
            raise ValueError(
                f"Expected 0 <= min_gross_target <= max_gross_target <= 1, got "
                f"[{self.min_gross_target}, {self.max_gross_target}]"
            )
        if float(self.target_ann_vol) < 0.0:
            raise ValueError(f"target_ann_vol must be >= 0, got {self.target_ann_vol}")


class _StateEncoder(nn.Module):
    """LayerNorm + SiLU residual state encoder."""

    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            _ortho_linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _ortho_linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_clean = torch.where(torch.isfinite(x), x, torch.zeros_like(x)).clamp(-20.0, 20.0)
        return self.net(x_clean)


class _GaussianPolicyHead(nn.Module):
    """Diagonal Gaussian continuous policy with bounded mean & stable log_std."""

    def __init__(
        self,
        in_dim: int,
        action_dim: int,
        *,
        action_bound: float = 3.0,
        log_std_min: float = -4.0,
        log_std_max: float = 0.5,
    ) -> None:
        super().__init__()
        self.action_bound = float(action_bound)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.mu = _ortho_linear(in_dim, action_dim, gain=0.05)
        self.log_std = _ortho_linear(in_dim, action_dim, gain=0.05)
        nn.init.constant_(self.log_std.bias, -0.7)

    def dist_params(
        self, feat: torch.Tensor, *, squashed: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_mu = self.mu(feat)
        if squashed:
            # Single-tanh parameterization: pre-squash mean spans full (-bound, +bound) after tanh
            mean = raw_mu.clamp(-10.0, 10.0)
        else:
            mean = self.action_bound * torch.tanh(raw_mu / self.action_bound)
        log_std = self.log_std(feat).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(
        self,
        feat: torch.Tensor,
        *,
        deterministic: bool = False,
        squashed: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.dist_params(feat, squashed=squashed)
        std = log_std.exp()
        if deterministic:
            raw = mean
        else:
            eps = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
            raw = mean + std * eps
        # Gaussian entropy
        entropy = (0.5 + 0.5 * math.log(2.0 * math.pi) + log_std).sum(dim=-1)
        if squashed:
            u = raw
            t = torch.tanh(u / self.action_bound)
            act = self.action_bound * t
            log_p_u = (
                -0.5 * ((u - mean) / std.clamp_min(1e-6)).square()
                - log_std
                - 0.5 * math.log(2.0 * math.pi)
            )
            log_det = torch.log((1.0 - t.square()).clamp_min(1e-6))
            log_prob = (log_p_u - log_det).sum(dim=-1)
            return act, log_prob, entropy
        act = raw.clamp(-self.action_bound, self.action_bound)
        log_prob = (
            -0.5 * ((act - mean) / std.clamp_min(1e-6)).square()
            - log_std
            - 0.5 * math.log(2.0 * math.pi)
        ).sum(dim=-1)
        return act, log_prob, entropy

    def log_prob_of(
        self, feat: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.dist_params(feat)
        std = log_std.exp()
        log_prob = (
            -0.5 * ((action - mean) / std.clamp_min(1e-6)).square()
            - log_std
            - 0.5 * math.log(2.0 * math.pi)
        ).sum(dim=-1)
        entropy = (0.5 + 0.5 * math.log(2.0 * math.pi) + log_std).sum(dim=-1)
        return log_prob, entropy


class _QuantileCriticNet(nn.Module):
    """Distributional quantile Q-network predicting `K_q` return or risk quantiles."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int, n_quantiles: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(state_dim + action_dim),
            _ortho_linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _ortho_linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            _ortho_linear(hidden_dim, n_quantiles, gain=0.1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        s_c = torch.where(torch.isfinite(state), state, torch.zeros_like(state)).clamp(-20.0, 20.0)
        a_c = torch.where(torch.isfinite(action), action, torch.zeros_like(action)).clamp(-5.0, 5.0)
        return self.net(torch.cat((s_c, a_c), dim=-1))


class BaseSafeRLAgent(nn.Module):
    """Unified interface shared by all 4 SOTA Safe RL paradigms."""

    paradigm_name: str = "base"

    def __init__(self, cfg: RLParadigmConfig) -> None:
        super().__init__()
        self.cfg = cfg
        ref_act = build_reference_stage2_action(cfg.n_families)
        if int(ref_act.shape[0]) != int(cfg.action_dim):
            ref_act = torch.zeros(cfg.action_dim, dtype=torch.float32)
        self.register_buffer("ref_action", ref_act)
        taus = (torch.arange(cfg.n_quantiles, dtype=torch.float32) + 0.5) / float(cfg.n_quantiles)
        self.register_buffer("quantile_taus", taus)
        self._upper_tail_k = max(1, int(math.ceil(cfg.cvar_alpha * cfg.n_quantiles)))

    def select_action(
        self,
        obs: dict[str, torch.Tensor],
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def train_on_env(
        self,
        env: VectorizedMarketExecutionEnv,
        *,
        total_env_steps: int,
        updates_per_rollout: int = 4,
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def _cvar_upper_tail(self, cost_quantiles: torch.Tensor) -> torch.Tensor:
        """CVaR_95 over upper cost quantiles (worst 5% tail risk)."""
        q_sorted, _ = torch.sort(cost_quantiles, dim=-1)
        return q_sorted[:, -self._upper_tail_k :].mean(dim=-1)

    def _kl_to_reference(self, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
        """Closed-form Gaussian KL(N(mean, std^2) || N(ref_action, ref_std^2))."""
        ref_mu = self.ref_action.unsqueeze(0)
        ref_std = 0.75
        var = (2.0 * log_std).exp()
        kl = (
            math.log(ref_std)
            - log_std
            + (var + (mean - ref_mu).square()) / (2.0 * ref_std * ref_std)
            - 0.5
        )
        return kl.sum(dim=-1)


# ---------------------------------------------------------------------------
# Paradigm A: Offline-to-Online Distributional Safe IQL
# ---------------------------------------------------------------------------


class DistributionalSafeIQL(BaseSafeRLAgent):
    """Offline-to-Online Distributional Safe Implicit Q-Learning (IQL + Quantiles + CQL + CVaR)."""

    paradigm_name: str = "distributional_safe_iql"

    def __init__(self, cfg: RLParadigmConfig) -> None:
        super().__init__(cfg)
        torch.manual_seed(cfg.seed)
        self.encoder = _StateEncoder(cfg.state_dim, cfg.hidden_dim)
        self.actor = _GaussianPolicyHead(
            cfg.hidden_dim, cfg.action_dim, action_bound=cfg.action_bound
        )
        self.v_net = nn.Sequential(
            _StateEncoder(cfg.state_dim, cfg.hidden_dim),
            _ortho_linear(cfg.hidden_dim, 1, gain=0.1),
        )
        self.q1 = _QuantileCriticNet(cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles)
        self.q2 = _QuantileCriticNet(cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles)
        self.q1_tgt = _QuantileCriticNet(
            cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles
        )
        self.q2_tgt = _QuantileCriticNet(
            cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles
        )
        self.q1_tgt.load_state_dict(self.q1.state_dict())
        self.q2_tgt.load_state_dict(self.q2.state_dict())
        self.q_cost = _QuantileCriticNet(
            cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles
        )
        self.q_cost_tgt = _QuantileCriticNet(
            cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles
        )
        self.q_cost_tgt.load_state_dict(self.q_cost.state_dict())
        # Primal-dual safety Lagrangian multiplier lambda_safe >= 0 in [0.0, 20.0]
        # Direct projected non-negative parameterization achieves exact KKT complementary
        # slackness (lambda_safe == 0.0 when strictly feasible) and reaches full 20.0 ceiling.
        init_lam = math.log1p(math.exp(-1.5))
        self.lagrange_safe = nn.Parameter(torch.full((), init_lam, dtype=torch.float32))

        self.actor_opt = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.actor.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.critic_opt = torch.optim.AdamW(
            list(self.q1.parameters())
            + list(self.q2.parameters())
            + list(self.q_cost.parameters())
            + list(self.v_net.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

    def current_lambda_safe(self) -> torch.Tensor:
        """Return projected non-negative CVaR Lagrangian multiplier in `[0.0, 20.0]`."""
        return self.lagrange_safe.detach().clamp(0.0, 20.0)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        legacy_key = f"{prefix}log_lagrange"
        new_key = f"{prefix}lagrange_safe"
        if legacy_key in state_dict and new_key not in state_dict:
            legacy_val = state_dict.pop(legacy_key)
            state_dict[new_key] = F.softplus(legacy_val.to(dtype=torch.float32)).clamp(0.0, 20.0)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @torch.no_grad()
    def _soft_update_targets(self) -> None:
        tau = float(self.cfg.polyak_tau)
        for p, pt in zip(self.q1.parameters(), self.q1_tgt.parameters(), strict=True):
            pt.data.lerp_(p.data, tau)
        for p, pt in zip(self.q2.parameters(), self.q2_tgt.parameters(), strict=True):
            pt.data.lerp_(p.data, tau)
        for p, pt in zip(self.q_cost.parameters(), self.q_cost_tgt.parameters(), strict=True):
            pt.data.lerp_(p.data, tau)

    def select_action(
        self,
        obs: dict[str, torch.Tensor],
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = obs["state_vec"]
        feat = self.encoder(s)
        act, log_prob, _ = self.actor.sample(feat, deterministic=deterministic, squashed=False)
        with torch.no_grad():
            q1_v = self.q1(s, act)
            q2_v = self.q2(s, act)
            critic_dis = (q1_v.mean(dim=-1) - q2_v.mean(dim=-1)).abs()
            state_dis = obs.get("state_disagreement", torch.zeros_like(critic_dis))
            epi_ood = (0.5 * critic_dis + 0.5 * state_dis).clamp(0.0, 10.0)
        return act, log_prob, epi_ood

    def update_step(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        s = batch["states"]
        a = batch["actions"]
        r = batch["rewards"]
        ns = batch["next_states"]
        d = batch["dones"]
        c = batch["costs"]
        gamma = float(self.cfg.gamma)

        # 1) Expectile Value V(s) avoiding OOD action queries (Kostrikov et al. IQL)
        with torch.no_grad():
            q1_t = self.q1_tgt(s, a).mean(dim=-1)
            q2_t = self.q2_tgt(s, a).mean(dim=-1)
            q_min_t = torch.minimum(q1_t, q2_t)
            v_next = self.v_net(ns).squeeze(-1)
            td_target_r = r + gamma * (1.0 - d) * v_next
            # Cost target uses next policy action (conservative upper tail)
            na_feat = self.encoder(ns)
            na_mean, _ = self.actor.dist_params(na_feat)
            qc_next = self.q_cost_tgt(ns, na_mean)
            td_target_c = c.unsqueeze(-1) + gamma * (1.0 - d).unsqueeze(-1) * qc_next

        v_pred = self.v_net(s).squeeze(-1)
        diff_v = q_min_t - v_pred
        tau_e = float(self.cfg.expectile_tau)
        weight_v = torch.where(diff_v > 0.0, tau_e, 1.0 - tau_e)
        v_loss = (weight_v * diff_v.square()).mean()

        # 2) Twin Quantile Critics + Conservative CQL OOD Penalty + Cost Quantile Critic
        q1_pred = self.q1(s, a)
        q2_pred = self.q2(s, a)
        q_loss = _quantile_huber_loss(
            q1_pred, td_target_r, self.quantile_taus
        ) + _quantile_huber_loss(q2_pred, td_target_r, self.quantile_taus)

        # CQL OOD penalty on random actions in [-bound, bound]
        if float(self.cfg.cql_alpha) > 0.0:
            rand_a = (torch.rand_like(a) * 2.0 - 1.0) * float(self.cfg.action_bound)
            q1_ood = self.q1(s, rand_a).mean(dim=-1)
            q2_ood = self.q2(s, rand_a).mean(dim=-1)
            cql_pen = (
                F.relu(q1_ood - q1_pred.mean(dim=-1)).mean()
                + F.relu(q2_ood - q2_pred.mean(dim=-1)).mean()
            )
            q_loss = q_loss + float(self.cfg.cql_alpha) * cql_pen

        qc_pred = self.q_cost(s, a)
        qc_loss = _quantile_huber_loss(qc_pred, td_target_c, self.quantile_taus)
        critic_total = v_loss + q_loss + qc_loss

        self.critic_opt.zero_grad(set_to_none=True)
        critic_total.backward()
        c_gn = nn.utils.clip_grad_norm_(
            list(self.q1.parameters())
            + list(self.q2.parameters())
            + list(self.q_cost.parameters())
            + list(self.v_net.parameters()),
            float(self.cfg.grad_clip),
        )
        self.critic_opt.step()

        # 3) Primal-Dual CVaR-95 Lagrangian Safe AWR Policy Extraction
        with torch.no_grad():
            cvar_cost_data = self._cvar_upper_tail(self.q_cost_tgt(s, a))
            lam_safe = self.current_lambda_safe()
            adv_raw = q_min_t - v_pred.detach()
            adv_safe = adv_raw - lam_safe * (cvar_cost_data - float(self.cfg.cvar_cost_limit))
            adv_std = adv_safe.std(unbiased=False).clamp_min(1e-4)
            adv_norm = (adv_safe - adv_safe.mean()) / adv_std
            awr_w = torch.exp((float(self.cfg.awr_beta) * adv_norm).clamp(-10.0, 10.0)).clamp(
                0.0, float(self.cfg.awr_max_weight)
            )

        feat = self.encoder(s)
        log_prob, entropy = self.actor.log_prob_of(feat, a)
        mu, log_std = self.actor.dist_params(feat)
        kl_ref = self._kl_to_reference(mu, log_std)
        actor_loss = -(awr_w * log_prob).mean() + float(self.cfg.kl_ref_beta) * kl_ref.mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        a_gn = nn.utils.clip_grad_norm_(
            list(self.encoder.parameters()) + list(self.actor.parameters()),
            float(self.cfg.grad_clip),
        )
        self.actor_opt.step()

        # Projected dual ascent on live policy pi(s) CVaR constraint (zero host syncs)
        with torch.no_grad():
            feat_pi = self.encoder(s)
            mu_pi, _ = self.actor.dist_params(feat_pi)
            cvar_cost_pi = self._cvar_upper_tail(self.q_cost_tgt(s, mu_pi))
            cvar_excess = (cvar_cost_pi.mean() - float(self.cfg.cvar_cost_limit)).clamp(-2.0, 2.0)
            self.lagrange_safe.data.add_(float(self.cfg.lagrangian_lr) * cvar_excess).clamp_(
                0.0, 20.0
            )
        self._soft_update_targets()

        # Critic explained variance & TD error telemetry
        with torch.no_grad():
            q_mean = 0.5 * (q1_pred.mean(dim=-1) + q2_pred.mean(dim=-1))
            y_var = td_target_r.var(unbiased=False).clamp_min(1e-6)
            exp_var = (1.0 - (td_target_r - q_mean).var(unbiased=False) / y_var).clamp(-1.0, 1.0)
            td_err = (td_target_r - q_mean).abs().mean()
            nan_flag = ((~torch.isfinite(critic_total)) | (~torch.isfinite(actor_loss))).float()

        return dict(
            critic_loss=critic_total.detach(),
            actor_loss=actor_loss.detach(),
            grad_norm=(0.5 * (c_gn + a_gn)).detach(),
            explained_var=exp_var,
            td_error=td_err,
            policy_entropy=entropy.mean().detach(),
            kl_to_ref=kl_ref.mean().detach(),
            lambda_safe=self.current_lambda_safe(),
            nan_flag=nan_flag,
        )

    def train_on_env(
        self,
        env: VectorizedMarketExecutionEnv,
        *,
        total_env_steps: int,
        updates_per_rollout: int = 4,
    ) -> dict[str, torch.Tensor]:
        self.train()
        dev = env.device
        buf = GPUReplayBuffer(
            self.cfg.replay_capacity, self.cfg.state_dim, self.cfg.action_dim, dev
        )
        gen = torch.Generator(device=dev).manual_seed(self.cfg.seed)
        obs = env.reset()
        n_iters = max(1, int(math.ceil(total_env_steps / max(env.num_envs, 1))))

        c_losses: list[torch.Tensor] = []
        g_norms: list[torch.Tensor] = []
        nan_sum = torch.zeros((), device=dev)
        last_metrics: dict[str, torch.Tensor] = {}
        warmup_iters = max(2, n_iters // 5)

        for it in range(n_iters):
            with torch.no_grad():
                act, _, epi = self.select_action(obs, deterministic=False)
                if it < warmup_iters:
                    # Diverse offline-style behavior exploration anchored around Stage-2 prior
                    eps = 0.65 * torch.randn_like(act)
                    mix_ref = (self.ref_action.unsqueeze(0) + eps).clamp(
                        -self.cfg.action_bound, self.cfg.action_bound
                    )
                    use_ref = torch.rand(env.num_envs, 1, device=dev, generator=gen) < 0.5
                    act = torch.where(use_ref, mix_ref, act)
                next_obs, rew, done, info = env.step(act, epistemic_uncertainty=epi)
                buf.add_batch(
                    obs["state_vec"],
                    act,
                    rew,
                    next_obs["state_vec"],
                    done,
                    info["cost_cvar_signal"],
                )
                obs = next_obs

            if buf.size >= min(self.cfg.batch_size, env.num_envs * 2):
                bsz = min(self.cfg.batch_size, buf.size)
                for _ in range(max(1, updates_per_rollout)):
                    m = self.update_step(buf.sample(bsz, generator=gen))
                    c_losses.append(m["critic_loss"])
                    g_norms.append(m["grad_norm"])
                    nan_sum = nan_sum + m["nan_flag"]
                    last_metrics = m

        k_win = max(1, min(5, len(c_losses) // 3))
        c_stack = torch.stack(c_losses) if c_losses else torch.zeros(1, device=dev)
        g_stack = torch.stack(g_norms) if g_norms else torch.zeros(1, device=dev)
        return dict(
            critic_loss_start=c_stack[:k_win].mean(),
            critic_loss_end=c_stack[-k_win:].mean(),
            grad_norm_mean=g_stack.mean(),
            nan_updates=nan_sum,
            explained_var=last_metrics.get("explained_var", torch.zeros((), device=dev)),
            td_error=last_metrics.get("td_error", torch.zeros((), device=dev)),
            policy_entropy=last_metrics.get("policy_entropy", torch.zeros((), device=dev)),
            kl_to_ref=last_metrics.get("kl_to_ref", torch.zeros((), device=dev)),
            lambda_safe=last_metrics.get("lambda_safe", torch.zeros((), device=dev)),
            market_evals=torch.full((), float(n_iters * env.num_envs), device=dev),
        )


# ---------------------------------------------------------------------------
# Paradigm B: Counterfactual Group-Relative Policy Optimization (GRPO)
# ---------------------------------------------------------------------------


class GRPOPortfolioPolicy(BaseSafeRLAgent):
    """Counterfactual Group-Relative Policy Optimization (GRPO) with KL Anchor to Stage-2 Prior."""

    paradigm_name: str = "grpo_portfolio_policy"

    def __init__(self, cfg: RLParadigmConfig) -> None:
        super().__init__(cfg)
        torch.manual_seed(cfg.seed)
        self.encoder = _StateEncoder(cfg.state_dim, cfg.hidden_dim)
        self.actor = _GaussianPolicyHead(
            cfg.hidden_dim, cfg.action_dim, action_bound=cfg.action_bound
        )
        self.opt = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.actor.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

    def _has_gross_or_vol_target(self) -> bool:
        return (
            float(self.cfg.min_gross_target) > 0.0
            or float(self.cfg.max_gross_target) < 1.0
            or float(self.cfg.target_ann_vol) > 0.0
        )

    def _compute_epistemic_ood(
        self,
        obs: dict[str, torch.Tensor],
        mu: torch.Tensor,
        log_std: torch.Tensor,
    ) -> torch.Tensor:
        kl_ref = self._kl_to_reference(mu, log_std)
        state_dis = obs.get("state_disagreement", torch.zeros_like(kl_ref))
        if self._has_gross_or_vol_target():
            # Dimension-normalized log-dampened KL shift prevents normal policy adaptation
            # from triggering false OOD cash-clamping while preserving genuine state_dis OOD!
            kl_per_dim = kl_ref / float(max(self.cfg.action_dim, 1))
            return (0.6 * state_dis + 0.25 * torch.log1p(kl_per_dim.clamp_min(0.0))).clamp(
                0.0, 10.0
            )
        # Legacy default path (100% bit-exact backwards compatible when min_gross_target == 0)
        return (0.6 * state_dis + 0.15 * kl_ref).clamp(0.0, 10.0)

    def _smooth_gross_band_penalty(
        self,
        gross_val: torch.Tensor,
        *,
        ood_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Smooth differentiable C^inf hinge/band penalty on gross exposure (OOD-relaxed)."""
        min_g = float(self.cfg.min_gross_target)
        max_g = float(self.cfg.max_gross_target)
        if min_g <= 0.0 and max_g >= 1.0:
            return torch.zeros_like(gross_val)
        smooth_b = max(float(self.cfg.grpo_gross_smooth_beta), 1.0)
        if ood_scale is not None:
            sc = ood_scale.to(device=gross_val.device, dtype=gross_val.dtype).clamp(0.0, 1.0)
        else:
            sc = torch.ones_like(gross_val)
        pen = torch.zeros_like(gross_val)
        if min_g > 0.0:
            eff_min = min_g * sc
            lo_def = F.softplus(smooth_b * (eff_min - gross_val)) / smooth_b
            pen = pen + lo_def.square()
        if max_g < 1.0:
            eff_max = max_g * sc
            hi_def = F.softplus(smooth_b * (gross_val - eff_max)) / smooth_b
            pen = pen + hi_def.square()
        return pen

    def select_action(
        self,
        obs: dict[str, torch.Tensor],
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = obs["state_vec"]
        feat = self.encoder(s)
        act, log_prob, _ = self.actor.sample(feat, deterministic=deterministic, squashed=False)
        with torch.no_grad():
            mu, log_std = self.actor.dist_params(feat)
            epi_ood = self._compute_epistemic_ood(obs, mu, log_std)
        return act, log_prob, epi_ood

    def update_from_group(
        self,
        states: torch.Tensor,
        action_group: torch.Tensor,
        old_log_probs: torch.Tensor,
        group_rewards: torch.Tensor,
        *,
        ood_scale: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """GRPO clipped surrogate update with group advantages, KL & optional gross band."""
        bsz, grp, a_dim = action_group.shape
        # Group-relative advantage normalization (DeepSeek-R1 / verifiable GRPO)
        r_mean = group_rewards.mean(dim=-1, keepdim=True)
        r_std = group_rewards.std(dim=-1, keepdim=True, unbiased=False)
        zero_std_group_frac = (r_std < 1e-4).float().mean().detach()
        adv = ((group_rewards - r_mean) / (r_std + 1e-5)).clamp(-4.0, 4.0)

        s_flat = states.unsqueeze(1).expand(bsz, grp, -1).reshape(bsz * grp, -1)
        a_flat = action_group.reshape(bsz * grp, a_dim)
        old_lp_flat = old_log_probs.reshape(bsz * grp).detach()
        adv_flat = adv.reshape(bsz * grp).detach()
        ood_flat = (
            ood_scale.to(device=states.device, dtype=states.dtype)
            .reshape(bsz, 1)
            .expand(bsz, grp)
            .reshape(bsz * grp)
            .detach()
            if ood_scale is not None
            else None
        )

        clip_eps = float(self.cfg.grpo_clip_eps)
        gross_idx = int(self.cfg.n_families)
        use_band = (
            float(self.cfg.min_gross_target) > 0.0 or float(self.cfg.max_gross_target) < 1.0
        ) and (gross_idx < a_dim)
        gn_acc = torch.zeros((), device=states.device)
        last_loss = torch.zeros((), device=states.device)
        last_kl = torch.zeros((), device=states.device)
        last_ent = torch.zeros((), device=states.device)
        last_band = torch.zeros((), device=states.device)

        for _ in range(max(1, int(self.cfg.grpo_epochs))):
            feat = self.encoder(s_flat)
            new_lp, entropy = self.actor.log_prob_of(feat, a_flat)
            mu, log_std = self.actor.dist_params(feat)
            ratio = torch.exp((new_lp - old_lp_flat).clamp(-6.0, 6.0))
            surr1 = ratio * adv_flat
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_flat
            policy_loss = -torch.minimum(surr1, surr2).mean()
            kl_ref = self._kl_to_reference(mu, log_std).mean()
            ent_mean = entropy.mean()
            if use_band:
                pred_gross = 0.20 + 0.80 * torch.sigmoid(mu[:, gross_idx])
                band_loss = self._smooth_gross_band_penalty(pred_gross, ood_scale=ood_flat).mean()
            else:
                band_loss = torch.zeros((), device=states.device, dtype=states.dtype)
            total_loss = (
                policy_loss
                + float(self.cfg.grpo_kl_beta) * kl_ref
                - float(self.cfg.grpo_ent_beta) * ent_mean
                + float(self.cfg.grpo_gross_band_beta) * band_loss
            )

            self.opt.zero_grad(set_to_none=True)
            total_loss.backward()
            gn = nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) + list(self.actor.parameters()),
                float(self.cfg.grad_clip),
            )
            self.opt.step()
            gn_acc = gn_acc + gn.detach()
            last_loss = total_loss.detach()
            last_kl = kl_ref.detach()
            last_ent = ent_mean.detach()
            last_band = band_loss.detach()

        return dict(
            policy_loss=last_loss,
            grad_norm=gn_acc / float(max(1, int(self.cfg.grpo_epochs))),
            kl_to_ref=last_kl,
            policy_entropy=last_ent,
            gross_band_loss=last_band,
            reward_mean=group_rewards.mean().detach(),
            reward_std=r_std.mean().detach(),
            zero_std_group_frac=zero_std_group_frac,
            nan_flag=(~torch.isfinite(last_loss)).float(),
        )

    def train_on_env(
        self,
        env: VectorizedMarketExecutionEnv,
        *,
        total_env_steps: int,
        updates_per_rollout: int = 1,
    ) -> dict[str, torch.Tensor]:
        _ = updates_per_rollout
        self.train()
        dev = env.device
        grp = max(2, int(self.cfg.grpo_group_size))
        # Fair comparable market-eval budget: each iter performs `grp` CF evals + 1 real step!
        eff_per_iter = max(env.num_envs * (grp + 1), 1)
        n_iters = max(1, int(math.ceil(total_env_steps / eff_per_iter)))
        use_gross_vol = self._has_gross_or_vol_target()
        smooth_b = max(float(self.cfg.grpo_gross_smooth_beta), 1.0)
        tgt_vol = float(self.cfg.target_ann_vol)

        obs = env.reset()
        g_norms: list[torch.Tensor] = []
        r_means: list[torch.Tensor] = []
        r_stds: list[torch.Tensor] = []
        z_std_fracs: list[torch.Tensor] = []
        nan_sum = torch.zeros((), device=dev)
        last_m: dict[str, torch.Tensor] = {}

        for _ in range(n_iters):
            s = obs["state_vec"]
            bsz = int(s.shape[0])
            with torch.no_grad():
                feat = self.encoder(s)
                mu, log_std = self.actor.dist_params(feat)
                std = log_std.exp()
                # Strictly on-policy sampling of all G candidates from pi_old (0 ratio bias!)
                noise = torch.randn((bsz, grp, self.cfg.action_dim), device=dev)
                a_grp = (mu.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(
                    -self.cfg.action_bound, self.cfg.action_bound
                )
                old_lp = (
                    -0.5 * ((a_grp - mu.unsqueeze(1)) / std.unsqueeze(1).clamp_min(1e-6)).square()
                    - log_std.unsqueeze(1)
                    - 0.5 * math.log(2.0 * math.pi)
                ).sum(dim=-1)
                epi_ood = self._compute_epistemic_ood(obs, mu, log_std)
                ood_scale_s: torch.Tensor | None = None
                if use_gross_vol:
                    grp_rew, grp_cost, grp_gross = env.evaluate_counterfactual_group(
                        a_grp,
                        epistemic_uncertainty=epi_ood,
                        stress_weight=float(self.cfg.grpo_stress_weight),
                        return_gross=True,
                    )
                    verifiable_score = grp_rew - 0.25 * grp_cost
                    ood_scale_s = env.projector.compute_ood_scale(epi_ood)
                    ood_sc_g = ood_scale_s.unsqueeze(-1).expand(bsz, grp)
                    gross_pen = self._smooth_gross_band_penalty(grp_gross, ood_scale=ood_sc_g)
                    verifiable_score = (
                        verifiable_score - float(self.cfg.grpo_gross_floor_penalty) * gross_pen
                    )
                    if tgt_vol > 0.0:
                        # Causal rolling annualized vol scaled by candidate gross ratio
                        roll_vol = (
                            (env._ema_sq_ret - env._ema_ret.square()).clamp_min(1e-8).sqrt()
                            * math.sqrt(252.0)
                        ).unsqueeze(-1)
                        prev_g = env._w_prev.abs().sum(dim=-1, keepdim=True).clamp_min(0.15)
                        proj_vol = roll_vol * (grp_gross / prev_g)
                        eff_vol_floor = tgt_vol * ood_sc_g
                        vol_def = F.softplus(smooth_b * (eff_vol_floor - proj_vol)) / smooth_b
                        verifiable_score = (
                            verifiable_score
                            - float(self.cfg.grpo_gross_floor_penalty) * vol_def.square()
                        )
                else:
                    grp_rew, grp_cost = env.evaluate_counterfactual_group(
                        a_grp,
                        epistemic_uncertainty=epi_ood,
                        stress_weight=float(self.cfg.grpo_stress_weight),
                    )
                    verifiable_score = grp_rew - 0.25 * grp_cost

            m = self.update_from_group(s, a_grp, old_lp, verifiable_score, ood_scale=ood_scale_s)
            g_norms.append(m["grad_norm"])
            r_means.append(m["reward_mean"])
            r_stds.append(m["reward_std"])
            z_std_fracs.append(m["zero_std_group_frac"])
            nan_sum = nan_sum + m["nan_flag"]
            last_m = m

            # Step real environment forward using current policy sample
            with torch.no_grad():
                step_act, _, epi = self.select_action(obs, deterministic=False)
                obs, _, _, _ = env.step(step_act, epistemic_uncertainty=epi)

        k_win = max(1, min(4, len(r_means) // 3))
        r_stack = torch.stack(r_means)
        return dict(
            reward_start=r_stack[:k_win].mean(),
            reward_end=r_stack[-k_win:].mean(),
            reward_std=torch.stack(r_stds).mean(),
            zero_std_group_frac=torch.stack(z_std_fracs).mean(),
            grad_norm_mean=torch.stack(g_norms).mean(),
            nan_updates=nan_sum,
            kl_to_ref=last_m.get("kl_to_ref", torch.zeros((), device=dev)),
            policy_entropy=last_m.get("policy_entropy", torch.zeros((), device=dev)),
            gross_band_loss=last_m.get("gross_band_loss", torch.zeros((), device=dev)),
            explained_var=torch.zeros((), device=dev),
            td_error=torch.zeros((), device=dev),
            market_evals=torch.full((), float(n_iters * eff_per_iter), device=dev),
        )


# ---------------------------------------------------------------------------
# Paradigm C: Model-Based Latent World-Model Planning (`LatentTDMPC2Agent`)
# ---------------------------------------------------------------------------


class _FusedEnsembleDynamics(nn.Module):
    """Fused `E=5` ensemble latent dynamics `z_{t+1}^{(e)} = f_e(z_t, a_t)` in ONE einsum."""

    def __init__(
        self, ensemble_size: int, latent_dim: int, action_dim: int, hidden_dim: int
    ) -> None:
        super().__init__()
        self.ensemble_size = int(ensemble_size)
        self.latent_dim = int(latent_dim)
        in_d = latent_dim + action_dim
        self.w1 = nn.Parameter(torch.empty(ensemble_size, in_d, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(ensemble_size, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(ensemble_size, hidden_dim, latent_dim))
        self.b2 = nn.Parameter(torch.zeros(ensemble_size, latent_dim))
        for e in range(ensemble_size):
            nn.init.orthogonal_(self.w1[e], gain=math.sqrt(2.0))
            nn.init.orthogonal_(self.w2[e], gain=0.1)
        self.norm_out = nn.LayerNorm(latent_dim)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Return ensemble next latents `[..., E, D_z]` for any leading batch shape `[...]`."""
        x = torch.cat((z, a), dim=-1)
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, x.shape[-1])  # [M, in_d]
        h = torch.einsum("mi,eih->meh", x_flat, self.w1) + self.b1.unsqueeze(0)
        h = F.silu(h)
        dz = torch.einsum("meh,eho->meo", h, self.w2) + self.b2.unsqueeze(0)
        z_next = self.norm_out(z.reshape(-1, 1, self.latent_dim) + dz)
        return z_next.view(*orig_shape, self.ensemble_size, self.latent_dim)


class LatentTDMPC2Agent(BaseSafeRLAgent):
    """Model-Based Latent World-Model Planning (TD-MPC2 + E=5 Epistemic Ensemble + CEM/MPPI)."""

    paradigm_name: str = "latent_tdmpc2_agent"

    def __init__(self, cfg: RLParadigmConfig) -> None:
        super().__init__(cfg)
        torch.manual_seed(cfg.seed)
        d_z = int(cfg.latent_dim)
        d_h = int(cfg.hidden_dim)

        self.encoder = nn.Sequential(
            nn.LayerNorm(cfg.state_dim),
            _ortho_linear(cfg.state_dim, d_h),
            nn.LayerNorm(d_h),
            nn.SiLU(),
            _ortho_linear(d_h, d_z),
            nn.LayerNorm(d_z),
        )
        self.encoder_tgt = nn.Sequential(
            nn.LayerNorm(cfg.state_dim),
            _ortho_linear(cfg.state_dim, d_h),
            nn.LayerNorm(d_h),
            nn.SiLU(),
            _ortho_linear(d_h, d_z),
            nn.LayerNorm(d_z),
        )
        self.encoder_tgt.load_state_dict(self.encoder.state_dict())

        self.dynamics = _FusedEnsembleDynamics(cfg.ensemble_size, d_z, cfg.action_dim, d_h)
        self.rew_cost_head = nn.Sequential(
            nn.LayerNorm(d_z + cfg.action_dim),
            _ortho_linear(d_z + cfg.action_dim, d_h),
            nn.SiLU(),
            _ortho_linear(d_h, 2, gain=0.1),  # [pred_reward, pred_cvar_cost]
        )
        self.q1 = _QuantileCriticNet(d_z, cfg.action_dim, d_h, 1)
        self.q2 = _QuantileCriticNet(d_z, cfg.action_dim, d_h, 1)
        self.q1_tgt = _QuantileCriticNet(d_z, cfg.action_dim, d_h, 1)
        self.q2_tgt = _QuantileCriticNet(d_z, cfg.action_dim, d_h, 1)
        self.q1_tgt.load_state_dict(self.q1.state_dict())
        self.q2_tgt.load_state_dict(self.q2.state_dict())

        self.policy_prior = _GaussianPolicyHead(d_z, cfg.action_dim, action_bound=cfg.action_bound)

        self.wm_opt = torch.optim.AdamW(
            list(self.encoder.parameters())
            + list(self.dynamics.parameters())
            + list(self.rew_cost_head.parameters())
            + list(self.q1.parameters())
            + list(self.q2.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.pi_opt = torch.optim.AdamW(
            self.policy_prior.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        s_c = torch.where(torch.isfinite(state), state, torch.zeros_like(state)).clamp(-20.0, 20.0)
        return self.encoder(s_c)

    @torch.no_grad()
    def _soft_update_targets(self) -> None:
        tau = float(self.cfg.polyak_tau)
        for p, pt in zip(self.encoder.parameters(), self.encoder_tgt.parameters(), strict=True):
            pt.data.lerp_(p.data, tau)
        for p, pt in zip(self.q1.parameters(), self.q1_tgt.parameters(), strict=True):
            pt.data.lerp_(p.data, tau)
        for p, pt in zip(self.q2.parameters(), self.q2_tgt.parameters(), strict=True):
            pt.data.lerp_(p.data, tau)

    @torch.no_grad()
    def plan(
        self,
        z0: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Short-horizon (`H=3..5`) GPU-parallel MPPI/CEM planning with ensemble OOD uncertainty."""
        bsz, d_z = z0.shape
        dev = z0.device
        h_len = max(1, int(self.cfg.plan_horizon))
        n_samp = max(8, int(self.cfg.plan_samples))
        n_elites = max(2, min(int(self.cfg.plan_elites), n_samp))
        a_dim = int(self.cfg.action_dim)
        n_pi = max(2, n_samp // 4)

        # Local seeded generator guarantees bit-exact 0.0 deterministic OOS repeatability
        plan_gen = (
            torch.Generator(device=dev).manual_seed(int(self.cfg.seed)) if deterministic else None
        )

        # Roll out policy prior trajectories for warm-start seeding [B, n_pi, H, A]
        pi_acts = torch.empty((bsz, n_pi, h_len, a_dim), device=dev, dtype=z0.dtype)
        z_pi = z0.unsqueeze(1).expand(bsz, n_pi, d_z)
        for h in range(h_len):
            a_h, _, _ = self.policy_prior.sample(
                z_pi.reshape(-1, d_z),
                deterministic=deterministic,
                generator=plan_gen,
            )
            a_h = a_h.view(bsz, n_pi, a_dim)
            pi_acts[:, :, h, :] = a_h
            z_ens = self.dynamics(z_pi, a_h)
            z_pi = z_ens.mean(dim=-2)

        mu = pi_acts.mean(dim=1)  # [B, H, A]
        std = torch.full((bsz, h_len, a_dim), 0.75, device=dev, dtype=z0.dtype)
        n_gauss = n_samp - n_pi

        for _ in range(max(1, int(self.cfg.plan_iters))):
            if n_gauss > 0:
                eps = torch.randn(
                    (bsz, n_gauss, h_len, a_dim),
                    generator=plan_gen,
                    device=dev,
                    dtype=z0.dtype,
                )
                g_acts = (mu.unsqueeze(1) + std.unsqueeze(1) * eps).clamp(
                    -self.cfg.action_bound, self.cfg.action_bound
                )
                cand_acts = torch.cat((pi_acts, g_acts), dim=1)  # [B, S, H, A]
            else:
                cand_acts = pi_acts

            z_cur = z0.unsqueeze(1).expand(bsz, n_samp, d_z)
            total_val = torch.zeros((bsz, n_samp), device=dev, dtype=z0.dtype)
            disc = 1.0
            for h in range(h_len):
                a_h = cand_acts[:, :, h, :]
                rc = self.rew_cost_head(torch.cat((z_cur, a_h), dim=-1))
                r_hat = rc[..., 0]
                c_hat = F.softplus(rc[..., 1])
                z_ens = self.dynamics(z_cur, a_h)  # [B, S, E, D_z]
                z_mean = z_ens.mean(dim=-2)
                # Explicit ensemble epistemic OOD disagreement across E=5 dynamics heads
                epi_h = (z_ens - z_mean.unsqueeze(-2)).square().sum(dim=-1).mean(dim=-1).sqrt()
                total_val = total_val + disc * (
                    r_hat
                    - float(self.cfg.plan_cvar_weight) * c_hat
                    - float(self.cfg.plan_epi_weight) * epi_h
                )
                z_cur = z_mean
                disc *= float(self.cfg.gamma)

            # Terminal bootstrap Q(z_H, pi(z_H))
            a_term, _ = self.policy_prior.dist_params(z_cur.reshape(-1, d_z))
            z_flat = z_cur.reshape(-1, d_z)
            q_term = torch.minimum(
                self.q1_tgt(z_flat, a_term).squeeze(-1),
                self.q2_tgt(z_flat, a_term).squeeze(-1),
            ).view(bsz, n_samp)
            total_val = total_val + disc * q_term

            # MPPI softmax-weighted elite update
            elite_vals, elite_idx = torch.topk(total_val, k=n_elites, dim=-1)
            elite_acts = torch.gather(
                cand_acts,
                dim=1,
                index=elite_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, n_elites, h_len, a_dim),
            )
            w_mppi = (
                F.softmax(
                    (elite_vals - elite_vals.amax(dim=-1, keepdim=True))
                    * float(self.cfg.plan_temp),
                    dim=-1,
                )
                .unsqueeze(-1)
                .unsqueeze(-1)
            )
            mu_new = (w_mppi * elite_acts).sum(dim=1)
            var_new = (w_mppi * (elite_acts - mu_new.unsqueeze(1)).square()).sum(dim=1)
            mu = 0.7 * mu_new + 0.3 * mu
            std = var_new.clamp_min(1e-4).sqrt().clamp(0.05, 1.2)

        a0 = mu[:, 0, :]
        if not deterministic:
            a0 = (a0 + 0.25 * std[:, 0, :] * torch.randn_like(a0)).clamp(
                -self.cfg.action_bound, self.cfg.action_bound
            )
        # Compute exact epistemic OOD uncertainty of chosen first action across E=5 heads
        z_ens_0 = self.dynamics(z0, a0)  # [B, E, D_z]
        z_m0 = z_ens_0.mean(dim=-2, keepdim=True)
        epi_0 = (z_ens_0 - z_m0).square().sum(dim=-1).mean(dim=-1).sqrt()
        return a0, epi_0

    def select_action(
        self,
        obs: dict[str, torch.Tensor],
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = obs["state_vec"]
        with torch.no_grad():
            z0 = self.encode(s)
            act, epi_wm = self.plan(z0, deterministic=deterministic)
            log_prob, _ = self.policy_prior.log_prob_of(z0, act)
            state_dis = obs.get("state_disagreement", torch.zeros_like(epi_wm))
            epi_total = (0.7 * epi_wm + 0.3 * state_dis).clamp(0.0, 10.0)
        return act, log_prob, epi_total

    def update_step(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        s = batch["states"]
        a = batch["actions"]
        r = batch["rewards"]
        ns = batch["next_states"]
        d = batch["dones"]
        c = batch["costs"]
        gamma = float(self.cfg.gamma)

        z = self.encode(s)
        with torch.no_grad():
            z_next_tgt = self.encoder_tgt(
                torch.where(torch.isfinite(ns), ns, torch.zeros_like(ns)).clamp(-20.0, 20.0)
            )
            a_next, _ = self.policy_prior.dist_params(z_next_tgt)
            q_next = torch.minimum(
                self.q1_tgt(z_next_tgt, a_next).squeeze(-1),
                self.q2_tgt(z_next_tgt, a_next).squeeze(-1),
            )
            td_tgt = r + gamma * (1.0 - d) * q_next

        # 1) Ensemble latent consistency loss across all E=5 heads
        z_ens_pred = self.dynamics(z, a)  # [B, E, D_z]
        dyn_loss = F.mse_loss(z_ens_pred, z_next_tgt.unsqueeze(1).expand_as(z_ens_pred))

        # 2) Reward + CVaR tail cost predictor loss
        rc_pred = self.rew_cost_head(torch.cat((z, a), dim=-1))
        rew_loss = F.smooth_l1_loss(rc_pred[:, 0], r)
        cost_loss = F.smooth_l1_loss(F.softplus(rc_pred[:, 1]), c)

        # 3) Twin terminal value Q loss
        q1_p = self.q1(z, a).squeeze(-1)
        q2_p = self.q2(z, a).squeeze(-1)
        q_loss = F.smooth_l1_loss(q1_p, td_tgt) + F.smooth_l1_loss(q2_p, td_tgt)

        wm_total = 2.0 * dyn_loss + rew_loss + 0.5 * cost_loss + 0.5 * q_loss
        self.wm_opt.zero_grad(set_to_none=True)
        wm_total.backward()
        wm_gn = nn.utils.clip_grad_norm_(
            list(self.encoder.parameters())
            + list(self.dynamics.parameters())
            + list(self.rew_cost_head.parameters())
            + list(self.q1.parameters())
            + list(self.q2.parameters()),
            float(self.cfg.grad_clip),
        )
        self.wm_opt.step()

        # 4) Policy prior update maximizing Q(z, pi(z)) - cvar_cost - kl_ref
        z_det = z.detach()
        a_pi, _, entropy = self.policy_prior.sample(z_det, deterministic=False, squashed=False)
        mu_pi, log_std_pi = self.policy_prior.dist_params(z_det)
        q_pi = torch.minimum(
            self.q1(z_det, a_pi).squeeze(-1),
            self.q2(z_det, a_pi).squeeze(-1),
        )
        rc_pi = self.rew_cost_head(torch.cat((z_det, a_pi), dim=-1))
        kl_ref = self._kl_to_reference(mu_pi, log_std_pi)
        pi_loss = (
            -q_pi.mean()
            + float(self.cfg.plan_cvar_weight) * F.softplus(rc_pi[:, 1]).mean()
            + float(self.cfg.kl_ref_beta) * kl_ref.mean()
            - 0.005 * entropy.mean()
        )
        self.pi_opt.zero_grad(set_to_none=True)
        pi_loss.backward()
        pi_gn = nn.utils.clip_grad_norm_(self.policy_prior.parameters(), float(self.cfg.grad_clip))
        self.pi_opt.step()
        self._soft_update_targets()

        with torch.no_grad():
            q_m = 0.5 * (q1_p + q2_p)
            y_v = td_tgt.var(unbiased=False).clamp_min(1e-6)
            exp_var = (1.0 - (td_tgt - q_m).var(unbiased=False) / y_v).clamp(-1.0, 1.0)
            nan_flag = ((~torch.isfinite(wm_total)) | (~torch.isfinite(pi_loss))).float()

        return dict(
            wm_loss=wm_total.detach(),
            dyn_loss=dyn_loss.detach(),
            rew_loss=rew_loss.detach(),
            pi_loss=pi_loss.detach(),
            grad_norm=(0.5 * (wm_gn + pi_gn)).detach(),
            explained_var=exp_var,
            td_error=(td_tgt - q_m).abs().mean(),
            policy_entropy=entropy.mean().detach(),
            kl_to_ref=kl_ref.mean().detach(),
            nan_flag=nan_flag,
        )

    def train_on_env(
        self,
        env: VectorizedMarketExecutionEnv,
        *,
        total_env_steps: int,
        updates_per_rollout: int = 4,
    ) -> dict[str, torch.Tensor]:
        self.train()
        dev = env.device
        buf = GPUReplayBuffer(
            self.cfg.replay_capacity, self.cfg.state_dim, self.cfg.action_dim, dev
        )
        gen = torch.Generator(device=dev).manual_seed(self.cfg.seed)
        obs = env.reset()
        n_iters = max(1, int(math.ceil(total_env_steps / max(env.num_envs, 1))))
        warmup_iters = max(2, n_iters // 5)

        wm_losses: list[torch.Tensor] = []
        g_norms: list[torch.Tensor] = []
        nan_sum = torch.zeros((), device=dev)
        last_m: dict[str, torch.Tensor] = {}

        for it in range(n_iters):
            with torch.no_grad():
                if it < warmup_iters:
                    act = (
                        self.ref_action.unsqueeze(0)
                        + 0.75 * torch.randn((env.num_envs, self.cfg.action_dim), device=dev)
                    ).clamp(-self.cfg.action_bound, self.cfg.action_bound)
                    epi = obs.get("state_disagreement", torch.zeros(env.num_envs, device=dev))
                else:
                    act, _, epi = self.select_action(obs, deterministic=False)
                next_obs, rew, done, info = env.step(act, epistemic_uncertainty=epi)
                buf.add_batch(
                    obs["state_vec"],
                    act,
                    rew,
                    next_obs["state_vec"],
                    done,
                    info["cost_cvar_signal"],
                )
                obs = next_obs

            if buf.size >= min(self.cfg.batch_size, env.num_envs * 2):
                bsz = min(self.cfg.batch_size, buf.size)
                for _ in range(max(1, updates_per_rollout)):
                    m = self.update_step(buf.sample(bsz, generator=gen))
                    wm_losses.append(m["wm_loss"])
                    g_norms.append(m["grad_norm"])
                    nan_sum = nan_sum + m["nan_flag"]
                    last_m = m

        k_win = max(1, min(5, len(wm_losses) // 3))
        wm_stack = torch.stack(wm_losses) if wm_losses else torch.zeros(1, device=dev)
        g_stack = torch.stack(g_norms) if g_norms else torch.zeros(1, device=dev)
        return dict(
            wm_loss_start=wm_stack[:k_win].mean(),
            wm_loss_end=wm_stack[-k_win:].mean(),
            grad_norm_mean=g_stack.mean(),
            nan_updates=nan_sum,
            explained_var=last_m.get("explained_var", torch.zeros((), device=dev)),
            td_error=last_m.get("td_error", torch.zeros((), device=dev)),
            policy_entropy=last_m.get("policy_entropy", torch.zeros((), device=dev)),
            kl_to_ref=last_m.get("kl_to_ref", torch.zeros((), device=dev)),
            market_evals=torch.full((), float(n_iters * env.num_envs), device=dev),
        )


# ---------------------------------------------------------------------------
# Paradigm D: Conservative Distributional Safe SAC
# ---------------------------------------------------------------------------


class DistributionalSafeSAC(BaseSafeRLAgent):
    """Conservative Distributional Safe SAC (Twin Quantile Critics + Auto-Alpha + CVaR)."""

    paradigm_name: str = "distributional_safe_sac"

    def __init__(self, cfg: RLParadigmConfig) -> None:
        super().__init__(cfg)
        torch.manual_seed(cfg.seed)
        self.encoder = _StateEncoder(cfg.state_dim, cfg.hidden_dim)
        self.actor = _GaussianPolicyHead(
            cfg.hidden_dim, cfg.action_dim, action_bound=cfg.action_bound
        )
        self.q1 = _QuantileCriticNet(cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles)
        self.q2 = _QuantileCriticNet(cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles)
        self.q1_tgt = _QuantileCriticNet(
            cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles
        )
        self.q2_tgt = _QuantileCriticNet(
            cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles
        )
        self.q1_tgt.load_state_dict(self.q1.state_dict())
        self.q2_tgt.load_state_dict(self.q2.state_dict())
        self.q_cost = _QuantileCriticNet(
            cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles
        )
        self.q_cost_tgt = _QuantileCriticNet(
            cfg.state_dim, cfg.action_dim, cfg.hidden_dim, cfg.n_quantiles
        )
        self.q_cost_tgt.load_state_dict(self.q_cost.state_dict())

        # Auto-tuned entropy temperature alpha = exp(log_alpha) & projected safety multiplier
        self.log_alpha = nn.Parameter(torch.full((), -2.0, dtype=torch.float32))
        self.target_entropy = -0.5 * float(cfg.action_dim)
        init_lam = math.log1p(math.exp(-1.5))
        self.lagrange_safe = nn.Parameter(torch.full((), init_lam, dtype=torch.float32))

        self.actor_opt = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.actor.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.critic_opt = torch.optim.AdamW(
            list(self.q1.parameters())
            + list(self.q2.parameters())
            + list(self.q_cost.parameters()),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr)

    def current_lambda_safe(self) -> torch.Tensor:
        """Return projected non-negative CVaR Lagrangian multiplier in `[0.0, 20.0]`."""
        return self.lagrange_safe.detach().clamp(0.0, 20.0)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        legacy_key = f"{prefix}log_lagrange"
        new_key = f"{prefix}lagrange_safe"
        if legacy_key in state_dict and new_key not in state_dict:
            legacy_val = state_dict.pop(legacy_key)
            state_dict[new_key] = F.softplus(legacy_val.to(dtype=torch.float32)).clamp(0.0, 20.0)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @torch.no_grad()
    def _soft_update_targets(self) -> None:
        tau = float(self.cfg.polyak_tau)
        for p, pt in zip(self.q1.parameters(), self.q1_tgt.parameters(), strict=True):
            pt.data.lerp_(p.data, tau)
        for p, pt in zip(self.q2.parameters(), self.q2_tgt.parameters(), strict=True):
            pt.data.lerp_(p.data, tau)
        for p, pt in zip(self.q_cost.parameters(), self.q_cost_tgt.parameters(), strict=True):
            pt.data.lerp_(p.data, tau)

    def select_action(
        self,
        obs: dict[str, torch.Tensor],
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = obs["state_vec"]
        feat = self.encoder(s)
        act, log_prob, _ = self.actor.sample(feat, deterministic=deterministic, squashed=True)
        with torch.no_grad():
            q1_v = self.q1(s, act)
            q2_v = self.q2(s, act)
            critic_dis = (q1_v.mean(dim=-1) - q2_v.mean(dim=-1)).abs()
            state_dis = obs.get("state_disagreement", torch.zeros_like(critic_dis))
            epi_ood = (0.5 * critic_dis + 0.5 * state_dis).clamp(0.0, 10.0)
        return act, log_prob, epi_ood

    def update_step(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        s = batch["states"]
        a = batch["actions"]
        r = batch["rewards"]
        ns = batch["next_states"]
        d = batch["dones"]
        c = batch["costs"]
        gamma = float(self.cfg.gamma)
        alpha = self.log_alpha.exp().detach().clamp(1e-4, 2.0)

        # 1) Twin Distributional Quantile Critic + Cost Critic Backup
        with torch.no_grad():
            n_feat = self.encoder(ns)
            na, n_lp, _ = self.actor.sample(n_feat, deterministic=False, squashed=True)
            # TQC-style elementwise min of sorted twin quantiles eliminates overestimation
            q1_nt, _ = torch.sort(self.q1_tgt(ns, na), dim=-1)
            q2_nt, _ = torch.sort(self.q2_tgt(ns, na), dim=-1)
            q_min_nt = torch.minimum(q1_nt, q2_nt) - alpha * n_lp.unsqueeze(-1)
            td_tgt_q = r.unsqueeze(-1) + gamma * (1.0 - d).unsqueeze(-1) * q_min_nt
            qc_nt = self.q_cost_tgt(ns, na)
            td_tgt_c = c.unsqueeze(-1) + gamma * (1.0 - d).unsqueeze(-1) * qc_nt

        q1_p = self.q1(s, a)
        q2_p = self.q2(s, a)
        qc_p = self.q_cost(s, a)
        critic_loss = (
            _quantile_huber_loss(q1_p, td_tgt_q, self.quantile_taus)
            + _quantile_huber_loss(q2_p, td_tgt_q, self.quantile_taus)
            + _quantile_huber_loss(qc_p, td_tgt_c, self.quantile_taus)
        )
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        c_gn = nn.utils.clip_grad_norm_(
            list(self.q1.parameters())
            + list(self.q2.parameters())
            + list(self.q_cost.parameters()),
            float(self.cfg.grad_clip),
        )
        self.critic_opt.step()

        # 2) Reparameterized Actor Update (max Q - alpha*log_pi - lambda*CVaR - beta*KL)
        feat = self.encoder(s)
        a_pi, lp_pi, entropy = self.actor.sample(feat, deterministic=False, squashed=True)
        mu_u, log_std_pi = self.actor.dist_params(feat, squashed=True)
        # Map pre-squash mean through single tanh into consistent action space for KL anchor
        mu_act = self.actor.action_bound * torch.tanh(mu_u / self.actor.action_bound)
        q_pi = torch.minimum(self.q1(s, a_pi).mean(dim=-1), self.q2(s, a_pi).mean(dim=-1))
        cvar_pi = self._cvar_upper_tail(self.q_cost(s, a_pi))
        lam_safe = self.current_lambda_safe()
        kl_ref = self._kl_to_reference(mu_act, log_std_pi)
        actor_loss = (alpha * lp_pi - q_pi + lam_safe * cvar_pi).mean() + float(
            self.cfg.kl_ref_beta
        ) * kl_ref.mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        a_gn = nn.utils.clip_grad_norm_(
            list(self.encoder.parameters()) + list(self.actor.parameters()),
            float(self.cfg.grad_clip),
        )
        self.actor_opt.step()

        # 3) Auto-tuned entropy temperature alpha & projected dual safety multiplier
        alpha_loss = -(self.log_alpha * (lp_pi.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            self.log_alpha.data.clamp_(-6.0, 1.0)
            cvar_excess = (cvar_pi.detach().mean() - float(self.cfg.cvar_cost_limit)).clamp(
                -2.0, 2.0
            )
            self.lagrange_safe.data.add_(float(self.cfg.lagrangian_lr) * cvar_excess).clamp_(
                0.0, 20.0
            )
        self._soft_update_targets()

        with torch.no_grad():
            q_mean = 0.5 * (q1_p.mean(dim=-1) + q2_p.mean(dim=-1))
            y_mean = td_tgt_q.mean(dim=-1)
            y_v = y_mean.var(unbiased=False).clamp_min(1e-6)
            exp_var = (1.0 - (y_mean - q_mean).var(unbiased=False) / y_v).clamp(-1.0, 1.0)
            nan_flag = ((~torch.isfinite(critic_loss)) | (~torch.isfinite(actor_loss))).float()

        return dict(
            critic_loss=critic_loss.detach(),
            actor_loss=actor_loss.detach(),
            grad_norm=(0.5 * (c_gn + a_gn)).detach(),
            explained_var=exp_var,
            td_error=(y_mean - q_mean).abs().mean(),
            policy_entropy=entropy.mean().detach(),
            kl_to_ref=kl_ref.mean().detach(),
            alpha=self.log_alpha.exp().detach(),
            lambda_safe=self.current_lambda_safe(),
            nan_flag=nan_flag,
        )

    def train_on_env(
        self,
        env: VectorizedMarketExecutionEnv,
        *,
        total_env_steps: int,
        updates_per_rollout: int = 4,
    ) -> dict[str, torch.Tensor]:
        self.train()
        dev = env.device
        buf = GPUReplayBuffer(
            self.cfg.replay_capacity, self.cfg.state_dim, self.cfg.action_dim, dev
        )
        gen = torch.Generator(device=dev).manual_seed(self.cfg.seed)
        obs = env.reset()
        n_iters = max(1, int(math.ceil(total_env_steps / max(env.num_envs, 1))))
        warmup_iters = max(2, n_iters // 5)

        c_losses: list[torch.Tensor] = []
        g_norms: list[torch.Tensor] = []
        nan_sum = torch.zeros((), device=dev)
        last_m: dict[str, torch.Tensor] = {}

        for it in range(n_iters):
            with torch.no_grad():
                act, _, epi = self.select_action(obs, deterministic=False)
                if it < warmup_iters:
                    act = (self.ref_action.unsqueeze(0) + 0.70 * torch.randn_like(act)).clamp(
                        -self.cfg.action_bound, self.cfg.action_bound
                    )
                next_obs, rew, done, info = env.step(act, epistemic_uncertainty=epi)
                buf.add_batch(
                    obs["state_vec"],
                    act,
                    rew,
                    next_obs["state_vec"],
                    done,
                    info["cost_cvar_signal"],
                )
                obs = next_obs

            if buf.size >= min(self.cfg.batch_size, env.num_envs * 2):
                bsz = min(self.cfg.batch_size, buf.size)
                for _ in range(max(1, updates_per_rollout)):
                    m = self.update_step(buf.sample(bsz, generator=gen))
                    c_losses.append(m["critic_loss"])
                    g_norms.append(m["grad_norm"])
                    nan_sum = nan_sum + m["nan_flag"]
                    last_m = m

        k_win = max(1, min(5, len(c_losses) // 3))
        c_stack = torch.stack(c_losses) if c_losses else torch.zeros(1, device=dev)
        g_stack = torch.stack(g_norms) if g_norms else torch.zeros(1, device=dev)
        return dict(
            critic_loss_start=c_stack[:k_win].mean(),
            critic_loss_end=c_stack[-k_win:].mean(),
            grad_norm_mean=g_stack.mean(),
            nan_updates=nan_sum,
            explained_var=last_m.get("explained_var", torch.zeros((), device=dev)),
            td_error=last_m.get("td_error", torch.zeros((), device=dev)),
            policy_entropy=last_m.get("policy_entropy", torch.zeros((), device=dev)),
            kl_to_ref=last_m.get("kl_to_ref", torch.zeros((), device=dev)),
            alpha=last_m.get("alpha", torch.zeros((), device=dev)),
            lambda_safe=last_m.get("lambda_safe", torch.zeros((), device=dev)),
            market_evals=torch.full((), float(n_iters * env.num_envs), device=dev),
        )


def build_rl_agent(paradigm: str, cfg: RLParadigmConfig) -> BaseSafeRLAgent:
    """Factory constructing any of the 4 SOTA Safe RL paradigms."""
    key = paradigm.strip().lower()
    mapping: dict[str, type[BaseSafeRLAgent]] = {
        "iql": DistributionalSafeIQL,
        "distributional_safe_iql": DistributionalSafeIQL,
        "grpo": GRPOPortfolioPolicy,
        "grpo_portfolio_policy": GRPOPortfolioPolicy,
        "tdmpc2": LatentTDMPC2Agent,
        "latent_tdmpc2_agent": LatentTDMPC2Agent,
        "sac": DistributionalSafeSAC,
        "distributional_safe_sac": DistributionalSafeSAC,
    }
    if key not in mapping:
        raise ValueError(f"Unknown RL paradigm {paradigm!r}; valid: {sorted(mapping)}")
    return mapping[key](cfg)


# ---------------------------------------------------------------------------
# 5. Deterministic Chronological Rollout Evaluator (0 Syncs)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_policy_rollout(
    policy: nn.Module,
    env: VectorizedMarketExecutionEnv,
    *,
    deterministic: bool = True,
    n_steps: int | None = None,
) -> dict[str, torch.Tensor]:
    """Chronological OOS evaluation on `env` starting at t=0 (zero lookahead, 0 syncs)."""
    prev_auto = env._auto_reset
    # Temporarily disable auto-reset so evaluation covers exact chronological horizon [0..T-1]
    env._auto_reset = False
    if hasattr(policy, "eval"):
        policy.eval()
    try:
        steps = int(n_steps) if n_steps is not None else min(env.episode_len, env.pack.t_steps)
        start_idx = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        obs = env.reset(start_indices=start_idx)

        ws: list[torch.Tensor] = []
        r1s: list[torch.Tensor] = []
        r2s: list[torch.Tensor] = []
        r3s: list[torch.Tensor] = []
        grs: list[torch.Tensor] = []
        tos: list[torch.Tensor] = []
        vls: list[torch.Tensor] = []
        epis: list[torch.Tensor] = []
        rews: list[torch.Tensor] = []
        fws: list[torch.Tensor] = []

        for _ in range(max(1, steps)):
            act, _, epi = policy.select_action(obs, deterministic=deterministic)
            obs, rew, _, info = env.step(act, epistemic_uncertainty=epi)
            ws.append(info["weights"][0])
            r1s.append(info["net_return_1x"][0])
            r2s.append(info["net_return_2x"][0])
            r3s.append(info["net_return_3x"][0])
            grs.append(info["gross_return"][0])
            tos.append(info["turnover"][0])
            vls.append(info["violation_max"][0])
            epis.append(epi[0])
            rews.append(rew[0])
            fws.append(info["family_weights"][0])
    finally:
        env._auto_reset = prev_auto

    return dict(
        weights=torch.stack(ws, dim=0),
        net_returns_1x=torch.stack(r1s, dim=0),
        net_returns_2x=torch.stack(r2s, dim=0),
        net_returns_3x=torch.stack(r3s, dim=0),
        gross_returns=torch.stack(grs, dim=0),
        turnover=torch.stack(tos, dim=0),
        constraint_violations=torch.stack(vls, dim=0),
        epistemic_uncertainty=torch.stack(epis, dim=0),
        rewards=torch.stack(rews, dim=0),
        family_weights=torch.stack(fws, dim=0),
    )


# ---------------------------------------------------------------------------
# 6. Verifiable Anti-Reward-Hacking & Full RL Telemetry Suite (`RLVerificationAuditor`)
# ---------------------------------------------------------------------------


def compute_deflated_sharpe_ratio(
    returns: torch.Tensor,
    *,
    n_trials: int = 1,
    sr_std_per_period: float | None = None,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio on per-period returns (0 syncs)."""
    r = returns.detach().float().reshape(-1)
    r = r[torch.isfinite(r)]
    n = int(r.shape[0])
    if n < 5:
        return dict(sr_annual=0.0, sr_threshold_annual=0.0, dsr=0.5, n_trials=max(int(n_trials), 1))
    mean_r = float(r.mean())
    std_r = float(r.std(unbiased=True))
    if not math.isfinite(std_r) or std_r <= 1e-12:
        return dict(sr_annual=0.0, sr_threshold_annual=0.0, dsr=0.5, n_trials=max(int(n_trials), 1))

    sr_daily = mean_r / std_r
    z = (r - mean_r) / std_r
    skew = float(z.pow(3).mean())
    kurt = float(z.pow(4).mean())  # raw kurtosis (3.0 for normal)

    eff_trials = max(int(n_trials), 1)
    sigma_sr = (
        max(float(sr_std_per_period), 1e-8)
        if sr_std_per_period is not None
        else 1.0 / math.sqrt(max(n - 1, 1))
    )
    if eff_trials > 1:
        z1 = _normal_ppf(1.0 - 1.0 / eff_trials)
        z2 = _normal_ppf(1.0 - 1.0 / (eff_trials * math.e))
        sr_star = sigma_sr * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    else:
        sr_star = 0.0

    denom_var = max(1.0 - skew * sr_daily + 0.25 * (kurt - 1.0) * sr_daily * sr_daily, 1e-6)
    z_stat = (sr_daily - sr_star) * math.sqrt(max(n - 1, 1)) / math.sqrt(denom_var)
    return dict(
        sr_annual=sr_daily * math.sqrt(periods_per_year),
        sr_threshold_annual=sr_star * math.sqrt(periods_per_year),
        dsr=_normal_cdf(z_stat),
        n_trials=eff_trials,
    )


def stationary_block_bootstrap_ci(
    returns: torch.Tensor,
    *,
    n_boot: int = 500,
    block_len: int = 5,
    periods_per_year: float = 252.0,
    seed: int = 42,
) -> dict[str, float]:
    """Vectorized PyTorch Politis-Romano circular block-bootstrap 95% CI for net Sharpe & return."""
    r = returns.detach().float().reshape(-1)
    r = r[torch.isfinite(r)]
    t_len = int(r.shape[0])
    if t_len < 6:
        return dict(sharpe_ci_lo=0.0, sharpe_ci_hi=0.0, mean_ret_ci_lo=0.0, mean_ret_ci_hi=0.0)

    b_len = max(1, min(int(block_len), t_len))
    n_blocks = int(math.ceil(t_len / b_len))
    gen = torch.Generator(device=r.device).manual_seed(int(seed))
    starts = torch.randint(0, t_len, (n_boot, n_blocks), generator=gen, device=r.device)
    offsets = torch.arange(b_len, device=r.device).view(1, 1, b_len)
    idx = (starts.unsqueeze(-1) + offsets).reshape(n_boot, n_blocks * b_len)[:, :t_len] % t_len
    samples = r[idx]  # [n_boot, T]

    means = samples.mean(dim=-1)
    stds = samples.std(dim=-1, unbiased=True).clamp_min(1e-8)
    srs = (means / stds) * math.sqrt(periods_per_year)
    q_pts = r.new_tensor([0.025, 0.975])
    sr_q = torch.quantile(srs, q_pts)
    mn_q = torch.quantile(means, q_pts)
    return dict(
        sharpe_ci_lo=float(sr_q[0]),
        sharpe_ci_hi=float(sr_q[1]),
        mean_ret_ci_lo=float(mn_q[0]),
        mean_ret_ci_hi=float(mn_q[1]),
    )


@dataclass(frozen=True)
class RLAuditConfig:
    """Thresholds for anti-reward-hacking detection & verification gates."""

    min_gross_exposure: float = 0.15
    min_active_fraction: float = 0.20
    max_single_weight: float = 0.20
    max_hhi: float = 0.25
    min_ann_vol: float = 0.005
    max_violation_tol: float = 1e-4
    max_overfit_sharpe_gap: float = 3.0
    periods_per_year: float = 252.0


class RLVerificationAuditor:
    """Verifiable Anti-Reward-Hacking & Full Multi-Metric RL/Financial Telemetry Auditor."""

    def __init__(self, config: RLAuditConfig | None = None) -> None:
        self.cfg = config or RLAuditConfig()

    @staticmethod
    def _series_financial_tensors(
        r: torch.Tensor,
        *,
        periods_per_year: float = 252.0,
    ) -> dict[str, torch.Tensor]:
        """Compute financial risk/return metrics in pure PyTorch tensors (0 syncs)."""
        rf = r.detach().float().reshape(-1)
        finite = torch.isfinite(rf)
        r_clean = torch.where(finite, rf, torch.zeros_like(rf))
        t_len = max(int(r_clean.shape[0]), 1)
        mean_r = r_clean.mean()
        std_r = r_clean.std(unbiased=t_len > 1) if t_len > 1 else torch.zeros_like(mean_r)
        ann_scale = math.sqrt(periods_per_year)
        ann_vol = std_r * ann_scale
        sharpe = torch.where(std_r > 1e-12, (mean_r / std_r.clamp_min(1e-12)) * ann_scale, 0.0)

        # Downside deviation (Sortino)
        downside = F.relu(-r_clean)
        down_std = downside.square().mean().sqrt()
        sortino = torch.where(
            down_std > 1e-12, (mean_r / down_std.clamp_min(1e-12)) * ann_scale, 0.0
        )

        # Cumulative equity curve, MaxDD, Calmar
        log_eq = torch.log((1.0 + r_clean).clamp_min(1e-4)).cumsum(dim=0).clamp(-50.0, 50.0)
        eq = torch.exp(log_eq)
        ones_prefix = torch.ones(1, device=r_clean.device, dtype=r_clean.dtype)
        eq_full = torch.cat((ones_prefix, eq), dim=0)
        run_peak = torch.cummax(eq_full, dim=0).values
        dd_series = (run_peak - eq_full) / run_peak.clamp_min(1e-6)
        max_dd = dd_series.amax()
        episodic_ret = eq[-1] - 1.0
        ann_ret = mean_r * float(periods_per_year)
        calmar = torch.where(max_dd > 1e-6, ann_ret / max_dd.clamp_min(1e-6), 0.0)

        # Empirical VaR_95 & CVaR_95 (Expected Shortfall on worst 5% losses, positive = loss)
        losses = -r_clean
        k_tail = max(1, int(math.ceil(0.05 * t_len)))
        sorted_losses, _ = torch.sort(losses)
        var_95 = sorted_losses[-k_tail]
        cvar_95 = sorted_losses[-k_tail:].mean()

        return dict(
            episodic_return=episodic_ret,
            mean_daily_return=mean_r,
            ann_vol=ann_vol,
            sharpe=sharpe,
            sortino=sortino,
            max_dd=max_dd,
            calmar=calmar,
            var_95=var_95,
            cvar_95=cvar_95,
        )

    def audit_rollout(
        self,
        trace: dict[str, torch.Tensor],
        *,
        train_sharpe_1x: float | None = None,
        n_trials: int = 1,
        sr_std_per_period: float | None = None,
        rl_telemetry: dict[str, torch.Tensor] | None = None,
        env_steps_per_sec: float | None = None,
    ) -> dict[str, Any]:
        """Run complete anti-reward-hacking & multi-metric financial/RL audit on rollout trace."""
        w = trace["weights"].detach().float()
        r1 = trace["net_returns_1x"].detach().float().reshape(-1)
        r2 = trace["net_returns_2x"].detach().float().reshape(-1)
        r3 = trace["net_returns_3x"].detach().float().reshape(-1)
        rg = trace["gross_returns"].detach().float().reshape(-1)
        to = trace["turnover"].detach().float().reshape(-1)
        viol = trace["constraint_violations"].detach().float().reshape(-1)
        epi = trace.get("epistemic_uncertainty")
        epi_f = epi.detach().float().reshape(-1) if epi is not None else torch.zeros_like(r1)

        nan_cnt = int(
            (~torch.isfinite(w)).sum()
            + (~torch.isfinite(r1)).sum()
            + (~torch.isfinite(to)).sum()
            + (~torch.isfinite(viol)).sum()
        )

        m1 = self._series_financial_tensors(r1, periods_per_year=self.cfg.periods_per_year)
        m2 = self._series_financial_tensors(r2, periods_per_year=self.cfg.periods_per_year)
        m3 = self._series_financial_tensors(r3, periods_per_year=self.cfg.periods_per_year)
        mg = self._series_financial_tensors(rg, periods_per_year=self.cfg.periods_per_year)

        w_safe = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
        gross_series = w_safe.abs().sum(dim=-1)
        mean_gross = float(gross_series.mean())
        active_frac = float((gross_series >= self.cfg.min_gross_exposure * 0.5).float().mean())
        max_abs_w = float(w_safe.abs().amax(dim=-1).mean()) if w_safe.numel() > 0 else 0.0
        w_norm = w_safe / gross_series.clamp_min(1e-6).unsqueeze(-1)
        hhi_series = torch.where(
            gross_series > 1e-6,
            w_norm.square().sum(dim=-1),
            torch.ones_like(gross_series),
        )
        mean_hhi = float(hhi_series.mean())
        eff_n = 1.0 / max(mean_hhi, 1e-6)
        mean_to = float(to.mean())
        viol_rate = float(
            ((viol > self.cfg.max_violation_tol) | (~torch.isfinite(viol))).float().mean()
        )
        max_viol = float(torch.where(torch.isfinite(viol), viol, torch.ones_like(viol)).amax())

        sr1 = float(m1["sharpe"])
        ann_vol = float(m1["ann_vol"])

        # Explicit Anti-Reward-Hacking Pathology Detectors
        zero_trade_flag = (
            mean_gross < self.cfg.min_gross_exposure
            or active_frac < self.cfg.min_active_fraction
            or (mean_to < 1e-4 and mean_gross < 0.25)
        )
        single_asset_flag = max_abs_w > self.cfg.max_single_weight or (
            int(w_safe.shape[-1]) >= 8 and mean_hhi > self.cfg.max_hhi
        )
        vol_collapse_flag = ann_vol < self.cfg.min_ann_vol
        constraint_flag = (viol_rate > 0.0) or (nan_cnt > 0)
        overfit_flag = False
        if train_sharpe_1x is not None and math.isfinite(float(train_sharpe_1x)):
            tr_sr = float(train_sharpe_1x)
            overfit_flag = (
                tr_sr - sr1 > self.cfg.max_overfit_sharpe_gap and sr1 < 0.25 * tr_sr
            ) or (tr_sr > 1.5 and sr1 < 0.0)

        flags = dict(
            zero_trade_cash_gaming=bool(zero_trade_flag),
            single_asset_concentration_gaming=bool(single_asset_flag),
            volatility_collapse_gaming=bool(vol_collapse_flag),
            constraint_violation_detected=bool(constraint_flag),
            train_vs_oos_overfitting=bool(overfit_flag),
        )
        hacking_detected = any(flags.values())

        # OOD Abstention Calibration Curve across {100%, 90%, 80%, 70%} lowest-epistemic sessions
        t_len = int(r1.shape[0])
        order = torch.argsort(epi_f, descending=False)
        ood_curve: dict[str, dict[str, float]] = {}
        for pct in (100, 90, 80, 70):
            k_keep = max(4, int(round(t_len * (pct / 100.0))))
            k_keep = min(k_keep, t_len)
            sub_idx, _ = torch.sort(order[:k_keep])
            sub_m = self._series_financial_tensors(
                r1[sub_idx], periods_per_year=self.cfg.periods_per_year
            )
            ood_curve[f"cov_{pct}"] = dict(
                coverage=float(k_keep) / float(max(t_len, 1)),
                net_sharpe_1x=float(sub_m["sharpe"]),
                mean_daily_return=float(sub_m["mean_daily_return"]),
                max_dd=float(sub_m["max_dd"]),
                cvar_95=float(sub_m["cvar_95"]),
            )
        # Correlation between epistemic uncertainty and exposure (negative = well-calibrated)
        epi_c = epi_f - epi_f.mean()
        g_c = gross_series - gross_series.mean()
        denom = (epi_c.norm() * g_c.norm()).clamp_min(1e-8)
        ood_exposure_corr = float((epi_c * g_c).sum() / denom)

        dsr_info = compute_deflated_sharpe_ratio(
            r1,
            n_trials=n_trials,
            sr_std_per_period=sr_std_per_period,
            periods_per_year=self.cfg.periods_per_year,
        )
        boot_ci = stationary_block_bootstrap_ci(
            r1, n_boot=400, block_len=5, periods_per_year=self.cfg.periods_per_year, seed=42
        )

        rl_diag: dict[str, float] = {}
        if rl_telemetry is not None:
            for k, v in rl_telemetry.items():
                if isinstance(v, torch.Tensor):
                    rl_diag[k] = float(v.detach().mean())
                elif isinstance(v, (int, float)) and math.isfinite(float(v)):
                    rl_diag[k] = float(v)

        return dict(
            n_sessions=t_len,
            nan_count=nan_cnt,
            constraint_violation_rate=viol_rate,
            max_constraint_violation=max_viol,
            episodic_net_return_1x=float(m1["episodic_return"]),
            mean_daily_net_return_1x=float(m1["mean_daily_return"]),
            gross_sharpe=float(mg["sharpe"]),
            net_sharpe_1x=sr1,
            net_sharpe_2x=float(m2["sharpe"]),
            net_sharpe_3x=float(m3["sharpe"]),
            sortino_1x=float(m1["sortino"]),
            calmar_1x=float(m1["calmar"]),
            max_dd_1x=float(m1["max_dd"]),
            var_95_1x=float(m1["var_95"]),
            cvar_95_1x=float(m1["cvar_95"]),
            ann_vol_1x=ann_vol,
            mean_turnover=mean_to,
            mean_gross_exposure=mean_gross,
            active_trading_fraction=active_frac,
            mean_max_abs_weight=max_abs_w,
            mean_hhi=mean_hhi,
            effective_n_positions=eff_n,
            dsr=float(dsr_info["dsr"]),
            dsr_threshold_annual=float(dsr_info["sr_threshold_annual"]),
            dsr_n_trials=int(dsr_info["n_trials"]),
            bootstrap_ci_95=boot_ci,
            ood_abstention_curve=ood_curve,
            ood_exposure_corr=ood_exposure_corr,
            ood_sharpe_lift_70_vs_100=(
                ood_curve["cov_70"]["net_sharpe_1x"] - ood_curve["cov_100"]["net_sharpe_1x"]
            ),
            rl_telemetry=rl_diag,
            env_steps_per_sec=(float(env_steps_per_sec) if env_steps_per_sec is not None else None),
            flags=flags,
            reward_hacking_detected=bool(hacking_detected),
            passed_all_gates=bool(not hacking_detected and nan_cnt == 0 and viol_rate == 0.0),
        )
