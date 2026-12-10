"""MARS-TITAN V12 Pareto SOTA Architecture, Multi-Task Surrogate Losses & FinanceFAMO.

Implements primary-source 2024-2026 SOTA breakthroughs in strict IEEE FP32
(zero lookahead, O(N*M*D) cross-sectional complexity, zero NaN tolerance):

1. `CausalMarketAwareFactorCascade`:
   - FactorGCL (arXiv:2502.05218) 3-stage cascading orthogonal residual hypergraph:
     Prior Sector/Market Hypergraph -> Soft Latent Hidden Hypergraph -> Idiosyncratic Alpha.
   - FinMamba (arXiv:2502.06707) causal market-state dynamic sparsification gate kappa_t
     + Graph Information Bottleneck (GIB) variance regularizer.
   - CrossLinear (KDD 2025, arXiv:2505.23116) learnable scalar-weighted exogenous injection
     robust to 50-100% missing macro/news channels.
2. `DecomposedFactorAlphaHead`:
   - Orthogonal total-return decomposition y_hat = mu_m + <B_i, f_m> + alpha_cs,
     keeping cross-sectional alpha_cs strictly zero-mean (100% invariant RankIC/Sharpe)
     while restoring market/factor drift for F1/Recall/MCC/Session-MAE/OOS-R2.
   - Heavy-tailed heteroscedastic Student-t noise head (sigma, nu) + non-crossing 9-quantile
     head (Chernozhukov monotone construction) + SNR-calibrated directional logit head.
3. `StrictFP32MultiTaskLosses`:
   - Point Huber + Market-Drift Huber/BCE + Cross-Sectional SoftRankIC & stratified
     LambdaRankIC (arXiv:2605.00501) + Pooled Multi-Session Soft-MCC (arXiv:2010.13454)
     + Symmetric Macro-Soft-F1 (arXiv:2108.10566) + Calibrated BCE + 9-Quantile Pinball
     + Student-t beta-NLL (beta=0.5, arXiv:2203.09168).
4. `FinanceFAMO`:
   - O(1) time/memory Fast Adaptive Multitask Optimization (NeurIPS 2023, arXiv:2306.03792)
     with strictly positive-shifted losses and EMA-damped log-loss updates for noisy daily panels.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

QUANTILE_LEVELS_9: tuple[float, ...] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
)


class CausalMarketAwareFactorCascade(nn.Module):
    """FactorGCL 3-stage orthogonal cascade + FinMamba market-state sparsity + CrossLinear exo."""

    def __init__(
        self,
        d_model: int,
        *,
        n_prior_factors: int = 8,
        n_hidden_hyperedges: int = 24,
        d_exo: int = 0,
        sparsity_tau: float = 0.65,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_prior = int(n_prior_factors)
        self.n_hidden = int(n_hidden_hyperedges)
        self.d_exo = int(d_exo)
        self.sparsity_tau = float(sparsity_tau)

        # Market-state dynamic sparsity controller (FinMamba-style, strictly causal per session)
        self.mkt_gate = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, max(32, d_model // 4)),
            nn.SiLU(),
            nn.Linear(max(32, d_model // 4), 1),
        )
        # Stage 1: Prior factor hypergraph (O(N * K_prior * D))
        self.prior_assign = nn.Linear(d_model, self.n_prior)
        self.prior_proj = nn.Linear(d_model, d_model, bias=False)
        # Stage 2: Residual soft hidden hypergraph (O(N * M_hidden * D))
        self.hidden_assign = nn.Linear(d_model, self.n_hidden)
        self.hidden_proj = nn.Linear(d_model, d_model, bias=False)
        # Stage 3: Idiosyncratic alpha refinement + GIB bottleneck projection
        self.alpha_norm = nn.LayerNorm(d_model)
        self.alpha_proj = nn.Linear(d_model, d_model)
        # CrossLinear weighted-sum exogenous macro/news injection
        if self.d_exo > 0:
            self.exo_proj = nn.Linear(self.d_exo, d_model)
            self.exo_logit = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        else:
            self.exo_proj = None
            self.register_parameter("exo_logit", None)

    @staticmethod
    def _soft_prune_weights(
        logits: torch.Tensor,
        mask: torch.Tensor,
        kappa: torch.Tensor,
    ) -> torch.Tensor:
        """Apply continuous FinMamba soft-sparsification over valid stocks only."""
        probs = F.softmax(logits, dim=-1)  # [..., N, M]
        # Threshold bottom-kappa mass smoothly to preserve FP32 gradients
        thresh = (kappa / float(logits.shape[-1])).unsqueeze(-1)
        pruned = F.relu(probs - thresh)
        denom = pruned.sum(dim=-1, keepdim=True)
        # Fall back smoothly to dense softmax if all entries pruned
        weights = torch.where(denom > 1e-6, pruned / denom.clamp_min(1e-6), probs)
        return weights * mask.unsqueeze(-1)

    def forward(
        self,
        h: torch.Tensor,
        mask: torch.Tensor | None = None,
        exo: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run 3-stage orthogonal factor cascade on `[N, D]` or `[B, N, D]` FP32 tensors."""
        squeeze_b = h.ndim == 2
        if squeeze_b:
            h_in = h.float().unsqueeze(0)
            m_in = (
                torch.ones((1, h.shape[0]), device=h.device, dtype=torch.float32)
                if mask is None
                else mask.float().unsqueeze(0)
            )
            exo_in = exo.float().unsqueeze(0) if exo is not None else None
        else:
            h_in = h.float()
            m_in = (
                torch.ones(h.shape[:2], device=h.device, dtype=torch.float32)
                if mask is None
                else mask.float()
            )
            exo_in = exo.float() if exo is not None else None

        # Optional CrossLinear weighted-sum exogenous fusion (never overwrites endogenous signal)
        if self.exo_proj is not None and exo_in is not None and self.exo_logit is not None:
            a_endo = torch.sigmoid(self.exo_logit)
            exo_h = self.exo_proj(torch.nan_to_num(exo_in, nan=0.0, posinf=0.0, neginf=0.0))
            if exo_h.ndim == 2:
                exo_h = exo_h.unsqueeze(1).expand_as(h_in)
            h_in = a_endo * h_in + (1.0 - a_endo) * exo_h

        denom = m_in.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B, 1]
        h_mean = (h_in * m_in.unsqueeze(-1)).sum(dim=1) / denom  # [B, D]
        h_var = (((h_in - h_mean.unsqueeze(1)) ** 2) * m_in.unsqueeze(-1)).sum(dim=1) / denom
        mkt_ctx = torch.cat([h_mean, torch.sqrt(h_var.clamp_min(1e-6))], dim=-1)  # [B, 2D]
        kappa = self.sparsity_tau * torch.sigmoid(self.mkt_gate(mkt_ctx))  # [B, 1]

        # Stage 1: Prior factor hypergraph e_p = W_p (W_p^T h / deg)
        w_p = self._soft_prune_weights(self.prior_assign(h_in), m_in, kappa)  # [B, N, K]
        deg_p = w_p.sum(dim=1, keepdim=True).clamp_min(1e-4)  # [B, 1, K]
        f_p = torch.bmm(w_p.transpose(1, 2), h_in) / deg_p.transpose(1, 2)  # [B, K, D]
        e_p = self.prior_proj(torch.bmm(w_p, f_p))  # [B, N, D]

        # Stage 2: Residual soft hidden hypergraph on (h - e_p)
        res_1 = h_in - e_p
        w_h = self._soft_prune_weights(self.hidden_assign(res_1), m_in, kappa)  # [B, N, M]
        deg_h = w_h.sum(dim=1, keepdim=True).clamp_min(1e-4)  # [B, 1, M]
        f_h = torch.bmm(w_h.transpose(1, 2), res_1) / deg_h.transpose(1, 2)  # [B, M, D]
        e_h = self.hidden_proj(torch.bmm(w_h, f_h))  # [B, N, D]

        # Stage 3: Idiosyncratic alpha residual
        res_2 = res_1 - e_h
        e_alpha = F.leaky_relu(self.alpha_proj(self.alpha_norm(res_2)), negative_slope=0.1)

        # Graph Information Bottleneck (GIB) variance penalty keeping factor embeddings compact
        if int(h_in.shape[1]) == 0:
            gib_loss = e_p.square().sum() * 0.0 + e_h.square().sum() * 0.0
        else:
            gib_loss = 0.5 * (e_p.square().mean() + e_h.square().mean())
        h_out = h_in + 0.5 * e_alpha
        if squeeze_b:
            return {
                "h_out": h_out.squeeze(0),
                "e_prior": e_p.squeeze(0),
                "e_hidden": e_h.squeeze(0),
                "e_alpha": e_alpha.squeeze(0),
                "kappa": kappa.squeeze(0),
                "gib_loss": gib_loss,
            }
        return {
            "h_out": h_out,
            "e_prior": e_p,
            "e_hidden": e_h,
            "e_alpha": e_alpha,
            "kappa": kappa,
            "gib_loss": gib_loss,
        }


class DecomposedFactorAlphaHead(nn.Module):
    """Orthogonal market-drift + factor-loading + zero-mean alpha + noise + 9Q + dir head."""

    def __init__(
        self,
        d_model: int,
        *,
        d_macro: int = 0,
        k_factors: int = 8,
        n_quantiles: int = 9,
        use_fisher_shrinkage: bool = True,
        pre_scale_align: bool = False,
        pre_proper_prob_head: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_macro = int(d_macro)
        self.k_factors = int(k_factors)
        self.n_quantiles = int(n_quantiles)
        self.use_fisher_shrinkage = bool(use_fisher_shrinkage)
        self.pre_scale_align = False
        self.pre_proper_prob_head = False

        pool_d = max(32, d_model // 2)
        self.mkt_pool = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, pool_d), nn.SiLU())
        mkt_in = 2 * pool_d + self.d_macro
        self.mu_head = nn.Sequential(nn.Linear(mkt_in, 64), nn.SiLU(), nn.Linear(64, 1))
        self.factor_head = nn.Sequential(
            nn.Linear(mkt_in, 64), nn.SiLU(), nn.Linear(64, self.k_factors)
        )
        self.beta_head = nn.Linear(d_model, self.k_factors)
        self.alpha_head = nn.Linear(d_model, 1)

        # Heavy-tailed heteroscedastic Student-t noise head (sigma, nu)
        self.log_scale_head = nn.Linear(d_model, 1)
        self.dof_head = nn.Linear(d_model, 1)
        self.p_noise_head = nn.Linear(d_model, 1)
        self.log_fisher_prior = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
        # Non-crossing 9-quantile head anchored around y_hat (or y_cal when pre_scale_align=True)
        self.q_head = nn.Linear(d_model, self.n_quantiles)
        # Dedicated SNR-calibrated directional logit head
        self.dir_res_head = nn.Linear(d_model, 1)
        self.snr_gain = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.dir_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # V14 zero-interference PRE calibration heads (default OFF for 100% V12.5 parity)
        self.register_parameter("g_cal", None)
        self.register_parameter("a_cal_raw", None)
        self.register_parameter("b_cal", None)
        if pre_scale_align or pre_proper_prob_head:
            self.enable_pre_calibration(
                pre_scale_align=bool(pre_scale_align),
                pre_proper_prob_head=bool(pre_proper_prob_head),
            )

    def enable_pre_calibration(
        self,
        *,
        pre_scale_align: bool = True,
        pre_proper_prob_head: bool = True,
    ) -> None:
        """Enable/disable V14 zero-interference detached PRE calibration scalar parameters."""
        dev = self.snr_gain.device
        init_sp_one = math.log(math.expm1(1.0))
        self.pre_scale_align = bool(pre_scale_align)
        if self.pre_scale_align:
            if self.g_cal is None:
                self.g_cal = nn.Parameter(
                    torch.tensor(init_sp_one, device=dev, dtype=torch.float32)
                )
        else:
            self.register_parameter("g_cal", None)

        self.pre_proper_prob_head = bool(pre_proper_prob_head)
        if self.pre_proper_prob_head:
            if self.a_cal_raw is None:
                self.a_cal_raw = nn.Parameter(
                    torch.tensor(init_sp_one, device=dev, dtype=torch.float32)
                )
            if self.b_cal is None:
                self.b_cal = nn.Parameter(torch.tensor(0.0, device=dev, dtype=torch.float32))
        else:
            self.register_parameter("a_cal_raw", None)
            self.register_parameter("b_cal", None)

    def effective_gamma_cal(self) -> torch.Tensor:
        if self.g_cal is None:
            return self.snr_gain.new_ones(())
        return F.softplus(self.g_cal).clamp(0.02, 2.0)

    def effective_prob_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.a_cal_raw is None or self.b_cal is None:
            return self.snr_gain.new_ones(()), self.snr_gain.new_zeros(())
        # Bounded monotone slope/intercept guarantee exported FP32 `prob_up` stays strictly
        # non-saturating (>5x FP32 ULP gap across ALL integer pairs in [-101, 101]) while keeping
        # identity `a_cal=1.0, b_cal=0.0` strictly interior with full calibration gradient.
        a_cal = F.softplus(self.a_cal_raw).clamp(0.05, 1.05)
        b_cal = 1.5 * torch.tanh(self.b_cal / 1.5)
        return a_cal, b_cal

    def apply_post_head_pre_calibration(
        self,
        out: dict[str, torch.Tensor],
        *,
        y_cs_override: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Re-apply detached scale & proper-prob calibration on post-head outputs (V12.6)."""
        res = dict(out)
        if y_cs_override is not None:
            res["y_cs"] = y_cs_override
        if self.pre_scale_align and self.g_cal is not None:
            mu_m = res["mu_m"]
            y_hat = res["y_hat"]
            mu_b = mu_m.unsqueeze(-1) if mu_m.ndim < y_hat.ndim else mu_m
            alpha_eff = y_cs_override if y_cs_override is not None else (y_hat - mu_b)
            res["y_cs"] = alpha_eff
            gamma_cal = self.effective_gamma_cal()
            alpha_cal = gamma_cal * alpha_eff.detach()
            y_cal = mu_b.detach() + alpha_cal
            if "_head_q_anchor" in res and "quantiles" in res:
                delta_q = (y_cal - y_hat - res["_head_q_anchor"]).detach().unsqueeze(-1)
                res["quantiles"] = res["quantiles"] + delta_q
            res["alpha_cal"] = alpha_cal
            res["y_cal"] = y_cal
            res["gamma_cal"] = gamma_cal.detach()
        if self.pre_proper_prob_head and self.a_cal_raw is not None and self.b_cal is not None:
            a_cal, b_cal = self.effective_prob_params()
            # Strictly increasing smooth compression on (-inf, +inf) + FP64 sigmoid prevents ties
            z_mon = 2.0 * torch.asinh(res["dir_logit"].detach() / 2.0)
            z_prob = a_cal * z_mon + b_cal
            res["z_prob"] = z_prob
            res["prob_up"] = torch.sigmoid(z_prob.to(dtype=torch.float64)).to(dtype=torch.float32)
        return res

    def forward(
        self,
        h: torch.Tensor,
        mask: torch.Tensor | None = None,
        macro_feat: torch.Tensor | None = None,
        *,
        detach_alpha_for_raw: float = 0.35,
    ) -> dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            return self._forward_fp32(
                h,
                mask=mask,
                macro_feat=macro_feat,
                detach_alpha_for_raw=detach_alpha_for_raw,
            )

    def _forward_fp32(
        self,
        h: torch.Tensor,
        mask: torch.Tensor | None = None,
        macro_feat: torch.Tensor | None = None,
        *,
        detach_alpha_for_raw: float = 0.35,
    ) -> dict[str, torch.Tensor]:
        squeeze_b = h.ndim == 2
        if squeeze_b:
            h_in = h.float().unsqueeze(0)
            m_in = (
                torch.ones((1, h.shape[0]), device=h.device, dtype=torch.float32)
                if mask is None
                else mask.float().unsqueeze(0)
            )
            mf_in = macro_feat.float().unsqueeze(0) if macro_feat is not None else None
        else:
            h_in = h.float()
            m_in = (
                torch.ones(h.shape[:2], device=h.device, dtype=torch.float32)
                if mask is None
                else mask.float()
            )
            mf_in = macro_feat.float() if macro_feat is not None else None

        denom = m_in.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B, 1]
        hp = self.mkt_pool(h_in)
        m_mean = (hp * m_in.unsqueeze(-1)).sum(dim=1) / denom
        m_var = (((hp - m_mean.unsqueeze(1)) ** 2) * m_in.unsqueeze(-1)).sum(dim=1) / denom
        m_ctx = torch.cat([m_mean, torch.sqrt(m_var.clamp_min(1e-6))], dim=-1)
        if mf_in is not None and self.d_macro > 0:
            if mf_in.ndim == 3:
                mf_pool = (mf_in * m_in.unsqueeze(-1)).sum(dim=1) / denom
            else:
                mf_pool = mf_in
            m_ctx = torch.cat([m_ctx, mf_pool], dim=-1)

        mu_m = self.mu_head(m_ctx)  # [B, 1]
        f_m = self.factor_head(m_ctx)  # [B, K]

        b_raw = self.beta_head(h_in)
        b_mean = (b_raw * m_in.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom.unsqueeze(-1)
        b_cs = b_raw - b_mean
        factor_term = (b_cs * f_m.unsqueeze(1)).sum(dim=-1)  # [B, N]

        sigma = F.softplus(self.log_scale_head(h_in).squeeze(-1)).clamp(min=1e-3, max=0.25)
        nu = (2.5 + F.softplus(self.dof_head(h_in).squeeze(-1))).clamp(min=2.5, max=30.0)

        a_raw = self.alpha_head(h_in).squeeze(-1)  # [B, N]
        a_mean = (a_raw * m_in).sum(dim=1, keepdim=True) / denom
        alpha_cs = a_raw - a_mean  # strictly zero-mean per session!

        p_noise = torch.sigmoid(self.p_noise_head(h_in).squeeze(-1))
        if self.use_fisher_shrinkage:
            # Exact Student-t Fisher Information Empirical-Bayes Noise Shrinkage:
            # I_t(mu; sigma, nu) = (nu + 1) / ((nu + 3) * sigma^2)
            fisher_info = (nu.detach() + 1.0) / (
                (nu.detach() + 3.0) * sigma.detach().square().clamp_min(1e-6)
            )
            prior_prec = F.softplus(self.log_fisher_prior).clamp(min=1.0, max=1e5)
            fisher_gain = fisher_info / (fisher_info + prior_prec)
            alpha_clean = alpha_cs * (0.5 + 0.5 * fisher_gain) * (1.0 - 0.30 * p_noise)
        else:
            alpha_clean = alpha_cs * (1.0 - 0.35 * p_noise)
        alpha_clean = alpha_clean - (alpha_clean * m_in).sum(dim=1, keepdim=True) / denom

        # Partially decouple raw-return gradient from cross-sectional alpha rank gradient
        alpha_blend = (
            float(detach_alpha_for_raw) * alpha_clean
            + (1.0 - float(detach_alpha_for_raw)) * alpha_clean.detach()
        )
        cs_signal = factor_term + alpha_blend
        y_hat = mu_m + cs_signal

        # Optional detached-direction scale alignment (0 trunk gradient, Delta RankIC == 0.0!).
        # Emits centered `alpha_cal = gamma_cal * cs_signal.detach()` BEFORE adding `mu_m` so
        # portfolio ranking NEVER suffers FP32 mantissa cancellation against large market drift.
        alpha_cal: torch.Tensor | None = None
        y_cal: torch.Tensor | None = None
        gamma_cal: torch.Tensor | None = None
        q_raw = self.q_head(h_in)
        mid = self.n_quantiles // 2
        if self.pre_scale_align and self.g_cal is not None:
            gamma_cal = self.effective_gamma_cal()
            alpha_cal = gamma_cal * cs_signal.detach()
            y_cal = mu_m.detach() + alpha_cal
            q_mid = y_cal.detach() + 0.05 * q_raw[..., mid]
        else:
            q_mid = y_hat + 0.1 * q_raw[..., mid]

        # Strictly non-crossing monotone quantiles around anchor
        up = torch.cumsum(F.softplus(q_raw[..., mid + 1 :]) * sigma.unsqueeze(-1), dim=-1)
        dn = torch.cumsum(F.softplus(q_raw[..., :mid].flip(-1)) * sigma.unsqueeze(-1), dim=-1).flip(
            -1
        )
        quantiles = torch.cat(
            [q_mid.unsqueeze(-1) - dn, q_mid.unsqueeze(-1), q_mid.unsqueeze(-1) + up], dim=-1
        )

        snr = y_hat / sigma.detach().clamp_min(2e-3)
        dir_logit = self.snr_gain * snr + self.dir_res_head(h_in).squeeze(-1) + self.dir_bias
        out = {
            "alpha_cs": alpha_clean,
            "y_cs": cs_signal,
            "mu_m": mu_m.squeeze(-1),
            "factor_term": factor_term,
            "y_hat": y_hat,
            "sigma": sigma,
            "nu": nu,
            "p_noise": p_noise,
            "quantiles": quantiles,
            "dir_logit": dir_logit,
        }
        if alpha_cal is not None and y_cal is not None and gamma_cal is not None:
            out["alpha_cal"] = alpha_cal
            out["y_cal"] = y_cal
            out["gamma_cal"] = gamma_cal.detach()
            out["_head_q_anchor"] = (y_cal - y_hat).detach()
        if self.pre_proper_prob_head and self.a_cal_raw is not None and self.b_cal is not None:
            a_cal, b_cal = self.effective_prob_params()
            # Strictly increasing smooth compression on (-inf, +inf) + FP64 sigmoid prevents ties
            z_mon = 2.0 * torch.asinh(dir_logit.detach() / 2.0)
            z_prob = a_cal * z_mon + b_cal
            out["z_prob"] = z_prob
            out["prob_up"] = torch.sigmoid(z_prob.to(dtype=torch.float64)).to(dtype=torch.float32)
        if squeeze_b:
            return {k: v.squeeze(0) for k, v in out.items()}
        return out


class StrictFP32MultiTaskLosses(nn.Module):
    """Positive-shifted strict-FP32 multi-task losses for FAMO (zero NaN/sqrt(0) hazard)."""

    def __init__(
        self,
        *,
        quantiles: tuple[float, ...] = QUANTILE_LEVELS_9,
        beta_nll: float = 0.5,
        huber_delta: float = 0.02,
        f1_beta: float = 1.0,
        lambda_rank_pairs: int = 128,
        eps: float = 1e-6,
        vol_equivariant_tail: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("taus", torch.tensor(quantiles, dtype=torch.float32))
        self.beta_nll = float(beta_nll)
        self.huber_delta = float(huber_delta)
        self.f1_beta = float(f1_beta)
        self.lambda_rank_pairs = int(lambda_rank_pairs)
        self.eps = float(eps)
        self.vol_equivariant_tail = bool(vol_equivariant_tail)

    _CORRUPT_RETURN_ABS_CAP: float = 5.0
    _VOL_REF_SCALE: float = 0.02
    _VOL_SCALE_MIN: float = 0.005
    _VOL_SCALE_MAX: float = 1.0
    _HUBER_EFF95_DELTA: float = 1.345

    def _masked_mean(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.float()
        return (x * m).sum() / m.sum().clamp_min(1.0)

    @staticmethod
    def _huber_standardized(
        pred: torch.Tensor,
        target: torch.Tensor,
        scale: torch.Tensor,
        *,
        delta_z: float = 1.345,
        ref_scale: float = 0.02,
    ) -> torch.Tensor:
        """Scale-equivariant Huber influence loss `ref_scale^2 * rho_delta((pred - y) / scale)`.

        Exact scale invariance holds over causal `scale in [0.005, 1.0]` (covering equities and
        extreme crypto regimes) while preserving exact unclipped realized returns for all tasks.
        """
        z = (pred - target).abs() / scale.clamp(min=0.005, max=1.0)
        rho = torch.where(
            z <= float(delta_z),
            0.5 * z * z,
            float(delta_z) * (z - 0.5 * float(delta_z)),
        )
        return (float(ref_scale) * float(ref_scale)) * rho

    def _resolve_vol_scale(
        self,
        y_shape: torch.Size,
        device: torch.device,
        sigma_vol: torch.Tensor | None,
    ) -> torch.Tensor:
        """Resolve strictly causal per-row volatility scale `s_i in [0.005, 1.0]`."""
        if sigma_vol is None:
            return torch.full(y_shape, self._VOL_REF_SCALE, device=device, dtype=torch.float32)
        sv = sigma_vol.to(device=device, dtype=torch.float32)
        if len(y_shape) == 2 and sv.ndim == 1 and int(sv.shape[0]) == int(y_shape[1]):
            sv = sv.unsqueeze(0).expand(y_shape)
        elif sv.shape != y_shape:
            if int(sv.numel()) == int(math.prod(y_shape)):
                sv = sv.reshape(y_shape)
            else:
                return torch.full(y_shape, self._VOL_REF_SCALE, device=device, dtype=torch.float32)
        sv_clean = torch.where(
            torch.isfinite(sv) & (sv > 0.0), sv, sv.new_full((), self._VOL_REF_SCALE)
        )
        return sv_clean.clamp(self._VOL_SCALE_MIN, self._VOL_SCALE_MAX)

    def _prepare_targets_and_scale(
        self,
        y_in: torch.Tensor,
        m_in: torch.Tensor,
        sigma_vol: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Prepare valid targets & optional causal scale without distorting valid tails.

        - `vol_equivariant_tail=False`: preserves exact legacy `V12.5` `[-0.15, 0.15]` clamp.
        - `vol_equivariant_tail=True`: masks out corrupt prints (`|y| > 5.0` or nonfinite) and
          retains the EXACT unclipped realized return `y` for ranking, pinball, Student-t NLL,
          classification, and calibration; robustifies ONLY the point loss via causal `scale`.
        """
        if not self.vol_equivariant_tail:
            y_num = torch.nan_to_num(y_in, nan=0.0, posinf=0.0, neginf=0.0)
            return y_num.clamp(-0.15, 0.15), m_in, None
        m_eff = m_in & torch.isfinite(y_in) & (y_in.abs() <= self._CORRUPT_RETURN_ABS_CAP)
        y_clean = torch.where(m_eff, y_in, torch.zeros_like(y_in))
        scale_row = self._resolve_vol_scale(y_in.shape, y_in.device, sigma_vol)
        return y_clean, m_eff, scale_row

    def point_huber_loss_per_row(
        self,
        pred: torch.Tensor,
        y_clean: torch.Tensor,
        sigma_vol: torch.Tensor | None = None,
        *,
        scale_row: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-row point Huber loss (legacy fixed-delta or vol-equivariant standardized)."""
        if not self.vol_equivariant_tail:
            return F.huber_loss(pred, y_clean, reduction="none", delta=self.huber_delta)
        sc = (
            scale_row
            if scale_row is not None
            else self._resolve_vol_scale(y_clean.shape, y_clean.device, sigma_vol)
        )
        return self._huber_standardized(
            pred,
            y_clean,
            sc,
            delta_z=self._HUBER_EFF95_DELTA,
            ref_scale=self._VOL_REF_SCALE,
        )

    def student_t_beta_nll(
        self,
        y: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        nu: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # Overflow-proof strict-FP32 Student-t beta-NLL:
        # 1. Replace masked inputs BEFORE arithmetic so masked NaN/Inf NEVER leak `0*NaN` into grad.
        # 2. Gate `|diff_half| > 1e4 * denom_half` BEFORE dividing so `z = diff_half / denom_half`
        #    never overflows FP32 to ±Inf even at `y=±2e38, mu=∓2e38, sigma=nu=1e-3`.
        # 3. Compute `log(1 + z^2) == softplus(2 * (log|diff_half| - log(denom_half)))` on the tail.
        mb = mask if mask.dtype == torch.bool else (torch.isfinite(mask) & (mask > 0.5))
        y_m = torch.where(mb, y, torch.zeros_like(y))
        mu_m = torch.where(mb, mu, torch.zeros_like(mu))
        sig_m = torch.where(mb, sigma, torch.ones_like(sigma))
        nu_m = torch.where(mb, nu, torch.ones_like(nu))

        nu_s = nu_m.clamp(min=1e-3, max=1e6)
        sig_s = sig_m.clamp(min=1e-3, max=1e6)
        diff_half = 0.5 * y_m - 0.5 * mu_m
        denom_half = 0.5 * sig_s * torch.sqrt(nu_s)
        abs_dh = diff_half.abs()
        is_big = abs_dh.detach() > (1e4 * denom_half.detach())
        dh_small = torch.where(is_big, torch.zeros_like(diff_half), diff_half)
        z_small = dh_small / denom_half
        abs_dh_big = torch.where(is_big, abs_dh, torch.ones_like(abs_dh))
        log_abs_z_big = torch.log(abs_dh_big) - torch.log(denom_half)
        log1p_z2 = torch.where(
            is_big,
            F.softplus(2.0 * log_abs_z_big),
            torch.log1p(z_small * z_small),
        )
        nll = (
            torch.log(sig_m.clamp_min(1e-6))
            + 0.5 * (nu_s + 1.0) * log1p_z2
            + torch.lgamma(0.5 * nu_s)
            - torch.lgamma(0.5 * (nu_s + 1.0))
            + 0.5 * torch.log(nu_s * math.pi)
        )
        nll_pos = (nll + 8.0).clamp_min(self.eps)
        w = sig_s.detach() ** (2.0 * self.beta_nll)
        return self._masked_mean(torch.where(mb, w * nll_pos, torch.zeros_like(nll_pos)), mb)

    def soft_and_lambda_rankic_loss(
        self,
        alpha_cs: torch.Tensor,
        y_raw: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync O(N log N) tie-averaged midrank + permutation-invariant LambdaRankIC loss."""
        b_sz = int(y_raw.shape[0])
        n_tot = int(y_raw.shape[1])
        dev = y_raw.device
        one = y_raw.new_ones(())
        if b_sz == 0 or n_tot < 8:
            return one

        k_tail = min(self.lambda_rank_pairs, n_tot // 2)
        slot_idx = torch.arange(k_tail, device=dev, dtype=torch.long) if k_tail >= 4 else None
        loss_sum = y_raw.new_zeros(())
        active_cnt = y_raw.new_zeros(())

        for b in range(b_sz):
            mb = mask[b].bool()
            mf = mb.to(dtype=torch.float32)
            n_ok_f = mf.sum()
            has_enough = n_ok_f >= 8.0
            denom_n = n_ok_f.clamp_min(1.0)

            yb_orig = y_raw[b]
            ab_orig = alpha_cs[b]
            pos_inf = yb_orig.new_full(yb_orig.shape, float("inf"))

            # Push masked entries to +inf so valid rows occupy exact indices [0 .. n_ok-1]!
            yb_pos = torch.where(mb, yb_orig, pos_inf)
            ab_det = torch.where(mb, ab_orig.detach(), 0.0)

            ord_tie = torch.argsort(-ab_det)
            yb_sorted, ord_y_lo = torch.sort(yb_pos[ord_tie], stable=True)
            lo_order = ord_tie[ord_y_lo]

            left = torch.searchsorted(yb_sorted, yb_pos, side="left")
            right = torch.searchsorted(yb_sorted, yb_pos, side="right") - 1
            ranks_raw = 0.5 * (left.to(dtype=torch.float32) + right.to(dtype=torch.float32))
            ranks = torch.where(mb, ranks_raw, 0.0)

            r_mean = ranks.sum() / denom_n
            r_c = torch.where(mb, ranks - r_mean, 0.0)
            r_std = torch.sqrt(((r_c * r_c).sum() / denom_n).clamp_min(self.eps * self.eps))
            ranks_n = torch.where(mb, r_c / r_std, 0.0)

            # Overflow-proof midpoint-shifted normalization + detached smooth variance gate:
            # Preserves exact scale-invariant RankIC & radial-orthogonal gradients down to 1 bps
            # (`<0.25%` at 1 bps, `<0.01%` at 5 bps) while zeroing constant-pred grad spikes!
            a_clean = torch.where(mb, ab_orig, 0.0)
            a_pos_inf = a_clean.new_full(a_clean.shape, float("inf"))
            a_neg_inf = a_clean.new_full(a_clean.shape, float("-inf"))
            a_min_r = torch.where(mb, a_clean.detach(), a_pos_inf).amin()
            a_max_r = torch.where(mb, a_clean.detach(), a_neg_inf).amax()
            a_mid = torch.where(
                has_enough & torch.isfinite(a_min_r) & torch.isfinite(a_max_r),
                0.5 * a_min_r + 0.5 * a_max_r,
                a_clean.new_zeros(()),
            )
            a_sh = torch.where(mb, a_clean - a_mid, 0.0)
            s_a = a_sh.detach().abs().amax()
            s_a_safe = torch.where(s_a > 1e4, s_a, torch.ones_like(s_a))
            a_u = a_sh / s_a_safe
            a_mean_u = a_u.sum() / denom_n
            a_c_u = torch.where(mb, a_u - a_mean_u, 0.0)
            var_a_u = (a_c_u * a_c_u).sum() / denom_n
            eps_std_u = (1e-6 / s_a_safe).clamp_min(1e-18)
            tau_var_u = (5e-6 / s_a_safe).clamp_min(1e-17)
            a_std_u = torch.sqrt(var_a_u + eps_std_u * eps_std_u)
            var_gate = (var_a_u / (var_a_u + tau_var_u * tau_var_u)).detach()
            ab_n = torch.where(mb, (a_c_u / a_std_u) * var_gate, 0.0)

            corr = (ab_n * ranks_n).sum() / denom_n
            l_corr = 1.0 - corr

            if k_tail >= 4 and slot_idx is not None:
                # Valid-only top/bottom tail slicing: `lo_order[0..n_ok-1]` holds ONLY valid rows,
                # so top-tail `[n_ok - k_eff .. n_ok - 1]` is 100% invariant to masked padding!
                n_ok_l = n_ok_f.long()
                half_ok = torch.div(n_ok_l, 2, rounding_mode="floor")
                k_eff = half_ok.clamp_max(k_tail)
                slot_ok = (half_ok >= 4) & (slot_idx < k_eff)
                lo_idx = lo_order[slot_idx]
                hi_pos = (n_ok_l - k_eff + slot_idx).clamp(0, n_tot - 1)
                hi_idx = lo_order[hi_pos]
                strict_pair = (
                    slot_ok & mb[hi_idx] & mb[lo_idx] & (yb_orig[hi_idx] > yb_orig[lo_idx])
                )
                n_strict = strict_pair.to(dtype=torch.float32).sum()
                diff_s = ab_n[hi_idx] - ab_n[lo_idx]
                w_rank = (ranks[hi_idx] - ranks[lo_idx]) / (n_ok_f - 1.0).clamp_min(1.0)
                pair_terms = torch.where(strict_pair, w_rank * F.softplus(-1.5 * diff_s), 0.0)
                l_pair = pair_terms.sum() / n_strict.clamp_min(1.0)
                l_b = torch.where(n_strict > 0.0, 0.75 * l_corr + 0.25 * l_pair, l_corr)
            else:
                l_b = l_corr

            loss_sum = loss_sum + torch.where(has_enough, l_b, 0.0)
            active_cnt = active_cnt + has_enough.to(dtype=torch.float32)

        return torch.where(active_cnt > 0.0, loss_sum / active_cnt.clamp_min(1.0), one).clamp_min(
            self.eps
        )

    def pooled_soft_mcc_and_macro_f1(
        self,
        dir_logit: torch.Tensor,
        y_raw: torch.Tensor,
        sigma: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-sync pooled inverse-vol weighted Soft-MCC, Macro-Soft-F1 and Calibrated BCE."""
        m = mask.bool()
        mf = m.to(dtype=torch.float32)
        n_ok = mf.sum()
        has_enough = n_ok >= 4.0
        one = y_raw.new_ones(())

        z = torch.where(m, dir_logit, 0.0)
        y_bin = torch.where(m, (y_raw > 0.0).float(), 0.0)
        inv_raw = torch.where(m, 1.0 / sigma.detach().clamp_min(5e-3), 0.0)
        inv_mean = (inv_raw.sum() / n_ok.clamp_min(1.0)).clamp_min(self.eps)
        inv_vol = torch.where(m, (inv_raw / inv_mean).clamp(0.25, 3.0), 0.0)

        p = torch.sigmoid(self.f1_beta * z)
        tp = (inv_vol * p * y_bin).sum()
        fp = (inv_vol * p * (1.0 - y_bin)).sum()
        fn = (inv_vol * (1.0 - p) * y_bin).sum()
        tn = (inv_vol * (1.0 - p) * (1.0 - y_bin)).sum()

        num = tp * tn - fp * fn
        den = torch.sqrt(
            (tp + fp + self.eps)
            * (tp + fn + self.eps)
            * (tn + fp + self.eps)
            * (tn + fn + self.eps)
        )
        loss_mcc = torch.where(has_enough, (1.0 - num / den).clamp_min(self.eps), one)
        f1_pos = (2.0 * tp + self.eps) / (2.0 * tp + fp + fn + self.eps)
        f1_neg = (2.0 * tn + self.eps) / (2.0 * tn + fn + fp + self.eps)
        loss_f1 = torch.where(has_enough, (1.0 - 0.5 * (f1_pos + f1_neg)).clamp_min(self.eps), one)
        bce_el = F.binary_cross_entropy_with_logits(z, y_bin, reduction="none")
        bce_val = ((bce_el * inv_vol).sum() / n_ok.clamp_min(1.0)).clamp_min(self.eps)
        loss_bce = torch.where(has_enough, bce_val, one)
        return loss_mcc, loss_f1, loss_bce

    def forward(
        self,
        out: dict[str, torch.Tensor],
        y_raw: torch.Tensor,
        mask: torch.Tensor | None = None,
        sigma_vol: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return 6 strictly positive FP32 task losses for FinanceFAMO."""
        squeeze_b = y_raw.ndim == 1
        y_in = y_raw.float().unsqueeze(0) if squeeze_b else y_raw.float()
        if mask is None:
            m_in = torch.isfinite(y_in)
        else:
            m_in = (mask.bool().unsqueeze(0) if squeeze_b else mask.bool()) & torch.isfinite(y_in)
        o_in = {
            k: (v.unsqueeze(0) if (squeeze_b and v.ndim in (0, 1, 2)) else v)
            for k, v in out.items()
        }
        y_clean, m_eff, scale_row = self._prepare_targets_and_scale(y_in, m_in, sigma_vol)
        mf = m_eff.float()
        sess_cnt = mf.sum(dim=1)
        sess_valid = sess_cnt > 0.0
        mu_true = (y_clean * mf).sum(dim=1) / sess_cnt.clamp_min(1.0)

        huber_el = self.point_huber_loss_per_row(o_in["y_hat"], y_clean, scale_row=scale_row)
        l_huber = self._masked_mean(huber_el, m_eff)
        mu_m = o_in["mu_m"].reshape(-1)
        l_mkt_el = F.huber_loss(
            mu_m, mu_true, delta=0.01, reduction="none"
        ) + 0.05 * F.binary_cross_entropy_with_logits(
            mu_m / 0.01, (mu_true > 0.0).float(), reduction="none"
        )
        l_mkt = torch.where(sess_valid, l_mkt_el, 0.0).sum() / sess_valid.float().sum().clamp_min(
            1.0
        )
        l_rank = self.soft_and_lambda_rankic_loss(o_in["alpha_cs"], y_clean, m_eff)
        l_mcc, l_f1, l_bce = self.pooled_soft_mcc_and_macro_f1(
            o_in["dir_logit"], y_clean, o_in["sigma"], m_eff
        )
        err = y_clean.unsqueeze(-1) - o_in["quantiles"]
        pinball = torch.maximum(self.taus * err, (self.taus - 1.0) * err).mean(dim=-1)
        l_pinball = self._masked_mean(pinball, m_eff)
        l_bnll = self.student_t_beta_nll(y_clean, o_in["y_hat"], o_in["sigma"], o_in["nu"], m_eff)

        return torch.stack(
            [
                (l_huber + l_mkt).clamp_min(self.eps),
                l_rank.clamp_min(self.eps),
                (0.60 * l_mcc + 0.40 * l_bce).clamp_min(self.eps),
                l_f1.clamp_min(self.eps),
                l_pinball.clamp_min(self.eps),
                l_bnll.clamp_min(self.eps),
            ]
        )

    def pre_calibration_losses(
        self,
        out: dict[str, torch.Tensor],
        y_raw: torch.Tensor,
        mask: torch.Tensor | None = None,
        sigma_vol: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute detached zero-interference PRE calibration losses OUTSIDE FinanceFAMO."""
        squeeze_b = y_raw.ndim == 1
        y_in = y_raw.float().unsqueeze(0) if squeeze_b else y_raw.float()
        if mask is None:
            m_in = torch.isfinite(y_in)
        else:
            m_in = (mask.bool().unsqueeze(0) if squeeze_b else mask.bool()) & torch.isfinite(y_in)
        y_clean, m_eff, _ = self._prepare_targets_and_scale(y_in, m_in, sigma_vol)
        zero = y_clean.new_zeros(())

        l_scale = zero
        if "y_cal" in out:
            y_cal = out["y_cal"].float()
            if squeeze_b and y_cal.ndim == 1:
                y_cal = y_cal.unsqueeze(0)
            l_scale = self._masked_mean(
                F.huber_loss(y_cal, y_clean, reduction="none", delta=0.05),
                m_eff,
            )

        l_prob = zero
        if "z_prob" in out:
            z_prob = out["z_prob"].float()
            if squeeze_b and z_prob.ndim == 1:
                z_prob = z_prob.unsqueeze(0)
            y_bin = (y_clean > 0.0).float()
            bce = F.binary_cross_entropy_with_logits(z_prob, y_bin, reduction="none")
            brier = (torch.sigmoid(z_prob) - y_bin).square()
            l_prob = self._masked_mean(0.5 * bce + 0.5 * brier, m_eff)

        return {"scale_loss": l_scale, "prob_loss": l_prob, "total": l_scale + l_prob}


class FinanceFAMO:
    """O(1) EMA-stabilized Fast Adaptive Multitask Optimization (NeurIPS 2023)."""

    def __init__(
        self,
        n_tasks: int,
        device: torch.device,
        *,
        lr: float = 0.015,
        gamma: float = 0.01,
        ema_decay: float = 0.90,
        eps: float = 1e-6,
        min_weight_floor: float = 0.0,
        normalize_scale: bool = False,
        scale_ema_decay: float = 0.95,
    ) -> None:
        self.n_tasks = int(n_tasks)
        self.xi = torch.zeros(self.n_tasks, device=device, dtype=torch.float32, requires_grad=True)
        self.opt = torch.optim.Adam([self.xi], lr=float(lr), weight_decay=float(gamma))
        self.ema_decay = float(ema_decay)
        self.eps = float(eps)
        self.min_weight_floor = float(min_weight_floor)
        self.normalize_scale = bool(normalize_scale)
        self.scale_ema_decay = float(scale_ema_decay)
        if not (0.0 <= self.min_weight_floor <= 1.0 / max(1, self.n_tasks)):
            raise ValueError(
                f"min_weight_floor must be in [0, 1/{self.n_tasks}]; got {min_weight_floor}"
            )
        self.prev_ema_log: torch.Tensor | None = None
        self.min_losses = torch.zeros(self.n_tasks, device=device, dtype=torch.float32)
        self.ema_scale: torch.Tensor | None = None

    def task_weights(self) -> torch.Tensor:
        z = F.softmax(self.xi.detach(), dim=0)
        if self.min_weight_floor > 0.0:
            rem = 1.0 - self.min_weight_floor * float(self.n_tasks)
            z = self.min_weight_floor + rem * z
        return z

    def _causal_scale(self, shifted: torch.Tensor) -> torch.Tensor:
        if not self.normalize_scale:
            return torch.ones_like(shifted)
        if self.ema_scale is None:
            return shifted.detach().clamp_min(1e-4)
        return (
            self.ema_scale.detach().to(device=shifted.device, dtype=shifted.dtype).clamp_min(1e-4)
        )

    def effective_weights(self, losses: torch.Tensor) -> torch.Tensor:
        """Return exact detached gradient weights `d(combine_losses)/d(losses)` (0 autograd)."""
        z = self.task_weights().to(device=losses.device, dtype=losses.dtype)
        if self.normalize_scale:
            # Convex scale-safe Pareto weighting (`sum(z) == 1.0`): task weights `z` adapt via
            # scale-invariant log-progress in `update_logits`, while combining linearly so small
            # homogeneous-degree-1 losses (e.g. CRPS ~0.02 with O(1) pinball gradient) NEVER suffer
            # `1/L_crps = 50x..200x` gradient explosion or 75:1 starvation of RankIC/DFL!
            return z
        ml = self.min_losses.to(device=losses.device, dtype=losses.dtype)
        l_det = losses.detach()
        anchor = torch.where(l_det <= ml, l_det - 1.0, ml)
        shifted = (l_det - anchor + self.eps).clamp_min(self.eps)
        c = 1.0 / (z / shifted).sum().clamp_min(self.eps)
        return (c * z) / shifted

    def combine_losses(self, losses: torch.Tensor) -> torch.Tensor:
        z = self.task_weights().to(device=losses.device, dtype=losses.dtype)
        if self.normalize_scale:
            # Convex linear combination (`sum(z) == 1.0`): preserves calibrated step-size and exact
            # O(1) gradient balance across CRPS (~0.02) and RankIC/DFL (~1.5) while `update_logits`
            # drives `z` via scale-invariant relative log-progress!
            return (z * losses).sum()
        ml = self.min_losses.to(device=losses.device, dtype=losses.dtype)
        # P2-1: Shift anchor strictly below detached loss when loss <= min_losses
        # (e.g. 0.0 or negative -IC/-Sharpe) so d(comb)/d(L_i) > 0 (zero-clamp free),
        # while staying bit-identical to legacy behavior for strictly positive losses.
        anchor = torch.where(losses.detach() <= ml, losses.detach() - 1.0, ml)
        shifted = (losses.detach() - anchor + self.eps).clamp_min(self.eps)
        c = 1.0 / (z / shifted).sum().clamp_min(self.eps)
        log_l = torch.log((losses - anchor + self.eps).clamp_min(self.eps))
        return (c * z * log_l).sum()

    @torch.no_grad()
    def update_logits(self, curr_losses: torch.Tensor) -> None:
        ml = self.min_losses.to(device=curr_losses.device, dtype=curr_losses.dtype)
        need_shift = curr_losses.detach() <= ml
        new_ml = torch.where(need_shift, curr_losses.detach() - 1.0, ml)
        if self.prev_ema_log is not None:
            prev_raw = torch.exp(self.prev_ema_log) + ml - self.eps
            reanchored = torch.log((prev_raw - new_ml + self.eps).clamp_min(self.eps))
            self.prev_ema_log = torch.where(need_shift, reanchored, self.prev_ema_log)
        self.min_losses = new_ml.to(device=self.min_losses.device, dtype=self.min_losses.dtype)
        shifted_cur = (curr_losses.detach() - new_ml + self.eps).clamp_min(self.eps)
        if self.normalize_scale:
            cur_s = shifted_cur.to(device=self.min_losses.device, dtype=torch.float32).clamp_min(
                1e-4
            )
            if self.ema_scale is None:
                self.ema_scale = cur_s.clone()
            else:
                self.ema_scale = (
                    self.scale_ema_decay * self.ema_scale + (1.0 - self.scale_ema_decay) * cur_s
                ).clamp_min(1e-4)
        curr_log = torch.log(shifted_cur)
        if self.prev_ema_log is None:
            self.prev_ema_log = curr_log.clone()
            return
        new_ema = self.ema_decay * self.prev_ema_log + (1.0 - self.ema_decay) * curr_log
        delta_log = self.prev_ema_log - new_ema
        with torch.enable_grad():
            z = F.softmax(self.xi, dim=0)
            self.opt.zero_grad()
            z.backward(delta_log)
            self.opt.step()
        self.prev_ema_log = new_ema


def pcgrad_h_space_project(
    g_crps: torch.Tensor,
    g_dfl: torch.Tensor,
    *,
    gamma_dfl: float = 1.0,
    kappa: float = 0.5,
    eps: float = 1e-12,
) -> torch.Tensor:
    """2-group `h`-space PCGrad projection ensuring DFL never reverses/overpowers CRPS (`U-06`).

    Computes in exact FP64 (zero host syncs):
        g_dfl_perp = g_dfl - (min(0, <g_dfl, g_crps>) / (||g_crps||^2 + eps)) * g_crps
        g_h = g_crps + gamma_dfl * min(1, kappa * ||g_crps|| / (||g_dfl_perp|| + eps)) * g_dfl_perp
    """
    if float(gamma_dfl) == 0.0:
        return g_crps
    gc = g_crps.to(dtype=torch.float64)
    gd = g_dfl.to(device=gc.device, dtype=torch.float64)
    dot = (gd * gc).sum()
    gc_sq = (gc * gc).sum()
    gc_norm = torch.sqrt(gc_sq + float(eps))
    proj_scale = torch.clamp(dot, max=0.0) / (gc_sq + float(eps))
    gd_perp = gd - proj_scale * gc
    gd_norm = torch.sqrt((gd_perp * gd_perp).sum() + float(eps))
    cap_scale = torch.clamp((float(kappa) * gc_norm) / (gd_norm + float(eps)), max=1.0)
    return (gc + float(gamma_dfl) * cap_scale * gd_perp).to(dtype=g_crps.dtype)


_PRE_CAL_PARAM_NAMES: frozenset[str] = frozenset({"g_cal", "a_cal_raw", "b_cal"})
SEALED_HOLDOUT_EPOCH_DAY: int = 19723  # 2024-01-01 UTC epoch day (strict < 2024 seal)


def _is_trusted_lazy_session_sequence(seq: Any) -> bool:
    """True ONLY for exact immutable mmap `SessionSequence`/`SessionStore`/`PrefetchSessions`."""
    try:
        from mars_titan.data.session_store_v13 import SessionSequence, SessionStore
    except Exception:
        SessionSequence = None  # type: ignore[assignment]
        SessionStore = None  # type: ignore[assignment]
    try:
        from mars_titan.training.campaign_v13.sessions import PrefetchSessions
    except Exception:
        PrefetchSessions = None  # type: ignore[assignment]

    if SessionStore is not None and type(seq) is SessionStore:
        return True
    if SessionSequence is not None and type(seq) is SessionSequence:
        parts = getattr(seq, "_parts", None)
        return (
            len(getattr(seq, "_transforms", ())) == 0
            and isinstance(parts, list)
            and all(type(st) is SessionStore for st, _ in parts)
        )
    if PrefetchSessions is not None and type(seq) is PrefetchSessions:
        return _is_trusted_lazy_session_sequence(getattr(seq, "_base", None))
    return False


def extract_pre2024_session_day(
    sess: Any,
    *,
    day_limit: int = SEALED_HOLDOUT_EPOCH_DAY,
    context: str = "session",
) -> int:
    """Strictly parse and enforce `< day_limit` on a session's `day_int` / `session_day`."""
    if not isinstance(sess, Mapping):
        raise ValueError(f"STRICT <2024 SEAL VIOLATION in {context}: non-mapping session")
    raw_di = sess.get("day_int")
    raw_sd = sess.get("session_day")

    def _parse_strict_day(val: Any, field: str) -> int:
        if isinstance(val, (torch.Tensor, np.ndarray)):
            arr = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
            if arr.size == 0:
                raise ValueError(f"STRICT <2024 SEAL VIOLATION in {context}: empty {field}")
            if arr.dtype == np.bool_:
                raise ValueError(f"STRICT <2024 SEAL VIOLATION in {context}: boolean {field}")
            flat = arr.reshape(-1)
            if np.issubdtype(flat.dtype, np.integer):
                d_min = int(flat.min())
                d_max = int(flat.max())
            elif np.issubdtype(flat.dtype, np.floating):
                if not bool(np.isfinite(flat).all()) or not bool(
                    np.array_equal(flat, np.trunc(flat))
                ):
                    raise ValueError(
                        f"STRICT <2024 SEAL VIOLATION in {context}: non-integral {field}"
                    )
                d_min = int(flat.min())
                d_max = int(flat.max())
            else:
                raise ValueError(
                    f"STRICT <2024 SEAL VIOLATION in {context}: invalid {field} dtype={flat.dtype}"
                )
            if d_min != d_max:
                raise ValueError(
                    f"STRICT <2024 SEAL VIOLATION in {context}: "
                    f"non-uniform {field} [{d_min}, {d_max}]"
                )
            val = d_max
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"STRICT <2024 SEAL VIOLATION in {context}: boolean {field}={val!r}")
        if isinstance(val, (int, np.integer)):
            d_i = int(val)
        elif isinstance(val, (float, np.floating)):
            d_f = float(val)
            if not math.isfinite(d_f) or d_f != float(int(d_f)):
                raise ValueError(
                    f"STRICT <2024 SEAL VIOLATION in {context}: non-integral {field}={val!r}"
                )
            d_i = int(d_f)
        else:
            raise ValueError(f"STRICT <2024 SEAL VIOLATION in {context}: invalid {field}={val!r}")
        if d_i >= int(day_limit):
            raise ValueError(
                f"STRICT <2024 SEAL VIOLATION in {context}: {field}={d_i} >= {int(day_limit)}"
            )
        return d_i

    if raw_di is not None and raw_sd is not None:
        d_di = _parse_strict_day(raw_di, "day_int")
        d_sd = _parse_strict_day(raw_sd, "session_day")
        if d_di != d_sd:
            raise ValueError(
                f"STRICT <2024 SEAL VIOLATION in {context}: "
                f"mismatched day_int={d_di} vs session_day={d_sd}"
            )
        return d_di
    if raw_di is not None:
        return _parse_strict_day(raw_di, "day_int")
    if raw_sd is not None:
        return _parse_strict_day(raw_sd, "session_day")
    raise ValueError(f"STRICT <2024 SEAL VIOLATION in {context}: missing day_int and session_day")


def _iter_session_collection(seq: Any) -> Iterator[Any]:
    """Iterate indexable (`__len__`+`__getitem__`) via indices first (matching slicing!)."""
    if isinstance(seq, np.ndarray):
        flat = seq.reshape(-1)
        for idx in range(int(flat.shape[0])):
            yield flat[idx]
        return
    if hasattr(seq, "__len__") and hasattr(seq, "__getitem__"):
        for idx in range(int(len(seq))):
            yield seq[idx]
        return
    if hasattr(seq, "__iter__"):
        yield from seq
        return
    raise TypeError(f"Unsupported session collection type: {type(seq).__name__}")


def assert_npz_strictly_pre_2024(
    npz_path: Path | str,
    *,
    day_limit: int = SEALED_HOLDOUT_EPOCH_DAY,
) -> None:
    """Fail-closed `< 2024` seal check on cached canonical NPZ artifacts before reuse."""
    p = Path(npz_path)
    with np.load(str(p), allow_pickle=False) as z:
        files = set(z.files)
        for pred_k, day_k in (
            ("cal_pred", "cal_day"),
            ("ev_pred", "ev_day"),
            ("cal_y", "cal_day"),
            ("ev_y", "ev_day"),
            ("pred", "day"),
        ):
            if pred_k in files:
                p_arr = np.asarray(z[pred_k])
                n_pred = int(p_arr.shape[0]) if p_arr.ndim >= 1 else int(p_arr.size)
                if n_pred > 0:
                    if day_k not in files:
                        raise ValueError(
                            f"STRICT <2024 SEAL VIOLATION in cached NPZ {p.name!r}: "
                            f"{pred_k} has {n_pred} rows but {day_k} is missing"
                        )
                    d_arr = np.asarray(z[day_k])
                    if d_arr.ndim != 1 or int(d_arr.shape[0]) != n_pred:
                        raise ValueError(
                            f"STRICT <2024 SEAL VIOLATION in cached NPZ {p.name!r}: "
                            f"{day_k} shape={d_arr.shape} != {pred_k} rows={n_pred}"
                        )
        day_keys = [
            k
            for k in sorted(files)
            if k
            in (
                "cal_day",
                "ev_day",
                "day",
                "days",
                "date",
                "dates",
                "val_day",
                "train_day",
                "session_dates",
                "day_int",
                "session_day",
            )
            or k.endswith(("_day", "_days", "_date", "_dates"))
        ]
        if not day_keys:
            raise ValueError(
                f"STRICT <2024 SEAL VIOLATION in cached NPZ {p.name!r}: missing day array"
            )
        for dk in day_keys:
            raw_arr = np.asarray(z[dk])
            if raw_arr.ndim != 1:
                raise ValueError(
                    f"STRICT <2024 SEAL VIOLATION in cached NPZ {p.name!r}[{dk}]: "
                    f"non-1D day array shape={raw_arr.shape}"
                )
            coerce_strict_pre2024_epoch_days(
                raw_arr,
                day_limit=day_limit,
                exc_cls=ValueError,
                context=f"cached NPZ {p.name!r}[{dk}]",
            )


def coerce_strict_pre2024_epoch_days(
    days: Any,
    *,
    day_limit: int = SEALED_HOLDOUT_EPOCH_DAY,
    exc_cls: type[Exception] = ValueError,
    context: str = "days",
) -> np.ndarray:
    """Validate and convert `days` to a canonical `int64` epoch-day array (< `day_limit`).

    Validates dtype, range, and integrality in the ORIGINAL representation (closing
    `uint64 >= 2**63` signed wraparound, `datetime64[W]` Thursday truncation of
    `2024-01-01 -> 2023-12-28`, `datetime64[Y]` 2^55 overflow, extended-precision float
    narrowing, NaN/Inf/NaT, and bools).
    """
    if isinstance(days, (bool, np.bool_)):
        raise exc_cls(f"STRICT <2024 SEAL VIOLATION ({context}): boolean day {days!r} rejected")
    if isinstance(days, (list, tuple)):
        for elem in days:
            if isinstance(elem, (bool, np.bool_)):
                raise exc_cls(
                    f"STRICT <2024 SEAL VIOLATION ({context}): boolean day element "
                    f"{elem!r} rejected"
                )
    raw = np.asarray(days)
    if raw.dtype == np.bool_:
        raise exc_cls(f"STRICT <2024 SEAL VIOLATION ({context}): boolean day array rejected")
    if raw.size == 0:
        return np.empty(raw.shape, dtype=np.int64)
    if np.issubdtype(raw.dtype, np.datetime64):
        if bool(np.isnat(raw).any()):
            raise exc_cls(f"STRICT <2024 SEAL VIOLATION ({context}): NaT datetime64 rejected")
        dt_unit, dt_step = np.datetime_data(raw.dtype)
        if dt_unit == "Y":
            if bool((raw >= np.datetime64("2024", "Y")).any()):
                raise exc_cls(
                    f"STRICT <2024 SEAL VIOLATION ({context}): datetime64[Y] >= 2024 rejected"
                )
        elif dt_unit == "M":
            if bool((raw >= np.datetime64("2024-01", "M")).any()):
                raise exc_cls(
                    f"STRICT <2024 SEAL VIOLATION ({context}): datetime64[M] >= 2024-01 rejected"
                )
        elif dt_unit == "W":
            raw_i64 = raw.view(np.int64)
            step = max(int(dt_step), 1)
            max_safe_w = ((1 << 62) // (7 * step)) - 1
            if bool((raw_i64 > max_safe_w).any()) or bool((raw_i64 < -max_safe_w).any()):
                raise exc_cls(
                    f"STRICT <2024 SEAL VIOLATION ({context}): datetime64[W] overflow rejected"
                )
        elif dt_unit == "D":
            if bool((raw >= np.datetime64("2024-01-01", "D")).any()):
                raise exc_cls(
                    f"STRICT <2024 SEAL VIOLATION ({context}): datetime64[D] >= 2024-01-01 rejected"
                )
        else:
            try:
                cutoff_dt = np.datetime64("2024-01-01", dt_unit)
                if bool((raw >= cutoff_dt).any()):
                    raise exc_cls(
                        f"STRICT <2024 SEAL VIOLATION ({context}): "
                        f"datetime64[{dt_unit}] >= 2024-01-01 rejected"
                    )
            except OverflowError:
                pass
        arr = raw.astype("datetime64[D]").astype(np.int64)
        max_day = int(np.max(arr))
        if max_day >= int(day_limit):
            raise exc_cls(
                f"STRICT <2024 SEAL VIOLATION ({context}): max day={max_day} >= {int(day_limit)}"
            )
        return arr
    if np.issubdtype(raw.dtype, np.integer):
        max_day = int(np.max(raw))
        if max_day >= int(day_limit):
            raise exc_cls(
                f"STRICT <2024 SEAL VIOLATION ({context}): max day={max_day} >= {int(day_limit)}"
            )
        min_day = int(np.min(raw))
        if min_day < -(1 << 63):
            raise exc_cls(f"STRICT <2024 SEAL VIOLATION ({context}): day={min_day} out of int64")
        return raw.astype(np.int64, copy=False)
    if np.issubdtype(raw.dtype, np.floating):
        if not bool(np.isfinite(raw).all()):
            raise exc_cls(f"STRICT <2024 SEAL VIOLATION ({context}): nonfinite float day rejected")
        if not bool(np.array_equal(raw, np.trunc(raw))):
            raise exc_cls(
                f"STRICT <2024 SEAL VIOLATION ({context}): non-integral float day rejected"
            )
        if bool((raw >= np.asarray(day_limit, dtype=raw.dtype)).any()):
            raise exc_cls(
                f"STRICT <2024 SEAL VIOLATION ({context}): "
                f"max day={float(np.max(raw))} >= {int(day_limit)}"
            )
        if bool((raw < np.asarray(-(1 << 62), dtype=raw.dtype)).any()):
            raise exc_cls(f"STRICT <2024 SEAL VIOLATION ({context}): float day below int64 range")
        arr = raw.astype(np.int64)
        if int(np.max(arr)) >= int(day_limit):
            raise exc_cls(
                f"STRICT <2024 SEAL VIOLATION ({context}): "
                f"max day={int(np.max(arr))} >= {int(day_limit)}"
            )
        return arr
    raise exc_cls(f"STRICT <2024 SEAL VIOLATION ({context}): unsupported day dtype={raw.dtype!r}")


def assert_splits_strictly_pre_2024(
    splits: Mapping[str, Any],
    *,
    day_limit: int = SEALED_HOLDOUT_EPOCH_DAY,
) -> None:
    """Fail-closed `< 2024` seal guard enforced at every trainer entry on supplied splits."""
    canonical = frozenset({"train", "val", "cal", "eval"})
    for split_name, seq in splits.items():
        if seq is None:
            continue
        day_ints_attr = getattr(seq, "day_ints", None)
        has_day_ints = callable(day_ints_attr) or isinstance(day_ints_attr, np.ndarray)
        is_indexable = hasattr(seq, "__len__") and hasattr(seq, "__getitem__")
        is_iterable = hasattr(seq, "__iter__")
        if split_name not in canonical:
            if isinstance(seq, (str, bytes, bytearray, Mapping, torch.Tensor)) or (
                isinstance(seq, np.ndarray) and seq.dtype != object
            ):
                continue
            if not (has_day_ints or is_iterable or is_indexable):
                continue
            if not has_day_ints:
                items = list(_iter_session_collection(seq))
                if not any(isinstance(el, Mapping) for el in items):
                    continue
                seq = items
        if has_day_ints:
            raw_days = day_ints_attr() if callable(day_ints_attr) else day_ints_attr
            days_i64 = coerce_strict_pre2024_epoch_days(
                raw_days,
                day_limit=day_limit,
                exc_cls=ValueError,
                context=f"split={split_name!r}",
            ).reshape(-1)
            # Only exact immutable mmap `SessionSequence` may use the metadata fast path;
            # every in-memory list / subclass / custom collection is inspected element-by-element!
            seq_len = len(seq) if hasattr(seq, "__len__") else None
            if (
                _is_trusted_lazy_session_sequence(seq)
                and seq_len is not None
                and int(days_i64.size) == int(seq_len)
            ):
                continue
        for idx, sess in enumerate(_iter_session_collection(seq)):
            extract_pre2024_session_day(
                sess,
                day_limit=day_limit,
                context=f"split={split_name!r}[{idx}]",
            )


def deployed_point_prediction(out: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Canonical deployed point forecast accessor (`y_cal` if enabled, else `y_hat`)."""
    y_cal = out.get("y_cal")
    return y_cal if y_cal is not None else out["y_hat"]


def deployed_cross_sectional_alpha(out: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Canonical centered cross-sectional alpha immune to FP32 `mu_m` mantissa cancellation.

    Returns `alpha_cal = gamma_cal * cs_signal.detach()` when PRE scale-alignment is active
    (computed BEFORE adding market drift `mu_m`), else pre-drift `y_cs` / `(y_hat - mu_m)`.
    Use this accessor for cross-sectional ranking and dollar-neutral portfolio weights, while
    reserving `deployed_point_prediction(out)` for point MSE/MAE/q50.
    """
    alpha_cal = out.get("alpha_cal")
    if alpha_cal is not None:
        return alpha_cal
    y_cs = out.get("y_cs")
    if y_cs is not None:
        return y_cs
    y_hat = out["y_hat"]
    mu_m = out.get("mu_m")
    if mu_m is not None:
        mu_b = mu_m.unsqueeze(-1) if mu_m.ndim < y_hat.ndim else mu_m
        return y_hat - mu_b
    return y_hat


def differentiable_deployed_direction(out: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Differentiable cross-sectional direction matching `deployed_cross_sectional_alpha`.

    Returns pre-`mu_m` `y_cs` when available (else `y_hat`), avoiding FP32 mantissa cancellation
    against market drift `mu_m` so DFL weights match `deployed_cross_sectional_alpha` identically.
    """
    y_cs = out.get("y_cs")
    return y_cs if y_cs is not None else out["y_hat"]


@torch.no_grad()
def load_state_dict_inplace_cpu(
    model: nn.Module,
    path_or_state: Path | str | Mapping[str, torch.Tensor],
    *,
    allow_missing_pre_cal: bool = False,
) -> None:
    """Load checkpoint on CPU (`weights_only=True`) and copy in-place (`0 B` extra GPU VRAM).

    Validates keys fail-closed: unexpected keys always raise `RuntimeError`; missing keys raise
    `RuntimeError` unless `allow_missing_pre_cal=True` AND every missing key is strictly one of
    the optional detached PRE calibration scalars (`g_cal`, `a_cal_raw`, `b_cal`).
    """
    if isinstance(path_or_state, (str, Path)):
        state = torch.load(path_or_state, map_location="cpu", weights_only=True)
    else:
        state = path_or_state
    if not isinstance(state, Mapping):
        raise TypeError(f"Expected state_dict mapping, got {type(state).__name__}")

    model_tensors: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        model_tensors[name] = p
    for name, b in model.named_buffers():
        model_tensors[name] = b

    expected_keys = set(model_tensors.keys())
    provided_keys = set(state.keys())
    unexpected = sorted(provided_keys - expected_keys)
    missing = sorted(expected_keys - provided_keys)

    if unexpected:
        raise RuntimeError(
            f"Unexpected key(s) in checkpoint state_dict (fail-closed): {unexpected[:8]}"
        )
    if missing:
        allowed = (
            {k for k in expected_keys if k.rsplit(".", 1)[-1] in _PRE_CAL_PARAM_NAMES}
            if allow_missing_pre_cal
            else set()
        )
        disallowed = [k for k in missing if k not in allowed]
        if disallowed:
            raise RuntimeError(
                f"Missing required key(s) in checkpoint state_dict (fail-closed): {disallowed[:8]}"
            )

    validated: list[tuple[str, torch.Tensor]] = []
    for name in expected_keys:
        if name not in state:
            continue
        src = state[name]
        dst = model_tensors[name]
        if not isinstance(src, torch.Tensor):
            raise TypeError(f"Checkpoint entry {name!r} is not a Tensor")
        if tuple(src.shape) != tuple(dst.shape):
            raise RuntimeError(
                f"Shape mismatch for {name!r}: ckpt={tuple(src.shape)} vs model={tuple(dst.shape)}"
            )
        validated.append((name, src))

    for name, src in validated:
        src_cpu = src.detach().to(device="cpu")
        model_tensors[name].data.copy_(src_cpu)

    # Reset any omitted legacy PRE calibration scalars to exact identity defaults
    # (`gamma_cal=1.0`, `a_cal=1.0`, `b_cal=0.0` -> `prob_up=0.5` at `dir_logit=0`),
    # preventing stale later-epoch live values from contaminating a reloaded legacy `.best.pt`!
    if allow_missing_pre_cal and missing:
        init_sp_one = math.log(math.expm1(1.0))
        for name in missing:
            leaf = name.rsplit(".", 1)[-1]
            dst = model_tensors[name]
            if leaf in ("g_cal", "a_cal_raw"):
                dst.data.fill_(init_sp_one)
            elif leaf == "b_cal":
                dst.data.zero_()


def split_trunk_and_cal_parameters(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Partition trainable parameters into `(trunk_params, pre_cal_params)`."""
    trunk: list[nn.Parameter] = []
    cal: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in _PRE_CAL_PARAM_NAMES:
            cal.append(param)
        else:
            trunk.append(param)
    return trunk, cal


def clip_grad_norm_decoupled(
    model: nn.Module,
    max_norm: float = 1.0,
    *,
    cal_max_norm: float = 1.0,
) -> torch.Tensor:
    """Clip trunk/head gradients independently from detached PRE calibration scalars.

    Guarantees that global gradient clipping NEVER couples `g_cal`/`a_cal_raw`/`b_cal` gradient
    norms into trunk updates, while issuing a single `torch.nn.utils.clip_grad_norm_` call for
    trunk parameters so `StepTelemetry` records the exact trunk gradient norm once per step.
    """
    trunk_params, cal_params = split_trunk_and_cal_parameters(model)
    if trunk_params:
        trunk_norm = torch.nn.utils.clip_grad_norm_(trunk_params, float(max_norm))
    else:
        first_p = next(model.parameters(), None)
        dev = first_p.device if first_p is not None else torch.device("cpu")
        trunk_norm = torch.zeros((), device=dev, dtype=torch.float32)

    if cal_params:
        with torch.no_grad():
            grads = [p.grad for p in cal_params if p.grad is not None]
            if grads:
                sq_sum = sum(
                    (g.detach().float().square().sum() for g in grads[1:]),
                    grads[0].detach().float().square().sum(),
                )
                total_cal = torch.sqrt(sq_sum)
                cal_ok = torch.isfinite(total_cal)
                clip_coef = (float(cal_max_norm) / (total_cal + 1e-6)).clamp_max(1.0)
                safe_coef = torch.where(cal_ok, clip_coef, torch.zeros_like(clip_coef))
                for g in grads:
                    g.copy_(
                        torch.where(
                            cal_ok & torch.isfinite(g), g * safe_coef.to(dtype=g.dtype), 0.0
                        )
                    )
    return trunk_norm


@torch.no_grad()
def rescale_partial_batch_grads(
    parameters: Any,
    *,
    batch_count: int,
    pool_sessions: int,
) -> None:
    """Rescale accumulated gradients on a final partial batch (`0 < k < P`) by `P / k`.

    Each microbatch scaled its loss by `1 / pool_sessions`; multiplying gradients by
    `pool_sessions / batch_count` before clipping recovers the exact unweighted `1 / k` mean.
    """
    k = int(batch_count)
    p = int(pool_sessions)
    if k <= 0 or p <= 0 or k >= p:
        return
    scale = float(p) / float(k)
    for param in parameters:
        if param.grad is not None:
            param.grad.mul_(scale)


class MoELoadBiasAccumulator:
    """Accumulates original-forward MoE routed token counts across loops and microbatches.

    Unifies eager (`use_grad_ckpt=False`) and checkpointed (`use_grad_ckpt=True`) Sparse MoE
    load balancing without modifying `DeepSeekAuxFreeSparseMoELayer`:
      1. Forward pre-hook forces `update_bias=False` so neither eager nor checkpointed forward
         passes mutate `expert_bias` mid-step.
      2. Post-hook accumulates exact token-weighted routed counts ONLY inside `capture_forward()`
         (completely ignoring backward recomputation passes under `grad_ckpt`).
      3. `step_and_reset(step_ok=...)` writes the aggregated load fraction into `last_load_frac`
         and applies one zero-sync `expert_bias` update per successful optimizer step.
    """

    def __init__(self, model: nn.Module) -> None:
        self._layers: list[nn.Module] = []
        self._handles: list[Any] = []
        self._count_sum: dict[int, torch.Tensor] = {}
        self._denom_sum: dict[int, int] = {}
        self._prev_load_frac: dict[int, torch.Tensor] = {}
        self._collecting: bool = False

        for mod in model.modules():
            if (
                hasattr(mod, "expert_bias")
                and hasattr(mod, "last_load_frac")
                and hasattr(mod, "step_expert_bias")
                and hasattr(mod, "n_routed")
                and hasattr(mod, "top_k")
            ):
                self._layers.append(mod)
                lid = id(mod)
                self._count_sum[lid] = torch.zeros_like(mod.last_load_frac, dtype=torch.int64)
                self._denom_sum[lid] = 0
                self._prev_load_frac[lid] = mod.last_load_frac.detach().clone()
                self._handles.append(
                    mod.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
                )
                self._handles.append(mod.register_forward_hook(self._post_hook))

    @property
    def has_moe_layers(self) -> bool:
        return bool(self._layers)

    def _pre_hook(
        self,
        _mod: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        if kwargs.get("update_bias", True):
            new_kw = dict(kwargs)
            new_kw["update_bias"] = False
            return args, new_kw
        return None

    def _post_hook(
        self,
        mod: nn.Module,
        args: tuple[Any, ...],
        _output: Any,
    ) -> None:
        if not self._collecting or not mod.training or not args:
            return
        x_in = args[0]
        if not isinstance(x_in, torch.Tensor) or x_in.ndim < 1:
            return
        n_tokens = int(x_in.shape[0])
        if n_tokens <= 0:
            return
        denom_inc = int(n_tokens * int(mod.top_k))  # type: ignore[arg-type]
        lid = id(mod)
        with torch.no_grad():
            frac64 = mod.last_load_frac.detach().to(dtype=torch.float64)  # type: ignore[union-attr]
            # Exact integer routed counts from `bincount / denom_inc` (exact for denom <= 2^22)
            counts_i64 = torch.round(frac64 * float(denom_inc)).to(dtype=torch.int64)
            acc = self._count_sum[lid]
            if acc.device != counts_i64.device:
                acc = torch.zeros_like(counts_i64)
                self._count_sum[lid] = acc
            acc.add_(counts_i64)
            self._denom_sum[lid] += denom_inc

    @contextlib.contextmanager
    def capture_forward(self) -> Iterator[None]:
        """Mark original forward pass so backward `grad_ckpt` recomputation is ignored."""
        prev = self._collecting
        self._collecting = True
        try:
            yield
        finally:
            self._collecting = prev

    @torch.no_grad()
    def reset(self) -> None:
        """Clear accumulated counts and roll back `last_load_frac` to last committed value."""
        for layer in self._layers:
            lid = id(layer)
            llf: torch.Tensor = layer.last_load_frac  # type: ignore[assignment]
            if self._denom_sum[lid] > 0:
                llf.copy_(self._prev_load_frac[lid].to(device=llf.device, dtype=llf.dtype))
            else:
                self._prev_load_frac[lid] = llf.detach().clone()
            self._count_sum[lid].zero_()
            self._denom_sum[lid] = 0
            layer._has_pending_bias_update = False  # type: ignore[attr-defined]

    @torch.no_grad()
    def step_and_reset(self, *, step_ok: torch.Tensor | bool = True) -> None:
        """Apply one exact integer-sign DeepSeek MoE bias step per successful optimizer update."""
        for layer in self._layers:
            lid = id(layer)
            denom = int(self._denom_sum[lid])
            if denom <= 0:
                layer._has_pending_bias_update = False  # type: ignore[attr-defined]
                continue
            counts = self._count_sum[lid]
            n_routed = int(layer.n_routed)  # type: ignore[arg-type]
            eb: torch.Tensor = layer.expert_bias  # type: ignore[assignment]
            llf: torch.Tensor = layer.last_load_frac  # type: ignore[assignment]
            prev_llf = self._prev_load_frac[lid].to(device=llf.device, dtype=llf.dtype)
            agg_frac = (counts.to(dtype=torch.float64) / float(denom)).to(
                device=llf.device, dtype=llf.dtype
            )
            # Exact integer sign: `sign(1/E - c/D) == sign(D - E*c)` -> 0 drift on balanced loads!
            err_int = denom - n_routed * counts.to(device=eb.device)
            sign_err = torch.sign(err_int).to(dtype=eb.dtype)
            speed = float(layer.bias_update_speed)  # type: ignore[arg-type]
            cand_eb = (eb + speed * sign_err).clamp(-1.5, 1.5)
            if isinstance(step_ok, torch.Tensor):
                ok_b = step_ok.to(device=eb.device, dtype=torch.bool).reshape(())
                llf.copy_(torch.where(ok_b, agg_frac, prev_llf))
                eb.copy_(torch.where(ok_b, cand_eb, eb))
            elif step_ok:
                llf.copy_(agg_frac)
                eb.copy_(cand_eb)
            else:
                llf.copy_(prev_llf)
            self._prev_load_frac[lid] = llf.detach().clone()
            layer._has_pending_bias_update = False  # type: ignore[attr-defined]
            self._count_sum[lid].zero_()
            self._denom_sum[lid] = 0

    def close(self) -> None:
        """Detach all PyTorch forward hooks cleanly."""
        for h in self._handles:
            h.remove()
        self._handles.clear()


def split_pre_calibration_param_group(
    model: nn.Module,
    groups: list[dict[str, Any]],
    *,
    cal_lr: float = 5e-3,
) -> list[dict[str, Any]]:
    """Move detached PRE calibration scalars (`g_cal`/`a_cal_raw`/`b_cal`) into a `wd=0.0` group."""
    cal_params: list[nn.Parameter] = []
    cal_ids: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in _PRE_CAL_PARAM_NAMES:
            cal_params.append(param)
            cal_ids.add(id(param))
    if not cal_params:
        return groups

    out_groups: list[dict[str, Any]] = []
    for grp in groups:
        rem = [p for p in grp["params"] if id(p) not in cal_ids]
        if rem:
            out_groups.append({**grp, "params": rem})
    out_groups.append({"params": cal_params, "lr": float(cal_lr), "weight_decay": 0.0})
    return out_groups


def compute_eval_icir_and_crps(
    ics: Sequence[float],
    ys_l: Sequence[np.ndarray],
    qs_l: Sequence[np.ndarray],
    tvs_l: Sequence[np.ndarray],
    *,
    quantile_levels: tuple[float, ...] = QUANTILE_LEVELS_9,
) -> tuple[float, float]:
    """Compute canonical FP64 session ICIR (sample SD, 0.0 if degenerate) & obs-pooled CRPS."""
    ic_fin = [float(x) for x in ics if np.isfinite(x)]
    ic_m = float(np.mean(ic_fin)) if ic_fin else 0.0
    ic_sd = float(np.std(ic_fin, ddof=1)) if len(ic_fin) >= 2 else 0.0
    icir = float(ic_m / ic_sd) if ic_sd > 1e-12 else 0.0

    taus = np.asarray(quantile_levels, dtype=np.float64)
    pb_sum = 0.0
    obs_cnt = 0
    for y_s, q_s, tv_s in zip(ys_l, qs_l, tvs_l, strict=True):
        q64 = np.asarray(q_s, dtype=np.float64)
        y64 = np.asarray(y_s, dtype=np.float64)
        if q64.ndim != 2 or int(q64.shape[-1]) != int(taus.shape[0]):
            continue
        scored = np.asarray(tv_s, dtype=bool) & np.isfinite(y64)
        q_fin = np.isfinite(q64).all(axis=-1)
        # Fail-closed: ANY nonfinite quantile on a scored observation invalidates CRPS!
        if np.any(scored & ~q_fin):
            return float(icir), float("nan")
        n_fin = int(scored.sum())
        if n_fin > 0:
            diff = y64[scored][:, None] - q64[scored]
            pb = np.maximum(taus[None, :] * diff, (taus[None, :] - 1.0) * diff)
            pb_sum += float(np.sum(np.mean(pb, axis=-1)))
            obs_cnt += n_fin
    crps = (2.0 * pb_sum / float(obs_cnt)) if obs_cnt > 0 else float("nan")
    return float(icir), float(crps)


class CPUEpochBoundarySWA:
    """Zero-extra-GPU-VRAM FP32 CPU running-mean SWA across warmdown epochs (for >250M models).

    Maintains shadow weights and stateful routing buffers (`expert_bias`, `last_load_frac`)
    strictly in CPU FP32 (allocated lazily on the first valid warmdown epoch, `0 bytes` extra GPU
    VRAM at all times), rejects any nonfinite snapshot atomically, and copies directly between
    CPU shadow/backup and existing device parameter storage without materializing device copies.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.shadow: dict[str, torch.Tensor] = {}
        self._backup: dict[str, torch.Tensor] = {}
        self.buffer_shadow: dict[str, torch.Tensor] = {}
        self._buffer_backup: dict[str, torch.Tensor] = {}
        self._is_swapped: bool = False
        self.num_updates: int = 0
        self.swa_count: int = 0

    @torch.no_grad()
    def update(self, step_idx: int | None = None) -> bool:
        """Fold live FP32 params + routing buffers into CPU mean; reject nonfinite atomically."""
        _ = step_idx
        snap: dict[str, torch.Tensor] = {}
        for name, param in self.model.named_parameters():
            if not (param.requires_grad and param.is_floating_point()):
                continue
            p_cpu = param.detach().to(device="cpu", dtype=torch.float32)
            if not bool(torch.isfinite(p_cpu).all()):
                return False
            snap[name] = p_cpu

        buf_snap: dict[str, torch.Tensor] = {}
        for name, buf in self.model.named_buffers():
            if not buf.is_floating_point():
                continue
            if name.endswith(("expert_bias", "last_load_frac")):
                b_cpu = buf.detach().to(device="cpu", dtype=torch.float32)
                if not bool(torch.isfinite(b_cpu).all()):
                    return False
                buf_snap[name] = b_cpu

        alpha = 1.0 / float(self.swa_count + 1)
        for name, p_cpu in snap.items():
            if name not in self.shadow:
                self.shadow[name] = p_cpu.clone()
            else:
                self.shadow[name].lerp_(p_cpu, alpha)
        for name, b_cpu in buf_snap.items():
            if name not in self.buffer_shadow:
                self.buffer_shadow[name] = b_cpu.clone()
            else:
                self.buffer_shadow[name].lerp_(b_cpu, alpha)
        self.swa_count += 1
        self.num_updates += 1
        return True

    @torch.no_grad()
    def swap_to_ema(self) -> None:
        """Copy CPU SWA shadow directly into existing parameter storage (`0` extra GPU VRAM)."""
        if self._is_swapped or not self.shadow:
            return
        self._backup.clear()
        self._buffer_backup.clear()
        for name, param in self.model.named_parameters():
            if name not in self.shadow:
                continue
            self._backup[name] = param.detach().to(device="cpu", dtype=torch.float32).clone()
            param.data.copy_(self.shadow[name])
        for name, buf in self.model.named_buffers():
            if name not in self.buffer_shadow:
                continue
            self._buffer_backup[name] = buf.detach().to(device="cpu", dtype=torch.float32).clone()
            buf.data.copy_(self.buffer_shadow[name])
        self._is_swapped = True

    @torch.no_grad()
    def restore(self) -> None:
        """Copy CPU backup directly into existing parameter storage (`0` extra GPU VRAM)."""
        if not self._is_swapped:
            return
        for name, param in self.model.named_parameters():
            if name in self._backup:
                param.data.copy_(self._backup[name])
        for name, buf in self.model.named_buffers():
            if name in self._buffer_backup:
                buf.data.copy_(self._buffer_backup[name])
        self._backup.clear()
        self._buffer_backup.clear()
        self._is_swapped = False

    @contextlib.contextmanager
    def average_parameters(self) -> Iterator[None]:
        """Temporarily evaluate with CPU SWA weights (`0` extra GPU VRAM) and restore safely."""
        self.swap_to_ema()
        try:
            yield
        finally:
            self.restore()

    def state_dict(self) -> dict[str, Any]:
        return dict(
            kind="cpu_epoch_boundary_swa",
            num_updates=int(self.num_updates),
            swa_count=int(self.swa_count),
            shadow={
                k: v.detach().to(device="cpu", dtype=torch.float32).clone()
                for k, v in self.shadow.items()
            },
            buffer_shadow={
                k: v.detach().to(device="cpu", dtype=torch.float32).clone()
                for k, v in self.buffer_shadow.items()
            },
        )

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore CPU SWA shadow atomically; reject mismatched kind, negative, or nonfinite."""
        kind_raw = state.get("kind")
        if kind_raw is not None and str(kind_raw) != "cpu_epoch_boundary_swa":
            raise ValueError(
                f"Mismatched tracker kind for CPUEpochBoundarySWA: {kind_raw!r} "
                f"(expected 'cpu_epoch_boundary_swa')"
            )
        raw_nu = state.get("num_updates", 0)
        raw_sc = state.get("swa_count", 0)
        if isinstance(raw_nu, bool) or (isinstance(raw_nu, float) and not math.isfinite(raw_nu)):
            raise ValueError(f"Invalid CPUEpochBoundarySWA num_updates: {raw_nu!r}")
        if isinstance(raw_sc, bool) or (isinstance(raw_sc, float) and not math.isfinite(raw_sc)):
            raise ValueError(f"Invalid CPUEpochBoundarySWA swa_count: {raw_sc!r}")
        new_num_updates = int(raw_nu)
        new_swa_count = int(raw_sc)
        if new_num_updates < 0 or new_swa_count < 0:
            raise ValueError(
                f"Negative CPUEpochBoundarySWA counters: num_updates={new_num_updates}, "
                f"swa_count={new_swa_count}"
            )
        if new_swa_count == 0 and new_num_updates > 0:
            raise ValueError(
                f"Inconsistent CPUEpochBoundarySWA counters: num_updates={new_num_updates} "
                f"with swa_count=0 (possible stepwise EMA state)"
            )

        sh_raw = state.get("shadow")
        if sh_raw is not None and not isinstance(sh_raw, Mapping):
            raise ValueError(f"Invalid CPUEpochBoundarySWA shadow mapping: {type(sh_raw).__name__}")
        bsh_raw = state.get("buffer_shadow")
        if bsh_raw is not None and not isinstance(bsh_raw, Mapping):
            raise ValueError(
                f"Invalid CPUEpochBoundarySWA buffer_shadow mapping: {type(bsh_raw).__name__}"
            )

        live_params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        live_bufs = {
            n: b
            for n, b in self.model.named_buffers()
            if b.is_floating_point() and n.endswith(("expert_bias", "last_load_frac"))
        }

        new_shadow: dict[str, torch.Tensor] = {}
        for k, v in (sh_raw or {}).items():
            if not isinstance(v, torch.Tensor):
                raise ValueError(
                    f"Non-tensor entry in CPUEpochBoundarySWA shadow[{k!r}]: {type(v).__name__}"
                )
            ks = str(k)
            if ks in live_params and tuple(v.shape) != tuple(live_params[ks].shape):
                raise ValueError(
                    f"Shape mismatch in CPUEpochBoundarySWA shadow[{ks!r}]: "
                    f"{tuple(v.shape)} vs {tuple(live_params[ks].shape)}"
                )
            t_cpu = v.detach().to(device="cpu", dtype=torch.float32).clone()
            if not bool(torch.isfinite(t_cpu).all()):
                raise ValueError(
                    f"Nonfinite tensor in CPUEpochBoundarySWA shadow[{ks!r}] (fail-closed)"
                )
            new_shadow[ks] = t_cpu

        new_buf_shadow: dict[str, torch.Tensor] = {}
        for k, v in (bsh_raw or {}).items():
            if not isinstance(v, torch.Tensor):
                raise ValueError(
                    f"Non-tensor entry in CPUEpochBoundarySWA buffer_shadow[{k!r}]: "
                    f"{type(v).__name__}"
                )
            ks = str(k)
            if ks in live_bufs and tuple(v.shape) != tuple(live_bufs[ks].shape):
                raise ValueError(
                    f"Shape mismatch in CPUEpochBoundarySWA buffer_shadow[{ks!r}]: "
                    f"{tuple(v.shape)} vs {tuple(live_bufs[ks].shape)}"
                )
            b_cpu = v.detach().to(device="cpu", dtype=torch.float32).clone()
            if not bool(torch.isfinite(b_cpu).all()):
                raise ValueError(f"Nonfinite tensor in CPUEpochBoundarySWA buffer_shadow[{ks!r}]")
            new_buf_shadow[ks] = b_cpu

        self.num_updates = new_num_updates
        self.swa_count = new_swa_count
        self.shadow = new_shadow
        self.buffer_shadow = new_buf_shadow


def swa_state_dict_cpu(tracker: Any | None) -> dict[str, Any] | None:
    """Serialize `CausalWeightEMA` or `CPUEpochBoundarySWA` with CPU tensors (`weights_only`)."""
    if tracker is None:
        return None
    # Request `to_cpu=True` directly so GPU `CausalWeightEMA` avoids a full VRAM clone!
    try:
        raw = dict(tracker.state_dict(to_cpu=True))
    except TypeError:
        raw = dict(tracker.state_dict())
    raw["shadow"] = {
        str(k): (
            v.detach()
            if (v.device.type == "cpu" and v.dtype == torch.float32)
            else v.detach().to(device="cpu", dtype=torch.float32).clone()
        )
        for k, v in dict(raw.get("shadow") or {}).items()
        if isinstance(v, torch.Tensor)
    }
    if "buffer_shadow" in raw:
        raw["buffer_shadow"] = {
            str(k): (
                v.detach()
                if (v.device.type == "cpu" and v.dtype == torch.float32)
                else v.detach().to(device="cpu", dtype=torch.float32).clone()
            )
            for k, v in dict(raw.get("buffer_shadow") or {}).items()
            if isinstance(v, torch.Tensor)
        }
    return raw


def build_v14_swa_tracker(
    model: nn.Module,
    *,
    gpu_ema_max_params: int = 250_000_000,
    decay: float = 0.99,
) -> tuple[Any, str]:
    """Select VRAM-safe SWA tracker: GPU `CausalWeightEMA` (`<=250M`) vs `CPUEpochBoundarySWA`."""
    from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import CausalWeightEMA

    total_params = sum(p.numel() for p in model.parameters())
    if total_params <= int(gpu_ema_max_params):
        return (
            CausalWeightEMA(
                model,
                decay=float(decay),
                mode="hybrid_wsd_swa",
                swa_start_step=10**9,
                use_warmup_decay=True,
            ),
            "causal_weight_ema",
        )
    return CPUEpochBoundarySWA(model), "cpu_epoch_boundary_swa"


def cosine_persistence_loss_aligned(
    alpha_t: torch.Tensor,
    asset_ids_t: torch.Tensor,
    mask_t: torch.Tensor,
    prev_aid_s: torch.Tensor | None,
    prev_alpha_s: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync, asset-aligned, scale-invariant `1 - cos(alpha_t, alpha_{t-1}.detach())` loss.

    Immune to the zero-position collapse trap because `cos(c * a_t, a_{t-1})` is strictly
    invariant to positive scale `c > 0`.
    """
    a = alpha_t.float().reshape(-1)
    m_b = mask_t.to(device=a.device, dtype=torch.bool).reshape(-1) & torch.isfinite(a)
    aid = asset_ids_t.to(device=a.device, dtype=torch.long).reshape(-1)
    sentinels = -(torch.arange(int(aid.shape[0]), device=a.device, dtype=torch.long) + 1)
    aid_eff = torch.where(m_b, aid, sentinels)
    order = torch.argsort(aid_eff)
    next_aid_s = aid_eff[order].detach()
    next_alpha_s = torch.where(m_b, a, 0.0)[order].detach()

    if prev_aid_s is None or prev_alpha_s is None or int(prev_aid_s.numel()) == 0:
        return a.new_zeros(()), next_aid_s, next_alpha_s

    idx = torch.searchsorted(prev_aid_s, aid).clamp(max=max(int(prev_aid_s.numel()) - 1, 0))
    matched = m_b & (prev_aid_s[idx] == aid)
    m_f = matched.to(dtype=torch.float32)
    n_match = m_f.sum()
    has_match = n_match >= 4.0
    a_cur = torch.where(matched, a, 0.0)
    a_prv = torch.where(matched, prev_alpha_s[idx], 0.0)
    mu_cur = a_cur.sum() / n_match.clamp_min(1.0)
    mu_prv = a_prv.sum() / n_match.clamp_min(1.0)
    a_cur_c = torch.where(matched, a_cur - mu_cur, 0.0)
    a_prv_c = torch.where(matched, a_prv - mu_prv, 0.0)
    norm_cur = torch.sqrt((a_cur_c * a_cur_c).sum() + 1e-12)
    norm_prv = torch.sqrt((a_prv_c * a_prv_c).sum() + 1e-12)
    cos_sim = (a_cur_c * a_prv_c).sum() / (norm_cur * norm_prv)
    loss = torch.where(has_match, (1.0 - cos_sim).clamp(0.0, 2.0), a.new_zeros(()))
    return loss, next_aid_s, next_alpha_s


def extract_realized_vol_tensor(
    sess: dict[str, Any],
    device: torch.device,
    *,
    expected_len: int | None = None,
) -> torch.Tensor | None:
    """Safely extract per-asset `realized_vol` tensor on `device` (returns `None` if absent)."""
    rv = sess.get("realized_vol")
    if not isinstance(rv, torch.Tensor):
        return None
    rv_1d = rv.reshape(-1)
    if expected_len is not None and int(rv_1d.shape[0]) != int(expected_len):
        return None
    return rv_1d.to(device=device, dtype=torch.float32, non_blocking=True)
