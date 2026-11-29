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

import math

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
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_macro = int(d_macro)
        self.k_factors = int(k_factors)
        self.n_quantiles = int(n_quantiles)
        self.use_fisher_shrinkage = bool(use_fisher_shrinkage)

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
        # Non-crossing 9-quantile head anchored around y_hat
        self.q_head = nn.Linear(d_model, self.n_quantiles)
        # Dedicated SNR-calibrated directional logit head
        self.dir_res_head = nn.Linear(d_model, 1)
        self.snr_gain = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.dir_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(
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
        y_hat = mu_m + factor_term + alpha_blend

        # Strictly non-crossing monotone quantiles around y_hat
        q_raw = self.q_head(h_in)
        mid = self.n_quantiles // 2
        q_mid = y_hat + 0.1 * q_raw[..., mid]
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
            "mu_m": mu_m.squeeze(-1),
            "factor_term": factor_term,
            "y_hat": y_hat,
            "sigma": sigma,
            "nu": nu,
            "p_noise": p_noise,
            "quantiles": quantiles,
            "dir_logit": dir_logit,
        }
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
    ) -> None:
        super().__init__()
        self.register_buffer("taus", torch.tensor(quantiles, dtype=torch.float32))
        self.beta_nll = float(beta_nll)
        self.huber_delta = float(huber_delta)
        self.f1_beta = float(f1_beta)
        self.lambda_rank_pairs = int(lambda_rank_pairs)
        self.eps = float(eps)

    def _masked_mean(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.float()
        return (x * m).sum() / m.sum().clamp_min(1.0)

    def student_t_beta_nll(
        self,
        y: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        nu: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        r2 = (y - mu).square()
        s2 = sigma.square().clamp_min(1e-6)
        nll = (
            torch.log(sigma)
            + 0.5 * (nu + 1.0) * torch.log1p(r2 / (nu * s2))
            + torch.lgamma(0.5 * nu)
            - torch.lgamma(0.5 * (nu + 1.0))
            + 0.5 * torch.log(nu * math.pi)
        )
        nll_pos = (nll + 8.0).clamp_min(self.eps)
        w = s2.detach() ** self.beta_nll
        return self._masked_mean(w * nll_pos, mask)

    def soft_and_lambda_rankic_loss(
        self,
        alpha_cs: torch.Tensor,
        y_raw: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        b_sz = int(y_raw.shape[0])
        losses: list[torch.Tensor] = []
        for b in range(b_sz):
            mb = mask[b].bool()
            n_ok = int(mb.sum().item())
            if n_ok < 8:
                continue
            yb = y_raw[b, mb]
            ab = alpha_cs[b, mb]
            # O(N log N) true rank target correlation
            order = torch.argsort(yb)
            ranks = torch.empty_like(yb)
            ranks[order] = torch.arange(n_ok, device=yb.device, dtype=torch.float32)
            ranks_n = (ranks - ranks.mean()) / ranks.std(unbiased=False).clamp_min(self.eps)
            ab_n = (ab - ab.mean()) / ab.std(unbiased=False).clamp_min(self.eps)
            corr = (ab_n * ranks_n).mean()
            l_corr = 1.0 - corr

            # Stratified tail LambdaRankIC pairwise upper bound (arXiv:2605.00501)
            k_tail = min(self.lambda_rank_pairs, n_ok // 2)
            if k_tail >= 4:
                lo_idx = order[:k_tail]
                hi_idx = order[-k_tail:]
                diff_s = ab_n[hi_idx] - ab_n[lo_idx]
                w_rank = (ranks[hi_idx] - ranks[lo_idx]) / float(max(n_ok - 1, 1))
                l_pair = (w_rank * F.softplus(-1.5 * diff_s)).mean()
                losses.append(0.75 * l_corr + 0.25 * l_pair)
            else:
                losses.append(l_corr)
        if not losses:
            return torch.tensor(1.0, device=y_raw.device, dtype=torch.float32)
        return torch.stack(losses).mean().clamp_min(self.eps)

    def pooled_soft_mcc_and_macro_f1(
        self,
        dir_logit: torch.Tensor,
        y_raw: torch.Tensor,
        sigma: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = mask.bool()
        if int(m.sum().item()) < 4:
            one = torch.tensor(1.0, device=y_raw.device, dtype=torch.float32)
            return one, one, one
        z = dir_logit[m]
        y_bin = (y_raw[m] > 0.0).float()
        inv_vol = 1.0 / sigma.detach()[m].clamp_min(5e-3)
        inv_vol = (inv_vol / inv_vol.mean().clamp_min(self.eps)).clamp(0.25, 3.0)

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
        loss_mcc = (1.0 - num / den).clamp_min(self.eps)
        f1_pos = (2.0 * tp + self.eps) / (2.0 * tp + fp + fn + self.eps)
        f1_neg = (2.0 * tn + self.eps) / (2.0 * tn + fn + fp + self.eps)
        loss_f1 = (1.0 - 0.5 * (f1_pos + f1_neg)).clamp_min(self.eps)
        loss_bce = F.binary_cross_entropy_with_logits(z, y_bin, weight=inv_vol).clamp_min(self.eps)
        return loss_mcc, loss_f1, loss_bce

    def forward(
        self,
        out: dict[str, torch.Tensor],
        y_raw: torch.Tensor,
        mask: torch.Tensor | None = None,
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
        y_clean = torch.nan_to_num(y_in, nan=0.0, posinf=0.0, neginf=0.0).clamp(-0.15, 0.15)
        mf = m_in.float()
        mu_true = (y_clean * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)

        l_huber = self._masked_mean(
            F.huber_loss(o_in["y_hat"], y_clean, reduction="none", delta=self.huber_delta),
            m_in,
        )
        mu_m = o_in["mu_m"].reshape(-1)
        l_mkt = F.huber_loss(mu_m, mu_true, delta=0.01) + 0.05 * F.binary_cross_entropy_with_logits(
            mu_m / 0.01, (mu_true > 0.0).float()
        )
        l_rank = self.soft_and_lambda_rankic_loss(o_in["alpha_cs"], y_clean, m_in)
        l_mcc, l_f1, l_bce = self.pooled_soft_mcc_and_macro_f1(
            o_in["dir_logit"], y_clean, o_in["sigma"], m_in
        )
        err = y_clean.unsqueeze(-1) - o_in["quantiles"]
        pinball = torch.maximum(self.taus * err, (self.taus - 1.0) * err).mean(dim=-1)
        l_pinball = self._masked_mean(pinball, m_in)
        l_bnll = self.student_t_beta_nll(y_clean, o_in["y_hat"], o_in["sigma"], o_in["nu"], m_in)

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
    ) -> None:
        self.n_tasks = int(n_tasks)
        self.xi = torch.zeros(self.n_tasks, device=device, dtype=torch.float32, requires_grad=True)
        self.opt = torch.optim.Adam([self.xi], lr=float(lr), weight_decay=float(gamma))
        self.ema_decay = float(ema_decay)
        self.eps = float(eps)
        self.prev_ema_log: torch.Tensor | None = None
        self.min_losses = torch.zeros(self.n_tasks, device=device, dtype=torch.float32)

    def task_weights(self) -> torch.Tensor:
        return F.softmax(self.xi.detach(), dim=0)

    def combine_losses(self, losses: torch.Tensor) -> torch.Tensor:
        z = F.softmax(self.xi.detach(), dim=0)
        shifted = (losses.detach() - self.min_losses + self.eps).clamp_min(self.eps)
        c = 1.0 / (z / shifted).sum().clamp_min(self.eps)
        log_l = torch.log((losses - self.min_losses + self.eps).clamp_min(self.eps))
        return (c * z * log_l).sum()

    @torch.no_grad()
    def update_logits(self, curr_losses: torch.Tensor) -> None:
        curr_log = torch.log(
            (curr_losses.detach() - self.min_losses + self.eps).clamp_min(self.eps)
        )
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
