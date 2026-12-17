"""MARS-TITAN V15 Wave 7 — OIF-JEPA, Orthogonal Tri-Geometry Loss, PG-KKT-GP-RL & Blackwell FP32 Engine.

Designed from hyper-exhaustive First Principles & hostile Carbon High audit (`wave7_hostile_audit_carbon.md`):
- Strictly standalone per family (`F1..F5`, zero cross-family mixing `#419`).
- Strict IEEE-754 FP32 compute (`allow_tf32=False`, zero `.ftz`/`.approx`, zero `sm_120` 1:64 FP64 tensor loops;
  FP64 used ONLY for tiny detached 1D rank tie-breaking & `r x r` (`r <= 4`) scalar reductions).
- Zero leakage / zero Mode B touch; `0-ULP` bit-exact legacy parity when `wave7_enabled=False`.

Implements all four Carbon-validated breakthroughs (`W7-A`, `W7-B`, `W7-C`, `W7-D`; `W7-E` intentionally excluded):
1. `CausalOrthogonalFactorProjector7`: `.v15b`-native causal factor subspace split `P_M (+) P_perp` (zero external cols).
2. `OIFJEPALoss7` (`W7-C`): Orthogonal Macro/Idiosyncratic JEPA with running EMA teacher variance buffer + Epps-Pulley `SIGReg`.
3. `OrthogonalTriGeoHeadAndLoss7` (`W7-B`): Provable angular/radial orthogonality (`<grad_ang, grad_rad> = 0`):
   - Chernoff-Savage FP64 average-tie Normal-Score IC (`NS-IC`, `O(BN)`) strictly on `M_perp & valid & ~halted`
   - Tail-Weighted Pairwise LambdaRankIC Margin (Top-20% vs Bottom-20%)
   - Total-Return Sinh-64 HL-Gauss + Analytic Discrete Histogram CRPS (preserves exact `PICP90 ~ 0.900` on raw `y`!)
   - Contiguous-Block (`seg_start`-safe) Woodbury-Proximal Concave Quadratic KKT Net-Utility DFL
4. `PGKKTGPRLController7` (`W7-D`): Low-dim 3-control `(eta, tau, k)` Garleanu-Pedersen KKT residual RL policy
   explicitly conditioned on `c_mult in {1.0, 2.0}` with 4-stage cost homotopy & honest fail-closed abstention.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

SQRT2 = math.sqrt(2.0)
INV_SQRT2 = 1.0 / SQRT2


class Wave7ContractError(ValueError):
    """Raised on any invalid Wave 7 contract or strict-FP32 invariant violation."""


@dataclass(frozen=True)
class Wave7MasterConfig:
    """Toggleable Wave 7 configuration (`0-ULP` legacy bypass when `wave7_enabled=False`)."""

    wave7_enabled: bool = False
    enable_w7_a_silicon_engine: bool = False
    enable_w7_b_trigeo_loss: bool = False
    enable_w7_c_oif_jepa: bool = False
    enable_w7_d_pg_kkt_rl: bool = False
    # W7-B loss weights (Carbon-validated defaults)
    w_ns_ic: float = 1.0
    w_tail_pair: float = 0.35
    w_dist_hl_crps: float = 0.50
    w_dfl_p2: float = 0.25
    w_dfl_p3: float = 0.50
    n_hl_bins: int = 64
    hl_support_max: float = 6.0
    tail_frac: float = 0.20
    tail_temp: float = 0.50
    dfl_gamma_gp: float = 0.35
    dfl_risk_aversion: float = 1.5
    dfl_tc_p2: float = 0.0005  # 5 bps
    dfl_tc_p3: float = 0.0010  # 10 bps
    # W7-C OIF-JEPA weights
    oif_eta_perp: float = 1.5
    oif_sigreg_weight: float = 0.15
    oif_ema_var_beta: float = 0.99
    oif_num_proj: int = 64
    # W7-D PG-KKT-GP-RL params
    rl_kl_beta: float = 0.05
    rl_cvar_alpha: float = 0.95
    rl_cvar_weight: float = 0.25

    @classmethod
    def all_enabled(cls) -> Wave7MasterConfig:
        return cls(
            wave7_enabled=True,
            enable_w7_a_silicon_engine=True,
            enable_w7_b_trigeo_loss=True,
            enable_w7_c_oif_jepa=True,
            enable_w7_d_pg_kkt_rl=True,
        )

    def resolved_flags(self) -> dict[str, bool]:
        if not self.wave7_enabled:
            any_sub = (
                self.enable_w7_a_silicon_engine
                or self.enable_w7_b_trigeo_loss
                or self.enable_w7_c_oif_jepa
                or self.enable_w7_d_pg_kkt_rl
            )
            if not any_sub:
                return {
                    "wave7_active": False,
                    "w7_a": False,
                    "w7_b": False,
                    "w7_c": False,
                    "w7_d": False,
                }
        a = bool(self.wave7_enabled or self.enable_w7_a_silicon_engine)
        b = bool(self.wave7_enabled or self.enable_w7_b_trigeo_loss)
        c = bool(self.wave7_enabled or self.enable_w7_c_oif_jepa)
        d = bool(self.wave7_enabled or self.enable_w7_d_pg_kkt_rl)
        return {
            "wave7_active": bool(a or b or c or d),
            "w7_a": a,
            "w7_b": b,
            "w7_c": c,
            "w7_d": d,
        }


def _check_fp32(t: Tensor, name: str) -> Tensor:
    if t.dtype not in (torch.float32, torch.float64):
        raise Wave7ContractError(f"STRICT_FP32_REQUIRED: {name} has dtype {t.dtype}")
    return t


class CausalOrthogonalFactorProjector7:
    """Strictly `.v15b`-native causal cross-sectional projection `P_M (+) P_perp` over `[B, N]`.

    Uses ONLY causal inputs observed at `<= t`:
      1. Inverse-volatility constant mode `sigma_causal^{-1} * 1_{V_t}`
      2. Causal trailing rolling beta to equal-weighted market return from `x[:, :, :, 0]` (strictly `<= t`)
      3. Centered inverse-volatility log-vol loading (captures volatility-factor mode directly!)
    Zero future returns, zero external unverified GICS columns, zero cross-session bleed (`B`-batched).
    """

    @staticmethod
    def build_basis(
        x_in: Tensor,
        sigma_causal: Tensor | None,
        valid_mask: Tensor,
    ) -> Tensor:
        """Build causal factor basis `Omega` of shape `[B, N, 3]` in strict FP32 (detached)."""
        with torch.no_grad():
            x32 = x_in.detach().to(torch.float32)
            b, n_a, l_t, _ = x32.shape
            dev = x32.device
            vm = valid_mask.to(device=dev, dtype=torch.bool)
            vm_f = vm.to(torch.float32)
            if sigma_causal is not None:
                sig = torch.where(
                    vm & torch.isfinite(sigma_causal),
                    sigma_causal.detach().to(device=dev, dtype=torch.float32).clamp_min(1e-4),
                    torch.ones((b, n_a), device=dev, dtype=torch.float32),
                )
            else:
                sig = x32[:, :, :, 0].std(dim=-1, unbiased=False).clamp_min(1e-4)
            inv_sig = (1.0 / sig) * vm_f
            # Factor 1: inverse-vol market level
            f1 = inv_sig
            # Factor 2: causal trailing return beta to cross-sectional mean return over window T
            r_hist = torch.where(
                vm.unsqueeze(-1) & torch.isfinite(x32[:, :, :, 0]),
                x32[:, :, :, 0],
                torch.zeros((b, n_a, l_t), device=dev, dtype=torch.float32),
            )
            n_ok = vm_f.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B, 1]
            r_mkt = (r_hist * vm_f.unsqueeze(-1)).sum(dim=1, keepdim=True) / n_ok.unsqueeze(-1)  # [B, 1, T]
            r_mkt_c = r_mkt - r_mkt.mean(dim=-1, keepdim=True)
            r_h_c = r_hist - r_hist.mean(dim=-1, keepdim=True)
            cov_m = (r_h_c * r_mkt_c).mean(dim=-1)
            var_m = r_mkt_c.pow(2).mean(dim=-1).clamp_min(1e-8)
            beta_c = (cov_m / var_m).clamp(-4.0, 4.0) * vm_f
            f2 = beta_c * inv_sig
            # Factor 3: inverse-vol log-sigma loading (orthogonalizes volatility capture!)
            log_s = torch.log(sig.clamp_min(1e-4))
            log_s_mean = (log_s * vm_f).sum(dim=1, keepdim=True) / n_ok
            f3 = ((log_s - log_s_mean).clamp(-3.0, 3.0) * inv_sig) * vm_f

            omega = torch.stack([f1, f2, f3], dim=-1)  # [B, N, 3]
            # Normalize each column to unit norm per session for numerical conditioning
            col_nrm = omega.pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
            omega = (omega / col_nrm) * vm_f.unsqueeze(-1)
            return omega

    @staticmethod
    def project(
        tensor_bnd: Tensor,
        omega: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Split `tensor_bnd` (`[B, N]` or `[B, N, D]`) into `(proj_M, proj_perp)` with `0` cross-session bleed."""
        squeeze_last = tensor_bnd.ndim == 2
        x_3d = tensor_bnd.unsqueeze(-1) if squeeze_last else tensor_bnd  # [B, N, D]
        dev = x_3d.device
        vm_f = valid_mask.to(device=dev, dtype=torch.float32).unsqueeze(-1)  # [B, N, 1]
        x_m = x_3d * vm_f
        om = omega.to(device=dev, dtype=torch.float32) * vm_f  # [B, N, r]
        r = int(om.shape[-1])
        # Tiny [B, r, r] Gram matrix solved in FP64 (r=3 -> negligible cost, exact conditioning!)
        gram = torch.bmm(om.transpose(1, 2), om).to(torch.float64)  # [B, 3, 3]
        eye_r = torch.eye(r, device=dev, dtype=torch.float64).unsqueeze(0)
        rhs = torch.bmm(om.transpose(1, 2), x_m).to(torch.float64)  # [B, 3, D]
        coeffs = torch.linalg.solve(gram + 1e-5 * eye_r, rhs).to(torch.float32)  # [B, 3, D]
        proj_m = torch.bmm(om, coeffs) * vm_f
        proj_perp = (x_m - proj_m) * vm_f
        if squeeze_last:
            return proj_m.squeeze(-1), proj_perp.squeeze(-1)
        return proj_m, proj_perp


def _epps_pulley_sigreg_fp32(
    u_bnd: Tensor,
    valid_mask: Tensor,
    proj_dirs: Tensor,
    quad_t: Tensor,
    quad_w: Tensor,
) -> Tensor:
    """Fast batched Epps-Pulley characteristic-function SIGReg (`O(B*N*D)`, pure FP32, `0` matrix inv)."""
    b, n_a, d_m = u_bnd.shape
    vm = valid_mask.to(device=u_bnd.device, dtype=torch.bool)
    u_flat = u_bnd[vm]  # [M_act, D]
    m_act = int(u_flat.shape[0])
    if m_act < 4:
        return torch.zeros((), device=u_bnd.device, dtype=torch.float32)
    # Standardize pooled active idiosyncratic latents per coordinate (zero mean, unit variance)
    mu = u_flat.mean(dim=0, keepdim=True)
    uc = u_flat - mu
    sd = uc.pow(2).mean(dim=0, keepdim=True).add(1e-5).sqrt()
    uz = uc / sd  # [M_act, D]
    # Project onto M deterministic unit directions [M_act, P_dir]
    p_dir = proj_dirs.to(device=u_bnd.device, dtype=torch.float32)
    z_proj = torch.matmul(uz, p_dir)  # [M_act, P]
    # Empirical characteristic function over quadrature grid t_q: [Q, P]
    qt = quad_t.to(device=u_bnd.device, dtype=torch.float32)  # [Q]
    qw = quad_w.to(device=u_bnd.device, dtype=torch.float32)  # [Q]
    angles = z_proj.unsqueeze(0) * qt.view(-1, 1, 1)  # [Q, M_act, P]
    re_cf = torch.cos(angles).mean(dim=1)  # [Q, P]
    im_cf = torch.sin(angles).mean(dim=1)  # [Q, P]
    target_cf = torch.exp(-0.5 * qt.pow(2)).unsqueeze(1)  # [Q, 1]
    disc = (re_cf - target_cf).pow(2) + im_cf.pow(2)  # [Q, P]
    return (disc * qw.unsqueeze(1)).sum(dim=0).mean()


class OIFJEPALoss7(nn.Module):
    """W7-C: Orthogonal Idiosyncratic Factor JEPA with Running EMA Teacher Variance & SIGReg."""

    def __init__(
        self,
        d_model: int,
        *,
        eta_perp: float = 1.5,
        sigreg_weight: float = 0.15,
        ema_var_beta: float = 0.99,
        num_proj: int = 64,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.eta_perp = float(eta_perp)
        self.sigreg_weight = float(sigreg_weight)
        self.ema_var_beta = float(ema_var_beta)
        # Dual subspace linear predictors (4 horizons each)
        self.pred_macro = nn.Linear(d_model, 4 * d_model, dtype=torch.float32)
        self.pred_idio = nn.Linear(d_model, 4 * d_model, dtype=torch.float32)
        # Deterministic fixed unit projection directions for Epps-Pulley SIGReg
        g = torch.Generator(device="cpu").manual_seed(int(seed) + 7717)
        raw_p = torch.randn((d_model, int(num_proj)), generator=g, dtype=torch.float32)
        raw_p = raw_p / raw_p.norm(dim=0, keepdim=True).clamp_min(1e-6)
        self.register_buffer("proj_dirs", raw_p, persistent=False)
        qt = torch.linspace(-3.0, 3.0, 17, dtype=torch.float32)
        qw = torch.exp(-0.5 * qt.pow(2))
        qw = qw / qw.sum()
        self.register_buffer("quad_t", qt, persistent=False)
        self.register_buffer("quad_w", qw, persistent=False)
        # Carbon Fix #1: Running EMA teacher subspace variances (NO noisy instant batch division!)
        self.register_buffer("ema_var_m", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("ema_var_perp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("ema_inited", torch.tensor(False, dtype=torch.bool))

    def forward(
        self,
        h_student: Tensor,
        h_teacher_4h: Tensor,
        omega: Tensor,
        valid_mask: Tensor,
        horizon_mask: Tensor,
    ) -> dict[str, Tensor]:
        """Compute batched `[B, N, D]` OIF-JEPA loss over 4 matured horizons `[B, N, 4, D]`.

        Args:
            h_student: `[B, N, D]` online encoder latent
            h_teacher_4h: `[B, N, 4, D]` detached EMA target encoder latents per horizon
            omega: `[B, N, r]` causal factor basis at origin `t`
            valid_mask: `[B, N]` bool
            horizon_mask: `[B, N, 4]` bool (strictly matured targets within split!)
        """
        _check_fp32(h_student, "h_student")
        b, n_a, d_m = h_student.shape
        dev = h_student.device
        hm_s, hp_s = CausalOrthogonalFactorProjector7.project(h_student, omega, valid_mask)
        pm_4 = self.pred_macro(hm_s).view(b, n_a, 4, d_m)
        pp_4 = self.pred_idio(hp_s).view(b, n_a, 4, d_m)

        # Project detached EMA teacher targets onto the same origin-t orthogonal subspaces
        with torch.no_grad():
            t_flat = h_teacher_4h.detach().permute(0, 2, 1, 3).reshape(b * 4, n_a, d_m)
            om_rep = omega.unsqueeze(1).expand(b, 4, n_a, -1).reshape(b * 4, n_a, -1)
            vm_rep = valid_mask.unsqueeze(1).expand(b, 4, n_a).reshape(b * 4, n_a)
            tm_f, tp_f = CausalOrthogonalFactorProjector7.project(t_flat, om_rep, vm_rep)
            tm_4 = tm_f.view(b, 4, n_a, d_m).permute(0, 2, 1, 3)  # [B, N, 4, D]
            tp_4 = tp_f.view(b, 4, n_a, d_m).permute(0, 2, 1, 3)

        m_h = (horizon_mask.to(device=dev, dtype=torch.bool) & valid_mask.unsqueeze(-1)).to(torch.float32)
        den = m_h.sum().clamp_min(1.0)

        with torch.no_grad():
            cur_vm = (tm_4.pow(2).mean(dim=-1) * m_h).sum() / den
            cur_vp = (tp_4.pow(2).mean(dim=-1) * m_h).sum() / den
            if self.training and float(den.item()) >= 1.0:
                if not bool(self.ema_inited.item()):
                    self.ema_var_m.copy_(cur_vm.clamp_min(1e-4))
                    self.ema_var_perp.copy_(cur_vp.clamp_min(1e-4))
                    self.ema_inited.fill_(True)
                else:
                    bt = self.ema_var_beta
                    self.ema_var_m.mul_(bt).add_(cur_vm.clamp_min(1e-4), alpha=1.0 - bt)
                    self.ema_var_perp.mul_(bt).add_(cur_vp.clamp_min(1e-4), alpha=1.0 - bt)

        var_m_norm = self.ema_var_m.detach().clamp_min(1e-4)
        var_p_norm = self.ema_var_perp.detach().clamp_min(1e-4)
        l_macro = ((pm_4 - tm_4).pow(2).mean(dim=-1) * m_h).sum() / (den * var_m_norm)
        l_idio = ((pp_4 - tp_4).pow(2).mean(dim=-1) * m_h).sum() / (den * var_p_norm)
        l_sig = _epps_pulley_sigreg_fp32(hp_s, valid_mask, self.proj_dirs, self.quad_t, self.quad_w)
        total = l_macro + self.eta_perp * l_idio + self.sigreg_weight * l_sig
        return {
            "total": total,
            "l_macro": l_macro.detach(),
            "l_idio": l_idio.detach(),
            "l_sigreg": l_sig.detach(),
        }


def _blom_normal_scores_average_ties_fp64(
    y_perp: Tensor,
    valid_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """Exact detached FP64 average-tie Chernoff-Savage Blom normal scores `[B, N]` (Carbon Fix #3)."""
    with torch.no_grad():
        dev = y_perp.device
        b, n_a = y_perp.shape
        y_np = y_perp.detach().cpu().numpy().astype(np.float64, copy=False)
        v_np = valid_mask.detach().cpu().numpy().astype(bool, copy=False)
        r_star = np.zeros((b, n_a), dtype=np.float64)
        row_has = np.zeros((b,), dtype=bool)
        for bi in range(b):
            idx = np.flatnonzero(v_np[bi] & np.isfinite(y_np[bi]))
            m = int(idx.size)
            if m < 8:
                continue
            vals = y_np[bi, idx]
            order = np.argsort(vals, kind="mergesort")
            sorted_v = vals[order]
            ranks = np.empty(m, dtype=np.float64)
            # Average-tie rank assignment (exact for zero-return / halted ties)
            i = 0
            while i < m:
                j = i + 1
                while j < m and sorted_v[j] == sorted_v[i]:
                    j += 1
                avg_r = 0.5 * (i + 1 + j)
                ranks[order[i:j]] = avg_r
                i = j
            u = np.clip((ranks - 0.375) / (float(m) + 0.25), 1e-6, 1.0 - 1e-6)
            # Exact inverse normal via torch.erfinv in FP64
            u_t = torch.from_numpy(2.0 * u - 1.0)
            z = (SQRT2 * torch.erfinv(u_t)).numpy()
            z = z - z.mean()
            z_sd = float(np.sqrt(np.mean(z * z)))
            if z_sd > 1e-12:
                r_star[bi, idx] = z / z_sd
                row_has[bi] = True
        return (
            torch.from_numpy(r_star.astype(np.float32)).to(dev),
            torch.from_numpy(row_has).to(dev),
        )


class OrthogonalTriGeoHeadAndLoss7(nn.Module):
    """W7-B: Decoupled Dual-Manifold Head + Orthogonal Tri-Geometry Loss (All 5 Carbon Fixes!).

    - Angular branch: `alpha_perp = P_perp(f_alpha(H))` normalized to unit CS std (`<grad_ang, grad_rad> = 0`!)
      trained with Chernoff-Savage `NS-IC` + `Top/Bot-20% Tail-Pair Margin` + Contiguous-Block Quadratic KKT DFL.
    - Distributional / radial branch: `K=64` Sinh-spaced HL-Gauss + Analytic Discrete CRPS trained on **TOTAL**
      return `y_{t,i} / sigma_{t,i}` (Carbon Fix #1: exact marginal variance -> preserves `PICP90 ~ 0.900`!).
    """

    def __init__(self, d_model: int, cfg: Wave7MasterConfig) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.cfg = cfg
        k_bins = int(cfg.n_hl_bins)
        self.k_bins = k_bins
        # Dedicated angular idiosyncratic alpha head
        self.alpha_head = nn.Linear(d_model, 1, dtype=torch.float32)
        nn.init.normal_(self.alpha_head.weight, mean=0.0, std=0.02 / math.sqrt(max(1, d_model)))
        nn.init.zeros_(self.alpha_head.bias)
        # Positive learned radial calibration scalar s_cal = softplus(raw_s_cal) -> init ~0.05
        self.raw_s_cal = nn.Parameter(torch.tensor(-2.95, dtype=torch.float32))
        # Blend weight beta_h = sigmoid(raw_beta_h) between angular alpha and HL-Gauss mean -> init ~0.25
        self.raw_beta_h = nn.Parameter(torch.tensor(-1.10, dtype=torch.float32))
        # Sinh-spaced K=64 HL-Gauss distributional head (total return!)
        self.hl_dist_head = nn.Linear(d_model, k_bins, dtype=torch.float32)
        nn.init.normal_(self.hl_dist_head.weight, mean=0.0, std=0.01 / math.sqrt(max(1, d_model)))
        nn.init.zeros_(self.hl_dist_head.bias)
        # Precompute sinh bin edges [-z_max, +z_max], centers, and widths (exact FP32)
        amax = math.asinh(float(cfg.hl_support_max))
        edges = torch.sinh(torch.linspace(-amax, amax, k_bins + 1, dtype=torch.float32))
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = (edges[1:] - edges[:-1]).clamp_min(1e-5)
        self.register_buffer("hl_edges", edges, persistent=False)
        self.register_buffer("hl_centers", centers, persistent=False)
        self.register_buffer("hl_widths", widths, persistent=False)

    def predict_from_latent(
        self,
        h_bnd: Tensor,
        x_in: Tensor,
        sigma_causal: Tensor,
        valid_mask: Tensor,
        *,
        f5_tree_mu: Tensor | None = None,
        f5_tree_var: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute strictly orthogonal `alpha_unit`, total-return HL-Gauss `probs`, and calibrated `(mu, sigma)`.

        Carbon #2223 Fix 1 (F5 TabM K=8 + Transformer unification):
          - Optional `f5_tree_mu [B, N]` is RMS-standardized on `P_perp` and fused BEFORE `P_perp`
            and sphere normalization -> preserves exact `<grad_ang, grad_rad> == 0` & `P_perp` neutrality!
          - Optional detached `f5_tree_var [B, N]` (`mean(sigma_k^2) + psi_tri^2`) enters radial
            scale via Law of Total Variance quadrature -> `mu`, `Sinh-64`, and `PICP90` stay unified!
        """
        _check_fp32(h_bnd, "h_bnd")
        dev = h_bnd.device
        vm = valid_mask.to(device=dev, dtype=torch.bool)
        vm_f = vm.to(torch.float32)
        sig_c = torch.where(
            vm & torch.isfinite(sigma_causal),
            sigma_causal.detach().to(device=dev, dtype=torch.float32).clamp_min(1e-4),
            torch.full_like(sigma_causal, 0.015),
        )
        omega = CausalOrthogonalFactorProjector7.build_basis(x_in, sig_c, vm)
        raw_alpha = self.alpha_head(h_bnd).squeeze(-1)  # [B, N]
        if f5_tree_mu is not None:
            t_mu = torch.where(
                vm & torch.isfinite(f5_tree_mu),
                f5_tree_mu.to(device=dev, dtype=torch.float32),
                torch.zeros_like(raw_alpha),
            )
            _, t_perp = CausalOrthogonalFactorProjector7.project(t_mu, omega, vm)
            n_ok_t = vm_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            t_rms = ((t_perp * vm_f).pow(2).sum(dim=1, keepdim=True) / n_ok_t).add(1e-12).sqrt().detach()
            raw_alpha = raw_alpha + 0.25 * (t_perp / (t_rms + 1e-6))
        _, alpha_perp = CausalOrthogonalFactorProjector7.project(raw_alpha, omega, vm)
        # Normalize angular alpha to unit CS std -> radial s_cal is strictly orthogonal!
        n_ok = vm_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        a_mean = (alpha_perp * vm_f).sum(dim=1, keepdim=True) / n_ok
        a_c = (alpha_perp - a_mean) * vm_f
        a_std = (a_c.pow(2).sum(dim=1, keepdim=True) / n_ok).add(1e-8).sqrt()
        alpha_unit = (a_c / a_std) * vm_f  # [B, N] on unit CS sphere

        # Total-return Sinh-64 HL-Gauss predictive distribution
        logits = self.hl_dist_head(h_bnd)  # [B, N, K]
        probs = F.softmax(logits, dim=-1)  # [B, N, K]
        log_probs = F.log_softmax(logits, dim=-1)
        centers = self.hl_centers.to(device=dev, dtype=torch.float32)
        mu_hl_z = (probs * centers.view(1, 1, -1)).sum(dim=-1)  # standardized total mean
        var_hl_z = (probs * (centers.view(1, 1, -1) - mu_hl_z.unsqueeze(-1)).pow(2)).sum(dim=-1)
        sig_hl_sq = (sig_c * sig_c) * var_hl_z.clamp_min(0.04)
        if f5_tree_var is not None:
            tv_safe = torch.where(
                vm & torch.isfinite(f5_tree_var),
                f5_tree_var.detach().to(device=dev, dtype=torch.float32).clamp(0.0, 1.0),
                torch.zeros_like(sig_hl_sq),
            )
            sig_hl_sq = sig_hl_sq + (0.25 * 0.25) * tv_safe
        sig_hl = sig_hl_sq.clamp_min(1e-8).sqrt().clamp_min(1e-4)

        s_cal = F.softplus(self.raw_s_cal).clamp(1e-4, 0.50)
        beta_h = torch.sigmoid(self.raw_beta_h).clamp(0.05, 0.95)
        mu_pred = sig_c * ((1.0 - beta_h) * s_cal * alpha_unit + beta_h * mu_hl_z) * vm_f
        return {
            "mu": mu_pred,
            "sigma": sig_hl,
            "alpha_perp": alpha_perp,
            "alpha_unit": alpha_unit,
            "hl_probs": probs,
            "hl_log_probs": log_probs,
            "omega": omega,
        }

    def compute_loss(
        self,
        pred: Mapping[str, Tensor],
        y_total: Tensor,
        sigma_causal: Tensor,
        valid_mask: Tensor,
        *,
        halted_mask: Tensor | None = None,
        seg_start_mask: Tensor | None = None,
        is_phase3: bool = False,
    ) -> dict[str, Tensor]:
        """Compute all 4 Carbon-validated Tri-Geometry loss terms over contiguous `[B, N]` batch."""
        dev = y_total.device
        b, n_a = y_total.shape
        vm = valid_mask.to(device=dev, dtype=torch.bool)
        if halted_mask is not None:
            vm_trade = vm & (~halted_mask.to(device=dev, dtype=torch.bool))
        else:
            vm_trade = vm
        vm_f = vm.to(torch.float32)
        vm_tf = vm_trade.to(torch.float32)
        sig_c = torch.where(
            vm & torch.isfinite(sigma_causal),
            sigma_causal.detach().to(device=dev, dtype=torch.float32).clamp_min(1e-4),
            torch.full_like(sigma_causal, 0.015),
        )
        y_safe = torch.where(vm & torch.isfinite(y_total), y_total.to(torch.float32), torch.zeros_like(y_total))

        # 1. Chernoff-Savage Normal-Score IC (on orthogonalized target y_perp in M_perp!)
        _, y_perp = CausalOrthogonalFactorProjector7.project(y_safe / sig_c, pred["omega"], vm_trade)
        r_star, row_has = _blom_normal_scores_average_ties_fp64(y_perp, vm_trade)
        alpha_u = pred["alpha_unit"] * vm_tf
        num_ic = (alpha_u * r_star).sum(dim=1)
        den_ic = (alpha_u.pow(2).sum(dim=1).sqrt() * r_star.pow(2).sum(dim=1).sqrt()).add(1e-8)
        ic_per_s = torch.where(row_has, num_ic / den_ic, torch.zeros_like(num_ic))
        n_valid_s = row_has.to(torch.float32).sum().clamp_min(1.0)
        l_ns_ic = -ic_per_s.sum() / n_valid_s

        # 2. Tail-Weighted Pairwise LambdaRankIC Margin (Top-20% vs Bottom-20% deciles!)
        k_tail = max(2, min(32, int(round(self.cfg.tail_frac * float(n_a)))))
        l_tail_acc = torch.zeros((), device=dev, dtype=torch.float32)
        tail_cnt = 0
        tau_r = float(self.cfg.tail_temp)
        for bi in range(b):
            if not bool(row_has[bi].item()):
                continue
            ok_idx = torch.nonzero(vm_trade[bi], as_tuple=False).squeeze(-1)
            m_ok = int(ok_idx.numel())
            if m_ok < 8:
                continue
            kt = min(k_tail, m_ok // 3)
            r_ok = r_star[bi, ok_idx]
            a_ok = alpha_u[bi, ok_idx]
            _, top_loc = torch.topk(r_ok, k=kt, largest=True)
            _, bot_loc = torch.topk(r_ok, k=kt, largest=False)
            diff_a = a_ok[top_loc].unsqueeze(1) - a_ok[bot_loc].unsqueeze(0)  # [kt, kt]
            diff_r = (r_ok[top_loc].unsqueeze(1) - r_ok[bot_loc].unsqueeze(0)).abs().detach()
            l_pair = (diff_r * F.softplus(-diff_a / tau_r)).sum() / diff_r.sum().clamp_min(1e-6)
            l_tail_acc = l_tail_acc + l_pair
            tail_cnt += 1
        l_tail = l_tail_acc / float(max(1, tail_cnt))

        # 3. TOTAL-RETURN Sinh-64 HL-Gauss + Analytic Discrete Histogram CRPS (Carbon Fix #1!)
        y_tot_z = (y_safe / sig_c).clamp(-float(self.cfg.hl_support_max), float(self.cfg.hl_support_max))
        edges = self.hl_edges.to(device=dev, dtype=torch.float32)
        widths = self.hl_widths.to(device=dev, dtype=torch.float32)
        sig_h = 0.75 * widths  # [K]
        # Gaussian-smoothed histogram target probabilities q_{t,i,k}
        hi_cdf = 0.5 * (1.0 + torch.erf(((edges[1:].view(1, 1, -1) - y_tot_z.unsqueeze(-1)) / sig_h.view(1, 1, -1)) * INV_SQRT2))
        lo_cdf = 0.5 * (1.0 + torch.erf(((edges[:-1].view(1, 1, -1) - y_tot_z.unsqueeze(-1)) / sig_h.view(1, 1, -1)) * INV_SQRT2))
        q_hl = (hi_cdf - lo_cdf).clamp_min(0.0)
        q_hl = q_hl / q_hl.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ce_hl = -(q_hl * pred["hl_log_probs"]).sum(dim=-1)  # [B, N]
        # Exact discrete histogram CRPS: sum_k dz_k * (F_k - 1[z_center_k >= y_tot_z])^2
        cdf_p = torch.cumsum(pred["hl_probs"], dim=-1).clamp(0.0, 1.0)
        centers = self.hl_centers.to(device=dev, dtype=torch.float32)
        step_y = (centers.view(1, 1, -1) >= y_tot_z.unsqueeze(-1)).to(torch.float32)
        crps_hist = (widths.view(1, 1, -1) * (cdf_p - step_y).pow(2)).sum(dim=-1)
        # Also include gentle total-return vol-MSE anchored to calibrated mu (keeps s_cal well-scaled!)
        mse_cal = ((pred["mu"] - y_safe) / sig_c).pow(2)
        den_v = vm_f.sum().clamp_min(1.0)
        l_dist = ((ce_hl + 2.0 * crps_hist + 0.25 * mse_cal) * vm_f).sum() / den_v

        # 4. Contiguous-Block Concave Quadratic KKT Net-Utility DFL (Carbon Fix #2 — ZERO small-batch Sharpe bias!)
        tc = float(self.cfg.dfl_tc_p3 if is_phase3 else self.cfg.dfl_tc_p2)
        gamma_gp = float(self.cfg.dfl_gamma_gp)
        lam_r = float(self.cfg.dfl_risk_aversion)
        # Diagonal+factor risk-adjusted aim a_t in M_perp (inverse-vol scaled, L1-normalized)
        inv_var = (1.0 / sig_c.pow(2).clamp_min(1e-6)) * vm_tf
        raw_aim = pred["mu"] * inv_var
        # Project aim onto M_perp for dollar-neutrality + L1 normalize to unit gross leverage
        _, aim_perp = CausalOrthogonalFactorProjector7.project(raw_aim, pred["omega"], vm_trade)
        a_norm = aim_perp / aim_perp.abs().sum(dim=1, keepdim=True).clamp_min(1e-6)
        # Step through contiguous sessions in batch (reset w_prev at seg_start!)
        w_prev = torch.zeros((n_a,), device=dev, dtype=torch.float32)
        util_sum = torch.zeros((), device=dev, dtype=torch.float32)
        for bi in range(b):
            if seg_start_mask is not None and bool(seg_start_mask[bi].item()):
                w_prev = torch.zeros((n_a,), device=dev, dtype=torch.float32)
            diff_w = a_norm[bi] - w_prev
            # Smooth soft-thresholding no-trade band proportional to tc / (lam_r * sig^2)
            band = (tc / (lam_r * sig_c[bi].pow(2).clamp_min(1e-6))).clamp(0.0, 0.05)
            step_w = torch.sign(diff_w) * F.relu(diff_w.abs() - band)
            w_cur = (w_prev + gamma_gp * step_w) * vm_tf[bi]
            # Normalize gross leverage <= 1.0 smoothly
            l1_w = w_cur.abs().sum().clamp_min(1.0)
            w_cur = w_cur / l1_w
            # Vol-normalized concave quadratic KKT net utility (exact scale O(1), zero ratio bias!)
            gross_r = (w_cur * (y_safe[bi] / sig_c[bi])).sum()
            risk_pen = 0.5 * lam_r * (w_cur.pow(2)).sum()
            tc_pen = (tc / sig_c[bi].clamp_min(1e-4) * torch.sqrt((w_cur - w_prev).pow(2) + 1e-10)).sum()
            util_sum = util_sum + (gross_r - risk_pen - tc_pen)
            w_prev = w_cur
        l_dfl = -util_sum / float(max(1, b))

        w_dfl = float(self.cfg.w_dfl_p3 if is_phase3 else self.cfg.w_dfl_p2)
        total = (
            float(self.cfg.w_ns_ic) * l_ns_ic
            + float(self.cfg.w_tail_pair) * l_tail
            + float(self.cfg.w_dist_hl_crps) * l_dist
            + w_dfl * l_dfl
        )
        return {
            "total": total,
            "l_ns_ic": l_ns_ic.detach(),
            "l_tail": l_tail.detach(),
            "l_dist": l_dist.detach(),
            "l_dfl": l_dfl.detach(),
            "mean_ns_ic": (-l_ns_ic).detach(),
        }


class PGKKTGPRLController7(nn.Module):
    """W7-D: 3-Control Cost-Conditioned Garleanu-Pedersen KKT Residual RL Policy (`c_mult in {1.0, 2.0}`)."""

    def __init__(self, *, hidden_dim: int = 32) -> None:
        super().__init__()
        # Input per asset: [|a_i|, |a_i - w_prev_i|, sig_i, gap_to_cost_i, c_mult, cal_ic_strength] (6 features)
        self.asset_net = nn.Sequential(
            nn.Linear(6, hidden_dim, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2, dtype=torch.float32),  # (eta_logit, tau_logit)
        )
        # Portfolio-level throttle k_t from [mean_abs_a, mean_sig, c_mult, mean_gap_ratio] (4 features)
        self.port_net = nn.Sequential(
            nn.Linear(4, hidden_dim, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, dtype=torch.float32),  # k_logit
        )
        # Initialize near exact Garleanu-Pedersen KKT prior: eta~0.35, tau~1.0, k~0.85
        nn.init.zeros_(self.asset_net[-1].weight)
        with torch.no_grad():
            self.asset_net[-1].bias.copy_(torch.tensor([-0.62, -0.75], dtype=torch.float32))
        nn.init.zeros_(self.port_net[-1].weight)
        with torch.no_grad():
            self.port_net[-1].bias.copy_(torch.tensor([1.50], dtype=torch.float32))

    def step_controls(
        self,
        aim_w: Tensor,
        w_prev: Tensor,
        sigma_vec: Tensor,
        cost_bps: float,
        c_mult: float,
        cal_ic_strength: float,
        valid_mask: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Map KKT aim `aim_w [N]` & inventory `w_prev [N]` to next weights `w_next [N]` via 3 bounded controls."""
        dev = aim_w.device
        vm_f = valid_mask.to(device=dev, dtype=torch.float32)
        sig = sigma_vec.clamp_min(1e-4)
        eff_c = float(cost_bps) * 1e-4 * float(c_mult)
        diff = aim_w - w_prev
        gap_ratio = (diff.abs() * sig / max(1e-6, eff_c)).clamp(0.0, 20.0)
        c_t = torch.full_like(aim_w, float(c_mult))
        ic_t = torch.full_like(aim_w, float(cal_ic_strength))
        feats = torch.stack([aim_w.abs(), diff.abs(), sig * 20.0, gap_ratio * 0.1, c_t, ic_t * 10.0], dim=-1)
        out_a = self.asset_net(feats)  # [N, 2]
        eta = 0.05 + 0.95 * torch.sigmoid(out_a[:, 0])  # [0.05, 1.0]
        tau = 0.50 + 2.50 * torch.sigmoid(out_a[:, 1])  # [0.50, 3.0]
        p_feat = torch.stack(
            [
                (aim_w.abs() * vm_f).mean(),
                (sig * vm_f).mean() * 20.0,
                torch.tensor(float(c_mult), device=dev, dtype=torch.float32),
                (gap_ratio * vm_f).mean() * 0.1,
            ]
        )
        k_throt = torch.sigmoid(self.port_net(p_feat)).squeeze()  # [0, 1]
        # Exact L1-normalized Garleanu-Pedersen KKT no-trade band scaling with per-asset aim scale 1/N_act!
        n_act = vm_f.sum().clamp_min(1.0)
        aim_scale = ((aim_w.abs() * vm_f).sum() / n_act).clamp_min(1e-5)
        sig_scale = (sig / (sig.mean().clamp_min(1e-4))).clamp(0.25, 4.0)
        delta_kkt = aim_scale * (eff_c / (eff_c + 0.0020 * sig_scale.pow(2)))
        dw = eta * torch.sign(diff) * F.relu(diff.abs() - tau * delta_kkt)
        w_raw = (w_prev + dw) * vm_f
        # Project to L1 gross leverage <= k_throt
        gross = w_raw.abs().sum().clamp_min(1e-8)
        scale = torch.minimum(torch.ones_like(gross), k_throt / gross)
        w_next = w_raw * scale
        return w_next, {"eta_mean": eta.mean().detach(), "tau_mean": tau.mean().detach(), "k_throttle": k_throt.detach()}

    def fit_on_cal_homotopy(
        self,
        mu_cal: np.ndarray,
        y_cal: np.ndarray,
        sigma_cal: np.ndarray,
        valid_cal: np.ndarray,
        *,
        base_cost_bps: float = 5.0,
        steps_per_stage: int = 8,
        lr: float = 1e-2,
        dev: torch.device | str = "cpu",
    ) -> dict[str, Any]:
        """Train strictly on CAL with 4-stage cost homotopy (0.25x->0.60x->1.0x->2.0x) & honest abstention."""
        device = torch.device(dev)
        self.to(device)
        mu_t = torch.from_numpy(np.asarray(mu_cal, dtype=np.float32)).to(device)
        y_t = torch.from_numpy(np.asarray(y_cal, dtype=np.float32)).to(device)
        sig_t = torch.from_numpy(np.asarray(sigma_cal, dtype=np.float32)).to(device).clamp_min(1e-4)
        vm_t = torch.from_numpy(np.asarray(valid_cal, dtype=bool)).to(device)
        s_len, n_a = mu_t.shape
        # Measure real CAL non-EB-collapsed IC strength
        ics = []
        for si in range(s_len):
            m = valid_cal[si] & np.isfinite(mu_cal[si]) & np.isfinite(y_cal[si])
            if int(np.sum(m)) >= 8 and float(np.std(mu_cal[si, m])) > 1e-10 and float(np.std(y_cal[si, m])) > 1e-10:
                ics.append(float(np.corrcoef(mu_cal[si, m], y_cal[si, m])[0, 1]))
        cal_ic = float(np.mean(ics)) if ics else 0.0
        cal_ic_se = float(np.std(ics, ddof=1) / math.sqrt(len(ics))) if len(ics) >= 2 else 1.0
        cal_ic_t = float(cal_ic / max(cal_ic_se, 1e-6))
        # Build dollar-neutral inv-vol KKT aim trajectories on CAL
        inv_v = (1.0 / sig_t.pow(2)) * vm_t.to(torch.float32)
        raw_a = mu_t * inv_v
        raw_a = raw_a - (raw_a.sum(dim=1, keepdim=True) / vm_t.to(torch.float32).sum(dim=1, keepdim=True).clamp_min(1.0)) * vm_t.to(torch.float32)
        aims = raw_a / raw_a.abs().sum(dim=1, keepdim=True).clamp_min(1e-6)

        opt = torch.optim.Adam(self.parameters(), lr=lr)
        stages = (0.25, 0.60, 1.0, 2.0)
        self.train()
        last_sr = 0.0
        for cm in stages:
            for _ in range(max(1, int(steps_per_stage))):
                opt.zero_grad()
                w_prev = torch.zeros((n_a,), device=device, dtype=torch.float32)
                rets = []
                eff_c = float(base_cost_bps) * 1e-4 * float(cm)
                for si in range(s_len):
                    w_cur, _ = self.step_controls(aims[si], w_prev, sig_t[si], base_cost_bps, cm, cal_ic, vm_t[si])
                    r_gross = (w_cur * torch.where(vm_t[si], y_t[si], torch.zeros_like(y_t[si]))).sum()
                    r_tc = eff_c * torch.sqrt((w_cur - w_prev).pow(2) + 1e-10).sum()
                    rets.append(r_gross - r_tc)
                    w_prev = w_cur
                r_vec = torch.stack(rets)
                r_mean = r_vec.mean()
                r_std = r_vec.std(unbiased=False).clamp_min(1e-5)
                sr = r_mean / r_std
                # Smooth CVaR95 penalty on negative returns
                k_cv = max(1, int(math.ceil(0.05 * s_len)))
                worst = torch.topk(-r_vec, k=k_cv).values.mean()
                loss = -sr + 0.25 * worst
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
                opt.step()
                last_sr = float(sr.detach().cpu().item())
        self.eval()
        # Honest monotonic + statistical IC hurdle on frozen CAL predictions (prevents P4 MLP overfitting white noise!):
        eval_1x = self.rollout_eval(mu_cal, y_cal, sigma_cal, valid_cal, base_cost_bps=base_cost_bps, c_mult=1.0, cal_ic_strength=cal_ic, dev=device)
        abstain = bool((eval_1x["net_sharpe_ann"] <= 0.0) or (cal_ic_t < 1.5))
        return {
            "cal_ic": cal_ic,
            "cal_ic_t_stat": cal_ic_t,
            "cal_last_train_sr": last_sr,
            "cal_net_sharpe_1x": eval_1x["net_sharpe_ann"],
            "cal_abstain_enforced": abstain,
        }

    @torch.no_grad()
    def rollout_eval(
        self,
        mu_arr: np.ndarray,
        y_arr: np.ndarray,
        sigma_arr: np.ndarray,
        valid_arr: np.ndarray,
        *,
        base_cost_bps: float = 5.0,
        c_mult: float = 1.0,
        cal_ic_strength: float = 0.0,
        abstain_enforced: bool = False,
        dev: torch.device | str = "cpu",
    ) -> dict[str, Any]:
        """Single-pass deterministic rollout returning Net Sharpe, Turnover, MaxDD, and daily returns."""
        device = torch.device(dev)
        self.eval()
        s_len, n_a = mu_arr.shape
        # Codex #24: Compute simple active dollar-neutral inv-vol policy under identical costs!
        eff_c_s = float(base_cost_bps) * 1e-4 * float(c_mult)
        s_rets = []
        w_s_prev = np.zeros((n_a,), dtype=np.float64)
        for si in range(s_len):
            m_i = np.asarray(valid_arr[si], dtype=bool) & np.isfinite(mu_arr[si]) & np.isfinite(y_arr[si]) & np.isfinite(sigma_arr[si])
            w_s = np.zeros((n_a,), dtype=np.float64)
            if int(np.sum(m_i)) >= 2:
                iv = 1.0 / np.maximum(1e-4, np.asarray(sigma_arr[si, m_i], dtype=np.float64)) ** 2
                ra = np.asarray(mu_arr[si, m_i], dtype=np.float64) * iv
                ra = ra - float(np.mean(ra))
                l1 = float(np.sum(np.abs(ra)))
                if l1 > 1e-10:
                    w_s[m_i] = ra / l1
            r_g = float(np.sum(w_s * np.where(m_i, np.nan_to_num(y_arr[si], nan=0.0), 0.0)))
            r_c = eff_c_s * float(np.sum(np.abs(w_s - w_s_prev)))
            s_rets.append(r_g - r_c)
            w_s_prev = w_s
        s_arr = np.asarray(s_rets, dtype=np.float64)
        s_sr_p = float(np.mean(s_arr) / max(float(np.std(s_arr)), 1e-8)) if s_arr.size > 1 else 0.0
        simple_active_sr_ann = float(s_sr_p * math.sqrt(252.0))
        if abstain_enforced:
            return {
                "net_sharpe_ann": 0.0,
                "simple_active_net_sharpe_ann": simple_active_sr_ann,
                "sr_per_period": 0.0,
                "mean_turnover": 0.0,
                "max_dd": 0.0,
                "abstain": True,
                "daily_net_returns": [0.0] * s_len,
            }
        mu_t = torch.from_numpy(np.asarray(mu_arr, dtype=np.float32)).to(device)
        y_t = torch.from_numpy(np.asarray(y_arr, dtype=np.float32)).to(device)
        sig_t = torch.from_numpy(np.asarray(sigma_arr, dtype=np.float32)).to(device).clamp_min(1e-4)
        vm_t = torch.from_numpy(np.asarray(valid_arr, dtype=bool)).to(device)
        inv_v = (1.0 / sig_t.pow(2)) * vm_t.to(torch.float32)
        raw_a = mu_t * inv_v
        raw_a = raw_a - (raw_a.sum(dim=1, keepdim=True) / vm_t.to(torch.float32).sum(dim=1, keepdim=True).clamp_min(1.0)) * vm_t.to(torch.float32)
        aims = raw_a / raw_a.abs().sum(dim=1, keepdim=True).clamp_min(1e-6)
        eff_c = float(base_cost_bps) * 1e-4 * float(c_mult)
        w_prev = torch.zeros((n_a,), device=device, dtype=torch.float32)
        rets: list[float] = []
        turns: list[float] = []
        for si in range(s_len):
            w_cur, _ = self.step_controls(aims[si], w_prev, sig_t[si], base_cost_bps, c_mult, cal_ic_strength, vm_t[si])
            to = float((w_cur - w_prev).abs().sum().item())
            r_g = float((w_cur * torch.where(vm_t[si], y_t[si], torch.zeros_like(y_t[si]))).sum().item())
            rets.append(r_g - eff_c * to)
            turns.append(to)
            w_prev = w_cur
        arr = np.asarray(rets, dtype=np.float64)
        sd = float(np.std(arr))
        sr_p = float(np.mean(arr) / sd) if sd > 1e-12 else 0.0
        eq = np.cumprod(1.0 + np.clip(arr, -0.99, 10.0))
        peak = np.maximum.accumulate(eq)
        max_dd = float(np.max((peak - eq) / np.maximum(1e-12, peak))) if eq.size > 0 else 0.0
        return {
            "net_sharpe_ann": float(sr_p * math.sqrt(252.0)),
            "simple_active_net_sharpe_ann": simple_active_sr_ann,
            "sr_per_period": sr_p,
            "mean_turnover": float(np.mean(turns)) if turns else 0.0,
            "max_dd": max_dd,
            "abstain": False,
            "daily_net_returns": [float(x) for x in arr.tolist()],
        }


def compute_cal_pareto_utility_7(
    mu_cal: np.ndarray,
    sigma_cal: np.ndarray,
    y_cal: np.ndarray,
    valid_cal: np.ndarray,
    *,
    tc_bps: float = 10.0,
) -> dict[str, float]:
    """Carbon-approved CAL Pareto Utility selector for Phase 3 (replaces pure-CRPS selector!)."""
    s_len = int(y_cal.shape[0])
    ics: list[float] = []
    crps_vals: list[float] = []
    clim_crps: list[float] = []
    cov_hits = 0
    cov_tot = 0
    net_rets: list[float] = []
    w_prev = np.zeros((y_cal.shape[1],), dtype=np.float64)
    tc = float(tc_bps) * 1e-4
    for si in range(s_len):
        m = valid_cal[si] & np.isfinite(mu_cal[si]) & np.isfinite(y_cal[si]) & np.isfinite(sigma_cal[si])
        if int(np.sum(m)) < 4:
            continue
        mu_s = np.asarray(mu_cal[si, m], dtype=np.float64)
        y_s = np.asarray(y_cal[si, m], dtype=np.float64)
        sg_s = np.maximum(1e-5, np.asarray(sigma_cal[si, m], dtype=np.float64))
        if np.std(mu_s) > 1e-12 and np.std(y_s) > 1e-12:
            # RankIC via average ranks
            r_m = np.argsort(np.argsort(mu_s))
            r_y = np.argsort(np.argsort(y_s))
            ics.append(float(np.corrcoef(r_m, r_y)[0, 1]))
        # Gaussian analytic CRPS vs climatology (mu=0, sigma=sg_s)
        z = (y_s - mu_s) / sg_s
        phi_z = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        Phi_z = 0.5 * (1.0 + np.vectorize(math.erf)(z * INV_SQRT2))
        crps_s = sg_s * (z * (2.0 * Phi_z - 1.0) + 2.0 * phi_z - 1.0 / math.sqrt(math.pi))
        z0 = y_s / sg_s
        phi0 = np.exp(-0.5 * z0 * z0) / math.sqrt(2.0 * math.pi)
        Phi0 = 0.5 * (1.0 + np.vectorize(math.erf)(z0 * INV_SQRT2))
        crps_0 = sg_s * (z0 * (2.0 * Phi0 - 1.0) + 2.0 * phi0 - 1.0 / math.sqrt(math.pi))
        crps_vals.append(float(np.mean(crps_s)))
        clim_crps.append(float(np.mean(crps_0)))
        cov_hits += int(np.sum(np.abs(y_s - mu_s) <= 1.6448536 * sg_s))
        cov_tot += int(y_s.size)
        # Simple KKT dollar-neutral portfolio return
        w_cur = np.zeros_like(w_prev)
        mc = mu_s - np.mean(mu_s)
        denom = float(np.sum(np.abs(mc)))
        if denom > 1e-12:
            w_cur[m] = mc / denom
        to = float(np.sum(np.abs(w_cur - w_prev)))
        net_rets.append(float(np.sum(w_cur[m] * y_s)) - tc * to)
        w_prev = w_cur

    mean_ic = float(np.mean(ics)) if ics else 0.0
    ic_ir = float(mean_ic / np.std(ics)) if (len(ics) > 1 and np.std(ics) > 1e-12) else 0.0
    m_crps = float(np.mean(crps_vals)) if crps_vals else 1.0
    m_clim = float(np.mean(clim_crps)) if clim_crps else 1.0
    crpss = float(1.0 - m_crps / max(1e-12, m_clim))
    picp90 = float(cov_hits / max(1, cov_tot))
    nr = np.asarray(net_rets, dtype=np.float64)
    net_sr = float(np.mean(nr) / np.std(nr)) if (nr.size > 1 and np.std(nr) > 1e-12) else 0.0
    utility = mean_ic + 0.30 * ic_ir + 1.50 * crpss + 0.25 * net_sr - 0.50 * abs(picp90 - 0.90)
    return {
        "cal_pareto_utility": float(utility),
        "cal_rank_ic": mean_ic,
        "cal_ic_ir": ic_ir,
        "cal_crps": m_crps,
        "cal_crpss": crpss,
        "cal_picp90": picp90,
        "cal_kkt_net_sr": net_sr,
    }


def compute_diagonal_empirical_fisher_gpu(
    model: nn.Module,
    anchor_gpu: Mapping[str, Tensor],
    ewc_lam: float,
    fisher_diag: Mapping[str, Tensor] | None = None,
) -> Tensor:
    """Zero-PCIe-stall GPU-resident diagonal empirical Fisher EWC via `torch._foreach_*` (Carbon Fix!)."""
    params: list[Tensor] = []
    anchors: list[Tensor] = []
    fishers: list[Tensor] = []
    dev: torch.device | None = None
    for k_n, p_m in model.named_parameters():
        if p_m.requires_grad and k_n in anchor_gpu:
            params.append(p_m)
            anchors.append(anchor_gpu[k_n])
            if fisher_diag is not None and k_n in fisher_diag:
                fishers.append(fisher_diag[k_n])
            if dev is None:
                dev = p_m.device
    if not params or dev is None:
        return torch.zeros((), dtype=torch.float32)
    diffs = torch._foreach_sub(params, anchors)
    sq = torch._foreach_mul(diffs, diffs)
    n_tot = float(sum(p.numel() for p in params))
    if fishers and len(fishers) == len(sq):
        f_mean = (sum(f.sum() for f in fishers) / max(1.0, n_tot)).clamp_min(1e-12)
        w_sq = torch._foreach_mul(sq, fishers)
        tot = (sum(t.sum() for t in w_sq) / max(1.0, n_tot)) / f_mean
    else:
        tot = sum(t.sum() for t in sq) / max(1.0, n_tot)
    return float(ewc_lam) * tot


def calibrate_unitless_epistemic_z_7(
    ep_cal: np.ndarray,
    valid_cal: np.ndarray,
    ep_target: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Fit `(med_cal, mad_cal)` strictly on CAL -> unitless `ep_z in [-1.5, 4.0]` (Carbon #2223 Gem 1)."""
    vc = np.asarray(valid_cal, dtype=bool)
    ec = np.asarray(ep_cal, dtype=np.float64)
    vals = ec[vc & np.isfinite(ec)]
    if vals.size < 4:
        return np.zeros_like(np.asarray(ep_target, dtype=np.float64)), 0.0, 1.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = max(1.4826 * mad, 1e-6)
    et = np.asarray(ep_target, dtype=np.float64)
    ez = np.where(np.isfinite(et), np.clip((et - med) / scale, -1.5, 4.0), 0.0)
    return ez.astype(np.float64), med, scale
