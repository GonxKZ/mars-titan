"""Wave-7A: Extreme Signal-vs-Noise Disentanglement, Dual-Polarity Precision & Regime-Gated TTC.

PhD-frontier, 100% vectorized `O(N)`, zero-host-sync, zero-`cuSOLVER`-sync, strict IEEE `FP32`
(`FP64`-gradcheck safe), `torch.compile`-friendly suite targeting maximum RTX PRO 6000 (`sm_120`)
throughput and extreme signal-vs-noise precision without neuro-complexity or cash-hiding:

  1. `CausalOptimalSVShrinkage`:
     Differentiable `O(N * D * r)` cross-sectional spectral denoiser using vectorized
     Cholesky-QR subspace iteration (`cholesky_ex(..., check_errors=False)` +
     `solve_ex(..., check_errors=False)` -> ZERO `cuSOLVER` syncs, ZERO `svd`/`eigh` backward
     singularities) + analytical Gavish-Donoho (2017) optimal singular-value shrinkage around
     the Marchenko-Pastur bulk edge `y_+ = 1 + sqrt(beta)`. Attenuates ONLY bulk noise singular
     values while preserving genuine factor spikes AND stock-specific idiosyncratic alpha via
     robust median-residual Wiener preservation.
  2. `CausalSignalNoiseVIB`:
     Dual-subspace Variational Information Bottleneck splitting latent `h -> (z_sig, z_noise)`
     with `O(N)` cross-covariance orthogonality + Random-Fourier-Feature HSIC independence
     (`z_sig perp z_noise`, ZERO `N x N` matrices). `z_sig` predicts BOTH true positive and
     true negative matured alpha while a Gradient Reversal Layer (GRL) drives `z_sig` to be
     invariant to noise/staleness/churn regimes that `z_noise` actively absorbs.
  3. `DualPolarityNoiseDeadzoneLoss`:
     100% horizon- & asset-vectorized FM-8 friction-calibrated dead-zone loss (`US` 5 bps vs
     `CN` 15 bps incl. 10 bps sell stamp tax + Almgren-Chriss impact) separating true winners
     (`y > +c`), true losers/traps (`y < -c`), and untradeable noise dead-zone (`|y| <= c`).
     Focuses ranking + tail gradients symmetrically on true `+/-` alpha while training a
     calibrated Noise-Zone Probability Head `p_noise = P(|y| <= c | x_{<=t})` via Focal-BCE
     + Brier proper scoring.
  4. `RegimeGatedCausalTTC`:
     Strictly causal (`<= t`) cross-sectional SNR / noise-entropy / modal-staleness gate for
     Test-Time Computing. Softplus-positive stress weights mathematically guarantee lightweight
     TTC in calm high-SNR regimes (protecting `US_2013` alpha) and full defensive TTC in noisy,
     volatile, or stale-modality regimes (`US_2015`, `CN_2013`).
  5. `ExtremeNoiseAbstentionShaper`:
     Strictly `cal`-only causal offline/online shaper combining `p_noise`, `z_noise` energy,
     and Wave-6D failure probabilities with a HARD anti-cash-hiding gross floor
     (`gross_floor >= 0.65` — NEVER cheats by hiding in cash!), frozen calibration medians
     (`0.0` intra-eval lookahead), fail-closed `NaN`/`Inf` veto, and exact `0.0` bit-for-bit
     online day-0 == batch equivalence.

Hard Invariants:
  - `audit_zero_host_syncs == 0` (ZERO `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, `.nonzero()`).
  - ZERO AST runtime `torch.tensor(...)` allocations.
  - ZERO `ZeroSyncAndCuSolverDispatchGuard` hits (0 host syncs & 0 `cuSOLVER` syncs).
  - Strictly `O(N)` memory/compute verified to `N = 6,000+` (`0` `N x N` matrices).
  - `N = 0` and `N = 1` autograd `.backward()` safe; fail-closed `NaN`/`Inf` immunity;
    exact `0.0` future-mutation causality diff; 100% live gradients on all learnable params.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .negative_aware_learning_sota import (
    _CN_BASE_COST_BPS,
    _US_BASE_COST_BPS,
    estimate_asset_friction_hurdle,
)
from .rl_frontier_sota import PRE_2024_DAY_LIMIT, VALID_MARKETS

__all__ = [
    "HARD_GROSS_FLOOR_MIN",
    "CausalOptimalSVShrinkage",
    "CausalSignalNoiseVIB",
    "DualPolarityNoiseDeadzoneLoss",
    "ExtremeNoiseAbstentionShaper",
    "NoiseDeadzoneConfig",
    "OptimalSVShrinkageConfig",
    "RegimeGatedCausalTTC",
    "RegimeGatedTTCConfig",
    "SignalNoiseVIBConfig",
    "compute_dual_polarity_deadzone_terms",
]

HARD_GROSS_FLOOR_MIN: float = 0.65


# =============================================================================
# Shared Strict-FP32 / Zero-Sync / Zero-`torch.tensor()` Math Utilities
# =============================================================================


def _master_dtype(x: Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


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


def _inv_softplus(val: float) -> float:
    v = max(float(val), 1e-4)
    if v > 20.0:
        return v
    return math.log(math.expm1(v))


def _inv_sigmoid(p: float) -> float:
    pc = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(pc / (1.0 - pc))


def _zero_sync_quantile_1d(
    values: Tensor,
    q: float,
    mask: Tensor | None = None,
) -> Tensor:
    """Exact finite-sample quantile via `sort + gather` (`0` host syncs)."""
    dtype = _master_dtype(values)
    v = values.reshape(-1).to(dtype=dtype)
    n = int(v.shape[0])
    if n == 0:
        return torch.zeros((), device=values.device, dtype=dtype)
    fin = torch.isfinite(v)
    if mask is not None:
        m = mask.reshape(-1).to(device=values.device)
        fin = fin & (m if m.dtype == torch.bool else (torch.isfinite(m) & (m > 0.5)))
    v_pad = torch.where(fin, v, torch.full_like(v, float("inf")))
    v_sorted, _ = torch.sort(v_pad, dim=0)
    n_valid = fin.to(dtype=torch.int64).sum()
    n_safe = n_valid.clamp_min(1)
    q_c = max(0.0, min(1.0, float(q)))
    rank_f = torch.ceil((n_safe.to(dtype=dtype) + 1.0) * q_c) - 1.0
    idx = torch.minimum(rank_f.to(dtype=torch.int64).clamp_min(0), n_safe - 1)
    gathered = torch.gather(v_sorted, 0, idx.reshape(1)).squeeze(0)
    return torch.where(
        (n_valid > 0) & torch.isfinite(gathered),
        gathered,
        torch.zeros((), device=values.device, dtype=dtype),
    )


def _cross_sectional_rank_01(x: Tensor, mask: Tensor | None = None) -> Tensor:
    """Zero-sync cross-sectional normalized rank in `[0, 1]` along `dim=0` (`[N]`)."""
    n = int(x.shape[0])
    dtype = _master_dtype(x)
    x_s = _sanitize(x.to(dtype=dtype), 0.0)
    if n <= 1:
        return torch.full_like(x_s, 0.5)
    if mask is not None:
        m_raw = mask.to(device=x.device)
        m = m_raw if m_raw.dtype == torch.bool else (_sanitize(m_raw.to(dtype=dtype), 0.0) > 0.5)
        x_key = torch.where(m, x_s, torch.full_like(x_s, -1e9))
    else:
        m = torch.ones(n, device=x.device, dtype=torch.bool)
        x_key = x_s
    order = torch.argsort(x_key, dim=0)
    ranks = torch.zeros(n, device=x.device, dtype=dtype)
    pos = torch.arange(n, device=x.device, dtype=dtype) / float(max(n - 1, 1))
    ranks.scatter_(0, order, pos)
    return torch.where(m, ranks, torch.full_like(ranks, 0.5))


def _mp_median_approx(beta: Tensor) -> Tensor:
    """Analytical Marchenko-Pastur median `mu(beta)` accurate to ~1e-3 on `beta in (0, 1]`.

    At `beta -> 0`, MP collapses onto `1.0`; at `beta = 1`, exact median is `0.6549`.
    """
    b = beta.clamp(0.0, 1.0)
    return (1.0 - 0.506 * b + 0.245 * b.square() - 0.084 * b.pow(3)).clamp(0.5, 1.05)


def _cholesky_qr_ortho(
    z: Tensor,
    *,
    rel_jitter: float = 1e-4,
    abs_jitter: float = 1e-6,
    eps: float = 1e-8,
) -> Tensor:
    """100% vectorized, zero-`cuSOLVER`-sync upper-triangular QR via `cholesky_ex` + `solve_ex`.

    Preserves exact nested column flag `span(q_1..q_k) == span(z_1..z_k)` so repeated
    subspace iterations converge directly to ordered singular vectors with ZERO loops over `r`
    and ZERO `aten._linalg_check_errors` syncs!
    """
    r = int(z.shape[-1])
    dev, dt = z.device, z.dtype
    gram = z.transpose(-2, -1) @ z  # [r, r]
    tr_scale = torch.diagonal(gram, dim1=-2, dim2=-1).sum().clamp_min(0.0) / float(max(r, 1))
    jit = float(rel_jitter) * tr_scale + float(abs_jitter)
    eye_r = torch.eye(r, device=dev, dtype=dt)
    gram_reg = 0.5 * (gram + gram.transpose(-2, -1)) + jit * eye_r
    chol_l, _ = torch.linalg.cholesky_ex(gram_reg, upper=False, check_errors=False)
    # Fallback identity if chol_l has any non-finite element (fail-closed)
    l_ok = torch.isfinite(chol_l).all()
    chol_safe = torch.where(l_ok, chol_l, eye_r)
    q_t, _ = torch.linalg.solve_ex(chol_safe, z.transpose(-2, -1), check_errors=False)
    q = _sanitize(q_t.transpose(-2, -1), 0.0)
    # Smooth unit-column normalization (zero columns remain smoothly zero with finite grad)
    col_sq = (q * q).sum(dim=-2, keepdim=True)
    col_norm = torch.sqrt(col_sq + eps)
    # Gate out pure-nullspace columns smoothly without discontinuous jumps
    col_active = col_sq / (col_sq + eps)
    return (q / col_norm) * col_active


class _GradReverseFn(torch.autograd.Function):
    """Differentiable Gradient Reversal Layer (Ganin & Lempitsky) for noise-regime invariance."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, lambd: float) -> Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        return -ctx.lambd * grad_output, None


def _grad_reverse(x: Tensor, lambd: float = 1.0) -> Tensor:
    return _GradReverseFn.apply(x, float(lambd))  # type: ignore[return-value]


# =============================================================================
# 1. CausalOptimalSVShrinkage (Analytical Gavish-Donoho MP Bulk Denoiser)
# =============================================================================


@dataclass(frozen=True)
class OptimalSVShrinkageConfig:
    """Configuration for `CausalOptimalSVShrinkage` (`O(N * D * r)`, 0 syncs)."""

    max_rank: int = 16
    n_power_iters: int = 3
    n_ritz_iters: int = 5
    gamma_init: float = 0.50
    bulk_floor_init: float = 0.05
    idio_thresh_init: float = 1.0
    idio_floor_init: float = 0.35
    edge_softness: float = 0.15
    eps: float = 1e-6


class CausalOptimalSVShrinkage(nn.Module):
    """Differentiable `O(N * D * r)` Gavish-Donoho optimal singular-value shrinkage denoiser.

    Decomposes cross-sectionally centered `X = H - mean(H)` into:
      - Top-`r` spectral modes extracted via vectorized zero-`cuSOLVER` Cholesky-QR subspace
        iteration (`O(N * D * r)`, zero `N x N` matrices, zero `svd` backward singularities).
      - Analytical Gavish-Donoho (2017) Frobenius-optimal shrinkage around the Marchenko-Pastur
        bulk edge `y_+ = 1 + sqrt(beta)`:
            `eta_GD(y; beta) / y = sqrt(max((y^2 - beta - 1)^2 - 4*beta, 0)) / y^2`
        attenuating bulk noise singular values (`y <= y_+`) while preserving genuine factor
        spikes (`y > y_+`).
      - Robust median-residual Wiener shrinkage on the orthogonal complement `X_perp`,
        preserving high-SNR single-stock idiosyncratic alpha (never wiping out mid-cap alpha
        like naive PCA deflation!) while damping isotropic Gaussian bulk noise.
    """

    def __init__(
        self,
        hidden_dim: int,
        config: OptimalSVShrinkageConfig | None = None,
    ) -> None:
        super().__init__()
        if int(hidden_dim) < 2:
            raise ValueError(f"hidden_dim must be >= 2; got {hidden_dim}")
        self.hidden_dim = int(hidden_dim)
        self.cfg = config or OptimalSVShrinkageConfig()
        self.rank = max(1, min(int(self.cfg.max_rank), self.hidden_dim))

        # Deterministic orthonormal DCT-II probe basis [D, r] (0 randomness, 0 torch.tensor!)
        j = torch.arange(self.hidden_dim, dtype=torch.float32).unsqueeze(1) + 0.5
        k = torch.arange(self.rank, dtype=torch.float32).unsqueeze(0) + 0.5
        probe = math.sqrt(2.0 / float(self.hidden_dim)) * torch.cos(
            (math.pi / float(self.hidden_dim)) * (j * k)
        )
        # Orthonormalize probe cleanly via 4 Newton-Schulz steps at init
        eye_r = torch.eye(self.rank, dtype=torch.float32)
        for _ in range(4):
            probe = 0.5 * (probe @ (3.0 * eye_r - probe.T @ probe))
        self.register_buffer("probe_basis", probe)

        # Deterministic slight-mixing orthogonal init for r x r Rayleigh-Ritz iteration
        idx_r = torch.arange(self.rank, dtype=torch.float32)
        ritz_init = eye_r + 0.05 * torch.cos(
            (idx_r.unsqueeze(1) + 0.5) * (idx_r.unsqueeze(0) + 1.0)
        )
        self.register_buffer("ritz_init", _cholesky_qr_ortho(ritz_init))

        # Learnable smooth spectral-denoising controls (100% live step-0 gradients)
        self.raw_gamma = nn.Parameter(
            torch.full((), _inv_sigmoid(self.cfg.gamma_init), dtype=torch.float32)
        )
        self.raw_edge_scale = nn.Parameter(torch.full((), _inv_softplus(1.0), dtype=torch.float32))
        self.raw_bulk_floor = nn.Parameter(
            torch.full((), _inv_sigmoid(self.cfg.bulk_floor_init / 0.35), dtype=torch.float32)
        )
        self.raw_idio_thresh = nn.Parameter(
            torch.full((), _inv_softplus(self.cfg.idio_thresh_init), dtype=torch.float32)
        )
        self.raw_idio_floor = nn.Parameter(
            torch.full((), _inv_sigmoid(self.cfg.idio_floor_init), dtype=torch.float32)
        )

    def _param_zero_anchor(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        return 0.0 * (
            self.raw_gamma
            + self.raw_edge_scale
            + self.raw_bulk_floor
            + self.raw_idio_thresh
            + self.raw_idio_floor
        ).to(device=device, dtype=dtype).reshape(())

    def forward(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Apply analytical Gavish-Donoho optimal SV shrinkage strictly in `O(N * D * r)`."""
        orig_dtype = h.dtype
        dev = h.device
        cd = _master_dtype(h)
        n_assets = int(h.shape[0])
        d_feat = int(h.shape[1]) if h.ndim >= 2 else self.hidden_dim
        r = min(self.rank, d_feat)

        with _no_autocast(dev):
            p_zero = self._param_zero_anchor(dev, cd)
            if n_assets <= 1:
                h_clean = _sanitize(h.to(dtype=cd), 0.0) + p_zero
                z0 = torch.zeros((), device=dev, dtype=cd) + p_zero
                return h_clean.to(dtype=orig_dtype), dict(
                    singular_values=torch.zeros((r,), device=dev, dtype=orig_dtype),
                    mp_bulk_edge=z0.to(dtype=orig_dtype),
                    noise_sigma_est=z0.to(dtype=orig_dtype),
                    sv_shrinkage_weights=torch.ones((r,), device=dev, dtype=orig_dtype),
                    n_signal_modes_soft=z0.to(dtype=orig_dtype),
                    bulk_energy_attenuated_frac=z0.to(dtype=orig_dtype),
                    spectral_snr=(torch.ones((), device=dev, dtype=cd) + p_zero).to(
                        dtype=orig_dtype
                    ),
                )

            hc = h.to(dtype=cd)
            fin_row = torch.isfinite(hc).all(dim=-1)
            if valid_mask is not None:
                vm = valid_mask.to(device=dev).reshape(n_assets)
                if vm.dtype == torch.bool:
                    fin_row = fin_row & vm
                else:
                    fin_row = fin_row & torch.isfinite(vm) & (vm > 0.5)
            h_safe = torch.where(fin_row.unsqueeze(-1), hc, torch.zeros_like(hc))

            w_row = fin_row.to(dtype=cd).unsqueeze(-1)  # [N, 1]
            n_valid = w_row.sum()
            has_xsec = n_valid >= 2.0
            n_safe = n_valid.clamp_min(1.0)

            # Pre-scale by max-abs BEFORE centering/squaring (zero host syncs) so finite extreme
            # inputs (e.g. x[0,0]=1e20) NEVER overflow x^2 / Gram / SVD / MP edge in IEEE FP32!
            h_scale = h_safe.abs().amax().clamp_min(1e-12).detach()
            h_scaled = h_safe / h_scale  # entries strictly in [-1.0, 1.0]

            # Cross-sectional centering over strictly valid finite rows in scaled space
            h_mean_scaled = (h_scaled * w_row).sum(dim=0, keepdim=True) / n_safe  # [1, D]
            x_scaled = (h_scaled - h_mean_scaled) * w_row  # [N, D], entries in [-2.0, 2.0]

            # Guard centered residuals before squaring (condition-safe across tiny & huge scales)
            x_scale = x_scaled.abs().amax().clamp_min(1e-6).detach()
            x_unit = x_scaled / x_scale  # entries strictly in [-1.0, 1.0]
            e_tot_unit = (x_unit * x_unit).sum()
            rms_unit = torch.sqrt(
                e_tot_unit / (n_safe * float(d_feat)) + self.cfg.eps * self.cfg.eps
            )
            x_norm = x_unit / rms_unit  # [N, D], RMS entry ~ 1.0

            # Stage 1: O(N * D * r) vectorized Cholesky-QR subspace capture (0 cuSOLVER syncs)
            q = self.probe_basis[:d_feat, :r].to(device=dev, dtype=cd)  # [D, r]
            for _ in range(max(1, int(self.cfg.n_power_iters))):
                y_sub = x_norm @ q  # [N, r]
                z_sub = x_norm.transpose(0, 1) @ y_sub  # [D, r]
                q = _cholesky_qr_ortho(z_sub)

            # Stage 2: O(r^3) Rayleigh-Ritz diagonalization of tiny r x r Gram matrix G = Y^T Y
            y_proj = x_norm @ q  # [N, r]
            gram_r = y_proj.transpose(0, 1) @ y_proj  # [r, r]
            gram_r = 0.5 * (gram_r + gram_r.transpose(0, 1))
            # Shift by tiny delta*I (identical eigenvectors, strictly SPD even if rank < r)
            g_shift = gram_r + 1e-3 * torch.eye(r, device=dev, dtype=cd)
            w_ritz = self.ritz_init[:r, :r].to(device=dev, dtype=cd)
            for _ in range(max(1, int(self.cfg.n_ritz_iters))):
                w_ritz = _cholesky_qr_ortho(g_shift @ w_ritz)

            v_basis = q @ w_ritz  # [D, r], orthonormal columns
            u_raw = y_proj @ w_ritz  # [N, r] = X_norm @ V_basis
            sv_sq_norm = (u_raw * u_raw).sum(dim=0).clamp_min(0.0)  # [r]
            sv_norm = torch.sqrt(sv_sq_norm + 1e-12)  # [r]

            # Orthogonal complement X_perp = X_norm - (X_norm @ V) @ V^T (strictly O(N*D*r))
            x_top_norm = u_raw @ v_basis.transpose(0, 1)  # [N, D]
            x_perp_norm = (x_norm - x_top_norm) * w_row  # [N, D]

            # Marchenko-Pastur aspect ratio beta = min(N_v, D) / max(N_v, D)
            d_t = torch.full((), float(d_feat), device=dev, dtype=cd)
            n_min = torch.minimum(n_safe, d_t)
            n_max = torch.maximum(n_safe, d_t)
            beta = (n_min / n_max).clamp(1e-4, 1.0)
            sqrt_beta = torch.sqrt(beta)
            mp_edge_unit = 1.0 + sqrt_beta

            # Robust MP bulk noise std estimation:
            # 1) When D - r >= 4 and N_v > r + 2: robust cross-sectional median of residual
            #    squared energy (immune to sparse mid-cap idiosyncratic alpha outliers!).
            # 2) Fallback when D <= r or tiny N: exact Gavish-Donoho median-SV estimator.
            d_rem = max(d_feat - r, 1)
            row_res_ms = (x_perp_norm * x_perp_norm).sum(dim=-1) / float(d_rem)  # [N]
            med_res_ms = _zero_sync_quantile_1d(row_res_ms, 0.50, fin_row)
            # Wilson-Hilferty median-to-mean correction for chi^2_{d_rem} / d_rem
            wh_corr = max(1.0 - 2.0 / (9.0 * float(d_rem)), 0.5)
            sigma_res_sq = (med_res_ms / wh_corr).clamp_min(1e-8)

            med_sv = _zero_sync_quantile_1d(sv_norm, 0.50)
            mu_b = _mp_median_approx(beta)
            sigma_sv_sq = (med_sv.square() / (n_max * mu_b + 1e-8)).clamp_min(1e-8)

            use_res_est = (d_feat - r >= 4) & (n_valid > float(r + 2))
            noise_var_norm = torch.where(use_res_est, sigma_res_sq, sigma_sv_sq)
            noise_std_norm = torch.sqrt(noise_var_norm + 1e-10)

            # Analytical Gavish-Donoho (2017) optimal Frobenius singular-value shrinkage
            edge_scale = (F.softplus(self.raw_edge_scale.to(device=dev, dtype=cd))).clamp(0.4, 2.5)
            y_sv = sv_norm / (noise_std_norm * torch.sqrt(n_max) + 1e-6)  # [r]
            y_eff = y_sv / edge_scale
            # Cap y_eff before fourth-power GD radicand (at 2000, w_gd >= 0.9999995 in FP32)
            # so extreme rank-1 outliers (e.g. x[0,0]=1e20) never overflow (y_eff^2)^2!
            y_eff_c = y_eff.clamp_max(2000.0)
            # Exact GD radicand: Delta = (y^2 - beta - 1)^2 - 4*beta (>= 0 iff y >= 1 + sqrt(beta))
            delta_gd = (y_eff_c.square() - beta - 1.0).square() - 4.0 * beta
            soft_d = 0.05
            delta_pos = F.softplus(delta_gd / soft_d) * soft_d
            t_edge = max(float(self.cfg.edge_softness), 1e-3)
            above_gate = torch.sigmoid((y_eff - mp_edge_unit) / t_edge)
            w_gd_raw = above_gate * torch.sqrt(delta_pos + 1e-8) / (y_eff_c.square() + 1e-6)
            w_gd_raw = w_gd_raw.clamp(0.0, 1.0)

            bulk_floor = 0.35 * torch.sigmoid(self.raw_bulk_floor.to(device=dev, dtype=cd))
            w_sv = bulk_floor + (1.0 - bulk_floor) * w_gd_raw  # [r]

            # Denoised spiked signal subspace (O(N * D * r))
            x_spike_norm = (u_raw * w_sv.unsqueeze(0)) @ v_basis.transpose(0, 1)  # [N, D]

            # Idiosyncratic-preserving Wiener shrinkage on orthogonal residual X_perp:
            # Preserves single-stock alpha whose residual energy exceeds MP noise floor!
            idio_thresh = F.softplus(self.raw_idio_thresh.to(device=dev, dtype=cd)).clamp(0.1, 4.0)
            idio_floor = torch.sigmoid(self.raw_idio_floor.to(device=dev, dtype=cd))
            noise_floor = idio_thresh * noise_var_norm
            excess_idio = F.softplus((row_res_ms - noise_floor) / (noise_var_norm + 1e-6)) * (
                noise_var_norm + 1e-6
            )
            g_idio_raw = excess_idio / (row_res_ms + noise_var_norm + 1e-6)
            g_idio = (idio_floor + (1.0 - idio_floor) * g_idio_raw).unsqueeze(-1)  # [N, 1]

            x_denoised_norm = x_spike_norm + g_idio * x_perp_norm
            gamma = torch.sigmoid(self.raw_gamma.to(device=dev, dtype=cd))
            x_out_norm = (1.0 - gamma) * x_norm + gamma * x_denoised_norm
            # Rescale cleanly back through unit -> scaled -> original magnitude (zero FP32 overflow)
            x_out_scaled = x_out_norm * (rms_unit * x_scale)
            h_out_valid = (h_mean_scaled + x_out_scaled) * h_scale
            # If fewer than 2 valid rows, stay identity on valid rows; fail-closed 0 on non-finite
            h_out = torch.where(
                fin_row.unsqueeze(-1),
                torch.where(has_xsec, h_out_valid, h_safe + p_zero),
                torch.zeros_like(h_safe),
            )

            # Causal spectral diagnostics (all strictly O(N) & 0 host syncs; cancel rms_unit first!)
            sv_real = (sv_norm * rms_unit) * x_scale * h_scale
            noise_std_real = (noise_std_norm * rms_unit) * x_scale * h_scale
            mp_edge_real = (
                (noise_std_norm * rms_unit * torch.sqrt(n_max) * mp_edge_unit * edge_scale)
                * x_scale
                * h_scale
            )
            sig_energy = (w_sv * sv_sq_norm).sum()
            e_tot_norm = (x_norm * x_norm).sum().clamp_min(1e-8)
            bulk_energy_before = (e_tot_norm - sig_energy).clamp_min(0.0)
            e_after_norm = (x_out_norm * x_out_norm).sum().clamp_min(0.0)
            bulk_atten_frac = ((e_tot_norm - e_after_norm) / (bulk_energy_before + 1e-6)).clamp(
                0.0, 1.0
            )
            spectral_snr = (sig_energy / (bulk_energy_before + 1e-6)).clamp(0.0, 100.0)

        return h_out.to(dtype=orig_dtype), dict(
            singular_values=sv_real.to(dtype=orig_dtype),
            mp_bulk_edge=mp_edge_real.to(dtype=orig_dtype),
            noise_sigma_est=noise_std_real.to(dtype=orig_dtype),
            sv_shrinkage_weights=w_sv.to(dtype=orig_dtype),
            n_signal_modes_soft=above_gate.sum().to(dtype=orig_dtype),
            bulk_energy_attenuated_frac=bulk_atten_frac.to(dtype=orig_dtype),
            spectral_snr=spectral_snr.to(dtype=orig_dtype),
        )


# =============================================================================
# 2. CausalSignalNoiseVIB (Dual-Subspace IB + O(N) RFF-HSIC + GRL Invariance)
# =============================================================================


@dataclass(frozen=True)
class SignalNoiseVIBConfig:
    """Configuration for `CausalSignalNoiseVIB` (dual-subspace IB + RFF-HSIC + GRL)."""

    sig_dim: int | None = None
    noise_dim: int | None = None
    n_rff: int = 32
    beta_kl: float = 1e-3
    w_ortho: float = 0.25
    w_rff_hsic: float = 0.25
    w_noise_absorb: float = 0.20
    w_adv_invariance: float = 0.15
    w_dual_alpha: float = 0.25
    grl_lambda: float = 0.50
    res_gate_init: float = 0.25
    stochastic_train: bool = True
    market: Literal["US", "CN"] = "US"
    aum_usd: float = 1e7
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.market not in VALID_MARKETS:
            raise ValueError(f"FM-8 invalid market {self.market!r}; must be in {VALID_MARKETS}")


class CausalSignalNoiseVIB(nn.Module):
    """Dual-subspace Variational Information Bottleneck splitting `h -> (z_sig, z_noise)`.

    - `z_sig` encodes genuine dual-polarity alpha (both true positive `y > +c` and true
      negative `y < -c`), reconstructed into `h_clean` strictly excluding `z_noise`.
    - `z_noise` actively absorbs microstructure noise, stale/missing-data artifacts, and
      churn/volatility traps.
    - Strict `O(N)` independence (`z_sig perp z_noise`) enforced via cross-covariance
      orthogonality + Random-Fourier-Feature HSIC (ZERO `N x N` matrices).
    - Gradient Reversal Layer (GRL) from `z_sig` to adversarial noise-regime head ensures
      `z_sig` is invariant to noise regimes!
    """

    NUM_NOISE_CHANNELS: int = 3  # [deadzone_or_low_snr, staleness_or_missing, churn_or_vol_trap]

    def __init__(
        self,
        hidden_dim: int,
        config: SignalNoiseVIBConfig | None = None,
    ) -> None:
        super().__init__()
        if int(hidden_dim) < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {hidden_dim}")
        self.hidden_dim = int(hidden_dim)
        self.cfg = config or SignalNoiseVIBConfig()
        self.sig_dim = max(4, int(self.cfg.sig_dim or (self.hidden_dim // 2)))
        self.noise_dim = max(4, int(self.cfg.noise_dim or (self.hidden_dim // 2)))
        self.n_rff = max(8, int(self.cfg.n_rff))

        self.in_norm = nn.LayerNorm(self.hidden_dim)
        self.sig_enc = nn.Linear(self.hidden_dim, 2 * self.sig_dim)
        self.noise_enc = nn.Linear(self.hidden_dim, 2 * self.noise_dim)
        self.sig_to_hidden = nn.Linear(self.sig_dim, self.hidden_dim)

        # Dual-polarity alpha probe on z_sig (predicts BOTH + and - matured alpha)
        self.sig_alpha_head = nn.Linear(self.sig_dim, 1)
        self.raw_sig_alpha_scale = nn.Parameter(torch.full((), 0.05, dtype=torch.float32))
        self.raw_res_gate = nn.Parameter(
            torch.full((), _inv_sigmoid(self.cfg.res_gate_init), dtype=torch.float32)
        )

        # Noise absorption head (positive grad -> z_noise captures noise/staleness/churn)
        self.noise_absorb_head = nn.Linear(self.noise_dim, self.NUM_NOISE_CHANNELS)
        # Adversarial noise head on GRL(z_sig) (reversed grad -> z_sig invariant to noise!)
        self.adv_noise_head = nn.Linear(self.sig_dim, self.NUM_NOISE_CHANNELS)

        for lin, gain in (
            (self.sig_enc, 1.0),
            (self.noise_enc, 1.0),
            (self.sig_to_hidden, 0.5),
            (self.sig_alpha_head, 0.2),
            (self.noise_absorb_head, 0.5),
            (self.adv_noise_head, 0.5),
        ):
            nn.init.orthogonal_(lin.weight, gain=gain)
            nn.init.zeros_(lin.bias)

        # Deterministic Random Fourier Feature buffers for O(N) non-linear HSIC (0 torch.tensor)
        g_rff = torch.Generator().manual_seed(7071)
        self.register_buffer(
            "rff_w_sig",
            torch.randn((self.sig_dim, self.n_rff), generator=g_rff, dtype=torch.float32)
            / math.sqrt(float(self.sig_dim)),
        )
        self.register_buffer(
            "rff_b_sig",
            torch.rand((self.n_rff,), generator=g_rff, dtype=torch.float32) * (2.0 * math.pi),
        )
        self.register_buffer(
            "rff_w_noise",
            torch.randn((self.noise_dim, self.n_rff), generator=g_rff, dtype=torch.float32)
            / math.sqrt(float(self.noise_dim)),
        )
        self.register_buffer(
            "rff_b_noise",
            torch.rand((self.n_rff,), generator=g_rff, dtype=torch.float32) * (2.0 * math.pi),
        )

    @staticmethod
    def _kl_standard_normal(mu: Tensor, logvar: Tensor, valid_f: Tensor) -> Tensor:
        kl_per = 0.5 * (mu.square() + torch.exp(logvar) - 1.0 - logvar).mean(dim=-1)
        denom = valid_f.sum().clamp_min(1.0)
        return (kl_per * valid_f).sum() / denom

    def _compute_ortho_and_rff_hsic(
        self,
        z_sig: Tensor,
        z_noise: Tensor,
        valid_f: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Exact `O(N)` linear cross-covariance orthogonality + non-linear RFF-HSIC (`0` N x N)."""
        dev, cd = z_sig.device, z_sig.dtype
        n_v = valid_f.sum()
        has_xsec = n_v >= 2.0
        inv_n = 1.0 / n_v.clamp_min(1.0)
        w = valid_f.unsqueeze(-1)  # [N, 1]

        # Standardize z_sig and z_noise cross-sectionally over valid rows
        ms = (z_sig * w).sum(dim=0, keepdim=True) * inv_n
        mn = (z_noise * w).sum(dim=0, keepdim=True) * inv_n
        ds = (z_sig - ms) * w
        dn = (z_noise - mn) * w
        zs = ds * torch.rsqrt((ds * ds).sum(dim=0, keepdim=True) * inv_n + self.cfg.eps)
        zn = dn * torch.rsqrt((dn * dn).sum(dim=0, keepdim=True) * inv_n + self.cfg.eps)

        # 1. Cross-covariance orthogonality: ||(1/N) Z_s^T Z_n||_F^2 / (d_s * d_n)
        cross_cov = (zs.transpose(0, 1) @ zn) * inv_n  # [d_s, d_n]
        loss_ortho = torch.where(
            has_xsec, cross_cov.square().mean(), torch.zeros((), device=dev, dtype=cd)
        )

        # 2. Non-linear RBF-kernel HSIC via Random Fourier Features (O(N * M^2))
        ws = self.rff_w_sig.to(device=dev, dtype=cd)
        bs = self.rff_b_sig.to(device=dev, dtype=cd)
        wn = self.rff_w_noise.to(device=dev, dtype=cd)
        bn = self.rff_b_noise.to(device=dev, dtype=cd)
        scale_rff = math.sqrt(2.0 / float(self.n_rff))
        phi_s = scale_rff * torch.cos(zs @ ws + bs.unsqueeze(0)) * w  # [N, M]
        phi_n = scale_rff * torch.cos(zn @ wn + bn.unsqueeze(0)) * w  # [N, M]
        phi_s_c = (phi_s - phi_s.sum(dim=0, keepdim=True) * inv_n) * w
        phi_n_c = (phi_n - phi_n.sum(dim=0, keepdim=True) * inv_n) * w
        hsic_mat = (phi_s_c.transpose(0, 1) @ phi_n_c) * inv_n  # [M, M]
        loss_hsic = torch.where(
            has_xsec, hsic_mat.square().sum(), torch.zeros((), device=dev, dtype=cd)
        )
        return loss_ortho, loss_hsic

    def _build_causal_noise_targets(
        self,
        h_clean_in: Tensor,
        valid_f: Tensor,
        *,
        alpha_pred: Tensor | None = None,
        y_ret: Tensor | None = None,
        realized_vol: Tensor | None = None,
        adv_usd: Tensor | None = None,
        prev_alpha: Tensor | None = None,
        modality_mask: Tensor | None = None,
        modality_age: Tensor | None = None,
    ) -> Tensor:
        """Build `[N, 3]` strictly causal noise-regime targets in `[0, 1]` (`0` syncs).

        Channels:
          0: dead-zone / low-SNR noise (`|y| <= c` when `y_ret` given, else low-conviction proxy)
          1: modality missingness / staleness artifact
          2: churn / rank-flip / volatility shock trap
        """
        n = int(h_clean_in.shape[0])
        dev, cd = h_clean_in.device, h_clean_in.dtype

        vol = (
            _sanitize(realized_vol.reshape(-1).to(device=dev, dtype=cd), 0.02).clamp(1e-4, 0.5)
            if realized_vol is not None
            else torch.full((n,), 0.02, device=dev, dtype=cd)
        )
        cost_1x = estimate_asset_friction_hurdle(
            vol,
            adv_usd,
            n_assets=n,
            device=dev,
            dtype=cd,
            market=self.cfg.market,
            aum_usd=self.cfg.aum_usd,
            cost_mult=1.0,
        )

        # Overflow-safe row RMS carrying `eps = 1e-6` in original units:
        # ordinary rows (`1, 2, 3, 4`) retain exact RMS even when another row is `1e20`!
        def _safe_row_rms(x: Tensor, eps: float = 1e-6) -> Tensor:
            s_r = x.detach().abs().amax(dim=-1)
            s_r_safe = torch.where(s_r > 1e4, s_r, torch.ones_like(s_r))
            u = x / s_r_safe.unsqueeze(-1)
            eps_u = ((eps / s_r_safe) / s_r_safe).clamp_min(1e-30)
            return s_r_safe * torch.sqrt(u.square().mean(dim=-1) + eps_u)

        def _safe_pos_ratio(num: Tensor, den: Tensor, max_ratio: float = 1e6) -> Tensor:
            den_s = den.clamp_min(1e-6)
            log_diff = torch.log(num.clamp_min(1e-30)) - torch.log(den_s)
            too_big = log_diff > math.log(max_ratio)
            num_safe = torch.where(too_big, torch.zeros_like(num), num)
            return torch.where(
                too_big,
                torch.full_like(num, max_ratio),
                (num_safe / den_s).clamp_max(max_ratio),
            )

        # Channel 0: Dead-zone noise
        if y_ret is not None:
            y0 = y_ret[:, 0] if y_ret.ndim >= 2 else y_ret.reshape(-1)
            y_s = _sanitize(y0.to(device=dev, dtype=cd), 0.0)
            t_deadzone = (y_s.abs() <= cost_1x).to(dtype=cd)
        elif alpha_pred is not None:
            a0 = alpha_pred[:, 0] if alpha_pred.ndim >= 2 else alpha_pred.reshape(-1)
            a_abs = _sanitize(a0.to(device=dev, dtype=cd), 0.0).abs()
            a_med = _zero_sync_quantile_1d(a_abs, 0.50, valid_f).clamp_min(1e-6)
            t_deadzone = torch.sigmoid(2.0 * (0.5 - _safe_pos_ratio(a_abs, a_med)))
        else:
            h_mag = _safe_row_rms(h_clean_in, eps=1e-6)
            h_med = _zero_sync_quantile_1d(h_mag, 0.50, valid_f).clamp_min(1e-6)
            t_deadzone = torch.sigmoid(2.0 * (0.5 - _safe_pos_ratio(h_mag, h_med)))

        # Channel 1: Stale / missing-data artifact
        if modality_mask is not None:
            mm = _sanitize(modality_mask.to(device=dev, dtype=cd), 0.0).clamp(0.0, 1.0)
            miss_f = 1.0 - mm.mean(dim=-1) if mm.ndim >= 2 else (1.0 - mm.reshape(-1))
        else:
            miss_f = torch.zeros(n, device=dev, dtype=cd)
        if modality_age is not None:
            ma = _sanitize(modality_age.to(device=dev, dtype=cd), 0.0).clamp(0.0, 600.0)
            age_f = torch.tanh((ma.mean(dim=-1) if ma.ndim >= 2 else ma.reshape(-1)) / 30.0)
        else:
            age_f = torch.zeros(n, device=dev, dtype=cd)
        t_stale = (0.65 * miss_f + 0.35 * age_f).clamp(0.0, 1.0)

        # Channel 2: Churn / vol trap
        if prev_alpha is not None and alpha_pred is not None:
            a0 = _sanitize(
                (alpha_pred[:, 0] if alpha_pred.ndim >= 2 else alpha_pred.reshape(-1)).to(
                    device=dev, dtype=cd
                ),
                0.0,
            )
            pa0 = _sanitize(
                (prev_alpha[:, 0] if prev_alpha.ndim >= 2 else prev_alpha.reshape(-1)).to(
                    device=dev, dtype=cd
                ),
                0.0,
            )
            r_cur = _cross_sectional_rank_01(a0, valid_f)
            r_prev = _cross_sectional_rank_01(pa0, valid_f)
            t_churn = (r_cur - r_prev).abs().clamp(0.0, 1.0)
        else:
            # High cross-sectional norm outlier / vol stress proxy
            h_rms = _safe_row_rms(h_clean_in, eps=1e-6)
            h_q75 = _zero_sync_quantile_1d(h_rms, 0.75, valid_f).clamp_min(1e-6)
            t_churn = torch.sigmoid(2.0 * (_safe_pos_ratio(h_rms, h_q75) - 1.0))

        raw_tgts = torch.stack((t_deadzone, t_stale, t_churn), dim=-1) * valid_f.unsqueeze(-1)
        return torch.where(torch.isfinite(raw_tgts), raw_tgts, torch.zeros_like(raw_tgts)).clamp(
            0.0, 1.0
        )

    def forward(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None = None,
        alpha_pred: Tensor | None = None,
        y_ret: Tensor | None = None,
        realized_vol: Tensor | None = None,
        adv_usd: Tensor | None = None,
        prev_alpha: Tensor | None = None,
        modality_mask: Tensor | None = None,
        modality_age: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Disentangle `h -> (z_sig, z_noise)` and compute VIB + HSIC + GRL losses (`0` syncs)."""
        orig_dtype = h.dtype
        dev = h.device
        cd = _master_dtype(h)
        n_assets = int(h.shape[0])

        with _no_autocast(dev):
            if n_assets == 0:
                z0 = 0.0 * (
                    self.sig_enc.weight.sum()
                    + self.noise_enc.weight.sum()
                    + self.sig_to_hidden.weight.sum()
                    + self.sig_alpha_head.weight.sum()
                    + self.noise_absorb_head.weight.sum()
                    + self.adv_noise_head.weight.sum()
                    + self.raw_res_gate
                    + self.raw_sig_alpha_scale
                ).to(device=dev, dtype=cd)
                return dict(
                    h_clean=(h.to(dtype=cd) * 0.0 + z0).to(dtype=orig_dtype),
                    z_sig=torch.zeros((0, self.sig_dim), device=dev, dtype=orig_dtype),
                    z_noise=torch.zeros((0, self.noise_dim), device=dev, dtype=orig_dtype),
                    z_noise_energy=torch.zeros((0,), device=dev, dtype=orig_dtype),
                    sig_alpha=torch.zeros((0,), device=dev, dtype=orig_dtype),
                    sig_alpha_delta=torch.zeros((0, 1), device=dev, dtype=orig_dtype),
                    noise_absorb_logits=torch.zeros(
                        (0, self.NUM_NOISE_CHANNELS), device=dev, dtype=orig_dtype
                    ),
                    adv_noise_logits=torch.zeros(
                        (0, self.NUM_NOISE_CHANNELS), device=dev, dtype=orig_dtype
                    ),
                    vib_aux_loss=z0.to(dtype=orig_dtype),
                    loss_kl=z0.to(dtype=orig_dtype),
                    loss_ortho=z0.to(dtype=orig_dtype),
                    loss_rff_hsic=z0.to(dtype=orig_dtype),
                    loss_noise_absorb=z0.to(dtype=orig_dtype),
                    loss_adv_invariance=z0.to(dtype=orig_dtype),
                    loss_dual_alpha=z0.to(dtype=orig_dtype),
                )

            hc = h.to(dtype=cd)
            fin_row = torch.isfinite(hc).all(dim=-1)
            if valid_mask is not None:
                vm = valid_mask.to(device=dev).reshape(n_assets)
                if vm.dtype == torch.bool:
                    fin_row = fin_row & vm
                else:
                    fin_row = fin_row & torch.isfinite(vm) & (vm > 0.5)
            h_safe = torch.where(fin_row.unsqueeze(-1), hc, torch.zeros_like(hc))
            valid_f = fin_row.to(dtype=cd)

            # Overflow-safe midpoint-shifted LayerNorm carrying `eps` in original units:
            # preserves exact amplitude ~1.0 on high-offset low-spread rows (`[10001, 10003]`)
            # AND prevents `(1e20)^2` overflow!
            h_min = h_safe.detach().amin(dim=-1, keepdim=True)
            h_max = h_safe.detach().amax(dim=-1, keepdim=True)
            h_mid = 0.5 * h_min + 0.5 * h_max
            h_sh = h_safe - h_mid
            s_h_row = h_sh.detach().abs().amax(dim=-1, keepdim=True)
            s_h_safe = torch.where(s_h_row > 1e4, s_h_row, torch.ones_like(s_h_row))
            h_u = h_sh / s_h_safe
            h_u_c = h_u - h_u.mean(dim=-1, keepdim=True)
            h_u_var = (h_u_c * h_u_c).mean(dim=-1, keepdim=True)
            eps_h_u = ((float(self.in_norm.eps) / s_h_safe) / s_h_safe).clamp_min(1e-30)
            h_normed_cd = h_u_c * torch.rsqrt(h_u_var + eps_h_u)
            if self.in_norm.weight is not None:
                h_normed_cd = h_normed_cd * self.in_norm.weight.to(device=dev, dtype=cd)
            if self.in_norm.bias is not None:
                h_normed_cd = h_normed_cd + self.in_norm.bias.to(device=dev, dtype=cd)
            w_dt = self.sig_enc.weight.dtype
            h_normed = h_normed_cd.to(dtype=w_dt)
            sig_params = self.sig_enc(h_normed).to(dtype=cd)
            noise_params = self.noise_enc(h_normed).to(dtype=cd)

            mu_sig, lv_sig = sig_params.split(self.sig_dim, dim=-1)
            mu_noise, lv_noise = noise_params.split(self.noise_dim, dim=-1)
            lv_sig = lv_sig.clamp(-6.0, 2.0)
            lv_noise = lv_noise.clamp(-6.0, 2.0)

            if self.training and self.cfg.stochastic_train:
                z_sig = mu_sig + torch.exp(0.5 * lv_sig) * torch.randn_like(mu_sig)
                z_noise = mu_noise + torch.exp(0.5 * lv_noise) * torch.randn_like(mu_noise)
            else:
                z_sig = mu_sig
                z_noise = mu_noise

            # Fail-closed masking on invalid/non-finite rows
            z_sig = z_sig * valid_f.unsqueeze(-1)
            z_noise = z_noise * valid_f.unsqueeze(-1)

            # Clean hidden reconstruction STRICTLY from z_sig (excludes z_noise!)
            h_from_sig = self.sig_to_hidden(z_sig.to(dtype=w_dt)).to(dtype=cd)
            res_g = torch.sigmoid(self.raw_res_gate.to(device=dev, dtype=cd))
            h_clean_raw = (1.0 - res_g) * h_safe + res_g * h_from_sig
            h_clean = torch.where(fin_row.unsqueeze(-1), h_clean_raw, torch.zeros_like(h_clean_raw))

            # Dual-polarity alpha prediction from z_sig
            sig_alpha = self.sig_alpha_head(z_sig.to(dtype=w_dt)).squeeze(-1).to(dtype=cd) * valid_f
            alpha_scale = torch.tanh(self.raw_sig_alpha_scale.to(device=dev, dtype=cd))
            sig_alpha_delta = (alpha_scale * sig_alpha).unsqueeze(-1)  # [N, 1]

            # Noise energy (fail-closed high sentinel 1e3 on non-finite input rows!)
            z_noise_rms = torch.sqrt(z_noise.square().mean(dim=-1) + 1e-8)
            z_noise_energy = torch.where(fin_row, z_noise_rms, torch.full_like(z_noise_rms, 1e3))

            # Noise absorption head (positive grad) + GRL adversarial head on z_sig (reversed grad)
            noise_logits = (
                self.noise_absorb_head(z_noise.to(dtype=w_dt)).to(dtype=cd).clamp(-10.0, 10.0)
            )
            z_sig_rev = _grad_reverse(z_sig, self.cfg.grl_lambda)
            adv_logits = (
                self.adv_noise_head(z_sig_rev.to(dtype=w_dt)).to(dtype=cd).clamp(-10.0, 10.0)
            )

            # Losses: VIB KL + O(N) Ortho + O(N) RFF-HSIC + Noise Absorption + GRL Invariance
            loss_kl = 0.5 * (
                self._kl_standard_normal(mu_sig, lv_sig, valid_f)
                + self._kl_standard_normal(mu_noise, lv_noise, valid_f)
            )
            loss_ortho, loss_hsic = self._compute_ortho_and_rff_hsic(z_sig, z_noise, valid_f)

            noise_tgts = self._build_causal_noise_targets(
                h_safe,
                valid_f,
                alpha_pred=alpha_pred,
                y_ret=y_ret,
                realized_vol=realized_vol,
                adv_usd=adv_usd,
                prev_alpha=prev_alpha,
                modality_mask=modality_mask,
                modality_age=modality_age,
            )
            noise_tgts = torch.where(
                torch.isfinite(noise_tgts), noise_tgts, torch.zeros_like(noise_tgts)
            ).clamp(0.0, 1.0)
            v_denom = valid_f.sum().clamp_min(1.0)
            has_v = (valid_f.sum() > 0.5).to(dtype=cd)
            bce_absorb = F.binary_cross_entropy_with_logits(
                noise_logits, noise_tgts, reduction="none"
            ).mean(dim=-1)
            bce_adv = F.binary_cross_entropy_with_logits(
                adv_logits, noise_tgts, reduction="none"
            ).mean(dim=-1)
            loss_noise_absorb = has_v * (bce_absorb * valid_f).sum() / v_denom
            loss_adv_inv = has_v * (bce_adv * valid_f).sum() / v_denom

            # Dual-polarity supervised signal loss when matured y_ret is provided
            if y_ret is not None:
                y0 = y_ret[:, 0] if y_ret.ndim >= 2 else y_ret.reshape(-1)
                y_fin = fin_row & torch.isfinite(y0.to(device=dev))
                yf = y_fin.to(dtype=cd)
                y_s = _sanitize(y0.to(device=dev, dtype=cd), 0.0)
                vol = (
                    _sanitize(realized_vol.reshape(-1).to(device=dev, dtype=cd), 0.02).clamp(
                        1e-4, 0.5
                    )
                    if realized_vol is not None
                    else torch.full((n_assets,), 0.02, device=dev, dtype=cd)
                )
                c_hurdle = estimate_asset_friction_hurdle(
                    vol,
                    adv_usd,
                    n_assets=n_assets,
                    device=dev,
                    dtype=cd,
                    market=self.cfg.market,
                    aum_usd=self.cfg.aum_usd,
                    cost_mult=1.0,
                )
                # Symmetric weighting: true winners (y > +c) AND true losers (y < -c) equally!
                y_net = torch.sign(y_s) * F.relu(y_s.abs() - c_hurdle)
                is_sig = (y_s.abs() > c_hurdle).to(dtype=cd)
                w_dual = yf * (0.15 + 0.85 * is_sig)
                # Smooth Huber alignment on vol-scaled net return
                y_scaled = (y_net / vol.clamp_min(1e-4)).clamp(-4.0, 4.0)
                per_dual = F.smooth_l1_loss(sig_alpha, y_scaled, reduction="none")
                has_y = (w_dual.sum() > 1e-4).to(dtype=cd)
                loss_dual_alpha = has_y * (per_dual * w_dual).sum() / w_dual.sum().clamp_min(1e-4)
            else:
                loss_dual_alpha = 0.0 * sig_alpha.sum()

            vib_aux_loss = (
                float(self.cfg.beta_kl) * loss_kl
                + float(self.cfg.w_ortho) * loss_ortho
                + float(self.cfg.w_rff_hsic) * loss_hsic
                + float(self.cfg.w_noise_absorb) * loss_noise_absorb
                + float(self.cfg.w_adv_invariance) * loss_adv_inv
                + float(self.cfg.w_dual_alpha) * loss_dual_alpha
            )

        return dict(
            h_clean=h_clean.to(dtype=orig_dtype),
            z_sig=z_sig.to(dtype=orig_dtype),
            z_noise=z_noise.to(dtype=orig_dtype),
            z_noise_energy=z_noise_energy.to(dtype=orig_dtype),
            sig_alpha=sig_alpha.to(dtype=orig_dtype),
            sig_alpha_delta=sig_alpha_delta.to(dtype=orig_dtype),
            noise_absorb_logits=noise_logits.to(dtype=orig_dtype),
            adv_noise_logits=adv_logits.to(dtype=orig_dtype),
            vib_aux_loss=vib_aux_loss.to(dtype=orig_dtype),
            loss_kl=loss_kl.to(dtype=orig_dtype),
            loss_ortho=loss_ortho.to(dtype=orig_dtype),
            loss_rff_hsic=loss_hsic.to(dtype=orig_dtype),
            loss_noise_absorb=loss_noise_absorb.to(dtype=orig_dtype),
            loss_adv_invariance=loss_adv_inv.to(dtype=orig_dtype),
            loss_dual_alpha=loss_dual_alpha.to(dtype=orig_dtype),
        )


# =============================================================================
# 3. DualPolarityNoiseDeadzoneLoss (FM-8 Friction Dead-Zone + Noise Prob Head)
# =============================================================================


@dataclass(frozen=True)
class NoiseDeadzoneConfig:
    """Configuration for `DualPolarityNoiseDeadzoneLoss` (strict FM-8 US vs CN)."""

    market: Literal["US", "CN"] = "US"
    aum_usd: float = 1e7
    cost_mult: float = 1.0
    deadzone_mult: float = 1.0
    w_dual_rank: float = 1.0
    w_polarity_margin: float = 0.35
    w_noise_head: float = 0.40
    w_focal: float = 1.0
    w_brier: float = 0.50
    focal_gamma: float = 1.5
    deadzone_rank_weight: float = 0.10
    tail_boost: float = 2.0
    pos_margin: float = 0.50
    neg_margin: float = 0.50
    deadzone_pred_margin: float = 0.25
    w_deadzone_suppress: float = 0.20
    z_clip: float = 4.0
    head_hidden_dim: int = 32
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.market not in VALID_MARKETS:
            raise ValueError(f"FM-8 invalid market {self.market!r}; must be in {VALID_MARKETS}")


def compute_dual_polarity_deadzone_terms(
    pred: Tensor,
    target: Tensor,
    *,
    market: Literal["US", "CN"] = "US",
    realized_vol: Tensor | None = None,
    adv_usd: Tensor | None = None,
    noise_logits: Tensor | None = None,
    p_noise: Tensor | None = None,
    valid_mask: Tensor | None = None,
    config: NoiseDeadzoneConfig | None = None,
) -> dict[str, Tensor]:
    """100% vectorized `[N]`/`[N, H]` FM-8 friction-calibrated dead-zone & polarity loss.

    ZERO Python loops over assets OR horizons (`torch.compile` & Blackwell `sm_120` optimal!).
    """
    cfg = config or NoiseDeadzoneConfig(market=market)
    if market not in VALID_MARKETS:
        raise ValueError(f"FM-8 invalid market {market!r}; must be in {VALID_MARKETS}")

    orig_dtype = pred.dtype
    dev = pred.device
    cd = _master_dtype(pred)
    n_assets = int(pred.shape[0])

    with _no_autocast(dev):
        if n_assets == 0:
            z0 = (pred.sum() * 0.0).to(dtype=cd)
            if noise_logits is not None:
                z0 = z0 + 0.0 * noise_logits.sum().to(dtype=cd)
            return dict(
                total=z0.to(dtype=orig_dtype),
                loss_dual_rank=z0.to(dtype=orig_dtype),
                loss_polarity_margin=z0.to(dtype=orig_dtype),
                loss_noise_head=z0.to(dtype=orig_dtype),
                loss_noise_focal=z0.to(dtype=orig_dtype),
                loss_noise_brier=z0.to(dtype=orig_dtype),
                deadzone_frac=z0.to(dtype=orig_dtype),
                pos_signal_frac=z0.to(dtype=orig_dtype),
                neg_signal_frac=z0.to(dtype=orig_dtype),
                friction_hurdle=torch.zeros((0,), device=dev, dtype=orig_dtype),
            )

        p2 = pred.to(dtype=cd)
        y2 = target.to(device=dev, dtype=cd)
        if p2.ndim == 1:
            p2 = p2.unsqueeze(-1)
        if y2.ndim == 1:
            y2 = y2.unsqueeze(-1)
        h_dim = min(int(p2.shape[1]), int(y2.shape[1]))
        p2 = p2[:, :h_dim]
        y2 = y2[:, :h_dim]

        val = torch.isfinite(p2) & torch.isfinite(y2)
        if valid_mask is not None:
            vm = valid_mask.to(device=dev)
            vm_b = vm if vm.dtype == torch.bool else (torch.isfinite(vm) & (vm > 0.5))
            if vm_b.ndim == 1:
                vm_b = vm_b.unsqueeze(-1).expand(n_assets, h_dim)
            else:
                vm_b = vm_b[:, :h_dim]
            val = val & vm_b

        v_f = val.to(dtype=cd)  # [N, H]
        p_c = torch.where(val, p2, torch.zeros_like(p2))
        y_c = torch.where(val, y2, torch.zeros_like(y2))

        vol_1d = (
            _sanitize(
                (realized_vol[:, 0] if realized_vol.ndim >= 2 else realized_vol.reshape(-1)).to(
                    device=dev, dtype=cd
                ),
                0.02,
            ).clamp(1e-4, 0.5)
            if realized_vol is not None
            else torch.full((n_assets,), 0.02, device=dev, dtype=cd)
        )
        hurdle_1d = estimate_asset_friction_hurdle(
            vol_1d,
            adv_usd,
            n_assets=n_assets,
            device=dev,
            dtype=cd,
            market=market,
            aum_usd=cfg.aum_usd,
            cost_mult=cfg.cost_mult,
        ) * float(cfg.deadzone_mult)  # [N]
        c2 = hurdle_1d.unsqueeze(-1)  # [N, 1]
        v2 = vol_1d.unsqueeze(-1)  # [N, 1]

        # Strict 3-way partition: winners (y > +c), losers (y < -c), noise dead-zone (|y| <= c)
        is_pos = val & (y_c > c2)
        is_neg = val & (y_c < -c2)
        is_noise = val & (y_c.abs() <= c2)

        # Vectorized two-pass cross-sectional standardization over ALL H horizons simultaneously!
        n_v_h = v_f.sum(dim=0, keepdim=True)  # [1, H]
        has_xsec_h = (n_v_h >= 2.0).squeeze(0)  # [H]
        wn = v_f / n_v_h.clamp_min(1.0)  # [N, H]
        mu_p = (wn * p_c).sum(dim=0, keepdim=True)
        mu_y = (wn * y_c).sum(dim=0, keepdim=True)
        dp = torch.where(val, p_c - mu_p, torch.zeros_like(p_c))
        dy = torch.where(val, y_c - mu_y, torch.zeros_like(y_c))
        zp = dp * torch.rsqrt((wn * dp * dp).sum(dim=0, keepdim=True) + cfg.eps)
        zy = dy * torch.rsqrt((wn * dy * dy).sum(dim=0, keepdim=True) + cfg.eps)

        # Smooth C^inf Winsorization
        c_sq = float(cfg.z_clip) * float(cfg.z_clip)
        zp_w = (float(cfg.z_clip) * zp) * torch.rsqrt(c_sq + zp * zp)
        zy_w = (float(cfg.z_clip) * zy) * torch.rsqrt(c_sq + zy * zy)

        # (1) Dual-Polarity Friction-Weighted Tail Ranking Loss (vectorized over [N, H]!)
        dz_w = float(cfg.deadzone_rank_weight)
        sig_gate = torch.sigmoid((y_c.abs() - c2) / (0.25 * c2 + 1e-6))
        excess_vol = F.relu(y_c.abs() - c2) / v2.clamp_min(1e-4)
        tail_mult = 1.0 + float(cfg.tail_boost) * torch.tanh(excess_vol)
        w_rank_raw = v_f * (dz_w + (1.0 - dz_w) * sig_gate * tail_mult)
        w_rank = w_rank_raw / w_rank_raw.sum(dim=0, keepdim=True).clamp_min(cfg.eps)

        # Center zp_w, zy_w under w_rank for exact weighted correlation
        mp_w = (w_rank * zp_w).sum(dim=0, keepdim=True)
        my_w = (w_rank * zy_w).sum(dim=0, keepdim=True)
        dp_w = zp_w - mp_w
        dy_w = zy_w - my_w
        cov_h = (w_rank * dp_w * dy_w).sum(dim=0)  # [H]
        sp_h = torch.sqrt((w_rank * dp_w * dp_w).sum(dim=0) + cfg.eps)
        sy_h = torch.sqrt((w_rank * dy_w * dy_w).sum(dim=0) + cfg.eps)
        rank_h = torch.where(has_xsec_h, 1.0 - cov_h / (sp_h * sy_h), torch.zeros_like(cov_h))
        hx_f = has_xsec_h.to(dtype=cd)
        has_any_h = (hx_f.sum() > 0.5).to(dtype=cd)
        loss_dual_rank = has_any_h * (rank_h * hx_f).sum() / hx_f.sum().clamp_min(1.0)

        # (2) Symmetric Dual-Polarity Margin + Dead-Zone Overconfidence Suppression (vectorized)
        pos_f = is_pos.to(dtype=cd)
        neg_f = is_neg.to(dtype=cd)
        nz_f = is_noise.to(dtype=cd)
        pos_pen = F.softplus(float(cfg.pos_margin) - zp_w, beta=3.0).square()
        neg_pen = F.softplus(float(cfg.neg_margin) + zp_w, beta=3.0).square()
        dz_pen = F.relu(zp_w.abs() - float(cfg.deadzone_pred_margin)).square()

        has_pos = (pos_f.sum() > 0.5).to(dtype=cd)
        has_neg = (neg_f.sum() > 0.5).to(dtype=cd)
        has_nz = (nz_f.sum() > 0.5).to(dtype=cd)
        l_pos = has_pos * (pos_pen * pos_f).sum() / pos_f.sum().clamp_min(1.0)
        l_neg = has_neg * (neg_pen * neg_f).sum() / neg_f.sum().clamp_min(1.0)
        l_dz = has_nz * (dz_pen * nz_f).sum() / nz_f.sum().clamp_min(1.0)
        loss_polarity_margin = has_any_h * (
            0.5 * (l_pos + l_neg) + float(cfg.w_deadzone_suppress) * l_dz
        )

        # (3) Calibrated Noise-Zone Probability Head Loss (Focal-BCE + Brier on h=0)
        if noise_logits is not None:
            nl_raw = noise_logits.reshape(-1).to(device=dev, dtype=cd)
            nl_fin = torch.isfinite(nl_raw)
            nl_1d = torch.where(nl_fin, nl_raw, torch.zeros_like(nl_raw)).clamp(-12.0, 12.0)
            if p_noise is not None:
                pn_raw = p_noise.reshape(-1).to(device=dev, dtype=cd)
                pn_fin = torch.isfinite(pn_raw)
                pn_1d = torch.where(pn_fin, pn_raw, torch.full_like(pn_raw, 0.5)).clamp(0.0, 1.0)
            else:
                pn_fin = nl_fin
                pn_1d = torch.sigmoid(nl_1d)
            lbl_nz = is_noise[:, 0].to(dtype=cd)
            v0_eff = v_f[:, 0] * (nl_fin & pn_fin).to(dtype=cd)
            has_v0 = (v0_eff.sum() > 0.5).to(dtype=cd)
            bce = F.binary_cross_entropy_with_logits(nl_1d, lbl_nz, reduction="none")
            p_t = pn_1d * lbl_nz + (1.0 - pn_1d) * (1.0 - lbl_nz)
            focal_w = (1.0 - p_t).clamp(0.0, 1.0).pow(float(cfg.focal_gamma))
            v0_den = v0_eff.sum().clamp_min(1.0)
            loss_focal = has_v0 * (focal_w * bce * v0_eff).sum() / v0_den
            loss_brier = has_v0 * ((pn_1d - lbl_nz).square() * v0_eff).sum() / v0_den
            loss_noise_head = float(cfg.w_focal) * loss_focal + float(cfg.w_brier) * loss_brier
        else:
            loss_focal = torch.zeros((), device=dev, dtype=cd)
            loss_brier = torch.zeros((), device=dev, dtype=cd)
            loss_noise_head = torch.zeros((), device=dev, dtype=cd)

        total = (
            float(cfg.w_dual_rank) * loss_dual_rank
            + float(cfg.w_polarity_margin) * loss_polarity_margin
            + float(cfg.w_noise_head) * loss_noise_head
            + 0.0 * p_c.sum()
        )
        v_tot = v_f.sum().clamp_min(1.0)
        return dict(
            total=total.to(dtype=orig_dtype),
            loss_dual_rank=loss_dual_rank.to(dtype=orig_dtype),
            loss_polarity_margin=loss_polarity_margin.to(dtype=orig_dtype),
            loss_noise_head=loss_noise_head.to(dtype=orig_dtype),
            loss_noise_focal=loss_focal.to(dtype=orig_dtype),
            loss_noise_brier=loss_brier.to(dtype=orig_dtype),
            deadzone_frac=(nz_f.sum() / v_tot).to(dtype=orig_dtype),
            pos_signal_frac=(pos_f.sum() / v_tot).to(dtype=orig_dtype),
            neg_signal_frac=(neg_f.sum() / v_tot).to(dtype=orig_dtype),
            friction_hurdle=hurdle_1d.to(dtype=orig_dtype),
        )


class DualPolarityNoiseDeadzoneLoss(nn.Module):
    """FM-8 friction-calibrated dead-zone loss + calibrated Noise-Zone Probability Head.

    Separates true winners (`y > +c`), true losers/traps (`y < -c`), and untradeable noise
    dead-zone (`|y| <= c`), where `c` enforces strict FM-8 US (`5 bps`) vs CN (`15 bps`,
    incl. `10 bps` sell stamp tax) + Almgren-Chriss impact. Also learns a calibrated
    `p_noise = P(|y| <= c | x_{<=t})` head trained via Focal-BCE + Brier proper scoring.
    """

    CONTEXT_DIM: int = 6

    def __init__(
        self,
        hidden_dim: int = 0,
        *,
        market: Literal["US", "CN"] = "US",
        aum_usd: float = 1e7,
        config: NoiseDeadzoneConfig | None = None,
    ) -> None:
        super().__init__()
        if config is not None:
            self.cfg = config
        else:
            self.cfg = NoiseDeadzoneConfig(market=market, aum_usd=aum_usd)
        self.hidden_dim = max(0, int(hidden_dim))
        in_dim = self.hidden_dim + self.CONTEXT_DIM
        mid = max(16, int(self.cfg.head_hidden_dim))
        self.noise_head = nn.Sequential(
            nn.Linear(in_dim, mid),
            nn.LayerNorm(mid),
            nn.SiLU(),
            nn.Linear(mid, 1),
        )
        for m in self.noise_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def _build_head_context(
        self,
        n: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        alpha_pred: Tensor | None = None,
        realized_vol: Tensor | None = None,
        adv_usd: Tensor | None = None,
        z_noise_energy: Tensor | None = None,
        modality_present: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Build `[N, 6]` bounded causal context + raw finite mask (`0` syncs)."""
        fin = torch.ones(n, device=device, dtype=torch.bool)
        if alpha_pred is not None:
            a_raw = (alpha_pred[:, 0] if alpha_pred.ndim >= 2 else alpha_pred.reshape(-1)).to(
                device=device, dtype=dtype
            )
            fin = fin & torch.isfinite(a_raw)
            a_s = _sanitize(a_raw, 0.0)
        else:
            a_s = torch.zeros(n, device=device, dtype=dtype)
        a_rms = torch.sqrt(a_s.square().mean() + 1e-6).clamp_min(1e-4)
        a_z_abs = (a_s.abs() / a_rms).clamp(0.0, 6.0)

        if realized_vol is not None:
            v_raw = (realized_vol[:, 0] if realized_vol.ndim >= 2 else realized_vol.reshape(-1)).to(
                device=device, dtype=dtype
            )
            fin = fin & torch.isfinite(v_raw)
            v_s = _sanitize(v_raw, 0.02).clamp(1e-4, 0.5)
        else:
            v_s = torch.full((n,), 0.02, device=device, dtype=dtype)

        if adv_usd is not None:
            adv_raw = adv_usd.reshape(-1).to(device=device, dtype=dtype)
            fin = fin & torch.isfinite(adv_raw)
            adv_s = _sanitize(adv_raw, 1e7).clamp(1e4, 1e12)
        else:
            adv_s = torch.full((n,), 1e7, device=device, dtype=dtype)

        hurdle = estimate_asset_friction_hurdle(
            v_s,
            adv_s,
            n_assets=n,
            device=device,
            dtype=dtype,
            market=self.cfg.market,
            aum_usd=self.cfg.aum_usd,
            cost_mult=self.cfg.cost_mult,
        ) * float(self.cfg.deadzone_mult)
        cost_over_vol = (hurdle / v_s.clamp_min(1e-4)).clamp(0.0, 6.0)
        edge_over_cost = (a_s.abs() / hurdle.clamp_min(1e-5)).clamp(0.0, 10.0)

        if z_noise_energy is not None:
            zn_raw = z_noise_energy.reshape(-1).to(device=device, dtype=dtype)
            fin = fin & torch.isfinite(zn_raw)
            zn_s = torch.tanh(_sanitize(zn_raw, 1.0).clamp_min(0.0))
        else:
            zn_s = torch.zeros(n, device=device, dtype=dtype)

        if modality_present is not None:
            mp = _sanitize(modality_present.to(device=device, dtype=dtype), 0.0).clamp(0.0, 1.0)
            miss_f = 1.0 - mp.mean(dim=-1) if mp.ndim >= 2 else (1.0 - mp.reshape(-1))
        else:
            miss_f = torch.zeros(n, device=device, dtype=dtype)

        ctx = torch.stack(
            (
                a_z_abs,
                (v_s * 20.0).clamp(0.0, 6.0),
                cost_over_vol,
                edge_over_cost,
                zn_s,
                miss_f,
            ),
            dim=-1,
        )
        return ctx, fin

    def predict_noise_prob(
        self,
        *,
        h: Tensor | None = None,
        alpha_pred: Tensor | None = None,
        realized_vol: Tensor | None = None,
        adv_usd: Tensor | None = None,
        z_noise_energy: Tensor | None = None,
        modality_present: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Predict calibrated `p_noise = P(|y| <= c | x_{<=t})` (fail-closed `1.0` on NaN/Inf)."""
        ref = h if h is not None else alpha_pred
        if ref is None:
            raise ValueError("predict_noise_prob requires at least `h` or `alpha_pred`")
        orig_dtype = ref.dtype
        dev = ref.device
        cd = _master_dtype(ref)
        n = int(ref.shape[0])

        with _no_autocast(dev):
            if n == 0:
                z_empty = torch.zeros((0,), device=dev, dtype=orig_dtype)
                return dict(noise_logits=z_empty, p_noise=z_empty)

            ctx, fin = self._build_head_context(
                n,
                dev,
                cd,
                alpha_pred=alpha_pred,
                realized_vol=realized_vol,
                adv_usd=adv_usd,
                z_noise_energy=z_noise_energy,
                modality_present=modality_present,
            )
            if self.hidden_dim > 0:
                if h is not None:
                    h_c = h.to(device=dev, dtype=cd)
                    fin = fin & torch.isfinite(h_c).all(dim=-1)
                    h_s = _sanitize(h_c, 0.0)
                    if int(h_s.shape[-1]) > self.hidden_dim:
                        h_s = h_s[:, : self.hidden_dim]
                    elif int(h_s.shape[-1]) < self.hidden_dim:
                        pad = torch.zeros(
                            (n, self.hidden_dim - int(h_s.shape[-1])), device=dev, dtype=cd
                        )
                        h_s = torch.cat((h_s, pad), dim=-1)
                else:
                    h_s = torch.zeros((n, self.hidden_dim), device=dev, dtype=cd)
                inp = torch.cat((h_s, ctx), dim=-1)
            else:
                inp = ctx

            w_dt = self.noise_head[0].weight.dtype
            logits_raw = self.noise_head(inp.to(dtype=w_dt)).squeeze(-1).to(dtype=cd)
            logits_raw = logits_raw.clamp(-10.0, 10.0)
            # Fail-closed on non-finite input: logit = +10.0 -> p_noise ~= 1.0
            logits = torch.where(fin, logits_raw, torch.full_like(logits_raw, 10.0))
            p_noise = torch.where(fin, torch.sigmoid(logits_raw), torch.ones_like(logits_raw))

        return dict(
            noise_logits=logits.to(dtype=orig_dtype),
            p_noise=p_noise.to(dtype=orig_dtype),
        )

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        *,
        h: Tensor | None = None,
        realized_vol: Tensor | None = None,
        adv_usd: Tensor | None = None,
        z_noise_energy: Tensor | None = None,
        modality_present: Tensor | None = None,
        noise_logits: Tensor | None = None,
        p_noise: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute full Dual-Polarity Noise Dead-Zone loss + calibrated `p_noise` head loss."""
        if noise_logits is None:
            head_out = self.predict_noise_prob(
                h=h,
                alpha_pred=pred.detach(),
                realized_vol=realized_vol,
                adv_usd=adv_usd,
                z_noise_energy=z_noise_energy,
                modality_present=modality_present,
            )
            noise_logits = head_out["noise_logits"]
            p_noise = head_out["p_noise"]
        elif p_noise is None:
            p_noise = torch.sigmoid(noise_logits)

        terms = compute_dual_polarity_deadzone_terms(
            pred,
            target,
            market=self.cfg.market,
            realized_vol=realized_vol,
            adv_usd=adv_usd,
            noise_logits=noise_logits,
            p_noise=p_noise,
            valid_mask=valid_mask,
            config=self.cfg,
        )
        terms["noise_logits"] = noise_logits
        terms["p_noise"] = p_noise
        return terms


# =============================================================================
# 4. RegimeGatedCausalTTC (Strictly Causal SNR / Entropy / Staleness Gate)
# =============================================================================


@dataclass(frozen=True)
class RegimeGatedTTCConfig:
    """Configuration for `RegimeGatedCausalTTC` (monotonic stress-gated TTC)."""

    gate_min: float = 0.0
    gate_max: float = 1.0
    init_bias: float = 2.60
    init_temp: float = 2.00
    init_vol_base: float = 0.015
    ema_decay: float = 0.94
    eps: float = 1e-6


class RegimeGatedCausalTTC(nn.Module):
    """Strictly causal (`<= t`) cross-sectional SNR / noise-entropy / staleness TTC gate.

    Directly resolves the Chapter 17 finding where unconditional TTC hurt calm high-SNR
    `US_2013` while dominating noisy/volatile `US_2015` and `CN_2013`:
      - Softplus-positive weights on 6 causal session stress channels (`inv_snr`,
        `noise_entropy`, `vol_stress`, `modal_staleness`, `z_noise_energy`, `ttc_disagree`)
        mathematically guarantee smooth monotonicity in `[gate_min, gate_max] subset [0, 1]`.
      - Calm high-SNR sessions keep `g_ttc` low (lightweight TTC preserving clean base alpha);
        noisy, volatile, high-entropy, or stale-modality sessions push `g_ttc -> 1.0`.
      - Uses strictly `< t` EMA vol baseline (read BEFORE update) -> `0.0` future lookahead!
    """

    NUM_STRESS_FEATURES: int = 6

    def __init__(self, config: RegimeGatedTTCConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or RegimeGatedTTCConfig()
        if not (0.0 <= self.cfg.gate_min <= self.cfg.gate_max <= 1.0):
            raise ValueError(
                "Expected 0 <= gate_min <= gate_max <= 1; "
                f"got [{self.cfg.gate_min}, {self.cfg.gate_max}]"
            )
        # Strictly positive stress weights via softplus -> guaranteed monotonicity!
        init_w = (1.35, 1.00, 1.15, 0.90, 0.80, 0.65)
        raw_w = torch.zeros(self.NUM_STRESS_FEATURES, dtype=torch.float32)
        for i, val in enumerate(init_w):
            raw_w[i] = _inv_softplus(val)
        self.raw_feature_weights = nn.Parameter(raw_w)
        self.gate_bias = nn.Parameter(
            torch.full((), float(self.cfg.init_bias), dtype=torch.float32)
        )
        self.raw_gate_temp = nn.Parameter(
            torch.full((), _inv_softplus(self.cfg.init_temp), dtype=torch.float32)
        )
        self.register_buffer(
            "ema_vol_base", torch.full((), float(self.cfg.init_vol_base), dtype=torch.float32)
        )
        self.register_buffer("ema_steps", torch.zeros((), dtype=torch.float32))

    @torch.no_grad()
    def reset_causal_state(self) -> None:
        self.ema_vol_base.fill_(float(self.cfg.init_vol_base))
        self.ema_steps.zero_()

    def forward(
        self,
        *,
        alpha_base: Tensor,
        alpha_ttc: Tensor,
        epist_err: Tensor | None = None,
        vol_pred: Tensor | None = None,
        ttc_epistemic_delta: Tensor | None = None,
        ttc_epistemic_var: Tensor | None = None,
        spectral_snr: Tensor | None = None,
        z_noise_energy: Tensor | None = None,
        p_noise: Tensor | None = None,
        modality_mask: Tensor | None = None,
        modality_age: Tensor | None = None,
        update_ema: bool = False,
    ) -> dict[str, Tensor]:
        """Compute causal session gate `g_ttc in [0, 1]` and blend `alpha_base` / `alpha_ttc`."""
        orig_dtype = alpha_base.dtype
        dev = alpha_base.device
        cd = _master_dtype(alpha_base)
        n_assets = int(alpha_base.shape[0])

        with _no_autocast(dev):
            p_zero = 0.0 * (
                self.raw_feature_weights.sum() + self.gate_bias + self.raw_gate_temp
            ).to(device=dev, dtype=cd)
            if n_assets == 0:
                g0 = (
                    torch.full(
                        (), 0.5 * (self.cfg.gate_min + self.cfg.gate_max), device=dev, dtype=cd
                    )
                    + p_zero
                )
                z0 = torch.zeros((), device=dev, dtype=cd)
                return dict(
                    alpha_gated=alpha_base,
                    ttc_epistemic_delta_gated=(
                        ttc_epistemic_delta
                        if ttc_epistemic_delta is not None
                        else torch.zeros((0,), device=dev, dtype=orig_dtype)
                    ),
                    ttc_gate=g0.to(dtype=orig_dtype),
                    session_snr=z0.to(dtype=orig_dtype),
                    noise_entropy=z0.to(dtype=orig_dtype),
                    stress_features=torch.zeros(
                        (self.NUM_STRESS_FEATURES,), device=dev, dtype=orig_dtype
                    ),
                )

            ab = _sanitize(alpha_base.to(dtype=cd), 0.0)
            at = _sanitize(alpha_ttc.to(device=dev, dtype=cd), 0.0)
            ab_1d = ab[:, 0] if ab.ndim >= 2 else ab.reshape(n_assets)
            at_1d = at[:, 0] if at.ndim >= 2 else at.reshape(n_assets)

            # Track any non-finite signal/uncertainty to fail-closed toward defensive TTC
            any_bad = (~torch.isfinite(alpha_base)).any() | (~torch.isfinite(alpha_ttc)).any()

            if epist_err is not None:
                e_raw = (epist_err[:, 0] if epist_err.ndim >= 2 else epist_err.reshape(-1)).to(
                    device=dev, dtype=cd
                )
                any_bad = any_bad | (~torch.isfinite(e_raw)).any()
                e_1d = _sanitize(e_raw, 0.05).clamp(1e-4, 5.0)
            else:
                e_1d = torch.full((n_assets,), 0.02, device=dev, dtype=cd)

            if vol_pred is not None:
                v_raw = (vol_pred[:, 0] if vol_pred.ndim >= 2 else vol_pred.reshape(-1)).to(
                    device=dev, dtype=cd
                )
                any_bad = any_bad | (~torch.isfinite(v_raw)).any()
                v_1d = _sanitize(v_raw, 0.03).clamp(1e-4, 1.0)
            else:
                v_1d = torch.full((n_assets,), 0.02, device=dev, dtype=cd)

            # 1) Cross-sectional SNR (strictly causal session t observables)
            ab_c = ab_1d - ab_1d.mean()
            ab_std = torch.sqrt(ab_c.square().mean() + 1e-8)
            noise_scale = (e_1d.mean() + 0.5 * v_1d.mean()).clamp_min(1e-4)
            xs_snr = (ab_std / noise_scale).clamp(0.0, 50.0)
            if spectral_snr is not None:
                s_snr = _sanitize(spectral_snr.to(device=dev, dtype=cd).reshape(()), 0.0).clamp(
                    0.0, 50.0
                )
                eff_snr = 0.5 * xs_snr + 0.5 * s_snr
            else:
                eff_snr = xs_snr
            s0_inv_snr = 1.0 / (1.0 + eff_snr)  # in (0, 1]; low in calm high-SNR, high in noise

            # 2) Cross-sectional conviction / noise entropy in [0, 1]
            # Sharp high-SNR conviction -> low entropy; flat noisy conviction -> high entropy (~1)
            conv = ab_1d.abs() / (e_1d + 1e-4)
            conv_logp = F.log_softmax((conv / (conv.mean() + 1e-4)).clamp(0.0, 10.0), dim=0)
            conv_p = torch.exp(conv_logp)
            ent_raw = -(conv_p * conv_logp).sum()
            max_ent = math.log(float(max(n_assets, 2)))
            ent_norm = (
                (ent_raw / max_ent).clamp(0.0, 1.0)
                if n_assets >= 2
                else torch.full((), 0.5, device=dev, dtype=cd)
            )
            if p_noise is not None:
                pn_raw = p_noise.reshape(-1).to(device=dev, dtype=cd)
                any_bad = any_bad | (~torch.isfinite(pn_raw)).any()
                pn_mean = _sanitize(pn_raw, 1.0).clamp(0.0, 1.0).mean()
                s1_entropy = 0.45 * ent_norm + 0.55 * pn_mean
            else:
                s1_entropy = ent_norm

            # 3) Volatility regime stress vs strictly < t causal EMA vol baseline
            vol_base_prev = self.ema_vol_base.detach().to(device=dev, dtype=cd).clamp_min(1e-4)
            vol_mean = v_1d.mean()
            s2_vol = 0.5 * torch.tanh(vol_mean / (2.0 * vol_base_prev)) + 0.5 * torch.tanh(
                vol_mean / 0.025
            )

            # 4) Modal staleness / missingness (causal epistemic dispersion fallback if None)
            if modality_mask is not None or modality_age is not None:
                if modality_mask is not None:
                    mm = _sanitize(modality_mask.to(device=dev, dtype=cd), 0.0).clamp(0.0, 1.0)
                    miss_s = (1.0 - mm).mean()
                else:
                    miss_s = torch.zeros((), device=dev, dtype=cd)
                if modality_age is not None:
                    ma = _sanitize(modality_age.to(device=dev, dtype=cd), 0.0).clamp(0.0, 600.0)
                    age_s = torch.tanh(ma.mean() / 30.0)
                else:
                    age_s = torch.zeros((), device=dev, dtype=cd)
                s3_modal = (0.60 * miss_s + 0.40 * age_s).clamp(0.0, 1.0)
            else:
                e_disp = torch.sqrt((e_1d - e_1d.mean()).square().mean() + 1e-8)
                s3_modal = torch.tanh(e_disp / (e_1d.mean() + 1e-4))

            # 5) Latent noise subspace energy (or TTC alpha divergence fallback)
            if z_noise_energy is not None:
                zn_raw = z_noise_energy.reshape(-1).to(device=dev, dtype=cd)
                any_bad = any_bad | (~torch.isfinite(zn_raw)).any()
                s4_znoise = torch.tanh(_sanitize(zn_raw, 2.0).clamp(0.0, 10.0).mean())
            else:
                ttc_diff = (at_1d - ab_1d).abs().mean()
                s4_znoise = torch.tanh(ttc_diff / (ab_std + 1e-4))

            # 6) TTC cross-candidate disagreement stress (or epistemic/vol ratio fallback)
            if ttc_epistemic_var is not None:
                tv_raw = ttc_epistemic_var.reshape(-1).to(device=dev, dtype=cd)
                any_bad = any_bad | (~torch.isfinite(tv_raw)).any()
                tv_std = torch.sqrt(_sanitize(tv_raw, 1.0).clamp_min(0.0).mean() + 1e-10)
                s5_disagree = torch.tanh(tv_std / (ab_std + 1e-4))
            else:
                s5_disagree = torch.tanh(e_1d.mean() / (vol_mean + 1e-4))

            stress_vec = torch.stack(
                (s0_inv_snr, s1_entropy, s2_vol, s3_modal, s4_znoise, s5_disagree), dim=0
            )  # [6]

            # Strictly positive softplus weights -> monotone non-decreasing gate in stress!
            w_pos = F.softplus(self.raw_feature_weights.to(device=dev, dtype=cd))
            temp = F.softplus(self.raw_gate_temp.to(device=dev, dtype=cd)).clamp(0.2, 8.0)
            bias = self.gate_bias.to(device=dev, dtype=cd)
            logit_g = (temp * ((w_pos * stress_vec).sum() - bias)).clamp(-10.0, 10.0)
            g_unit = torch.sigmoid(logit_g)
            # Fail-closed toward defensive TTC (gate_max) if any non-finite input was detected
            g_eff = float(self.cfg.gate_min) + float(self.cfg.gate_max - self.cfg.gate_min) * g_unit
            g_ttc = torch.where(
                any_bad,
                torch.full_like(g_eff, float(self.cfg.gate_max)) + p_zero,
                g_eff,
            )

            alpha_gated = (1.0 - g_ttc) * ab + g_ttc * at
            if ttc_epistemic_delta is not None:
                d_ttc = _sanitize(ttc_epistemic_delta.to(device=dev, dtype=cd), 0.0)
                delta_gated = (g_ttc * d_ttc).to(dtype=ttc_epistemic_delta.dtype)
            else:
                delta_gated = torch.zeros((n_assets,), device=dev, dtype=orig_dtype)

            # Strictly post-gating causal EMA update (for session t+1, never read at t!)
            if update_ema:
                with torch.no_grad():
                    vol_win = torch.minimum(vol_mean.clamp_min(1e-4), 4.0 * vol_base_prev)
                    new_vb = (
                        float(self.cfg.ema_decay) * vol_base_prev
                        + (1.0 - float(self.cfg.ema_decay)) * vol_win
                    )
                    upd_vb = torch.where(
                        torch.isfinite(new_vb) & (~any_bad), new_vb, vol_base_prev
                    ).to(device=self.ema_vol_base.device, dtype=self.ema_vol_base.dtype)
                    self.ema_vol_base.copy_(upd_vb)
                    self.ema_steps.add_(1.0)

        return dict(
            alpha_gated=alpha_gated.to(dtype=orig_dtype),
            ttc_epistemic_delta_gated=delta_gated,
            ttc_gate=g_ttc.to(dtype=orig_dtype),
            session_snr=eff_snr.to(dtype=orig_dtype),
            noise_entropy=s1_entropy.to(dtype=orig_dtype),
            stress_features=stress_vec.to(dtype=orig_dtype),
        )


# =============================================================================
# 5. ExtremeNoiseAbstentionShaper (Cal-Only, Hard Gross Floor >= 0.65, 0 Leak)
# =============================================================================


class ExtremeNoiseAbstentionShaper:
    """Strictly `cal`-only causal noise-rejection shaper with HARD anti-cash-hiding floor.

    Combines `p_noise` (dead-zone probability), `z_noise_energy` (noise-subspace energy), and
    Wave-6D `failure_probs` (`[N, 4]`) using strictly frozen `cal`-fitted medians & conformal
    thresholds:
      - HARD anti-cash-hiding invariant: `gross_floor >= 0.65` (raises `ValueError` if < 0.65;
        enforces `sum_i |w_i| >= gross_floor` on every valid session with >= 2 spread assets).
      - Exact `0.0` intra-eval lookahead: frozen `cal` medians & thresholds only.
      - Exact `0.0` bit-for-bit online day-0 == batch equivalence via unified `shape_session`.
      - Fail-closed `NaN`/`Inf` veto with `0` cross-session EMA/inertia cascade.
      - Strict FM-8 `US` (`5 bps`) vs `CN` (`15 bps`) isolation & pre-2024 seal (`< 19723`).
    """

    def __init__(
        self,
        *,
        market: Literal["US", "CN"] = "US",
        gross_floor: float = 0.65,
        min_breadth_floor: float = 0.35,
        max_asset_table: int = 32_768,
        seed: int = 42,
    ) -> None:
        if market not in VALID_MARKETS:
            raise ValueError(f"FM-8 invalid market {market!r}; must be in {VALID_MARKETS}")
        if (
            isinstance(gross_floor, bool)
            or not math.isfinite(float(gross_floor))
            or float(gross_floor) < HARD_GROSS_FLOOR_MIN
            or float(gross_floor) > 1.0
        ):
            raise ValueError(
                f"Anti-cash-hiding violation: gross_floor={gross_floor} must be finite in "
                f"[{HARD_GROSS_FLOOR_MIN}, 1.0]"
            )
        if (
            isinstance(min_breadth_floor, bool)
            or not math.isfinite(float(min_breadth_floor))
            or not (0.10 <= float(min_breadth_floor) <= 1.0)
        ):
            raise ValueError(
                f"min_breadth_floor must be finite in [0.10, 1.0]; got {min_breadth_floor}"
            )

        self.market: Literal["US", "CN"] = market
        self.gross_floor: float = float(gross_floor)
        self.min_breadth_floor: float = float(min_breadth_floor)
        self.max_asset_table: int = max(1024, int(max_asset_table))
        self.seed: int = int(seed)

        self.fitted: bool = False
        # Frozen `cal`-only calibration tensors (0 eval lookahead!)
        self.risk_weights: Tensor = torch.full((3,), 1.0 / 3.0, dtype=torch.float32)
        self.cal_z_noise_med: Tensor = torch.full((), 1.0, dtype=torch.float32)
        self.cal_risk_med: Tensor = torch.full((), 0.5, dtype=torch.float32)
        self.tau_cal_tensor: Tensor = torch.full((), 1.0e6, dtype=torch.float32)
        self.soft_gamma: float = 0.0
        self.gross_slope: float = 0.50
        self.alpha_damp: float = 0.45

        # Optional offline cal-fitted fallback noise-zone logistic head (when p_noise not supplied)
        self.offline_feat_mean: Tensor | None = None
        self.offline_feat_std: Tensor | None = None
        self.offline_nz_w: Tensor | None = None
        self.offline_nz_b: Tensor | None = None

    @property
    def tau_cal(self) -> float:
        return float(self.tau_cal_tensor)

    def init_online_state(self, device: torch.device) -> dict[str, Tensor]:
        """Create a fresh causal per-asset inertia table for online / session streaming."""
        cap = self.max_asset_table
        return dict(
            prev_pred=torch.zeros(cap, device=device, dtype=torch.float32),
            seen=torch.zeros(cap, device=device, dtype=torch.bool),
        )

    @staticmethod
    def _normalize_bounds(raw_bounds: Any) -> list[tuple[int, int]]:
        if isinstance(raw_bounds, Tensor):
            return [
                (int(raw_bounds[i, 0]), int(raw_bounds[i, 1]))
                for i in range(int(raw_bounds.shape[0]))
            ]
        return [(int(row[0]), int(row[1])) for row in raw_bounds]

    def _build_offline_nz_features(
        self,
        pred: Tensor,
        vol: Tensor,
        adv: Tensor,
        conf: Tensor | None,
    ) -> Tensor:
        """Strictly single-session causal `[N, 5]` features for offline `p_noise` fallback."""
        dev = pred.device
        n = int(pred.shape[0])
        p = _sanitize(pred.float(), 0.0)
        v = _sanitize(vol.float(), 0.02).clamp(1e-4, 0.5)
        a = _sanitize(adv.float(), 1e7).clamp(1e4, 1e12)
        c = (
            _sanitize(conf.float(), 0.5).clamp(0.0, 1.0)
            if conf is not None
            else torch.full((n,), 0.5, device=dev, dtype=torch.float32)
        )
        p_rms = torch.sqrt(p.square().mean() + 1e-8).clamp_min(1e-5)
        hurdle = estimate_asset_friction_hurdle(
            v, a, n_assets=n, device=dev, dtype=torch.float32, market=self.market, cost_mult=1.0
        )
        return torch.stack(
            (
                (p.abs() / p_rms).clamp(0.0, 6.0),
                (v * 20.0).clamp(0.0, 6.0),
                (hurdle / v.clamp_min(1e-4)).clamp(0.0, 6.0),
                (p.abs() / hurdle.clamp_min(1e-5)).clamp(0.0, 10.0),
                1.0 - c,
            ),
            dim=-1,
        )

    def _compute_session_risk(
        self,
        *,
        pred: Tensor,
        vol: Tensor,
        adv: Tensor | None,
        p_noise: Tensor | None,
        z_noise_energy: Tensor | None,
        failure_probs: Tensor | None,
        conf: Tensor | None,
        rw: Tensor,
        z_med: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute strictly single-session fail-closed `(risk [N], fin_ok [N])` (`0` syncs)."""
        dev = pred.device
        n = int(pred.shape[0])
        p_r = pred.reshape(-1)
        v_r = vol.reshape(-1)
        fin = torch.isfinite(p_r) & torch.isfinite(v_r)
        if adv is not None:
            adv_r = adv.reshape(-1)
            fin = fin & torch.isfinite(adv_r)
            adv_use = adv_r
        else:
            adv_use = torch.full((n,), 1e7, device=dev, dtype=torch.float32)
        if conf is not None:
            fin = fin & torch.isfinite(conf.reshape(-1))

        # 1) p_noise channel in [0, 1]
        if p_noise is not None:
            pn_r = p_noise.reshape(-1).to(device=dev, dtype=torch.float32)
            fin = fin & torch.isfinite(pn_r)
            pn_c = _sanitize(pn_r, 1.0).clamp(0.0, 1.0)
        elif (
            self.offline_nz_w is not None
            and self.offline_nz_b is not None
            and self.offline_feat_mean is not None
            and self.offline_feat_std is not None
        ):
            feats = self._build_offline_nz_features(p_r, v_r, adv_use, conf)
            fm = self.offline_feat_mean.to(device=dev)
            fs = self.offline_feat_std.to(device=dev)
            x_n = ((feats - fm) / fs).clamp(-5.0, 5.0)
            pn_c = torch.sigmoid(
                (x_n @ self.offline_nz_w.to(device=dev) + self.offline_nz_b.to(device=dev))
                .squeeze(-1)
                .clamp(-10.0, 10.0)
            )
        else:
            # Pure causal proxy if neither p_noise nor offline head is present
            hurdle = estimate_asset_friction_hurdle(
                v_r, adv_use, n_assets=n, device=dev, dtype=torch.float32, market=self.market
            )
            pn_c = (hurdle / (hurdle + _sanitize(p_r.float(), 0.0).abs())).clamp(0.0, 1.0)

        # 2) z_noise_energy channel normalized strictly by FROZEN cal median!
        if z_noise_energy is not None:
            zn_r = z_noise_energy.reshape(-1).to(device=dev, dtype=torch.float32)
            fin = fin & torch.isfinite(zn_r)
            zn_s = _sanitize(zn_r, 1e3).clamp_min(0.0)
            zm = z_med.to(device=dev, dtype=torch.float32).clamp_min(1e-4)
            zn_norm = zn_s / (zn_s + zm)
        else:
            zn_norm = pn_c

        # 3) Wave-6D failure probabilities channel in [0, 1]
        if failure_probs is not None:
            fp_r = failure_probs.to(device=dev, dtype=torch.float32)
            if fp_r.ndim == 2:
                fin = fin & torch.isfinite(fp_r).all(dim=-1)
                fp_c = _sanitize(fp_r, 1.0).clamp(0.0, 1.0).mean(dim=-1)
            else:
                fin = fin & torch.isfinite(fp_r.reshape(-1))
                fp_c = _sanitize(fp_r.reshape(-1), 1.0).clamp(0.0, 1.0)
        elif conf is not None:
            fp_c = 1.0 - _sanitize(conf.reshape(-1).float(), 0.0).clamp(0.0, 1.0)
        else:
            fp_c = pn_c

        rw_d = rw.to(device=dev, dtype=torch.float32)
        risk_clean = rw_d[0] * pn_c + rw_d[1] * zn_norm + rw_d[2] * fp_c
        # Strictly fail-closed on ANY non-finite input!
        risk = torch.where(fin, risk_clean, torch.full_like(risk_clean, 1.0e6))
        return risk, fin

    def _shape_session_core(
        self,
        *,
        pred: Tensor,
        vol: Tensor,
        risk: Tensor,
        fin: Tensor,
        aid: Tensor | None,
        tau: Tensor,
        risk_med: Tensor,
        gamma: float,
        online_state: dict[str, Tensor] | None,
    ) -> dict[str, Tensor]:
        """Single-session zero-sync shaper enforcing HARD `gross_floor >= 0.65`."""
        dev = pred.device
        n = int(pred.shape[0])
        if n == 0:
            z_e = torch.zeros(0, device=dev, dtype=torch.float32)
            return dict(
                pred_shaped=z_e,
                weights_shaped=z_e,
                risk_score=z_e,
                keep_mask=torch.zeros(0, device=dev, dtype=torch.bool),
                gross_exposure=torch.zeros((), device=dev, dtype=torch.float32),
                target_gross=torch.full((), self.gross_floor, device=dev, dtype=torch.float32),
                noise_rejection_rate=torch.zeros((), device=dev, dtype=torch.float32),
            )

        p_raw = pred.reshape(-1).float()
        v_s = _sanitize(vol.reshape(-1).float(), 0.02).clamp(1e-4, 0.5)
        r_raw = risk.reshape(-1).float()
        tau_d = tau.to(device=dev, dtype=torch.float32)

        # 1) Fail-closed base keep mask
        valid_fin = fin & torch.isfinite(p_raw) & torch.isfinite(r_raw)
        keep_raw = valid_fin & (r_raw <= tau_d)

        # 2) Zero-sync minimum surviving breadth floor on finite assets (prevents empty book!)
        n_fin = valid_fin.to(dtype=torch.int64).sum()
        min_k_f = torch.ceil(n_fin.to(dtype=torch.float32) * self.min_breadth_floor)
        min_k = torch.minimum(
            n_fin, torch.maximum(min_k_f.to(dtype=torch.int64), torch.full_like(n_fin, 2))
        )
        r_sort_key = torch.where(valid_fin, r_raw, torch.full_like(r_raw, 1.0e9))
        order = torch.argsort(r_sort_key, dim=0)
        rank_pos = torch.zeros(n, device=dev, dtype=torch.int64)
        rank_pos.scatter_(0, order, torch.arange(n, device=dev, dtype=torch.int64))
        floor_keep = valid_fin & (rank_pos < min_k)
        keep = keep_raw | floor_keep

        # 3) Noise-attenuated signal shaping + optional causal per-asset inertia (0 NaN cascade!)
        p_safe = torch.where(keep, p_raw, torch.zeros_like(p_raw))
        r_safe = torch.where(keep, r_raw.clamp(0.0, 1.5), torch.ones_like(r_raw))
        scale = (1.0 - self.alpha_damp * r_safe).clamp(0.25, 1.0)
        pred_shaped = torch.where(keep, p_safe * scale, torch.zeros_like(p_safe))

        if online_state is not None:
            cap = int(online_state["prev_pred"].shape[0])
            ids = (
                aid.reshape(-1).long().remainder(cap)
                if aid is not None
                else torch.arange(n, device=dev, dtype=torch.int64).remainder(cap)
            )
            if gamma > 0.0:
                seen = online_state["seen"][ids]
                prev_v = online_state["prev_pred"][ids]
                blended = (1.0 - gamma) * pred_shaped + gamma * prev_v
                pred_shaped = torch.where(keep & seen, blended, pred_shaped)
            # Never poison causal inertia state with rejected or non-finite values!
            online_state["prev_pred"][ids] = torch.where(
                keep, pred_shaped, torch.zeros_like(pred_shaped)
            )
            online_state["seen"][ids] = keep

        # 4) HARD Anti-Cash-Hiding Gross Floor (`target_gross in [gross_floor, 1.0]`, >= 0.65!)
        fin_f = valid_fin.to(dtype=torch.float32)
        mean_r = (
            torch.where(valid_fin, r_raw.clamp(0.0, 2.0), torch.zeros_like(r_raw)) * fin_f
        ).sum() / fin_f.sum().clamp_min(1.0)
        rm_d = risk_med.to(device=dev, dtype=torch.float32)
        target_gross = (1.0 - self.gross_slope * F.relu(mean_r - rm_d)).clamp(self.gross_floor, 1.0)

        # Dollar-neutral inverse-vol portfolio weights satisfying L1 == target_gross >= 0.65!
        act_f = keep.to(dtype=torch.float32)
        n_act = act_f.sum()
        raw_w = torch.where(keep, pred_shaped / v_s, torch.zeros_like(pred_shaped))
        mean_w = (raw_w * act_f).sum() / n_act.clamp_min(1.0)
        raw_w = torch.where(keep, raw_w - mean_w, torch.zeros_like(raw_w))
        l1_raw = raw_w.abs().sum()

        # If kept predictions had spread, normalize strictly to target_gross (>= gross_floor).
        # If kept slice collapsed to flat constant while raw finite predictions had spread,
        # fall back to finite raw spread so the shaper NEVER cheats by hiding in cash!
        raw_w_fb = torch.where(valid_fin, _sanitize(p_raw, 0.0) / v_s, torch.zeros_like(p_raw))
        mean_fb = (raw_w_fb * fin_f).sum() / fin_f.sum().clamp_min(1.0)
        raw_w_fb = torch.where(valid_fin, raw_w_fb - mean_fb, torch.zeros_like(raw_w_fb))
        l1_fb = raw_w_fb.abs().sum()

        use_primary = (n_act >= 2.0) & (l1_raw > 1e-10)
        use_fallback = (~use_primary) & (fin_f.sum() >= 2.0) & (l1_fb > 1e-10)
        w_prim = raw_w * (target_gross / l1_raw.clamp_min(1e-10))
        w_fb = raw_w_fb * (target_gross / l1_fb.clamp_min(1e-10))
        weights_shaped = torch.where(
            use_primary,
            w_prim,
            torch.where(use_fallback, w_fb, torch.zeros_like(raw_w)),
        )
        actual_gross = weights_shaped.abs().sum()
        rej_rate = (
            1.0 - (keep.to(dtype=torch.float32) * fin_f).sum() / fin_f.sum().clamp_min(1.0)
        ).clamp(0.0, 1.0)

        return dict(
            pred_shaped=pred_shaped,
            weights_shaped=weights_shaped,
            risk_score=r_raw,
            keep_mask=keep,
            gross_exposure=actual_gross,
            target_gross=target_gross,
            noise_rejection_rate=rej_rate,
        )

    @torch.no_grad()
    def shape_session(
        self,
        *,
        pred: Tensor,
        vol: Tensor,
        adv: Tensor | None = None,
        p_noise: Tensor | None = None,
        z_noise_energy: Tensor | None = None,
        failure_probs: Tensor | None = None,
        conf: Tensor | None = None,
        aid: Tensor | None = None,
        online_state: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Strictly causal single-session online shaper (`0` syncs, `0` future lookahead)."""
        risk, fin = self._compute_session_risk(
            pred=pred,
            vol=vol,
            adv=adv,
            p_noise=p_noise,
            z_noise_energy=z_noise_energy,
            failure_probs=failure_probs,
            conf=conf,
            rw=self.risk_weights,
            z_med=self.cal_z_noise_med,
        )
        return self._shape_session_core(
            pred=pred,
            vol=vol,
            risk=risk,
            fin=fin,
            aid=aid,
            tau=self.tau_cal_tensor,
            risk_med=self.cal_risk_med,
            gamma=self.soft_gamma,
            online_state=online_state,
        )

    def _quick_cal_sr2x_and_gross(
        self,
        weights_all: Tensor,
        y_all: Tensor,
        aid_all: Tensor,
        bounds: list[tuple[int, int]],
    ) -> tuple[float, float]:
        """Fast causal 2x-cost net Sharpe & min gross exposure strictly for `cal` selection."""
        dev = weights_all.device
        cap = self.max_asset_table
        prev_w = torch.zeros(cap, device=dev, dtype=torch.float32)
        base_bps = _CN_BASE_COST_BPS if self.market == "CN" else _US_BASE_COST_BPS
        n_b = len(bounds)
        net2_t = torch.zeros(max(n_b, 1), device=dev, dtype=torch.float32)
        min_gross = 1.0
        valid_b = 0
        for lo, hi in bounds:
            if hi <= lo:
                continue
            w = weights_all[lo:hi].float()
            ys = _sanitize(y_all[lo:hi].float(), 0.0)
            ids = aid_all[lo:hi].long().remainder(cap)
            dw = (w - prev_w[ids]).abs().sum()
            cost_2x = 2.0 * dw * (base_bps * 1e-4)
            net2_t[valid_b] = (w * ys).sum() - cost_2x
            g_s = float(w.abs().sum())
            if g_s > 0.0:
                min_gross = min(min_gross, g_s)
            prev_w.zero_()
            prev_w[ids] = w
            valid_b += 1
        if valid_b < 2:
            return 0.0, min_gross
        r_sl = net2_t[:valid_b]
        sd = float(r_sl.std(unbiased=True))
        sr2 = (float(r_sl.mean()) / sd * math.sqrt(252.0)) if sd > 1e-12 else 0.0
        return sr2, min_gross

    def fit_cal(
        self,
        cal_arr: Mapping[str, Any],
        *,
        n_steps: int = 60,
        max_day: int | None = None,
    ) -> dict[str, float]:
        """Fit frozen `cal` medians, risk weights, conformal `tau_cal`, & inertia on `cal`."""
        if max_day is not None and int(max_day) >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(
                f"SEAL VIOLATION on cal fit: max_day={max_day} >= {PRE_2024_DAY_LIMIT}"
            )
        pred = cal_arr["pred"].detach().float()
        y = cal_arr["y"].detach().float()
        vol = cal_arr["vol"].detach().float()
        adv = cal_arr.get("adv")
        adv_t = adv.detach().float() if isinstance(adv, Tensor) else torch.full_like(vol, 1e7)
        conf = cal_arr.get("conf")
        conf_t = conf.detach().float() if isinstance(conf, Tensor) else None
        p_noise_in = cal_arr.get("p_noise")
        p_noise_t = p_noise_in.detach().float() if isinstance(p_noise_in, Tensor) else None
        z_noise_in = cal_arr.get("z_noise_energy")
        z_noise_t = z_noise_in.detach().float() if isinstance(z_noise_in, Tensor) else None
        fp_in = cal_arr.get("failure_probs")
        fp_t = fp_in.detach().float() if isinstance(fp_in, Tensor) else None
        aid = cal_arr.get("aid")
        aid_t = (
            aid.detach().long()
            if isinstance(aid, Tensor)
            else torch.arange(int(pred.shape[0]), device=pred.device, dtype=torch.int64)
        )
        bounds = self._normalize_bounds(cal_arr["bounds"])
        dev = pred.device
        m_cal = int(pred.shape[0])

        # Fit offline logistic noise-zone head on cal if p_noise was not directly supplied
        if p_noise_t is None and m_cal > 0:
            feats_list: list[Tensor] = []
            lbl_list: list[Tensor] = []
            fin_list: list[Tensor] = []
            for lo, hi in bounds:
                if hi <= lo:
                    continue
                fs = self._build_offline_nz_features(
                    pred[lo:hi],
                    vol[lo:hi],
                    adv_t[lo:hi],
                    conf_t[lo:hi] if conf_t is not None else None,
                )
                hurdle_s = estimate_asset_friction_hurdle(
                    vol[lo:hi],
                    adv_t[lo:hi],
                    n_assets=hi - lo,
                    device=dev,
                    dtype=torch.float32,
                    market=self.market,
                )
                ys = y[lo:hi]
                fin_s = (
                    torch.isfinite(pred[lo:hi]) & torch.isfinite(ys) & torch.isfinite(vol[lo:hi])
                )
                lbl_s = (_sanitize(ys, 0.0).abs() <= hurdle_s).float()
                feats_list.append(fs)
                lbl_list.append(lbl_s)
                fin_list.append(fin_s.float())
            if feats_list:
                f_all = torch.cat(feats_list, dim=0)
                l_all = torch.cat(lbl_list, dim=0)
                v_all = torch.cat(fin_list, dim=0)
                f_mu = f_all.mean(dim=0)
                f_sd = f_all.std(dim=0, unbiased=False).clamp_min(1e-4)
                x_n = ((f_all - f_mu) / f_sd).clamp(-5.0, 5.0)
                w_nz = torch.zeros(
                    x_n.shape[1], 1, device=dev, dtype=torch.float32, requires_grad=True
                )
                b_nz = torch.zeros(1, device=dev, dtype=torch.float32, requires_grad=True)
                opt = torch.optim.Adam([w_nz, b_nz], lr=0.08)
                v_den = v_all.sum().clamp_min(1.0)
                for _ in range(max(10, int(n_steps))):
                    opt.zero_grad(set_to_none=True)
                    lg = (x_n @ w_nz + b_nz).squeeze(-1).clamp(-10.0, 10.0)
                    pr = torch.sigmoid(lg)
                    bce = F.binary_cross_entropy_with_logits(lg, l_all, reduction="none")
                    br = (pr - l_all).square()
                    loss = ((bce + 0.5 * br) * v_all).sum() / v_den + 1e-2 * w_nz.square().mean()
                    loss.backward()
                    opt.step()
                self.offline_feat_mean = f_mu.detach().clone()
                self.offline_feat_std = f_sd.detach().clone()
                self.offline_nz_w = w_nz.detach().clone()
                self.offline_nz_b = b_nz.detach().clone()

        with torch.no_grad():
            # Freeze cal median of z_noise_energy strictly on cal split (0 eval lookahead!)
            if z_noise_t is not None:
                z_fin = torch.isfinite(z_noise_t) & (z_noise_t >= 0.0)
                self.cal_z_noise_med = (
                    _zero_sync_quantile_1d(z_noise_t, 0.50, z_fin).clamp_min(1e-4).detach().clone()
                )
            else:
                self.cal_z_noise_med = torch.full((), 1.0, device=dev, dtype=torch.float32)

            rw_specs = (
                (0.45, 0.25, 0.30),
                (0.60, 0.20, 0.20),
                (0.30, 0.20, 0.50),
            )
            rw_cands: list[Tensor] = []
            for spec in rw_specs:
                t_w = torch.zeros(3, device=dev, dtype=torch.float32)
                for idx_w, v_w in enumerate(spec):
                    t_w[idx_w] = v_w
                rw_cands.append(t_w / t_w.sum())

            best_sr2 = -1e9
            best_rw = rw_cands[0]
            best_tau = torch.full((), 1.0e6, device=dev, dtype=torch.float32)
            best_rmed = torch.full((), 0.5, device=dev, dtype=torch.float32)
            best_gamma = 0.0
            best_min_g = 1.0

            for rw_c in rw_cands:
                risk_all = torch.zeros(m_cal, device=dev, dtype=torch.float32)
                fin_all = torch.zeros(m_cal, device=dev, dtype=torch.bool)
                for lo, hi in bounds:
                    if hi <= lo:
                        continue
                    rs, fs = self._compute_session_risk(
                        pred=pred[lo:hi],
                        vol=vol[lo:hi],
                        adv=adv_t[lo:hi],
                        p_noise=p_noise_t[lo:hi] if p_noise_t is not None else None,
                        z_noise_energy=z_noise_t[lo:hi] if z_noise_t is not None else None,
                        failure_probs=fp_t[lo:hi] if fp_t is not None else None,
                        conf=conf_t[lo:hi] if conf_t is not None else None,
                        rw=rw_c,
                        z_med=self.cal_z_noise_med,
                    )
                    risk_all[lo:hi] = rs
                    fin_all[lo:hi] = fs
                r_med = _zero_sync_quantile_1d(risk_all, 0.50, fin_all).clamp(0.05, 0.95)
                for keep_q in (1.0, 0.85, 0.70, 0.55):
                    tau_c = (
                        _zero_sync_quantile_1d(risk_all, keep_q, fin_all)
                        if keep_q < 0.999
                        else torch.full((), 1.0e6, device=dev, dtype=torch.float32)
                    )
                    for gamma_c in (0.0, 0.25):
                        w_all = torch.zeros(m_cal, device=dev, dtype=torch.float32)
                        ost = self.init_online_state(dev)
                        for lo, hi in bounds:
                            if hi <= lo:
                                continue
                            s_out = self._shape_session_core(
                                pred=pred[lo:hi],
                                vol=vol[lo:hi],
                                risk=risk_all[lo:hi],
                                fin=fin_all[lo:hi],
                                aid=aid_t[lo:hi],
                                tau=tau_c,
                                risk_med=r_med,
                                gamma=gamma_c,
                                online_state=ost,
                            )
                            w_all[lo:hi] = s_out["weights_shaped"]
                        sr2, min_g = self._quick_cal_sr2x_and_gross(w_all, y, aid_t, bounds)
                        if sr2 > best_sr2:
                            best_sr2 = sr2
                            best_rw = rw_c
                            best_tau = tau_c
                            best_rmed = r_med
                            best_gamma = gamma_c
                            best_min_g = min_g

            self.risk_weights = best_rw.detach().clone()
            self.tau_cal_tensor = best_tau.detach().clone()
            self.cal_risk_med = best_rmed.detach().clone()
            self.soft_gamma = float(best_gamma)
            self.fitted = True

        return dict(
            cal_sr2x=round(float(best_sr2), 4),
            tau_cal=round(float(self.tau_cal_tensor), 5),
            cal_risk_med=round(float(self.cal_risk_med), 5),
            cal_z_noise_med=round(float(self.cal_z_noise_med), 5),
            selected_gamma=round(self.soft_gamma, 3),
            cal_min_gross=round(float(best_min_g), 4),
        )

    @torch.no_grad()
    def transform_eval(
        self,
        ev_arr: Mapping[str, Any],
        *,
        max_day: int | None = None,
    ) -> dict[str, Tensor]:
        """Strictly causal batch eval transform via unified `shape_session` (`0.0` online diff)."""
        if not self.fitted:
            raise RuntimeError("Must call fit_cal() before transform_eval()")
        if max_day is not None and int(max_day) >= PRE_2024_DAY_LIMIT:
            raise RuntimeError(
                f"SEAL VIOLATION on eval transform: max_day={max_day} >= {PRE_2024_DAY_LIMIT}"
            )
        pred = ev_arr["pred"].detach().float()
        vol = ev_arr["vol"].detach().float()
        adv = ev_arr.get("adv")
        adv_t = adv.detach().float() if isinstance(adv, Tensor) else None
        p_noise_in = ev_arr.get("p_noise")
        p_noise_t = p_noise_in.detach().float() if isinstance(p_noise_in, Tensor) else None
        z_noise_in = ev_arr.get("z_noise_energy")
        z_noise_t = z_noise_in.detach().float() if isinstance(z_noise_in, Tensor) else None
        fp_in = ev_arr.get("failure_probs")
        fp_t = fp_in.detach().float() if isinstance(fp_in, Tensor) else None
        conf = ev_arr.get("conf")
        conf_t = conf.detach().float() if isinstance(conf, Tensor) else None
        aid = ev_arr.get("aid")
        aid_t = aid.detach().long() if isinstance(aid, Tensor) else None
        bounds = self._normalize_bounds(ev_arr["bounds"])

        dev = pred.device
        m_ev = int(pred.shape[0])
        n_sess = len(bounds)
        pred_shaped = torch.zeros(m_ev, device=dev, dtype=torch.float32)
        weights_shaped = torch.zeros(m_ev, device=dev, dtype=torch.float32)
        risk_score = torch.zeros(m_ev, device=dev, dtype=torch.float32)
        keep_mask = torch.zeros(m_ev, device=dev, dtype=torch.bool)
        gross_exposure = torch.zeros(n_sess, device=dev, dtype=torch.float32)
        target_gross = torch.zeros(n_sess, device=dev, dtype=torch.float32)
        noise_rej_rate = torch.zeros(n_sess, device=dev, dtype=torch.float32)

        ost = self.init_online_state(dev)
        for s_i, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            s_out = self.shape_session(
                pred=pred[lo:hi],
                vol=vol[lo:hi],
                adv=adv_t[lo:hi] if adv_t is not None else None,
                p_noise=p_noise_t[lo:hi] if p_noise_t is not None else None,
                z_noise_energy=z_noise_t[lo:hi] if z_noise_t is not None else None,
                failure_probs=fp_t[lo:hi] if fp_t is not None else None,
                conf=conf_t[lo:hi] if conf_t is not None else None,
                aid=aid_t[lo:hi] if aid_t is not None else None,
                online_state=ost,
            )
            pred_shaped[lo:hi] = s_out["pred_shaped"]
            weights_shaped[lo:hi] = s_out["weights_shaped"]
            risk_score[lo:hi] = s_out["risk_score"]
            keep_mask[lo:hi] = s_out["keep_mask"]
            gross_exposure[s_i] = s_out["gross_exposure"]
            target_gross[s_i] = s_out["target_gross"]
            noise_rej_rate[s_i] = s_out["noise_rejection_rate"]

        return dict(
            pred_shaped=pred_shaped,
            weights_shaped=weights_shaped,
            risk_score=risk_score,
            keep_mask=keep_mask,
            gross_exposure=gross_exposure,
            target_gross=target_gross,
            noise_rejection_rate=noise_rej_rate,
        )
