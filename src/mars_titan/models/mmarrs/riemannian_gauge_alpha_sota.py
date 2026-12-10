"""Wave-8D: Causal Gauge-Equivariant Fisher-Metric Financial Operator Across ALL 5 Families.

Original publishable PhD architecture grounded in Riemannian Information Geometry, Causal
Invariant Risk Minimization (IRM), and KL-Trust-Region Natural-Gradient Test-Time Adaptation.
Strict IEEE `FP32` (`FP64`-reference safe), `O(N * D * r)` up to `N = 6,000+`, zero host syncs,
zero `cuSOLVER` syncs (`cholesky_ex` / `solve_ex(..., check_errors=False)` ONLY), zero
`torch._dynamo` graph breaks, `N = 0 / 1 / NaN / Inf` autograd safe, exact `0.0` causality,
exact `0.0` online==batch equivalence, and `gross_floor >= 0.65` anti-cash-hiding compliance.

Why static Euclidean readouts fail across financial regime shifts (`2013 -> 2015`,
`2019 -> 2020 -> 2022`):
    When macroeconomic shocks deform and rotate the cross-sectional latent covariance
    `Sigma_t = Cov(h_t)` (equivalently rotating the cross-sectional Fisher information metric
    `G_t = Sigma_t^{-1}` on the Gaussian latent manifold), a fixed Euclidean readout contracts
    low-volatility alpha axes and explodes high-volatility macro beta modes.

Four mathematically principled pillars unified in `CausalRiemannianGaugeOperator`:
  1. `CausalFisherMetricTransport`:
     Tracks strictly causal `< t` low-rank + isotropic covariance `(mu_{<t}, Q_{<t}, S_{<t},
     v_{<t})` in `O(N * D * r)` via implicit subspace Cholesky-QR (`cholesky_ex` +
     `solve_ex(check_errors=False)`) stored in zero-reset `*_traces` buffers. Computes the
     exact rank-free Woodbury inverse-square-root isometry `Sigma_{<t}^{-1/2} = G_t^{1/2}`
     using scaled Denman-Beavers `r x r` SPD square roots (ZERO `N x N` matrices, ZERO `D x D`
     inversions, ZERO `eigh`/`svd`, ZERO `cuSOLVER` syncs!) and parallel-transports every
     asset latent `h_{i,t} -> h_tilde_{i,t}` into a gauge-invariant canonical tangent frame.
  2. `InvariantSpuriousGaugeProjector`:
     Maintains strictly causal `< t` dual-timescale environment statistics (`env_fast` vs
     `env_slow` predictive directions + Welford-safe causal variance traces, zero catastrophic
     cancellation) and constructs an exact orthogonal direct-sum decomposition
     `h_tilde = h_inv (+) h_spur` (`h_inv + h_spur == h_tilde`, `<h_inv, h_spur> == 0`),
     assigning high stable weight to universal cross-regime alpha while explicitly attenuating
     regime-spurious directions via cross-sectional orthogonality + analytical IRMv1/V-REx
     environment gradient-variance regularization.
  3. `CausalNaturalTangentAdaptation`:
     Consumes strictly matured `< t` realized returns via `step_matured(...)` and executes a
     single Fisher-preconditioned natural-gradient step subject to BOTH a per-step KL
     trust-region constraint (`0.5 * ||delta||_F^2 <= 0.5 * kl_step_max^2`) AND a global
     Frobenius ball invariant (`||Delta W||_F <= delta_max`) in the canonical tangent frame —
     eliminating the divergence of naive Euclidean online refitting (`H1-a`), guaranteed
     bounded under arbitrary return shocks, `0.0` causality, `0.0` online==batch, auto-reset
     on `reset_memory()` and `reset_episodic_buffers()`.
  4. `InfoGeomUtilityLoss`:
     Directly optimizes a smooth, scale-invariant, FM-8 friction-aware (`US` 5 bps vs `CN`
     15 bps incl. 10 bps sell stamp tax + Almgren-Chriss sqrt impact) differentiable lower
     bound on cost-adjusted out-of-sample Information Ratio minus smooth Rockafellar-Uryasev
     tail `CVaR_alpha` minus FM-8 noise-deadzone allocation & concentration entropy, strictly
     enforcing `gross_floor >= 0.65`.
  5. `RiemannianGaugeFamilyWrapper` & `wrap_family_with_riemannian_gauge`:
     Non-invasive drop-in wrapper across ALL 5 official MARS-TITAN families
     (`F1_gauge`, `F2_gauge`, `F3_gauge`, `F4_gauge`, `F5_apex_gauge`) with full lifecycle
     delegation (`reset_memory`, `step_matured`, `detach_state`, `reset_grpo_loto_prior`,
     `base_config`), near-zero residual gate init for clean step-0 manifold entry with 100%
     live step-0 gradients, and 100% bit-for-bit untouched base models when `enabled=False`.
"""

from __future__ import annotations

import contextlib
import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .negative_aware_learning_sota import estimate_asset_friction_hurdle
from .rl_frontier_sota import VALID_MARKETS

__all__ = [
    "GAUGE_FAMILY_ALIASES",
    "GAUGE_FAMILY_VARIANTS",
    "HARD_GROSS_FLOOR_MIN",
    "CausalFisherMetricTransport",
    "CausalNaturalTangentAdaptation",
    "CausalRiemannianGaugeOperator",
    "InfoGeomUtilityLoss",
    "InvariantSpuriousGaugeProjector",
    "RiemannianGaugeConfig",
    "RiemannianGaugeFamilyWrapper",
    "cholesky_qr_ortho_zero_sync",
    "denman_beavers_spd_sqrt_invsqrt",
    "resolve_gauge_family_name",
    "woodbury_inv_sqrt_apply",
    "wrap_family_with_riemannian_gauge",
]

HARD_GROSS_FLOOR_MIN: float = 0.65

GAUGE_FAMILY_VARIANTS: tuple[str, ...] = (
    "F1_gauge",
    "F2_gauge",
    "F3_gauge",
    "F4_gauge",
    "F5_apex_gauge",
)

GAUGE_FAMILY_ALIASES: dict[str, str] = {
    "F1": "F1_gauge",
    "f1": "F1_gauge",
    "F1_super_champ": "F1_gauge",
    "F1_interloop": "F1_gauge",
    "F1_gauge": "F1_gauge",
    "titans_original": "F1_gauge",
    "F2": "F2_gauge",
    "f2": "F2_gauge",
    "F2_super_champ": "F2_gauge",
    "F2_holonic_multiscale": "F2_gauge",
    "F2_interloop": "F2_gauge",
    "F2_gauge": "F2_gauge",
    "holographic_brain": "F2_gauge",
    "F3": "F3_gauge",
    "f3": "F3_gauge",
    "F3_super_champ": "F3_gauge",
    "F3_interloop": "F3_gauge",
    "F3_gauge": "F3_gauge",
    "mmarrs_titan": "F3_gauge",
    "F4": "F4_gauge",
    "f4": "F4_gauge",
    "F4_super_champ": "F4_gauge",
    "F4_arsenal32": "F4_gauge",
    "F4_interloop": "F4_gauge",
    "F4_gauge": "F4_gauge",
    "titans_cognitive_core": "F4_gauge",
    "F5": "F5_apex_gauge",
    "f5": "F5_apex_gauge",
    "F5_super_champ": "F5_apex_gauge",
    "F5_apex_agentic": "F5_apex_gauge",
    "F5_apex_holonic": "F5_apex_gauge",
    "F5_apex_arsenal32": "F5_apex_gauge",
    "F5_apex_noise_disentangled": "F5_apex_gauge",
    "F5_apex_ultimate_sota": "F5_apex_gauge",
    "F5_apex_interloop": "F5_apex_gauge",
    "F5_gauge": "F5_apex_gauge",
    "F5_apex_gauge": "F5_apex_gauge",
}


# =============================================================================
# Strict-FP32 / Zero-Sync / Zero-cuSOLVER / Zero-`torch.tensor()` Primitives
# =============================================================================


def _master_dtype(x: Tensor) -> torch.dtype:
    """Promote BF16/FP16 to IEEE FP32 while preserving FP64 for numerical references."""
    return torch.float64 if x.dtype == torch.float64 else torch.float32


@contextlib.contextmanager
def _no_autocast(device: torch.device):
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def _sanitize(x: Tensor, fill: float = 0.0, clip: float | None = None) -> Tensor:
    """Branchless IEEE-754 finite pre-mask preventing NaN/Inf forward & backward leaks."""
    f = float(fill)
    out = torch.nan_to_num(x, nan=f, posinf=f, neginf=f)
    if clip is not None:
        c = float(clip)
        out = out.clamp(-c, c)
    return out


def _safe_abs_max(x: Tensor, floor: float = 1.0) -> Tensor:
    """Zero-element-safe scalar `max(|x|)` clamped below by `floor` (0 syncs, Dynamo-safe)."""
    if int(x.numel()) == 0:
        return torch.full((), float(floor), device=x.device, dtype=x.dtype)
    return x.abs().amax().clamp_min(float(floor))


def _inv_sigmoid(p: float) -> float:
    pc = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(pc / (1.0 - pc))


def _inv_softplus(val: float) -> float:
    v = max(float(val), 1e-4)
    if v > 20.0:
        return v
    return math.log(math.expm1(v))


def _inv_tanh(val: float) -> float:
    vc = min(max(float(val), -0.999), 0.999)
    return 0.5 * math.log((1.0 + vc) / (1.0 - vc))


def resolve_gauge_family_name(family_name: str) -> str:
    """Resolve any official F1..F5 family/variant alias into canonical `F*_gauge` tag."""
    key = str(family_name).strip()
    if key in GAUGE_FAMILY_ALIASES:
        return GAUGE_FAMILY_ALIASES[key]
    low = key.lower()
    if low.startswith("f1") or "titans_original" in low:
        return "F1_gauge"
    if low.startswith("f2") or "holographic" in low or "holonic" in low:
        return "F2_gauge"
    if low.startswith("f3") or "mmarrs" in low:
        return "F3_gauge"
    if low.startswith("f4") or "cognitive" in low or "arsenal" in low:
        return "F4_gauge"
    if low.startswith("f5") or "apex" in low:
        return "F5_apex_gauge"
    raise ValueError(
        f"Unsupported family_name={family_name!r}; expected one of {GAUGE_FAMILY_VARIANTS} "
        "or an official F1..F5 family/variant identifier."
    )


def _zero_sync_quantile_1d(
    values: Tensor,
    q: float,
    mask: Tensor | None = None,
) -> Tensor:
    """Exact finite-sample quantile via `sort + gather` (`0` host syncs, Dynamo-safe)."""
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


def cholesky_qr_ortho_zero_sync(
    z: Tensor,
    *,
    rel_jitter: float = 1e-5,
    abs_jitter: float = 1e-7,
    eps: float = 1e-8,
    n_reortho: int = 2,
) -> Tensor:
    """Zero-sync, zero-`cuSOLVER` orthonormalizer for `[D, r]` via iterated Cholesky-QR.

    Uses strictly `cholesky_ex(..., check_errors=False)` + `solve_ex(..., check_errors=False)`
    (ZERO `aten._linalg_check_errors.default` syncs!). Two Cholesky-QR passes achieve near
    machine-precision orthogonality (`||Q^T Q - I|| < 1e-6` in FP32) even for condition numbers
    up to `1e6`, while smoothly zeroing exact-nullspace columns without division by zero.
    """
    dev, dt = z.device, z.dtype
    r = int(z.shape[-1])
    eye_r = torch.eye(r, device=dev, dtype=dt)
    q = _sanitize(z, 0.0)
    for _ in range(max(1, int(n_reortho))):
        # Scale-invariant pre-normalization prevents FP32 overflow on inputs up to 1e38!
        q_scale = _safe_abs_max(q, 1.0)
        q_s = q / q_scale
        gram = q_s.transpose(-2, -1) @ q_s  # [r, r]
        tr_scale = torch.diagonal(gram, dim1=-2, dim2=-1).sum().clamp_min(0.0) / float(max(r, 1))
        jit = float(rel_jitter) * tr_scale + float(abs_jitter)
        gram_reg = 0.5 * (gram + gram.transpose(-2, -1)) + jit * eye_r
        chol_l, _ = torch.linalg.cholesky_ex(gram_reg, upper=False, check_errors=False)
        l_ok = torch.isfinite(chol_l).all()
        chol_safe = torch.where(l_ok, chol_l, eye_r)
        q_t, _ = torch.linalg.solve_ex(chol_safe, q_s.transpose(-2, -1), check_errors=False)
        q = _sanitize(q_t.transpose(-2, -1), 0.0)
        col_sq = (q * q).sum(dim=-2, keepdim=True)
        col_norm = torch.sqrt(col_sq + float(eps))
        col_active = col_sq / (col_sq + float(eps))
        q = (q / col_norm) * col_active
    return q


def denman_beavers_spd_sqrt_invsqrt(
    mat_spd: Tensor,
    *,
    n_iters: int = 10,
    eps: float = 1e-7,
) -> tuple[Tensor, Tensor]:
    """Zero-sync, zero-`cuSOLVER` matrix square-root `(A^{1/2}, A^{-1/2})` for tiny `r x r` SPD.

    Normalizes `A_0 = A / (tr(A)/r)` so eigenvalues cluster around `1.0`, then runs `n_iters`
    steps of coupled Denman-Beavers iteration using strictly `solve_ex(..., check_errors=False)`:
        `Y_{k+1} = 0.5 * (Y_k + Z_k^{-1})`,  `Z_{k+1} = 0.5 * (Z_k + Y_k^{-1})`.
    Because `Y_k` and `Z_k` remain strictly SPD and commute with `A_0` at every step, this
    reduces scalar-wise to quadratically convergent Heron/Babylonian Newton's method for
    `sqrt(lambda)`, reaching FP32 machine accuracy (`< 1e-6`) in 10 steps for condition numbers
    up to `1e6` with ZERO `eigh`/`svd` backward degeneracy singularities and ZERO syncs!
    """
    dev, dt = mat_spd.device, mat_spd.dtype
    r = int(mat_spd.shape[-1])
    eye_r = torch.eye(r, device=dev, dtype=dt)
    eps_eff = min(float(eps), 1e-12) if dt == torch.float64 else float(eps)
    a_sym = 0.5 * (mat_spd + mat_spd.transpose(-2, -1))
    a_sym = _sanitize(a_sym, 0.0) + eps_eff * eye_r

    # Trace-mean normalization for scale invariance across [1e-6, 1e6]
    scale = (torch.diagonal(a_sym, dim1=-2, dim2=-1).sum() / float(max(r, 1))).clamp_min(eps_eff)
    sqrt_scale = torch.sqrt(scale)
    inv_sqrt_scale = torch.rsqrt(scale)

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

    a_sqrt = y * sqrt_scale
    a_inv_sqrt = z * inv_sqrt_scale
    return a_sqrt, a_inv_sqrt


def woodbury_inv_sqrt_apply(
    x: Tensor,
    factor_b: Tensor,
    iso_lambda: Tensor,
    *,
    n_db_iters: int = 10,
    eps: float = 1e-6,
) -> Tensor:
    """Exact rank-free `O(N * D * r)` application of `(lambda_0 * I_D + B B^T)^{-1/2}` to `X`.

    Theorem 1 (Exact Rank-Free Woodbury Inverse-Square-Root Identity):
        For ANY `B in R^{D x r}` (even rank-deficient or `B = 0`!) and any `lambda_0 > 0`,
        let `B_tilde = lambda_0^{-1/2} B` and `A_tilde = I_r + B_tilde^T B_tilde in SPD(r)`.
        Then:
            `(lambda_0 I_D + B B^T)^{-1/2} = lambda_0^{-1/2} *
                (I_D - B_tilde (A_tilde^{1/2} + A_tilde)^{-1} B_tilde^T)`.

    Key properties:
      - `lambda_min(A_tilde) >= 1.0` and `lambda_min(A_tilde^{1/2} + A_tilde) >= 2.0` ALWAYS.
      - Zero division by zero, zero rank-deficiency singularity, exact identity when `B = 0`.
      - Strictly `O(N * D * r + D * r^2 + r^3)` compute, ZERO `N x N` or `D x D` matrices!
    """
    dev, dt = x.device, x.dtype
    r = int(factor_b.shape[-1])
    eye_r = torch.eye(r, device=dev, dtype=dt)
    eps_eff = min(float(eps), 1e-12) if dt == torch.float64 else float(eps)
    lam_safe = iso_lambda.to(device=dev, dtype=dt).clamp_min(eps_eff)
    inv_sqrt_lam = torch.rsqrt(lam_safe)

    b_tilde = _sanitize(factor_b.to(device=dev, dtype=dt), 0.0) * inv_sqrt_lam  # [D, r]
    a_tilde = eye_r + b_tilde.transpose(0, 1) @ b_tilde  # [r, r], lambda_min >= 1.0
    a_sqrt, _ = denman_beavers_spd_sqrt_invsqrt(a_tilde, n_iters=n_db_iters, eps=eps_eff)
    k_wood = 0.5 * ((a_sqrt + a_tilde) + (a_sqrt + a_tilde).transpose(0, 1))  # lambda_min >= 2.0
    k_inv, _ = torch.linalg.solve_ex(k_wood, eye_r, check_errors=False)
    k_inv = torch.where(torch.isfinite(k_inv).all(), k_inv, 0.5 * eye_r)

    # Apply to X [N, D] strictly in O(N * D * r):
    #   X_out = lambda_0^{-1/2} * (X - ((X @ B_tilde) @ K_inv) @ B_tilde^T)
    xb = x @ b_tilde  # [N, r]
    corr = (xb @ k_inv) @ b_tilde.transpose(0, 1)  # [N, D]
    return inv_sqrt_lam * (x - corr)


class _RMSNormFP32(nn.Module):
    """Strict-FP32 RMSNorm safe for N=0/1 and NaN/Inf inputs."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        dt = _master_dtype(x)
        if x.is_cuda and x.numel() > 0:
            from .blackwell_fp32_kernels_v2 import fused_rmsnorm_fp32

            return fused_rmsnorm_fp32(
                x.to(dt),
                self.weight.to(device=x.device, dtype=dt),
                eps=self.eps,
                use_triton=True,
            )
        xf = _sanitize(x.to(dt))
        if int(xf.shape[0]) == 0:
            return xf * self.weight.to(dt)
        # Overflow-proof per-row scaling prevents xf^2 -> inf on adversarial 1e20..1e38 inputs!
        row_scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        xs = xf / row_scale
        eps_scaled = self.eps / (row_scale.clamp_max(1e6) * row_scale.clamp_max(1e6))
        rms = torch.rsqrt((xs * xs).mean(dim=-1, keepdim=True) + eps_scaled)
        return xs * rms * self.weight.to(dt)


# =============================================================================
# Unified Configuration (FM-8 Market Isolation + Hard Gross Floor >= 0.65)
# =============================================================================


@dataclass(frozen=True)
class RiemannianGaugeConfig:
    """Configuration for Wave-8D Causal Gauge-Equivariant Fisher-Metric Financial Operator."""

    hidden_dim: int = 128
    metric_rank: int = 12
    inv_subspace_dim: int | None = None
    n_horizons: int = 6
    n_quantiles: int = 9
    market: Literal["US", "CN"] = "US"
    aum_usd: float = 1e7

    # Pillar 1: CausalFisherMetricTransport (strictly < t EMA traces)
    cov_ema_decay: float = 0.80
    cov_subspace_iters: int = 4
    denman_beavers_iters: int = 10
    shrinkage_init: float = 0.08
    prior_weight_init: float = 0.05
    metric_var_floor: float = 1e-3
    transport_clip: float = 12.0

    # Pillar 2: InvariantSpuriousGaugeProjector (fast vs slow causal environments)
    env_fast_decay: float = 0.65
    env_slow_decay: float = 0.95
    inv_weight_init: float = 1.0
    spur_weight_init: float = 0.15
    w_ortho: float = 0.10
    w_irm: float = 0.10

    # Pillar 3: CausalNaturalTangentAdaptation (KL trust-region natural gradient)
    adapt_lr: float = 0.12
    fisher_ema_decay: float = 0.85
    fisher_damping: float = 0.25
    kl_step_max: float = 0.15
    delta_max: float = 0.50
    adapt_decay: float = 0.03
    adapt_prior_pull: float = 0.05
    adapt_huber_clip: float = 0.25

    # Pillar 4: InfoGeomUtilityLoss (FM-8 Net-IR - CVaR - Noise-Entropy, gross >= 0.65)
    gross_floor: float = 0.65
    cvar_alpha: float = 0.95
    cvar_smooth_beta: float = 0.05
    w_utility: float = 0.15
    w_cvar: float = 0.25
    w_noise_entropy: float = 0.20
    w_concentration: float = 0.15
    min_entropy_frac: float = 0.35
    weight_temp: float = 1.0
    turnover_proxy_scale: float = 0.50

    # Pillar 5: Drop-in wrapper residual bridge
    residual_gate_init: float = 0.02
    enabled: bool = True
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if (
            not isinstance(self.hidden_dim, int)
            or isinstance(self.hidden_dim, bool)
            or self.hidden_dim < 4
        ):
            raise ValueError(f"hidden_dim must be int >= 4, got {self.hidden_dim!r}")
        if (
            not isinstance(self.metric_rank, int)
            or isinstance(self.metric_rank, bool)
            or self.metric_rank < 1
        ):
            raise ValueError(f"metric_rank must be int >= 1, got {self.metric_rank!r}")
        if self.inv_subspace_dim is not None and (
            not isinstance(self.inv_subspace_dim, int)
            or isinstance(self.inv_subspace_dim, bool)
            or not (1 <= self.inv_subspace_dim < self.hidden_dim)
        ):
            raise ValueError(
                f"inv_subspace_dim must be in [1, hidden_dim - 1], got {self.inv_subspace_dim!r}"
            )
        if (
            not isinstance(self.n_horizons, int)
            or isinstance(self.n_horizons, bool)
            or self.n_horizons < 1
        ):
            raise ValueError(f"n_horizons must be int >= 1, got {self.n_horizons!r}")
        if (
            not isinstance(self.n_quantiles, int)
            or isinstance(self.n_quantiles, bool)
            or self.n_quantiles < 1
        ):
            raise ValueError(f"n_quantiles must be int >= 1, got {self.n_quantiles!r}")
        for iname in ("cov_subspace_iters", "denman_beavers_iters"):
            ival = getattr(self, iname)
            if not isinstance(ival, int) or isinstance(ival, bool) or ival < 1:
                raise ValueError(f"{iname} must be int >= 1, got {ival!r}")
        if self.market not in VALID_MARKETS:
            raise ValueError(
                f"FM-8 invalid market {self.market!r}; must be strictly in {VALID_MARKETS}"
            )
        for fname in (
            "aum_usd",
            "cov_ema_decay",
            "shrinkage_init",
            "prior_weight_init",
            "metric_var_floor",
            "transport_clip",
            "env_fast_decay",
            "env_slow_decay",
            "inv_weight_init",
            "spur_weight_init",
            "w_ortho",
            "w_irm",
            "adapt_lr",
            "fisher_ema_decay",
            "fisher_damping",
            "kl_step_max",
            "delta_max",
            "adapt_decay",
            "adapt_prior_pull",
            "adapt_huber_clip",
            "gross_floor",
            "cvar_alpha",
            "cvar_smooth_beta",
            "w_utility",
            "w_cvar",
            "w_noise_entropy",
            "w_concentration",
            "min_entropy_frac",
            "weight_temp",
            "turnover_proxy_scale",
            "residual_gate_init",
            "eps",
        ):
            val = getattr(self, fname)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise ValueError(f"Config field {fname} must be a finite number, got {val!r}")
        if not (HARD_GROSS_FLOOR_MIN <= self.gross_floor <= 1.0):
            raise ValueError(
                f"Anti-cash-hiding lock violated: gross_floor={self.gross_floor} must satisfy "
                f"{HARD_GROSS_FLOOR_MIN} <= gross_floor <= 1.0."
            )
        if not (0.0 < self.cov_ema_decay < 1.0):
            raise ValueError(f"cov_ema_decay must be in (0, 1), got {self.cov_ema_decay!r}")
        if not (0.0 < self.env_fast_decay < self.env_slow_decay < 1.0):
            raise ValueError(
                "Must satisfy 0 < env_fast_decay < env_slow_decay < 1, got "
                f"fast={self.env_fast_decay!r}, slow={self.env_slow_decay!r}"
            )
        if not (self.kl_step_max > 0.0 and self.delta_max > 0.0):
            raise ValueError(
                f"Trust-region bounds kl_step_max={self.kl_step_max} and "
                f"delta_max={self.delta_max} must be strictly > 0."
            )
        if not (self.aum_usd > 0.0 and self.fisher_damping > 0.0 and self.eps > 0.0):
            raise ValueError("aum_usd, fisher_damping, and eps must be strictly > 0.")
        if not (0.5 <= self.cvar_alpha < 0.999):
            raise ValueError(f"cvar_alpha must be in [0.5, 0.999), got {self.cvar_alpha!r}")
        if not (0.0 <= abs(self.residual_gate_init) < 0.99):
            raise ValueError(
                f"residual_gate_init must have |val| < 0.99, got {self.residual_gate_init!r}"
            )


# =============================================================================
# Pillar 1: CausalFisherMetricTransport (Dynamic Woodbury Parallel Transport)
# =============================================================================


class CausalFisherMetricTransport(nn.Module):
    """Dynamic Riemannian parallel transport into a gauge-invariant canonical tangent frame.

    Tracks strictly causal `< t` cross-sectional latent covariance in `O(N * D * r)`:
        `Sigma_{<t} = v_{<t} (I_D - Q_{<t} Q_{<t}^T) + Q_{<t} S_{<t} Q_{<t}^T`
    where `Q_{<t} in R^{D x r}` has orthonormal active columns (`Q^T Q = diag(c_1..c_r)`)
    updated strictly AFTER forward pass via implicit `O(N * D * r)` Cholesky-QR subspace
    iteration (ZERO `D x D` covariance matrix, ZERO `N x N` matrix, ZERO `cuSOLVER` syncs!).

    Parallel transport from the local Fisher-metric frame `(T_{mu_t} M, G_t = Sigma_{<t}^{-1})`
    to the canonical Euclidean tangent frame `(R^D, I_D)` is executed by the exact isometry:
        `h_tilde_{i,t} = Sigma_{prior}^{-1/2} Sigma_{<t}^{-1/2} (h_{i,t} - mu_{<t})`
    where:
      - `Sigma_{<t}^{-1/2}` is exact closed-form on the orthogonal decomposition `(Q, S, v)`
        using scaled Denman-Beavers `r x r` inverse square roots (handles BOTH high-variance
        macro spikes AND low-variance squeezed alpha axes without boundary double-counting!), and
      - `Sigma_{prior}^{-1/2} = (lambda_p I_D + B_p B_p^T)^{-1/2}` uses Theorem 1's exact
        rank-free Woodbury inverse-square-root operator (giving 100% live step-0 gradients even
        at cold start `t = 0` when `< t` traces are empty!).

    All causal state buffers end in `_traces` and initialize to exact `0.0`, ensuring automatic
    reset under both `reset_memory()` and `reset_episodic_buffers(model)`.
    """

    def __init__(self, config: RiemannianGaugeConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.rank = max(1, min(int(config.metric_rank), self.hidden_dim))
        self.eps = float(config.eps)

        # Deterministic full-spanning orthonormal DCT-II probe basis [D, r] (0 torch.tensor!)
        j = torch.arange(self.hidden_dim, dtype=torch.float32).unsqueeze(1) + 0.5
        k = torch.arange(self.rank, dtype=torch.float32).unsqueeze(0) + 0.5
        probe = math.sqrt(2.0 / float(self.hidden_dim)) * torch.cos(
            (math.pi / float(self.hidden_dim)) * (j * k)
        )
        probe = cholesky_qr_ortho_zero_sync(probe, n_reortho=3)
        self.register_buffer("dct_probe_basis", probe, persistent=True)

        # Strictly causal `< t` running buffers (ALL end in `_traces`, exact 0.0 = fresh reset!)
        self.register_buffer(
            "mean_traces", torch.zeros((self.hidden_dim,), dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "q_basis_traces",
            torch.zeros((self.hidden_dim, self.rank), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "s_cov_traces",
            torch.zeros((self.rank, self.rank), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "iso_var_traces", torch.zeros((), dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "total_var_traces", torch.zeros((), dtype=torch.float32), persistent=True
        )
        self.register_buffer("step_traces", torch.zeros((), dtype=torch.float32), persistent=True)

        # Learnable Riemannian prior metric Sigma_prior = lambda_p * I + B_p B_p^T (live at t=0!)
        self.prior_factor = nn.Parameter(
            probe[:, : self.rank].clone() * (0.05 / math.sqrt(float(self.rank)))
        )
        self.raw_prior_iso = nn.Parameter(torch.full((), _inv_softplus(1.0), dtype=torch.float32))
        self.raw_shrinkage = nn.Parameter(
            torch.full((), _inv_sigmoid(config.shrinkage_init / 0.50), dtype=torch.float32)
        )
        self.raw_gauge_scale = nn.Parameter(torch.ones((self.hidden_dim,), dtype=torch.float32))
        self.raw_gauge_bias = nn.Parameter(torch.zeros((self.hidden_dim,), dtype=torch.float32))

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset all causal `< t` Fisher-metric covariance traces to exact fresh state."""
        self.mean_traces.zero_()
        self.q_basis_traces.zero_()
        self.s_cov_traces.zero_()
        self.iso_var_traces.zero_()
        self.total_var_traces.zero_()
        self.step_traces.zero_()

    @staticmethod
    def _cap_trace_vec(x: Tensor, max_rms: float = 32.0, eps: float = 1e-6) -> Tensor:
        """Zero-sync RMS norm cap for covariance traces (identity when RMS <= max_rms)."""
        x_c = _sanitize(x, 0.0)
        s_max = x_c.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        x_u = x_c / s_max
        eps_u = ((eps / s_max) / s_max).clamp_min(1e-30)
        rms = torch.sqrt(x_u.square().mean(dim=-1, keepdim=True) + eps_u) * s_max
        scale = (float(max_rms) / rms.clamp_min(eps)).clamp_max(1.0)
        return x_c * scale

    @staticmethod
    def _cap_psd_cov_matrix(
        s_mat: Tensor,
        max_var_per_dim: float = 1024.0,
        *,
        target_dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Overflow-proof PSD-projecting & trace-capped `s_cov_traces [r, r]` (0 cuSOLVER/syncs).

        1. Factors out `s_max` BEFORE symmetrization (`S + S.T`) so `2e38 * I` never overflows.
        2. Computes exact Euclidean PSD cone projection `S_+ = 0.5 * (S + |S|)` via 96-iter
           direct FP64 polar sign iteration `X_{k+1} = 0.5 * X_k (3I - X_k^2)` across the entire
           53-bit FP64 mantissa dynamic range (0 cuSOLVER, 0 LAPACK, 0 host syncs!).
        3. Caps trace and Frobenius norm cleanly at `max_var_per_dim * r` and applies a tiny
           FP32-ULP shift on projected indefinite matrices when `target_dtype == torch.float32`.
        """
        out_dt = s_mat.dtype if target_dtype is None else target_dtype
        if s_mat.device.type == "cuda" and s_mat.ndim == 2 and int(s_mat.shape[-1]) <= 32:
            from mars_titan.v15.kernels.triton_v15_blackwell_hotpath import fused_cap_psd_cov_fp64

            fused_res = fused_cap_psd_cov_fp64(
                s_mat, max_var_per_dim=max_var_per_dim, target_dtype=out_dt
            )
            if fused_res is not None:
                return fused_res
        s_c = _sanitize(s_mat, 0.0).to(dtype=torch.float64)
        s_max = s_c.abs().amax().clamp_min(1.0)
        s_u = s_c / s_max
        s_sym_u = 0.5 * (s_u + s_u.transpose(0, 1))
        r_dim = max(1, int(s_sym_u.shape[-1]))
        eye_r = torch.eye(r_dim, device=s_sym_u.device, dtype=torch.float64)
        frob_raw = torch.linalg.matrix_norm(s_sym_u, ord="fro")
        has_norm = torch.isfinite(frob_raw) & (frob_raw > 1e-12)
        frob_safe = torch.where(has_norm, frob_raw, torch.ones_like(frob_raw))
        s_unit = s_sym_u / frob_safe
        # FP64 96-iter direct polar sign iteration (`1.5^96 ≈ 8e16 > 2^53`): exact across the
        # entire 53-bit FP64 mantissa dynamic range (`diag(1, -2**-42)` AND `diag(-2**42, 1)`!)
        # without squaring condition number, cuSOLVER, or host syncs.
        x_pol = s_unit.clone()
        for _ in range(96):
            x_pol = 0.5 * (x_pol @ (3.0 * eye_r - x_pol @ x_pol))
        x_pol = 0.5 * (x_pol + x_pol.transpose(0, 1))
        abs_s_unit = 0.5 * (s_unit @ x_pol + x_pol @ s_unit)
        abs_s_unit = 0.5 * (abs_s_unit + abs_s_unit.transpose(0, 1))
        s_psd_unit = 0.5 * (s_unit + abs_s_unit)
        s_psd_unit = 0.5 * (s_psd_unit + s_psd_unit.transpose(0, 1))
        tr_unit = torch.diagonal(s_psd_unit, dim1=-2, dim2=-1).sum()
        tr_gate = 16.0 * float(r_dim) * float(torch.finfo(torch.float64).eps)
        has_pos_eig = has_norm & torch.isfinite(tr_unit) & (tr_unit > tr_gate)
        s_psd_u = torch.where(has_pos_eig, s_psd_unit * frob_safe, torch.zeros_like(s_sym_u))
        s_psd_u = 0.5 * (s_psd_u + s_psd_u.transpose(0, 1))
        tr_cap = float(max_var_per_dim) * float(r_dim)
        tr_u = torch.diagonal(s_psd_u, dim1=-2, dim2=-1).abs().sum().clamp_min(1e-18)
        frob_u = torch.linalg.matrix_norm(s_psd_u, ord="fro").clamp_min(1e-18)
        eff_scale = torch.minimum(s_max, torch.minimum(tr_cap / tr_u, tr_cap / frob_u))
        s_out_f64 = s_psd_u * eff_scale
        if out_dt == torch.float32:
            frob_out = torch.linalg.matrix_norm(s_out_f64, ord="fro")
            neg_mass = torch.diagonal(abs_s_unit - s_unit, dim1=-2, dim2=-1).sum()
            was_indefinite = torch.isfinite(neg_mass) & (neg_mass > tr_gate)
            ulp_shift = torch.where(
                has_pos_eig & was_indefinite & (frob_out > 0.0),
                (2.0 * float(torch.finfo(torch.float32).eps)) * frob_out,
                torch.zeros_like(frob_out),
            )
            s_out_f64 = s_out_f64 + ulp_shift * eye_r
        return s_out_f64.to(dtype=out_dt)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        # Persist-heal legacy poisoned covariance trace buffers on load (zero new keys!).
        with torch.no_grad():
            v_floor = float(self.config.metric_var_floor)
            self.mean_traces.copy_(self._cap_trace_vec(self.mean_traces, max_rms=32.0))
            self.q_basis_traces.copy_(_sanitize(self.q_basis_traces, 0.0, clip=1e4))
            self.s_cov_traces.copy_(
                self._cap_psd_cov_matrix(self.s_cov_traces, max_var_per_dim=1024.0)
            )
            self.iso_var_traces.copy_(
                _sanitize(self.iso_var_traces, v_floor).clamp(v_floor, 1024.0)
            )
            self.total_var_traces.copy_(_sanitize(self.total_var_traces, 0.0).clamp(0.0, 1024.0))
            self.step_traces.copy_(_sanitize(self.step_traces, 0.0).clamp_min(0.0))

    @torch.no_grad()
    def _update_causal_covariance_traces(
        self,
        h_det: Tensor,
        wf: Tensor,
        n_valid: Tensor,
    ) -> None:
        """Update strictly causal `<= t` low-rank covariance in `O(N * D * r)` (0 syncs).

        Executed strictly AFTER session `t` has been transported with `< t` traces so session
        `t` NEVER sees its own covariance statistics (exact `0.0` temporal causality).
        """
        dev = self.mean_traces.device
        dt = self.mean_traces.dtype  # FP32 master buffer precision
        h_f = self._cap_trace_vec(h_det.detach().to(device=dev, dtype=dt), max_rms=32.0)
        w_f = _sanitize(wf.detach().to(device=dev, dtype=dt)).clamp(0.0, 1.0)
        nv = n_valid.detach().to(device=dev, dtype=dt)
        has_xsec = nv >= 2.0
        n_safe = nv.clamp_min(1.0)
        denom_cov = (nv - 1.0).clamp_min(1.0)

        # Current session mean and scaled centered matrix X_hat = (H - mu_cur) / sqrt(N - 1)
        mu_cur = (h_f * w_f).sum(dim=0) / n_safe  # [D]
        x_centered = (h_f - mu_cur.unsqueeze(0)) * w_f  # [N, D]
        x_hat = x_centered * torch.rsqrt(denom_cov)  # [N, D], exact cov = X_hat^T X_hat

        # Bias-corrected causal EMA weight: alpha_t = max(1 - rho, 1 / (step + 1))
        # At step == 0: alpha_0 = 1.0, rho_0 = 0.0 -> exact unbiased first-session covariance!
        step_prev = _sanitize(self.step_traces, 0.0).clamp_min(0.0)
        alpha_min = 1.0 - float(self.config.cov_ema_decay)
        alpha_t = torch.maximum(
            torch.full_like(step_prev, alpha_min),
            1.0 / (step_prev + 1.0),
        )
        rho_t = 1.0 - alpha_t

        mu_old_c = self._cap_trace_vec(self.mean_traces, max_rms=32.0)
        mu_next = self._cap_trace_vec(
            torch.where(has_xsec, rho_t * mu_old_c + alpha_t * mu_cur, mu_old_c),
            max_rms=32.0,
        )

        # Implicit operator Sigma_new(U) = rho_t * Sigma_old(U) + alpha_t * X_hat^T (X_hat U)
        # where Sigma_old = v_old * (I - Q_old Q_old^T) + Q_old S_old Q_old^T (O(N*D*r)!)
        q_old = _sanitize(self.q_basis_traces, 0.0, clip=1e4)  # [D, r]
        s_old = self._cap_psd_cov_matrix(self.s_cov_traces, max_var_per_dim=1024.0)  # [r, r]
        v_floor = float(self.config.metric_var_floor)
        v_old = _sanitize(self.iso_var_traces, v_floor).clamp(v_floor, 1024.0)  # ()
        t_old = _sanitize(self.total_var_traces, 0.0).clamp(0.0, 1024.0)  # ()
        eye_r = torch.eye(self.rank, device=dev, dtype=dt)
        probe = self.dct_probe_basis.to(device=dev, dtype=dt)

        def _apply_sigma_new(u: Tensor) -> Tensor:
            # Sigma_old @ U = v_old * U + Q_old @ ((S_old - v_old * I_r) @ (Q_old^T @ U))
            qt_u = q_old.transpose(0, 1) @ u  # [r, r]
            s_diff = s_old - v_old * eye_r
            old_part = v_old * u + q_old @ (s_diff @ qt_u)
            # Sample session cov @ U = X_hat^T @ (X_hat @ U) in O(N * D * r)
            cur_part = x_hat.transpose(0, 1) @ (x_hat @ u)
            return rho_t * old_part + alpha_t * cur_part

        # Seed Q_0 combining previous basis + full-spanning DCT probe so sudden 90-degree
        # regime rotations into previously quiet axes are captured immediately!
        q_old_norm = torch.sqrt((q_old * q_old).mean() + 1e-12)
        q_seed = q_old + (0.35 * q_old_norm + 0.15) * probe
        q_cur = cholesky_qr_ortho_zero_sync(q_seed, n_reortho=2)
        for _ in range(max(1, int(self.config.cov_subspace_iters))):
            z_it = _apply_sigma_new(q_cur)
            q_cur = cholesky_qr_ortho_zero_sync(z_it, n_reortho=2)

        # Projected r x r covariance S_new = Q_new^T Sigma_new Q_new (symmetric PSD!)
        sq_mat = q_cur.transpose(0, 1) @ _apply_sigma_new(q_cur)
        s_new = self._cap_psd_cov_matrix(sq_mat, max_var_per_dim=1024.0)

        # Exact trace conservation for isotropic complement variance v_new:
        #   tr(Sigma_old) = total_var_traces * D
        #   tr(C_cur) = ||X_hat||_F^2
        tr_cur = (x_hat * x_hat).sum()
        tr_old = t_old * float(self.hidden_dim)
        tr_new = (rho_t * tr_old + alpha_t * tr_cur).clamp(0.0, 1024.0 * float(self.hidden_dim))
        total_var_new = (tr_new / float(self.hidden_dim)).clamp(0.0, 1024.0)

        tr_captured = torch.diagonal(s_new, dim1=-2, dim2=-1).sum().clamp_min(0.0)
        active_rank = (q_cur * q_cur).sum().clamp(0.0, float(self.rank))
        rem_dims = (float(self.hidden_dim) - active_rank).clamp_min(1.0)
        # When rank == D, fallback isotropic variance to smallest projected scale / total_var
        v_rem = (tr_new - tr_captured).clamp_min(0.0) / rem_dims
        v_new = torch.where(
            active_rank < float(self.hidden_dim) - 0.5,
            v_rem,
            total_var_new,
        ).clamp(v_floor, 1024.0)

        self.mean_traces.copy_(mu_next)
        self.q_basis_traces.copy_(torch.where(has_xsec, q_cur, q_old))
        self.s_cov_traces.copy_(torch.where(has_xsec, s_new, s_old))
        self.iso_var_traces.copy_(torch.where(has_xsec, v_new, v_old))
        self.total_var_traces.copy_(torch.where(has_xsec, total_var_new, t_old))
        self.step_traces.copy_(torch.where(has_xsec, step_prev + 1.0, step_prev))

    def forward(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None = None,
        update_traces: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Parallel-transport `h [N, D]` via `< t` Fisher metric `G_t = Sigma_{<t}^{-1}`."""
        orig_dt = h.dtype
        dev = h.device
        dt = _master_dtype(h)
        n_assets = int(h.shape[0])

        with _no_autocast(dev):
            h_f = h.to(dtype=dt)
            fin_row = torch.isfinite(h_f).all(dim=-1)
            if valid_mask is not None:
                vm = valid_mask.to(device=dev).reshape(n_assets)
                if vm.dtype == torch.bool:
                    fin_row = fin_row & vm
                else:
                    fin_row = fin_row & torch.isfinite(vm) & (vm > 0.5)
            wf = fin_row.to(dtype=dt).unsqueeze(-1)  # [N, 1]
            # Bound extreme finite inputs to [-1e6, 1e6] so covariances (<= 1e12) never overflow
            # FP32 FLT_MAX (~3.4e38) while preserving 12 orders of magnitude of financial scale!
            h_clean = torch.where(
                fin_row.unsqueeze(-1), h_f.clamp(-1e6, 1e6), torch.zeros_like(h_f)
            )
            n_valid = wf.sum()

            # Snapshot & clone strictly `< t` causal covariance state BEFORE any in-place update
            # (prevents autograd version-bump errors when `update_traces=True` in training!)
            has_hist = self.step_traces.detach().to(device=dev, dtype=dt).clone() > 0.5
            mu_prev = self._cap_trace_vec(
                self.mean_traces.detach().to(device=dev, dtype=dt).clone(), max_rms=32.0
            )
            q_prev = self.q_basis_traces.detach().to(device=dev, dtype=dt).clone()  # [D, r]
            s_prev = self._cap_psd_cov_matrix(
                self.s_cov_traces.detach().to(device=dev, dtype=dt).clone(),
                max_var_per_dim=1024.0,
            )  # [r, r]
            v_prev = (
                self.iso_var_traces.detach()
                .to(device=dev, dtype=dt)
                .clone()
                .clamp(float(self.config.metric_var_floor), 1024.0)
            )
            tot_var_prev = (
                self.total_var_traces.detach()
                .to(device=dev, dtype=dt)
                .clone()
                .clamp(float(self.config.metric_var_floor), 1024.0)
            )

            # Center using strictly `< t` running mean (0 at cold start t=0 -> identity centering)
            mu_eff = torch.where(has_hist, mu_prev, torch.zeros_like(mu_prev)).unsqueeze(0)
            h_centered = (h_clean - mu_eff) * wf

            # Learnable OAS/Ledoit-Wolf shrinkage beta in (0.01, 0.50) toward spherical target
            beta_shrink = 0.01 + 0.49 * torch.sigmoid(self.raw_shrinkage.to(device=dev, dtype=dt))
            eye_r = torch.eye(self.rank, device=dev, dtype=dt)

            # Shrunk strictly `< t` covariance:
            #   Sigma_shrunk = v_shrunk * (I_D - Q Q^T) + Q S_shrunk Q^T
            v_shrunk = ((1.0 - beta_shrink) * v_prev + beta_shrink * tot_var_prev).clamp_min(
                float(self.config.metric_var_floor)
            )
            col_sq = (q_prev * q_prev).sum(dim=0).clamp(0.0, 1.0)  # [r], 1 for active, 0 for null
            s_raw_shrunk = (1.0 - beta_shrink) * s_prev + beta_shrink * tot_var_prev * eye_r
            # Fill inactive nullspace diagonals with v_shrunk so S_eff is ALWAYS strictly SPD!
            inactive_diag = torch.diag((1.0 - col_sq) * v_shrunk)
            s_eff = (
                0.5 * (s_raw_shrunk + s_raw_shrunk.transpose(0, 1))
                + inactive_diag
                + float(self.config.metric_var_floor) * eye_r
            )

            # Exact r x r inverse square root S_eff^{-1/2} via Denman-Beavers (ZERO cuSOLVER!)
            _, s_inv_sqrt = denman_beavers_spd_sqrt_invsqrt(
                s_eff,
                n_iters=int(self.config.denman_beavers_iters),
                eps=1e-7,
            )
            inv_sqrt_v = torch.rsqrt(v_shrunk)

            # Exact O(N * D * r) parallel transport by Sigma_{<t}^{-1/2}:
            #   h_whiten = v^{-1/2} h_c + (h_c Q) (S_eff^{-1/2} - v^{-1/2} I_r) Q^T
            hq = h_centered @ q_prev  # [N, r]
            delta_op = s_inv_sqrt - inv_sqrt_v * eye_r  # [r, r]
            h_causal_t = inv_sqrt_v * h_centered + (hq @ delta_op) @ q_prev.transpose(0, 1)

            # At cold start (step_traces == 0), smoothly bypass causal whitening -> identity,
            # while ALWAYS applying the learnable Woodbury prior so step-0 grads are 100% live!
            h_stage1 = torch.where(has_hist, h_causal_t, h_centered)

            # Exact Theorem-1 rank-free Woodbury inverse-square-root learnable gauge prior:
            #   Sigma_prior = ((1 - beta) * lambda_p + beta) * I_D + (1 - beta) * B_p B_p^T
            # Applying universal OAS shrinkage beta_shrink to BOTH causal Sigma_{<t} and prior
            # Sigma_prior guarantees 100% live step-0 gradients even at cold start t=0!
            lam_p_raw = F.softplus(self.raw_prior_iso.to(device=dev, dtype=dt)).clamp(0.25, 4.0)
            lam_p = (1.0 - beta_shrink) * lam_p_raw + beta_shrink
            b_p = self.prior_factor.to(device=dev, dtype=dt) * torch.sqrt(
                (1.0 - beta_shrink).clamp_min(1e-4)
            )
            h_prior_t = woodbury_inv_sqrt_apply(
                h_stage1,
                b_p,
                lam_p,
                n_db_iters=min(8, int(self.config.denman_beavers_iters)),
                eps=self.eps,
            )

            # Learnable canonical tangent coordinate calibration (live step-0 grads!)
            g_scale = self.raw_gauge_scale.to(device=dev, dtype=dt)
            g_bias = self.raw_gauge_bias.to(device=dev, dtype=dt)
            h_transported = (h_prior_t * g_scale.unsqueeze(0) + g_bias.unsqueeze(0)) * wf
            h_transported = _sanitize(h_transported, 0.0, clip=float(self.config.transport_clip))

            # Causal diagnostic: metric anisotropy / condition ratio proxy (zero-sync!)
            s_diag = torch.diagonal(s_eff, dim1=-2, dim2=-1)
            cond_proxy = torch.where(
                has_hist,
                s_diag.amax().clamp_min(self.eps) / s_diag.amin().clamp_min(self.eps),
                torch.ones((), device=dev, dtype=dt),
            )

            # Strictly AFTER computing transport for session t, update `< t+1` causal traces!
            # Always invoke even for `n_assets < 2` so poisoned buffers heal via `has_xsec=False`.
            if update_traces:
                self._update_causal_covariance_traces(h_clean, wf, n_valid)

        return h_transported.to(dtype=orig_dt), {
            "metric_condition_proxy": cond_proxy.to(dtype=orig_dt),
            "metric_shrinkage": beta_shrink.to(dtype=orig_dt),
            "metric_step_count": self.step_traces.to(device=dev, dtype=orig_dt),
            "metric_iso_var": v_shrunk.to(dtype=orig_dt),
        }


# =============================================================================
# Pillar 2: InvariantSpuriousGaugeProjector (Causal IRM Direct-Sum Split)
# =============================================================================


class InvariantSpuriousGaugeProjector(nn.Module):
    """Online causal Invariant-vs-Spurious direct-sum gauge decomposition.

    Decomposes every canonical tangent representation via exact orthogonal projectors:
        `h_inv = (h_tilde @ U_inv) @ U_inv^T`,   `h_spur = h_tilde - h_inv`
    satisfying `h_inv + h_spur == h_tilde` and `<h_inv, h_spur> == 0` identically, where
    `U_inv in R^{D x d_inv}` (`U_inv^T U_inv = I`) is orthonormalized with zero-sync Cholesky-QR.

    Maintains strictly causal `< t` exponential-window statistics of environment-conditional
    predictive directions (`env_fast` vs `env_slow`) plus exact Welford-safe causal variance
    traces (`*_traces` buffers, zero catastrophic cancellation!). Directions where `env_fast`
    and `env_slow` agree receive stable high weight; directions where `env_fast` diverges or
    flips sign relative to `env_slow` are explicitly attenuated AND pushed out of `U_inv` via
    exact cross-sectional orthogonality + closed-form IRMv1 / V-REx gradient-variance penalties.
    """

    def __init__(self, config: RiemannianGaugeConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.inv_dim = (
            int(config.inv_subspace_dim)
            if config.inv_subspace_dim is not None
            else max(2, self.hidden_dim // 2)
        )
        self.eps = float(config.eps)

        # Deterministic orthogonal init for invariant subspace basis [D, d_inv]
        j = torch.arange(self.hidden_dim, dtype=torch.float32).unsqueeze(1) + 0.5
        k = torch.arange(self.inv_dim, dtype=torch.float32).unsqueeze(0) + 0.5
        init_u = math.sqrt(2.0 / float(self.hidden_dim)) * torch.cos(
            (math.pi / float(self.hidden_dim)) * (j * k)
        )
        init_u = cholesky_qr_ortho_zero_sync(init_u, n_reortho=3)
        self.raw_inv_basis = nn.Parameter(init_u)

        # Stable high weight on universal invariant subspace; attenuated weight on spurious subspace
        self.raw_w_inv = nn.Parameter(
            torch.full((), _inv_softplus(config.inv_weight_init), dtype=torch.float32)
        )
        self.raw_w_spur = nn.Parameter(
            torch.full((), _inv_sigmoid(config.spur_weight_init / 0.50), dtype=torch.float32)
        )
        self.raw_spur_suppress = nn.Parameter(
            torch.full((), _inv_sigmoid(0.75), dtype=torch.float32)
        )

        # Analytical IRMv1 / V-REx linear invariant probe (train-only gradient variance penalty!)
        self.irm_probe = nn.Linear(self.hidden_dim, 1, bias=False)
        nn.init.normal_(self.irm_probe.weight, mean=0.0, std=0.1 / math.sqrt(self.hidden_dim))

        # Strictly causal `< t` fast vs slow environment predictive-direction & Welford traces
        self.register_buffer(
            "env_fast_dir_traces", torch.zeros((self.hidden_dim,), dtype=torch.float32)
        )
        self.register_buffer(
            "env_slow_dir_traces", torch.zeros((self.hidden_dim,), dtype=torch.float32)
        )
        self.register_buffer(
            "env_welford_var_traces", torch.zeros((self.hidden_dim,), dtype=torch.float32)
        )
        self.register_buffer("env_step_traces", torch.zeros((), dtype=torch.float32))

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset all causal `< t` fast/slow environment direction traces to exact zero."""
        self.env_fast_dir_traces.zero_()
        self.env_slow_dir_traces.zero_()
        self.env_welford_var_traces.zero_()
        self.env_step_traces.zero_()

    @torch.no_grad()
    def update_environment_traces(
        self,
        h_tangent: Tensor,
        matured_targets: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> None:
        """Update `< t` `env_fast` vs `env_slow` predictive directions from matured targets.

        Uses EMA Welford variance update (`delta = c - mu_old; mu_new = mu_old + a * delta;
        var_new = (1 - a) * (var_old + a * delta^2)`) guaranteeing exact non-negative variance
        with ZERO `E[x^2] - E[x]^2` catastrophic cancellation.
        """
        dev = self.env_fast_dir_traces.device
        dt = self.env_fast_dir_traces.dtype
        n_assets = int(h_tangent.shape[0])
        if n_assets < 2:
            return

        h_f = _sanitize(h_tangent.detach().to(device=dev, dtype=dt))
        y_raw = matured_targets.detach().to(device=dev, dtype=dt)
        y1 = y_raw[:, 0] if y_raw.ndim >= 2 else y_raw.reshape(-1)
        fin = torch.isfinite(h_tangent.detach().to(device=dev)).all(dim=-1) & torch.isfinite(y1)
        if valid_mask is not None:
            vm = valid_mask.detach().to(device=dev).reshape(n_assets)
            fin = fin & (vm if vm.dtype == torch.bool else (torch.isfinite(vm) & (vm > 0.5)))

        wf = fin.to(dtype=dt)
        nv = wf.sum()
        has_xsec = nv >= 2.0
        n_safe = nv.clamp_min(1.0)

        y_clean = torch.where(fin, y1, torch.zeros_like(y1))
        y_mu = (y_clean * wf).sum() / n_safe
        y_c = (y_clean - y_mu) * wf
        y_scale = _safe_abs_max(y_c, 1.0)
        y_cs = y_c / y_scale
        y_eps = self.eps / (y_scale.clamp_max(1e6) ** 2)
        y_inv_sd = torch.rsqrt((y_cs * y_cs).sum() / n_safe + y_eps)
        y_z = y_cs * y_inv_sd  # Overflow-proof standardized matured returns

        # Cross-sectional canonical predictive direction c_t = (1/N) H_tilde^T y_z in R^D
        h_f = h_f.clamp(-1e6, 1e6)
        h_mu = (h_f * wf.unsqueeze(-1)).sum(dim=0, keepdim=True) / n_safe
        h_c = (h_f - h_mu) * wf.unsqueeze(-1)
        c_cur = (h_c.transpose(0, 1) @ y_z) / n_safe  # [D]
        c_cur = _sanitize(c_cur, 0.0, clip=5.0)

        step_prev = self.env_step_traces
        a_fast = torch.maximum(
            torch.full_like(step_prev, 1.0 - float(self.config.env_fast_decay)),
            1.0 / (step_prev + 1.0),
        )
        a_slow = torch.maximum(
            torch.full_like(step_prev, 1.0 - float(self.config.env_slow_decay)),
            1.0 / (step_prev + 1.0),
        )

        # Welford-safe causal EMA update on slow direction + variance
        delta_slow = c_cur - self.env_slow_dir_traces
        slow_next = self.env_slow_dir_traces + a_slow * delta_slow
        var_next = (1.0 - a_slow) * (
            self.env_welford_var_traces + a_slow * (delta_slow * delta_slow)
        )
        fast_next = (1.0 - a_fast) * self.env_fast_dir_traces + a_fast * c_cur

        self.env_fast_dir_traces.copy_(torch.where(has_xsec, fast_next, self.env_fast_dir_traces))
        self.env_slow_dir_traces.copy_(torch.where(has_xsec, slow_next, self.env_slow_dir_traces))
        self.env_welford_var_traces.copy_(
            torch.where(has_xsec, var_next.clamp_min(0.0), self.env_welford_var_traces)
        )
        self.env_step_traces.copy_(torch.where(has_xsec, step_prev + 1.0, step_prev))

    def forward(
        self,
        h_tilde: Tensor,
        *,
        valid_mask: Tensor | None = None,
        target_returns: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Decompose `h_tilde -> h_inv (+) h_spur` with causal IRM filtering & penalties."""
        orig_dt = h_tilde.dtype
        dev = h_tilde.device
        dt = _master_dtype(h_tilde)
        n_assets = int(h_tilde.shape[0])

        with _no_autocast(dev):
            ht = _sanitize(h_tilde.to(dtype=dt), 0.0, clip=1e6)
            if valid_mask is None:
                fin_row = torch.isfinite(h_tilde).all(dim=-1)
            else:
                vm = valid_mask.to(device=dev).reshape(n_assets)
                fin_row = torch.isfinite(h_tilde).all(dim=-1) & (
                    vm if vm.dtype == torch.bool else (torch.isfinite(vm) & (vm > 0.5))
                )
            wf = fin_row.to(dtype=dt).unsqueeze(-1)  # [N, 1]
            ht = ht * wf
            n_valid = wf.sum()
            has_xsec = n_valid >= 2.0
            n_safe = n_valid.clamp_min(1.0)

            # 1. Exact orthogonal direct-sum projectors: U_inv^T U_inv = I_{d_inv}
            u_inv = cholesky_qr_ortho_zero_sync(
                self.raw_inv_basis.to(device=dev, dtype=dt), n_reortho=2
            )  # [D, d_inv]
            h_inv_coords = ht @ u_inv  # [N, d_inv]
            h_inv = h_inv_coords @ u_inv.transpose(0, 1)  # [N, D]
            h_spur = ht - h_inv  # [N, D], exact: h_inv + h_spur == ht AND <h_inv, h_spur> == 0!

            # 2. Strictly `< t` fast-vs-slow environment agreement & conflict attenuation
            env_steps = self.env_step_traces.detach().to(device=dev, dtype=dt).clone()
            env_conf = (env_steps / (env_steps + 2.0)).clamp(0.0, 1.0)  # 0 at step-0, -> 1 online
            g_fast = self.env_fast_dir_traces.detach().to(device=dev, dtype=dt).clone()
            g_slow = self.env_slow_dir_traces.detach().to(device=dev, dtype=dt).clone()
            g_var = (
                self.env_welford_var_traces.detach().to(device=dev, dtype=dt).clone().clamp_min(0.0)
            )

            scale_g = torch.sqrt((g_fast.square().mean() + g_slow.square().mean()) * 0.5 + self.eps)
            gf_n = g_fast / scale_g
            gs_n = g_slow / scale_g
            # Sign-agreement (+) vs fast-slow divergence / variance (-)
            agree_d = gf_n * gs_n
            disagree_d = (gf_n - gs_n).square() + g_var / (scale_g * scale_g + self.eps)
            # Coordinate-level causal stability gate in [0.25, 1.25], exact 1.0 when env_conf == 0
            stab_raw = torch.sigmoid(2.0 * (agree_d - 0.5 * disagree_d))
            coord_inv_boost = 1.0 + env_conf * (0.5 * stab_raw - 0.25)  # [D] in [0.75, 1.25]
            coord_spur_damp = 1.0 - env_conf * (0.75 * (1.0 - stab_raw))  # [D] in [0.25, 1.0]

            # Explicit 1D causal spurious-shift direction projection removal:
            # u_spur_dir = normalize(g_fast - g_slow)
            diff_vec = g_fast - g_slow  # [D]
            diff_sq = (diff_vec * diff_vec).sum()
            u_spur_dir = diff_vec * torch.rsqrt(diff_sq + self.eps)
            spur_dir_active = env_conf * (diff_sq / (diff_sq + self.eps))

            w_inv = F.softplus(self.raw_w_inv.to(device=dev, dtype=dt)).clamp(0.35, 2.0)
            w_spur = 0.50 * torch.sigmoid(self.raw_w_spur.to(device=dev, dtype=dt))
            spur_suppress = torch.sigmoid(self.raw_spur_suppress.to(device=dev, dtype=dt))

            # Smooth tail-outlier attenuation on spurious subspace (active at cold-start t=0
            # AND online) PLUS explicit removal of `< t` fast-vs-slow spurious shift vector!
            spur_tail = h_spur * (h_spur * h_spur) / (1.0 + h_spur * h_spur)
            h_spur_clean = h_spur - (0.5 * spur_suppress) * spur_tail

            h_filtered = (w_inv * coord_inv_boost).unsqueeze(0) * h_inv + (
                w_spur * coord_spur_damp
            ).unsqueeze(0) * h_spur_clean
            # Attenuate any residual projection onto the causal `< t` fast-vs-slow shift vector
            proj_spur = (h_filtered @ u_spur_dir).unsqueeze(-1) * u_spur_dir.unsqueeze(0)
            h_filtered = (h_filtered - (spur_suppress * spur_dir_active) * proj_spur) * wf

            # 3. Cross-sectional statistical orthogonality penalty (O(N * D * d_inv) -> O(N*D^2)
            #    factored without N x N matrices!)
            mi = (h_inv * wf).sum(dim=0, keepdim=True) / n_safe
            ms = (h_spur * wf).sum(dim=0, keepdim=True) / n_safe
            hi_c = (h_inv - mi) * wf
            hs_c = (h_spur - ms) * wf
            # Exact cross-covariance between inv coords [N, d_inv] and spurious [N, D]
            ci_c = hi_c @ u_inv  # [N, d_inv]
            cov_is = (ci_c.transpose(0, 1) @ hs_c) / n_safe  # [d_inv, D]
            e_inv = (ci_c * ci_c).sum() / n_safe + self.eps
            e_spur = (hs_c * hs_c).sum() / n_safe + self.eps
            loss_xsec_ortho = torch.where(
                has_xsec,
                cov_is.square().sum() / (e_inv * e_spur + self.eps),
                torch.zeros((), device=dev, dtype=dt),
            )
            # Also push learned U_inv orthogonal to historically observed `< t` spurious shift dir
            spur_overlap = ((u_inv.transpose(0, 1) @ u_spur_dir).square().sum()) * spur_dir_active
            ortho_penalty = loss_xsec_ortho + spur_overlap

            # 4. Analytical IRMv1 + V-REx environment gradient-variance penalty
            #    Strictly causal: NEVER modifies h_filtered, and NEVER reads targets in eval()!
            pred_irm = F.linear(h_inv, self.irm_probe.weight.to(device=dev, dtype=dt)).squeeze(-1)
            use_targets = (
                self.training
                and target_returns is not None
                and int(target_returns.shape[0]) == n_assets
            )
            if use_targets and target_returns is not None:
                y_raw = target_returns.to(device=dev, dtype=dt)
                y1 = y_raw[:, 0] if y_raw.ndim >= 2 else y_raw.reshape(-1)
                y_ok = fin_row & torch.isfinite(y1)
                y_clean = torch.where(y_ok, y1, torch.zeros_like(y1))
                w_ok = y_ok.to(dtype=dt)
                n_ok = w_ok.sum()
                # Normalize target scale overflow-safely so IRM penalty stays O(1) up to 1e38
                y_mu = (y_clean * w_ok).sum() / n_ok.clamp_min(1.0)
                y_c = (y_clean - y_mu) * w_ok
                y_max = _safe_abs_max(y_c, 1.0)
                y_cs = y_c / y_max
                y_z = y_cs * torch.rsqrt(
                    (y_cs * y_cs).sum() / n_ok.clamp_min(1.0)
                    + self.eps / (y_max.clamp_max(1e6) ** 2)
                )

                # Pre-treatment causal env split E_1 vs E_2 via detached latent dispersion
                # (100% pre-treatment, ZERO collider conditioning on returns!)
                disp = torch.sqrt((ht.detach() * ht.detach()).mean(dim=-1) + self.eps)
                med_disp = _zero_sync_quantile_1d(disp, 0.50, y_ok)
                m_e1 = (y_ok & (disp <= med_disp)).to(dtype=dt)
                m_e2 = (y_ok & (disp > med_disp)).to(dtype=dt)
                n_e1 = m_e1.sum().clamp_min(1.0)
                n_e2 = m_e2.sum().clamp_min(1.0)

                # Exact analytical IRMv1 scalar-classifier gradient at w_dummy = 1.0:
                #   g_e = (2 / |E_e|) sum_{i in E_e} (pred_i - y_i) * pred_i
                err_irm = pred_irm - y_z
                g_e1 = 2.0 * ((err_irm * pred_irm) * m_e1).sum() / n_e1
                g_e2 = 2.0 * ((err_irm * pred_irm) * m_e2).sum() / n_e2
                r_e1 = ((err_irm * err_irm) * m_e1).sum() / n_e1
                r_e2 = ((err_irm * err_irm) * m_e2).sum() / n_e2

                has_both = (m_e1.sum() >= 1.0) & (m_e2.sum() >= 1.0)
                irm_core = (
                    g_e1.square()
                    + g_e2.square()
                    + (g_e1 - g_e2).square()
                    + 0.25 * (r_e1 - r_e2).square()
                    + 0.10 * (r_e1 + r_e2)
                )
                irm_penalty = torch.where(
                    has_both,
                    irm_core,
                    (pred_irm * pred_irm * wf.squeeze(-1)).sum() / n_safe,
                )
            else:
                # Unsupervised eval/target-free mode: zero target touch, keeps irm_probe live!
                irm_penalty = 0.01 * ((pred_irm * pred_irm) * wf.squeeze(-1)).sum() / n_safe

            # Energy fraction retained in invariant subspace
            inv_energy = (h_inv * h_inv).sum()
            tot_energy = (ht * ht).sum() + self.eps
            inv_frac = torch.where(
                n_valid >= 1.0,
                (inv_energy / tot_energy).clamp(0.0, 1.0),
                torch.full((), 0.5, device=dev, dtype=dt),
            )

        return {
            "h_filtered": h_filtered.to(dtype=orig_dt),
            "h_inv": h_inv.to(dtype=orig_dt),
            "h_spur": h_spur.to(dtype=orig_dt),
            "ortho_penalty": ortho_penalty.to(dtype=orig_dt),
            "irm_penalty": irm_penalty.to(dtype=orig_dt),
            "invariant_energy_frac": inv_frac.to(dtype=orig_dt),
            "env_confidence": env_conf.to(dtype=orig_dt),
            "u_inv_basis": u_inv.to(dtype=orig_dt),
        }


# =============================================================================
# Pillar 3: CausalNaturalTangentAdaptation (KL-Trust-Region Natural Gradient)
# =============================================================================


class CausalNaturalTangentAdaptation(nn.Module):
    """KL-trust-region Fisher-preconditioned natural-gradient online test-time adaptation.

    Operates strictly in the canonical tangent frame `h_tilde` using strictly matured `< t`
    returns via `step_matured(...)`:
      - Base tangent readout `W_base in R^{D x H}` (learned end-to-end by outer optimizer).
      - Online causal tangent offset `Delta W_{<t} in R^{D x H}` (`delta_w_traces`) + running
        empirical diagonal Fisher metric `F_{<t} in R^D_{>=0}` (`fisher_diag_traces`), BOTH
        zero-initialized and auto-reset by `reset_memory()` and `reset_episodic_buffers()`.
      - Each `step_matured(...)` executes ONE exact KL-constrained natural-gradient step:
            `d_nat = -F_eff^{-1} g_tau`
            `delta = eta * d_nat * min(1, kl_step_max / (||eta * d_nat||_{F_eff} + eps))`
            `Delta W <- proj_{||.||_F <= delta_max}((1 - decay) * Delta W + delta)`
        guaranteeing `0.5 * ||delta||_{F_eff}^2 <= 0.5 * kl_step_max^2` AND
        `||Delta W||_F <= delta_max` unconditionally under arbitrary fat-tail return shocks!
    """

    def __init__(self, config: RiemannianGaugeConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.n_horizons = int(config.n_horizons)
        self.eps = float(config.eps)

        self.in_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.base_tangent_head = nn.Linear(self.hidden_dim, self.n_horizons, bias=True)
        nn.init.xavier_uniform_(self.base_tangent_head.weight, gain=0.15)
        nn.init.zeros_(self.base_tangent_head.bias)

        # Strictly causal `< t` adaptation state buffers (ALL end in `_traces`, 0 = fresh reset!)
        self.register_buffer(
            "delta_w_traces",
            torch.zeros((self.hidden_dim, self.n_horizons), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "fisher_diag_traces",
            torch.zeros((self.hidden_dim,), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer("adapt_step_traces", torch.zeros((), dtype=torch.float32))
        self.register_buffer("last_kl_step_traces", torch.zeros((), dtype=torch.float32))

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset tangent adaptation offset `Delta W` and Fisher precision traces to exact zero."""
        self.delta_w_traces.zero_()
        self.fisher_diag_traces.zero_()
        self.adapt_step_traces.zero_()
        self.last_kl_step_traces.zero_()

    @torch.no_grad()
    def step_matured(
        self,
        matured_tangent: Tensor,
        matured_targets: Tensor,
        *,
        matured_preds: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Execute ONE strictly causal `< t` KL-trust-region natural-gradient step (0 syncs)."""
        dev = self.delta_w_traces.device
        dt = self.delta_w_traces.dtype
        n_assets = int(matured_tangent.shape[0])
        if n_assets == 0:
            z0 = torch.zeros((), device=dev, dtype=dt)
            return {
                "step_kl": z0,
                "step_fisher_norm": z0,
                "delta_w_fro_norm": torch.linalg.vector_norm(self.delta_w_traces),
                "adapt_steps": self.adapt_step_traces.clone(),
            }

        ht_raw = matured_tangent.detach().to(device=dev, dtype=dt)
        h_norm = self.in_norm(ht_raw)
        fin_h = torch.isfinite(ht_raw).all(dim=-1)

        y_raw = matured_targets.detach().to(device=dev, dtype=dt)
        if y_raw.ndim == 1:
            y_raw = y_raw.unsqueeze(-1)
        h_in = int(y_raw.shape[-1])
        # Align horizon count safely to self.n_horizons (zero-padding extra horizons with mask=0)
        if h_in >= self.n_horizons:
            y_aligned = y_raw[:, : self.n_horizons]
            h_active_mask = torch.ones((n_assets, self.n_horizons), device=dev, dtype=dt)
        else:
            pad_h = self.n_horizons - h_in
            y_aligned = torch.cat(
                (y_raw, torch.zeros((n_assets, pad_h), device=dev, dtype=dt)), dim=-1
            )
            h_active_mask = torch.cat(
                (
                    torch.ones((n_assets, h_in), device=dev, dtype=dt),
                    torch.zeros((n_assets, pad_h), device=dev, dtype=dt),
                ),
                dim=-1,
            )

        fin_y = torch.isfinite(y_aligned)
        if valid_mask is not None:
            vm = valid_mask.detach().to(device=dev).reshape(n_assets)
            row_ok = fin_h & (vm if vm.dtype == torch.bool else (torch.isfinite(vm) & (vm > 0.5)))
        else:
            row_ok = fin_h

        mask_nh = row_ok.unsqueeze(-1).to(dtype=dt) * fin_y.to(dtype=dt) * h_active_mask  # [N, H]
        y_clean = torch.where(mask_nh > 0.5, y_aligned, torch.zeros_like(y_aligned))

        if matured_preds is not None:
            p_raw = matured_preds.detach().to(device=dev, dtype=dt)
            if p_raw.ndim == 1:
                p_raw = p_raw.unsqueeze(-1)
            if int(p_raw.shape[-1]) >= self.n_horizons:
                p_aligned = p_raw[:, : self.n_horizons]
            else:
                p_aligned = torch.cat(
                    (
                        p_raw,
                        torch.zeros(
                            (n_assets, self.n_horizons - int(p_raw.shape[-1])),
                            device=dev,
                            dtype=dt,
                        ),
                    ),
                    dim=-1,
                )
            p_clean = _sanitize(p_aligned, 0.0)
        else:
            p_clean = F.linear(
                h_norm,
                self.base_tangent_head.weight.to(device=dev, dtype=dt),
                self.base_tangent_head.bias.to(device=dev, dtype=dt),
            ) + (h_norm @ self.delta_w_traces)

        # Huber-clipped residual prevents fat-tail shock hijacking
        h_clip = float(self.config.adapt_huber_clip)
        err = (p_clean - y_clean).clamp(-h_clip, h_clip) * mask_nh  # [N, H]

        n_valid_h = mask_nh.sum(dim=0, keepdim=True)  # [1, H]
        has_any = mask_nh.sum() >= 1.0
        inv_n_h = 1.0 / n_valid_h.clamp_min(1.0)

        # Empirical gradient in canonical tangent coordinates + elastic pull-back to prior 0
        grad_w = (h_norm.transpose(0, 1) @ err) * inv_n_h + float(
            self.config.adapt_prior_pull
        ) * self.delta_w_traces  # [D, H]

        # Empirical causal diagonal Fisher curvature F_cur in canonical tangent frame
        row_w = (mask_nh.sum(dim=-1) > 0.5).to(dtype=dt)  # [N]
        n_rows = row_w.sum().clamp_min(1.0)
        err_sq_row = (err * err).sum(dim=-1) / mask_nh.sum(dim=-1).clamp_min(1.0)  # [N]
        f_cur = ((h_norm * h_norm) * (row_w * (1.0 + err_sq_row)).unsqueeze(-1)).sum(dim=0) / n_rows
        f_cur = _sanitize(f_cur, 0.0).clamp(0.0, 1e4)

        step_prev = self.adapt_step_traces
        a_f = torch.maximum(
            torch.full_like(step_prev, 1.0 - float(self.config.fisher_ema_decay)),
            1.0 / (step_prev + 1.0),
        )
        f_next = (1.0 - a_f) * self.fisher_diag_traces + a_f * f_cur
        f_eff = f_next + float(self.config.fisher_damping)  # strictly >= fisher_damping > 0

        # Fisher-preconditioned natural-gradient step: d_nat = -F_eff^{-1} grad_w
        raw_step = -float(self.config.adapt_lr) * (grad_w / f_eff.unsqueeze(-1))  # [D, H]

        # Exact KL-trust-region projection:
        #   ||delta||_{F_eff} = sqrt(sum_{d,h} F_eff[d] * delta[d,h]^2) <= kl_step_max
        step_f_norm = torch.sqrt((f_eff.unsqueeze(-1) * raw_step * raw_step).sum() + 1e-12)
        kl_scale = (float(self.config.kl_step_max) / (step_f_norm + self.eps)).clamp(max=1.0)
        delta_kl = raw_step * kl_scale
        actual_f_norm = torch.sqrt((f_eff.unsqueeze(-1) * delta_kl * delta_kl).sum() + 1e-12)
        actual_kl = 0.5 * actual_f_norm * actual_f_norm

        # Elastic forgetting + strict global Frobenius trust-region ball ||Delta W||_F <= delta_max
        cand_w = (1.0 - float(self.config.adapt_decay)) * self.delta_w_traces + delta_kl
        cand_fro = torch.linalg.vector_norm(cand_w)
        ball_scale = (float(self.config.delta_max) / (cand_fro + self.eps)).clamp(max=1.0)
        next_w = _sanitize(cand_w * ball_scale, 0.0)

        self.delta_w_traces.copy_(torch.where(has_any, next_w, self.delta_w_traces))
        self.fisher_diag_traces.copy_(torch.where(has_any, f_next, self.fisher_diag_traces))
        self.adapt_step_traces.copy_(torch.where(has_any, step_prev + 1.0, step_prev))
        self.last_kl_step_traces.copy_(torch.where(has_any, actual_kl, self.last_kl_step_traces))

        return {
            "step_kl": torch.where(has_any, actual_kl, torch.zeros_like(actual_kl)),
            "step_fisher_norm": torch.where(
                has_any, actual_f_norm, torch.zeros_like(actual_f_norm)
            ),
            "delta_w_fro_norm": torch.linalg.vector_norm(self.delta_w_traces),
            "adapt_steps": self.adapt_step_traces.clone(),
        }

    def forward(
        self,
        h_tangent: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Predict canonical tangent-frame alpha refinement `base + h_norm @ Delta W_{<t}`."""
        orig_dt = h_tangent.dtype
        dev = h_tangent.device
        dt = _master_dtype(h_tangent)
        n_assets = int(h_tangent.shape[0])

        with _no_autocast(dev):
            h_norm = self.in_norm(h_tangent.to(dtype=dt))
            if valid_mask is not None:
                vm = valid_mask.to(device=dev).reshape(n_assets)
                fin_row = torch.isfinite(h_tangent).all(dim=-1) & (
                    vm if vm.dtype == torch.bool else (torch.isfinite(vm) & (vm > 0.5))
                )
            else:
                fin_row = torch.isfinite(h_tangent).all(dim=-1)
            wf = fin_row.to(dtype=dt).unsqueeze(-1)

            base_alpha = F.linear(
                h_norm,
                self.base_tangent_head.weight.to(device=dev, dtype=dt),
                self.base_tangent_head.bias.to(device=dev, dtype=dt),
            )
            dw = self.delta_w_traces.detach().to(device=dev, dtype=dt).clone()
            adapt_alpha = h_norm @ dw
            total_alpha = (base_alpha + adapt_alpha) * wf
            dw_norm = torch.linalg.vector_norm(dw)

        return {
            "tangent_alpha": total_alpha.to(dtype=orig_dt),
            "base_tangent_alpha": (base_alpha * wf).to(dtype=orig_dt),
            "adapt_delta_alpha": (adapt_alpha * wf).to(dtype=orig_dt),
            "delta_w_fro_norm": dw_norm.to(dtype=orig_dt),
            "last_step_kl": self.last_kl_step_traces.to(device=dev, dtype=orig_dt),
        }


# =============================================================================
# Pillar 4: InfoGeomUtilityLoss (Net-Sharpe - Smooth CVaR - Noise-Entropy)
# =============================================================================


class InfoGeomUtilityLoss(nn.Module):
    """Differentiable FM-8 Net-IR minus Smooth Rockafellar-Uryasev CVaR minus Noise Entropy.

    Directly optimizes a smooth, scale-invariant, FM-8 friction-calibrated (`US` 5 bps vs
    `CN` 15 bps + Almgren-Chriss impact) lower bound on cost-adjusted out-of-sample Information
    Ratio while penalizing smooth left-tail CVaR and capital wasted inside the FM-8 untradeable
    noise deadzone (`|y_i| <= c_i^{FM8}`), strictly enforcing `gross_floor >= 0.65`!
    """

    def __init__(self, config: RiemannianGaugeConfig) -> None:
        super().__init__()
        self.config = config
        self.market = config.market
        self.gross_floor = float(config.gross_floor)
        if not (math.isfinite(self.gross_floor) and self.gross_floor >= HARD_GROSS_FLOOR_MIN):
            raise ValueError(
                f"Anti-cash-hiding lock: gross_floor={self.gross_floor} < {HARD_GROSS_FLOOR_MIN}"
            )
        self.eps = float(config.eps)

    def build_active_weights(
        self,
        alpha_1d: Tensor,
        valid_f: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Map `[N]` alpha predictions into smooth dollar-neutral weights with `gross >= floor`."""
        n_valid = valid_f.sum()
        has_xsec = n_valid >= 2.0
        n_safe = n_valid.clamp_min(1.0)

        a_clean = _sanitize(alpha_1d, 0.0, clip=1e6) * valid_f
        a_mu = a_clean.sum() / n_safe
        a_c = (a_clean - a_mu) * valid_f
        a_scale = _safe_abs_max(a_c, 1.0)
        a_cs = a_c / a_scale
        a_var_s = (a_cs * a_cs).sum() / n_safe
        a_z = a_cs * torch.rsqrt(a_var_s + self.eps / (a_scale.clamp_max(1e6) ** 2))

        # Smooth bounded raw weights + exact dollar-neutral recentering
        u_raw = torch.tanh(a_z / max(float(self.config.weight_temp), 1e-3)) * valid_f
        u_dn = (u_raw - (u_raw.sum() / n_safe)) * valid_f
        l1_u = u_dn.abs().sum()

        # Adaptive gross exposure strictly clamped inside [gross_floor, 1.0] (NEVER cash-hides!)
        dispersion = a_scale * torch.sqrt(a_var_s + 1e-12)
        conviction = torch.sigmoid(2.0 * (torch.log1p((dispersion * 20.0).clamp_max(1e6)) - 0.5))
        target_gross = self.gross_floor + (1.0 - self.gross_floor) * conviction

        w_norm = target_gross * u_dn / (l1_u + self.eps)
        has_signal = has_xsec & (l1_u > 1e-6)
        weights = torch.where(has_signal, w_norm, torch.zeros_like(w_norm))
        actual_gross = weights.abs().sum()
        return weights, actual_gross

    def forward(
        self,
        alpha_pred: Tensor,
        target_returns: Tensor,
        *,
        valid_mask: Tensor | None = None,
        prev_weights: Tensor | None = None,
        realized_vol: Tensor | None = None,
        adv_usd: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute FM-8 friction-aware InfoGeomUtilityLoss strictly in `O(N)` / `0` syncs."""
        orig_dt = alpha_pred.dtype
        dev = alpha_pred.device
        dt = _master_dtype(alpha_pred)
        n_assets = int(alpha_pred.shape[0])

        with _no_autocast(dev):
            a_raw = alpha_pred.to(device=dev, dtype=dt)
            y_raw = target_returns.to(device=dev, dtype=dt)
            if a_raw.ndim == 1:
                a_2d = a_raw.unsqueeze(-1)
            else:
                a_2d = a_raw
            if y_raw.ndim == 1:
                y_2d = y_raw.unsqueeze(-1)
            else:
                y_2d = y_raw

            h_eff = min(int(a_2d.shape[-1]), int(y_2d.shape[-1]))
            if n_assets <= 1 or h_eff == 0:
                z0 = 0.0 * _sanitize(a_2d, 0.0).sum()
                return {
                    "loss": z0.to(dtype=orig_dt),
                    "net_ir": z0.to(dtype=orig_dt),
                    "smooth_cvar": z0.to(dtype=orig_dt),
                    "noise_entropy_loss": z0.to(dtype=orig_dt),
                    "portfolio_gross": z0.to(dtype=orig_dt),
                    "weights": torch.zeros((n_assets,), device=dev, dtype=orig_dt),
                    "friction_hurdle": torch.zeros((n_assets,), device=dev, dtype=orig_dt),
                }

            # FM-8 market-isolated friction hurdle (US 5 bps vs CN 15 bps + Almgren-Chriss)
            cost_fm8 = estimate_asset_friction_hurdle(
                realized_vol,
                adv_usd,
                n_assets=n_assets,
                device=dev,
                dtype=dt,
                market=self.market,
                aum_usd=float(self.config.aum_usd),
                cost_mult=1.0,
            )  # [N]

            if valid_mask is not None:
                vm = valid_mask.to(device=dev).reshape(n_assets)
                base_valid = vm if vm.dtype == torch.bool else (torch.isfinite(vm) & (vm > 0.5))
            else:
                base_valid = torch.ones((n_assets,), device=dev, dtype=torch.bool)

            w_prev_clean = (
                _sanitize(prev_weights.reshape(n_assets).to(device=dev, dtype=dt), 0.0)
                if prev_weights is not None and int(prev_weights.numel()) == n_assets
                else None
            )

            losses_h: list[Tensor] = []
            net_irs_h: list[Tensor] = []
            cvars_h: list[Tensor] = []
            noise_ents_h: list[Tensor] = []
            gross_h: list[Tensor] = []
            primary_weights: Tensor | None = None

            cvar_alpha = float(self.config.cvar_alpha)
            cvar_tail = max(1.0 - cvar_alpha, 1e-3)
            cvar_beta = max(float(self.config.cvar_smooth_beta), 1e-3)

            for h_idx in range(h_eff):
                a_h = a_2d[:, h_idx]
                y_h = y_2d[:, h_idx]
                fin_h = base_valid & torch.isfinite(a_h) & torch.isfinite(y_h)
                vf = fin_h.to(dtype=dt)
                n_v = vf.sum()
                has_xsec = n_v >= 2.0
                n_safe = n_v.clamp_min(1.0)
                y_clean = torch.where(fin_h, y_h.clamp(-1e6, 1e6), torch.zeros_like(y_h))

                weights, gross = self.build_active_weights(a_h, vf)
                if primary_weights is None:
                    primary_weights = weights

                # Smooth turnover & FM-8 cost-adjusted asset-level net return contribution
                if w_prev_clean is not None:
                    dw_abs = torch.sqrt((weights - w_prev_clean).square() + 1e-8)
                else:
                    dw_abs = float(self.config.turnover_proxy_scale) * torch.sqrt(
                        weights.square() + 1e-8
                    )
                asset_net = (weights * y_clean - cost_fm8 * dw_abs) * vf  # [N]
                port_net_ret = asset_net.sum()

                # Scale-invariant cost-adjusted IR lower bound (exact diagonal portfolio risk)
                y_mu = (y_clean * vf).sum() / n_safe
                y_c = (y_clean - y_mu) * vf
                y_std = torch.sqrt((y_c * y_c).sum() / n_safe + 1e-8)
                port_risk = torch.sqrt(
                    ((weights * y_clean).square() * vf).sum() + (0.05 * y_std).square() + 1e-10
                )
                net_ir = torch.where(
                    has_xsec,
                    (port_net_ret / port_risk).clamp(-10.0, 10.0),
                    torch.zeros((), device=dev, dtype=dt),
                )

                # Smooth scale-normalized Rockafellar-Uryasev tail CVaR_alpha
                # Asset-level normalized loss: l_i = -N * asset_net_i / (y_std + eps)
                loss_asset = -(n_safe * asset_net) / (y_std + 1e-5)
                nu_alpha = _zero_sync_quantile_1d(loss_asset.detach(), cvar_alpha, fin_h)
                excess = F.softplus((loss_asset - nu_alpha) / cvar_beta) * cvar_beta
                smooth_cvar = torch.where(
                    has_xsec,
                    nu_alpha + (excess * vf).sum() / (cvar_tail * n_safe),
                    torch.zeros((), device=dev, dtype=dt),
                )

                # FM-8 noise-deadzone allocation mass + anti-concentration entropy penalty
                w_abs = torch.sqrt(weights.square() + 1e-10) * vf
                p_alloc = w_abs / w_abs.sum().clamp_min(self.eps)  # simplex over valid assets
                in_noise_zone = (y_clean.abs() <= cost_fm8).to(dtype=dt) * vf
                noise_mass = (p_alloc * in_noise_zone).sum()

                # Normalized Shannon entropy in [0, 1] preventing 2-asset concentration gaming
                p_safe = p_alloc.clamp_min(1e-8)
                ent = -(p_alloc * torch.log(p_safe) * vf).sum()
                max_ent = torch.log(n_safe.clamp_min(2.0))
                norm_ent = (ent / max_ent).clamp(0.0, 1.0)
                conc_pen = F.relu(float(self.config.min_entropy_frac) - norm_ent).square()

                noise_ent_loss = torch.where(
                    has_xsec,
                    noise_mass + float(self.config.w_concentration) * conc_pen,
                    torch.zeros((), device=dev, dtype=dt),
                )

                l_h = (
                    -net_ir
                    + float(self.config.w_cvar) * smooth_cvar
                    + float(self.config.w_noise_entropy) * noise_ent_loss
                )
                losses_h.append(l_h)
                net_irs_h.append(net_ir)
                cvars_h.append(smooth_cvar)
                noise_ents_h.append(noise_ent_loss)
                gross_h.append(gross)

            total_loss = torch.stack(losses_h, dim=0).mean()
            if h_eff < int(a_2d.shape[-1]):
                total_loss = total_loss + 0.0 * _sanitize(a_2d, 0.0).sum()

            assert primary_weights is not None
            return {
                "loss": total_loss.to(dtype=orig_dt),
                "net_ir": torch.stack(net_irs_h, dim=0).mean().to(dtype=orig_dt),
                "smooth_cvar": torch.stack(cvars_h, dim=0).mean().to(dtype=orig_dt),
                "noise_entropy_loss": torch.stack(noise_ents_h, dim=0).mean().to(dtype=orig_dt),
                "portfolio_gross": torch.stack(gross_h, dim=0).mean().to(dtype=orig_dt),
                "weights": primary_weights.to(dtype=orig_dt),
                "friction_hurdle": cost_fm8.to(dtype=orig_dt),
            }


# =============================================================================
# Unified Operator: CausalRiemannianGaugeOperator
# =============================================================================


class CausalRiemannianGaugeOperator(nn.Module):
    """Unified 4-Pillar Causal Gauge-Equivariant Fisher-Metric Financial Operator.

    Pipeline per session `t`:
      1. `CausalFisherMetricTransport`: `h_{i,t} -> h_tilde_{i,t} = G_t^{1/2} (h_{i,t} - mu_{<t})`
      2. `InvariantSpuriousGaugeProjector`: `h_tilde -> h_inv (+) h_spur -> h_gauge`
      3. `CausalNaturalTangentAdaptation`: `h_gauge -> delta_alpha` (`< t` KL-bounded `Delta W`)
      4. `InfoGeomUtilityLoss`: FM-8 Net-IR - Smooth CVaR - Noise Entropy (strictly causal!)
    """

    def __init__(self, config: RiemannianGaugeConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.n_horizons = int(config.n_horizons)
        self.n_quantiles = int(config.n_quantiles)
        self.eps = float(config.eps)

        self.transport = CausalFisherMetricTransport(config)
        self.projector = InvariantSpuriousGaugeProjector(config)
        self.tangent_adapt = CausalNaturalTangentAdaptation(config)
        self.utility_loss = InfoGeomUtilityLoss(config)

        # Tangent-space latent & quantile refinement bridges
        self.out_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.out_latent_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.quantile_delta_head = nn.Linear(
            self.hidden_dim, self.n_horizons * self.n_quantiles, bias=True
        )
        nn.init.xavier_uniform_(self.out_latent_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.quantile_delta_head.weight, gain=0.10)
        nn.init.zeros_(self.quantile_delta_head.bias)

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset ALL causal `< t` state traces across transport, projector, and adaptation."""
        self.transport.reset_memory()
        self.projector.reset_memory()
        self.tangent_adapt.reset_memory()

    @torch.no_grad()
    def step_matured(
        self,
        matured_tangent: Tensor,
        matured_targets: Tensor,
        *,
        matured_preds: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Consolidate strictly matured `< t` session into env-IRM traces + natural-grad step."""
        self.projector.update_environment_traces(
            matured_tangent,
            matured_targets,
            valid_mask=valid_mask,
        )
        return self.tangent_adapt.step_matured(
            matured_tangent,
            matured_targets,
            matured_preds=matured_preds,
            valid_mask=valid_mask,
        )

    def forward(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None = None,
        base_alpha: Tensor | None = None,
        target_returns: Tensor | None = None,
        prev_weights: Tensor | None = None,
        realized_vol: Tensor | None = None,
        adv_usd: Tensor | None = None,
        update_traces: bool = True,
    ) -> dict[str, Tensor]:
        """Run full 4-pillar causal Riemannian gauge pipeline strictly in `O(N * D * r)`."""
        orig_dt = h.dtype
        dev = h.device
        dt = _master_dtype(h)
        n_assets = int(h.shape[0])

        with _no_autocast(dev):
            # 1. Dynamic Woodbury Riemannian Parallel Transport (< t Fisher metric)
            h_transported, t_diag = self.transport(
                h.to(dtype=dt), valid_mask=valid_mask, update_traces=update_traces
            )

            # 2. Causal Invariant-vs-Spurious Orthogonal Direct-Sum Gauge Projection
            p_out = self.projector(
                h_transported,
                valid_mask=valid_mask,
                target_returns=target_returns,
            )
            h_gauge = p_out["h_filtered"]

            # 3. Canonical Tangent Readout + KL-Trust-Region Natural-Gradient Adaptation (< t)
            a_out = self.tangent_adapt(h_gauge, valid_mask=valid_mask)
            delta_alpha = a_out["tangent_alpha"]

            z_norm = self.out_norm(h_gauge)
            h_delta = F.linear(z_norm, self.out_latent_proj.weight.to(device=dev, dtype=dt))
            delta_quantiles = F.linear(
                z_norm,
                self.quantile_delta_head.weight.to(device=dev, dtype=dt),
                self.quantile_delta_head.bias.to(device=dev, dtype=dt),
            ).view(n_assets, self.n_horizons, self.n_quantiles)

            # 4. InfoGeomUtilityLoss (strictly causal: never leaks targets into predictions,
            #    and never reads targets during eval()!)
            use_targets = (
                self.training
                and target_returns is not None
                and int(target_returns.shape[0]) == n_assets
            )
            if use_targets and target_returns is not None:
                if base_alpha is not None and int(base_alpha.shape[0]) == n_assets:
                    ba = _sanitize(base_alpha.to(device=dev, dtype=dt))
                    ba_2d = ba.unsqueeze(-1) if ba.ndim == 1 else ba
                    h_b = min(int(ba_2d.shape[-1]), int(delta_alpha.shape[-1]))
                    eff_alpha = ba_2d[:, :h_b] + delta_alpha[:, :h_b]
                else:
                    eff_alpha = delta_alpha
                u_out = self.utility_loss(
                    eff_alpha,
                    target_returns,
                    valid_mask=valid_mask,
                    prev_weights=prev_weights,
                    realized_vol=realized_vol,
                    adv_usd=adv_usd,
                )
                u_loss = u_out["loss"]
                w_util = float(self.config.w_utility)
            else:
                z0 = torch.zeros((), device=dev, dtype=dt)
                u_out = {
                    "loss": z0,
                    "net_ir": z0,
                    "smooth_cvar": z0,
                    "noise_entropy_loss": z0,
                    "portfolio_gross": z0,
                }
                u_loss = z0
                w_util = 0.0

            aux_loss = (
                float(self.config.w_ortho) * p_out["ortho_penalty"]
                + float(self.config.w_irm) * p_out["irm_penalty"]
                + w_util * u_loss
            )

        return {
            "h_transported": h_transported.to(dtype=orig_dt),
            "h_inv": p_out["h_inv"].to(dtype=orig_dt),
            "h_spur": p_out["h_spur"].to(dtype=orig_dt),
            "h_gauge": h_gauge.to(dtype=orig_dt),
            "h_delta": h_delta.to(dtype=orig_dt),
            "delta_alpha": delta_alpha.to(dtype=orig_dt),
            "delta_quantiles": delta_quantiles.to(dtype=orig_dt),
            "gauge_aux_loss": aux_loss.to(dtype=orig_dt),
            "ortho_penalty": p_out["ortho_penalty"].to(dtype=orig_dt),
            "irm_penalty": p_out["irm_penalty"].to(dtype=orig_dt),
            "utility_loss": u_loss.to(dtype=orig_dt),
            "net_ir": u_out["net_ir"].to(dtype=orig_dt),
            "smooth_cvar": u_out["smooth_cvar"].to(dtype=orig_dt),
            "noise_entropy_loss": u_out["noise_entropy_loss"].to(dtype=orig_dt),
            "portfolio_gross": u_out["portfolio_gross"].to(dtype=orig_dt),
            "invariant_energy_frac": p_out["invariant_energy_frac"].to(dtype=orig_dt),
            "adapt_delta_norm": a_out["delta_w_fro_norm"].to(dtype=orig_dt),
            "metric_condition_proxy": t_diag["metric_condition_proxy"].to(dtype=orig_dt),
            "metric_step_count": t_diag["metric_step_count"].to(dtype=orig_dt),
        }

    def forward_sequence(
        self,
        latents: Sequence[Tensor],
        *,
        valid_masks: Sequence[Tensor | None] | None = None,
        matured_targets: Sequence[Tensor | None] | None = None,
        reset_first: bool = True,
    ) -> list[dict[str, Tensor]]:
        """Strictly causal sequential rollout matching online session-by-session `0.0` exact."""
        if reset_first:
            self.reset_memory()
        outputs: list[dict[str, Tensor]] = []
        for idx, h_t in enumerate(latents):
            vm = valid_masks[idx] if valid_masks is not None else None
            out_t = self.forward(h_t, valid_mask=vm, update_traces=True)
            outputs.append(out_t)
            if matured_targets is not None and matured_targets[idx] is not None:
                self.step_matured(
                    out_t["h_gauge"].detach(),
                    matured_targets[idx],  # type: ignore[arg-type]
                    matured_preds=out_t["delta_alpha"].detach(),
                    valid_mask=vm,
                )
        return outputs


# =============================================================================
# Pillar 5: Universal Drop-In Wrapper Across ALL 5 Official Families (F1..F5)
# =============================================================================


def _infer_base_model_dims(base_model: nn.Module) -> tuple[int, int, int, Literal["US", "CN"]]:
    """Infer `(hidden_dim, n_horizons, n_quantiles, market)` from any F1..F5 model."""
    hidden_dim = 128
    n_horizons = 6
    n_quantiles = 9
    market: Literal["US", "CN"] = "US"

    for cfg_obj in (
        getattr(base_model, "config", None),
        getattr(getattr(base_model, "core", None), "config", None),
    ):
        if cfg_obj is None:
            continue
        hd = getattr(cfg_obj, "hidden_dim", None)
        if isinstance(hd, int) and hd >= 4:
            hidden_dim = hd
        horizons = getattr(cfg_obj, "horizons", None)
        if horizons is not None and len(horizons) >= 1:
            n_horizons = len(horizons)
        quantiles = getattr(cfg_obj, "quantiles", None)
        if quantiles is not None and len(quantiles) >= 1:
            n_quantiles = len(quantiles)
        mkt = getattr(cfg_obj, "market", None)
        if mkt in VALID_MARKETS:
            market = mkt
        return hidden_dim, n_horizons, n_quantiles, market

    hd_attr = getattr(base_model, "hidden_dim", None)
    if isinstance(hd_attr, int) and hd_attr >= 4:
        hidden_dim = hd_attr
    return hidden_dim, n_horizons, n_quantiles, market


class RiemannianGaugeFamilyWrapper(nn.Module):
    """Non-invasive Wave-8D wrapper adding Causal Riemannian Gauge Equivariance to F1..F5.

    Supports ALL 5 Official Families (`F1_gauge`, `F2_gauge`, `F3_gauge`, `F4_gauge`,
    `F5_apex_gauge`) without mutating any base family file:
      - `enabled=False` -> 100% bit-for-bit identical to untouched `base_model`.
      - `enabled=True` -> preserves exact base output dict schema (`pred_return`, `alpha`,
        non-crossing `quantiles`, `final_hidden`, `state`, `diagnostics`) plus adds
        `gauge_aux_loss`, `gauge_invariant_frac`, `gauge_adapt_norm`, `gauge_utility_loss`,
        `gauge_net_ir`, and `gauge_metric_cond`.
      - Near-zero residual gate init (`tanh(raw_out_gate) ~ 0.02`) starts smoothly on the
        base champion manifold with 100% live step-0 gradients across all wrapper parameters.
      - Full lifecycle delegation: `reset_memory`, `step_matured` (delegates to base AND runs
        `CausalNaturalTangentAdaptation` + `env_fast/env_slow` updates!), `detach_state`,
        `reset_grpo_loto_prior`, and `base_config`.
    """

    def __init__(
        self,
        base_model: nn.Module,
        family_name: str,
        config: RiemannianGaugeConfig,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.family_name = resolve_gauge_family_name(family_name)
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.n_horizons = int(config.n_horizons)
        self.n_quantiles = int(config.n_quantiles)
        self.enabled = bool(config.enabled)

        self.gauge_op = CausalRiemannianGaugeOperator(config)
        self.raw_out_gate = nn.Parameter(
            torch.full((1,), _inv_tanh(config.residual_gate_init), dtype=torch.float32)
        )

    @property
    def base_config(self) -> Any:
        """Expose underlying `base_model.config` (if defined) without shadowing wrapper config."""
        return getattr(self.base_model, "config", None)

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable Wave-8D Riemannian gauge operator (bit-for-bit base when False)."""
        self.enabled = bool(enabled)

    def reset_memory(self) -> None:
        """Reset Wave-8D causal traces AND delegate memory reset cleanly to `self.base_model`."""
        self.gauge_op.reset_memory()
        reset_fn = getattr(self.base_model, "reset_memory", None)
        if callable(reset_fn):
            reset_fn()
            return
        for sub in self.base_model.modules():
            if sub is self.base_model:
                continue
            sub_reset = getattr(sub, "reset_memory", None)
            if callable(sub_reset):
                sub_reset()

    def _delegate_base_step_matured(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate `step_matured` safely to `base_model`, filtering kwargs to its signature."""
        step_fn = getattr(self.base_model, "step_matured", None)
        if not callable(step_fn):
            if "state" in kwargs:
                return kwargs["state"]
            return args[0] if args else None

        try:
            sig = inspect.signature(step_fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if has_var_kw:
                filtered_kw = kwargs
            else:
                accepted = set(sig.parameters.keys())
                filtered_kw = {k: v for k, v in kwargs.items() if k in accepted}
            return step_fn(*args, **filtered_kw)
        except (TypeError, ValueError):
            return step_fn(*args, **kwargs)

    def step_matured(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate matured `< t` TTT to `base_model` AND execute KL-bounded tangent adaptation."""
        state_in = kwargs.get("state") if "state" in kwargs else (args[0] if args else None)
        matured_targets = kwargs.get("matured_targets")
        matured_preds = kwargs.get("matured_preds")
        matured_valid = kwargs.get("valid_mask")

        st_out = self._delegate_base_step_matured(*args, **kwargs)

        if self.enabled and isinstance(matured_targets, Tensor):
            last_tangent = (
                state_in.get("gauge_last_tangent") if isinstance(state_in, Mapping) else None
            )
            last_valid = state_in.get("gauge_last_valid") if isinstance(state_in, Mapping) else None
            if isinstance(last_tangent, Tensor) and int(last_tangent.shape[0]) == int(
                matured_targets.shape[0]
            ):
                adapt_diag = self.gauge_op.step_matured(
                    last_tangent,
                    matured_targets,
                    matured_preds=matured_preds if isinstance(matured_preds, Tensor) else None,
                    valid_mask=matured_valid if isinstance(matured_valid, Tensor) else last_valid,
                )
                if isinstance(st_out, dict):
                    st_out = dict(st_out)
                    st_out["gauge_last_adapt_kl"] = adapt_diag["step_kl"]
                    st_out["gauge_last_delta_norm"] = adapt_diag["delta_w_fro_norm"]
        return st_out

    def detach_state(self, state: Any) -> Any:
        """Delegate BPTT state detachment cleanly to `self.base_model` and detach gauge tensors."""
        detach_fn = getattr(self.base_model, "detach_state", None)
        detached = detach_fn(state) if callable(detach_fn) else state
        return self._recursive_detach(detached)

    def _recursive_detach(self, obj: Any) -> Any:
        if isinstance(obj, Tensor):
            return obj.detach()
        if isinstance(obj, dict):
            return {k: self._recursive_detach(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return tuple(self._recursive_detach(v) for v in obj)
        if isinstance(obj, list):
            return [self._recursive_detach(v) for v in obj]
        return obj

    def reset_grpo_loto_prior(self) -> None:
        """Delegate GRPO-LOTO prior reset cleanly to `self.base_model` when present."""
        reset_fn = getattr(self.base_model, "reset_grpo_loto_prior", None)
        if callable(reset_fn):
            reset_fn()

    def forward(
        self,
        batch: Mapping[str, Tensor],
        state: dict[str, object] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Forward pass preserving exact F1..F5 output schema + Wave-8D gauge diagnostics."""
        if not self.enabled:
            if state is not None or args or kwargs:
                return self.base_model(batch, state, *args, **kwargs)
            return self.base_model(batch)

        if state is not None or args or kwargs:
            base_out = self.base_model(batch, state, *args, **kwargs)
        else:
            base_out = self.base_model(batch)

        if not isinstance(base_out, Mapping):
            raise TypeError(
                f"Expected base_model to return a dict/Mapping, got {type(base_out).__name__}"
            )

        out: dict[str, Any] = dict(base_out)
        h_final_raw = out.get("final_hidden")
        if not isinstance(h_final_raw, Tensor):
            raise RuntimeError(
                f"base_model ({type(self.base_model).__name__}) did not return 'final_hidden'."
            )

        dt = _master_dtype(h_final_raw)
        dev = h_final_raw.device

        with _no_autocast(dev):
            h_final = _sanitize(h_final_raw.to(dtype=dt))
            valid_row = torch.isfinite(h_final_raw).all(dim=-1)

            base_alpha_ref: Tensor | None = None
            if isinstance(out.get("alpha"), Tensor):
                base_alpha_ref = _sanitize(out["alpha"].to(dtype=dt))
            elif isinstance(out.get("pred_return"), Tensor):
                base_alpha_ref = _sanitize(out["pred_return"].to(dtype=dt))

            target_returns = batch.get("target_returns") if isinstance(batch, Mapping) else None
            realized_vol = batch.get("realized_vol") if isinstance(batch, Mapping) else None
            adv_usd = batch.get("adv_usd") if isinstance(batch, Mapping) else None
            raw_prev_w = state.get("gauge_prev_weights") if isinstance(state, Mapping) else None
            prev_weights = raw_prev_w if isinstance(raw_prev_w, Tensor) else None

            g_out = self.gauge_op(
                h_final,
                valid_mask=valid_row,
                base_alpha=base_alpha_ref,
                target_returns=target_returns if isinstance(target_returns, Tensor) else None,
                prev_weights=prev_weights,
                realized_vol=realized_vol if isinstance(realized_vol, Tensor) else None,
                adv_usd=adv_usd if isinstance(adv_usd, Tensor) else None,
                update_traces=True,
            )

            gate = torch.tanh(self.raw_out_gate.to(device=dev, dtype=dt))
            h_refined = h_final + gate * g_out["h_delta"]
            out["final_hidden"] = h_refined

            delta_alpha = g_out["delta_alpha"]
            delta_q = g_out["delta_quantiles"]

            if isinstance(out.get("alpha"), Tensor):
                a_base = _sanitize(out["alpha"].to(dtype=dt))
                h_a = int(a_base.shape[-1])
                out["alpha"] = a_base + gate * delta_alpha[:, :h_a]

            if isinstance(out.get("pred_return"), Tensor):
                p_base = _sanitize(out["pred_return"].to(dtype=dt))
                h_p = int(p_base.shape[-1])
                out["pred_return"] = p_base + gate * delta_alpha[:, :h_p]

            if isinstance(out.get("quantiles"), Tensor):
                q_base = _sanitize(out["quantiles"].to(dtype=dt))
                h_q = int(q_base.shape[-2])
                q_n = int(q_base.shape[-1])
                q_shift = delta_alpha[:, :h_q].unsqueeze(-1) + 0.25 * delta_q[:, :h_q, :q_n]
                q_new = q_base + gate * q_shift
                out["quantiles"] = torch.cummax(q_new, dim=-1).values

            # Store detached canonical tangent latent in state dict for causal step_matured(< t)
            st_next = dict(out["state"]) if isinstance(out.get("state"), Mapping) else {}
            st_next["gauge_last_tangent"] = g_out["h_gauge"].detach()
            st_next["gauge_last_valid"] = valid_row.detach()
            out["state"] = st_next

            out["gauge_aux_loss"] = g_out["gauge_aux_loss"]
            out["gauge_invariant_frac"] = g_out["invariant_energy_frac"]
            out["gauge_adapt_norm"] = g_out["adapt_delta_norm"]
            out["gauge_utility_loss"] = g_out["utility_loss"]
            out["gauge_net_ir"] = g_out["net_ir"]
            out["gauge_metric_cond"] = g_out["metric_condition_proxy"]

            diag = dict(out["diagnostics"]) if isinstance(out.get("diagnostics"), Mapping) else {}
            diag["gauge_family"] = self.family_name
            diag["gauge_market"] = self.config.market
            diag["gauge_metric_rank"] = self.gauge_op.transport.rank
            diag["gauge_ortho_penalty"] = g_out["ortho_penalty"]
            diag["gauge_irm_penalty"] = g_out["irm_penalty"]
            diag["gauge_smooth_cvar"] = g_out["smooth_cvar"]
            diag["gauge_noise_entropy_loss"] = g_out["noise_entropy_loss"]
            diag["gauge_portfolio_gross"] = g_out["portfolio_gross"]
            diag["gauge_metric_step_count"] = g_out["metric_step_count"]
            diag["gauge_enabled"] = True
            out["diagnostics"] = diag

            return out


def wrap_family_with_riemannian_gauge(
    base_model: nn.Module,
    family_name: str,
    config: RiemannianGaugeConfig | None = None,
) -> RiemannianGaugeFamilyWrapper:
    """Wrap ANY official F1..F5 model with Wave-8D Causal Riemannian Gauge Equivariance.

    Automatically aligns `(hidden_dim, n_horizons, n_quantiles, market)` to `base_model`,
    validates FM-8 market isolation & `gross_floor >= 0.65`, and places all newly created
    wrapper parameters and `*_traces` buffers on the same device as `base_model`.
    """
    resolved_family = resolve_gauge_family_name(family_name)
    inferred_d, inferred_h, inferred_q, inferred_mkt = _infer_base_model_dims(base_model)

    if config is None:
        resolved_cfg = RiemannianGaugeConfig(
            hidden_dim=inferred_d,
            metric_rank=min(12, inferred_d),
            n_horizons=inferred_h,
            n_quantiles=inferred_q,
            market=inferred_mkt,
        )
    else:
        if not isinstance(config, RiemannianGaugeConfig):
            got = type(config).__name__
            raise TypeError(f"config must be RiemannianGaugeConfig or None, got {got}")
        eff_d = inferred_d if config.hidden_dim != inferred_d else config.hidden_dim
        eff_r = min(config.metric_rank, eff_d)
        eff_inv = (
            min(config.inv_subspace_dim, eff_d - 1) if config.inv_subspace_dim is not None else None
        )
        resolved_cfg = replace(
            config,
            hidden_dim=eff_d,
            metric_rank=eff_r,
            inv_subspace_dim=eff_inv,
            n_horizons=inferred_h if config.n_horizons != inferred_h else config.n_horizons,
            n_quantiles=inferred_q if config.n_quantiles != inferred_q else config.n_quantiles,
        )

    wrapper = RiemannianGaugeFamilyWrapper(base_model, resolved_family, resolved_cfg)
    first_param = next(base_model.parameters(), None)
    if first_param is not None:
        wrapper.gauge_op.to(device=first_param.device)
        wrapper.raw_out_gate.data = wrapper.raw_out_gate.data.to(device=first_param.device)
    return wrapper
