"""Wave-7F: Beyond-SOTA Noise-Aware Birkhoff-AttnRes Recurrent Depth Across ALL 5 Families.

Pure Deep Learning, 0% extra neuro, strict IEEE `FP32` (`FP64`-gradcheck safe), `O(N)` up to
`N = 6,000+`, zero-host-sync, zero-`cuSOLVER`-sync, `torch.compile`-friendly intermediate depth
and adaptive looped-thinking architecture wrapping ALL 5 official MARS-TITAN families
(`F1_interloop`, `F2_interloop`, `F3_interloop`, `F4_interloop`, `F5_apex_interloop`) without
mutating a single line of any base family model file.

Synthesizes and advances 2025-2026 frontier research — Moonshot/Kimi AttnRes (2026), DeepSeek
mHC Birkhoff-Polytope Hyper-Connections (2025/2026), Google DCA (ICML 2025), DeepMind/Mila MoR,
UMD Huginn (Prelude -> Recurrent -> Coda), ByteDance Ouro/LoopLM (entropy-regularized depth
exit), and Meta Coconut (continuous latent superposition) — into a finance-native breakthrough:

  1. `IntermediateDepthAggregator` (Birkhoff-Constrained AttnRes):
     RMS-normed per-asset causal Query-Key depth attention (AttnRes) over intermediate states
     `[h^(1), ..., h^(L)]` captured via lightweight forward hooks on ANY F1..F5 backbone, fused
     with 3-step Sinkhorn-Knopp doubly-stochastic Birkhoff polytope mixing (`mHC`) over 4 parallel
     depth streams (anchor, early microstructure, full AttnRes, deep regime) -> non-expansive
     spectral norm `<= 1`, zero information dilution, zero gradient explosion (`O(N * L * D)`).
  2. `DeltaOrthogonalLoopStep` & `IntermediateLatentLoopCell` (Noise-Aware Ouro/MoR + Coconut
     Superposition + Depth-muP `1/sqrt(K)`, `1 <= K <= 3`, hard-capped `<= 3` per Chapter 14):
     - Unlike NLP where high entropy implies deeper thinking, in noisy finance high isotropic
       entropy often signals pure Brownian noise! Conditions the Ouro entropy-regularized soft
       halting gate on **causal high-SNR complexity MINUS causal noise energy** (exact Parseval
       Haar coherent-signal vs high-frequency jitter separation + competing `+/-` Coconut
       superposition conflict) so complex HIGH-SNR assets iterate deeply (`K=2..3`) while
       pure-noise and trivial assets early-exit at step 1 without hallucinating alpha.
     - Weight-tied SwiGLU dual-polarity Coconut superposition step with Gram-Schmidt orthogonal
       delta projection against both `z_k` and `delta_{k-1}` + `O(N * D^2)` zero-sync Linear CKA
       (`compute_linear_cka_zero_sync`) diversity regularization (`lCKA < 0.96`).
  3. `IntermediateDeepSupervisionLoss` (Huginn Coda-Lens Deep Supervision):
     Shared lightweight Huginn Coda-Lens applied at every intermediate step with strictly
     monotonic depth weights (`w_1 < ... < w_M`, `sum w_m = 1`) over alpha Huber + `O(N)`
     cross-sectional rank/IC + non-crossing quantile CRPS pinball losses.
  4. `IntermediateLoopFamilyWrapper` & `wrap_family_with_interloop`:
     Uniform drop-in wrapper across ALL 5 families exposing exact base output dict schema plus
     `interloop_aux_loss`, `interloop_mean_depth`, `interloop_lcka`, `interloop_depth_weights`,
     near-zero residual gate init (smooth start on base manifold + 100% live step-0 grads), and
     100% bit-for-bit untouched base outputs when disabled (`enabled=False`).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "INTERLOOP_FAMILY_ALIASES",
    "INTERLOOP_FAMILY_PRESETS",
    "INTERLOOP_FAMILY_VARIANTS",
    "INTERLOOP_V2PLUS_FAMILY_PRESETS",
    "MAX_INTERLOOP_STEPS",
    "DeltaOrthogonalLoopStep",
    "IntermediateDeepSupervisionLoss",
    "IntermediateDepthAggregator",
    "IntermediateDepthComputeConfig",
    "IntermediateLatentLoopCell",
    "IntermediateLoopFamilyWrapper",
    "compute_linear_cka_zero_sync",
    "get_interloop_family_preset",
    "get_interloop_v2plus_family_preset",
    "resolve_interloop_family_name",
    "sinkhorn_birkhoff_project",
    "wrap_family_with_interloop",
]

MAX_INTERLOOP_STEPS: int = 3

INTERLOOP_FAMILY_VARIANTS: tuple[str, ...] = (
    "F1_interloop",
    "F2_interloop",
    "F3_interloop",
    "F4_interloop",
    "F5_apex_interloop",
)

# Wave-7F v2 empirical GPU calibration presets (from 40-run US_2013 & CN_2013 ablation #649):
#   - F5_apex_interloop & F4_interloop: preserve winning K=3 configuration.
#   - F3_interloop (mmarrs_titan): default max_loops=1 (pure Birkhoff-AttnRes cross-depth
#     aggregation over F3's own internal PC-TRM loops without stacking total loops > 3!).
#   - F2_interloop (holographic_brain): preserve FHRR complex-pair holographic phase norm +
#     conservative residual gate (residual_scale_init=0.05) protecting US geometry while keeping
#     the +30% CN IC boost!
INTERLOOP_FAMILY_PRESETS: dict[str, dict[str, Any]] = {
    "F1_interloop": dict(
        max_loops=3,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
    ),
    "F2_interloop": dict(
        max_loops=3,
        preserve_phase_norm=True,
        residual_gate_init=0.02,
        residual_scale_init=0.05,
    ),
    "F3_interloop": dict(
        max_loops=1,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
    ),
    "F4_interloop": dict(
        max_loops=3,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
    ),
    "F5_apex_interloop": dict(
        max_loops=3,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
    ),
}

INTERLOOP_FAMILY_ALIASES: dict[str, str] = {
    "F1": "F1_interloop",
    "f1": "F1_interloop",
    "F1_super_champ": "F1_interloop",
    "F1_interloop": "F1_interloop",
    "titans_original": "F1_interloop",
    "F2": "F2_interloop",
    "f2": "F2_interloop",
    "F2_super_champ": "F2_interloop",
    "F2_holonic_multiscale": "F2_interloop",
    "F2_interloop": "F2_interloop",
    "holographic_brain": "F2_interloop",
    "F3": "F3_interloop",
    "f3": "F3_interloop",
    "F3_super_champ": "F3_interloop",
    "F3_interloop": "F3_interloop",
    "mmarrs_titan": "F3_interloop",
    "F4": "F4_interloop",
    "f4": "F4_interloop",
    "F4_super_champ": "F4_interloop",
    "F4_arsenal32": "F4_interloop",
    "F4_interloop": "F4_interloop",
    "titans_cognitive_core": "F4_interloop",
    "F5": "F5_apex_interloop",
    "f5": "F5_apex_interloop",
    "F5_super_champ": "F5_apex_interloop",
    "F5_apex_agentic": "F5_apex_interloop",
    "F5_apex_holonic": "F5_apex_interloop",
    "F5_apex_arsenal32": "F5_apex_interloop",
    "F5_apex_noise_disentangled": "F5_apex_interloop",
    "F5_apex_ultimate_sota": "F5_apex_interloop",
    "F5_interloop": "F5_apex_interloop",
    "F5_apex_interloop": "F5_apex_interloop",
    "3MEM_M8": "3MEM_M8_interloop",
    "3mem_m8": "3MEM_M8_interloop",
    "3MEM_M8_super_crown": "3MEM_M8_interloop",
    "3MEM_M8_interloop": "3MEM_M8_interloop",
}

# Wave-11 InterLoop v2+ family presets (blueprint §1.2–1.3):
#   - Huginn concatenated Prelude-Core adapter + sandwich RMSNorm (`use_huginn_concat_adapter=True`)
#   - CompleteP `K^{-1}` residual damping (`depth_scale_alpha=1.0`) + TBPTT (`tbptt_grad_steps<=2`)
#   - 6-step Sinkhorn Birkhoff-polytope projection + non-negative mHC post-scale readout
#   - Ouro uniform prior + Stage-II detached marginal-gain halting supervision
INTERLOOP_V2PLUS_FAMILY_PRESETS: dict[str, dict[str, Any]] = {
    "F1_interloop": dict(
        max_loops=3,
        tbptt_grad_steps=2,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        use_huginn_concat_adapter=True,
        prior_kind="uniform",
        marginal_gain_weight=0.05,
        use_nonneg_mhc_readout=True,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
    ),
    "F2_interloop": dict(
        max_loops=3,
        tbptt_grad_steps=2,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        use_huginn_concat_adapter=True,
        prior_kind="uniform",
        marginal_gain_weight=0.05,
        use_nonneg_mhc_readout=True,
        preserve_phase_norm=True,
        residual_gate_init=0.02,
        residual_scale_init=0.05,
    ),
    "F3_interloop": dict(
        max_loops=1,
        tbptt_grad_steps=1,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        use_huginn_concat_adapter=True,
        prior_kind="uniform",
        marginal_gain_weight=0.05,
        use_nonneg_mhc_readout=True,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
    ),
    "F4_interloop": dict(
        max_loops=3,
        tbptt_grad_steps=2,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        use_huginn_concat_adapter=True,
        prior_kind="uniform",
        marginal_gain_weight=0.05,
        use_nonneg_mhc_readout=True,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
    ),
    "F5_apex_interloop": dict(
        max_loops=3,
        tbptt_grad_steps=2,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        use_huginn_concat_adapter=True,
        prior_kind="uniform",
        marginal_gain_weight=0.05,
        use_nonneg_mhc_readout=True,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
    ),
    "3MEM_M8_interloop": dict(
        max_loops=1,
        tbptt_grad_steps=1,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        use_huginn_concat_adapter=True,
        prior_kind="uniform",
        marginal_gain_weight=0.05,
        use_nonneg_mhc_readout=True,
        preserve_phase_norm=True,
        residual_gate_init=0.02,
        residual_scale_init=0.08,
    ),
}

# Ordered stage names across all 5 families (early microstructure -> cross-sectional -> deep).
_PREFERRED_TAP_SUFFIXES: tuple[str, ...] = (
    "enc_prices",
    "fusion_proj",
    "fusion_norm",
    "mm_frontier_adapter",
    "neuromod_memory",
    "hypergraph",
    "holographic_3l",
    "dendritic",
    "lateral_inhibition",
    "hrr_hopfield",
    "three_factor_plasticity",
    "replay_memory",
    "moe_trunk",
    "ortho_factor_basis",
    "recursive_core",
    "pc_cycle",
    "cognitive_core",
    "agentic_tools",
)

_EXCLUDED_TAP_TOKENS: tuple[str, ...] = (
    "head",
    "verifier",
    "ttc_verifier",
    "loop_simplex",
    "target_encoder",
    "regime_proj",
)


# =============================================================================
# Strict FP32 / Zero-Sync / Zero-`torch.tensor()` Math Utilities
# =============================================================================


def _master_dtype(x: Tensor) -> torch.dtype:
    """Promote BF16/FP16 to FP32 while preserving FP64 for numerical gradchecks."""
    return torch.float64 if x.dtype == torch.float64 else torch.float32


@contextlib.contextmanager
def _no_autocast(device: torch.device):
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


def _sanitize(x: Tensor, fill: float = 0.0, clip: float | None = None) -> Tensor:
    """IEEE-754 finite pre-masking preventing NaN/Inf leak in forward and backward."""
    out = torch.where(torch.isfinite(x), x, torch.full_like(x, float(fill)))
    if clip is not None:
        c = float(clip)
        out = out.clamp(-c, c)
    return out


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


def _check_finite_float(name: str, val: float) -> float:
    """Reject booleans, NaN, and +/-Inf in float config parameters."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite (got {val!r})")
    return fv


def _phase_norm_preserving_residual(
    h_base: Tensor,
    delta: Tensor,
    *,
    eps: float = 1e-6,
) -> Tensor:
    """Apply `h_base + delta` while preserving per-pair 2D complex phase norms (F2 FHRR safe).

    Projects each 2D complex pair `(re_p, im_p)` of `h_base + delta` onto the exact radius
    `r_p = ||(re_base_p, im_base_p)||_2` with `amax` pre-scaling so finite inputs up to `1e35`
    never overflow `FP32_MAX` into `Inf / Inf = NaN`.
    """
    d = h_base.shape[-1]
    n_pairs = d // 2
    if n_pairs == 0:
        return h_base + delta
    b_even = h_base[..., : 2 * n_pairs].reshape(*h_base.shape[:-1], n_pairs, 2)
    c_even = _sanitize(h_base + delta)[..., : 2 * n_pairs].reshape(*h_base.shape[:-1], n_pairs, 2)
    pair_scale = torch.maximum(b_even.abs(), c_even.abs()).amax(dim=-1, keepdim=True).clamp(min=1.0)
    bs = b_even / pair_scale
    cs = c_even / pair_scale
    r_base_sq = (bs * bs).sum(dim=-1, keepdim=True)
    r_cand_sq = (cs * cs).sum(dim=-1, keepdim=True)
    eps_s = float(eps) / pair_scale
    eps_sq = eps_s * eps_s
    r_base = torch.sqrt(r_base_sq + eps_sq)
    r_cand = torch.sqrt(r_cand_sq + eps_sq)
    active = r_base_sq / (r_base_sq + eps_sq)
    proj_even = c_even * (r_base / r_cand) * active + b_even * (1.0 - active)
    out_even = proj_even.reshape(*h_base.shape[:-1], 2 * n_pairs)
    if 2 * n_pairs < d:
        tail = h_base[..., 2 * n_pairs :] + delta[..., 2 * n_pairs :]
        return torch.cat((out_even, tail), dim=-1)
    return out_even


def resolve_interloop_family_name(family_name: str) -> str:
    """Resolve any F1..F5 family/variant alias into canonical `F*_interloop` tag."""
    key = str(family_name).strip()
    if key in INTERLOOP_FAMILY_ALIASES:
        return INTERLOOP_FAMILY_ALIASES[key]
    low = key.lower()
    if low.startswith("f1") or "titans_original" in low:
        return "F1_interloop"
    if low.startswith("f2") or "holographic" in low or "holonic" in low:
        return "F2_interloop"
    if low.startswith("f3") or "mmarrs" in low:
        return "F3_interloop"
    if low.startswith("f4") or "cognitive" in low or "arsenal" in low:
        return "F4_interloop"
    if low.startswith("f5") or "apex" in low:
        return "F5_apex_interloop"
    if "3mem" in low or "three_memory" in low:
        return "3MEM_M8_interloop"
    raise ValueError(
        f"Unsupported family_name={family_name!r}; expected one of {INTERLOOP_FAMILY_VARIANTS} "
        "or an official F1..F5 / 3MEM_M8 family/variant identifier."
    )


def sinkhorn_birkhoff_project(
    log_affinity: Tensor,
    *,
    n_iters: int = 3,
    eps: float = 1e-6,
) -> Tensor:
    """Project `[..., S, S]` logits onto the doubly-stochastic Birkhoff polytope via Sinkhorn.

    Guarantees non-negative entries, row/column sums `-> 1`, and spectral norm `<= 1`
    (DeepSeek mHC Birkhoff-von Neumann constraint) with zero host syncs and zero `cuSOLVER`.
    """
    dtype = _master_dtype(log_affinity)
    with _no_autocast(log_affinity.device):
        shifted = _sanitize(log_affinity.to(dtype), clip=10.0)
        shifted = shifted - shifted.amax(dim=-1, keepdim=True)
        mat = torch.exp(shifted.clamp(-12.0, 0.0))
        for _ in range(int(n_iters)):
            mat = mat / mat.sum(dim=-1, keepdim=True).clamp(min=float(eps))
            mat = mat / mat.sum(dim=-2, keepdim=True).clamp(min=float(eps))
        return mat


class _RMSNormFP32(nn.Module):
    """Strict-FP32 RMSNorm safe for N=0/1, NaN/Inf, and `1e20+` large finite tensors."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        dtype = _master_dtype(x)
        if x.is_cuda and x.numel() > 0:
            from .blackwell_fp32_kernels_v2 import fused_rmsnorm_fp32

            return fused_rmsnorm_fp32(
                x.to(dtype),
                self.weight.to(device=x.device, dtype=dtype),
                eps=self.eps,
                use_triton=True,
            )
        xf = _sanitize(x.to(dtype))
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        xs = xf / scale
        eps_s = (self.eps / scale) / scale
        rms = torch.rsqrt((xs * xs).mean(dim=-1, keepdim=True) + eps_s)
        return xs * rms * self.weight.to(dtype)


def compute_linear_cka_zero_sync(
    x: Tensor,
    y: Tensor,
    *,
    valid_mask: Tensor | None = None,
    eps: float = 1e-6,
) -> Tensor:
    """Exact `O(N * D^2)` zero-sync Linear CKA between `[N, D]` representations (0 `N x N` mats).

    Uses the exact Frobenius identity:
        `HSIC_lin(X, Y) = ||(X_c^T Y_c) / N||_F^2`,
        `lCKA(X, Y) = HSIC_lin(X, Y) / sqrt(HSIC_lin(X, X) * HSIC_lin(Y, Y) + eps^2)`.

    Branchless for `N = 0` and `N = 1` (returns exact finite `0.0` with zero NaN grads).
    """
    dtype = _master_dtype(x)
    with _no_autocast(x.device):
        xf = _sanitize(x.to(dtype))
        yf = _sanitize(y.to(dtype))
        if valid_mask is None:
            w = torch.isfinite(x).all(dim=-1, keepdim=True) & torch.isfinite(y).all(
                dim=-1, keepdim=True
            )
            wf = w.to(dtype)
        else:
            vm = valid_mask.to(device=x.device, dtype=dtype)
            wf = vm.unsqueeze(-1) if vm.ndim == 1 else vm
            wf = _sanitize(wf).clamp(0.0, 1.0)

        n_eff = wf.sum().clamp(min=1.0)
        mx = (xf * wf).sum(dim=0, keepdim=True) / n_eff
        my = (yf * wf).sum(dim=0, keepdim=True) / n_eff
        xc = (xf - mx) * wf
        yc = (yf - my) * wf

        # Scale-invariant max pre-scaling prevents FP32_MAX overflow on 1e20+ finite inputs!
        if x.shape[0] > 0:
            sx = xc.abs().amax().clamp(min=1.0)
            sy = yc.abs().amax().clamp(min=1.0)
        else:
            sx = torch.ones((), device=x.device, dtype=dtype)
            sy = torch.ones((), device=x.device, dtype=dtype)
        xc_s = xc / sx
        yc_s = yc / sy

        c_xy = (xc_s.transpose(0, 1) @ yc_s) / n_eff
        c_xx = (xc_s.transpose(0, 1) @ xc_s) / n_eff
        c_yy = (yc_s.transpose(0, 1) @ yc_s) / n_eff

        hsic_xy = (c_xy * c_xy).sum()
        hsic_xx = (c_xx * c_xx).sum()
        hsic_yy = (c_yy * c_yy).sum()

        denom = torch.sqrt((hsic_xx * hsic_yy).clamp(min=0.0) + float(eps) * float(eps))
        return (hsic_xy / denom).clamp(0.0, 1.0)


# =============================================================================
# Configuration (Hard-Capped K <= 3 per Chapter 14 Inverted-U Law)
# =============================================================================


@dataclass(frozen=True)
class IntermediateDepthComputeConfig:
    """Configuration for Wave-7F / Wave-11 `InterLoop v2+` Birkhoff-AttnRes Recurrent Depth."""

    hidden_dim: int = 128
    max_loops: int = 3
    max_depth_taps: int = 6
    n_birkhoff_streams: int = 4
    birkhoff_sinkhorn_iters: int = 3
    n_horizons: int = 6
    n_quantiles: int = 9
    attn_dim: int | None = None
    bottleneck_ratio: float = 0.5
    depth_mup_scale: bool = True
    depth_scale_alpha: float = 0.5
    tbptt_grad_steps: int | None = None
    use_huginn_concat_adapter: bool = False
    use_nonneg_mhc_readout: bool = False
    prior_kind: Literal["geometric", "uniform"] = "geometric"
    marginal_gain_weight: float = 0.0
    marginal_gain_gamma: float = 0.005
    marginal_gain_slope: float = 50.0
    q_exit_threshold: float | None = None
    step_gain_init: float = 0.85
    residual_gate_init: float = 0.02
    residual_scale_init: float | None = None
    preserve_phase_norm: bool = False
    lcka_target: float = 0.90
    ponder_prior_p: float = 0.45
    ouro_entropy_weight: float = 0.01
    halt_temp: float = 1.0
    w_lcka: float = 0.05
    w_ponder: float = 0.02
    w_ortho: float = 0.05
    w_deep_sup: float = 0.15
    deep_sup_alpha_weight: float = 1.0
    deep_sup_rank_weight: float = 0.5
    deep_sup_crps_weight: float = 0.5
    deep_sup_power: float = 1.5
    enabled: bool = True
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if not isinstance(self.max_loops, int) or isinstance(self.max_loops, bool):
            raise ValueError(f"max_loops must be an int, got {self.max_loops!r}")
        if not (1 <= self.max_loops <= MAX_INTERLOOP_STEPS):
            raise ValueError(
                f"max_loops={self.max_loops} violates Chapter 14 inverted-U law: "
                f"must satisfy 1 <= max_loops <= {MAX_INTERLOOP_STEPS}."
            )
        if not isinstance(self.hidden_dim, int) or self.hidden_dim < 4:
            raise ValueError(f"hidden_dim must be int >= 4, got {self.hidden_dim!r}")
        if not isinstance(self.max_depth_taps, int) or self.max_depth_taps < 1:
            raise ValueError(f"max_depth_taps must be int >= 1, got {self.max_depth_taps!r}")
        if not isinstance(self.n_birkhoff_streams, int) or self.n_birkhoff_streams != 4:
            raise ValueError(
                f"n_birkhoff_streams must be 4 (anchor, early, full, deep), "
                f"got {self.n_birkhoff_streams!r}"
            )
        if not isinstance(self.birkhoff_sinkhorn_iters, int) or self.birkhoff_sinkhorn_iters < 1:
            raise ValueError(
                f"birkhoff_sinkhorn_iters must be int >= 1, got {self.birkhoff_sinkhorn_iters!r}"
            )
        if not isinstance(self.n_horizons, int) or self.n_horizons < 1:
            raise ValueError(f"n_horizons must be int >= 1, got {self.n_horizons!r}")
        if not isinstance(self.n_quantiles, int) or self.n_quantiles < 1:
            raise ValueError(f"n_quantiles must be int >= 1, got {self.n_quantiles!r}")
        if self.tbptt_grad_steps is not None and (
            isinstance(self.tbptt_grad_steps, bool)
            or not isinstance(self.tbptt_grad_steps, int)
            or self.tbptt_grad_steps < 1
        ):
            raise ValueError(
                f"tbptt_grad_steps must be None or int >= 1, got {self.tbptt_grad_steps!r}"
            )
        if self.prior_kind not in ("geometric", "uniform"):
            raise ValueError(
                f"prior_kind must be 'geometric' or 'uniform', got {self.prior_kind!r}"
            )
        for fname in (
            "bottleneck_ratio",
            "depth_scale_alpha",
            "marginal_gain_weight",
            "marginal_gain_gamma",
            "marginal_gain_slope",
            "step_gain_init",
            "residual_gate_init",
            "lcka_target",
            "ponder_prior_p",
            "ouro_entropy_weight",
            "halt_temp",
            "w_lcka",
            "w_ponder",
            "w_ortho",
            "w_deep_sup",
            "deep_sup_alpha_weight",
            "deep_sup_rank_weight",
            "deep_sup_crps_weight",
            "deep_sup_power",
            "eps",
        ):
            _check_finite_float(fname, getattr(self, fname))
        if self.residual_scale_init is not None:
            _check_finite_float("residual_scale_init", self.residual_scale_init)
        if self.q_exit_threshold is not None:
            qt = _check_finite_float("q_exit_threshold", self.q_exit_threshold)
            if not (0.0 < qt <= 1.0):
                raise ValueError(
                    f"q_exit_threshold must be in (0, 1] when set, got {self.q_exit_threshold!r}"
                )
        if not (0.0 <= self.depth_scale_alpha <= 2.0):
            raise ValueError(
                f"depth_scale_alpha must be in [0, 2], got {self.depth_scale_alpha!r}"
            )
        if self.marginal_gain_weight < 0.0:
            raise ValueError(
                f"marginal_gain_weight must be >= 0, got {self.marginal_gain_weight!r}"
            )
        if self.marginal_gain_gamma < 0.0:
            raise ValueError(
                f"marginal_gain_gamma must be >= 0, got {self.marginal_gain_gamma!r}"
            )
        if self.marginal_gain_slope <= 0.0:
            raise ValueError(
                f"marginal_gain_slope must be > 0, got {self.marginal_gain_slope!r}"
            )
        if not (0.0 < self.bottleneck_ratio <= 4.0):
            raise ValueError(f"bottleneck_ratio must be in (0, 4], got {self.bottleneck_ratio!r}")
        if not (0.0 < self.lcka_target < 1.0):
            raise ValueError(f"lcka_target must be in (0, 1), got {self.lcka_target!r}")
        if not (0.01 < self.ponder_prior_p < 0.99):
            raise ValueError(f"ponder_prior_p must be in (0.01, 0.99), got {self.ponder_prior_p!r}")
        if self.halt_temp <= 0.0:
            raise ValueError(f"halt_temp must be > 0, got {self.halt_temp!r}")
        if not (0.0 <= abs(self.residual_gate_init) < 0.99):
            raise ValueError(
                f"residual_gate_init must have |val| < 0.99, got {self.residual_gate_init!r}"
            )
        if self.residual_scale_init is not None and not (
            0.0 < float(self.residual_scale_init) < 0.99
        ):
            raise ValueError(
                "residual_scale_init must be in (0, 0.99) when set, "
                f"got {self.residual_scale_init!r}"
            )
        if self.eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.eps!r}")


def get_interloop_family_preset(
    family_name: str,
    *,
    hidden_dim: int = 128,
    n_horizons: int = 6,
    n_quantiles: int = 9,
) -> IntermediateDepthComputeConfig:
    """Return Wave-7F v2 family-calibrated `IntermediateDepthComputeConfig` for F1..F5."""
    resolved = resolve_interloop_family_name(family_name)
    if resolved in INTERLOOP_FAMILY_PRESETS:
        preset = INTERLOOP_FAMILY_PRESETS[resolved]
    else:
        preset = INTERLOOP_V2PLUS_FAMILY_PRESETS[resolved]
    return IntermediateDepthComputeConfig(
        hidden_dim=int(hidden_dim),
        n_horizons=int(n_horizons),
        n_quantiles=int(n_quantiles),
        **preset,
    )


def get_interloop_v2plus_family_preset(
    family_name: str,
    *,
    hidden_dim: int = 128,
    n_horizons: int = 6,
    n_quantiles: int = 9,
    q_exit_threshold: float | None = None,
) -> IntermediateDepthComputeConfig:
    """Return Wave-11 `InterLoop v2+` preset (Huginn+CompleteP+Ouro+mHC) for F1..F5 & 3MEM_M8."""
    resolved = resolve_interloop_family_name(family_name)
    preset = dict(INTERLOOP_V2PLUS_FAMILY_PRESETS[resolved])
    if resolved == "F5_apex_interloop" and int(hidden_dim) >= 1024:
        preset["max_loops"] = 2
    if q_exit_threshold is not None:
        preset["q_exit_threshold"] = float(q_exit_threshold)
    return IntermediateDepthComputeConfig(
        hidden_dim=int(hidden_dim),
        n_horizons=int(n_horizons),
        n_quantiles=int(n_quantiles),
        **preset,
    )


# =============================================================================
# 1. IntermediateDepthAggregator (Birkhoff-Constrained AttnRes / DeepSeek mHC)
# =============================================================================


class IntermediateDepthAggregator(nn.Module):
    """Birkhoff-Constrained AttnRes aggregating intermediate layers `[h^(1), ..., h^(L)]`.

    Combines:
      - Moonshot/Kimi AttnRes: RMS-normed per-asset causal depth query-key softmax attention
        with continuous relative depth encoding `(pos, 1 - pos)`.
      - DeepSeek mHC: 3-step Sinkhorn doubly-stochastic Birkhoff-polytope mixing (`P in B_4`,
        spectral norm `<= 1`) over 4 parallel depth streams (anchor, early microstructure, full
        AttnRes, deep regime), preventing information dilution and gradient explosion (`O(N*L*D)`).
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        attn_dim: int | None = None,
        sinkhorn_iters: int = 3,
        residual_gate_init: float = 0.08,
        use_nonneg_mhc_readout: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.attn_dim = int(attn_dim) if attn_dim is not None else max(16, self.hidden_dim // 2)
        self.inv_sqrt_d = 1.0 / math.sqrt(float(self.attn_dim))
        self.n_streams = 4
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.use_nonneg_mhc_readout = bool(use_nonneg_mhc_readout)
        self.eps = float(eps)

        self.q_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.k_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.stream_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.out_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)

        self.depth_pos_proj = nn.Linear(2, self.hidden_dim, bias=True)
        # bias=False because additive constant across depth is softmax shift-invariant
        self.depth_bias_proj = nn.Linear(2, 1, bias=False)

        self.q_proj = nn.Linear(self.hidden_dim, self.attn_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.attn_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)

        # DeepSeek mHC Birkhoff-polytope mixing parameters over S=4 parallel depth streams.
        self.birkhoff_base_logits = nn.Parameter(
            torch.eye(self.n_streams, dtype=torch.float32) * 2.2
        )
        self.birkhoff_dyn_proj = nn.Linear(self.hidden_dim, self.n_streams * self.n_streams)
        self.stream_readout_logits = nn.Parameter(torch.zeros(self.n_streams, dtype=torch.float32))

        if self.use_nonneg_mhc_readout:
            init_g = min(max(abs(float(residual_gate_init)), 1e-3), 1.98)
            self.raw_depth_gate = nn.Parameter(
                torch.full((1,), _inv_sigmoid(init_g / 2.0), dtype=torch.float32)
            )
        else:
            self.raw_depth_gate = nn.Parameter(
                torch.full((1,), _inv_tanh(residual_gate_init), dtype=torch.float32)
            )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.depth_pos_proj.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.depth_pos_proj.bias)
        with torch.no_grad():
            self.depth_bias_proj.weight[0, 0] = 0.35
            self.depth_bias_proj.weight[0, 1] = -0.15
            self.stream_readout_logits.copy_(
                torch.linspace(0.1, 0.4, self.n_streams, dtype=torch.float32)
            )
        nn.init.xavier_uniform_(self.q_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.k_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.v_proj.weight, gain=0.5)
        nn.init.normal_(self.birkhoff_dyn_proj.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.birkhoff_dyn_proj.bias)

    def forward_with_birkhoff(
        self,
        states: Tensor | Sequence[Tensor],
        *,
        h_final: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run Birkhoff-Constrained AttnRes returning `(h_agg, depth_weights, birkhoff_mat)`."""
        if isinstance(states, Tensor):
            if states.ndim != 3:
                raise ValueError(f"Expected 3D [L, N, D] states tensor; got {tuple(states.shape)}")
            stack = states
        else:
            seq = list(states)
            if not seq:
                raise ValueError("states sequence must be non-empty")
            stack = torch.stack(seq, dim=0)

        anchor_raw = stack[-1] if h_final is None else h_final
        dtype = _master_dtype(anchor_raw)
        device = anchor_raw.device

        with _no_autocast(device):
            h_stack = _sanitize(stack.to(device=device, dtype=dtype))
            anchor = _sanitize(anchor_raw.to(device=device, dtype=dtype))

            n_layers = h_stack.shape[0]
            denom_l = float(max(n_layers - 1, 1))
            pos = torch.arange(n_layers, device=device, dtype=dtype) / denom_l  # [L]
            depth_coords = torch.stack((pos, 1.0 - pos), dim=-1)  # [L, 2]

            pe = F.linear(
                depth_coords,
                self.depth_pos_proj.weight.to(dtype),
                self.depth_pos_proj.bias.to(dtype),
            ).unsqueeze(1)  # [L, 1, D]
            depth_bias = F.linear(
                depth_coords,
                self.depth_bias_proj.weight.to(dtype),
            ).squeeze(-1)  # [L]

            q_in = self.q_norm(anchor)  # [N, D]
            k_in = self.k_norm(h_stack)  # [L, N, D]

            q = F.linear(q_in, self.q_proj.weight.to(dtype))  # [N, D_a]
            k = F.linear(k_in + pe, self.k_proj.weight.to(dtype))  # [L, N, D_a]
            v = F.linear(k_in, self.v_proj.weight.to(dtype))  # [L, N, D]

            # Per-asset causal AttnRes depth-attention scores: [L, N] -> [N, L]
            scores = (k * q.unsqueeze(0)).sum(dim=-1) * self.inv_sqrt_d + depth_bias.unsqueeze(1)
            scores_nl = scores.transpose(0, 1).clamp(-20.0, 20.0)
            depth_weights = F.softmax(scores_nl, dim=-1)  # [N, L]

            # Construct 4 semantic parallel depth streams:
            #   s0 = anchor (h_final)
            #   s1 = early microstructure AttnRes stream (weighted by 1 - pos)
            #   s2 = full AttnRes stream
            #   s3 = deep regime AttnRes stream (weighted by pos)
            w_full = depth_weights.transpose(0, 1).unsqueeze(-1)  # [L, N, 1]
            early_raw = depth_weights * (1.0 - pos.unsqueeze(0) + 0.1)
            w_early = (
                (early_raw / early_raw.sum(dim=-1, keepdim=True).clamp(min=self.eps))
                .transpose(0, 1)
                .unsqueeze(-1)
            )
            deep_raw = depth_weights * (pos.unsqueeze(0) + 0.1)
            w_deep = (
                (deep_raw / deep_raw.sum(dim=-1, keepdim=True).clamp(min=self.eps))
                .transpose(0, 1)
                .unsqueeze(-1)
            )

            # Per-asset Sinkhorn Birkhoff-polytope doubly-stochastic stream mixing [N, 4, 4]
            dyn_logits = F.linear(
                q_in,
                self.birkhoff_dyn_proj.weight.to(dtype),
                self.birkhoff_dyn_proj.bias.to(dtype),
            ).view(anchor.shape[0], self.n_streams, self.n_streams)
            log_aff = self.birkhoff_base_logits.to(dtype).unsqueeze(0) + 0.25 * torch.tanh(
                dyn_logits
            )
            birkhoff_mat = sinkhorn_birkhoff_project(
                log_aff, n_iters=self.sinkhorn_iters, eps=self.eps
            )  # [N, 4, 4], doubly-stochastic (spectral norm <= 1)

            readout_w_1d = F.softmax(self.stream_readout_logits.to(dtype), dim=0)
            if self.use_nonneg_mhc_readout:
                gate = 2.0 * torch.sigmoid(self.raw_depth_gate.to(dtype))
            else:
                gate = torch.tanh(self.raw_depth_gate.to(dtype))

            if anchor.is_cuda and anchor.shape[0] > 0:
                from .blackwell_fp32_kernels_v2 import fused_birkhoff_attnres_mix

                raw_streams = torch.stack(
                    (
                        anchor,
                        (w_early * v).sum(dim=0),
                        (w_full * v).sum(dim=0),
                        (w_deep * v).sum(dim=0),
                    ),
                    dim=1,
                )  # [N, 4, D]
                # Branchless overflow guard (exact 1.0 for |x| <= 1e6; prevents 1e20^2 -> inf!)
                s_guard = (
                    raw_streams.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e6) * 1e-6
                )
                h_agg = fused_birkhoff_attnres_mix(
                    raw_streams / s_guard,
                    birkhoff_mat,
                    readout_w_1d,
                    anchor=anchor,
                    stream_gamma=self.stream_norm.weight.to(device=device, dtype=dtype),
                    out_gamma=self.out_norm.weight.to(device=device, dtype=dtype),
                    gate=gate,
                    eps=self.eps,
                    use_triton=True,
                )
            else:
                s_anchor = self.stream_norm(anchor)
                s_early = self.stream_norm((w_early * v).sum(dim=0))
                s_full = self.stream_norm((w_full * v).sum(dim=0))
                s_deep = self.stream_norm((w_deep * v).sum(dim=0))
                streams = torch.stack((s_anchor, s_early, s_full, s_deep), dim=1)  # [N, 4, D]
                mixed_streams = torch.bmm(birkhoff_mat, streams)  # [N, 4, D]
                readout_w = readout_w_1d.view(1, self.n_streams, 1)
                h_depth = (readout_w * mixed_streams).sum(dim=1)  # [N, D]
                h_agg = anchor + gate * self.out_norm(h_depth)
            return h_agg, depth_weights, birkhoff_mat

    def forward(
        self,
        states: Tensor | Sequence[Tensor],
        *,
        h_final: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Aggregate intermediate representations `[L, N, D]` anchored on `h_final` (`[N, D]`).

        Returns:
            `(h_agg, depth_weights)` with shapes `([N, D], [N, L])` in strict master FP32/FP64.
        """
        h_agg, depth_weights, _ = self.forward_with_birkhoff(states, h_final=h_final)
        return h_agg, depth_weights


# =============================================================================
# 2. DeltaOrthogonalLoopStep & Noise-Aware Ouro/MoR IntermediateLatentLoopCell
# =============================================================================


class DeltaOrthogonalLoopStep(nn.Module):
    """Weight-tied Coconut dual-polarity orthogonal step with Depth-muP `1/sqrt(K)` scaling.

    Resolves competing positive (`+`) and negative (`-`) latent hypotheses in continuous
    superposition while applying Gram-Schmidt orthogonal projection against BOTH `z_k` and
    `delta_{k-1}`, guaranteeing iteration `k+1` extracts genuinely novel orthogonal signal.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        max_loops: int = 3,
        bottleneck_ratio: float = 0.5,
        depth_mup_scale: bool = True,
        depth_scale_alpha: float = 0.5,
        use_huginn_concat_adapter: bool = False,
        step_gain_init: float = 0.85,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not (1 <= int(max_loops) <= MAX_INTERLOOP_STEPS):
            raise ValueError(
                f"max_loops={max_loops} must satisfy 1 <= max_loops <= {MAX_INTERLOOP_STEPS}"
            )
        self.hidden_dim = int(hidden_dim)
        self.max_loops = int(max_loops)
        self.d_inner = max(16, int(round(self.hidden_dim * float(bottleneck_ratio))))
        self.depth_scale_alpha = float(depth_scale_alpha)
        self.use_huginn_concat_adapter = bool(use_huginn_concat_adapter)
        self.depth_mup_factor = (
            float(self.max_loops) ** (-self.depth_scale_alpha) if bool(depth_mup_scale) else 1.0
        )
        self.eps = float(eps)

        self.in_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.anchor_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.delta_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)

        self.step_embed = nn.Parameter(
            torch.randn(self.max_loops, self.hidden_dim, dtype=torch.float32) * 0.15
        )
        # Dual-polarity Coconut continuous latent superposition (+/- hypothesis branches)
        self.w_gate = nn.Linear(self.hidden_dim, self.d_inner, bias=True)
        self.w_up_pos = nn.Linear(self.hidden_dim, self.d_inner, bias=True)
        self.w_up_neg = nn.Linear(self.hidden_dim, self.d_inner, bias=True)
        if self.use_huginn_concat_adapter:
            # Huginn (arXiv:2502.05171 §4.3): concatenated Prelude-Core adapter + sandwich RMSNorm
            self.w_anchor: nn.Linear | None = None
            self.w_adapt: nn.Linear | None = nn.Linear(
                2 * self.hidden_dim, self.hidden_dim, bias=False
            )
            self.post_norm: _RMSNormFP32 | None = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        else:
            self.w_anchor = nn.Linear(self.hidden_dim, self.d_inner, bias=False)
            self.w_adapt = None
            self.post_norm = None
        self.w_down = nn.Linear(self.d_inner, self.hidden_dim, bias=False)

        # Orthogonal projection strength in [0.5, 1.0] (init ~0.95) with live gradient.
        self.raw_ortho_strength = nn.Parameter(
            torch.full((1,), _inv_sigmoid(0.90), dtype=torch.float32)
        )
        # Positive learned step gain (CompleteP K^{-alpha} scaled).
        self.raw_step_gain = nn.Parameter(
            torch.full((1,), _inv_softplus(step_gain_init), dtype=torch.float32)
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.w_gate.weight, gain=1.0)
        nn.init.zeros_(self.w_gate.bias)
        nn.init.xavier_uniform_(self.w_up_pos.weight, gain=1.0)
        nn.init.zeros_(self.w_up_pos.bias)
        nn.init.xavier_uniform_(self.w_up_neg.weight, gain=1.0)
        nn.init.zeros_(self.w_up_neg.bias)
        if self.w_anchor is not None:
            nn.init.xavier_uniform_(self.w_anchor.weight, gain=0.5)
        if self.w_adapt is not None:
            with torch.no_grad():
                eye_d = torch.eye(self.hidden_dim, dtype=torch.float32)
                nn.init.normal_(
                    self.w_adapt.weight[:, self.hidden_dim :],
                    mean=0.0,
                    std=0.15 / math.sqrt(float(self.hidden_dim)),
                )
                self.w_adapt.weight[:, : self.hidden_dim].copy_(eye_d)
        nn.init.xavier_uniform_(self.w_down.weight, gain=1.0)

    def forward(
        self,
        z_k: Tensor,
        z_anchor: Tensor,
        *,
        step_idx: int,
        prev_delta: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute one Coconut superposition orthogonal loop update."""
        dtype = _master_dtype(z_k)
        with _no_autocast(z_k.device):
            zk = _sanitize(z_k.to(dtype))
            za = _sanitize(z_anchor.to(dtype))

            e_k = self.step_embed[step_idx].to(dtype).unsqueeze(0)  # [1, D]
            a_in = self.anchor_norm(za)

            if self.use_huginn_concat_adapter and self.w_adapt is not None:
                z_cat = torch.cat((self.in_norm(zk), a_in), dim=-1)  # [N, 2*D]
                h_adapt = F.linear(z_cat, self.w_adapt.weight.to(dtype))
                h_in = self.in_norm(h_adapt) + e_k
                gate_pre = F.linear(h_in, self.w_gate.weight.to(dtype), self.w_gate.bias.to(dtype))
                pos_branch = F.silu(gate_pre) * F.linear(
                    h_in, self.w_up_pos.weight.to(dtype), self.w_up_pos.bias.to(dtype)
                )
                neg_branch = F.silu(-gate_pre) * F.linear(
                    h_in, self.w_up_neg.weight.to(dtype), self.w_up_neg.bias.to(dtype)
                )
            else:
                h_in = self.in_norm(zk) + e_k
                gate_pre = F.linear(h_in, self.w_gate.weight.to(dtype), self.w_gate.bias.to(dtype))
                assert self.w_anchor is not None
                a_ctx = F.linear(a_in, self.w_anchor.weight.to(dtype))
                # Continuous +/- hypothesis superposition (Coconut style)
                pos_branch = F.silu(gate_pre) * (
                    F.linear(h_in, self.w_up_pos.weight.to(dtype), self.w_up_pos.bias.to(dtype))
                    + a_ctx
                )
                neg_branch = F.silu(-gate_pre) * (
                    F.linear(h_in, self.w_up_neg.weight.to(dtype), self.w_up_neg.bias.to(dtype))
                    - a_ctx
                )
            proposal = F.linear(pos_branch - neg_branch, self.w_down.weight.to(dtype))

            # Gram-Schmidt orthogonal projection removing component collinear with z_k.
            zk_norm_sq = (zk * zk).sum(dim=-1, keepdim=True)
            zk_unit = zk * torch.rsqrt(zk_norm_sq + self.eps)
            proj_k = (proposal * zk_unit).sum(dim=-1, keepdim=True)

            prop_norm_sq = (proposal * proposal).sum(dim=-1, keepdim=True)
            cos_sq = (proj_k * proj_k) / (prop_norm_sq + self.eps)  # [N, 1]

            ortho_strength = 0.5 + 0.5 * torch.sigmoid(self.raw_ortho_strength.to(dtype))
            u_orth = proposal - ortho_strength * proj_k * zk_unit

            # Also project out collinearity against previous loop delta when step_idx >= 1.
            if prev_delta is not None:
                pd = _sanitize(prev_delta.to(dtype))
                pd_unit = pd * torch.rsqrt((pd * pd).sum(dim=-1, keepdim=True) + self.eps)
                proj_prev = (u_orth * pd_unit).sum(dim=-1, keepdim=True)
                u_orth = u_orth - (0.75 * ortho_strength) * proj_prev * pd_unit

            delta_normed = self.delta_norm(u_orth)
            step_gain = F.softplus(self.raw_step_gain.to(dtype)).clamp(max=2.0)
            step_scale = step_gain * self.depth_mup_factor
            delta_applied = step_scale * delta_normed
            z_next = zk + delta_applied
            if self.post_norm is not None:
                z_next = self.post_norm(z_next)
            return z_next, delta_applied, cos_sq.squeeze(-1)


class IntermediateLatentLoopCell(nn.Module):
    """Noise-Aware Ouro/MoR Adaptive Loop Cell (`K <= 3`) with `O(N)` Linear CKA Diversity.

    Finance-specific breakthrough: conditions the Ouro entropy-regularized soft halting gate on
    **causal structured complexity MINUS causal Brownian noise energy** (exact Parseval Haar
    low-freq coherent signal vs high-freq jitter decomposition + competing `+/-` Coconut
    superposition conflict). Complex HIGH-SNR assets loop deeply (`K=2..3`), while pure-noise
    and trivial low-energy assets early-exit at step 1 so loops NEVER hallucinate alpha from noise.
    """

    def __init__(self, config: IntermediateDepthComputeConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.max_loops = int(config.max_loops)
        self.eps = float(config.eps)
        self.inv_log_d = 1.0 / max(math.log(float(self.hidden_dim)), 1.0)

        self.entry_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.tbptt_grad_steps: int | None = config.tbptt_grad_steps
        self.loop_step = DeltaOrthogonalLoopStep(
            self.hidden_dim,
            max_loops=self.max_loops,
            bottleneck_ratio=config.bottleneck_ratio,
            depth_mup_scale=config.depth_mup_scale,
            depth_scale_alpha=config.depth_scale_alpha,
            use_huginn_concat_adapter=config.use_huginn_concat_adapter,
            step_gain_init=config.step_gain_init,
            eps=self.eps,
        )

        # Noise-Aware Ouro/MoR soft halting gate:
        #   halt_logit = halt_proj(norm(z)) - w_comp @ complexity + w_noise @ noise + halt_bias
        # Positive w_comp with minus -> complex high-SNR assets loop deeper (K=2..3).
        # Positive w_noise with plus -> pure Brownian noise assets early-exit at step 1!
        self.halt_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.halt_proj = nn.Linear(self.hidden_dim, 1, bias=False)
        self.raw_complexity_w = nn.Parameter(
            torch.full((3,), _inv_softplus(1.35), dtype=torch.float32)
        )
        self.raw_noise_w = nn.Parameter(torch.full((2,), _inv_softplus(1.65), dtype=torch.float32))
        n_halt_decisions = max(self.max_loops - 1, 1)
        self.halt_bias = nn.Parameter(torch.full((n_halt_decisions,), 0.85, dtype=torch.float32))

        # Ouro uniform prior (arXiv:2510.25741) or legacy truncated geometric PonderNet prior: [K]
        if config.prior_kind == "uniform":
            raw_prior = torch.full(
                (self.max_loops,), 1.0 / float(self.max_loops), dtype=torch.float32
            )
        else:
            prior_p = float(config.ponder_prior_p)
            k_idx = torch.arange(self.max_loops, dtype=torch.float32)
            raw_prior = ((1.0 - prior_p) ** k_idx) * prior_p
            raw_prior = raw_prior / raw_prior.sum().clamp(min=1e-8)
        self.register_buffer("ponder_prior", raw_prior, persistent=True)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.halt_proj.weight, mean=0.0, std=0.05 / math.sqrt(self.hidden_dim))

    def _causal_complexity_and_noise(
        self,
        z_raw: Tensor,
        z_prev_raw: Tensor,
        wf: Tensor,
        n_eff: Tensor,
        ext_noise_energy: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Decompose strictly causal per-asset `(complexity_feats [N, 3], noise_feats [N, 2])`.

        Uses exact Parseval Haar pairing (`z_smooth = (z_2j + z_{2j+1})/2`,
        `z_jitter = (z_2j - z_{2j+1})/2`) so `E_total = E_sig + E_noise`:
          - Structured multi-factor high-SNR signal -> HIGH `E_sig`, HIGH `+/-` superposition
            conflict, LOW high-frequency jitter ratio -> loops deep (`K=2..3`).
          - Pure Brownian / white noise -> HIGH jitter fraction AND HIGH isotropic entropy ->
            HIGH `noise_feats` -> early-exits at step 1!
          - Trivial / weak flat signal -> LOW `complexity_feats` -> early-exits at step 1!
        """
        even_len = (z_raw.shape[-1] // 2) * 2
        z_scale = z_raw.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        z_s = z_raw / z_scale  # max abs <= 1.0 -> zero squaring overflow on 1e20+ finite inputs!
        eps_s = (self.eps / z_scale) / z_scale

        z_even = z_s[:, 0:even_len:2]
        z_odd = z_s[:, 1:even_len:2]
        z_smooth = 0.5 * (z_even + z_odd)
        z_jitter = 0.5 * (z_even - z_odd)

        e_sig_s = (z_smooth * z_smooth).mean(dim=-1, keepdim=True)  # scaled coherent signal power
        e_jit_s = (z_jitter * z_jitter).mean(dim=-1, keepdim=True)  # scaled high-freq noise power
        e_tot_s = e_sig_s + e_jit_s + eps_s + 1e-12

        snr_ratio = e_sig_s / e_tot_s  # -> 1 for structured signal, <= 0.5 for Brownian noise
        jitter_ratio = e_jit_s / e_tot_s  # -> 0 for structured signal, >= 0.5 for Brownian noise

        # Competing +/- Coconut superposition conflict on coherent signal channels
        e_pos_s = F.relu(z_smooth).square().mean(dim=-1, keepdim=True)
        e_neg_s = F.relu(-z_smooth).square().mean(dim=-1, keepdim=True)
        balance = (2.0 * torch.sqrt((e_pos_s * e_neg_s).clamp(min=0.0) + eps_s * eps_s + 1e-24)) / (
            e_pos_s + e_neg_s + eps_s + 1e-12
        )
        sig_rms = (z_scale * torch.sqrt(e_sig_s + eps_s)).clamp(max=20.0)
        superposition_conflict = balance * torch.tanh(sig_rms)

        # Overflow-proof exact log1p(e_sig) = 2*log(z_scale) + log(e_sig_s + 1/z_scale^2)
        inv_sc_sq = (1.0 / z_scale) / z_scale
        log1p_esig = (
            2.0 * torch.log(z_scale) + torch.log((e_sig_s + inv_sc_sq).clamp(min=1e-12))
        ).clamp(min=0.0, max=20.0)
        snr_energy = snr_ratio * log1p_esig

        # Causal cross-sectional structured surprise + active latent evolution (overflow-proof!)
        cs_mean = (z_raw * wf).sum(dim=0, keepdim=True) / n_eff
        cs_diff = _sanitize(z_raw - cs_mean)
        cs_sc = cs_diff.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        cs_dist = (
            cs_sc
            * torch.sqrt(
                (cs_diff / cs_sc).square().mean(dim=-1, keepdim=True) + (self.eps / cs_sc) / cs_sc
            )
        ).clamp(max=20.0)

        d_diff = _sanitize(z_raw - z_prev_raw)
        d_sc = d_diff.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        delta_rms = (
            d_sc
            * torch.sqrt(
                (d_diff / d_sc).square().mean(dim=-1, keepdim=True) + (self.eps / d_sc) / d_sc
            )
        ).clamp(max=20.0)
        snr_novelty = snr_ratio * torch.tanh(0.5 * (cs_dist + delta_rms))

        # Normalized isotropic channel entropy (high for pure unstructured Brownian noise)
        p_feat = F.softmax((z_raw.abs() * 2.0).clamp(max=20.0), dim=-1)
        feat_entropy = (
            -(p_feat * torch.log(p_feat.clamp(min=self.eps))).sum(dim=-1, keepdim=True)
            * self.inv_log_d
        )

        # Noise features [N, 2]:
        #   n0 = high-freq jitter energy weighted by isotropic entropy (peaks on Brownian noise)
        #   n1 = raw high-freq jitter fraction (+ optional explicit external causal noise energy)
        brownian_entropy_noise = jitter_ratio * feat_entropy
        if ext_noise_energy is not None:
            ext_n = _sanitize(ext_noise_energy.to(device=z_raw.device, dtype=z_raw.dtype))
            ext_n = ext_n.unsqueeze(-1) if ext_n.ndim == 1 else ext_n
            noise_signal = jitter_ratio + ext_n.clamp(min=0.0, max=5.0)
        else:
            noise_signal = jitter_ratio

        comp_feats = torch.cat((snr_energy, superposition_conflict, snr_novelty), dim=-1)
        noise_feats = torch.cat((brownian_entropy_noise, noise_signal), dim=-1)
        return comp_feats, noise_feats

    def forward(
        self,
        h_in: Tensor,
        *,
        h_anchor: Tensor | None = None,
        valid_mask: Tensor | None = None,
        noise_energy: Tensor | None = None,
    ) -> dict[str, Any]:
        """Run `K <= 3` noise-aware adaptive orthogonal thinking iterations."""
        dtype = _master_dtype(h_in)
        device = h_in.device

        with _no_autocast(device):
            h_raw = _sanitize(h_in.to(dtype))
            anchor_raw = h_raw if h_anchor is None else _sanitize(h_anchor.to(dtype))

            if valid_mask is None:
                wf = torch.isfinite(h_in).all(dim=-1, keepdim=True).to(dtype)
            else:
                vm = valid_mask.to(device=device, dtype=dtype)
                wf = vm.unsqueeze(-1) if vm.ndim == 1 else vm
                wf = _sanitize(wf).clamp(0.0, 1.0)
            n_eff = wf.sum().clamp(min=1.0)

            z_0 = self.entry_norm(h_raw)
            z_anchor = self.entry_norm(anchor_raw)

            z_curr = z_0
            prev_delta: Tensor | None = None
            raw_curr = h_raw
            raw_prev = torch.zeros_like(h_raw)

            step_latents: list[Tensor] = []
            lcka_pairs: list[Tensor] = []
            ortho_terms: list[Tensor] = []
            halt_probs_list: list[Tensor] = []
            halt_lambdas_list: list[Tensor] = []
            noise_energy_steps: list[Tensor] = []

            rem = torch.ones_like(z_curr[:, :1])  # [N, 1]
            comp_w = F.softplus(self.raw_complexity_w.to(dtype))  # [3]
            noise_w = F.softplus(self.raw_noise_w.to(dtype))  # [2]
            inv_temp = 1.0 / float(self.config.halt_temp)

            single_step_halt_prob: Tensor | None = None

            for k in range(self.max_loops):
                z_next, delta_k, cos_sq_k = self.loop_step(
                    z_curr,
                    z_anchor,
                    step_idx=k,
                    prev_delta=prev_delta,
                )
                step_latents.append(z_next)

                lcka_k = compute_linear_cka_zero_sync(z_curr, z_next, valid_mask=wf, eps=self.eps)
                lcka_pairs.append(lcka_k)
                ortho_terms.append((cos_sq_k * wf.squeeze(-1)).sum() / n_eff)

                # Evaluate causal complexity MINUS causal noise energy cleanly on input manifold
                comp_f, noise_f = self._causal_complexity_and_noise(
                    raw_curr, raw_prev, wf, n_eff, noise_energy
                )
                noise_energy_steps.append(noise_f.mean(dim=-1))

                if k < self.max_loops - 1 or self.max_loops == 1:
                    b_idx = min(k, self.halt_bias.shape[0] - 1)
                    h_logit = (
                        F.linear(self.halt_norm(z_next), self.halt_proj.weight.to(dtype))
                        - (comp_f * comp_w.unsqueeze(0)).sum(dim=-1, keepdim=True)
                        + (noise_f * noise_w.unsqueeze(0)).sum(dim=-1, keepdim=True)
                        + self.halt_bias[b_idx].to(dtype)
                    )
                    lam_k = torch.sigmoid((h_logit * inv_temp).clamp(-12.0, 12.0)).clamp(
                        1e-4, 1.0 - 1e-4
                    )
                    halt_lambdas_list.append(lam_k)
                    if self.max_loops == 1:
                        single_step_halt_prob = lam_k
                        halt_probs_list.append(rem)
                    else:
                        p_k = rem * lam_k
                        halt_probs_list.append(p_k)
                        rem = rem * (1.0 - lam_k)
                else:
                    halt_probs_list.append(rem)

                raw_prev = raw_curr
                h_sc = h_raw.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
                h_rms = h_sc * torch.sqrt(
                    (h_raw / h_sc).square().mean(dim=-1, keepdim=True) + (self.eps / h_sc) / h_sc
                )
                raw_next = _sanitize(raw_curr + 0.15 * delta_k * h_rms)

                # Huginn TBPTT: detach recurrent carry on early steps while keeping z_anchor live!
                if (
                    self.tbptt_grad_steps is not None
                    and k < self.max_loops - self.tbptt_grad_steps
                ):
                    z_curr = z_next.detach()
                    prev_delta = None
                    raw_curr = raw_next.detach()
                else:
                    z_curr = z_next
                    prev_delta = delta_k
                    raw_curr = raw_next

            halt_probs = torch.cat(halt_probs_list, dim=-1)  # [N, K]
            halt_lambdas = torch.cat(halt_lambdas_list, dim=-1)  # [N, max(K-1, 1)]
            step_stack = torch.stack(step_latents, dim=1)  # [N, K, D]

            # Optional Ouro branchless deterministic Q-exit at eval: min{m : CDF(m|x) >= q}
            q_thr = self.config.q_exit_threshold
            if (not self.training) and (q_thr is not None) and self.max_loops >= 2:
                cdf = torch.cumsum(halt_probs, dim=-1)  # [N, K]
                reached = cdf >= float(q_thr)
                last_col = torch.zeros_like(reached)
                last_col[:, -1] = True
                reached_safe = reached | last_col
                prev_any = torch.cat(
                    (
                        torch.zeros_like(reached_safe[:, :1]),
                        reached_safe[:, :-1].cumsum(dim=-1) > 0,
                    ),
                    dim=-1,
                )
                mix_weights = (reached_safe & ~prev_any).to(dtype=dtype)  # [N, K] exact 1-hot!
            else:
                mix_weights = halt_probs

            z_out = (mix_weights.unsqueeze(-1) * step_stack).sum(dim=1)  # [N, D]

            depth_steps = torch.arange(1, self.max_loops + 1, device=device, dtype=dtype)
            expected_depth = (mix_weights * depth_steps.unsqueeze(0)).sum(dim=-1)  # [N]
            mean_depth = (expected_depth * wf.squeeze(-1)).sum() / n_eff
            mean_noise_energy = (
                torch.stack(noise_energy_steps, dim=0).mean(dim=0) * wf.squeeze(-1)
            ).sum() / n_eff

            mean_lcka = torch.stack(lcka_pairs, dim=0).mean()
            lcka_excess = F.relu(mean_lcka - float(self.config.lcka_target))
            lcka_loss = lcka_excess * lcka_excess + 0.05 * mean_lcka

            ortho_loss = torch.stack(ortho_terms, dim=0).mean()

            # Ouro entropy-regularized KL divergence against uniform or geometric prior
            if self.max_loops == 1 and single_step_halt_prob is not None:
                p0 = (
                    0.5
                    if self.config.prior_kind == "uniform"
                    else float(self.config.ponder_prior_p)
                )
                kl_per_asset = single_step_halt_prob * (
                    torch.log(single_step_halt_prob) - math.log(p0)
                ) + (1.0 - single_step_halt_prob) * (
                    torch.log(1.0 - single_step_halt_prob) - math.log(1.0 - p0)
                )
                ponder_kl = (kl_per_asset * wf).sum() / n_eff
            else:
                prior = self.ponder_prior.to(device=device, dtype=dtype).unsqueeze(0)
                p_safe = halt_probs.clamp(min=1e-6)
                log_p = torch.log(p_safe)
                log_prior = torch.log(prior.clamp(min=1e-6))
                kl_per_asset = (p_safe * (log_p - log_prior)).sum(dim=-1, keepdim=True)
                # Ouro entropy regularization preventing brittle halting collapse
                halt_ent = -(p_safe * log_p).sum(dim=-1, keepdim=True)
                max_ent = math.log(float(self.max_loops))
                ent_reg = (max_ent - halt_ent).clamp(min=0.0)
                ponder_kl = (
                    (kl_per_asset + float(self.config.ouro_entropy_weight) * ent_reg) * wf
                ).sum() / n_eff

            return {
                "z_out": z_out,
                "z_0": z_0,
                "step_latents": step_latents,
                "halt_probs": halt_probs,
                "halt_lambdas": halt_lambdas,
                "mix_weights": mix_weights,
                "expected_depth": expected_depth,
                "mean_depth": mean_depth,
                "mean_noise_energy": mean_noise_energy,
                "lcka": mean_lcka,
                "lcka_per_step": torch.stack(lcka_pairs, dim=0),
                "lcka_loss": lcka_loss,
                "ponder_kl": ponder_kl,
                "ortho_loss": ortho_loss,
            }


# =============================================================================
# 3. IntermediateDeepSupervisionLoss (Huginn Coda-Lens Deep Supervision)
# =============================================================================


class IntermediateDeepSupervisionLoss(nn.Module):
    """Huginn Coda-Lens monotonically weighted alpha + rank + CRPS supervision across steps.

    Applies a shared lightweight Huginn Coda-Lens (`RMSNorm -> residual SiLU coda -> alpha &
    non-crossing quantiles`) at every intermediate recurrent step with strictly monotonic weights
    `w_m = (m / M)^p / sum_j (j / M)^p` so all intermediate layers receive clean direct gradients.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_horizons: int = 6,
        n_quantiles: int = 9,
        alpha_weight: float = 1.0,
        rank_weight: float = 0.5,
        crps_weight: float = 0.5,
        monotonic_power: float = 1.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_horizons = int(n_horizons)
        self.n_quantiles = int(n_quantiles)
        self.alpha_weight = float(alpha_weight)
        self.rank_weight = float(rank_weight)
        self.crps_weight = float(crps_weight)
        self.monotonic_power = float(monotonic_power)
        self.eps = float(eps)

        self.step_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.coda_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        self.alpha_head = nn.Linear(self.hidden_dim, self.n_horizons, bias=True)
        self.quantile_spread_head = nn.Linear(
            self.hidden_dim, self.n_horizons * self.n_quantiles, bias=True
        )

        if self.n_quantiles == 1:
            q_levels = torch.full((1,), 0.5, dtype=torch.float32)
        else:
            q_levels = torch.linspace(0.1, 0.9, self.n_quantiles, dtype=torch.float32)
        self.register_buffer("quantile_levels", q_levels, persistent=True)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.coda_proj.weight, gain=0.25)
        nn.init.zeros_(self.coda_proj.bias)
        nn.init.xavier_uniform_(self.alpha_head.weight, gain=0.25)
        nn.init.zeros_(self.alpha_head.bias)
        nn.init.xavier_uniform_(self.quantile_spread_head.weight, gain=0.15)
        nn.init.zeros_(self.quantile_spread_head.bias)

    def predict_step(self, latent: Tensor) -> tuple[Tensor, Tensor]:
        """Huginn Coda-Lens readout: `[N, D]` -> `(alpha [N, H], monotone quantiles [N, H, Q])`."""
        dtype = _master_dtype(latent)
        h_norm = self.step_norm(latent)
        h = h_norm + 0.25 * F.silu(
            F.linear(h_norm, self.coda_proj.weight.to(dtype), self.coda_proj.bias.to(dtype))
        )
        alpha = F.linear(h, self.alpha_head.weight.to(dtype), self.alpha_head.bias.to(dtype))
        raw_sp = F.linear(
            h,
            self.quantile_spread_head.weight.to(dtype),
            self.quantile_spread_head.bias.to(dtype),
        ).view(h.shape[0], self.n_horizons, self.n_quantiles)

        deltas = F.softplus(raw_sp - 2.0) * 0.05
        cum_q = torch.cumsum(deltas, dim=-1)
        mid_idx = self.n_quantiles // 2
        centered = cum_q - cum_q[:, :, mid_idx : mid_idx + 1]
        quantiles = alpha.unsqueeze(-1) + centered
        return alpha, quantiles

    def forward(
        self,
        step_latents: Sequence[Tensor],
        target_returns: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute monotonically weighted Huginn Coda-Lens deep supervision loss."""
        steps = list(step_latents)
        if not steps:
            raise ValueError("step_latents must be non-empty")

        dtype = _master_dtype(steps[0])
        device = steps[0].device

        with _no_autocast(device):
            y_raw = target_returns.to(device=device, dtype=dtype)
            if y_raw.ndim == 1:
                y_raw = y_raw.unsqueeze(-1)

            h_eff = min(self.n_horizons, y_raw.shape[-1])
            y_slice = y_raw[:, :h_eff]
            finite_y = torch.isfinite(y_slice).to(dtype)
            y_clean = _sanitize(y_slice, clip=10.0)

            if valid_mask is not None:
                vm = _sanitize(valid_mask.to(device=device, dtype=dtype)).clamp(0.0, 1.0)
                vm_2d = vm.unsqueeze(-1) if vm.ndim == 1 else vm[:, :h_eff]
                mask = finite_y * vm_2d
            else:
                mask = finite_y

            denom_el = mask.sum().clamp(min=1.0)
            n_valid_h = mask.sum(dim=0, keepdim=True)  # [1, H_eff]
            denom_h = n_valid_h.clamp(min=1.0)
            active_rank_h = (n_valid_h >= 2.0).to(dtype)

            taus = self.quantile_levels.to(device=device, dtype=dtype).view(1, 1, -1)

            n_steps = len(steps)
            idx = torch.arange(1, n_steps + 1, device=device, dtype=dtype) / float(n_steps)
            raw_w = idx.pow(self.monotonic_power)
            step_weights = raw_w / raw_w.sum().clamp(min=self.eps)  # [M], strictly monotonic

            step_losses: list[Tensor] = []
            alpha_losses: list[Tensor] = []
            rank_losses: list[Tensor] = []
            crps_losses: list[Tensor] = []
            per_asset_step_losses: list[Tensor] = []
            row_denom = mask.sum(dim=-1).clamp(min=1.0)

            for s_lat in steps:
                a_full, q_full = self.predict_step(s_lat)
                a_pred = a_full[:, :h_eff]
                q_pred = q_full[:, :h_eff, :]

                a_err = F.smooth_l1_loss(a_pred, y_clean, beta=0.05, reduction="none")
                l_alpha = (a_err * mask).sum() / denom_el

                a_mean = (a_pred * mask).sum(dim=0, keepdim=True) / denom_h
                y_mean = (y_clean * mask).sum(dim=0, keepdim=True) / denom_h
                a_c = (a_pred - a_mean) * mask
                y_c = (y_clean - y_mean) * mask
                cov_ay = (a_c * y_c).sum(dim=0, keepdim=True) / denom_h
                std_a = torch.sqrt((a_c * a_c).sum(dim=0, keepdim=True) / denom_h + self.eps)
                std_y = torch.sqrt((y_c * y_c).sum(dim=0, keepdim=True) / denom_h + self.eps)
                ic_h = (cov_ay / (std_a * std_y)).clamp(-1.0, 1.0)
                l_rank = ((1.0 - ic_h) * active_rank_h).sum() / active_rank_h.sum().clamp(min=1.0)

                diff = y_clean.unsqueeze(-1) - q_pred
                pinball = torch.maximum(taus * diff, (taus - 1.0) * diff)
                mask_3d = mask.unsqueeze(-1)
                l_crps = (pinball * mask_3d).sum() / (
                    mask_3d.sum().clamp(min=1.0) * float(self.n_quantiles)
                )

                l_alpha_row = (a_err * mask).sum(dim=-1) / row_denom
                l_crps_row = (pinball * mask_3d).sum(dim=(-1, -2)) / (
                    row_denom * float(self.n_quantiles)
                )
                per_asset_step_losses.append(
                    self.alpha_weight * l_alpha_row + self.crps_weight * l_crps_row
                )

                l_step = (
                    self.alpha_weight * l_alpha
                    + self.rank_weight * l_rank
                    + self.crps_weight * l_crps
                )
                if h_eff < self.n_horizons:
                    l_step = l_step + 0.0 * (a_full.sum() + q_full.sum())

                step_losses.append(l_step)
                alpha_losses.append(l_alpha)
                rank_losses.append(l_rank)
                crps_losses.append(l_crps)

            step_loss_vec = torch.stack(step_losses, dim=0)
            total_loss = (step_weights * step_loss_vec).sum()
            return {
                "loss": total_loss,
                "alpha_loss": (step_weights * torch.stack(alpha_losses, dim=0)).sum(),
                "rank_loss": (step_weights * torch.stack(rank_losses, dim=0)).sum(),
                "crps_loss": (step_weights * torch.stack(crps_losses, dim=0)).sum(),
                "step_weights": step_weights,
                "step_losses": step_loss_vec,
                "per_asset_step_losses": torch.stack(per_asset_step_losses, dim=-1),
            }


# =============================================================================
# 4. Universal Drop-In Wrapper Across ALL 5 Official Families (F1..F5)
# =============================================================================


def _infer_base_model_dims(base_model: nn.Module) -> tuple[int, int, int]:
    """Infer `(hidden_dim, n_horizons, n_quantiles)` from any F1..F5 model without forward pass."""
    hidden_dim = 128
    n_horizons = 6
    n_quantiles = 9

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
        return hidden_dim, n_horizons, n_quantiles

    hd_attr = getattr(base_model, "hidden_dim", None)
    if isinstance(hd_attr, int) and hd_attr >= 4:
        hidden_dim = hd_attr
    return hidden_dim, n_horizons, n_quantiles


def _extract_hidden_tensor(output: Any, expected_dim: int) -> Tensor | None:
    """Extract first 2D `[N, expected_dim]` tensor from a hooked module output (0 syncs)."""
    if isinstance(output, Tensor):
        if output.ndim == 2 and output.shape[1] == expected_dim:
            return output
        return None
    if isinstance(output, tuple | list):
        for item in output:
            if isinstance(item, Tensor) and item.ndim == 2 and item.shape[1] == expected_dim:
                return item
        return None
    if isinstance(output, Mapping):
        for key in ("final_hidden", "hidden", "h", "out", "latent"):
            val = output.get(key)
            if isinstance(val, Tensor) and val.ndim == 2 and val.shape[1] == expected_dim:
                return val
        for val in output.values():
            if isinstance(val, Tensor) and val.ndim == 2 and val.shape[1] == expected_dim:
                return val
    return None


def _select_tap_modules(
    base_model: nn.Module,
    max_depth_taps: int,
) -> list[tuple[str, nn.Module]]:
    """Select up to `max_depth_taps` semantic depth tap modules across any F1..F5 backbone."""
    named = [(name, mod) for name, mod in base_model.named_modules() if name]
    preferred: list[tuple[str, nn.Module]] = []
    seen_ids: set[int] = set()

    for name, mod in named:
        parts = name.split(".")
        if any(tok in name for tok in _EXCLUDED_TAP_TOKENS):
            continue
        leaf = parts[-1]
        if leaf in _PREFERRED_TAP_SUFFIXES and len(parts) <= 2 and id(mod) not in seen_ids:
            preferred.append((name, mod))
            seen_ids.add(id(mod))

    if not preferred:
        for name, mod in base_model.named_children():
            if any(tok in name for tok in _EXCLUDED_TAP_TOKENS):
                continue
            preferred.append((name, mod))

    if len(preferred) <= max_depth_taps:
        return preferred

    n_avail = len(preferred)
    indices = [
        round(i * (n_avail - 1) / float(max(max_depth_taps - 1, 1))) for i in range(max_depth_taps)
    ]
    dedup_indices: list[int] = []
    for idx in indices:
        if idx not in dedup_indices:
            dedup_indices.append(idx)
    return [preferred[i] for i in dedup_indices]


class IntermediateLoopFamilyWrapper(nn.Module):
    """Non-invasive Wave-7F wrapper adding Noise-Aware Birkhoff-AttnRes Recurrent Depth to F1..F5.

    Captures intermediate hidden representations `[h^(1), ..., h^(L)]` cleanly via lightweight
    forward hooks without mutating any base family model file. When `enabled=False`, delegates
    directly to `base_model` so outputs remain 100% bit-for-bit identical to the untouched base.
    """

    def __init__(
        self,
        base_model: nn.Module,
        family_name: str,
        config: IntermediateDepthComputeConfig,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.family_name = resolve_interloop_family_name(family_name)
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.n_horizons = int(config.n_horizons)
        self.n_quantiles = int(config.n_quantiles)
        self.enabled = bool(config.enabled)

        agg_gate_init = (
            float(config.residual_scale_init)
            if config.residual_scale_init is not None
            else max(config.residual_gate_init, 0.05)
        )
        self.depth_aggregator = IntermediateDepthAggregator(
            self.hidden_dim,
            attn_dim=config.attn_dim,
            sinkhorn_iters=config.birkhoff_sinkhorn_iters,
            residual_gate_init=agg_gate_init,
            use_nonneg_mhc_readout=config.use_nonneg_mhc_readout,
            eps=config.eps,
        )
        self.loop_cell = IntermediateLatentLoopCell(config)
        self.deep_supervision = IntermediateDeepSupervisionLoss(
            self.hidden_dim,
            n_horizons=self.n_horizons,
            n_quantiles=self.n_quantiles,
            alpha_weight=config.deep_sup_alpha_weight,
            rank_weight=config.deep_sup_rank_weight,
            crps_weight=config.deep_sup_crps_weight,
            monotonic_power=config.deep_sup_power,
            eps=config.eps,
        )

        # Near-zero residual readout bridge starting smoothly on the base champion manifold.
        # When `residual_scale_init` is configured (e.g. F2 holographic conservative preset=0.05),
        # cap the residual envelope smoothly at `2 * residual_scale_init` while starting at
        # `min(residual_gate_init, residual_scale_init)` to protect holographic geometry on US!
        self.out_latent_norm = _RMSNormFP32(self.hidden_dim, eps=config.eps)
        self.out_latent_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.alpha_delta_head = nn.Linear(self.hidden_dim, self.n_horizons, bias=True)
        self.quantile_delta_head = nn.Linear(
            self.hidden_dim, self.n_horizons * self.n_quantiles, bias=True
        )
        if config.residual_scale_init is not None:
            self._out_gate_cap: float = min(
                max(float(config.residual_scale_init) * 2.0, 0.05), 0.99
            )
            init_eff = min(abs(float(config.residual_gate_init)), float(config.residual_scale_init))
            if config.residual_gate_init < 0.0:
                init_eff = -init_eff
            init_ratio = init_eff / self._out_gate_cap
            self.raw_out_gate = nn.Parameter(
                torch.full((1,), _inv_tanh(init_ratio), dtype=torch.float32)
            )
        else:
            self._out_gate_cap = 1.0
            self.raw_out_gate = nn.Parameter(
                torch.full((1,), _inv_tanh(config.residual_gate_init), dtype=torch.float32)
            )
        self._init_readout_weights()

        taps = _select_tap_modules(self.base_model, config.max_depth_taps)
        self._tap_names: tuple[str, ...] = tuple(name for name, _ in taps)
        self._slot_outputs: list[Tensor | None] = [None] * len(taps)
        self._capture_active: bool = False
        self._hook_handles: list[Any] = []
        for slot_idx, (_, mod) in enumerate(taps):
            handle = mod.register_forward_hook(self._make_capture_hook(slot_idx))
            self._hook_handles.append(handle)

    def _init_readout_weights(self) -> None:
        nn.init.xavier_uniform_(self.out_latent_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.alpha_delta_head.weight, gain=0.15)
        nn.init.zeros_(self.alpha_delta_head.bias)
        nn.init.xavier_uniform_(self.quantile_delta_head.weight, gain=0.10)
        nn.init.zeros_(self.quantile_delta_head.bias)

    def _make_capture_hook(self, slot_idx: int):
        expected_dim = self.hidden_dim

        def _hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            if not self._capture_active:
                return
            t = _extract_hidden_tensor(output, expected_dim)
            if t is not None:
                self._slot_outputs[slot_idx] = t

        return _hook

    @property
    def tap_names(self) -> tuple[str, ...]:
        """Names of base-model submodules hooked for Birkhoff-AttnRes depth attention."""
        return self._tap_names

    @property
    def base_config(self) -> Any:
        """Expose underlying `base_model.config` (if defined) without shadowing wrapper config."""
        return getattr(self.base_model, "config", None)

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable Wave-7F interloop computation (bit-for-bit base when False)."""
        self.enabled = bool(enabled)

    def remove_hooks(self) -> None:
        """Detach all registered forward hooks cleanly."""
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def reset_memory(self) -> None:
        """Delegate episodic/fast-weight memory reset cleanly to `self.base_model`."""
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

    def step_matured(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate matured-session TTT / episodic update cleanly to `self.base_model`."""
        step_fn = getattr(self.base_model, "step_matured", None)
        if callable(step_fn):
            return step_fn(*args, **kwargs)
        if "state" in kwargs:
            return kwargs["state"]
        return args[0] if args else None

    def detach_state(self, state: Any) -> Any:
        """Delegate BPTT state detachment cleanly to `self.base_model`."""
        detach_fn = getattr(self.base_model, "detach_state", None)
        if callable(detach_fn):
            return detach_fn(state)
        if isinstance(state, Tensor):
            return state.detach()
        if isinstance(state, dict):
            return {k: self.detach_state(v) for k, v in state.items()}
        if isinstance(state, tuple):
            return tuple(self.detach_state(v) for v in state)
        if isinstance(state, list):
            return [self.detach_state(v) for v in state]
        return state

    def reset_grpo_loto_prior(self) -> None:
        """Delegate GRPO-LOTO prior reset cleanly to `self.base_model` when present."""
        reset_fn = getattr(self.base_model, "reset_grpo_loto_prior", None)
        if callable(reset_fn):
            reset_fn()

    def _reset_slots(self) -> None:
        for idx in range(len(self._slot_outputs)):
            self._slot_outputs[idx] = None

    def _gather_captured_states(self, h_final: Tensor) -> list[Tensor]:
        n_assets = h_final.shape[0]
        dim = h_final.shape[1]
        captured: list[Tensor] = []
        for t in self._slot_outputs:
            if t is not None and t.ndim == 2 and t.shape[0] == n_assets and t.shape[1] == dim:
                captured.append(t)
        if not captured:
            return [h_final]
        if captured[-1] is not h_final:
            captured.append(h_final)
        return captured

    def forward(
        self,
        batch: Mapping[str, Tensor],
        state: dict[str, object] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Forward pass preserving exact F1..F5 output dict schema + Wave-7F diagnostics."""
        if not self.enabled:
            self._capture_active = False
            if state is not None or args or kwargs:
                return self.base_model(batch, state, *args, **kwargs)
            return self.base_model(batch)

        self._reset_slots()
        self._capture_active = True
        try:
            if state is not None or args or kwargs:
                base_out = self.base_model(batch, state, *args, **kwargs)
            else:
                base_out = self.base_model(batch)
        finally:
            self._capture_active = False

        if not isinstance(base_out, Mapping):
            raise TypeError(
                f"Expected base_model to return a dict/Mapping, got {type(base_out).__name__}"
            )

        out: dict[str, Any] = dict(base_out)

        h_final_raw = out.get("final_hidden")
        if not isinstance(h_final_raw, Tensor):
            valid_slots = [t for t in self._slot_outputs if isinstance(t, Tensor)]
            if not valid_slots:
                raise RuntimeError(
                    "base_model did not return 'final_hidden' and no intermediate taps matched "
                    f"hidden_dim={self.hidden_dim}."
                )
            h_final_raw = valid_slots[-1]

        captured_states = self._gather_captured_states(h_final_raw)
        self._reset_slots()

        dtype = _master_dtype(h_final_raw)
        device = h_final_raw.device

        with _no_autocast(device):
            h_final = _sanitize(h_final_raw.to(dtype))
            valid_row_mask = torch.isfinite(h_final_raw).all(dim=-1, keepdim=True).to(dtype)

            # Optional causal external noise signal from modality missingness (1 - present_frac)
            ext_noise: Tensor | None = None
            if isinstance(batch, Mapping) and isinstance(batch.get("modality_mask"), Tensor):
                mm = _sanitize(batch["modality_mask"].to(device=device, dtype=dtype)).clamp(
                    0.0, 1.0
                )
                if mm.ndim == 2 and mm.shape[0] == h_final.shape[0]:
                    ext_noise = 1.0 - mm.mean(dim=-1, keepdim=True)

            # 1. Birkhoff-Constrained AttnRes over captured intermediate representations
            h_agg, depth_weights, birkhoff_mat = self.depth_aggregator.forward_with_birkhoff(
                captured_states, h_final=h_final
            )
            if self.config.preserve_phase_norm:
                h_agg = _phase_norm_preserving_residual(
                    h_final, h_agg - h_final, eps=self.config.eps
                )

            # 2. Noise-Aware Ouro/MoR Adaptive Loops (K <= 3) with Coconut Superposition & lCKA
            loop_out = self.loop_cell(
                h_agg,
                h_anchor=h_final,
                valid_mask=valid_row_mask,
                noise_energy=ext_noise,
            )
            z_loop: Tensor = loop_out["z_out"]
            step_latents: list[Tensor] = loop_out["step_latents"]

            # 3. Near-zero residual bridge back onto base champion manifold
            #    When preserve_phase_norm=True (F2 holographic preset), preserves per-pair complex
            #    phase norms while allowing tangential holographic phase refinement!
            g_out = self._out_gate_cap * torch.tanh(self.raw_out_gate.to(dtype))
            z_norm = self.out_latent_norm(z_loop)
            h_delta = F.linear(z_norm, self.out_latent_proj.weight.to(dtype))
            if self.config.preserve_phase_norm:
                h_refined = _phase_norm_preserving_residual(
                    h_final, g_out * h_delta, eps=self.config.eps
                )
            else:
                h_refined = h_final + g_out * h_delta
            out["final_hidden"] = h_refined

            delta_alpha = F.linear(
                z_norm,
                self.alpha_delta_head.weight.to(dtype),
                self.alpha_delta_head.bias.to(dtype),
            )
            delta_q = F.linear(
                z_norm,
                self.quantile_delta_head.weight.to(dtype),
                self.quantile_delta_head.bias.to(dtype),
            ).view(z_norm.shape[0], self.n_horizons, self.n_quantiles)

            base_alpha_ref: Tensor | None = None
            if isinstance(out.get("alpha"), Tensor):
                a_base = _sanitize(out["alpha"].to(dtype))
                base_alpha_ref = a_base
                h_a = a_base.shape[-1]
                out["alpha"] = a_base + g_out * delta_alpha[:, :h_a]

            if isinstance(out.get("pred_return"), Tensor):
                p_base = _sanitize(out["pred_return"].to(dtype))
                if base_alpha_ref is None:
                    base_alpha_ref = p_base
                h_p = p_base.shape[-1]
                out["pred_return"] = p_base + g_out * delta_alpha[:, :h_p]

            if isinstance(out.get("quantiles"), Tensor):
                q_base = _sanitize(out["quantiles"].to(dtype))
                h_q = q_base.shape[-2]
                q_n = q_base.shape[-1]
                q_shift = delta_alpha[:, :h_q].unsqueeze(-1) + 0.25 * delta_q[:, :h_q, :q_n]
                q_new = q_base + g_out * q_shift
                out["quantiles"] = torch.cummax(q_new, dim=-1).values

            # 4. Huginn Coda-Lens Deep Supervision + Unsupervised Loop Regularization
            # Strictly causal: target_returns NEVER affects predictions, and during eval()
            # target_returns is never read even for interloop_aux_loss.
            aux_unsup = (
                float(self.config.w_lcka) * loop_out["lcka_loss"]
                + float(self.config.w_ponder) * loop_out["ponder_kl"]
                + float(self.config.w_ortho) * loop_out["ortho_loss"]
            )

            target_returns = batch.get("target_returns") if isinstance(batch, Mapping) else None
            use_targets = (
                self.training
                and isinstance(target_returns, Tensor)
                and target_returns.shape[0] == h_final.shape[0]
            )
            marginal_gain_loss = torch.zeros((), device=device, dtype=dtype)
            if use_targets:
                ds_out = self.deep_supervision(
                    step_latents, target_returns, valid_mask=valid_row_mask
                )
                ds_loss = ds_out["loss"]
                interloop_aux_loss = aux_unsup + float(self.config.w_deep_sup) * ds_loss
                # Ouro Stage-II detached marginal-gain halting supervision (arXiv:2510.25741 §3.3)
                if float(self.config.marginal_gain_weight) > 0.0 and self.config.max_loops >= 2:
                    l_stop = ds_out["per_asset_step_losses"].detach()  # [N, K]
                    gain = F.relu(l_stop[:, :-1] - l_stop[:, 1:])  # [N, K-1]
                    cont_tgt = torch.sigmoid(
                        (
                            float(self.config.marginal_gain_slope)
                            * (gain - float(self.config.marginal_gain_gamma))
                        ).clamp(-15.0, 15.0)
                    )
                    cont_prob = (1.0 - loop_out["halt_lambdas"]).clamp(1e-5, 1.0 - 1e-5)
                    bce_mg = F.binary_cross_entropy(cont_prob, cont_tgt, reduction="none")
                    marginal_gain_loss = (
                        bce_mg.mean(dim=-1, keepdim=True) * valid_row_mask
                    ).sum() / valid_row_mask.sum().clamp(min=1.0)
                    interloop_aux_loss = (
                        interloop_aux_loss
                        + float(self.config.marginal_gain_weight) * marginal_gain_loss
                    )
            else:
                pseudo_target = (
                    base_alpha_ref.detach()
                    if base_alpha_ref is not None
                    else torch.zeros(
                        (h_final.shape[0], self.n_horizons), device=device, dtype=dtype
                    )
                )
                ds_out = self.deep_supervision(
                    step_latents, pseudo_target, valid_mask=valid_row_mask
                )
                ds_loss = ds_out["loss"]
                interloop_aux_loss = aux_unsup + (0.05 * float(self.config.w_deep_sup)) * ds_loss

            out["interloop_aux_loss"] = interloop_aux_loss
            out["interloop_mean_depth"] = loop_out["mean_depth"]
            out["interloop_lcka"] = loop_out["lcka"]
            out["interloop_depth_weights"] = depth_weights

            diag = dict(out["diagnostics"]) if isinstance(out.get("diagnostics"), Mapping) else {}
            diag["interloop_family"] = self.family_name
            diag["interloop_n_taps"] = len(captured_states)
            diag["interloop_max_loops"] = self.config.max_loops
            diag["interloop_expected_depth"] = loop_out["expected_depth"]
            diag["interloop_halt_probs"] = loop_out["halt_probs"]
            diag["interloop_birkhoff_matrix"] = birkhoff_mat
            diag["interloop_mean_noise_energy"] = loop_out["mean_noise_energy"]
            diag["interloop_lcka_loss"] = loop_out["lcka_loss"]
            diag["interloop_ponder_kl"] = loop_out["ponder_kl"]
            diag["interloop_ortho_loss"] = loop_out["ortho_loss"]
            diag["interloop_deep_sup_loss"] = ds_loss
            diag["interloop_marginal_gain_loss"] = marginal_gain_loss
            diag["interloop_step_weights"] = ds_out["step_weights"]
            diag["interloop_preserve_phase_norm"] = bool(self.config.preserve_phase_norm)
            diag["interloop_residual_scale_init"] = self.config.residual_scale_init
            diag["interloop_out_gate_cap"] = float(self._out_gate_cap)
            diag["interloop_use_huginn_concat_adapter"] = bool(
                self.config.use_huginn_concat_adapter
            )
            diag["interloop_depth_scale_alpha"] = float(self.config.depth_scale_alpha)
            diag["interloop_tbptt_grad_steps"] = self.config.tbptt_grad_steps
            diag["interloop_prior_kind"] = str(self.config.prior_kind)
            diag["interloop_use_nonneg_mhc_readout"] = bool(self.config.use_nonneg_mhc_readout)
            diag["interloop_enabled"] = True
            out["diagnostics"] = diag

            return out


def wrap_family_with_interloop(
    base_model: nn.Module,
    family_name: str,
    config: IntermediateDepthComputeConfig | None = None,
) -> IntermediateLoopFamilyWrapper:
    """Wrap ANY official F1..F5 model with Wave-7F v2 Noise-Aware Birkhoff-AttnRes Recurrent Depth.

    Automatically aligns `(hidden_dim, n_horizons, n_quantiles)` to `base_model`, applies Wave-7F v2
    evidence-calibrated family presets when `config is None` (`F3`: `max_loops=1` pure
    Birkhoff-AttnRes without stacking redundant outer loops > 3; `F2`: holographic complex-pair
    phase-norm preservation + conservative `residual_scale_init=0.05`), validates
    `1 <= max_loops <= 3` (Chapter 14 inverted-U law), and places all newly created wrapper
    parameters on the same device as `base_model`.
    """
    resolved_family = resolve_interloop_family_name(family_name)
    inferred_d, inferred_h, inferred_q = _infer_base_model_dims(base_model)

    if config is None:
        resolved_cfg = get_interloop_family_preset(
            resolved_family,
            hidden_dim=inferred_d,
            n_horizons=inferred_h,
            n_quantiles=inferred_q,
        )
    else:
        if not isinstance(config, IntermediateDepthComputeConfig):
            got = type(config).__name__
            raise TypeError(f"config must be IntermediateDepthComputeConfig or None, got {got}")
        resolved_cfg = replace(
            config,
            hidden_dim=inferred_d if config.hidden_dim != inferred_d else config.hidden_dim,
            n_horizons=inferred_h if config.n_horizons != inferred_h else config.n_horizons,
            n_quantiles=inferred_q if config.n_quantiles != inferred_q else config.n_quantiles,
        )

    wrapper = IntermediateLoopFamilyWrapper(base_model, resolved_family, resolved_cfg)

    first_param = next(base_model.parameters(), None)
    if first_param is not None:
        target_dev = first_param.device
        for name, sub in wrapper.named_children():
            if name != "base_model":
                sub.to(device=target_dev)
        if wrapper.raw_out_gate.device != target_dev:
            wrapper.raw_out_gate.data = wrapper.raw_out_gate.data.to(device=target_dev)

    return wrapper
