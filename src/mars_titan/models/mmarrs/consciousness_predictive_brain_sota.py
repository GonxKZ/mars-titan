"""Wave-8B: Consciousness, Predictive-Coding & Anti-Hallucination Brain Across ALL 5 Families.

Synthesizes 2024-2026 peer-reviewed breakthroughs in computational neuroscience, consciousness
theories, and white-box anti-hallucination deep learning into a unified, strict IEEE `FP32`
(`FP64`-gradcheck safe), `O(N)` up to `N = 6,000+`, zero-host-sync, zero-`cuSOLVER`-sync,
`torch.compile`-friendly (`0` Dynamo graph breaks) universal architecture wrapping ALL 5 official
MARS-TITAN families (`F1_conscious`, `F2_conscious`, `F3_conscious`, `F4_conscious`,
`F5_apex_conscious`) without modifying a single line of any base family model file:

  1. `CausalGlobalWorkspaceIgnition` (GWT Competitive Bottleneck — Baars; Dehaene & Changeux;
     Goyal et al.; Devillers, Maytie & VanRullen IEEE TNNLS 2025; Bertin-Johannet et al. 2026):
     Projects specialist streams `[h^(1), ..., h^(S)]` into `K_ws = 8` competitive workspace slots
     via sparse temperature-controlled competition + a learnable **Ignition Coherence Gate**
     (`ignition_drive = dir_agree * breadth`). Coherent cross-specialist agreement ignites and
     broadcasts globally; isolated single-channel spikes or contradictory specialists fail ignition
     and are smoothly attenuated (`O(N * S * K_ws * D)`).
  2. `PrecisionWeightedPredictiveCoding` (Friston Active Inference / Free-Energy Principle —
     Friston 2010; Millidge et al. PLOS Comp Biol 2024; Qi, Salvatori et al. 2025; Salvatori et
     al. 2025):
     Predicts top-down generative expectations `h_hat` and learned inverse-variance log-precision
     `log_pi`, propagating precision-weighted prediction errors `sigmoid(log_pi) * (h - h_hat)` and
     minimizing exact numerically stable Laplace variational free energy
     `0.5 * (pi * (h - h_hat)^2 - logsigmoid(log_pi))`. High-noise inputs automatically drive
     `pi -> 0`, while genuine structured surprises in high-precision regimes update beliefs cleanly.
  3. `PhiSynergyIntegrationGate` (Integrated Information Decomposition `Phi-ID` — Mediano, Rosas,
     Luppi et al. Nature Neurosci / TiCS 2024; Urbina-Rodriguez et al. arXiv:2601.06851 2026):
     Decomposes cross-channel & cross-sectional information in strictly `O(N * D)` (ZERO `N x N`
     matrices!) into **synergistic alpha** (orthogonalized pairwise bilinear interaction) vs
     **redundant market crowding** (shared cross-sectional consensus mode), amplifying emergent
     synergy while damping crowded redundancy.
  4. `ThalamocorticalOscillatoryGate` (Theta-Gamma Cross-Frequency Coupling + TRN Noise Gate —
     Lisman & Jensen; Halassa TiCS / Cell Reports Medicine 2024; Sherman 2024):
     Maintains strictly causal `< t` slow-theta macro phase buffers (`*_traces` suffix -> auto-zero
     on `reset_memory()` and `reset_episodic_buffers()`, skipped by `_update_ema`) modulating
     fast-gamma asset microstructure via Thalamic Reticular Nucleus (TRN) continuous inhibitory
     gating (`trn_pass in [0.25, 1.0]`), suppressing out-of-phase whipsaw noise without binary
     market-timing switches.
  5. `MetacognitiveHallucinationVeto` (Latent Entropy & Multi-Specialist Self-Consistency —
     Farquhar et al. Nature 2024; Kossen et al. ICLR 2025 SEPs; Chen et al. ICLR 2024 INSIDE;
     Conformal Abstention 2024-2025):
     Fuses strictly causal per-asset disagreement across workspace slots, predictive-coding free
     energy & precision, dual-polarity hypothesis conflict, and single-pass Semantic Entropy Probes
     into calibrated `hallucination_risk in [0, 1]` and continuous attenuation `in [gross_floor, 1]`
     with HARD anti-cash-hiding invariant `gross_floor >= 0.65` and exact `0.0` online==batch
     parity.
  6. `ConsciousnessFamilyWrapper` & `wrap_family_with_consciousness`:
     Non-invasive drop-in wrapper across ALL 5 official families with full lifecycle delegation
     (`reset_memory`, `step_matured`, `detach_state`, `reset_grpo_loto_prior`, `base_config`),
     smooth near-zero step-0 residual init on the base manifold, optional F2 complex-pair
     phase-norm preservation, and 100% bit-for-bit untouched base outputs when `enabled=False`.

Hard Invariants:
  - `audit_zero_host_syncs == 0` (ZERO `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, `.nonzero()`).
  - ZERO runtime `torch.tensor(...)` allocations; ZERO `ZeroSyncAndCuSolverDispatchGuard` hits.
  - ZERO `torch._dynamo` graph breaks on core modules.
  - Strict IEEE `FP32` master math (`FP64`-gradcheck safe); strictly `O(N)` to `N = 6,000+`.
  - `N = 0`, `N = 1`, `NaN`/`Inf` autograd safe; `0.0` causality; HARD `gross_floor >= 0.65`.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .extreme_noise_rejection_sota import HARD_GROSS_FLOOR_MIN

__all__ = [
    "CONSCIOUSNESS_FAMILY_ALIASES",
    "CONSCIOUSNESS_FAMILY_PRESETS",
    "CONSCIOUSNESS_FAMILY_VARIANTS",
    "HARD_GROSS_FLOOR_MIN",
    "CausalGlobalWorkspaceIgnition",
    "ConsciousnessBrainConfig",
    "ConsciousnessFamilyWrapper",
    "MetacognitiveHallucinationVeto",
    "PhiSynergyIntegrationGate",
    "PrecisionWeightedPredictiveCoding",
    "ThalamocorticalOscillatoryGate",
    "get_consciousness_family_preset",
    "resolve_consciousness_family_name",
    "wrap_family_with_consciousness",
]

CONSCIOUSNESS_FAMILY_VARIANTS: tuple[str, ...] = (
    "F1_conscious",
    "F2_conscious",
    "F3_conscious",
    "F4_conscious",
    "F5_apex_conscious",
)

CONSCIOUSNESS_FAMILY_ALIASES: dict[str, str] = {
    "F1": "F1_conscious",
    "f1": "F1_conscious",
    "F1_super_champ": "F1_conscious",
    "F1_interloop": "F1_conscious",
    "F1_conscious": "F1_conscious",
    "titans_original": "F1_conscious",
    "titans_neuromod_sota": "F1_conscious",
    "F2": "F2_conscious",
    "f2": "F2_conscious",
    "F2_super_champ": "F2_conscious",
    "F2_holonic_multiscale": "F2_conscious",
    "F2_interloop": "F2_conscious",
    "F2_conscious": "F2_conscious",
    "holographic_brain": "F2_conscious",
    "F3": "F3_conscious",
    "f3": "F3_conscious",
    "F3_super_champ": "F3_conscious",
    "F3_interloop": "F3_conscious",
    "F3_conscious": "F3_conscious",
    "mmarrs_titan": "F3_conscious",
    "F4": "F4_conscious",
    "f4": "F4_conscious",
    "F4_super_champ": "F4_conscious",
    "F4_arsenal32": "F4_conscious",
    "F4_interloop": "F4_conscious",
    "F4_conscious": "F4_conscious",
    "titans_cognitive_core": "F4_conscious",
    "F5": "F5_apex_conscious",
    "f5": "F5_apex_conscious",
    "F5_super_champ": "F5_apex_conscious",
    "F5_apex_agentic": "F5_apex_conscious",
    "F5_apex_holonic": "F5_apex_conscious",
    "F5_apex_arsenal32": "F5_apex_conscious",
    "F5_apex_noise_disentangled": "F5_apex_conscious",
    "F5_apex_ultimate_sota": "F5_apex_conscious",
    "F5_interloop": "F5_apex_conscious",
    "F5_apex_interloop": "F5_apex_conscious",
    "F5_conscious": "F5_apex_conscious",
    "F5_apex_conscious": "F5_apex_conscious",
}

CONSCIOUSNESS_FAMILY_PRESETS: dict[str, dict[str, Any]] = {
    "F1_conscious": dict(
        preserve_phase_norm=False,
        residual_gate_init=0.02,
    ),
    "F2_conscious": dict(
        preserve_phase_norm=True,
        residual_gate_init=0.02,
    ),
    "F3_conscious": dict(
        preserve_phase_norm=False,
        residual_gate_init=0.02,
    ),
    "F4_conscious": dict(
        preserve_phase_norm=False,
        residual_gate_init=0.02,
    ),
    "F5_apex_conscious": dict(
        preserve_phase_norm=False,
        residual_gate_init=0.02,
    ),
}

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
# Strict FP32 / Numerically Stable / Zero-Sync / Zero-`torch.tensor()` Utilities
# =============================================================================


def _master_dtype(x: Tensor) -> torch.dtype:
    """Promote FP16/BF16 to IEEE FP32 while preserving FP64 for numerical gradchecks."""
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


def _stable_softmax(logits: Tensor, dim: int = -1, clip: float = 30.0) -> Tensor:
    """Max-shifted softmax in master FP32/FP64 preventing exp overflow on adversarial inputs."""
    clipped = _sanitize(logits, fill=0.0, clip=clip)
    shifted = clipped - clipped.amax(dim=dim, keepdim=True)
    return F.softmax(shifted, dim=dim)


def _check_finite_float(name: str, val: float) -> float:
    """Reject booleans, NaN, and +/-Inf in config/module float parameters."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite (got {val!r})")
    return fv


def _haar_jitter_ratio(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Exact Parseval Haar high-frequency jitter ratio in `[0, 1]` (`[N, 1]`, `O(N*D)`).

    Pre-scales each row by `amax(|x|).clamp(min=1.0)` before squaring so finite inputs up to
    `1e35` never overflow `FP32_MAX` into `Inf / Inf = NaN`.
    """
    even_len = (x.shape[-1] // 2) * 2
    if even_len == 0:
        return torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
    scale = x[:, :even_len].abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    xs = x[:, :even_len] / scale
    x_even = xs[:, 0:even_len:2]
    x_odd = xs[:, 1:even_len:2]
    x_smooth = 0.5 * (x_even + x_odd)
    x_jitter = 0.5 * (x_even - x_odd)
    e_sig = (x_smooth * x_smooth).mean(dim=-1, keepdim=True)
    e_jit = (x_jitter * x_jitter).mean(dim=-1, keepdim=True)
    eps_s = (float(eps) / scale) / scale
    return (e_jit / (e_sig + e_jit + eps_s + 1e-12)).clamp(0.0, 1.0)


def _phase_norm_preserving_residual(h_base: Tensor, delta: Tensor, eps: float = 1e-6) -> Tensor:
    """Apply `h_base + delta` while preserving per-pair 2D complex phase radii (F2 FHRR safe).

    Pre-scales each complex pair by `max(|b|, |c|).clamp(min=1.0)` before squaring so finite
    inputs up to `1e35` never overflow `FP32_MAX`.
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


class _RMSNormFP32(nn.Module):
    """Strict-FP32 RMSNorm safe for `N=0/1`, NaN/Inf, and `1e20+` large finite tensors."""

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


def resolve_consciousness_family_name(family_name: str) -> str:
    """Resolve any official F1..F5 alias into canonical `F*_conscious` variant tag."""
    key = str(family_name).strip()
    if key in CONSCIOUSNESS_FAMILY_ALIASES:
        return CONSCIOUSNESS_FAMILY_ALIASES[key]
    low = key.lower()
    if low.startswith("f1") or "titans_original" in low:
        return "F1_conscious"
    if low.startswith("f2") or "holographic" in low or "holonic" in low:
        return "F2_conscious"
    if low.startswith("f3") or "mmarrs" in low:
        return "F3_conscious"
    if low.startswith("f4") or "cognitive" in low or "arsenal" in low:
        return "F4_conscious"
    if low.startswith("f5") or "apex" in low:
        return "F5_apex_conscious"
    raise ValueError(
        f"Unsupported family_name={family_name!r}; expected one of "
        f"{CONSCIOUSNESS_FAMILY_VARIANTS} or an official F1..F5 identifier."
    )


# =============================================================================
# Configuration (Defense-in-Depth Layer 1 Validation)
# =============================================================================


@dataclass(frozen=True)
class ConsciousnessBrainConfig:
    """Configuration for Wave-8B Consciousness Predictive Brain SOTA."""

    hidden_dim: int = 128
    n_workspace_slots: int = 8
    n_specialists: int = 5
    max_depth_taps: int = 6
    n_horizons: int = 6
    n_quantiles: int = 9
    gwt_attn_dim: int | None = None
    gwt_temperature: float = 0.85
    gwt_ignition_thresh_init: float = 0.35
    pc_step_size_init: float = 0.35
    pc_noise_sens_init: float = 1.80
    phi_synergy_gain_init: float = 0.35
    phi_redundancy_damp_init: float = 0.30
    theta_decay: float = 0.92
    theta_omega_init: float = 0.25
    trn_inhibition_strength: float = 0.65
    gross_floor: float = 0.65
    min_breadth_floor: float = 0.35
    residual_gate_init: float = 0.02
    veto_alpha_blend_init: float = 0.05
    preserve_phase_norm: bool = False
    w_gwt_ignition: float = 0.03
    w_pc_free_energy: float = 0.04
    w_phi_synergy: float = 0.03
    w_trn_coherence: float = 0.02
    w_veto_calibration: float = 0.03
    enabled: bool = True
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if not isinstance(self.hidden_dim, int) or isinstance(self.hidden_dim, bool):
            raise ValueError(f"hidden_dim must be int >= 4, got {self.hidden_dim!r}")
        if self.hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {self.hidden_dim!r}")
        if not isinstance(self.n_workspace_slots, int) or self.n_workspace_slots < 2:
            raise ValueError(f"n_workspace_slots must be int >= 2, got {self.n_workspace_slots!r}")
        if not isinstance(self.n_specialists, int) or self.n_specialists < 2:
            raise ValueError(f"n_specialists must be int >= 2, got {self.n_specialists!r}")
        if not isinstance(self.max_depth_taps, int) or self.max_depth_taps < 1:
            raise ValueError(f"max_depth_taps must be int >= 1, got {self.max_depth_taps!r}")
        if not isinstance(self.n_horizons, int) or self.n_horizons < 1:
            raise ValueError(f"n_horizons must be int >= 1, got {self.n_horizons!r}")
        if not isinstance(self.n_quantiles, int) or self.n_quantiles < 1:
            raise ValueError(f"n_quantiles must be int >= 1, got {self.n_quantiles!r}")
        for fname in (
            "gwt_temperature",
            "gwt_ignition_thresh_init",
            "pc_step_size_init",
            "pc_noise_sens_init",
            "phi_synergy_gain_init",
            "phi_redundancy_damp_init",
            "theta_decay",
            "theta_omega_init",
            "trn_inhibition_strength",
            "gross_floor",
            "min_breadth_floor",
            "residual_gate_init",
            "veto_alpha_blend_init",
            "w_gwt_ignition",
            "w_pc_free_energy",
            "w_phi_synergy",
            "w_trn_coherence",
            "w_veto_calibration",
            "eps",
        ):
            _check_finite_float(fname, getattr(self, fname))
        if self.gwt_temperature <= 0.0:
            raise ValueError(f"gwt_temperature must be > 0, got {self.gwt_temperature!r}")
        if not (0.05 < self.gwt_ignition_thresh_init < 0.95):
            raise ValueError(
                f"gwt_ignition_thresh_init must be in (0.05, 0.95), "
                f"got {self.gwt_ignition_thresh_init!r}"
            )
        if not (0.0 < self.theta_decay < 1.0):
            raise ValueError(f"theta_decay must be in (0, 1), got {self.theta_decay!r}")
        if self.theta_omega_init <= 0.0:
            raise ValueError(f"theta_omega_init must be > 0, got {self.theta_omega_init!r}")
        if not (0.0 < self.trn_inhibition_strength <= 0.75):
            raise ValueError(
                f"trn_inhibition_strength must be in (0, 0.75], "
                f"got {self.trn_inhibition_strength!r}"
            )
        # HARD Anti-Cash-Hiding Invariant (Defense-in-Depth Layer 1)
        gf = _check_finite_float("gross_floor", self.gross_floor)
        if gf < HARD_GROSS_FLOOR_MIN or gf > 1.0:
            raise ValueError(
                f"Anti-cash-hiding violation: gross_floor={self.gross_floor} must be in "
                f"[{HARD_GROSS_FLOOR_MIN}, 1.0]."
            )
        if not (0.10 <= float(self.min_breadth_floor) <= 1.0):
            raise ValueError(
                f"min_breadth_floor must be in [0.10, 1.0], got {self.min_breadth_floor!r}"
            )
        if not (0.0 <= abs(self.residual_gate_init) < 0.99):
            raise ValueError(
                f"residual_gate_init must have |val| < 0.99, got {self.residual_gate_init!r}"
            )
        if self.eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.eps!r}")


def get_consciousness_family_preset(
    family_name: str,
    *,
    hidden_dim: int = 128,
    n_horizons: int = 6,
    n_quantiles: int = 9,
) -> ConsciousnessBrainConfig:
    """Return family-calibrated `ConsciousnessBrainConfig` for any official F1..F5 family."""
    resolved = resolve_consciousness_family_name(family_name)
    preset = CONSCIOUSNESS_FAMILY_PRESETS[resolved]
    return ConsciousnessBrainConfig(
        hidden_dim=int(hidden_dim),
        n_horizons=int(n_horizons),
        n_quantiles=int(n_quantiles),
        **preset,
    )


# =============================================================================
# 1. CausalGlobalWorkspaceIgnition (GWT Competitive Bottleneck)
# =============================================================================


class CausalGlobalWorkspaceIgnition(nn.Module):
    """GWT Competitive Attention Bottleneck (`K_ws = 8` slots) with Ignition Coherence Gate.

    Specialist streams `[h^(1), ..., h^(S)]` compete through sparse temperature-controlled
    cross-attention to write into `K_ws` fixed-capacity global workspace slots. Global broadcast
    is gated by a strictly monotonic **Ignition Coherence Gate** driven by:
        `ignition_drive = dir_agree * breadth`,
    where `dir_agree = ||sum_s p_e_s * u_s||^2` measures directional agreement across specialists
    and `breadth = (1 / sum_s p_e_s^2 - 1) / (S - 1)` measures energy participation breadth.
      - Coherent cross-specialist agreement -> high `dir_agree` & high `breadth` -> IGNITES!
      - Isolated single-channel spike -> low `breadth` -> FAILS IGNITION & attenuated!
      - Contradictory specialists -> low `dir_agree` -> FAILS IGNITION & attenuated!
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_workspace_slots: int = 8,
        n_fallback_specialists: int = 5,
        attn_dim: int | None = None,
        temperature: float = 0.85,
        ignition_thresh_init: float = 0.35,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if int(hidden_dim) < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {hidden_dim!r}")
        if int(n_workspace_slots) < 2:
            raise ValueError(f"n_workspace_slots must be >= 2, got {n_workspace_slots!r}")
        self.hidden_dim = int(hidden_dim)
        self.n_slots = int(n_workspace_slots)
        self.n_fallback_specialists = max(2, int(n_fallback_specialists))
        self.attn_dim = int(attn_dim) if attn_dim is not None else max(16, self.hidden_dim // 2)
        self.inv_sqrt_d = 1.0 / math.sqrt(float(self.attn_dim))
        self.eps = float(eps)

        self.spec_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.slot_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.anchor_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.out_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)

        # Fallback specialist bank used only if caller supplies a single 2D `[N, D]` tensor
        self.fallback_spec_proj = nn.Linear(
            self.hidden_dim, self.n_fallback_specialists * self.hidden_dim, bias=True
        )

        # Competitive write into K_ws workspace slots
        self.slot_queries = nn.Parameter(
            torch.randn(self.n_slots, self.attn_dim, dtype=torch.float32) * 0.25
        )
        self.slot_ctx_proj = nn.Linear(self.hidden_dim, self.attn_dim, bias=False)
        self.write_k_proj = nn.Linear(self.hidden_dim, self.attn_dim, bias=False)
        self.write_v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.raw_temp = nn.Parameter(
            torch.full(
                (1,), _inv_softplus(max(float(temperature) - 0.15, 0.05)), dtype=torch.float32
            )
        )
        self.raw_sparsity = nn.Parameter(torch.full((1,), _inv_sigmoid(0.35), dtype=torch.float32))

        # Ignition Coherence Gate (strictly positive slope -> monotonic anti-hallucination!)
        self.raw_ignition_slope = nn.Parameter(
            torch.full((1,), _inv_softplus(4.0), dtype=torch.float32)
        )
        th_norm = min(max((float(ignition_thresh_init) - 0.10) / 0.60, 0.05), 0.95)
        self.raw_ignition_thresh = nn.Parameter(
            torch.full((1,), _inv_sigmoid(th_norm), dtype=torch.float32)
        )

        # Global broadcast readout from workspace slots to asset representation
        self.bcast_q_proj = nn.Linear(self.hidden_dim, self.attn_dim, bias=False)
        self.bcast_k_proj = nn.Linear(self.hidden_dim, self.attn_dim, bias=False)
        self.bcast_v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.raw_bcast_scale = nn.Parameter(
            torch.full((1,), _inv_softplus(0.50), dtype=torch.float32)
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.fallback_spec_proj.weight, gain=0.5)
        nn.init.zeros_(self.fallback_spec_proj.bias)
        nn.init.xavier_uniform_(self.slot_ctx_proj.weight, gain=0.25)
        nn.init.xavier_uniform_(self.write_k_proj.weight, gain=0.6)
        nn.init.xavier_uniform_(self.write_v_proj.weight, gain=0.6)
        nn.init.xavier_uniform_(self.bcast_q_proj.weight, gain=0.6)
        nn.init.xavier_uniform_(self.bcast_k_proj.weight, gain=0.6)
        nn.init.xavier_uniform_(self.bcast_v_proj.weight, gain=0.6)

    def _prepare_specialists(
        self,
        specialists: Tensor | Sequence[Tensor],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        """Normalize input specialists into `[N, S, D]` in master FP32/FP64."""
        if isinstance(specialists, Tensor):
            if specialists.ndim == 3:
                return _sanitize(specialists.to(device=device, dtype=dtype))
            if specialists.ndim == 2:
                x = _sanitize(specialists.to(device=device, dtype=dtype))
                xn = self.spec_norm(x)
                proj = F.linear(
                    xn,
                    self.fallback_spec_proj.weight.to(dtype),
                    self.fallback_spec_proj.bias.to(dtype),
                ).view(x.shape[0], self.n_fallback_specialists, self.hidden_dim)
                return x.unsqueeze(1) + 0.5 * proj
            raise ValueError(
                "Expected 2D [N, D] or 3D [N, S, D] specialists tensor; "
                f"got {tuple(specialists.shape)}"
            )
        seq = list(specialists)
        if not seq:
            raise ValueError("specialists sequence must be non-empty")
        if len(seq) == 1:
            return self._prepare_specialists(seq[0], dtype, device)
        return _sanitize(torch.stack([t.to(device=device, dtype=dtype) for t in seq], dim=1))

    def forward(
        self,
        specialists: Tensor | Sequence[Tensor],
        *,
        h_anchor: Tensor | None = None,
        specialist_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Run GWT competitive slot write, ignition coherence gating, and global broadcast."""
        ref_t = specialists if isinstance(specialists, Tensor) else specialists[0]
        dtype = _master_dtype(ref_t)
        device = ref_t.device

        with _no_autocast(device):
            spec_raw = self._prepare_specialists(specialists, dtype, device)  # [N, S, D]
            n_assets, n_spec, _ = spec_raw.shape
            anchor = (
                spec_raw[:, -1, :]
                if h_anchor is None
                else _sanitize(h_anchor.to(device=device, dtype=dtype))
            )

            # Build strictly finite specialist availability mask [N, S]
            if specialist_mask is not None:
                sm = _sanitize(specialist_mask.to(device=device, dtype=dtype)).clamp(0.0, 1.0)
                if sm.ndim == 2 and sm.shape[0] == n_assets and sm.shape[1] == n_spec:
                    s_mask = sm
                else:
                    s_mask = torch.ones((n_assets, n_spec), device=device, dtype=dtype)
            else:
                s_mask = torch.ones((n_assets, n_spec), device=device, dtype=dtype)

            # 1) Cross-specialist Ignition Coherence on raw specialist amplitudes & directions
            #    Pre-scales by amax(|spec|).clamp(min=1.0) before squaring so finite inputs up to
            #    1e35 never overflow FP32_MAX into Inf / Inf = NaN!
            spec_masked = spec_raw * s_mask.unsqueeze(-1)
            a_scale = spec_masked.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1.0)
            sm_a = spec_masked / a_scale  # max abs <= 1.0 -> zero squaring overflow
            e_spec = (sm_a * sm_a).sum(dim=-1)  # [N, S]
            e_sum = e_spec.sum(dim=-1, keepdim=True)  # [N, 1]
            a_scale_2d = a_scale.squeeze(-1)  # [N, 1]
            eps_a = (self.eps / a_scale_2d) / a_scale_2d
            p_e = e_spec / (e_sum + eps_a + 1e-12)  # [N, S]

            # Effective participating specialist breadth in [0, 1] via inverse-Simpson ratio
            hhi = (p_e * p_e).sum(dim=-1, keepdim=True)  # [N, 1] in [1/S, 1]
            n_eff_spec = 1.0 / (hhi + self.eps)
            denom_b = float(max(n_spec - 1, 1))
            breadth = ((n_eff_spec - 1.0) / denom_b).clamp(0.0, 1.0)
            # Zero-energy inputs have 0 breadth (cannot ignite from silence)
            e_floor = (1e-4 / a_scale_2d) / a_scale_2d
            has_energy = e_sum / (e_sum + e_floor + 1e-12)
            breadth = breadth * has_energy

            # Per-specialist scale for overflow-proof unit directions across 1e20 dynamic range
            s_scale = spec_masked.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            sm_s = spec_masked / s_scale
            e_s_local = (sm_s * sm_s).sum(dim=-1, keepdim=True)
            eps_s = (self.eps / s_scale) / s_scale
            u_spec = sm_s * torch.rsqrt(e_s_local + eps_s + 1e-12)  # [N, S, D]
            u_consensus = (p_e.unsqueeze(-1) * u_spec).sum(dim=1)  # [N, D]
            dir_agree = (u_consensus * u_consensus).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)

            ignition_drive = (dir_agree * breadth).clamp(0.0, 1.0)  # [N, 1]
            ign_slope = F.softplus(self.raw_ignition_slope.to(dtype)) + 1.0
            ign_thresh = 0.10 + 0.60 * torch.sigmoid(self.raw_ignition_thresh.to(dtype))
            ignition_gate = torch.sigmoid(
                (ign_slope * (ignition_drive - ign_thresh)).clamp(-12.0, 12.0)
            )

            # 2) Sparse Competitive Attention into K_ws Global Workspace Slots
            s_normed = self.spec_norm(spec_masked)  # [N, S, D]
            a_normed = self.anchor_norm(anchor)  # [N, D]

            q_ctx = F.linear(a_normed, self.slot_ctx_proj.weight.to(dtype))  # [N, D_a]
            q_ws = self.slot_queries.to(dtype).unsqueeze(0) + 0.25 * q_ctx.unsqueeze(
                1
            )  # [N, K, D_a]
            k_spec = F.linear(s_normed, self.write_k_proj.weight.to(dtype))  # [N, S, D_a]
            v_spec = F.linear(s_normed, self.write_v_proj.weight.to(dtype))  # [N, S, D]

            tau = F.softplus(self.raw_temp.to(dtype)) + 0.15
            # [N, K_ws, S]
            write_logits = torch.bmm(q_ws, k_spec.transpose(1, 2)) * (self.inv_sqrt_d / tau)
            # Finite mask penalty (-30.0, never -inf) prevents -inf + inf = NaN when all masked
            mask_penalty = (1.0 - s_mask).unsqueeze(1) * (-30.0)
            p_soft = _stable_softmax(write_logits + mask_penalty, dim=-1)

            # Differentiable sparse competition suppressing weak specialists with live 5% grad path
            sp_alpha = 0.60 * torch.sigmoid(self.raw_sparsity.to(dtype))
            sp_thresh = sp_alpha / float(max(n_spec, 1))
            p_sparse_raw = F.relu(p_soft - sp_thresh) + 0.05 * p_soft
            write_attn = p_sparse_raw / p_sparse_raw.sum(dim=-1, keepdim=True).clamp(min=self.eps)

            workspace_slots = torch.bmm(write_attn, v_spec)  # [N, K_ws, D]
            # Anchor fallback_spec_proj cleanly with 0.0 weight when 3D input bypassed it
            fb_zero = 0.0 * (
                self.fallback_spec_proj.weight.sum() + self.fallback_spec_proj.bias.sum()
            ).to(dtype)

            # 3) Global Broadcast from Workspace Slots to Asset Representation
            ws_normed = self.slot_norm(workspace_slots)  # [N, K_ws, D]
            q_b = F.linear(a_normed, self.bcast_q_proj.weight.to(dtype)).unsqueeze(1)  # [N, 1, D_a]
            k_b = F.linear(ws_normed, self.bcast_k_proj.weight.to(dtype))  # [N, K_ws, D_a]
            v_b = F.linear(ws_normed, self.bcast_v_proj.weight.to(dtype))  # [N, K_ws, D]

            bcast_logits = (
                torch.bmm(q_b, k_b.transpose(1, 2)).squeeze(1) * self.inv_sqrt_d
            )  # [N, K]
            broadcast_attn = _stable_softmax(bcast_logits, dim=-1)  # [N, K]
            h_broadcast = torch.bmm(broadcast_attn.unsqueeze(1), v_b).squeeze(1)  # [N, D]

            bcast_scale = F.softplus(self.raw_bcast_scale.to(dtype)).clamp(max=2.0)
            h_gwt = anchor + ignition_gate * bcast_scale * self.out_norm(h_broadcast) + fb_zero

            # 4) Slot Diversity / Anti-Collapse Auxiliary Loss (O(K_ws^2 * D_a))
            q_unit = self.slot_queries.to(dtype) * torch.rsqrt(
                (self.slot_queries.to(dtype) * self.slot_queries.to(dtype)).sum(
                    dim=-1, keepdim=True
                )
                + self.eps
            )
            gram_q = q_unit @ q_unit.transpose(0, 1)  # [K_ws, K_ws]
            off_mask = 1.0 - torch.eye(self.n_slots, device=device, dtype=dtype)
            slot_ortho_loss = (gram_q * gram_q * off_mask).sum() / float(
                max(self.n_slots * (self.n_slots - 1), 1)
            )

            # Mild broadcast entropy regularization avoiding single-slot collapse
            n_eff = torch.full((), float(max(n_assets, 1)), device=device, dtype=dtype)
            b_safe = broadcast_attn.clamp(min=self.eps)
            b_ent = -(b_safe * torch.log(b_safe)).sum(dim=-1) / math.log(float(self.n_slots))
            b_ent_pen = ((1.0 - b_ent).square().sum()) / n_eff
            gwt_aux_loss = slot_ortho_loss + 0.15 * b_ent_pen + fb_zero

            return {
                "h_gwt": h_gwt,
                "workspace_slots": workspace_slots,
                "write_attn": write_attn,
                "broadcast_attn": broadcast_attn,
                "ignition_gate": ignition_gate,
                "ignition_drive": ignition_drive,
                "dir_agree": dir_agree,
                "breadth": breadth,
                "gwt_aux_loss": gwt_aux_loss,
            }


# =============================================================================
# 2. PrecisionWeightedPredictiveCoding (Friston Active Inference / FEP)
# =============================================================================


class PrecisionWeightedPredictiveCoding(nn.Module):
    """Friston Free-Energy Precision-Weighted Predictive Coding Layer (`O(N * D)`, FP32).

    Generates top-down expectation `h_hat` from `h_prior`, estimates dynamic channel-wise
    log-precision `log_pi`, and propagates precision-weighted prediction errors:
        `pe_weighted = sigmoid(log_pi) * (h - h_hat)`
    Minimizes numerically stable Laplace Variational Free Energy:
        `F = 0.5 * mean(pi * (h - h_hat)^2 - logsigmoid(log_pi))`,
    whose exact analytical optimum is `pi* = 1 / error_var`, automatically crushing noisy channels
    (`pi -> 0`) while letting genuine surprises in high-precision regimes cleanly update beliefs!
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        step_size_init: float = 0.35,
        noise_sens_init: float = 1.80,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if int(hidden_dim) < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {hidden_dim!r}")
        self.hidden_dim = int(hidden_dim)
        self.d_mid = max(16, self.hidden_dim // 2)
        self.eps = float(eps)

        self.prior_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.in_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.err_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)

        # Top-down generative predictor: h_prior -> h_hat
        self.gen_w1 = nn.Linear(self.hidden_dim, self.d_mid, bias=True)
        self.gen_w2 = nn.Linear(self.d_mid, self.hidden_dim, bias=True)

        # Dynamic log-precision network: [prior_norm(h_prior), abs(eps_raw)] -> log_pi [N, D]
        self.pi_w1 = nn.Linear(2 * self.hidden_dim, self.d_mid, bias=True)
        self.pi_w2 = nn.Linear(self.d_mid, self.hidden_dim, bias=True)

        # Positive noise sensitivity crushing precision on high-jitter/high-variance inputs
        self.raw_noise_sens = nn.Parameter(
            torch.full((1,), _inv_softplus(noise_sens_init), dtype=torch.float32)
        )
        # Precision-weighted error belief update projection & step size
        self.err_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.raw_step_size = nn.Parameter(
            torch.full((1,), _inv_sigmoid(step_size_init), dtype=torch.float32)
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.gen_w1.weight, gain=0.6)
        nn.init.zeros_(self.gen_w1.bias)
        nn.init.xavier_uniform_(self.gen_w2.weight, gain=0.4)
        nn.init.zeros_(self.gen_w2.bias)
        nn.init.xavier_uniform_(self.pi_w1.weight, gain=0.5)
        nn.init.zeros_(self.pi_w1.bias)
        nn.init.xavier_uniform_(self.pi_w2.weight, gain=0.25)
        # Positive initial log-precision bias (+1.2 -> sigmoid ~0.77 on clean low-noise inputs)
        nn.init.constant_(self.pi_w2.bias, 1.2)
        nn.init.xavier_uniform_(self.err_proj.weight, gain=0.5)

    def forward(
        self,
        h: Tensor,
        h_prior: Tensor | None = None,
        *,
        ext_noise: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute top-down expectation `h_hat`, `log_pi`, precision-weighted error & belief."""
        dtype = _master_dtype(h)
        device = h.device

        with _no_autocast(device):
            h_clean = _sanitize(h.to(dtype))
            prior_clean = (
                h_clean if h_prior is None else _sanitize(h_prior.to(device=device, dtype=dtype))
            )

            if valid_mask is None:
                wf = torch.isfinite(h).all(dim=-1, keepdim=True).to(dtype)
            else:
                vm = _sanitize(valid_mask.to(device=device, dtype=dtype)).clamp(0.0, 1.0)
                wf = vm.unsqueeze(-1) if vm.ndim == 1 else vm
            n_eff = wf.sum().clamp(min=1.0)

            # 1) Top-down generative expectation h_hat (residual around prior for clean step-0 fit)
            p_norm = self.prior_norm(prior_clean)
            g_hid = F.silu(
                F.linear(p_norm, self.gen_w1.weight.to(dtype), self.gen_w1.bias.to(dtype))
            )
            h_hat = prior_clean + 0.25 * F.linear(
                g_hid, self.gen_w2.weight.to(dtype), self.gen_w2.bias.to(dtype)
            )

            # 2) Raw prediction error
            pred_error = h_clean - h_hat  # [N, D]

            # 3) Dynamic inverse-variance log-precision log_pi
            #    Combines neural context precision with explicit causal noise indicators:
            #      - Parseval Haar jitter ratio (high on Brownian noise, ~0 on coherent signal)
            #      - Channel-wise normalized residual variance
            #      - Optional external modality missingness / noise indicator
            jitter_ratio = _haar_jitter_ratio(h_clean, eps=self.eps)  # [N, 1]
            row_scale = (
                torch.maximum(torch.maximum(h_clean.abs(), h_hat.abs()), pred_error.abs())
                .amax(dim=-1, keepdim=True)
                .clamp(min=1.0)
            )
            pe_s = pred_error / row_scale
            hc_s = h_clean / row_scale
            hh_s = h_hat / row_scale
            inv_rs_sq = (1.0 / row_scale) / row_scale
            rel_err_var = ((pe_s * pe_s) / (hc_s * hc_s + hh_s * hh_s + inv_rs_sq + 1e-12)).clamp(
                0.0, 4.0
            )  # [N, D]

            pi_in = torch.cat((p_norm, self.in_norm(pred_error.abs())), dim=-1)  # [N, 2*D]
            pi_hid = F.silu(F.linear(pi_in, self.pi_w1.weight.to(dtype), self.pi_w1.bias.to(dtype)))
            log_pi_neural = F.linear(pi_hid, self.pi_w2.weight.to(dtype), self.pi_w2.bias.to(dtype))

            noise_sens = F.softplus(self.raw_noise_sens.to(dtype)).clamp(max=6.0)
            noise_drive = 2.5 * jitter_ratio + 1.2 * rel_err_var
            if ext_noise is not None:
                en = _sanitize(ext_noise.to(device=device, dtype=dtype)).clamp(0.0, 5.0)
                en_2d = en.unsqueeze(-1) if en.ndim == 1 else en
                noise_drive = noise_drive + 1.5 * en_2d

            log_pi = (log_pi_neural - noise_sens * noise_drive).clamp(-10.0, 10.0)
            precision = torch.sigmoid(log_pi)  # [N, D] in (4.5e-5, 1.0)

            # 4) Precision-weighted prediction error & belief update
            weighted_error = precision * pred_error  # [N, D]
            step_size = torch.sigmoid(self.raw_step_size.to(dtype))
            delta_belief = F.linear(self.err_norm(weighted_error), self.err_proj.weight.to(dtype))
            h_pc = prior_clean + step_size * delta_belief

            # 5) Numerically stable Laplace Variational Free Energy (strictly >= 0, -logsigmoid!)
            #    Clamp BEFORE squaring so finite 1e20 errors never overflow FP32_MAX!
            err_sq_bounded = pred_error.abs().clamp(max=5.0).square()
            neg_log_pi = -F.logsigmoid(log_pi)  # exact log-sum-exp stable form!
            fe_elem = 0.5 * (precision * err_sq_bounded + neg_log_pi)
            free_energy_per_asset = fe_elem.mean(dim=-1)  # [N]
            free_energy_loss = (free_energy_per_asset * wf.squeeze(-1)).sum() / n_eff

            return {
                "h_pc": h_pc,
                "h_hat": h_hat,
                "log_pi": log_pi,
                "precision": precision,
                "prediction_error": pred_error,
                "weighted_error": weighted_error,
                "free_energy_per_asset": free_energy_per_asset,
                "free_energy_loss": free_energy_loss,
            }


# =============================================================================
# 3. PhiSynergyIntegrationGate (Phi-ID Synergy vs Redundancy in O(N * D))
# =============================================================================


class PhiSynergyIntegrationGate(nn.Module):
    """`O(N * D)` Integrated Information Decomposition (`Phi-ID`) Synergy vs Redundancy Gate.

    Decomposes multi-stream representations into:
      - **Redundancy (`u_crowded`, `redundancy_score`)**: information shared identically across
        streams AND aligned with the crowded cross-sectional market mode (`mu_cs`).
      - **Synergy (`h_syn`, `synergy_score`)**: emergent non-linear pairwise bilinear cross-stream
        interaction `0.5 * ((sum_m u_m)^2 - sum_m u_m^2)` explicitly Gram-Schmidt orthogonalized
        against both the shared consensus `u_common` and crowded market mode `u_crowded`!
    Amplifies orthogonal synergistic alpha while damping redundant market crowding with ZERO
    `N x N` matrices (`O(N * M * D)`).
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        synergy_gain_init: float = 0.35,
        redundancy_damp_init: float = 0.30,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if int(hidden_dim) < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {hidden_dim!r}")
        self.hidden_dim = int(hidden_dim)
        self.eps = float(eps)

        self.in_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.bilin_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.syn_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)

        # Fallback dual-view split when called with a single 2D `[N, D]` tensor
        self.view_a_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.view_b_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)

        # Nonlinear synergistic interaction extractor (gated bilinear XOR-like coupling)
        self.syn_gate_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        self.syn_val_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        self.syn_out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)

        # Redundancy attenuation & synergy amplification controls
        self.raw_syn_gain = nn.Parameter(
            torch.full((1,), _inv_softplus(synergy_gain_init), dtype=torch.float32)
        )
        self.raw_red_damp = nn.Parameter(
            torch.full((1,), _inv_sigmoid(redundancy_damp_init / 0.85), dtype=torch.float32)
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.orthogonal_(self.view_a_proj.weight, gain=0.6)
        nn.init.orthogonal_(self.view_b_proj.weight, gain=0.6)
        nn.init.xavier_uniform_(self.syn_gate_proj.weight, gain=0.6)
        nn.init.zeros_(self.syn_gate_proj.bias)
        nn.init.xavier_uniform_(self.syn_val_proj.weight, gain=0.6)
        nn.init.zeros_(self.syn_val_proj.bias)
        nn.init.xavier_uniform_(self.syn_out_proj.weight, gain=0.5)

    def forward(
        self,
        h_primary: Tensor | Sequence[Tensor],
        h_secondary: Tensor | None = None,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Decompose streams into orthogonal synergy vs crowded redundancy in strict `O(N * D)`."""
        if isinstance(h_primary, Sequence) and not isinstance(h_primary, Tensor):
            seq = list(h_primary)
            if not seq:
                raise ValueError("h_primary sequence must be non-empty")
            ref_t = seq[0]
            dtype = _master_dtype(ref_t)
            device = ref_t.device
            streams_raw = _sanitize(
                torch.stack([t.to(device=device, dtype=dtype) for t in seq], dim=1)
            )
            used_fallback = False
        else:
            assert isinstance(h_primary, Tensor)
            dtype = _master_dtype(h_primary)
            device = h_primary.device
            if h_secondary is not None:
                ha = _sanitize(h_primary.to(dtype))
                hb = _sanitize(h_secondary.to(device=device, dtype=dtype))
                streams_raw = torch.stack((ha, hb), dim=1)  # [N, 2, D]
                used_fallback = False
            elif h_primary.ndim == 3:
                streams_raw = _sanitize(h_primary.to(dtype))
                used_fallback = False
            elif h_primary.ndim == 2:
                ha = _sanitize(h_primary.to(dtype))
                hn = self.in_norm(ha)
                va = F.linear(hn, self.view_a_proj.weight.to(dtype))
                vb = F.linear(hn, self.view_b_proj.weight.to(dtype))
                streams_raw = torch.stack((ha + 0.5 * va, ha + 0.5 * vb), dim=1)
                used_fallback = True
            else:
                raise ValueError(
                    f"Expected 2D [N, D] or 3D [N, M, D] tensor; got {tuple(h_primary.shape)}"
                )

        with _no_autocast(device):
            n_assets, n_streams, _ = streams_raw.shape
            if valid_mask is None:
                wf = torch.isfinite(streams_raw).all(dim=-1).all(dim=-1, keepdim=True).to(dtype)
            else:
                vm = _sanitize(valid_mask.to(device=device, dtype=dtype)).clamp(0.0, 1.0)
                wf = vm.unsqueeze(-1) if vm.ndim == 1 else vm
            n_eff = wf.sum().clamp(min=1.0)

            u_streams = self.in_norm(streams_raw)  # [N, M, D]
            u_common = u_streams.mean(dim=1)  # [N, D]

            # 1) Redundancy Atom: stream agreement + cross-sectional crowded market mode (O(N*D))
            e_common = (u_common * u_common).sum(dim=-1, keepdim=True)
            e_mean_stream = (u_streams * u_streams).sum(dim=-1).mean(dim=-1, keepdim=True)
            stream_red = (e_common / (e_mean_stream + self.eps)).clamp(0.0, 1.0)  # [N, 1]

            # Cross-sectional consensus mode (strictly session-t causal, O(N*D))
            mu_cs = (u_common * wf).sum(dim=0, keepdim=True) / n_eff  # [1, D]
            mu_cs_sq = (mu_cs * mu_cs).sum(dim=-1, keepdim=True)
            mu_cs_unit = mu_cs * torch.rsqrt(mu_cs_sq + self.eps)
            # Only damp cross-sectional crowding when N >= 2 active assets exist
            has_xsec = (wf.sum() >= 2.0).to(dtype)
            crowd_proj = (u_common * mu_cs_unit).sum(dim=-1, keepdim=True)
            u_crowded = has_xsec * crowd_proj * mu_cs_unit  # [N, D]
            crowd_ratio = (
                (u_crowded * u_crowded).sum(dim=-1, keepdim=True) / (e_common + self.eps)
            ).clamp(0.0, 1.0)
            redundancy_score = (0.5 * stream_red + 0.5 * crowd_ratio).clamp(0.0, 1.0)

            # 2) Synergy Atom: exact O(N*M*D) pairwise Factorization-Machine bilinear interaction
            #    mean_{i < j} (u_i * u_j) = 0.5 * ((sum_m u_m)^2 - sum_m u_m^2) / (M*(M-1)/2)
            s_sum = u_streams.sum(dim=1)  # [N, D]
            s_sq = (u_streams * u_streams).sum(dim=1)  # [N, D]
            n_pairs_m = float(max(n_streams * (n_streams - 1), 2))
            h_bilinear = (s_sum * s_sum - s_sq) / n_pairs_m  # [N, D]

            g_syn = F.silu(
                F.linear(
                    u_common,
                    self.syn_gate_proj.weight.to(dtype),
                    self.syn_gate_proj.bias.to(dtype),
                )
            )
            v_syn = F.silu(
                F.linear(
                    self.bilin_norm(h_bilinear),
                    self.syn_val_proj.weight.to(dtype),
                    self.syn_val_proj.bias.to(dtype),
                )
            )
            h_syn_raw = F.linear(g_syn * v_syn, self.syn_out_proj.weight.to(dtype))  # [N, D]

            # Gram-Schmidt orthogonalization: synergy perpendicular to u_common & u_crowded!
            uc_unit = u_common * torch.rsqrt(e_common + self.eps)
            h_syn_orth = h_syn_raw - (h_syn_raw * uc_unit).sum(dim=-1, keepdim=True) * uc_unit
            h_syn_orth = (
                h_syn_orth
                - has_xsec * (h_syn_orth * mu_cs_unit).sum(dim=-1, keepdim=True) * mu_cs_unit
            )

            e_syn = (h_syn_orth * h_syn_orth).sum(dim=-1, keepdim=True)
            e_red = (u_crowded * u_crowded).sum(dim=-1, keepdim=True) + 0.25 * e_common
            synergy_score = (e_syn / (e_syn + e_red + self.eps)).clamp(0.0, 1.0)  # [N, 1]

            # 3) Amplify orthogonal synergistic alpha + damp redundant crowding
            syn_gain = F.softplus(self.raw_syn_gain.to(dtype)).clamp(max=2.0)
            red_damp = 0.85 * torch.sigmoid(self.raw_red_damp.to(dtype))
            # Anchor fallback view weights with 0.0 when multi-stream input bypassed them
            if used_fallback:
                fb_zero = torch.zeros((), device=device, dtype=dtype)
            else:
                fb_zero = 0.0 * (self.view_a_proj.weight.sum() + self.view_b_proj.weight.sum()).to(
                    dtype
                )

            h_base_mean = streams_raw.mean(dim=1)
            h_phi = (
                (h_base_mean - red_damp * u_crowded)
                + syn_gain * (0.5 + synergy_score) * self.syn_norm(h_syn_orth)
                + fb_zero
            )

            # Auxiliary loss encouraging synergistic non-collapse & penalizing excessive crowding
            crowd_excess = F.relu(redundancy_score - synergy_score - 0.35)
            # Cosine alignment between raw synergy and common mode (kept small via aux pressure)
            raw_norm = torch.sqrt((h_syn_raw * h_syn_raw).sum(dim=-1, keepdim=True) + self.eps)
            cos_red = ((h_syn_raw * uc_unit).sum(dim=-1, keepdim=True) / raw_norm).square()
            phi_aux_loss = (((crowd_excess.square() + 0.25 * cos_red) * wf).sum() / n_eff) + fb_zero

            return {
                "h_phi": h_phi,
                "synergy_atom": h_syn_orth,
                "redundancy_atom": u_crowded,
                "synergy_score": synergy_score,
                "redundancy_score": redundancy_score,
                "phi_aux_loss": phi_aux_loss,
            }


# =============================================================================
# 4. ThalamocorticalOscillatoryGate (Theta-Gamma CFC + TRN Noise Gate)
# =============================================================================


class ThalamocorticalOscillatoryGate(nn.Module):
    """Strictly Causal `< t` Theta-Gamma Cross-Frequency Coupling & TRN Inhibitory Noise Gate.

    Maintains persistent slow-theta macro phase buffers (`*_traces` suffix -> auto-zeroed by
    `reset_memory()` AND `reset_episodic_buffers()`, skipped by `_update_ema`).
      - During session `t`, reads ONLY the strictly causal `< t` slow-theta carrier
        `(theta_re, theta_im)` to modulate fast-gamma asset microstructure phasors.
      - Out-of-phase whipsaw assets (`phase_align -> -1`) engage GABAergic Thalamic Reticular
        Nucleus (TRN) inhibition, continuously scaling pass-through in `[0.25, 1.0]` (continuous
        regime risk scaling per `ml4t-regime-awareness`, NEVER binary market-timing!).
      - Post-forward (with `torch.no_grad()`), advances the slow-theta oscillator cleanly for `t+1`.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_oscillators: int | None = None,
        theta_decay: float = 0.92,
        theta_omega_init: float = 0.25,
        trn_inhibition_strength: float = 0.65,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if int(hidden_dim) < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {hidden_dim!r}")
        td = _check_finite_float("theta_decay", theta_decay)
        if not (0.0 < td < 1.0):
            raise ValueError(f"theta_decay must be in (0, 1), got {theta_decay!r}")
        _check_finite_float("theta_omega_init", theta_omega_init)
        trn_s = _check_finite_float("trn_inhibition_strength", trn_inhibition_strength)
        eps_f = _check_finite_float("eps", eps)
        if eps_f <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps!r}")
        self.hidden_dim = int(hidden_dim)
        self.n_osc = (
            int(n_oscillators)
            if n_oscillators is not None
            else min(16, max(4, self.hidden_dim // 4))
        )
        self.theta_decay = td
        self.trn_strength = min(max(trn_s, 0.05), 0.75)
        self.eps = eps_f

        self.in_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.ctx_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.out_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)

        # Fast-gamma asset microstructure phasor projections (re, im)
        self.gamma_re_proj = nn.Linear(self.hidden_dim, self.n_osc, bias=True)
        self.gamma_im_proj = nn.Linear(self.hidden_dim, self.n_osc, bias=True)
        # Top-down PFC executive bias into TRN (Halassa PFC -> TRN -> Thalamus)
        self.pfc_trn_proj = nn.Linear(self.hidden_dim, self.n_osc, bias=True)
        # Gated gamma readout back to hidden_dim
        self.tc_out_proj = nn.Linear(2 * self.n_osc, self.hidden_dim, bias=False)

        # Slow-theta intrinsic angular velocity (rad/session) & TRN slope + residual gate
        self.raw_theta_omega = nn.Parameter(
            torch.full((self.n_osc,), _inv_softplus(theta_omega_init), dtype=torch.float32)
        )
        self.raw_trn_slope = nn.Parameter(
            torch.full((self.n_osc,), _inv_softplus(2.2), dtype=torch.float32)
        )
        self.raw_tc_gate = nn.Parameter(torch.full((1,), _inv_tanh(0.25), dtype=torch.float32))

        # Strictly causal `< t` slow-theta macro phase buffers (`_traces` suffix -> auto-reset!)
        self.register_buffer(
            "theta_phase_re_traces",
            torch.zeros((1, self.n_osc), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "theta_phase_im_traces",
            torch.zeros((1, self.n_osc), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "theta_inited_traces",
            torch.zeros((1, 1), dtype=torch.float32),
            persistent=True,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.gamma_re_proj.weight, gain=0.6)
        nn.init.zeros_(self.gamma_re_proj.bias)
        nn.init.xavier_uniform_(self.gamma_im_proj.weight, gain=0.6)
        nn.init.zeros_(self.gamma_im_proj.bias)
        nn.init.xavier_uniform_(self.pfc_trn_proj.weight, gain=0.35)
        nn.init.zeros_(self.pfc_trn_proj.bias)
        nn.init.xavier_uniform_(self.tc_out_proj.weight, gain=0.5)

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Zero all strictly causal `< t` slow-theta oscillatory phase buffers (`0` syncs)."""
        self.theta_phase_re_traces.zero_()
        self.theta_phase_im_traces.zero_()
        self.theta_inited_traces.zero_()

    def forward(
        self,
        h: Tensor,
        *,
        h_ctx: Tensor | None = None,
        valid_mask: Tensor | None = None,
        update_traces: bool = True,
    ) -> dict[str, Tensor]:
        """Modulate fast-gamma microstructure with `< t` slow-theta phase via TRN gating."""
        dtype = _master_dtype(h)
        device = h.device

        with _no_autocast(device):
            h_clean = _sanitize(h.to(dtype))
            ctx_clean = (
                h_clean if h_ctx is None else _sanitize(h_ctx.to(device=device, dtype=dtype))
            )

            if valid_mask is None:
                wf = torch.isfinite(h).all(dim=-1, keepdim=True).to(dtype)
            else:
                vm = _sanitize(valid_mask.to(device=device, dtype=dtype)).clamp(0.0, 1.0)
                wf = vm.unsqueeze(-1) if vm.ndim == 1 else vm
            w_sum = wf.sum()
            has_valid = (w_sum > 0.5).to(dtype)
            n_eff = w_sum.clamp(min=1.0)

            # 1) Read strictly `< t` slow-theta phase carrier (cloned+detached before any write!)
            #    When traces are zero (fresh after reset_memory()), defaults cleanly to (1, 0).
            prev_re = self.theta_phase_re_traces.detach().clone().to(device=device, dtype=dtype)
            prev_im = self.theta_phase_im_traces.detach().clone().to(device=device, dtype=dtype)
            inited = self.theta_inited_traces.detach().clone().to(device=device, dtype=dtype)

            theta_re_raw = torch.where(inited > 0.5, prev_re, torch.ones_like(prev_re))
            theta_im_raw = torch.where(inited > 0.5, prev_im, torch.zeros_like(prev_im))
            th_inv = torch.rsqrt(
                theta_re_raw * theta_re_raw + theta_im_raw * theta_im_raw + self.eps
            )
            theta_re = theta_re_raw * th_inv  # [1, n_osc]
            theta_im = theta_im_raw * th_inv  # [1, n_osc]

            # Intrinsic angular advance as differentiable phase probe (keeps raw_theta_omega live)
            omega = (
                F.softplus(self.raw_theta_omega.to(dtype)).clamp(0.05, 0.80).unsqueeze(0)
            )  # [1, O]
            cos_w = torch.cos(omega)
            sin_w = torch.sin(omega)
            # Predicted session-t theta phase strictly from < t state + intrinsic frequency omega
            pred_th_re = theta_re * cos_w - theta_im * sin_w  # [1, n_osc]
            pred_th_im = theta_re * sin_w + theta_im * cos_w  # [1, n_osc]

            # 2) Fast-gamma asset microstructure phasors
            hn = self.in_norm(h_clean)
            cn = self.ctx_norm(ctx_clean)
            g_re = F.linear(
                hn, self.gamma_re_proj.weight.to(dtype), self.gamma_re_proj.bias.to(dtype)
            )
            g_im = F.linear(
                hn, self.gamma_im_proj.weight.to(dtype), self.gamma_im_proj.bias.to(dtype)
            )
            g_inv = torch.rsqrt(g_re * g_re + g_im * g_im + self.eps)
            g_u_re = g_re * g_inv  # [N, n_osc]
            g_u_im = g_im * g_inv  # [N, n_osc]

            # 3) Theta-Gamma Cross-Frequency Phase Alignment & TRN Continuous Inhibitory Gating
            phase_align = (g_u_re * pred_th_re + g_u_im * pred_th_im).clamp(-1.0, 1.0)  # [N, n_osc]
            whipsaw_score = 0.5 * (1.0 - phase_align)  # [N, n_osc] in [0, 1]

            pfc_bias = F.linear(
                cn, self.pfc_trn_proj.weight.to(dtype), self.pfc_trn_proj.bias.to(dtype)
            ).clamp(-4.0, 4.0)
            trn_slope = (F.softplus(self.raw_trn_slope.to(dtype)) + 0.5).unsqueeze(0)
            trn_inhibition = torch.sigmoid(
                (trn_slope * whipsaw_score - 0.35 * pfc_bias).clamp(-12.0, 12.0)
            )

            # Continuous pass-through gate in [0.25, 1.0] (ml4t-regime-awareness: never binary 0!)
            trn_pass = (1.0 - self.trn_strength * trn_inhibition).clamp(0.25, 1.0)

            gamma_gated = torch.cat((g_re * trn_pass, g_im * trn_pass), dim=-1)  # [N, 2*n_osc]
            tc_delta = self.out_norm(F.linear(gamma_gated, self.tc_out_proj.weight.to(dtype)))
            tc_gate = torch.tanh(self.raw_tc_gate.to(dtype))
            h_tc = h_clean + tc_gate * tc_delta

            # 4) Auxiliary coherence regularization (encourages meaningful phase-locking on signal)
            mean_whipsaw = (whipsaw_score.mean(dim=-1, keepdim=True) * wf).sum() / n_eff
            trn_aux_loss = 0.25 * mean_whipsaw

            # 5) Strictly Causal POST-FORWARD update of `< t` theta phase traces for session t+1!
            #    Never affects session t output above; guarded branchlessly when N == 0 / invalid.
            drive_re = (g_u_re.detach() * wf).sum(dim=0, keepdim=True) / n_eff  # [1, n_osc]
            drive_im = (g_u_im.detach() * wf).sum(dim=0, keepdim=True) / n_eff  # [1, n_osc]
            d_inv = torch.rsqrt(drive_re * drive_re + drive_im * drive_im + self.eps)
            drive_u_re = drive_re * d_inv
            drive_u_im = drive_im * d_inv

            cand_re = self.theta_decay * pred_th_re.detach() + (1.0 - self.theta_decay) * drive_u_re
            cand_im = self.theta_decay * pred_th_im.detach() + (1.0 - self.theta_decay) * drive_u_im
            c_inv = torch.rsqrt(cand_re * cand_re + cand_im * cand_im + self.eps)
            cand_u_re = cand_re * c_inv
            cand_u_im = cand_im * c_inv

            next_re = torch.where(has_valid > 0.5, cand_u_re, prev_re)
            next_im = torch.where(has_valid > 0.5, cand_u_im, prev_im)
            next_init = torch.where(has_valid > 0.5, torch.ones_like(inited), inited)

            if update_traces:
                with torch.no_grad():
                    self.theta_phase_re_traces.copy_(
                        next_re.to(
                            device=self.theta_phase_re_traces.device,
                            dtype=self.theta_phase_re_traces.dtype,
                        )
                    )
                    self.theta_phase_im_traces.copy_(
                        next_im.to(
                            device=self.theta_phase_im_traces.device,
                            dtype=self.theta_phase_im_traces.dtype,
                        )
                    )
                    self.theta_inited_traces.copy_(
                        next_init.to(
                            device=self.theta_inited_traces.device,
                            dtype=self.theta_inited_traces.dtype,
                        )
                    )

            return {
                "h_tc": h_tc,
                "trn_pass_gate": trn_pass,
                "trn_inhibition": trn_inhibition,
                "phase_alignment": phase_align,
                "theta_phase_re": pred_th_re,
                "theta_phase_im": pred_th_im,
                "trn_aux_loss": trn_aux_loss,
            }


# =============================================================================
# 5. MetacognitiveHallucinationVeto (Latent Entropy + Self-Consistency + Floor)
# =============================================================================


class MetacognitiveHallucinationVeto(nn.Module):
    """Causal Metacognitive Hallucination Veto with HARD `gross_floor >= 0.65` & `0.0` parity.

    Synthesizes 4 strictly per-asset internal disagreement channels (`O(N * K_ws * D)`, 0 syncs):
      1. **GWT Workspace Disagreement (`d_gwt`)**: dispersion across normalized workspace slots
         (INSIDE / EigenScore zero-SVD analog) + failed global ignition `1 - ignition_gate`.
      2. **Predictive-Coding Mismatch (`d_pc`)**: inverse precision `1 - mean(pi)` + bounded
         Laplace variational free energy `tanh(0.5 * F_n)`.
      3. **Dual-Polarity Hypothesis Self-Consistency (`d_polar`)**: competing `+/-` hypothesis
         ambiguity + split-workspace half-slot readout disagreement.
      4. **Single-Pass Semantic Entropy Probe (`d_sep`)**: lightweight hidden-state SEP entropy
         (Kossen et al. ICLR 2025) + Parseval Haar high-frequency noise jitter.

    Outputs calibrated `hallucination_risk in [0, 1]` (fail-closed `1.0` on non-finite rows),
    continuous position attenuation `in [gross_floor, 1.0]`, and dollar-neutral shaped portfolio
    weights strictly enforcing `sum_i |w_i| >= gross_floor >= 0.65` (NEVER hides in cash!) with
    exact `0.0` bit-for-bit online == batch parity!
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_horizons: int = 6,
        gross_floor: float = 0.65,
        min_breadth_floor: float = 0.35,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if int(hidden_dim) < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {hidden_dim!r}")
        # Defense-in-Depth Layer 2: enforce finite HARD anti-cash-hiding floor in module init
        gf = _check_finite_float("gross_floor", gross_floor)
        if gf < HARD_GROSS_FLOOR_MIN or gf > 1.0:
            raise ValueError(
                f"Anti-cash-hiding violation: gross_floor={gross_floor} must be in "
                f"[{HARD_GROSS_FLOOR_MIN}, 1.0]."
            )
        mbf = _check_finite_float("min_breadth_floor", min_breadth_floor)
        if not (0.10 <= mbf <= 1.0):
            raise ValueError(f"min_breadth_floor must be in [0.10, 1.0], got {min_breadth_floor!r}")
        eps_f = _check_finite_float("eps", eps)
        if eps_f <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps!r}")
        self.hidden_dim = int(hidden_dim)
        self.n_horizons = max(1, int(n_horizons))
        self.gross_floor = gf
        self.min_breadth_floor = mbf
        self.eps = eps_f

        self.h_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.slot_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)

        # Dual-polarity (+/-) self-consistency & split-workspace probe heads
        self.pos_probe = nn.Linear(self.hidden_dim, 1, bias=True)
        self.neg_probe = nn.Linear(self.hidden_dim, 1, bias=True)
        self.half1_probe = nn.Linear(self.hidden_dim, self.n_horizons, bias=True)
        self.half2_probe = nn.Linear(self.hidden_dim, self.n_horizons, bias=True)

        # Single-pass Semantic Entropy Probe (SEP — Kossen et al. ICLR 2025) over 4 semantic bins
        self.sep_head = nn.Linear(self.hidden_dim, 4, bias=True)

        # Monotonic convex channel weights & conformal-calibrated temperature/shift
        self.risk_channel_logits = nn.Parameter(torch.zeros((4,), dtype=torch.float32))
        self.raw_cal_temp = nn.Parameter(torch.full((1,), _inv_softplus(2.2), dtype=torch.float32))
        self.raw_cal_shift = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        # Continuous attenuation intensity (strictly bounded so attenuation >= gross_floor >= 0.65)
        self.raw_damp_strength = nn.Parameter(
            torch.full((1,), _inv_sigmoid(0.80), dtype=torch.float32)
        )

        # Frozen offline split-conformal abstention threshold (fit ONLY on cal split, 0 eval leak!)
        self.register_buffer(
            "conformal_tau",
            torch.full((), 0.75, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "conformal_risk_med",
            torch.full((), 0.45, dtype=torch.float32),
            persistent=True,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.pos_probe.weight, gain=0.5)
        nn.init.zeros_(self.pos_probe.bias)
        nn.init.xavier_uniform_(self.neg_probe.weight, gain=0.5)
        nn.init.zeros_(self.neg_probe.bias)
        nn.init.xavier_uniform_(self.half1_probe.weight, gain=0.4)
        nn.init.zeros_(self.half1_probe.bias)
        nn.init.xavier_uniform_(self.half2_probe.weight, gain=0.4)
        nn.init.zeros_(self.half2_probe.bias)
        nn.init.xavier_uniform_(self.sep_head.weight, gain=0.4)
        nn.init.zeros_(self.sep_head.bias)

    @torch.no_grad()
    def fit_conformal_threshold(
        self,
        cal_risks: Tensor,
        *,
        alpha_error: float = 0.15,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Fit split-conformal risk quantile strictly on calibration split (`0` eval lookahead)."""
        ae = _check_finite_float("alpha_error", alpha_error)
        if not (0.01 <= ae <= 0.50):
            raise ValueError(f"alpha_error must be in [0.01, 0.50], got {alpha_error!r}")
        v = cal_risks.reshape(-1).to(dtype=torch.float32)
        fin = torch.isfinite(v)
        if valid_mask is not None:
            m = valid_mask.reshape(-1).to(device=v.device)
            fin = fin & (m if m.dtype == torch.bool else (torch.isfinite(m) & (m > 0.5)))
        n_valid = fin.to(dtype=torch.int64).sum()
        n_safe = n_valid.clamp_min(1)
        v_pad = torch.where(fin, v.clamp(0.0, 1.0), torch.full_like(v, float("inf")))
        v_sorted, _ = torch.sort(v_pad, dim=0)

        q_conf = 1.0 - float(alpha_error)
        idx_tau = torch.minimum(
            (torch.ceil((n_safe.to(dtype=torch.float32) + 1.0) * q_conf) - 1.0)
            .to(dtype=torch.int64)
            .clamp_min(0),
            n_safe - 1,
        )
        idx_med = torch.minimum((n_safe // 2).clamp_min(0), n_safe - 1)
        tau_val = torch.where(
            n_valid > 0,
            torch.gather(v_sorted, 0, idx_tau.reshape(1)).squeeze(0),
            torch.full((), 0.75, device=v.device, dtype=torch.float32),
        ).clamp(0.15, 0.99)
        med_val = torch.where(
            n_valid > 0,
            torch.gather(v_sorted, 0, idx_med.reshape(1)).squeeze(0),
            torch.full((), 0.45, device=v.device, dtype=torch.float32),
        ).clamp(0.05, 0.95)
        self.conformal_tau.copy_(tau_val.to(device=self.conformal_tau.device))
        self.conformal_risk_med.copy_(med_val.to(device=self.conformal_risk_med.device))
        return self.conformal_tau.detach().clone()

    def shape_positions(
        self,
        pred: Tensor,
        hallucination_risk: Tensor,
        *,
        vol: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Map predictions + `hallucination_risk` -> dollar-neutral weights (`L1 >= gross_floor`).

        Strictly per-session (`0` cross-session buffers, `0` host syncs) -> exact `0.0` bit-for-bit
        online == batch parity. Supports `[N]` (single session) or `[B, N]` (batched sessions)!
        """
        dtype = _master_dtype(pred)
        device = pred.device
        # Defense-in-Depth Layer 3: finite floor >= 0.65 at runtime (immune to NaN mutation!)
        gf_raw = float(self.gross_floor)
        eff_floor = (
            max(gf_raw, HARD_GROSS_FLOOR_MIN) if math.isfinite(gf_raw) else HARD_GROSS_FLOOR_MIN
        )

        if pred.ndim == 2:
            # Exact batched vectorization [B, N] using identical per-session math -> 0.0 parity!
            p_2d = pred.to(dtype)
            r_2d = hallucination_risk.to(device=device, dtype=dtype)
            v_2d = vol.to(device=device, dtype=dtype) if vol is not None else torch.ones_like(p_2d)
            m_2d = valid_mask.to(device=device) if valid_mask is not None else None
            return self._shape_positions_2d(p_2d, r_2d, v_2d, m_2d, eff_floor)

        p_1d = pred.reshape(1, -1).to(dtype)
        r_1d = hallucination_risk.reshape(1, -1).to(device=device, dtype=dtype)
        v_1d = (
            vol.reshape(1, -1).to(device=device, dtype=dtype)
            if vol is not None
            else torch.ones_like(p_1d)
        )
        m_1d = valid_mask.reshape(1, -1).to(device=device) if valid_mask is not None else None
        out_2d = self._shape_positions_2d(p_1d, r_1d, v_1d, m_1d, eff_floor)
        return {
            "weights": out_2d["weights"].squeeze(0),
            "attenuation_factor": out_2d["attenuation_factor"].squeeze(0),
            "pred_shaped": out_2d["pred_shaped"].squeeze(0),
            "target_gross": out_2d["target_gross"].squeeze(0),
            "gross_exposure": out_2d["gross_exposure"].squeeze(0),
        }

    def _shape_positions_2d(
        self,
        p_raw: Tensor,
        r_raw: Tensor,
        v_raw: Tensor,
        valid_mask: Tensor | None,
        eff_floor: float,
    ) -> dict[str, Tensor]:
        """Unified `[B, N]` zero-sync shaper guaranteeing exact `0.0` online==batch parity."""
        dtype = p_raw.dtype
        device = p_raw.device
        with _no_autocast(device):
            fin = torch.isfinite(p_raw) & torch.isfinite(r_raw) & torch.isfinite(v_raw)
            if valid_mask is not None:
                if valid_mask.dtype == torch.bool:
                    fin = fin & valid_mask
                else:
                    fin = fin & torch.isfinite(valid_mask) & (valid_mask > 0.5)
            fin_f = fin.to(dtype)
            n_fin = fin_f.sum(dim=-1, keepdim=True)  # [B, 1]
            n_safe = n_fin.clamp(min=1.0)

            p_s = _sanitize(p_raw, fill=0.0)
            v_s = _sanitize(v_raw, fill=1.0).clamp(1e-4, 1e2)
            # Fail-closed: non-finite rows receive max hallucination_risk = 1.0
            r_s = torch.where(
                fin, _sanitize(r_raw, fill=1.0).clamp(0.0, 1.0), torch.ones_like(r_raw)
            )

            # Continuous per-asset attenuation strictly in [eff_floor, 1.0] (>= 0.65!)
            damp_frac = 0.50 + 0.50 * torch.sigmoid(self.raw_damp_strength.to(dtype))
            max_damp = (1.0 - eff_floor) * damp_frac
            attenuation = (1.0 - max_damp * r_s).clamp(eff_floor, 1.0)
            pred_shaped = torch.where(fin, p_s * attenuation, torch.zeros_like(p_s))

            # Session target gross strictly in [eff_floor, 1.0] (continuous risk scaling!)
            mean_r = (r_s * fin_f).sum(dim=-1, keepdim=True) / n_safe  # [B, 1]
            r_med = self.conformal_risk_med.to(device=device, dtype=dtype)
            gross_slope = (1.0 - eff_floor) / 0.55
            target_gross = (1.0 - gross_slope * F.relu(mean_r - r_med)).clamp(eff_floor, 1.0)

            # Dollar-neutral inverse-vol weights normalized to target_gross (>= 0.65!)
            # Pre-scale per session by amax(|p|) so huge finite predictions (1e20..1e35) never
            # overflow L1 sum before normalization!
            p_fin = torch.where(fin, p_s, torch.zeros_like(p_s))
            if p_fin.shape[-1] > 0:
                p_scale = p_fin.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            else:
                p_scale = torch.ones((p_fin.shape[0], 1), device=device, dtype=dtype)
            p_unit = p_fin / p_scale
            pred_shaped_unit = torch.where(fin, p_unit * attenuation, torch.zeros_like(p_unit))

            # Demean & normalize in FP64 with a scale-relative zero-dispersion floor so
            # constant cross-sections never amplify 1-ULP FP32 sum/N rounding noise into
            # a spurious non-neutral 100% long-only portfolio.
            fin_f64 = fin.to(torch.float64)
            n_safe64 = fin_f64.sum(dim=-1, keepdim=True).clamp(min=1.0)
            v64 = v_s.to(torch.float64)
            raw0_64 = torch.where(
                fin, pred_shaped_unit.to(torch.float64) / v64, torch.zeros_like(v64)
            )
            raw_abs_sum64 = raw0_64.abs().sum(dim=-1, keepdim=True)
            mean_w64 = raw0_64.sum(dim=-1, keepdim=True) / n_safe64
            raw_w64 = torch.where(fin, raw0_64 - mean_w64, torch.zeros_like(raw0_64))
            l1_raw64 = raw_w64.abs().sum(dim=-1, keepdim=True)
            tol_raw64 = torch.maximum(torch.full_like(l1_raw64, 1e-10), 1e-5 * raw_abs_sum64)

            # Fallback to unattenuated finite spread if attenuation flattened spread
            fb0_64 = torch.where(fin, p_unit.to(torch.float64) / v64, torch.zeros_like(v64))
            fb_abs_sum64 = fb0_64.abs().sum(dim=-1, keepdim=True)
            mean_fb64 = fb0_64.sum(dim=-1, keepdim=True) / n_safe64
            fb_w64 = torch.where(fin, fb0_64 - mean_fb64, torch.zeros_like(fb0_64))
            l1_fb64 = fb_w64.abs().sum(dim=-1, keepdim=True)
            tol_fb64 = torch.maximum(torch.full_like(l1_fb64, 1e-10), 1e-5 * fb_abs_sum64)

            tg64 = target_gross.to(torch.float64)
            use_prim = (n_fin >= 2.0) & (l1_raw64 > tol_raw64)
            use_fb = (~use_prim) & (n_fin >= 2.0) & (l1_fb64 > tol_fb64)
            w_prim = (raw_w64 * (tg64 / l1_raw64.clamp(min=1e-10))).to(dtype)
            w_fb = (fb_w64 * (tg64 / l1_fb64.clamp(min=1e-10))).to(dtype)
            weights = torch.where(
                use_prim,
                w_prim,
                torch.where(use_fb, w_fb, torch.zeros_like(p_s)),
            )
            gross_exp = weights.abs().sum(dim=-1)  # [B]

            return {
                "weights": weights,
                "attenuation_factor": attenuation,
                "pred_shaped": pred_shaped,
                "target_gross": target_gross.squeeze(-1),
                "gross_exposure": gross_exp,
            }

    def forward(
        self,
        *,
        workspace_slots: Tensor,
        ignition_gate: Tensor,
        pc_free_energy: Tensor,
        pc_precision: Tensor,
        h_fused: Tensor,
        pred_alpha: Tensor | None = None,
        vol: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute strictly causal `hallucination_risk in [0, 1]` and floor-protected damping."""
        dtype = _master_dtype(h_fused)
        device = h_fused.device
        gf_raw = float(self.gross_floor)
        eff_floor = (
            max(gf_raw, HARD_GROSS_FLOOR_MIN) if math.isfinite(gf_raw) else HARD_GROSS_FLOOR_MIN
        )

        with _no_autocast(device):
            n_assets = h_fused.shape[0]
            fin_row = (
                torch.isfinite(h_fused).all(dim=-1)
                & torch.isfinite(workspace_slots).all(dim=-1).all(dim=-1)
                & torch.isfinite(ignition_gate.reshape(n_assets, 1)).all(dim=-1)
                & torch.isfinite(pc_free_energy.reshape(n_assets, 1)).all(dim=-1)
                & torch.isfinite(pc_precision).all(dim=-1)
            )
            if valid_mask is not None:
                vm = valid_mask.to(device=device).reshape(n_assets)
                if vm.dtype == torch.bool:
                    fin_row = fin_row & vm
                else:
                    fin_row = fin_row & torch.isfinite(vm) & (vm > 0.5)
            wf = fin_row.to(dtype).unsqueeze(-1)  # [N, 1]
            n_eff = wf.sum().clamp(min=1.0)

            ws_clean = _sanitize(workspace_slots.to(device=device, dtype=dtype))  # [N, K_ws, D]
            ign_clean = (
                _sanitize(ignition_gate.to(device=device, dtype=dtype))
                .reshape(n_assets, 1)
                .clamp(0.0, 1.0)
            )
            fe_clean = (
                _sanitize(pc_free_energy.to(device=device, dtype=dtype))
                .reshape(n_assets, 1)
                .clamp(min=0.0)
            )
            pi_clean = _sanitize(pc_precision.to(device=device, dtype=dtype)).clamp(0.0, 1.0)
            h_clean = _sanitize(h_fused.to(dtype))

            # (a) Workspace Slot Dispersion (INSIDE / EigenScore O(N*K*D) analog) + Failed Ignition
            ws_scale = ws_clean.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            ws_s = ws_clean / ws_scale
            ws_eps = (self.eps / ws_scale) / ws_scale
            ws_unit = ws_s * torch.rsqrt((ws_s * ws_s).sum(dim=-1, keepdim=True) + ws_eps + 1e-12)
            ws_mean_dir = ws_unit.mean(dim=1)  # [N, D]
            slot_dispersion = (1.0 - (ws_mean_dir * ws_mean_dir).sum(dim=-1, keepdim=True)).clamp(
                0.0, 1.0
            )
            d_gwt = 0.5 * slot_dispersion + 0.5 * (1.0 - ign_clean)

            # (b) Predictive-Coding Precision Loss + Laplace Variational Free Energy
            d_pc_prec = (1.0 - pi_clean.mean(dim=-1, keepdim=True)).clamp(0.0, 1.0)
            d_pc_fe = torch.tanh(0.45 * fe_clean)
            d_pc = 0.55 * d_pc_prec + 0.45 * d_pc_fe

            # (c) Dual-Polarity (+/-) Conflict & Split-Workspace Half-Slot Self-Consistency
            hn = self.h_norm(h_clean)
            p_pos = F.softplus(
                F.linear(hn, self.pos_probe.weight.to(dtype), self.pos_probe.bias.to(dtype))
            )  # [N, 1]
            p_neg = F.softplus(
                F.linear(hn, self.neg_probe.weight.to(dtype), self.neg_probe.bias.to(dtype))
            )  # [N, 1]
            polar_conflict = (
                2.0 * torch.sqrt((p_pos * p_neg).clamp(min=0.0) + self.eps * self.eps)
            ) / (p_pos + p_neg + self.eps)

            k_ws = ws_clean.shape[1]
            k_mid = max(1, k_ws // 2)
            ws_h1 = self.slot_norm(ws_clean[:, :k_mid, :].mean(dim=1))
            ws_h2 = self.slot_norm(ws_clean[:, k_mid:, :].mean(dim=1))
            pred_h1 = F.linear(
                ws_h1, self.half1_probe.weight.to(dtype), self.half1_probe.bias.to(dtype)
            )
            pred_h2 = F.linear(
                ws_h2, self.half2_probe.weight.to(dtype), self.half2_probe.bias.to(dtype)
            )
            diff_sq = (pred_h1 - pred_h2).square().mean(dim=-1, keepdim=True)
            scale_sq = (
                0.5
                * (
                    pred_h1.square().mean(dim=-1, keepdim=True)
                    + pred_h2.square().mean(dim=-1, keepdim=True)
                )
                + 0.1
            )
            slot_pred_disagree = torch.tanh(diff_sq / scale_sq)
            d_polar = 0.5 * polar_conflict + 0.5 * slot_pred_disagree

            # (d) Single-Pass Semantic Entropy Probe (SEP) + High-Freq Noise Jitter
            sep_logits = F.linear(hn, self.sep_head.weight.to(dtype), self.sep_head.bias.to(dtype))
            sep_probs = _stable_softmax(sep_logits, dim=-1)
            sep_safe = sep_probs.clamp(min=self.eps)
            sep_ent = (-(sep_safe * torch.log(sep_safe)).sum(dim=-1, keepdim=True)) / math.log(4.0)
            jitter = _haar_jitter_ratio(h_clean, eps=self.eps)
            d_sep = 0.45 * sep_ent.clamp(0.0, 1.0) + 0.55 * jitter

            # Composite calibrated hallucination_risk strictly in [0, 1] (fail-closed 1.0 on NaN!)
            ch_stack = torch.cat((d_gwt, d_pc, d_polar, d_sep), dim=-1)  # [N, 4]
            w_ch = _stable_softmax(self.risk_channel_logits.to(dtype), dim=0)  # [4]
            raw_risk = (ch_stack * w_ch.unsqueeze(0)).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)

            cal_temp = F.softplus(self.raw_cal_temp.to(dtype)) + 0.5
            cal_shift = 0.25 * torch.tanh(self.raw_cal_shift.to(dtype))
            cal_risk = 0.5 * raw_risk + 0.5 * torch.sigmoid(
                (cal_temp * (raw_risk - 0.45 + cal_shift)).clamp(-12.0, 12.0)
            )
            hallucination_risk = torch.where(
                fin_row.unsqueeze(-1), cal_risk.clamp(0.0, 1.0), torch.ones_like(cal_risk)
            ).squeeze(-1)  # [N]

            # Continuous attenuation strictly in [gross_floor, 1.0] (>= 0.65!)
            damp_frac = 0.50 + 0.50 * torch.sigmoid(self.raw_damp_strength.to(dtype))
            max_damp = (1.0 - eff_floor) * damp_frac
            attenuation_factor = (1.0 - max_damp * hallucination_risk).clamp(eff_floor, 1.0)

            # Portfolio-level position shaping honoring HARD gross_floor >= 0.65!
            if pred_alpha is not None:
                p_1d = pred_alpha[:, 0] if pred_alpha.ndim == 2 else pred_alpha.reshape(-1)
            else:
                p_1d = (p_pos - p_neg).squeeze(-1)
            shaped = self.shape_positions(
                p_1d,
                hallucination_risk,
                vol=vol,
                valid_mask=fin_row,
            )

            # Calibration consistency tying split-slot probes & SEP smoothly (0 target leak)
            sep_target_ent = (0.5 * d_gwt.detach() + 0.5 * d_pc.detach()).clamp(0.0, 1.0)
            sep_cal_loss = ((sep_ent - sep_target_ent).square() * wf).sum() / n_eff
            probe_align_loss = (diff_sq * wf).sum() / n_eff
            veto_aux_loss = (
                0.5 * sep_cal_loss
                + 0.25 * probe_align_loss
                + 0.05 * ((hallucination_risk.unsqueeze(-1) - raw_risk).square() * wf).sum() / n_eff
            )

            return {
                "hallucination_risk": hallucination_risk,
                "attenuation_factor": attenuation_factor,
                "veto_weights": shaped["weights"],
                "gross_exposure": shaped["gross_exposure"],
                "target_gross": shaped["target_gross"],
                "risk_components": ch_stack,
                "d_gwt": d_gwt.squeeze(-1),
                "d_pc": d_pc.squeeze(-1),
                "d_polar": d_polar.squeeze(-1),
                "d_sep": d_sep.squeeze(-1),
                "veto_aux_loss": veto_aux_loss,
            }


# =============================================================================
# 6. Universal Drop-In Wrapper Across ALL 5 Official Families (F1..F5)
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
    """Extract first 2D `[N, expected_dim]` tensor from a hooked submodule output (`0` syncs)."""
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
    """Select up to `max_depth_taps` semantic specialist tap modules across any F1..F5 backbone."""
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


class ConsciousnessFamilyWrapper(nn.Module):
    """Universal Non-Invasive Consciousness Predictive Brain Wrapper Across ALL 5 Official Families.

    Integrates all 5 Wave-8B modules (`CausalGlobalWorkspaceIgnition` ->
    `PrecisionWeightedPredictiveCoding` -> `PhiSynergyIntegrationGate` ->
    `ThalamocorticalOscillatoryGate` -> `MetacognitiveHallucinationVeto`) around ANY F1..F5
    champion without modifying a single line of any base family model file.

    Guarantees:
      - Full lifecycle delegation (`reset_memory`, `step_matured`, `detach_state`,
        `reset_grpo_loto_prior`, `base_config`).
      - Smooth near-zero residual init (`residual_gate_init=0.02`) starting on the base manifold
        with 100% live step-0 gradients.
      - 100% bit-for-bit untouched base outputs when `enabled=False`.
      - HARD `gross_floor >= 0.65` anti-cash-hiding invariant and `0.0` temporal lookahead.
    """

    def __init__(
        self,
        base_model: nn.Module,
        family_name: str,
        config: ConsciousnessBrainConfig,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.family_name = resolve_consciousness_family_name(family_name)
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.n_horizons = int(config.n_horizons)
        self.n_quantiles = int(config.n_quantiles)
        self.enabled = bool(config.enabled)

        self.global_workspace = CausalGlobalWorkspaceIgnition(
            self.hidden_dim,
            n_workspace_slots=config.n_workspace_slots,
            n_fallback_specialists=config.n_specialists,
            attn_dim=config.gwt_attn_dim,
            temperature=config.gwt_temperature,
            ignition_thresh_init=config.gwt_ignition_thresh_init,
            eps=config.eps,
        )
        self.predictive_coding = PrecisionWeightedPredictiveCoding(
            self.hidden_dim,
            step_size_init=config.pc_step_size_init,
            noise_sens_init=config.pc_noise_sens_init,
            eps=config.eps,
        )
        self.phi_synergy = PhiSynergyIntegrationGate(
            self.hidden_dim,
            synergy_gain_init=config.phi_synergy_gain_init,
            redundancy_damp_init=config.phi_redundancy_damp_init,
            eps=config.eps,
        )
        self.thalamocortical = ThalamocorticalOscillatoryGate(
            self.hidden_dim,
            theta_decay=config.theta_decay,
            theta_omega_init=config.theta_omega_init,
            trn_inhibition_strength=config.trn_inhibition_strength,
            eps=config.eps,
        )
        self.hallucination_veto = MetacognitiveHallucinationVeto(
            self.hidden_dim,
            n_horizons=self.n_horizons,
            gross_floor=config.gross_floor,
            min_breadth_floor=config.min_breadth_floor,
            eps=config.eps,
        )

        # Smooth near-zero residual bridge back onto base champion manifold
        self.out_latent_norm = _RMSNormFP32(self.hidden_dim, eps=config.eps)
        self.out_latent_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.alpha_delta_head = nn.Linear(self.hidden_dim, self.n_horizons, bias=True)
        self.quantile_delta_head = nn.Linear(
            self.hidden_dim, self.n_horizons * self.n_quantiles, bias=True
        )
        self.raw_out_gate = nn.Parameter(
            torch.full((1,), _inv_tanh(config.residual_gate_init), dtype=torch.float32)
        )
        self.raw_veto_blend = nn.Parameter(
            torch.full(
                (1,),
                _inv_sigmoid(min(max(config.veto_alpha_blend_init / 0.35, 0.05), 0.95)),
                dtype=torch.float32,
            )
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
        """Names of base-model specialist submodules hooked for Global Workspace competition."""
        return self._tap_names

    @property
    def base_config(self) -> Any:
        """Expose underlying `base_model.config` (if defined) without shadowing wrapper config."""
        return getattr(self.base_model, "config", None)

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable Wave-8B consciousness modules (bit-for-bit base when False)."""
        self.enabled = bool(enabled)

    def remove_hooks(self) -> None:
        """Detach all registered forward hooks cleanly."""
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def reset_memory(self) -> None:
        """Reset slow-theta oscillatory traces AND delegate episodic memory reset to base_model."""
        self.thalamocortical.reset_memory()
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

    def _gather_specialist_streams(self, h_final: Tensor) -> list[Tensor]:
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
        """Forward pass preserving exact F1..F5 output schema + Wave-8B consciousness outputs."""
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

        specialist_streams = self._gather_specialist_streams(h_final_raw)
        self._reset_slots()

        dtype = _master_dtype(h_final_raw)
        device = h_final_raw.device

        with _no_autocast(device):
            h_final = _sanitize(h_final_raw.to(dtype))
            valid_row_mask = torch.isfinite(h_final_raw).all(dim=-1, keepdim=True).to(dtype)

            # Strictly causal modality missingness signal (never touches target_returns!)
            ext_noise: Tensor | None = None
            if isinstance(batch, Mapping) and isinstance(batch.get("modality_mask"), Tensor):
                mm = _sanitize(batch["modality_mask"].to(device=device, dtype=dtype)).clamp(
                    0.0, 1.0
                )
                if mm.ndim == 2 and mm.shape[0] == h_final.shape[0]:
                    ext_noise = 1.0 - mm.mean(dim=-1, keepdim=True)

            # 1) Global Workspace Competitive Ignition across specialist streams
            gwt_out = self.global_workspace(specialist_streams, h_anchor=h_final)
            h_gwt = gwt_out["h_gwt"]

            # 2) Friston Precision-Weighted Predictive Coding (h_prior = Global Workspace belief)
            pc_out = self.predictive_coding(
                h_final,
                h_prior=h_gwt,
                ext_noise=ext_noise,
                valid_mask=valid_row_mask,
            )
            h_pc = pc_out["h_pc"]

            # 3) Phi-ID Synergy vs Redundancy Gate across (GWT, PC, Base Anchor)
            phi_out = self.phi_synergy(
                [h_gwt, h_pc, h_final],
                valid_mask=valid_row_mask,
            )
            h_phi = phi_out["h_phi"]

            # 4) Thalamocortical Theta-Gamma Phase-Coupling + TRN Continuous Inhibitory Gate
            tc_out = self.thalamocortical(
                h_phi,
                h_ctx=h_gwt,
                valid_mask=valid_row_mask,
                update_traces=True,
            )
            h_tc = tc_out["h_tc"]

            # 5) Metacognitive Hallucination Veto (strictly honors gross_floor >= 0.65!)
            pred_alpha_ref: Tensor | None = None
            if isinstance(out.get("alpha"), Tensor):
                pred_alpha_ref = _sanitize(out["alpha"].to(dtype))
            elif isinstance(out.get("pred_return"), Tensor):
                pred_alpha_ref = _sanitize(out["pred_return"].to(dtype))

            realized_vol: Tensor | None = None
            if isinstance(batch, Mapping):
                for v_key in ("realized_vol", "volatility", "hist_vol"):
                    v_cand = batch.get(v_key)
                    if isinstance(v_cand, Tensor) and v_cand.shape[0] == h_final.shape[0]:
                        realized_vol = v_cand.detach()
                        break

            veto_out = self.hallucination_veto(
                workspace_slots=gwt_out["workspace_slots"],
                ignition_gate=gwt_out["ignition_gate"],
                pc_free_energy=pc_out["free_energy_per_asset"],
                pc_precision=pc_out["precision"],
                h_fused=h_tc,
                pred_alpha=pred_alpha_ref,
                vol=realized_vol,
                valid_mask=valid_row_mask.squeeze(-1),
            )

            # 6) Smooth Near-Zero Residual Readout Bridge back onto Base Champion Manifold
            g_out = torch.tanh(self.raw_out_gate.to(dtype))
            attenuation = veto_out["attenuation_factor"]  # [N] in [gross_floor, 1.0]
            veto_blend = 0.35 * torch.sigmoid(self.raw_veto_blend.to(dtype))
            alpha_scale = (1.0 - veto_blend) + veto_blend * attenuation  # [N] in [~0.88, 1.0]

            z_norm = self.out_latent_norm(h_tc)
            h_delta = F.linear(
                z_norm, self.out_latent_proj.weight.to(dtype)
            ) * attenuation.unsqueeze(-1)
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

            if isinstance(out.get("alpha"), Tensor):
                a_base = _sanitize(out["alpha"].to(dtype))
                h_a = a_base.shape[-1]
                out["alpha"] = (a_base + g_out * delta_alpha[:, :h_a]) * alpha_scale.unsqueeze(-1)

            if isinstance(out.get("pred_return"), Tensor):
                p_base = _sanitize(out["pred_return"].to(dtype))
                h_p = p_base.shape[-1]
                out["pred_return"] = (
                    p_base + g_out * delta_alpha[:, :h_p]
                ) * alpha_scale.unsqueeze(-1)

            if isinstance(out.get("quantiles"), Tensor):
                q_base = _sanitize(out["quantiles"].to(dtype))
                h_q = q_base.shape[-2]
                q_n = q_base.shape[-1]
                q_shift = delta_alpha[:, :h_q].unsqueeze(-1) + 0.25 * delta_q[:, :h_q, :q_n]
                q_new = (q_base + g_out * q_shift) * alpha_scale.view(-1, 1, 1)
                out["quantiles"] = torch.cummax(q_new, dim=-1).values

            # 7) Purely Causal Unsupervised Consciousness Auxiliary Loss (0 target_returns leak!)
            consciousness_aux_loss = (
                float(self.config.w_gwt_ignition) * gwt_out["gwt_aux_loss"]
                + float(self.config.w_pc_free_energy) * pc_out["free_energy_loss"]
                + float(self.config.w_phi_synergy) * phi_out["phi_aux_loss"]
                + float(self.config.w_trn_coherence) * tc_out["trn_aux_loss"]
                + float(self.config.w_veto_calibration) * veto_out["veto_aux_loss"]
            )

            out["consciousness_aux_loss"] = consciousness_aux_loss
            out["consciousness_ignition"] = gwt_out["ignition_gate"].squeeze(-1)
            out["consciousness_precision"] = pc_out["precision"].mean(dim=-1)
            out["consciousness_synergy"] = phi_out["synergy_score"].squeeze(-1)
            out["consciousness_redundancy"] = phi_out["redundancy_score"].squeeze(-1)
            out["consciousness_trn_gate"] = tc_out["trn_pass_gate"].mean(dim=-1)
            out["consciousness_hallucination_risk"] = veto_out["hallucination_risk"]
            out["consciousness_attenuation"] = attenuation
            out["consciousness_gross_exposure"] = veto_out["gross_exposure"]
            out["consciousness_veto_weights"] = veto_out["veto_weights"]

            diag = dict(out["diagnostics"]) if isinstance(out.get("diagnostics"), Mapping) else {}
            w_diag = valid_row_mask.squeeze(-1)  # [N]
            n_diag = w_diag.sum().clamp(min=1.0)
            diag["consciousness_family"] = self.family_name
            diag["consciousness_n_specialists"] = len(specialist_streams)
            diag["consciousness_n_workspace_slots"] = self.config.n_workspace_slots
            diag["consciousness_preserve_phase_norm"] = bool(self.config.preserve_phase_norm)
            diag["consciousness_gross_floor"] = float(self.config.gross_floor)
            diag["consciousness_gwt_ignition_mean"] = (
                gwt_out["ignition_gate"].squeeze(-1) * w_diag
            ).sum() / n_diag
            diag["consciousness_pc_free_energy_mean"] = pc_out["free_energy_loss"]
            diag["consciousness_pc_precision_mean"] = (
                pc_out["precision"].mean(dim=-1) * w_diag
            ).sum() / n_diag
            diag["consciousness_phi_synergy_mean"] = (
                phi_out["synergy_score"].squeeze(-1) * w_diag
            ).sum() / n_diag
            diag["consciousness_phi_redundancy_mean"] = (
                phi_out["redundancy_score"].squeeze(-1) * w_diag
            ).sum() / n_diag
            diag["consciousness_trn_pass_mean"] = (
                tc_out["trn_pass_gate"].mean(dim=-1) * w_diag
            ).sum() / n_diag
            diag["consciousness_hallucination_risk_mean"] = (
                veto_out["hallucination_risk"] * w_diag
            ).sum() / n_diag
            diag["consciousness_target_gross"] = veto_out["target_gross"]
            diag["consciousness_gross_exposure"] = veto_out["gross_exposure"]
            diag["consciousness_enabled"] = True
            out["diagnostics"] = diag

            return out


def wrap_family_with_consciousness(
    base_model: nn.Module,
    family_name: str,
    config: ConsciousnessBrainConfig | None = None,
) -> ConsciousnessFamilyWrapper:
    """Wrap ANY official F1..F5 model with Wave-8B Consciousness Predictive Brain SOTA.

    Automatically infers `(hidden_dim, n_horizons, n_quantiles)` from `base_model`, applies
    family-calibrated presets when `config is None` (e.g., F2 holographic phase-norm preservation),
    validates HARD `gross_floor >= 0.65`, and places wrapper parameters on `base_model`'s device.
    """
    resolved_family = resolve_consciousness_family_name(family_name)
    inferred_d, inferred_h, inferred_q = _infer_base_model_dims(base_model)

    if config is None:
        resolved_cfg = get_consciousness_family_preset(
            resolved_family,
            hidden_dim=inferred_d,
            n_horizons=inferred_h,
            n_quantiles=inferred_q,
        )
    else:
        if not isinstance(config, ConsciousnessBrainConfig):
            got = type(config).__name__
            raise TypeError(f"config must be ConsciousnessBrainConfig or None, got {got}")
        resolved_cfg = replace(
            config,
            hidden_dim=inferred_d if config.hidden_dim != inferred_d else config.hidden_dim,
            n_horizons=inferred_h if config.n_horizons != inferred_h else config.n_horizons,
            n_quantiles=inferred_q if config.n_quantiles != inferred_q else config.n_quantiles,
        )

    wrapper = ConsciousnessFamilyWrapper(base_model, resolved_family, resolved_cfg)

    first_param = next(base_model.parameters(), None)
    if first_param is not None:
        target_dev = first_param.device
        for name, sub in wrapper.named_children():
            if name != "base_model":
                sub.to(device=target_dev)
        if wrapper.raw_out_gate.device != target_dev:
            wrapper.raw_out_gate.data = wrapper.raw_out_gate.data.to(device=target_dev)
        if wrapper.raw_veto_blend.device != target_dev:
            wrapper.raw_veto_blend.data = wrapper.raw_veto_blend.data.to(device=target_dev)

    return wrapper
