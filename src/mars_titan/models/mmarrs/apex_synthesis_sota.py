"""Wave-11 Beyond-SOTA Spectral-Surprise Precision-Gated Recurrent Synthesis (`SSPG-RS`).

Publishable non-invasive 5-stage synthesis wrapper (`ApexSynthesisFamilyWrapper`) unifying
strictly the empirically proven MARS-TITAN champions with 2025-2026 primary literature:

  - **Stage 1 (`W7A` Spectral Denoising):** Reuses `CausalOptimalSVShrinkage` (`O(N*D*r)`,
    0 `cuSOLVER` syncs, analytical Gavish-Donoho MP bulk shrinkage + Wiener idio preservation).
  - **Stage 2 (`W8D` Gauge Whitening):** Reuses `CausalFisherMetricTransport` (`O(N*D*r)`,
    `< t` covariance traces, exact Woodbury + Denman-Beavers parallel transport preconditioning
    the predictive-coding activity Hessian `kappa(H_z)`).
  - **Stage 3 (`muPC` + LaCT-Chunked `MIRAS-Yaad` Fast-Weight Memory):**
    `muPC`-scaled `(D * K_eff)^{-1/2}` Precision-Weighted Predictive Coding (`arXiv:2505.13124`)
    coupled to a LaCT-chunked (`arXiv:2505.23884`) MIRAS-Yaad Huber fast-weight memory
    (`arXiv:2504.13173`). Precision-Surprise Dual Coupling multiplicatively gates the Huber
    fast-weight gradient by spectral-informed precision `pi` in `step_matured(< t)` so structural
    surprises (`pi -> 1`) write rapidly while Brownian noise spikes (`pi -> 0`) NEVER poison
    fast weights! All stateful memory tensors use `*_traces` buffers with Frobenius clipping.
  - **Stage 4 (`InterLoop v2+`):** Reuses `IntermediateDepthAggregator` (6-step Sinkhorn +
    non-negative mHC readout), `IntermediateLatentLoopCell` (Huginn concat adapter + CompleteP
    `K^{-alpha}` + TBPTT + Ouro uniform prior + branchless Q-exit), and
    `IntermediateDeepSupervisionLoss` (Huginn Coda-Lens + Ouro Stage-II marginal-gain halting),
    strictly respecting Chapter 14 (`total_loops <= 3`), F2/3MEM complex-pair phase-norm
    preservation, and F3/3MEM `max_loops=1`.
  - **Stage 5 (`SCRC + CA-OCRC` Conformal Gate + §22.8 `LiquidityAmplitudeCalibratedHead`):**
    Delayed-feedback conformal abstention (`arXiv:2512.12844`, `arXiv:2611.17059`) hard-locked
    to `HARD_GROSS_FLOOR_MIN = 0.65` (`attenuation in [gross_floor, 1.0]`), paired with
    `LiquidityAmplitudeCalibratedHead` providing rank-preserving bounded `tanh`/Huber soft-
    clipping (suppressing `3.55x` amplitude inflation) and smooth liquidity-aware tail damping
    `sqrt(adv / median_adv)` when `adv_usd` is present (exact safe no-op when absent).

Hard Institutional Invariants:
  - Strict IEEE `FP32` (`FP64`-gradcheck safe via `_master_dtype`, `_no_autocast`).
  - `audit_zero_host_syncs == 0`, `0` AST runtime `torch.tensor(...)` calls.
  - `0` live host syncs & `0` `cuSOLVER` syncs (`ZeroSyncAndCuSolverDispatchGuard`).
  - `0` `torch._dynamo` graph breaks on `ApexSynthesisOperator`.
  - Exact `0.00e+00` 4-step prefix causality & `±1e12` shock invariance; `0.00e+00` online==batch.
  - Strictly `O(N * D * r)` up to `N = 6,000+`; `N = 0 / 1 / NaN / Inf / ±1e20` autograd safe.
  - `enabled=False` is 100% bit-for-bit identical (`0.00e+00`) to the untouched base model.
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

from .extreme_noise_rejection_sota import (
    HARD_GROSS_FLOOR_MIN,
    CausalOptimalSVShrinkage,
    OptimalSVShrinkageConfig,
    _zero_sync_quantile_1d,
)
from .intermediate_depth_compute_sota import (
    MAX_INTERLOOP_STEPS,
    IntermediateDeepSupervisionLoss,
    IntermediateDepthAggregator,
    IntermediateDepthComputeConfig,
    IntermediateLatentLoopCell,
    _extract_hidden_tensor,
    _phase_norm_preserving_residual,
    _RMSNormFP32,
    _select_tap_modules,
)
from .mars_titan_3mem_sota import fhrr_bind
from .riemannian_gauge_alpha_sota import (
    CausalFisherMetricTransport,
    RiemannianGaugeConfig,
)
from .rl_frontier_sota import VALID_MARKETS

__all__ = [
    "APEX_SYNTHESIS_ALIASES",
    "APEX_SYNTHESIS_PRESETS",
    "APEX_SYNTHESIS_VARIANTS",
    "HARD_GROSS_FLOOR_MIN",
    "ApexSynthesisConfig",
    "ApexSynthesisFamilyWrapper",
    "ApexSynthesisOperator",
    "ClosedLoopNoiseCoupledDualHead",
    "LiquidityAmplitudeCalibratedHead",
    "MuPCPrecisionYaadMemory",
    "SCRCDelayedConformalGate",
    "build_apex_synthesis_wrapper",
    "get_apex_synthesis_family_preset",
    "get_apex_synthesis_v2_family_preset",
    "resolve_apex_synthesis_family_name",
    "wrap_family_with_apex_synthesis",
]

APEX_SYNTHESIS_VARIANTS: tuple[str, ...] = (
    "F1_apex_synthesis",
    "F2_apex_synthesis",
    "F3_apex_synthesis",
    "F4_apex_synthesis",
    "F5_apex_synthesis",
    "3MEM_M8_apex_synthesis",
)

# Blueprint §2.3 Family-Optimal SSPG-RS Matrix (F1..F5 + 3MEM_M8):
APEX_SYNTHESIS_PRESETS: dict[str, dict[str, Any]] = {
    "F1_apex_synthesis": dict(
        sv_rank=16,
        gauge_rank=12,
        yaad_mode="shared_keys",
        yaad_huber_delta=1.5,
        yaad_rank=None,
        max_loops=3,
        tbptt_grad_steps=2,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
        agc_mode="standard",
    ),
    "F2_apex_synthesis": dict(
        sv_rank=12,
        use_gauge=False,
        gauge_rank=8,
        yaad_mode="givens_phase",
        yaad_huber_delta=1.5,
        yaad_rank=8,
        max_loops=2,
        tbptt_grad_steps=2,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        preserve_phase_norm=True,
        residual_gate_init=0.02,
        residual_scale_init=0.05,
        agc_mode="standard",
    ),
    "F3_apex_synthesis": dict(
        sv_rank=16,
        gauge_rank=12,
        yaad_mode="standard",
        yaad_huber_delta=1.5,
        yaad_rank=None,
        max_loops=1,
        tbptt_grad_steps=1,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
        agc_mode="standard",
    ),
    "F4_apex_synthesis": dict(
        sv_rank=16,
        gauge_rank=12,
        yaad_mode="standard",
        yaad_huber_delta=1.5,
        yaad_rank=None,
        max_loops=3,
        tbptt_grad_steps=2,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
        agc_mode="exclude_f4",
    ),
    "F5_apex_synthesis": dict(
        sv_rank=16,
        gauge_rank=12,
        yaad_mode="standard",
        yaad_huber_delta=1.5,
        yaad_rank=None,
        max_loops=3,
        tbptt_grad_steps=2,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        preserve_phase_norm=False,
        residual_gate_init=0.02,
        residual_scale_init=None,
        agc_mode="exclude_f4",
    ),
    "3MEM_M8_apex_synthesis": dict(
        sv_rank=16,
        gauge_rank=12,
        yaad_mode="coupled_m1_fast",
        yaad_huber_delta=1.5,
        yaad_rank=None,
        max_loops=1,
        tbptt_grad_steps=1,
        depth_scale_alpha=1.0,
        birkhoff_sinkhorn_iters=6,
        preserve_phase_norm=True,
        residual_gate_init=0.02,
        residual_scale_init=0.08,
        agc_mode="exclude_f4",
    ),
}

APEX_SYNTHESIS_ALIASES: dict[str, str] = {
    "F1": "F1_apex_synthesis",
    "f1": "F1_apex_synthesis",
    "F1_super_champ": "F1_apex_synthesis",
    "F1_interloop": "F1_apex_synthesis",
    "F1_apex_synthesis": "F1_apex_synthesis",
    "titans_original": "F1_apex_synthesis",
    "F2": "F2_apex_synthesis",
    "f2": "F2_apex_synthesis",
    "F2_super_champ": "F2_apex_synthesis",
    "F2_holonic_multiscale": "F2_apex_synthesis",
    "F2_interloop": "F2_apex_synthesis",
    "F2_apex_synthesis": "F2_apex_synthesis",
    "holographic_brain": "F2_apex_synthesis",
    "F3": "F3_apex_synthesis",
    "f3": "F3_apex_synthesis",
    "F3_super_champ": "F3_apex_synthesis",
    "F3_interloop": "F3_apex_synthesis",
    "F3_apex_synthesis": "F3_apex_synthesis",
    "mmarrs_titan": "F3_apex_synthesis",
    "F4": "F4_apex_synthesis",
    "f4": "F4_apex_synthesis",
    "F4_super_champ": "F4_apex_synthesis",
    "F4_arsenal32": "F4_apex_synthesis",
    "F4_interloop": "F4_apex_synthesis",
    "F4_apex_synthesis": "F4_apex_synthesis",
    "titans_cognitive_core": "F4_apex_synthesis",
    "F5": "F5_apex_synthesis",
    "f5": "F5_apex_synthesis",
    "F5_super_champ": "F5_apex_synthesis",
    "F5_apex_agentic": "F5_apex_synthesis",
    "F5_apex_interloop": "F5_apex_synthesis",
    "F5_apex_ultimate_sota": "F5_apex_synthesis",
    "F5_apex_synthesis": "F5_apex_synthesis",
    "3MEM": "3MEM_M8_apex_synthesis",
    "3mem": "3MEM_M8_apex_synthesis",
    "3MEM_M8": "3MEM_M8_apex_synthesis",
    "3mem_m8": "3MEM_M8_apex_synthesis",
    "3MEM_M8_super_crown": "3MEM_M8_apex_synthesis",
    "3MEM_M8_apex_synthesis": "3MEM_M8_apex_synthesis",
    "MarsTitanThreeMemoryV3": "3MEM_M8_apex_synthesis",
}


# =============================================================================
# Strict-FP32 / FP64-Gradcheck / Zero-Sync / Zero-`torch.tensor()` Utilities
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
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite (got {val!r})")
    return fv


def _haar_jitter_ratio(h: Tensor, *, eps: float = 1e-6) -> Tensor:
    """Overflow-proof Parseval Haar high-frequency jitter ratio `[N, 1]` in `[0, 1]`."""
    n_assets = int(h.shape[0])
    even_len = (int(h.shape[-1]) // 2) * 2
    if n_assets == 0 or even_len == 0:
        return torch.zeros((n_assets, 1), device=h.device, dtype=h.dtype)
    scale = h.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    hs = h / scale
    eps_s = (float(eps) / scale) / scale
    h_even = hs[:, 0:even_len:2]
    h_odd = hs[:, 1:even_len:2]
    h_smooth = 0.5 * (h_even + h_odd)
    h_jit = 0.5 * (h_even - h_odd)
    e_sig = (h_smooth * h_smooth).mean(dim=-1, keepdim=True)
    e_jit = (h_jit * h_jit).mean(dim=-1, keepdim=True)
    return (e_jit / (e_sig + e_jit + eps_s + 1e-12)).clamp(0.0, 1.0)


def resolve_apex_synthesis_family_name(family_name: str) -> str:
    """Resolve any official F1..F5 or 3MEM_M8 tag into canonical `*_apex_synthesis`."""
    key = str(family_name).strip()
    if key in APEX_SYNTHESIS_ALIASES:
        return APEX_SYNTHESIS_ALIASES[key]
    low = key.lower()
    if "3mem" in low or "three_memory" in low:
        return "3MEM_M8_apex_synthesis"
    if low.startswith("f1") or "titans_original" in low:
        return "F1_apex_synthesis"
    if low.startswith("f2") or "holographic" in low or "holonic" in low:
        return "F2_apex_synthesis"
    if low.startswith("f3") or "mmarrs" in low:
        return "F3_apex_synthesis"
    if low.startswith("f4") or "cognitive" in low or "arsenal" in low:
        return "F4_apex_synthesis"
    if low.startswith("f5") or "apex" in low:
        return "F5_apex_synthesis"
    raise ValueError(
        f"Unsupported family_name={family_name!r}; expected one of {APEX_SYNTHESIS_VARIANTS} "
        "or an official F1..F5 / 3MEM_M8 identifier."
    )


def _infer_base_model_dims(base_model: nn.Module) -> tuple[int, int, int, Literal["US", "CN"]]:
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


# =============================================================================
# Configuration (Anti-Cash-Hiding gross_floor >= 0.65 & K <= 3 Locked)
# =============================================================================


@dataclass(frozen=True)
class ApexSynthesisConfig:
    """Configuration for Wave-11 `SSPG-RS` (`ApexSynthesisFamilyWrapper`)."""

    hidden_dim: int = 128
    n_horizons: int = 6
    n_quantiles: int = 9
    market: Literal["US", "CN"] = "US"

    # Stage 1: W7A CausalOptimalSVShrinkage
    sv_rank: int = 16
    sv_power_iters: int = 3
    sv_ritz_iters: int = 4

    # Stage 2: W8D CausalFisherMetricTransport (disabled on F2 to preserve FHRR complex phases)
    use_gauge: bool = True
    gauge_rank: int = 12
    cov_ema_decay: float = 0.80
    cov_subspace_iters: int = 3
    denman_beavers_iters: int = 8

    # Stage 3: muPC Precision-Weighted PC + LaCT-Chunked MIRAS-Yaad Fast-Weight Memory
    yaad_mode: Literal["standard", "shared_keys", "givens_phase", "coupled_m1_fast"] = "standard"
    yaad_rank: int | None = None
    yaad_huber_delta: float = 1.5
    yaad_eta: float = 0.60
    yaad_theta: float = 0.15
    yaad_alpha: float = 0.08
    yaad_w_max: float = 2.0
    mupc_step_size_init: float = 0.35
    mupc_noise_sens_init: float = 1.60
    w_free_energy: float = 0.05

    # Stage 4: InterLoop v2+ (Huginn + CompleteP + Ouro + 6-iter Sinkhorn mHC)
    max_loops: int = 3
    max_depth_taps: int = 6
    birkhoff_sinkhorn_iters: int = 6
    depth_scale_alpha: float = 1.0
    tbptt_grad_steps: int | None = 2
    use_huginn_concat_adapter: bool = True
    use_nonneg_mhc_readout: bool = True
    prior_kind: Literal["uniform", "geometric"] = "uniform"
    marginal_gain_weight: float = 0.05
    marginal_gain_gamma: float = 0.005
    marginal_gain_slope: float = 50.0
    q_exit_threshold: float | None = None
    preserve_phase_norm: bool = False
    residual_gate_init: float = 0.02
    residual_scale_init: float | None = None
    w_lcka: float = 0.05
    w_ponder: float = 0.02
    w_ortho: float = 0.05
    w_deep_sup: float = 0.15

    # Stage 5a: SCRC + CA-OCRC Delayed-Feedback Conformal Abstention Gate
    gross_floor: float = 0.65
    ocrc_tau_init: float = 0.65
    ocrc_temp: float = 0.15
    ocrc_target_risk_alpha: float = 0.45
    ocrc_step_eta: float = 0.05
    ocrc_tau_min: float = 0.10
    ocrc_tau_max: float = 0.95
    w_scrc_calib: float = 0.02

    # Stage 5b: §22.8 Forensic Diagnostic Fix (LiquidityAmplitudeCalibratedHead)
    enable_liquidity_amplitude_calibration: bool = True
    amplitude_clip_sigma: float = 2.5
    amplitude_abs_cap: float | None = 0.25
    amplitude_mode: Literal["tanh", "huber"] = "tanh"
    liquidity_damp_floor: float = 0.35
    liquidity_damp_ceil: float = 1.0
    liquidity_damp_strength: float = 1.0

    # Stage 5c: Opt-in ClosedLoopNoiseCoupledDualHead (TFM innovation, beta-NLL=0.5 + ortho sub)
    enable_closed_loop_noise_head: bool = False
    noise_head_beta_nll: float = 0.5
    w_noise_beta_nll: float = 0.15
    w_noise_ortho: float = 0.10
    w_noise_micro_jump: float = 0.05
    noise_sub_gate_init: float = 0.15
    noise_log_sigma_min: float = -6.0
    noise_log_sigma_max: float = 1.5

    # Family metadata & global switch
    agc_mode: Literal["standard", "exclude_f4"] = "standard"
    enabled: bool = True
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if (
            isinstance(self.hidden_dim, bool)
            or not isinstance(self.hidden_dim, int)
            or self.hidden_dim < 4
        ):
            raise ValueError(f"hidden_dim must be int >= 4, got {self.hidden_dim!r}")
        if (
            isinstance(self.n_horizons, bool)
            or not isinstance(self.n_horizons, int)
            or self.n_horizons < 1
        ):
            raise ValueError(f"n_horizons must be int >= 1, got {self.n_horizons!r}")
        if (
            isinstance(self.n_quantiles, bool)
            or not isinstance(self.n_quantiles, int)
            or self.n_quantiles < 1
        ):
            raise ValueError(f"n_quantiles must be int >= 1, got {self.n_quantiles!r}")
        if self.market not in VALID_MARKETS:
            raise ValueError(f"FM-8 invalid market {self.market!r}; must be in {VALID_MARKETS}")
        if isinstance(self.max_loops, bool) or not isinstance(self.max_loops, int):
            raise ValueError(f"max_loops must be int, got {self.max_loops!r}")
        if not (1 <= self.max_loops <= MAX_INTERLOOP_STEPS):
            raise ValueError(
                f"max_loops={self.max_loops} violates Chapter 14 inverted-U law: "
                f"must satisfy 1 <= max_loops <= {MAX_INTERLOOP_STEPS}."
            )
        for iname in (
            "sv_rank",
            "sv_power_iters",
            "sv_ritz_iters",
            "gauge_rank",
            "cov_subspace_iters",
            "denman_beavers_iters",
            "max_depth_taps",
            "birkhoff_sinkhorn_iters",
        ):
            iv = getattr(self, iname)
            if isinstance(iv, bool) or not isinstance(iv, int) or iv < 1:
                raise ValueError(f"{iname} must be int >= 1, got {iv!r}")
        if self.yaad_rank is not None and (
            isinstance(self.yaad_rank, bool)
            or not isinstance(self.yaad_rank, int)
            or self.yaad_rank < 2
        ):
            raise ValueError(f"yaad_rank must be None or int >= 2, got {self.yaad_rank!r}")
        if self.tbptt_grad_steps is not None and (
            isinstance(self.tbptt_grad_steps, bool)
            or not isinstance(self.tbptt_grad_steps, int)
            or self.tbptt_grad_steps < 1
        ):
            raise ValueError(
                f"tbptt_grad_steps must be None or int >= 1, got {self.tbptt_grad_steps!r}"
            )
        if self.yaad_mode not in ("standard", "shared_keys", "givens_phase", "coupled_m1_fast"):
            raise ValueError(f"Invalid yaad_mode={self.yaad_mode!r}")
        if self.prior_kind not in ("uniform", "geometric"):
            raise ValueError(f"Invalid prior_kind={self.prior_kind!r}")
        if self.amplitude_mode not in ("tanh", "huber"):
            raise ValueError(f"Invalid amplitude_mode={self.amplitude_mode!r}")
        if self.agc_mode not in ("standard", "exclude_f4"):
            raise ValueError(f"Invalid agc_mode={self.agc_mode!r}")

        for fname in (
            "cov_ema_decay",
            "yaad_huber_delta",
            "yaad_eta",
            "yaad_theta",
            "yaad_alpha",
            "yaad_w_max",
            "mupc_step_size_init",
            "mupc_noise_sens_init",
            "w_free_energy",
            "depth_scale_alpha",
            "marginal_gain_weight",
            "marginal_gain_gamma",
            "marginal_gain_slope",
            "residual_gate_init",
            "w_lcka",
            "w_ponder",
            "w_ortho",
            "w_deep_sup",
            "gross_floor",
            "ocrc_tau_init",
            "ocrc_temp",
            "ocrc_target_risk_alpha",
            "ocrc_step_eta",
            "ocrc_tau_min",
            "ocrc_tau_max",
            "w_scrc_calib",
            "amplitude_clip_sigma",
            "liquidity_damp_floor",
            "liquidity_damp_ceil",
            "liquidity_damp_strength",
            "noise_head_beta_nll",
            "w_noise_beta_nll",
            "w_noise_ortho",
            "w_noise_micro_jump",
            "noise_sub_gate_init",
            "noise_log_sigma_min",
            "noise_log_sigma_max",
            "eps",
        ):
            _check_finite_float(fname, getattr(self, fname))

        if not (0.0 <= self.noise_head_beta_nll <= 1.0):
            raise ValueError(
                f"noise_head_beta_nll must be in [0, 1], got {self.noise_head_beta_nll!r}"
            )
        if not (self.noise_log_sigma_min < self.noise_log_sigma_max):
            raise ValueError("noise_log_sigma_min must be < noise_log_sigma_max.")

        if self.residual_scale_init is not None:
            rs = _check_finite_float("residual_scale_init", self.residual_scale_init)
            if not (0.0 < rs < 0.99):
                raise ValueError(f"residual_scale_init must be in (0, 0.99), got {rs!r}")
        if self.q_exit_threshold is not None:
            qt = _check_finite_float("q_exit_threshold", self.q_exit_threshold)
            if not (0.0 < qt <= 1.0):
                raise ValueError(f"q_exit_threshold must be in (0, 1], got {qt!r}")
        if self.amplitude_abs_cap is not None:
            ac = _check_finite_float("amplitude_abs_cap", self.amplitude_abs_cap)
            if ac <= 0.0:
                raise ValueError(f"amplitude_abs_cap must be > 0, got {ac!r}")

        if not (HARD_GROSS_FLOOR_MIN <= self.gross_floor <= 1.0):
            raise ValueError(
                f"Anti-cash-hiding lock violated: gross_floor={self.gross_floor} must satisfy "
                f"{HARD_GROSS_FLOOR_MIN} <= gross_floor <= 1.0."
            )
        if not (0.0 < self.cov_ema_decay < 1.0):
            raise ValueError(f"cov_ema_decay must be in (0, 1), got {self.cov_ema_decay!r}")
        if not (self.yaad_huber_delta > 0.0 and self.yaad_w_max > 0.0 and self.yaad_theta > 0.0):
            raise ValueError("yaad_huber_delta, yaad_w_max, and yaad_theta must be > 0.")
        if not (0.0 <= self.yaad_eta < 1.0 and 0.0 <= self.yaad_alpha < 1.0):
            raise ValueError("yaad_eta and yaad_alpha must be in [0, 1).")
        if not (0.0 < self.ocrc_temp and 0.0 <= self.ocrc_tau_min < self.ocrc_tau_max <= 1.0):
            raise ValueError("Invalid OCRC temperature or tau bounds.")
        if not (0.0 < self.amplitude_clip_sigma):
            raise ValueError(f"amplitude_clip_sigma must be > 0, got {self.amplitude_clip_sigma!r}")
        if not (0.0 < self.liquidity_damp_floor <= self.liquidity_damp_ceil <= 2.0):
            raise ValueError("Invalid liquidity_damp_floor / liquidity_damp_ceil bounds.")
        if not (0.0 <= self.liquidity_damp_strength <= 1.0):
            raise ValueError("liquidity_damp_strength must be in [0, 1].")
        if self.eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.eps!r}")


def get_apex_synthesis_family_preset(
    family_name: str,
    *,
    hidden_dim: int = 128,
    n_horizons: int = 6,
    n_quantiles: int = 9,
    market: Literal["US", "CN"] = "US",
    enable_closed_loop_noise_coupling: bool = False,
    **overrides: Any,
) -> ApexSynthesisConfig:
    """Return blueprint §2.3 family-optimal `ApexSynthesisConfig` for `F1..F5` + `3MEM_M8`."""
    resolved = resolve_apex_synthesis_family_name(family_name)
    spec = dict(APEX_SYNTHESIS_PRESETS[resolved])
    # Blueprint §2.3: F5_apex_synthesis caps outer loops to 2 at D >= 1024
    if resolved == "F5_apex_synthesis" and int(hidden_dim) >= 1024:
        spec["max_loops"] = 2
    spec["sv_rank"] = min(int(spec["sv_rank"]), int(hidden_dim))
    spec["gauge_rank"] = min(int(spec["gauge_rank"]), int(hidden_dim))
    if spec.get("yaad_rank") is not None:
        spec["yaad_rank"] = min(int(spec["yaad_rank"]), int(hidden_dim))
    if enable_closed_loop_noise_coupling:
        spec["enable_closed_loop_noise_head"] = True
    spec.update(overrides)
    return ApexSynthesisConfig(
        hidden_dim=int(hidden_dim),
        n_horizons=int(n_horizons),
        n_quantiles=int(n_quantiles),
        market=market,
        **spec,
    )


def get_apex_synthesis_v2_family_preset(
    family_name: str,
    *,
    hidden_dim: int = 128,
    n_horizons: int = 6,
    n_quantiles: int = 9,
    market: Literal["US", "CN"] = "US",
    enable_closed_loop_noise_coupling: bool = True,
    **overrides: Any,
) -> ApexSynthesisConfig:
    """Return Wave-11 v2 family preset with ClosedLoopNoiseCoupledDualHead enabled by default."""
    return get_apex_synthesis_family_preset(
        family_name,
        hidden_dim=hidden_dim,
        n_horizons=n_horizons,
        n_quantiles=n_quantiles,
        market=market,
        enable_closed_loop_noise_coupling=enable_closed_loop_noise_coupling,
        **overrides,
    )


# =============================================================================
# Stage 3: muPC Precision-Weighted PC + LaCT/MIRAS-Yaad Huber Fast-Weight Memory
# =============================================================================


class MuPCPrecisionYaadMemory(nn.Module):
    """Stage 3: `muPC` `(D * K_eff)^{-1/2}` Precision-Weighted PC + LaCT MIRAS-Yaad Memory.

    - Forward (`t`): computes key `k_t = W_k h_tilde`, fast-weight + slow SwiGLU expectation
      `h_hat = M_slow(k_t) + k_t @ W_{<t}`, error `e_t = h_tilde - h_hat`, spectral-informed
      precision `pi = sigmoid(f_pi(norm(h_hat), |e_t|) - s_noise * (c1*e_bulk + c2*jit + c3*miss))`
      and `muPC` update `h_pc = h_tilde + (step_size / sqrt(D * K_eff)) * W_err(norm(pi * e_t))`
      with `W_err ~ N(0, 1)` so update RMS is width-invariant across `D = 32..2048`!
    - Matured update (`step_matured(< t)`): runs 1 compute-bound LaCT cross-sectional GEMM
      with MIRAS-Yaad Huber attentional bias multiplicatively gated by spectral precision `pi`,
      stopping Brownian noise shocks from poisoning `yaad_w_traces`, clipped to `||W||_F <= W_max`.
    """

    def __init__(self, config: ApexSynthesisConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        default_rank = max(8, min(self.hidden_dim, self.hidden_dim // 2))
        self.key_dim = (
            max(2, min(int(config.yaad_rank), self.hidden_dim))
            if config.yaad_rank is not None
            else default_rank
        )
        self.k_eff = max(1, int(config.max_loops) + 1)
        self.mupc_scale = 1.0 / math.sqrt(float(self.hidden_dim) * float(self.k_eff))
        self.use_givens_phase = config.yaad_mode == "givens_phase"
        self.eps = float(config.eps)

        self.in_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.key_norm = _RMSNormFP32(self.key_dim, eps=self.eps)
        self.hat_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.err_in_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.err_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)

        # Key projection & SwiGLU slow generative memory prior
        self.w_k = nn.Linear(self.hidden_dim, self.key_dim, bias=False)
        self.w_slow_gate = nn.Linear(self.key_dim, self.key_dim, bias=True)
        self.w_slow_up = nn.Linear(self.key_dim, self.key_dim, bias=True)
        self.w_slow_out = nn.Linear(self.key_dim, self.hidden_dim, bias=True)

        # Optional F2 norm-preserving 2D Givens phase role vector
        if self.use_givens_phase:
            self.phase_role: nn.Parameter | None = nn.Parameter(
                torch.randn(self.key_dim, dtype=torch.float32) * 0.25
            )
        else:
            self.register_parameter("phase_role", None)

        # Deterministic unit-norm target-to-latent buffer used strictly in step_matured(< t)
        j_idx = torch.arange(self.hidden_dim, dtype=torch.float32) + 0.5
        t_dir = torch.cos((math.pi / float(self.hidden_dim)) * j_idx)
        t_dir = t_dir / torch.linalg.vector_norm(t_dir).clamp_min(1e-8)
        self.register_buffer("matured_target_dir", t_dir.unsqueeze(0), persistent=True)

        # Dynamic spectral-informed log-precision network f_pi(norm(h_hat), smooth_|e_t|)
        pi_mid = max(16, self.hidden_dim // 2)
        self.pi_w1 = nn.Linear(2 * self.hidden_dim, pi_mid, bias=True)
        self.pi_w2 = nn.Linear(pi_mid, self.hidden_dim, bias=True)
        self.raw_noise_sens = nn.Parameter(
            torch.full((1,), _inv_softplus(config.mupc_noise_sens_init), dtype=torch.float32)
        )

        # muPC belief update (W_err ~ N(0, 1) scaled by (D * K_eff)^{-1/2}, arXiv:2505.13124)
        self.w_err = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.raw_step_size = nn.Parameter(
            torch.full((1,), _inv_sigmoid(config.mupc_step_size_init), dtype=torch.float32)
        )

        # Strictly causal `< t` fast-weight memory buffers (ALL end in `_traces`, exact 0.0 reset!)
        self.register_buffer(
            "yaad_w_traces",
            torch.zeros((self.key_dim, self.hidden_dim), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "yaad_mom_traces",
            torch.zeros((self.key_dim, self.hidden_dim), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "yaad_step_traces",
            torch.zeros((), dtype=torch.float32),
            persistent=True,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.w_k.weight, gain=0.8)
        nn.init.xavier_uniform_(self.w_slow_gate.weight, gain=0.6)
        nn.init.zeros_(self.w_slow_gate.bias)
        nn.init.xavier_uniform_(self.w_slow_up.weight, gain=0.6)
        nn.init.zeros_(self.w_slow_up.bias)
        nn.init.xavier_uniform_(self.w_slow_out.weight, gain=0.4)
        nn.init.zeros_(self.w_slow_out.bias)
        nn.init.xavier_uniform_(self.pi_w1.weight, gain=0.5)
        nn.init.zeros_(self.pi_w1.bias)
        nn.init.xavier_uniform_(self.pi_w2.weight, gain=0.25)
        nn.init.constant_(self.pi_w2.bias, 1.2)
        # Exact muPC Table 1 init: W_err ~ N(0, 1), premultiplied by (D * K_eff)^{-1/2}
        nn.init.normal_(self.w_err.weight, mean=0.0, std=1.0)

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset all causal `< t` MIRAS-Yaad fast-weight traces to exact fresh zero state."""
        self.yaad_w_traces.zero_()
        self.yaad_mom_traces.zero_()
        self.yaad_step_traces.zero_()

    def forward(
        self,
        h_tilde: Tensor,
        *,
        e_bulk: Tensor | None = None,
        mod_miss: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Run strictly causal `< t` Yaad recall + `muPC` precision-weighted belief update."""
        dt = _master_dtype(h_tilde)
        dev = h_tilde.device
        n_assets = int(h_tilde.shape[0])

        with _no_autocast(dev):
            ht = _sanitize(h_tilde.to(dtype=dt))
            if valid_mask is None:
                wf = torch.isfinite(h_tilde).all(dim=-1, keepdim=True).to(dtype=dt)
            else:
                vm = _sanitize(valid_mask.to(device=dev, dtype=dt)).clamp(0.0, 1.0)
                wf = vm.unsqueeze(-1) if vm.ndim == 1 else vm
            n_eff = wf.sum().clamp(min=1.0)

            # 1) Key projection + optional F2 2D Givens phase binding
            ht_norm = self.in_norm(ht)
            k_raw = F.linear(ht_norm, self.w_k.weight.to(dtype=dt))
            k_t = self.key_norm(k_raw)  # [N, d_k]
            if self.use_givens_phase and self.phase_role is not None:
                k_t = fhrr_bind(k_t, self.phase_role.to(device=dev, dtype=dt).unsqueeze(0))

            # 2) Top-down expectation h_hat = SwiGLU_slow(k_t) + k_t @ W_{<t} (strictly < t!)
            g_slow = F.silu(
                F.linear(
                    k_t, self.w_slow_gate.weight.to(dtype=dt), self.w_slow_gate.bias.to(dtype=dt)
                )
            ) * F.linear(k_t, self.w_slow_up.weight.to(dtype=dt), self.w_slow_up.bias.to(dtype=dt))
            h_hat_slow = F.linear(
                g_slow, self.w_slow_out.weight.to(dtype=dt), self.w_slow_out.bias.to(dtype=dt)
            )
            w_fast_prev = self.yaad_w_traces.detach().to(device=dev, dtype=dt).clone()
            h_hat = h_hat_slow + (k_t @ w_fast_prev)  # [N, D]

            # 3) Raw prediction error & spectral-informed log-precision
            e_t = ht - h_hat
            e_abs_smooth = torch.sqrt(e_t * e_t + self.eps * self.eps)

            pi_in = torch.cat((self.hat_norm(h_hat), self.err_in_norm(e_abs_smooth)), dim=-1)
            pi_hid = F.silu(
                F.linear(pi_in, self.pi_w1.weight.to(dtype=dt), self.pi_w1.bias.to(dtype=dt))
            )
            log_pi_neural = F.linear(
                pi_hid, self.pi_w2.weight.to(dtype=dt), self.pi_w2.bias.to(dtype=dt)
            )

            haar_jit = _haar_jitter_ratio(ht, eps=self.eps)  # [N, 1]
            if e_bulk is not None:
                eb = _sanitize(e_bulk.to(device=dev, dtype=dt)).clamp(0.0, 5.0)
                eb_2d = eb.unsqueeze(-1) if eb.ndim == 1 else eb
            else:
                eb_2d = torch.zeros((n_assets, 1), device=dev, dtype=dt)
            if mod_miss is not None:
                mm = _sanitize(mod_miss.to(device=dev, dtype=dt)).clamp(0.0, 5.0)
                mm_2d = mm.unsqueeze(-1) if mm.ndim == 1 else mm
            else:
                mm_2d = torch.zeros((n_assets, 1), device=dev, dtype=dt)

            s_noise = F.softplus(self.raw_noise_sens.to(device=dev, dtype=dt)).clamp(max=6.0)
            noise_drive = 1.5 * eb_2d + 2.5 * haar_jit + 1.5 * mm_2d
            log_pi = (log_pi_neural - s_noise * noise_drive).clamp(-10.0, 10.0)
            pi = torch.sigmoid(log_pi)  # [N, D]

            # 4) muPC-scaled (D * K_eff)^{-1/2} precision-weighted belief update
            step_size = torch.sigmoid(self.raw_step_size.to(device=dev, dtype=dt))
            err_n = self.err_norm(pi * e_t)
            delta_pc = F.linear(err_n, self.w_err.weight.to(dtype=dt))
            h_pc = ht + (step_size * self.mupc_scale) * delta_pc
            # Zero-anchor matured_target_proj smoothly only when needed? No, keep it decoupled
            # from forward so forward is 100% independent of targets; matured_target_proj is used
            # strictly inside step_matured(< t) with requires_grad=False or no_grad.

            # 5) Numerically stable Laplace Variational Free Energy
            err_sq_bounded = (e_t * e_t).clamp(max=25.0)
            neg_log_pi = -F.logsigmoid(log_pi)
            free_energy_per_asset = (0.5 * (pi * err_sq_bounded + neg_log_pi)).mean(dim=-1)
            free_energy_loss = (free_energy_per_asset * wf.squeeze(-1)).sum() / n_eff
            yaad_w_norm = torch.linalg.matrix_norm(w_fast_prev, ord="fro")

            return {
                "h_pc": h_pc,
                "h_hat": h_hat,
                "yaad_k": k_t,
                "precision": pi,
                "log_pi": log_pi,
                "prediction_error": e_t,
                "haar_jitter": haar_jit.squeeze(-1),
                "free_energy_per_asset": free_energy_per_asset,
                "free_energy_loss": free_energy_loss,
                "yaad_w_norm": yaad_w_norm,
            }

    @torch.no_grad()
    def step_matured(
        self,
        matured_k: Tensor,
        matured_h_tilde: Tensor,
        matured_pi: Tensor,
        matured_targets: Tensor | None = None,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """LaCT-chunked MIRAS-Yaad Huber fast-weight update strictly on matured `< t` data.

        Executes 1 compute-bound FP32 GEMM across the full matured cross-section (`N_t`),
        gating Huber attentional gradients multiplicatively by spectral precision `pi` so
        structural surprises (`pi -> 1`) update `W_t` while Brownian noise (`pi -> 0`) is ignored!
        """
        dev = self.yaad_w_traces.device
        dt = self.yaad_w_traces.dtype
        n_assets = int(matured_k.shape[0])
        if n_assets == 0:
            w_n = torch.linalg.matrix_norm(self.yaad_w_traces, ord="fro")
            return {
                "yaad_grad_norm": torch.zeros((), device=dev, dtype=dt),
                "yaad_w_norm": w_n,
                "yaad_step_count": self.yaad_step_traces.clone(),
            }

        with _no_autocast(dev):
            km = _sanitize(matured_k.detach().to(device=dev, dtype=dt))
            vm_base = _sanitize(matured_h_tilde.detach().to(device=dev, dtype=dt), clip=12.0)
            pm = _sanitize(matured_pi.detach().to(device=dev, dtype=dt)).clamp(0.0, 1.0)

            fin = (
                torch.isfinite(matured_k.detach().to(device=dev)).all(dim=-1)
                & torch.isfinite(matured_h_tilde.detach().to(device=dev)).all(dim=-1)
                & torch.isfinite(matured_pi.detach().to(device=dev)).all(dim=-1)
            )
            if valid_mask is not None:
                v_raw = valid_mask.detach().to(device=dev).reshape(n_assets)
                if v_raw.dtype == torch.bool:
                    fin = fin & v_raw
                else:
                    fin = fin & torch.isfinite(v_raw) & (v_raw > 0.5)

            # Construct matured target value v_t combining canonical state + matured return hint
            v_target = vm_base
            if matured_targets is not None and int(matured_targets.shape[0]) == n_assets:
                y_raw = matured_targets.detach().to(device=dev, dtype=dt)
                y_1d = y_raw[:, 0] if y_raw.ndim >= 2 else y_raw
                y_fin = torch.isfinite(y_1d)
                fin = fin & y_fin
                y_clamped = _sanitize(y_1d, 0.0, clip=0.5).unsqueeze(-1) * 4.0
                hint = y_clamped * self.matured_target_dir.to(device=dev, dtype=dt)
                v_target = vm_base + hint

            wf = fin.to(dtype=dt).unsqueeze(-1)  # [N, 1]
            n_valid = wf.sum()
            has_valid = n_valid >= 1.0
            n_safe = n_valid.clamp_min(1.0)

            # MIRAS-Yaad Huber attentional bias gradient:
            #   r_i = (k_i @ W_{t-1}) - v_i;  g_r = r_i * min(1, delta / ||r_i||_2)
            w_prev = self.yaad_w_traces
            mom_prev = self.yaad_mom_traces
            res = (km @ w_prev) - v_target  # [N, D]
            res_scale = res.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            res_s = res / res_scale
            res_norm = res_scale * torch.sqrt(
                (res_s * res_s).sum(dim=-1, keepdim=True) + (self.eps / res_scale) / res_scale
            )
            delta = float(self.config.yaad_huber_delta)
            huber_scale = delta / res_norm.clamp(min=delta)
            g_huber = res * huber_scale  # [N, D], strictly bounded ||g_huber_i||_2 <= delta!

            # Precision-Surprise Dual Coupling: gate Huber gradient by spectral precision pi!
            g_gated = g_huber * pm * wf  # [N, D]
            grad_w = (km.transpose(0, 1) @ g_gated) / n_safe  # [d_k, D] — 1 LaCT FP32 GEMM!
            grad_w = _sanitize(grad_w, 0.0)

            eta = float(self.config.yaad_eta)
            theta = float(self.config.yaad_theta)
            alpha = float(self.config.yaad_alpha)
            w_max = float(self.config.yaad_w_max)

            mom_next = eta * mom_prev - theta * grad_w
            w_cand = (1.0 - alpha) * w_prev + mom_next

            # Frobenius norm projection ||W_t||_F <= W_max (zero host syncs!)
            w_cand_norm = torch.linalg.matrix_norm(w_cand, ord="fro").clamp_min(1e-8)
            clip_scale = (w_max / w_cand_norm).clamp_max(1.0)
            w_next = w_cand * clip_scale

            self.yaad_mom_traces.copy_(torch.where(has_valid, mom_next, mom_prev))
            self.yaad_w_traces.copy_(torch.where(has_valid, w_next, w_prev))
            self.yaad_step_traces.copy_(
                torch.where(has_valid, self.yaad_step_traces + 1.0, self.yaad_step_traces)
            )
            return {
                "yaad_grad_norm": torch.linalg.matrix_norm(grad_w, ord="fro"),
                "yaad_w_norm": torch.linalg.matrix_norm(self.yaad_w_traces, ord="fro"),
                "yaad_step_count": self.yaad_step_traces.clone(),
            }

    def fused_k5_deltanet_scan(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        alpha_decay: Tensor,
        beta: Tensor,
        *,
        initial_state: Tensor | None = None,
        yaad_delta: float | Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Wire certified `K5-DELTANET` (`fused_gated_deltanet_yaad_fp32`, `#2638` Table 2)."""
        from mars_titan.v15.kernels.triton_v15_geometry_kernels import (
            fused_gated_deltanet_yaad_fp32,
            gated_deltanet_yaad_fp64_reference,
        )

        eff_delta = float(self.config.yaad_huber_delta) if yaad_delta is None else yaad_delta
        is_cap = q.is_cuda and torch.cuda.is_current_stream_capturing()
        try:
            return fused_gated_deltanet_yaad_fp32(
                q,
                k,
                v,
                alpha_decay,
                beta,
                initial_state=initial_state,
                yaad_delta=eff_delta,
                check_finite=not is_cap,
            )
        except RuntimeError as exc:
            if q.is_cuda or not ("cudnn." in str(exc) and "tf32" in str(exc)):
                raise
            o64, s64 = gated_deltanet_yaad_fp64_reference(
                q, k, v, alpha_decay, beta, initial_state=initial_state, yaad_delta=eff_delta
            )
            return o64.to(dtype=torch.float32), s64.to(dtype=torch.float32)


# =============================================================================
# Stage 5a: SCRC + CA-OCRC Delayed-Feedback Conformal Abstention Gate
# =============================================================================


class SCRCDelayedConformalGate(nn.Module):
    """Selective & Delayed-Feedback Online Conformal Risk Control Gate (`gross_floor >= 0.65`).

    Combines SCRC (`arXiv:2512.12844`) coverage-floored abstention with CA-OCRC
    (`arXiv:2611.17059`) delayed-feedback online threshold adaptation strictly inside
    `step_matured(< t)`:
        `attenuation_i = gross_floor + (1 - gross_floor) * sigmoid((tau_ocrc - risk_score_i) / T)`
    Mathematically guarantees `attenuation_i in [gross_floor, 1.0]` with `gross_floor >= 0.65`.
    """

    def __init__(self, config: ApexSynthesisConfig) -> None:
        super().__init__()
        if not (HARD_GROSS_FLOOR_MIN <= float(config.gross_floor) <= 1.0):
            raise ValueError(
                f"Anti-cash-hiding lock violated: gross_floor={config.gross_floor} "
                f"< {HARD_GROSS_FLOOR_MIN}"
            )
        self.config = config
        self.gross_floor = float(config.gross_floor)
        self.ocrc_temp = float(config.ocrc_temp)
        self.eps = float(config.eps)

        # 4-feature risk calibration head: [mean(1 - pi), tanh(free_energy), p_noise, loop_conflict]
        self.calib_head = nn.Linear(4, 1, bias=True)
        self._init_weights()

        # Strictly causal `< t` CA-OCRC threshold traces (all end in `_traces`, exact 0.0 reset!)
        self.register_buffer(
            "ocrc_tau_traces", torch.zeros((), dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "ocrc_step_traces", torch.zeros((), dtype=torch.float32), persistent=True
        )
        # Optional frozen `cal`-only quantile threshold (0 eval lookahead)
        self.register_buffer(
            "cal_tau_frozen", torch.zeros((), dtype=torch.float32), persistent=True
        )
        self.register_buffer("cal_tau_active", torch.zeros((), dtype=torch.bool), persistent=True)

    def _init_weights(self) -> None:
        with torch.no_grad():
            self.calib_head.weight.copy_(torch.full((1, 4), 0.75, dtype=torch.float32))
            self.calib_head.bias.fill_(-1.10)

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset online `< t` CA-OCRC threshold traces (preserves frozen `cal` calibration)."""
        self.ocrc_tau_traces.zero_()
        self.ocrc_step_traces.zero_()

    @torch.no_grad()
    def calibrate_frozen_quantile(
        self,
        cal_risk_scores: Tensor,
        *,
        valid_mask: Tensor | None = None,
        keep_quantile: float | None = None,
    ) -> Tensor:
        """Freeze zero-sync `sort+gather` calibration quantile strictly on `cal` split."""
        q_lvl = (
            float(keep_quantile)
            if keep_quantile is not None
            else (1.0 - float(self.config.ocrc_target_risk_alpha))
        )
        q_lvl = min(max(q_lvl, 0.10), 0.98)
        tau_q = _zero_sync_quantile_1d(cal_risk_scores.detach(), q_lvl, valid_mask).clamp(
            float(self.config.ocrc_tau_min), float(self.config.ocrc_tau_max)
        )
        self.cal_tau_frozen.copy_(tau_q.to(device=self.cal_tau_frozen.device, dtype=torch.float32))
        self.cal_tau_active.fill_(True)
        return self.cal_tau_frozen.clone()

    def _effective_tau(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        base_tau = torch.where(
            self.cal_tau_active.to(device=device),
            self.cal_tau_frozen.detach().to(device=device, dtype=dtype),
            torch.full((), float(self.config.ocrc_tau_init), device=device, dtype=dtype),
        )
        has_online = self.ocrc_step_traces.detach().to(device=device, dtype=dtype) > 0.5
        tau_eff = torch.where(
            has_online,
            self.ocrc_tau_traces.detach().to(device=device, dtype=dtype).clone(),
            base_tau,
        )
        return tau_eff.clamp(float(self.config.ocrc_tau_min), float(self.config.ocrc_tau_max))

    def forward(
        self,
        precision: Tensor,
        free_energy_per_asset: Tensor,
        p_noise: Tensor,
        loop_conflict: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute per-asset risk score & SCRC attenuation strictly in `[gross_floor, 1.0]`."""
        dt = _master_dtype(precision)
        dev = precision.device
        n_assets = int(precision.shape[0])

        with _no_autocast(dev):
            pi_c = _sanitize(precision.to(dtype=dt)).clamp(0.0, 1.0)
            f0 = (1.0 - pi_c).mean(dim=-1) if pi_c.ndim >= 2 else (1.0 - pi_c)
            f1 = torch.tanh(
                _sanitize(free_energy_per_asset.to(device=dev, dtype=dt)).clamp(0.0, 10.0)
            )
            f2 = _sanitize(p_noise.to(device=dev, dtype=dt)).clamp(0.0, 1.0)
            f3 = _sanitize(loop_conflict.to(device=dev, dtype=dt)).clamp(0.0, 1.0)

            risk_feats = torch.stack((f0, f1, f2, f3), dim=-1)  # [N, 4]
            risk_logits = F.linear(
                risk_feats,
                self.calib_head.weight.to(device=dev, dtype=dt),
                self.calib_head.bias.to(device=dev, dtype=dt),
            ).squeeze(-1)
            risk_score = torch.sigmoid(risk_logits.clamp(-12.0, 12.0))  # [N] in (0, 1)

            tau_eff = self._effective_tau(dev, dt)
            gf = max(self.gross_floor, HARD_GROSS_FLOOR_MIN)
            gate_prob = torch.sigmoid(
                ((tau_eff - risk_score) / max(self.ocrc_temp, 1e-3)).clamp(-12.0, 12.0)
            )
            attenuation = gf + (1.0 - gf) * gate_prob  # STRICTLY in [gross_floor, 1.0]!

            if valid_mask is None:
                wf = torch.ones((n_assets,), device=dev, dtype=dt)
            else:
                wf = (
                    _sanitize(valid_mask.to(device=dev, dtype=dt)).reshape(n_assets).clamp(0.0, 1.0)
                )
            n_eff = wf.sum().clamp(min=1.0)
            has_valid = wf.sum() > 0.5
            gross_exposure = torch.where(
                has_valid,
                (attenuation * wf).sum() / n_eff,
                torch.full((), gf, device=dev, dtype=dt),
            ).clamp(min=gf, max=1.0)

            # Smooth proper-scoring calibration keeping risk_score aligned with noise proxy
            target_risk_proxy = (0.5 * f0 + 0.3 * f2 + 0.2 * f1).detach().clamp(1e-4, 1.0 - 1e-4)
            scrc_calib_loss = ((risk_score - target_risk_proxy).square() * wf).sum() / n_eff

            return {
                "risk_score": risk_score,
                "attenuation": attenuation,
                "gross_exposure": gross_exposure,
                "tau_eff": tau_eff,
                "scrc_calib_loss": scrc_calib_loss,
            }

    @torch.no_grad()
    def step_matured(
        self,
        matured_preds: Tensor,
        matured_targets: Tensor,
        matured_attenuation: Tensor | None = None,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """CA-OCRC delayed-feedback threshold update strictly on matured `< t` realized outcomes."""
        dev = self.ocrc_tau_traces.device
        dt = self.ocrc_tau_traces.dtype
        n_assets = int(matured_targets.shape[0])
        if n_assets == 0 or int(matured_preds.shape[0]) != n_assets:
            return {
                "ocrc_tau": self._effective_tau(dev, dt),
                "ocrc_matured_risk": torch.zeros((), device=dev, dtype=dt),
            }

        with _no_autocast(dev):
            p_raw = matured_preds.detach().to(device=dev, dtype=dt)
            y_raw = matured_targets.detach().to(device=dev, dtype=dt)
            p_1d = p_raw[:, 0] if p_raw.ndim >= 2 else p_raw
            y_1d = y_raw[:, 0] if y_raw.ndim >= 2 else y_raw
            fin = torch.isfinite(p_1d) & torch.isfinite(y_1d)
            if valid_mask is not None:
                vm = valid_mask.detach().to(device=dev).reshape(n_assets)
                fin = fin & (vm if vm.dtype == torch.bool else (torch.isfinite(vm) & (vm > 0.5)))

            wf = fin.to(dtype=dt)
            if matured_attenuation is not None and int(matured_attenuation.shape[0]) == n_assets:
                att_w = _sanitize(matured_attenuation.detach().to(device=dev, dtype=dt)).clamp(
                    HARD_GROSS_FLOOR_MIN, 1.0
                )
                w_eff = wf * att_w
            else:
                w_eff = wf

            has_valid = w_eff.sum() > 0.5
            p_clean = _sanitize(p_1d, 0.0, clip=10.0)
            y_clean = _sanitize(y_1d, 0.0, clip=10.0)
            p_scale = torch.sqrt((p_clean * p_clean * wf).sum() / wf.sum().clamp_min(1.0) + 1e-6)
            y_scale = torch.sqrt((y_clean * y_clean * wf).sum() / wf.sum().clamp_min(1.0) + 1e-6)
            # Smooth directional-error risk in [0, 1] (0 = perfect alignment, 1 = wrong sign)
            signed_align = (p_clean / p_scale) * (y_clean / y_scale)
            asset_loss = torch.sigmoid((-signed_align).clamp(-10.0, 10.0))
            matured_risk = (asset_loss * w_eff).sum() / w_eff.sum().clamp_min(1.0)

            tau_cur = self._effective_tau(dev, dt)
            eta = float(self.config.ocrc_step_eta)
            alpha_tgt = float(self.config.ocrc_target_risk_alpha)
            tau_next = (tau_cur + eta * (alpha_tgt - matured_risk)).clamp(
                float(self.config.ocrc_tau_min), float(self.config.ocrc_tau_max)
            )
            self.ocrc_tau_traces.copy_(torch.where(has_valid, tau_next, tau_cur))
            self.ocrc_step_traces.copy_(
                torch.where(has_valid, self.ocrc_step_traces + 1.0, self.ocrc_step_traces)
            )
            return {
                "ocrc_tau": self.ocrc_tau_traces.clone(),
                "ocrc_matured_risk": matured_risk,
            }


# =============================================================================
# Stage 5b: §22.8 Forensic Diagnostic Fix (`LiquidityAmplitudeCalibratedHead`)
# =============================================================================


class LiquidityAmplitudeCalibratedHead(nn.Module):
    """§22.8 Forensic Diagnostic Fix: bounded amplitude soft-clipping + liquidity tail damping.

    Addresses two audited live-trading failure modes without touching base backbones:
      1. **Amplitude Inflation Suppression (`3.55x` blowup):** Cross-sectional strictly-monotone
         odd soft-clipping (`tanh` or smooth algebraic Huber) relative to cross-sectional scale
         plus optional absolute return ceiling `amplitude_abs_cap`, preserving 100% exact
         cross-sectional Spearman rank ordering (RankIC invariant!) while capping tail explosion.
      2. **Liquidity-Aware Tail Damping (`corr(|pred|, logADV)` guard):** When `adv_usd` is
         supplied, smoothly scales predictions by `clamp(sqrt(adv_usd / median_adv), floor, ceil)`
         computed via zero-sync `_zero_sync_quantile_1d` so illiquid micro-cap tails cannot
         explode Almgren-Chriss market impact! Exact safe no-op (`1.0x`) when `adv_usd is None`.
    """

    def __init__(
        self,
        *,
        amplitude_clip_sigma: float = 2.5,
        amplitude_abs_cap: float | None = 0.25,
        amplitude_mode: Literal["tanh", "huber"] = "tanh",
        liquidity_damp_floor: float = 0.35,
        liquidity_damp_ceil: float = 1.0,
        liquidity_damp_strength: float = 1.0,
        enabled: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if amplitude_mode not in ("tanh", "huber"):
            raise ValueError(f"amplitude_mode must be 'tanh' or 'huber', got {amplitude_mode!r}")
        if float(amplitude_clip_sigma) <= 0.0:
            raise ValueError(f"amplitude_clip_sigma must be > 0, got {amplitude_clip_sigma!r}")
        if amplitude_abs_cap is not None and float(amplitude_abs_cap) <= 0.0:
            raise ValueError(f"amplitude_abs_cap must be > 0, got {amplitude_abs_cap!r}")
        if not (0.0 < float(liquidity_damp_floor) <= float(liquidity_damp_ceil) <= 2.0):
            raise ValueError("Invalid liquidity_damp_floor / liquidity_damp_ceil bounds.")
        if not (0.0 <= float(liquidity_damp_strength) <= 1.0):
            raise ValueError("liquidity_damp_strength must be in [0, 1].")

        self.amplitude_clip_sigma = float(amplitude_clip_sigma)
        self.amplitude_abs_cap = float(amplitude_abs_cap) if amplitude_abs_cap is not None else None
        self.amplitude_mode = amplitude_mode
        self.liquidity_damp_floor = float(liquidity_damp_floor)
        self.liquidity_damp_ceil = float(liquidity_damp_ceil)
        self.liquidity_damp_strength = float(liquidity_damp_strength)
        self.enabled = bool(enabled)
        self.eps = float(eps)

    def _soft_clip(self, x: Tensor, cap: Tensor | float) -> Tensor:
        if self.amplitude_mode == "tanh":
            return cap * torch.tanh(x / cap)
        # Smooth algebraic C^infty Huber-like compression: c * u / sqrt(1 + u^2)
        u = x / cap
        return cap * (u * torch.rsqrt(1.0 + u * u))

    def forward(
        self,
        pred: Tensor,
        *,
        adv_usd: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Calibrate prediction amplitude and dampen illiquid tails (`0` host syncs)."""
        orig_dt = pred.dtype
        dev = pred.device
        dt = _master_dtype(pred)
        squeeze_out = pred.ndim == 1
        p2 = pred.unsqueeze(-1) if squeeze_out else pred
        n_assets = int(p2.shape[0])

        with _no_autocast(dev):
            p_clean = _sanitize(p2.to(dtype=dt))
            if (not self.enabled) or n_assets == 0:
                liq_ones = torch.ones((n_assets,), device=dev, dtype=dt)
                out_raw = p_clean.squeeze(-1) if squeeze_out else p_clean
                return out_raw.to(dtype=orig_dt), {
                    "liquidity_damp_factor": liq_ones.to(dtype=orig_dt),
                    "amplitude_compression_ratio": torch.ones((), device=dev, dtype=orig_dt),
                }

            if valid_mask is None:
                fin_row = torch.isfinite(p2).all(dim=-1)
            else:
                vm = valid_mask.to(device=dev).reshape(n_assets)
                fin_row = torch.isfinite(p2).all(dim=-1) & (
                    vm if vm.dtype == torch.bool else (torch.isfinite(vm) & (vm > 0.5))
                )
            wf = fin_row.to(dtype=dt).unsqueeze(-1)  # [N, 1]
            n_valid = wf.sum()
            has_xsec = n_valid >= 2.0
            n_safe = n_valid.clamp_min(1.0)

            # 1) Cross-sectional bounded soft-clipping (rank-preserving odd compression)
            p_mu = (p_clean * wf).sum(dim=0, keepdim=True) / n_safe  # [1, H]
            p_diff = (p_clean - p_mu) * wf
            # Overflow-proof RMS scale across finite assets
            d_max = p_diff.abs().amax(dim=0, keepdim=True).clamp(min=1.0)
            d_s = p_diff / d_max
            p_rms = d_max * torch.sqrt(
                (d_s * d_s * wf).sum(dim=0, keepdim=True) / n_safe
                + (self.eps / d_max) * (self.eps / d_max)
            )
            cs_cap = (self.amplitude_clip_sigma * p_rms).clamp_min(self.eps)
            p_cs = torch.where(has_xsec, p_mu + self._soft_clip(p_diff, cs_cap), p_clean)

            # 2) Optional global absolute soft-ceiling suppressing 3.55x uniform amplitude inflation
            if self.amplitude_abs_cap is not None:
                p_amp = self._soft_clip(p_cs, self.amplitude_abs_cap)
            else:
                p_amp = p_cs

            # 3) Smooth liquidity-aware tail damping sqrt(adv / median_adv) (safe no-op if None!)
            if adv_usd is not None and int(adv_usd.shape[0]) == n_assets:
                adv_1d = adv_usd.to(device=dev, dtype=dt).reshape(n_assets)
                adv_clean = _sanitize(adv_1d, 0.0).clamp_min(0.0)
                adv_ok = fin_row & torch.isfinite(adv_1d) & (adv_clean > 0.0)
                has_adv = adv_ok.to(dtype=dt).sum() >= 1.0
                med_adv = _zero_sync_quantile_1d(adv_clean, 0.50, adv_ok).clamp_min(1.0)
                floor_sq = max(float(self.liquidity_damp_floor) ** 2, 1e-12)
                rel_adv = (adv_clean / med_adv).clamp_min(floor_sq)
                raw_liq = torch.sqrt(rel_adv).clamp_max(self.liquidity_damp_ceil)
                s_liq = self.liquidity_damp_strength
                liq_cand = (1.0 - s_liq) + s_liq * raw_liq
                # Fail-closed floor on invalid individual adv; safe 1.0 no-op if ALL adv missing
                liq_per_asset = torch.where(
                    adv_ok,
                    liq_cand,
                    torch.full_like(liq_cand, self.liquidity_damp_floor),
                )
                liq_factor = torch.where(has_adv, liq_per_asset, torch.ones_like(liq_per_asset))
            else:
                liq_factor = torch.ones((n_assets,), device=dev, dtype=dt)

            p_out = p_amp * liq_factor.unsqueeze(-1)
            # Zero out non-finite rows cleanly
            p_out = torch.where(fin_row.unsqueeze(-1), p_out, torch.zeros_like(p_out))

            raw_rms = torch.sqrt(
                ((p_clean * wf) ** 2).sum() / (n_safe * float(p2.shape[-1])) + self.eps
            )
            out_rms = torch.sqrt(
                ((p_out * wf) ** 2).sum() / (n_safe * float(p2.shape[-1])) + self.eps
            )
            comp_ratio = (out_rms / raw_rms.clamp_min(self.eps)).clamp(0.0, 2.0)

            res = p_out.squeeze(-1) if squeeze_out else p_out
            return res.to(dtype=orig_dt), {
                "liquidity_damp_factor": liq_factor.to(dtype=orig_dt),
                "amplitude_compression_ratio": comp_ratio.to(dtype=orig_dt),
            }


# =============================================================================
# Full 5-Stage SSPG-RS Operator (`ApexSynthesisOperator`, 0 Dynamo Breaks)
# =============================================================================


class ClosedLoopNoiseCoupledDualHead(nn.Module):
    """TFM Innovation: Closed-Loop Orthogonal Noise-Coupled Dual Head (`beta-NLL` + ortho sub).

    Disentangles latent ``h [N, D]`` into orthogonal signal (``z_sig``) and noise (``z_noise``)
    subspaces, removes predicted noise orthogonally before final readout
    (``h_clean = h - gate * proj_perp(z_noise)``), jointly predicts point-price ``mu_point`` and
    cross-sectional ``rank_score``, trains ``(log_sigma_noise, p_noise)`` strictly causally via
    Seitzer et al. (ICLR 2022) ``beta-NLL`` (``beta=0.5``, preventing sigma-inflation cheating)
    + detached residual supervision ``|y - sg(mu)|`` + orthogonal subspace penalty
    ``mean(CosSim(z_sig, z_noise)^2)``, and emits precision-calibrated scaling strictly locked
    to ``[gross_floor, 1.0]`` (``HARD_GROSS_FLOOR_MIN = 0.65``).

    Hard invariants:
      - Strict IEEE FP32 (FP64-gradcheck safe, ``autocast=False``).
      - ``0`` host/``cuSOLVER`` syncs, ``0`` runtime ``torch.tensor(...)``, ``0`` Dynamo breaks.
      - Strictly causal: targets enter ONLY training loss, NEVER forward predictions.
    """

    def __init__(self, config: ApexSynthesisConfig) -> None:
        super().__init__()
        self.hidden_dim = int(config.hidden_dim)
        self.n_horizons = int(config.n_horizons)
        self.gross_floor = float(config.gross_floor)
        self.beta_nll = float(config.noise_head_beta_nll)
        self.w_beta_nll = float(config.w_noise_beta_nll)
        self.w_ortho = float(config.w_noise_ortho)
        self.w_micro = float(config.w_noise_micro_jump)
        self.log_sigma_min = float(config.noise_log_sigma_min)
        self.log_sigma_max = float(config.noise_log_sigma_max)
        self.preserve_phase_norm = bool(config.preserve_phase_norm)
        self.eps = float(config.eps)

        # Disjoint signal & noise subspace encoders
        self.sig_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.sig_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        self.noise_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.noise_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)

        # Closed-loop orthogonal noise subtraction back into latent space
        self.sub_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.sub_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        g0 = max(1e-3, min(0.95, float(config.noise_sub_gate_init)))
        self.raw_sub_gate = nn.Parameter(
            torch.full((1,), math.log(g0 / (1.0 - g0)), dtype=torch.float32)
        )

        # Signal + Point-Price Branch (`h_clean + z_sig -> mu_point, rank_score`)
        self.read_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.point_head = nn.Linear(self.hidden_dim, self.n_horizons, bias=True)
        self.rank_head = nn.Linear(self.hidden_dim, self.n_horizons, bias=True)

        # Explicit Noise Predictor Branch (`z_noise -> log_sigma_noise, p_noise`)
        self.log_sigma_head = nn.Linear(self.hidden_dim, self.n_horizons, bias=True)
        self.p_noise_head = nn.Linear(self.hidden_dim, 1, bias=True)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.orthogonal_(self.sig_proj.weight)
        nn.init.zeros_(self.sig_proj.bias)
        nn.init.orthogonal_(self.noise_proj.weight)
        nn.init.zeros_(self.noise_proj.bias)
        nn.init.xavier_uniform_(self.sub_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.point_head.weight, gain=0.15)
        nn.init.zeros_(self.point_head.bias)
        nn.init.xavier_uniform_(self.rank_head.weight, gain=0.15)
        nn.init.zeros_(self.rank_head.bias)
        nn.init.xavier_uniform_(self.log_sigma_head.weight, gain=0.15)
        nn.init.constant_(self.log_sigma_head.bias, -2.5)
        nn.init.xavier_uniform_(self.p_noise_head.weight, gain=0.15)
        nn.init.constant_(self.p_noise_head.bias, -1.0)

    def forward(
        self,
        h: Tensor,
        *,
        target_returns: Tensor | None = None,
        micro_noise_target: Tensor | None = None,
        valid_mask: Tensor | None = None,
        horizon_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        orig_dt = h.dtype
        dt = _master_dtype(h)
        dev = h.device
        n_assets = int(h.shape[0])

        with _no_autocast(dev):
            if n_assets == 0:
                z0 = torch.zeros((), device=dev, dtype=orig_dt)
                return {
                    "h_clean": torch.zeros((0, self.hidden_dim), device=dev, dtype=orig_dt),
                    "z_sig": torch.zeros((0, self.hidden_dim), device=dev, dtype=orig_dt),
                    "z_noise": torch.zeros((0, self.hidden_dim), device=dev, dtype=orig_dt),
                    "mu_point": torch.zeros((0, self.n_horizons), device=dev, dtype=orig_dt),
                    "rank_score": torch.zeros((0, self.n_horizons), device=dev, dtype=orig_dt),
                    "log_sigma_noise": torch.zeros((0, self.n_horizons), device=dev, dtype=orig_dt),
                    "sigma_noise": torch.ones((0, self.n_horizons), device=dev, dtype=orig_dt),
                    "p_noise": torch.zeros((0,), device=dev, dtype=orig_dt),
                    "noise_scale": torch.ones((0,), device=dev, dtype=orig_dt),
                    "cos_sim_sq": z0,
                    "ortho_loss": z0,
                    "beta_nll_loss": z0,
                    "residual_loss": z0,
                    "micro_noise_loss": z0,
                    "total_loss": z0,
                }

            hf = _sanitize(h.to(dtype=dt))
            if valid_mask is None:
                fin_row = torch.isfinite(h).all(dim=-1)
            else:
                vm = valid_mask.to(device=dev).reshape(n_assets)
                fin_row = torch.isfinite(h).all(dim=-1) & (
                    vm if vm.dtype == torch.bool else (torch.isfinite(vm) & (vm > 0.5))
                )
            wf = fin_row.to(dtype=dt).unsqueeze(-1)  # [N, 1]
            wf_denom = wf.sum().clamp_min(1.0)

            # 1. Dual subspace projections
            z_sig = F.silu(
                F.linear(
                    self.sig_norm(hf),
                    self.sig_proj.weight.to(device=dev, dtype=dt),
                    self.sig_proj.bias.to(device=dev, dtype=dt),
                )
            )
            z_noise = F.silu(
                F.linear(
                    self.noise_norm(hf),
                    self.noise_proj.weight.to(device=dev, dtype=dt),
                    self.noise_proj.bias.to(device=dev, dtype=dt),
                )
            )

            # 2. Orthogonal subspace penalty: mean(CosSim(z_sig, z_noise)^2)
            dot_sn = (z_sig * z_noise).sum(dim=-1, keepdim=True)
            sig_sq = z_sig.square().sum(dim=-1, keepdim=True).clamp_min(self.eps)
            noise_sq = z_noise.square().sum(dim=-1, keepdim=True).clamp_min(self.eps)
            cos_sq_per = (dot_sn * dot_sn) / (sig_sq * noise_sq)
            ortho_loss = (cos_sq_per * wf).sum() / wf_denom

            # 3. Closed-loop orthogonal noise subtraction: h_clean = h - gate * proj_perp(z_noise)
            z_noise_perp = z_noise - (dot_sn / sig_sq) * z_sig
            sub_delta = F.linear(
                self.sub_norm(z_noise_perp),
                self.sub_proj.weight.to(device=dev, dtype=dt),
            )
            g_sub = torch.sigmoid(self.raw_sub_gate.to(device=dev, dtype=dt))
            if self.preserve_phase_norm:
                h_clean = _phase_norm_preserving_residual(hf, -g_sub * sub_delta, eps=self.eps)
            else:
                h_clean = hf - g_sub * sub_delta

            # 4. Signal + Point-Price Branch (`h_clean -> mu_point, rank_score`)
            h_read = self.read_norm(h_clean + 0.5 * z_sig)
            mu_point = F.linear(
                h_read,
                self.point_head.weight.to(device=dev, dtype=dt),
                self.point_head.bias.to(device=dev, dtype=dt),
            )
            rank_raw = F.linear(
                h_read,
                self.rank_head.weight.to(device=dev, dtype=dt),
                self.rank_head.bias.to(device=dev, dtype=dt),
            )
            # Cross-sectionally center rank_score across valid assets at time t ONLY
            rk_mean = (rank_raw * wf).sum(dim=0, keepdim=True) / wf_denom
            rank_score = (rank_raw - rk_mean) * wf

            # 5. Explicit Noise Predictor Branch (`z_noise -> log_sigma_noise, p_noise`)
            log_sigma_raw = F.linear(
                z_noise,
                self.log_sigma_head.weight.to(device=dev, dtype=dt),
                self.log_sigma_head.bias.to(device=dev, dtype=dt),
            )
            # Smooth tanh bounding preserves non-zero gradients near boundaries (FP64 gradcheck!)
            mid_ls = 0.5 * (self.log_sigma_min + self.log_sigma_max)
            half_ls = 0.5 * (self.log_sigma_max - self.log_sigma_min)
            log_sigma_noise = mid_ls + half_ls * torch.tanh((log_sigma_raw - mid_ls) / half_ls)
            sigma_noise = torch.exp(log_sigma_noise)
            p_noise = torch.sigmoid(
                F.linear(
                    z_noise,
                    self.p_noise_head.weight.to(device=dev, dtype=dt),
                    self.p_noise_head.bias.to(device=dev, dtype=dt),
                )
            ).squeeze(-1)

            # 6. Precision-calibrated scaling locked to [gross_floor, 1.0] (never hides in cash!)
            ls_asset = log_sigma_noise.mean(dim=-1)
            ls_mean = (ls_asset * wf.squeeze(-1)).sum() / wf_denom
            sigma_rel_risk = torch.sigmoid((ls_asset - ls_mean).clamp(-8.0, 8.0))
            eff_noise_risk = (0.5 * p_noise + 0.5 * sigma_rel_risk).clamp(0.0, 1.0)
            gf = max(self.gross_floor, HARD_GROSS_FLOOR_MIN)
            noise_scale = (gf + (1.0 - gf) * (1.0 - eff_noise_risk)).clamp(gf, 1.0)
            noise_scale = torch.where(fin_row, noise_scale, torch.full_like(noise_scale, gf))

            # 7. Causal training losses: Seitzer et al. ICLR 2022 beta-NLL (beta=0.5)
            #    + detached residual supervision |y - sg(mu)| + optional micro-jump target.
            beta_nll_loss = torch.zeros((), device=dev, dtype=dt)
            residual_loss = torch.zeros((), device=dev, dtype=dt)
            micro_loss = torch.zeros((), device=dev, dtype=dt)

            if (
                self.training
                and isinstance(target_returns, Tensor)
                and int(target_returns.shape[0]) == n_assets
            ):
                y_in = target_returns.to(device=dev, dtype=dt)
                if y_in.ndim == 1:
                    y_in = y_in.unsqueeze(-1)
                h_eff = min(int(y_in.shape[-1]), self.n_horizons)
                y_sl = y_in[:, :h_eff]
                y_fin = torch.isfinite(y_sl) & fin_row.unsqueeze(-1)
                # M05 fix: respect cell-level or 1D horizon_mask (0 grad on masked horizons)
                if isinstance(horizon_mask, Tensor):
                    hm_t = horizon_mask.to(device=dev)
                    if hm_t.ndim == 1 and int(hm_t.shape[0]) >= h_eff:
                        hm_b = hm_t[:h_eff].unsqueeze(0) > 0.5
                        y_fin = y_fin & hm_b
                    elif (
                        hm_t.ndim == 2
                        and int(hm_t.shape[0]) == n_assets
                        and int(hm_t.shape[1]) >= h_eff
                    ):
                        hm_b = hm_t[:, :h_eff] > 0.5
                        y_fin = y_fin & hm_b
                wy = y_fin.to(dtype=dt)
                wy_den = wy.sum().clamp_min(1.0)
                y_clean = torch.where(y_fin, y_sl, torch.zeros_like(y_sl)).clamp(-5.0, 5.0)

                mu_sl = mu_point[:, :h_eff]
                ls_sl = log_sigma_noise[:, :h_eff]
                sig_sl = sigma_noise[:, :h_eff]
                var_sl = (sig_sl * sig_sl).clamp_min(1e-8)

                # beta-NLL (Seitzer 2022): sg(var^beta) * [0.5*log(var) + err^2/(2*var)]
                sq_err = (y_clean - mu_sl).square()
                nll_elem = 0.5 * (2.0 * ls_sl + sq_err / var_sl)
                beta_w = var_sl.detach().pow(self.beta_nll)
                beta_nll_loss = ((beta_w * nll_elem) * wy).sum() / wy_den

                # Direct detached-residual error supervision: sigma_noise tracks |y - sg(mu)|
                res_tgt = (y_clean - mu_sl.detach()).abs().clamp(1e-4, 5.0)
                res_elem = F.smooth_l1_loss(sig_sl, res_tgt, beta=0.05, reduction="none")
                residual_loss = (res_elem * wy).sum() / wy_den

            if (
                self.training
                and isinstance(micro_noise_target, Tensor)
                and int(micro_noise_target.shape[0]) == n_assets
            ):
                mt = micro_noise_target.to(device=dev, dtype=dt).reshape(n_assets)
                mt_fin = torch.isfinite(mt) & fin_row
                w_mt = mt_fin.to(dtype=dt)
                mt_clean = torch.where(mt_fin, mt, torch.zeros_like(mt)).clamp(0.0, 1.0)
                micro_loss = (
                    F.smooth_l1_loss(p_noise, mt_clean, beta=0.1, reduction="none") * w_mt
                ).sum() / w_mt.sum().clamp_min(1.0)

            total_loss = (
                self.w_ortho * ortho_loss
                + self.w_beta_nll * (beta_nll_loss + 0.5 * residual_loss)
                + self.w_micro * micro_loss
            )

            return {
                "h_clean": h_clean.to(dtype=orig_dt),
                "z_sig": z_sig.to(dtype=orig_dt),
                "z_noise": z_noise.to(dtype=orig_dt),
                "mu_point": mu_point.to(dtype=orig_dt),
                "rank_score": rank_score.to(dtype=orig_dt),
                "log_sigma_noise": log_sigma_noise.to(dtype=orig_dt),
                "sigma_noise": sigma_noise.to(dtype=orig_dt),
                "p_noise": p_noise.to(dtype=orig_dt),
                "noise_scale": noise_scale.to(dtype=orig_dt),
                "cos_sim_sq": ortho_loss.to(dtype=orig_dt),
                "ortho_loss": ortho_loss.to(dtype=orig_dt),
                "beta_nll_loss": beta_nll_loss.to(dtype=orig_dt),
                "residual_loss": residual_loss.to(dtype=orig_dt),
                "micro_noise_loss": micro_loss.to(dtype=orig_dt),
                "total_loss": total_loss.to(dtype=orig_dt),
            }


class ApexSynthesisOperator(nn.Module):
    """Standalone 5-stage `SSPG-RS` operator (strict FP32/FP64, 0 syncs, 0 Dynamo breaks)."""

    def __init__(self, config: ApexSynthesisConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.n_horizons = int(config.n_horizons)
        self.n_quantiles = int(config.n_quantiles)
        self.eps = float(config.eps)

        # Stage 1: W7A CausalOptimalSVShrinkage (reused, 0 duplication!)
        sv_cfg = OptimalSVShrinkageConfig(
            max_rank=min(int(config.sv_rank), self.hidden_dim),
            n_power_iters=int(config.sv_power_iters),
            n_ritz_iters=int(config.sv_ritz_iters),
            eps=self.eps,
        )
        self.spectral_denoiser = CausalOptimalSVShrinkage(self.hidden_dim, sv_cfg)

        # Stage 2: W8D CausalFisherMetricTransport (reused, disabled when use_gauge=False e.g. F2!)
        self.metric_transport: CausalFisherMetricTransport | None
        if bool(config.use_gauge):
            gauge_cfg = RiemannianGaugeConfig(
                hidden_dim=self.hidden_dim,
                metric_rank=min(int(config.gauge_rank), self.hidden_dim),
                n_horizons=self.n_horizons,
                n_quantiles=self.n_quantiles,
                market=config.market,
                cov_ema_decay=float(config.cov_ema_decay),
                cov_subspace_iters=int(config.cov_subspace_iters),
                denman_beavers_iters=int(config.denman_beavers_iters),
                gross_floor=float(config.gross_floor),
                eps=self.eps,
            )
            self.metric_transport = CausalFisherMetricTransport(gauge_cfg)
        else:
            self.metric_transport = None

        # Stage 3: muPC Precision-Weighted PC + LaCT-Chunked MIRAS-Yaad Fast-Weight Memory
        self.pc_yaad = MuPCPrecisionYaadMemory(config)

        # Stage 4: InterLoop v2+ (reused, 0 duplication!)
        interloop_cfg = IntermediateDepthComputeConfig(
            hidden_dim=self.hidden_dim,
            max_loops=int(config.max_loops),
            max_depth_taps=int(config.max_depth_taps),
            birkhoff_sinkhorn_iters=int(config.birkhoff_sinkhorn_iters),
            n_horizons=self.n_horizons,
            n_quantiles=self.n_quantiles,
            depth_scale_alpha=float(config.depth_scale_alpha),
            tbptt_grad_steps=config.tbptt_grad_steps,
            use_huginn_concat_adapter=bool(config.use_huginn_concat_adapter),
            use_nonneg_mhc_readout=bool(config.use_nonneg_mhc_readout),
            prior_kind=config.prior_kind,
            marginal_gain_weight=float(config.marginal_gain_weight),
            marginal_gain_gamma=float(config.marginal_gain_gamma),
            marginal_gain_slope=float(config.marginal_gain_slope),
            q_exit_threshold=config.q_exit_threshold,
            preserve_phase_norm=bool(config.preserve_phase_norm),
            residual_gate_init=float(config.residual_gate_init),
            residual_scale_init=config.residual_scale_init,
            w_lcka=float(config.w_lcka),
            w_ponder=float(config.w_ponder),
            w_ortho=float(config.w_ortho),
            w_deep_sup=float(config.w_deep_sup),
            eps=self.eps,
        )
        agg_gate_init = (
            float(config.residual_scale_init)
            if config.residual_scale_init is not None
            else max(float(config.residual_gate_init), 0.05)
        )
        self.depth_aggregator = IntermediateDepthAggregator(
            self.hidden_dim,
            sinkhorn_iters=int(config.birkhoff_sinkhorn_iters),
            residual_gate_init=agg_gate_init,
            use_nonneg_mhc_readout=bool(config.use_nonneg_mhc_readout),
            eps=self.eps,
        )
        self.loop_cell = IntermediateLatentLoopCell(interloop_cfg)
        self.deep_supervision = IntermediateDeepSupervisionLoss(
            self.hidden_dim,
            n_horizons=self.n_horizons,
            n_quantiles=self.n_quantiles,
            eps=self.eps,
        )

        # Stage 5a: SCRC + CA-OCRC Delayed-Feedback Conformal Gate
        self.scrc_gate = SCRCDelayedConformalGate(config)

        # Stage 5b: §22.8 Liquidity & Amplitude Calibration Head
        self.liq_amp_head = LiquidityAmplitudeCalibratedHead(
            amplitude_clip_sigma=float(config.amplitude_clip_sigma),
            amplitude_abs_cap=config.amplitude_abs_cap,
            amplitude_mode=config.amplitude_mode,
            liquidity_damp_floor=float(config.liquidity_damp_floor),
            liquidity_damp_ceil=float(config.liquidity_damp_ceil),
            liquidity_damp_strength=float(config.liquidity_damp_strength),
            enabled=bool(config.enable_liquidity_amplitude_calibration),
            eps=self.eps,
        )

        # Stage 5c: Opt-in ClosedLoopNoiseCoupledDualHead (TFM innovation, None when False)
        self.closed_loop_noise_head: ClosedLoopNoiseCoupledDualHead | None = (
            ClosedLoopNoiseCoupledDualHead(config)
            if bool(config.enable_closed_loop_noise_head)
            else None
        )

        # Near-zero residual bridge back onto base champion manifold
        self.out_latent_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.out_latent_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.alpha_delta_head = nn.Linear(self.hidden_dim, self.n_horizons, bias=True)
        self.quantile_delta_head = nn.Linear(
            self.hidden_dim, self.n_horizons * self.n_quantiles, bias=True
        )
        self._init_readout_weights()

    def _init_readout_weights(self) -> None:
        nn.init.xavier_uniform_(self.out_latent_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.alpha_delta_head.weight, gain=0.15)
        nn.init.zeros_(self.alpha_delta_head.bias)
        nn.init.xavier_uniform_(self.quantile_delta_head.weight, gain=0.10)
        nn.init.zeros_(self.quantile_delta_head.bias)

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset all causal `< t` traces across Stages 2, 3, and 5."""
        if self.metric_transport is not None:
            self.metric_transport.reset_memory()
        self.pc_yaad.reset_memory()
        self.scrc_gate.reset_memory()

    @torch.no_grad()
    def step_matured(
        self,
        matured_k: Tensor,
        matured_h_tilde: Tensor,
        matured_pi: Tensor,
        matured_targets: Tensor,
        *,
        matured_preds: Tensor | None = None,
        matured_attenuation: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Run strictly causal `< t` Stage-3 Yaad fast-weight & Stage-5 CA-OCRC updates."""
        yaad_diag = self.pc_yaad.step_matured(
            matured_k,
            matured_h_tilde,
            matured_pi,
            matured_targets,
            valid_mask=valid_mask,
        )
        if matured_preds is not None:
            ocrc_diag = self.scrc_gate.step_matured(
                matured_preds,
                matured_targets,
                matured_attenuation=matured_attenuation,
                valid_mask=valid_mask,
            )
        else:
            dev = self.scrc_gate.ocrc_tau_traces.device
            dt = self.scrc_gate.ocrc_tau_traces.dtype
            ocrc_diag = {
                "ocrc_tau": self.scrc_gate._effective_tau(dev, dt),
                "ocrc_matured_risk": torch.zeros((), device=dev, dtype=dt),
            }
        return {**yaad_diag, **ocrc_diag}

    def forward(
        self,
        h_final: Tensor,
        *,
        captured_states: Sequence[Tensor] | Tensor | None = None,
        valid_mask: Tensor | None = None,
        mod_miss: Tensor | None = None,
        base_alpha: Tensor | None = None,
        target_returns: Tensor | None = None,
        micro_noise_target: Tensor | None = None,
        adv_usd: Tensor | None = None,
        horizon_mask: Tensor | None = None,
        update_traces: bool = True,
    ) -> dict[str, Any]:
        """Execute full 5-stage `SSPG-RS` forward pass in strict FP32/FP64 (0 syncs)."""
        orig_dt = h_final.dtype
        dt = _master_dtype(h_final)
        dev = h_final.device
        n_assets = int(h_final.shape[0])

        with _no_autocast(dev):
            hf = _sanitize(h_final.to(dtype=dt))
            if valid_mask is None:
                fin_row = torch.isfinite(h_final).all(dim=-1)
            else:
                vm = valid_mask.to(device=dev).reshape(n_assets)
                fin_row = torch.isfinite(h_final).all(dim=-1) & (
                    vm if vm.dtype == torch.bool else (torch.isfinite(vm) & (vm > 0.5))
                )
            wf = fin_row.to(dtype=dt).unsqueeze(-1)  # [N, 1]

            # Stage 1: W7A CausalOptimalSVShrinkage (O(N*D*r), 0 cuSOLVER syncs)
            h_clean_raw, sv_diag = self.spectral_denoiser(hf, valid_mask=fin_row)
            h_clean = _sanitize(h_clean_raw.to(dtype=dt))
            if self.config.preserve_phase_norm and not self.config.use_gauge:
                h_clean = _phase_norm_preserving_residual(hf, h_clean - hf, eps=self.eps)

            # Per-asset bulk noise energy e_bulk [N, 1] (overflow-proof!)
            diff_sv = hf - h_clean
            sv_sc = torch.maximum(hf.abs(), diff_sv.abs()).amax(dim=-1, keepdim=True).clamp(min=1.0)
            e_diff_rms = torch.sqrt(
                (diff_sv / sv_sc).square().mean(dim=-1, keepdim=True)
                + (self.eps / sv_sc) * (self.eps / sv_sc)
            )
            e_base_rms = torch.sqrt(
                (hf / sv_sc).square().mean(dim=-1, keepdim=True)
                + (self.eps / sv_sc) * (self.eps / sv_sc)
            )
            e_bulk = (e_diff_rms / e_base_rms.clamp_min(1e-4)).clamp(0.0, 4.0)  # [N, 1]

            # Stage 2: W8D CausalFisherMetricTransport (bypassed when use_gauge=False, e.g. F2!)
            if self.metric_transport is not None:
                h_tilde_raw, metric_diag = self.metric_transport(
                    h_clean, valid_mask=fin_row, update_traces=update_traces
                )
                h_tilde = _sanitize(h_tilde_raw.to(dtype=dt))
                metric_cond = metric_diag["metric_condition_proxy"]
            else:
                h_tilde = h_clean
                metric_cond = torch.ones((), device=dev, dtype=dt)

            # Stage 3: muPC Precision-Weighted PC + MIRAS-Yaad Fast-Weight Recall
            pc_out = self.pc_yaad(
                h_tilde,
                e_bulk=e_bulk,
                mod_miss=mod_miss,
                valid_mask=fin_row,
            )
            h_pc: Tensor = pc_out["h_pc"]
            pi: Tensor = pc_out["precision"]

            # Stage 4: InterLoop v2+ aggregating [captured_taps..., h_clean, h_tilde, h_pc]
            if isinstance(captured_states, Tensor):
                depth_stack = torch.cat(
                    (
                        _sanitize(captured_states.to(device=dev, dtype=dt)),
                        torch.stack((h_clean, h_tilde, h_pc), dim=0),
                    ),
                    dim=0,
                )
            elif captured_states is not None and len(captured_states) > 0:
                taps = [_sanitize(s.to(device=dev, dtype=dt)) for s in captured_states]
                depth_stack = torch.stack((*taps, h_clean, h_tilde, h_pc), dim=0)
            else:
                depth_stack = torch.stack((hf, h_clean, h_tilde, h_pc), dim=0)

            h_agg, depth_weights, birkhoff_mat = self.depth_aggregator.forward_with_birkhoff(
                depth_stack, h_final=h_pc
            )
            if self.config.preserve_phase_norm:
                h_agg = _phase_norm_preserving_residual(h_pc, h_agg - h_pc, eps=self.eps)

            ext_noise = e_bulk
            if mod_miss is not None:
                mm_c = _sanitize(mod_miss.to(device=dev, dtype=dt)).clamp(0.0, 5.0)
                mm_2d = mm_c.unsqueeze(-1) if mm_c.ndim == 1 else mm_c
                ext_noise = ext_noise + mm_2d

            loop_out = self.loop_cell(
                h_agg,
                h_anchor=h_pc,
                valid_mask=wf,
                noise_energy=ext_noise,
            )
            z_loop: Tensor = loop_out["z_out"]
            step_latents: list[Tensor] = loop_out["step_latents"]

            # Stage 5a: SCRC + CA-OCRC Delayed-Feedback Conformal Gate (gross_floor >= 0.65)
            p_noise = (0.5 * torch.tanh(e_bulk.squeeze(-1)) + 0.5 * pc_out["haar_jitter"]).clamp(
                0.0, 1.0
            )
            denom_k = float(max(int(self.config.max_loops) - 1, 1))
            if int(self.config.max_loops) >= 2:
                loop_conflict = ((loop_out["expected_depth"] - 1.0) / denom_k).clamp(0.0, 1.0)
            else:
                loop_conflict = (1.0 - loop_out["halt_lambdas"].squeeze(-1)).clamp(0.0, 1.0)

            scrc_out = self.scrc_gate(
                pi,
                pc_out["free_energy_per_asset"],
                p_noise,
                loop_conflict,
                valid_mask=fin_row,
            )
            attenuation: Tensor = scrc_out["attenuation"]  # [N], strictly in [gross_floor, 1.0]

            # Optional Stage 5c: ClosedLoopNoiseCoupledDualHead (orthogonal subtraction + beta-NLL)
            cl_out: dict[str, Tensor] | None = None
            z_for_readout = z_loop
            if self.closed_loop_noise_head is not None:
                cl_out = self.closed_loop_noise_head(
                    z_loop,
                    target_returns=target_returns,
                    micro_noise_target=micro_noise_target,
                    valid_mask=fin_row,
                    horizon_mask=horizon_mask,
                )
                z_for_readout = cl_out["h_clean"]
                gf = max(float(self.config.gross_floor), HARD_GROSS_FLOOR_MIN)
                span = max(1.0 - gf, 1e-6)
                scrc_u = ((attenuation - gf) / span).clamp(0.0, 1.0)
                noise_u = ((cl_out["noise_scale"] - gf) / span).clamp(0.0, 1.0)
                attenuation = (gf + span * scrc_u * noise_u).clamp(gf, 1.0)

            # Readout delta proposals
            z_norm = self.out_latent_norm(z_for_readout)
            h_delta = F.linear(z_norm, self.out_latent_proj.weight.to(dtype=dt))
            delta_alpha = F.linear(
                z_norm,
                self.alpha_delta_head.weight.to(dtype=dt),
                self.alpha_delta_head.bias.to(dtype=dt),
            )
            if cl_out is not None:
                delta_alpha = delta_alpha + 0.5 * (cl_out["mu_point"] + 0.25 * cl_out["rank_score"])
            delta_q = F.linear(
                z_norm,
                self.quantile_delta_head.weight.to(dtype=dt),
                self.quantile_delta_head.bias.to(dtype=dt),
            ).view(n_assets, self.n_horizons, self.n_quantiles)

            # Aux losses (strictly causal: target_returns NEVER affects predictions!)
            aux_unsup = (
                float(self.config.w_free_energy) * pc_out["free_energy_loss"]
                + float(self.config.w_lcka) * loop_out["lcka_loss"]
                + float(self.config.w_ponder) * loop_out["ponder_kl"]
                + float(self.config.w_ortho) * loop_out["ortho_loss"]
                + float(self.config.w_scrc_calib) * scrc_out["scrc_calib_loss"]
            )
            use_targets = (
                self.training
                and isinstance(target_returns, Tensor)
                and int(target_returns.shape[0]) == n_assets
            )
            marginal_gain_loss = torch.zeros((), device=dev, dtype=dt)
            if use_targets and target_returns is not None:
                ds_out = self.deep_supervision(step_latents, target_returns, valid_mask=wf)
                ds_loss = ds_out["loss"]
                interloop_aux = (
                    float(self.config.w_lcka) * loop_out["lcka_loss"]
                    + float(self.config.w_ponder) * loop_out["ponder_kl"]
                    + float(self.config.w_ortho) * loop_out["ortho_loss"]
                    + float(self.config.w_deep_sup) * ds_loss
                )
                apex_aux_loss = aux_unsup + float(self.config.w_deep_sup) * ds_loss
                if (
                    float(self.config.marginal_gain_weight) > 0.0
                    and int(self.config.max_loops) >= 2
                ):
                    l_stop = ds_out["per_asset_step_losses"].detach()
                    gain = F.relu(l_stop[:, :-1] - l_stop[:, 1:])
                    cont_tgt = torch.sigmoid(
                        (
                            float(self.config.marginal_gain_slope)
                            * (gain - float(self.config.marginal_gain_gamma))
                        ).clamp(-15.0, 15.0)
                    )
                    cont_prob = (1.0 - loop_out["halt_lambdas"]).clamp(1e-5, 1.0 - 1e-5)
                    bce_mg = F.binary_cross_entropy(cont_prob, cont_tgt, reduction="none")
                    marginal_gain_loss = (
                        bce_mg.mean(dim=-1, keepdim=True) * wf
                    ).sum() / wf.sum().clamp(min=1.0)
                    interloop_aux = (
                        interloop_aux + float(self.config.marginal_gain_weight) * marginal_gain_loss
                    )
                    apex_aux_loss = (
                        apex_aux_loss + float(self.config.marginal_gain_weight) * marginal_gain_loss
                    )
            else:
                pseudo_tgt = (
                    _sanitize(base_alpha.detach().to(device=dev, dtype=dt))
                    if base_alpha is not None
                    else torch.zeros((n_assets, self.n_horizons), device=dev, dtype=dt)
                )
                ds_out = self.deep_supervision(step_latents, pseudo_tgt, valid_mask=wf)
                ds_loss = ds_out["loss"]
                interloop_aux = (
                    float(self.config.w_lcka) * loop_out["lcka_loss"]
                    + float(self.config.w_ponder) * loop_out["ponder_kl"]
                    + float(self.config.w_ortho) * loop_out["ortho_loss"]
                    + (0.05 * float(self.config.w_deep_sup)) * ds_loss
                )
                apex_aux_loss = aux_unsup + (0.05 * float(self.config.w_deep_sup)) * ds_loss

            if cl_out is not None:
                apex_aux_loss = apex_aux_loss + cl_out["total_loss"]

            gross_exposure_eff = (attenuation * wf.squeeze(-1)).sum() / wf.sum().clamp(min=1.0)
            if n_assets == 0:
                gross_exposure_eff = scrc_out["gross_exposure"]

            # Optional direct prediction calibration when called standalone
            cal_alpha: Tensor | None = None
            liq_diag: dict[str, Tensor] | None = None
            if base_alpha is not None:
                a_ref = _sanitize(base_alpha.to(device=dev, dtype=dt))
                h_a = int(a_ref.shape[-1])
                cand_a = (a_ref + delta_alpha[:, :h_a]) * attenuation.unsqueeze(-1)
                cal_alpha, liq_diag = self.liq_amp_head(cand_a, adv_usd=adv_usd, valid_mask=fin_row)

            mean_prec = (pi.mean(dim=-1) * wf.squeeze(-1)).sum() / wf.sum().clamp(min=1.0)

            out_dict: dict[str, Any] = {
                "h_clean": h_clean.to(dtype=orig_dt),
                "h_tilde": h_tilde.to(dtype=orig_dt),
                "h_pc": h_pc.to(dtype=orig_dt),
                "h_delta": h_delta.to(dtype=orig_dt),
                "delta_alpha": delta_alpha.to(dtype=orig_dt),
                "delta_quantiles": delta_q.to(dtype=orig_dt),
                "yaad_k": pc_out["yaad_k"].to(dtype=orig_dt),
                "precision": pi.to(dtype=orig_dt),
                "mean_precision": mean_prec.to(dtype=orig_dt),
                "free_energy_loss": pc_out["free_energy_loss"].to(dtype=orig_dt),
                "yaad_w_norm": pc_out["yaad_w_norm"].to(dtype=orig_dt),
                "spectral_snr": sv_diag["spectral_snr"].to(dtype=orig_dt),
                "bulk_atten_frac": sv_diag["bulk_energy_attenuated_frac"].to(dtype=orig_dt),
                "metric_condition_proxy": metric_cond.to(dtype=orig_dt),
                "depth_weights": depth_weights.to(dtype=orig_dt),
                "birkhoff_matrix": birkhoff_mat.to(dtype=orig_dt),
                "mean_depth": loop_out["mean_depth"].to(dtype=orig_dt),
                "expected_depth": loop_out["expected_depth"].to(dtype=orig_dt),
                "lcka": loop_out["lcka"].to(dtype=orig_dt),
                "halt_probs": loop_out["halt_probs"].to(dtype=orig_dt),
                "attenuation": attenuation.to(dtype=orig_dt),
                "risk_score": scrc_out["risk_score"].to(dtype=orig_dt),
                "gross_exposure": gross_exposure_eff.to(dtype=orig_dt),
                "ocrc_tau": scrc_out["tau_eff"].to(dtype=orig_dt),
                "marginal_gain_loss": marginal_gain_loss.to(dtype=orig_dt),
                "deep_sup_loss": ds_loss.to(dtype=orig_dt),
                "interloop_aux_loss": interloop_aux.to(dtype=orig_dt),
                "apex_aux_loss": apex_aux_loss.to(dtype=orig_dt),
            }
            if cl_out is not None:
                out_dict["noise_mu_point"] = cl_out["mu_point"].to(dtype=orig_dt)
                out_dict["noise_rank_score"] = cl_out["rank_score"].to(dtype=orig_dt)
                out_dict["noise_log_sigma"] = cl_out["log_sigma_noise"].to(dtype=orig_dt)
                out_dict["noise_sigma"] = cl_out["sigma_noise"].to(dtype=orig_dt)
                out_dict["noise_p_noise"] = cl_out["p_noise"].to(dtype=orig_dt)
                out_dict["noise_scale"] = cl_out["noise_scale"].to(dtype=orig_dt)
                out_dict["noise_ortho_loss"] = cl_out["ortho_loss"].to(dtype=orig_dt)
                out_dict["noise_beta_nll_loss"] = cl_out["beta_nll_loss"].to(dtype=orig_dt)
                out_dict["noise_head_loss"] = cl_out["total_loss"].to(dtype=orig_dt)
            if cal_alpha is not None and liq_diag is not None:
                out_dict["calibrated_alpha"] = cal_alpha.to(dtype=orig_dt)
                out_dict["liquidity_damp_factor"] = liq_diag["liquidity_damp_factor"].to(
                    dtype=orig_dt
                )
                out_dict["amplitude_compression_ratio"] = liq_diag[
                    "amplitude_compression_ratio"
                ].to(dtype=orig_dt)
            return out_dict

    def forward_sequence(
        self,
        latents: Sequence[Tensor],
        *,
        base_alphas: Sequence[Tensor | None] | None = None,
        valid_masks: Sequence[Tensor | None] | None = None,
        adv_usds: Sequence[Tensor | None] | None = None,
        matured_targets: Sequence[Tensor | None] | None = None,
        reset_first: bool = True,
    ) -> list[dict[str, Any]]:
        """Strictly causal batch rollout matching online session-by-session to `0.00e+00`."""
        if reset_first:
            self.reset_memory()
        outputs: list[dict[str, Any]] = []
        for idx, h_t in enumerate(latents):
            ba = base_alphas[idx] if base_alphas is not None else None
            vm = valid_masks[idx] if valid_masks is not None else None
            adv = adv_usds[idx] if adv_usds is not None else None
            out_t = self.forward(
                h_t,
                valid_mask=vm,
                base_alpha=ba,
                adv_usd=adv,
                update_traces=True,
            )
            outputs.append(out_t)
            if matured_targets is not None and matured_targets[idx] is not None:
                pred_m = out_t.get("calibrated_alpha", out_t["delta_alpha"])
                self.step_matured(
                    out_t["yaad_k"].detach(),
                    out_t["h_tilde"].detach(),
                    out_t["precision"].detach(),
                    matured_targets[idx],  # type: ignore[arg-type]
                    matured_preds=pred_m.detach(),
                    matured_attenuation=out_t["attenuation"].detach(),
                    valid_mask=vm,
                )
        return outputs


# =============================================================================
# Universal Drop-In Wrapper Across ALL 6 Families (`F1..F5` + `3MEM_M8`)
# =============================================================================


class ApexSynthesisFamilyWrapper(nn.Module):
    """Non-invasive Wave-11 `SSPG-RS` drop-in wrapper for `F1..F5` & `3MEM_M8`.

    - `enabled=False`: delegates directly to `base_model` -> exact `0.00e+00` bit-identical.
    - `enabled=True`: runs all 5 `SSPG-RS` stages (`W7A -> W8D -> muPC+Yaad -> InterLoop v2+
      -> SCRC/CA-OCRC + §22.8 LiquidityAmplitudeCalibratedHead`) with full lifecycle delegation
      (`reset_memory`, `step_matured`, `detach_state`, `reset_grpo_loto_prior`, `base_config`).
    """

    def __init__(
        self,
        base_model: nn.Module,
        family_name: str,
        config: ApexSynthesisConfig,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.family_name = resolve_apex_synthesis_family_name(family_name)
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.n_horizons = int(config.n_horizons)
        self.n_quantiles = int(config.n_quantiles)
        self.enabled = bool(config.enabled)

        self.apex_op = ApexSynthesisOperator(config)

        if config.residual_scale_init is not None:
            self._out_gate_cap: float = min(
                max(float(config.residual_scale_init) * 2.0, 0.05), 0.99
            )
            init_eff = min(abs(float(config.residual_gate_init)), float(config.residual_scale_init))
            if config.residual_gate_init < 0.0:
                init_eff = -init_eff
            self.raw_out_gate = nn.Parameter(
                torch.full((1,), _inv_tanh(init_eff / self._out_gate_cap), dtype=torch.float32)
            )
        else:
            self._out_gate_cap = 1.0
            self.raw_out_gate = nn.Parameter(
                torch.full((1,), _inv_tanh(config.residual_gate_init), dtype=torch.float32)
            )

        taps = _select_tap_modules(self.base_model, config.max_depth_taps)
        self._tap_names: tuple[str, ...] = tuple(name for name, _ in taps)
        self._slot_outputs: list[Tensor | None] = [None] * len(taps)
        self._capture_active: bool = False
        self._hook_handles: list[Any] = []
        for slot_idx, (_, mod) in enumerate(taps):
            handle = mod.register_forward_hook(self._make_capture_hook(slot_idx))
            self._hook_handles.append(handle)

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
        return self._tap_names

    @property
    def base_config(self) -> Any:
        return getattr(self.base_model, "config", None)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def reset_memory(self) -> None:
        """Reset all Wave-11 causal traces AND delegate memory reset to `self.base_model`."""
        self.apex_op.reset_memory()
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
        """Delegate matured `< t` updates to `base_model` AND update Stage-3 Yaad & Stage-5 OCRC."""
        state_in = kwargs.get("state") if "state" in kwargs else (args[0] if args else None)
        matured_targets = kwargs.get("matured_targets")
        matured_preds = kwargs.get("matured_preds")
        matured_valid = kwargs.get("valid_mask")

        # 3MEM_M8 precision coupling: modulate matured quality weights by spectral precision pi!
        delegate_kwargs = dict(kwargs)
        if (
            self.enabled
            and self.config.yaad_mode == "coupled_m1_fast"
            and isinstance(state_in, Mapping)
            and isinstance(state_in.get("apex_last_pi"), Tensor)
            and isinstance(delegate_kwargs.get("matured_batch"), Mapping)
        ):
            mb = dict(delegate_kwargs["matured_batch"])
            pi_last: Tensor = state_in["apex_last_pi"]
            pi_scalar = pi_last.detach().mean(dim=-1).clamp(0.25, 1.0)
            orig_lw = mb.get("liquidity_weights")
            if isinstance(orig_lw, Tensor) and int(orig_lw.shape[0]) == int(pi_scalar.shape[0]):
                mb["liquidity_weights"] = orig_lw * pi_scalar.to(
                    device=orig_lw.device, dtype=orig_lw.dtype
                )
            else:
                mb["liquidity_weights"] = pi_scalar
            delegate_kwargs["matured_batch"] = mb

        st_out = self._delegate_base_step_matured(*args, **delegate_kwargs)

        if self.enabled and isinstance(matured_targets, Tensor) and isinstance(state_in, Mapping):
            last_k = state_in.get("apex_last_k")
            last_ht = state_in.get("apex_last_h_tilde")
            last_pi = state_in.get("apex_last_pi")
            last_valid = state_in.get("apex_last_valid")
            last_att = state_in.get("apex_last_attenuation")
            last_pred = state_in.get("apex_last_pred")
            if (
                isinstance(last_k, Tensor)
                and isinstance(last_ht, Tensor)
                and isinstance(last_pi, Tensor)
                and int(last_k.shape[0]) == int(matured_targets.shape[0])
            ):
                eff_pred = (
                    matured_preds
                    if isinstance(matured_preds, Tensor)
                    else (last_pred if isinstance(last_pred, Tensor) else None)
                )
                eff_valid = (
                    matured_valid
                    if isinstance(matured_valid, Tensor)
                    else (last_valid if isinstance(last_valid, Tensor) else None)
                )
                m_diag = self.apex_op.step_matured(
                    last_k,
                    last_ht,
                    last_pi,
                    matured_targets,
                    matured_preds=eff_pred,
                    matured_attenuation=last_att if isinstance(last_att, Tensor) else None,
                    valid_mask=eff_valid,
                )
                if isinstance(st_out, dict):
                    st_out = dict(st_out)
                    st_out["apex_last_yaad_w_norm"] = m_diag["yaad_w_norm"]
                    st_out["apex_last_ocrc_tau"] = m_diag["ocrc_tau"]
        return st_out

    def detach_state(self, state: Any) -> Any:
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
        reset_fn = getattr(self.base_model, "reset_grpo_loto_prior", None)
        if callable(reset_fn):
            reset_fn()

    def _reset_slots(self) -> None:
        for idx in range(len(self._slot_outputs)):
            self._slot_outputs[idx] = None

    def _gather_captured_states(self, h_final: Tensor) -> list[Tensor]:
        n_assets = int(h_final.shape[0])
        dim = int(h_final.shape[1])
        captured: list[Tensor] = []
        for t in self._slot_outputs:
            if (
                t is not None
                and t.ndim == 2
                and int(t.shape[0]) == n_assets
                and int(t.shape[1]) == dim
            ):
                captured.append(t)
        return captured

    def forward(
        self,
        batch: Mapping[str, Tensor],
        state: dict[str, object] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Forward pass preserving exact base output dict schema + Wave-11 SSPG-RS outputs."""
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
                    f"base_model ({type(self.base_model).__name__}) did not return 'final_hidden' "
                    f"and no intermediate taps matched hidden_dim={self.hidden_dim}."
                )
            h_final_raw = valid_slots[-1]

        captured_taps = self._gather_captured_states(h_final_raw)
        self._reset_slots()

        dt = _master_dtype(h_final_raw)
        dev = h_final_raw.device
        n_assets = int(h_final_raw.shape[0])

        with _no_autocast(dev):
            h_final = _sanitize(h_final_raw.to(dtype=dt))
            valid_row = torch.isfinite(h_final_raw).all(dim=-1)

            mod_miss: Tensor | None = None
            if isinstance(batch, Mapping) and isinstance(batch.get("modality_mask"), Tensor):
                mm = _sanitize(batch["modality_mask"].to(device=dev, dtype=dt)).clamp(0.0, 1.0)
                if mm.ndim == 2 and int(mm.shape[0]) == n_assets:
                    mod_miss = 1.0 - mm.mean(dim=-1, keepdim=True)

            base_alpha_ref: Tensor | None = None
            if isinstance(out.get("alpha"), Tensor):
                base_alpha_ref = _sanitize(out["alpha"].to(dtype=dt))
            elif isinstance(out.get("pred_return"), Tensor):
                base_alpha_ref = _sanitize(out["pred_return"].to(dtype=dt))

            target_returns = batch.get("target_returns") if isinstance(batch, Mapping) else None
            micro_noise_tgt = (
                batch.get("micro_noise_target") if isinstance(batch, Mapping) else None
            )
            adv_usd = batch.get("adv_usd") if isinstance(batch, Mapping) else None
            h_mask_b = batch.get("horizon_mask") if isinstance(batch, Mapping) else None

            op_out = self.apex_op(
                h_final,
                captured_states=captured_taps,
                valid_mask=valid_row,
                mod_miss=mod_miss,
                base_alpha=base_alpha_ref,
                target_returns=target_returns if isinstance(target_returns, Tensor) else None,
                micro_noise_target=micro_noise_tgt if isinstance(micro_noise_tgt, Tensor) else None,
                adv_usd=adv_usd if isinstance(adv_usd, Tensor) else None,
                horizon_mask=h_mask_b if isinstance(h_mask_b, Tensor) else None,
                update_traces=True,
            )

            g_out = self._out_gate_cap * torch.tanh(self.raw_out_gate.to(device=dev, dtype=dt))
            h_delta: Tensor = op_out["h_delta"]
            if self.config.preserve_phase_norm:
                h_refined = _phase_norm_preserving_residual(
                    h_final, g_out * h_delta, eps=self.config.eps
                )
            else:
                h_refined = h_final + g_out * h_delta
            out["final_hidden"] = h_refined

            delta_alpha: Tensor = op_out["delta_alpha"]
            delta_q: Tensor = op_out["delta_quantiles"]
            attenuation: Tensor = op_out["attenuation"]  # [N], strictly in [gross_floor, 1.0]
            att_2d = attenuation.unsqueeze(-1)

            liq_diag_last: dict[str, Tensor] | None = None
            pred_for_matured: Tensor | None = None

            if isinstance(out.get("alpha"), Tensor):
                a_base = _sanitize(out["alpha"].to(dtype=dt))
                h_a = int(a_base.shape[-1])
                a_raw = (a_base + g_out * delta_alpha[:, :h_a]) * att_2d
                a_cal, liq_diag_last = self.apex_op.liq_amp_head(
                    a_raw,
                    adv_usd=adv_usd if isinstance(adv_usd, Tensor) else None,
                    valid_mask=valid_row,
                )
                out["alpha"] = a_cal
                pred_for_matured = a_cal

            if isinstance(out.get("pred_return"), Tensor):
                p_base = _sanitize(out["pred_return"].to(dtype=dt))
                h_p = int(p_base.shape[-1])
                p_raw = (p_base + g_out * delta_alpha[:, :h_p]) * att_2d
                p_cal, liq_diag_p = self.apex_op.liq_amp_head(
                    p_raw,
                    adv_usd=adv_usd if isinstance(adv_usd, Tensor) else None,
                    valid_mask=valid_row,
                )
                out["pred_return"] = p_cal
                if liq_diag_last is None:
                    liq_diag_last = liq_diag_p
                pred_for_matured = p_cal

            if isinstance(out.get("quantiles"), Tensor):
                q_base = _sanitize(out["quantiles"].to(dtype=dt))
                h_q = int(q_base.shape[-2])
                q_n = int(q_base.shape[-1])
                q_shift = delta_alpha[:, :h_q].unsqueeze(-1) + 0.25 * delta_q[:, :h_q, :q_n]
                q_new = q_base + g_out * q_shift
                out["quantiles"] = torch.cummax(q_new, dim=-1).values

            # Store strictly detached tensors in state for causal step_matured(< t)
            st_next = dict(out["state"]) if isinstance(out.get("state"), Mapping) else {}
            st_next["apex_last_k"] = op_out["yaad_k"].detach()
            st_next["apex_last_h_tilde"] = op_out["h_tilde"].detach()
            st_next["apex_last_pi"] = op_out["precision"].detach()
            st_next["apex_last_valid"] = valid_row.detach()
            st_next["apex_last_attenuation"] = attenuation.detach()
            if pred_for_matured is not None:
                st_next["apex_last_pred"] = pred_for_matured.detach()
            out["state"] = st_next

            # Top-level Wave-11 outputs (plus interloop_aux_loss drop-in compatibility!)
            out["apex_aux_loss"] = op_out["apex_aux_loss"]
            out["interloop_aux_loss"] = op_out["interloop_aux_loss"]
            out["apex_attenuation"] = attenuation
            out["apex_gross_exposure"] = op_out["gross_exposure"]
            out["apex_mean_precision"] = op_out["mean_precision"]
            out["apex_spectral_snr"] = op_out["spectral_snr"]
            out["apex_mean_depth"] = op_out["mean_depth"]
            out["apex_lcka"] = op_out["lcka"]
            out["apex_yaad_w_norm"] = op_out["yaad_w_norm"]
            out["apex_ocrc_tau"] = op_out["ocrc_tau"]
            out["interloop_mean_depth"] = op_out["mean_depth"]
            out["interloop_lcka"] = op_out["lcka"]
            out["interloop_depth_weights"] = op_out["depth_weights"]
            if "noise_mu_point" in op_out:
                out["apex_noise_mu_point"] = op_out["noise_mu_point"]
                out["apex_noise_rank_score"] = op_out["noise_rank_score"]
                out["apex_noise_log_sigma"] = op_out["noise_log_sigma"]
                out["apex_noise_p_noise"] = op_out["noise_p_noise"]
                out["apex_noise_scale"] = op_out["noise_scale"]
                out["apex_noise_ortho_loss"] = op_out["noise_ortho_loss"]
                out["apex_noise_beta_nll_loss"] = op_out["noise_beta_nll_loss"]
                out["apex_noise_head_loss"] = op_out["noise_head_loss"]

            diag = dict(out["diagnostics"]) if isinstance(out.get("diagnostics"), Mapping) else {}
            diag["apex_family"] = self.family_name
            diag["apex_market"] = self.config.market
            diag["apex_yaad_mode"] = self.config.yaad_mode
            diag["apex_agc_mode"] = self.config.agc_mode
            diag["apex_max_loops"] = self.config.max_loops
            diag["apex_preserve_phase_norm"] = bool(self.config.preserve_phase_norm)
            diag["apex_gross_floor"] = float(self.config.gross_floor)
            diag["apex_gross_exposure"] = op_out["gross_exposure"]
            diag["apex_mean_precision"] = op_out["mean_precision"]
            diag["apex_spectral_snr"] = op_out["spectral_snr"]
            diag["apex_metric_cond"] = op_out["metric_condition_proxy"]
            diag["apex_birkhoff_matrix"] = op_out["birkhoff_matrix"]
            diag["apex_expected_depth"] = op_out["expected_depth"]
            diag["apex_halt_probs"] = op_out["halt_probs"]
            diag["apex_risk_score"] = op_out["risk_score"]
            diag["apex_ocrc_tau"] = op_out["ocrc_tau"]
            diag["apex_yaad_w_norm"] = op_out["yaad_w_norm"]
            diag["apex_free_energy_loss"] = op_out["free_energy_loss"]
            diag["apex_marginal_gain_loss"] = op_out["marginal_gain_loss"]
            diag["apex_liq_amp_enabled"] = bool(self.config.enable_liquidity_amplitude_calibration)
            if liq_diag_last is not None:
                diag["apex_liquidity_damp_factor"] = liq_diag_last["liquidity_damp_factor"]
                diag["apex_amplitude_compression_ratio"] = liq_diag_last[
                    "amplitude_compression_ratio"
                ]
            diag["apex_enabled"] = True
            out["diagnostics"] = diag
            return out


def build_apex_synthesis_wrapper(
    base_model: nn.Module,
    family_name: str,
    config: ApexSynthesisConfig | None = None,
    **overrides: Any,
) -> ApexSynthesisFamilyWrapper:
    """Wrap ANY official `F1..F5` or `3MEM_M8` model with Wave-11 `SSPG-RS` (`*_apex_synthesis`).

    Automatically aligns `(hidden_dim, n_horizons, n_quantiles, market)` to `base_model`,
    applies blueprint §2.3 family-optimal presets when `config is None`, enforces Chapter 14
    (`max_loops <= 3`), FM-8 market isolation, and `gross_floor >= 0.65`, and places all newly
    created parameters & `*_traces` buffers on `base_model`'s device.
    """
    resolved_family = resolve_apex_synthesis_family_name(family_name)
    inferred_d, inferred_h, inferred_q, inferred_mkt = _infer_base_model_dims(base_model)

    if config is None:
        resolved_cfg = get_apex_synthesis_family_preset(
            resolved_family,
            hidden_dim=inferred_d,
            n_horizons=inferred_h,
            n_quantiles=inferred_q,
            market=inferred_mkt,
            **overrides,
        )
    else:
        if not isinstance(config, ApexSynthesisConfig):
            got = type(config).__name__
            raise TypeError(f"config must be ApexSynthesisConfig or None, got {got}")
        eff_d = inferred_d if config.hidden_dim != inferred_d else config.hidden_dim
        eff_kw: dict[str, Any] = dict(
            hidden_dim=eff_d,
            sv_rank=min(config.sv_rank, eff_d),
            gauge_rank=min(config.gauge_rank, eff_d),
            yaad_rank=min(config.yaad_rank, eff_d) if config.yaad_rank is not None else None,
            n_horizons=inferred_h if config.n_horizons != inferred_h else config.n_horizons,
            n_quantiles=inferred_q if config.n_quantiles != inferred_q else config.n_quantiles,
        )
        eff_kw.update(overrides)
        resolved_cfg = replace(config, **eff_kw)

    wrapper = ApexSynthesisFamilyWrapper(base_model, resolved_family, resolved_cfg)
    first_param = next(base_model.parameters(), None)
    if first_param is not None:
        target_dev = first_param.device
        wrapper.apex_op.to(device=target_dev)
        if wrapper.raw_out_gate.device != target_dev:
            wrapper.raw_out_gate.data = wrapper.raw_out_gate.data.to(device=target_dev)
    return wrapper


wrap_family_with_apex_synthesis = build_apex_synthesis_wrapper
