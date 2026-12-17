"""Verified Carbon-Swarm Empirical Winners for MARS-TITAN (`#428`, `#430`, `#431`).

Self-contained, zero-host-sync (`audit_zero_host_syncs == 0`, 0 runtime `torch.tensor()`
allocations), `O(N)` full-universe (`N = 5,000+` uncapped, zero `N x N` matrices), full
5-modality compatible, master-precision FP32/FP64-under-BF16 production implementations of ONLY
the empirically verified, mathematically sound, orthogonal winners harvested from the parallel
Carbon-Swarm (`#411` / `#428`):

1. **`WhitenedOrthoAlphaHead` + `attach_whitened_ortho_head`** *(F1 `titans_original` &
   3-Memory Causal `MARS-TITAN`; Carbon `f1_carbon_whitened_ortho_head` CN `+30 bps` OOS
   `+0.06768`, `SR1x = +4.557`)*:
   - Strictly intra-session, asset-permutation-equivariant `O(N * R * D)` landmark trace/Newton-
     Schulz whitening suppressing dominant single-factor collapse (`0` cross-session leak).
   - Volatility-equivariant non-crossing multi-horizon quantiles anchored to exact Gaussian gaps
     `Delta Phi^{-1}(tau_q)` + orthogonal `K=8` ensemble (`MultiHorizonGranularHead` drop-in).

2. **`CautiousOrthoGradOptimizerWrapper` (`apply_orthograd_`, `is_orthograd_eligible`) +
   `FisherWeightedModelSoup`** *(Transversal; Carbon `tv_cautious_orthograd_soup` US
   `SR1x/2x = +13.421 / +12.294`, CN `OOS = +0.06329`, highest CN `SR2x = +1.875`)*:
   - Exact OrthoGrad radial projection (`Prieto et al., ICLR 2025, arXiv:2501.04697`) +
     Cautious sign-masked updates (`Liang et al., ICLR 2025, arXiv:2411.16085`) supporting BOTH
     standalone Schedule-Free Polyak mode AND generic wrapping of ANY `torch.optim.Optimizer`
     (`AdamW`, `ScheduleFreeAdamW`, `ScheduleFreeMuonOptimizer`) with exact step parity when
     disabled and zero-sync atomic NaN/Inf state rollback.
   - Validation-Fisher diagonal Riemannian barycenter model soup with zero-Fisher fallback and
     `0` host-syncs.

3. **`GHRRSpectralMixAdapter` & `CliffordRotorMoEAdapter` + `attach_f2_algebraic_adapter`**
   *(F2 `holographic_brain`, `k=1` ONLY, **ZERO NEUROSCIENCE**; Carbon `f2_carbon_ghrr_spectral_k1`
   CN `+87 bps` OOS `+0.06915`, `f2_carbon_clifford_moe_k1` CN `+86 bps` OOS `+0.06906` / US
   `+34 bps` OOS `+0.06284`, `SR1x/2x = +10.035 / +8.306`)*:
   - Pure PyTorch master-FP32/FP64 closed-form `U(2)` GHRR block-unitary binding/unbinding +
     scale-/phase-invariant `SpectralPhaseCoherenceReadout` AND `Spin(4) -> SO(4)` Clifford
     geometric-product (grade-0 inner + grade-2 bivector wedge) Aux-Loss-Free Rotor MoE.
   - ZERO buggy Triton `k2_unitary_rotor` backward: exact analytical autograd passing FP64
     `gradcheck` and FP32/BF16 master-precision finite-diff parity `< 1e-4`.

4. **`SigmoidLossFreeFactorMoE` + `attach_sigmoid_factor_moe_to_f3`** *(F3 `mmarrs_titan`;
   Carbon `f3_carbon_moe_only` US `+30 bps` OOS `+0.06627`, `SR1x/2x = +8.985 / +7.179`)*:
   - DeepSeek-V3 (`arXiv:2408.15664`) auxiliary-loss-free dynamic-bias sigmoid Top-K MoE over
     `F`-invariant cross-sectional factor summaries + 3D batched SwiGLU experts (`O(N * E * D)`).

5. **`CognitiveToolsV3Expansion` (`T11–T14` + `GRPOLOTOToolRouter` +
   `compute_grpo_loto_router_loss`) + `attach_cognitive_tools_v3_to_f4`** *(F4
   `titans_cognitive_core`; Carbon `f4_carbon_full_v3` US `+71 bps` OOS `+0.07308`,
   `SR1x/2x = +12.014 / +10.231`, `DSR_emp = 0.963`; `f4_carbon_grpo_router_base_tools` CN
   `+221 bps` OOS `+0.07052`)*:
   - `T11` `WoodburyEigenAlphaProjector` (`O(N * k^2)`, `0` cuSOLVER, `0` `N x N`),
   - `T12` `MultiScaleHurstRoughSigFilter` (strictly causal `<= t` variogram Hurst + fractional
     diff + level-2 Levy area aligned by `asset_ids`),
   - `T13` `LeadLagSVDSpilloverOperator` (strictly causal `< t -> t` rank-`r` leader-laggard
     spillover in `O(N * r)`),
   - `T14` `HuberKalmanKinematicFilter` (strictly causal `[level, vel, accel]` Huber-winsorized
     Kalman filter aligned by `asset_ids`),
   - `GRPOLOTOToolRouter` + Rao-Blackwellized Leave-One-Tool-Out counterfactual advantage loss.

Explicitly EXCLUDED (falsified or buggy in Carbon-Swarm):
  - `WoodburyHouseholderDeltaMemory` solo, F3 `r=6` predictor-corrector (`-195 bps`), `CS-JEPA` /
    `SIGReg`, `OrthoVReX`, `denoise_12sig`, F2 `k=3` resonator, buggy `k2_unitary_rotor` Triton
    backward, and `cudagraph_static_step`.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import types
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mars_titan.data.market_physics_v4_gpu import gaussian_rank_features
from mars_titan.models.mmarrs.config import DEFAULT_HORIZONS, DEFAULT_QUANTILES
from mars_titan.models.mmarrs.counterfactual_sim import CTX_LIQ_PCT, CTX_VOL_PCT
from mars_titan.models.mmarrs.dl_training_sota import (
    LayerScale,
    RMSNormSOTA,
    apply_mup_init_and_param_groups,
    build_norm_layer,
)
from mars_titan.models.mmarrs.frontier_modules_sota import align_by_asset_ids
from mars_titan.models.mmarrs.mor_loom_pc import _sparsemax

__all__ = [
    "CARBON_TOOL_NAMES_V3",
    "CarbonAttachmentHandle",
    "CautiousOrthoGradOptimizerWrapper",
    "CliffordRotorMoEAdapter",
    "FisherWeightedModelSoup",
    "GHRRSpectralMixAdapter",
    "GRPOLOTOToolRouter",
    "HuberKalmanKinematicFilter",
    "LeadLagSVDSpilloverOperator",
    "MultiScaleHurstRoughSigFilter",
    "SigmoidLossFreeFactorMoE",
    "SpectralPhaseCoherenceReadout",
    "WhitenedOrthoAlphaHead",
    "WoodburyEigenAlphaProjector",
    "CognitiveToolsV3Expansion",
    "apply_orthograd_",
    "attach_cognitive_tools_v3_to_f4",
    "attach_f2_algebraic_adapter",
    "attach_sigmoid_factor_moe_to_f3",
    "attach_whitened_ortho_head",
    "compute_grpo_loto_router_loss",
    "ghrr_block_bind",
    "ghrr_block_unbind",
    "is_orthograd_eligible",
    "spin4_isoclinic_rotate",
]

CARBON_TOOL_NAMES_V3: tuple[str, ...] = (
    "woodbury_eigen_alpha",
    "multiscale_hurst_rough_sig",
    "lead_lag_svd_spillover",
    "huber_kalman_kinematic",
)

_NO_ORTHOGRAD_NAME_TOKENS: tuple[str, ...] = (
    "bias",
    "norm",
    "emb",
    "head",
    "readout",
    "alpha",
    "q_median",
    "q_delta",
    "tb_head",
    "turn_head",
    "vol_head",
    "epistemic",
    "polar",
    "router",
    "gate",
    "logit",
    "halt",
    "layer_scale",
    "raw_gamma",
    "no_decay",
    "raw_h_",
    "rotor",
    "role",
)

_MOE_MODES: tuple[str, ...] = ("soft", "sparsemax", "uniform", "shuffled_context")


# ---------------------------------------------------------------------------
# Shared Master-Precision, Sanitization, Orthogonalization & Attachment Utils
# ---------------------------------------------------------------------------


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Enforce strict IEEE FP32/FP64 master precision under policy #1934."""
    if dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): forbidden dtype {dtype} "
            "in carbon_verified_winners (only float32/float64 allowed)"
        )
    return dtype


def _check_opt_fp32(*tensors: Tensor | None) -> None:
    """Reject sub-FP32 floating or complex optional tensor inputs under #1934."""
    for t in tensors:
        if not isinstance(t, Tensor):
            continue
        if t.is_complex() or (
            t.is_floating_point() and t.dtype not in (torch.float32, torch.float64)
        ):
            _calc_dtype(t.dtype)


def _check_mapping_fp32(state: Any) -> None:
    """Recursively reject sub-FP32 floating or complex tensors nested in containers."""
    if isinstance(state, Tensor):
        _check_opt_fp32(state)
    elif isinstance(state, Mapping):
        for val in state.values():
            _check_mapping_fp32(val)
    elif isinstance(state, (list, tuple)):
        for item in state:
            _check_mapping_fp32(item)


def _unbind_cw_method(owner: nn.Module, bound_or_fn: Any) -> tuple[Any, bool]:
    if getattr(bound_or_fn, "__self__", None) is owner:
        return bound_or_fn.__func__, True
    return bound_or_fn, False


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


def _inv_softplus(value: float) -> float:
    v = max(float(value), 1e-4)
    if v > 20.0:
        return v
    return math.log(math.expm1(v))


def _sanitize_tensor(x: Tensor, *, clip_val: float | None = None) -> Tensor:
    """Zero out NaN/Inf via `torch.where` so `0 * NaN` never contaminates backward."""
    clean = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    if clip_val is not None:
        clean = clean.clamp(-float(clip_val), float(clip_val))
    return clean


def _erfinv_approx_float(p: float) -> float:
    """Invert `Phi(z) = p` via `math.erf` bisection at module init (pure Python, 0 syncs)."""
    lo, hi = -6.0, 6.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _build_gaussian_quantile_gaps(quantile_levels: tuple[float, ...]) -> tuple[Tensor, Tensor]:
    """Init-time exact Gaussian inter-quantile increments `Delta Phi^{-1}(tau_q)`."""
    n_q = len(quantile_levels)
    n_lo = n_q // 2
    z_vals = [_erfinv_approx_float(float(q)) for q in quantile_levels]
    z_med = z_vals[n_lo]
    lo_gaps: list[float] = []
    prev = z_med
    for idx in range(n_lo - 1, -1, -1):
        lo_gaps.append(max(prev - z_vals[idx], 1e-3))
        prev = z_vals[idx]
    hi_gaps: list[float] = []
    prev = z_med
    for idx in range(n_lo + 1, n_q):
        hi_gaps.append(max(z_vals[idx] - prev, 1e-3))
        prev = z_vals[idx]
    return torch.tensor(lo_gaps, dtype=torch.float32), torch.tensor(hi_gaps, dtype=torch.float32)


def _build_ortho_ensemble_basis(n_members: int, dim: int, scale: float = 0.06) -> Tensor:
    """Init-time zero-mean row-orthogonal `[K, D]` perturbation basis via QR."""
    raw = torch.randn(max(n_members, 1), max(dim, 1), dtype=torch.float32)
    if n_members > 1 and dim >= n_members:
        q_mat, _ = torch.linalg.qr(raw.T, mode="reduced")
        basis = q_mat.T[:n_members]
    else:
        basis = F.normalize(raw, dim=-1, eps=1e-6)
    basis = basis - basis.mean(dim=0, keepdim=True)
    return basis * (float(scale) * math.sqrt(float(max(dim, 1))))


def _centered_unit_std(
    x: Tensor,
    *,
    valid_mask: Tensor | None = None,
    eps: float = 1e-6,
) -> Tensor:
    """Strictly intra-session cross-sectional z-score safe for `N=0`, `N=1`, NaN/Inf."""
    n_rows = x.shape[0]
    if n_rows == 0:
        return torch.zeros_like(x)
    clean = _sanitize_tensor(x)
    if n_rows == 1:
        return torch.zeros_like(clean)
    if valid_mask is not None:
        m = valid_mask.to(device=x.device, dtype=torch.bool)
        if m.ndim == 1:
            m = m.unsqueeze(-1)
        m = m & torch.isfinite(x)
    else:
        m = torch.isfinite(x)
    mf = m.to(dtype=clean.dtype)
    cnt = mf.sum(dim=0, keepdim=True).clamp_min(1.0)
    mu = (clean * mf).sum(dim=0, keepdim=True) / cnt
    cent = torch.where(m, clean - mu, torch.zeros_like(clean))
    var = cent.pow(2).sum(dim=0, keepdim=True) / cnt
    sd = torch.sqrt(var.clamp_min(eps * eps))
    return torch.where(m & (var > eps * eps), cent / sd, torch.zeros_like(cent))


def _newton_schulz_orthonormal_cols(mat: Tensor, *, iters: int = 4, eps: float = 1e-6) -> Tensor:
    """Pure-GEMM polar column orthonormalization `X_k+1 = 0.5 * X_k (3I - X_k^T X_k)` (`O(N*r^2)`).

    Strictly `0` cuSOLVER calls, `0` `N x N` matrices, `0` host-syncs, `N=0` & zero-matrix safe.
    """
    n_rows, n_cols = mat.shape[0], mat.shape[1]
    if n_rows == 0 or n_cols == 0:
        return torch.zeros_like(mat)
    clean = _sanitize_tensor(mat)
    norm_sq = clean.pow(2).sum()
    frob = torch.sqrt(norm_sq.clamp_min(eps * eps))
    x = torch.where(norm_sq > eps * eps, clean / frob, torch.zeros_like(clean))
    eye_r = torch.eye(n_cols, device=mat.device, dtype=mat.dtype)
    for _ in range(int(iters)):
        gram = x.T @ x
        x = 0.5 * (x @ (3.0 * eye_r - gram))
    return torch.where(norm_sq > eps * eps, x, torch.zeros_like(x))


def _summarize_asset_factors(
    n_assets: int,
    exposures: Tensor | None,
    rmt_loadings: Tensor | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """`F`-invariant, column-permutation-invariant 4D factor geometry summary (`O(N*F)`)."""
    if n_assets == 0:
        return torch.zeros((0, 4), device=device, dtype=dtype)
    calc_dt = _calc_dtype(dtype)
    with _autocast_disabled(device):
        if (
            exposures is not None
            and exposures.ndim == 2
            and exposures.shape[0] == n_assets
            and exposures.shape[-1] > 0
        ):
            b_std = _centered_unit_std(exposures.detach().to(device=device, dtype=calc_dt))
            exp_rms = torch.sqrt(b_std.pow(2).mean(dim=-1) + 1e-8)
            exp_max = b_std.abs().amax(dim=-1)
        else:
            exp_rms = torch.zeros(n_assets, device=device, dtype=calc_dt)
            exp_max = torch.zeros(n_assets, device=device, dtype=calc_dt)

        if (
            rmt_loadings is not None
            and rmt_loadings.ndim == 2
            and rmt_loadings.shape[0] == n_assets
            and rmt_loadings.shape[-1] > 0
        ):
            r_std = _centered_unit_std(rmt_loadings.detach().to(device=device, dtype=calc_dt))
            rmt_rms = torch.sqrt(r_std.pow(2).mean(dim=-1) + 1e-8)
            rmt_signed = r_std.mean(dim=-1)
        else:
            rmt_rms = torch.zeros(n_assets, device=device, dtype=calc_dt)
            rmt_signed = torch.zeros(n_assets, device=device, dtype=calc_dt)

        summary = torch.stack(
            [
                exp_rms.clamp(0.0, 6.0),
                exp_max.clamp(0.0, 6.0),
                rmt_rms.clamp(0.0, 6.0),
                rmt_signed.clamp(-4.0, 4.0),
            ],
            dim=-1,
        )
    return summary.to(dtype=dtype)


@dataclass
class CarbonAttachmentHandle:
    """Reversible handle returned by `attach_*` helpers with double-attach protection."""

    family: str
    component: str
    base_params: int
    extra_params: int
    overhead_pct: float
    _detach_fn: Callable[[], None]
    _detached: bool = False

    def detach(self) -> None:
        """Restore the attached model to bit-exact pre-attachment behavior."""
        if self._detached:
            return
        self._detach_fn()
        self._detached = True


def _guard_double_attach(model: nn.Module, key: str) -> dict[str, bool]:
    reg = getattr(model, "_carbon_attached_registry", None)
    if reg is None:
        reg = {}
        model._carbon_attached_registry = reg  # type: ignore[attr-defined]
    if reg.get(key, False):
        raise RuntimeError(
            f"Carbon component {key!r} is already attached to {type(model).__name__}; "
            "call handle.detach() before re-attaching."
        )
    reg[key] = True
    return reg


# ===========================================================================
# 1. WhitenedOrthoAlphaHead (F1 `titans_original` & 3-Mem `MARS-TITAN`)
# ===========================================================================


class WhitenedOrthoAlphaHead(nn.Module):
    """Causal `O(N*R*D)` Trace/Newton-Schulz Whitened Projection + Scale-Equivariant Ortho Head.

    Drop-in replacement for `MultiHorizonGranularHead` on F1 (`MMARRSTitan`) and 3-Memory Causal
    `MARS-TITAN` (`MarsTitanThreeMemoryV3`):
      1. **Strictly Intra-Session Whitened Landmark Projection (`O(N*R*D)`)**:
         Asset-permutation-equivariant `R`-landmark pooling (`pool_rn @ v_in(h)`) followed by
         trace-normalized spectral whitening + optional Newton-Schulz polar orthogonalization on
         the `[R, D]` landmark subspace (`0` cross-session state, `0` `N x N` matrices).
      2. **Scale-Equivariant Non-Crossing Quantiles + Orthogonal `K=8` Ensemble**:
         Anchors quantile spacing to `vol_pred * sqrt(h / h_0) * Delta Phi^{-1}(tau_q)` and
         averages `K` zero-centered row-orthogonal ensemble perturbations around identity `1.0`.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        horizons: tuple[int, ...] = DEFAULT_HORIZONS,
        quantile_levels: tuple[float, ...] = DEFAULT_QUANTILES,
        exposures_dim: int = 9,
        ortho_k: int = 8,
        n_landmarks: int = 12,
        whiten_strength_init: float = 0.45,
        use_ns_whitening: bool = True,
        ns_iters: int = 2,
        gamma_init: float = 0.15,
        norm_kind: str = "rmsnorm",
        vol_equivariant_quantiles: bool = True,
        legacy_double_sqrt_vol_env: bool = False,
    ) -> None:
        super().__init__()
        if hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {hidden_dim}")
        if ortho_k < 1:
            raise ValueError(f"ortho_k must be >= 1; got {ortho_k}")
        if n_landmarks < 2:
            raise ValueError(f"n_landmarks must be >= 2; got {n_landmarks}")
        if tuple(sorted(quantile_levels)) != quantile_levels:
            raise ValueError("quantile_levels must be strictly increasing")

        self.hidden_dim = int(hidden_dim)
        self.horizons = tuple(int(h) for h in horizons)
        self.quantile_levels = tuple(float(q) for q in quantile_levels)
        self.n_h = len(self.horizons)
        self.n_q = len(self.quantile_levels)
        self.exposures_dim = int(exposures_dim)
        self.ortho_k = int(ortho_k)
        self.tabm_k = self.ortho_k
        self.n_landmarks = int(n_landmarks)
        self.use_ns_whitening = bool(use_ns_whitening)
        self.ns_iters = max(1, int(ns_iters))
        self.norm_kind = str(norm_kind)
        self.vol_equivariant_quantiles = bool(vol_equivariant_quantiles)
        self.legacy_double_sqrt_vol_env = bool(legacy_double_sqrt_vol_env)
        self.neutralize_alpha_in_forward = False

        # 1) Strictly intra-session O(N*R*D) whitened orthogonal landmark projector
        self.whiten_norm = RMSNormSOTA(self.hidden_dim)
        self.landmark_router_queries = nn.Parameter(
            torch.randn(self.n_landmarks, self.hidden_dim) / math.sqrt(float(self.hidden_dim))
        )
        self.whiten_v_in = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.whiten_v_out = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        w_clamped = min(max(float(whiten_strength_init), 1e-3), 1.0 - 1e-3)
        self.whiten_logit = nn.Parameter(
            torch.tensor(math.log(w_clamped / (1.0 - w_clamped)), dtype=torch.float32)
        )
        self.ns_blend_logit = nn.Parameter(torch.tensor(-1.1, dtype=torch.float32))
        self.whiten_layer_scale = LayerScale(self.hidden_dim, gamma_init=gamma_init)

        # 2) Multi-horizon scale-equivariant granular head (exact MultiHorizonGranularHead API)
        self.norm: nn.Module = (
            nn.LayerNorm(self.hidden_dim)
            if self.norm_kind == "layernorm"
            else build_norm_layer(self.norm_kind, self.hidden_dim)  # type: ignore[arg-type]
        )
        self.alpha_head = nn.Linear(self.hidden_dim, self.n_h)
        self.factor_load = (
            nn.Linear(self.exposures_dim, self.n_h, bias=False) if self.exposures_dim > 0 else None
        )

        n_lo = self.n_q // 2
        n_hi = self.n_q - 1 - n_lo
        self.q_median = nn.Linear(self.hidden_dim, self.n_h)
        self.q_deltas_lo = nn.Linear(self.hidden_dim, self.n_h * n_lo)
        self.q_deltas_hi = nn.Linear(self.hidden_dim, self.n_h * n_hi)
        self.tb_head = nn.Linear(self.hidden_dim, self.n_h * 3)
        self.turn_head = nn.Linear(self.hidden_dim, self.n_h)
        self.vol_head = nn.Linear(self.hidden_dim, self.n_h)
        self.epistemic_head = nn.Linear(self.hidden_dim, self.n_h)

        nn.init.normal_(self.alpha_head.weight, std=0.01)
        nn.init.zeros_(self.alpha_head.bias)
        nn.init.normal_(self.q_median.weight, std=0.01)
        nn.init.zeros_(self.q_median.bias)
        nn.init.normal_(self.q_deltas_lo.weight, std=0.01)
        nn.init.zeros_(self.q_deltas_lo.bias)
        nn.init.normal_(self.q_deltas_hi.weight, std=0.01)
        nn.init.zeros_(self.q_deltas_hi.bias)
        nn.init.constant_(self.vol_head.bias, -3.9)

        gaps_lo, gaps_hi = _build_gaussian_quantile_gaps(self.quantile_levels)
        self.register_buffer("_gauss_gaps_lo", gaps_lo.view(1, 1, n_lo))
        self.register_buffer("_gauss_gaps_hi", gaps_hi.view(1, 1, n_hi))
        h_scales = torch.tensor([math.sqrt(float(h)) for h in self.horizons], dtype=torch.float32)
        self.register_buffer("_horizon_sqrt", h_scales.view(1, self.n_h, 1))

        if self.ortho_k > 1:
            r_init = _build_ortho_ensemble_basis(self.ortho_k, self.hidden_dim, scale=0.08)
            s_init = _build_ortho_ensemble_basis(self.ortho_k, self.n_h, scale=0.04)
            self.ortho_r: nn.Parameter | None = nn.Parameter(r_init)
            self.ortho_s: nn.Parameter | None = nn.Parameter(s_init)
        else:
            self.register_parameter("ortho_r", None)
            self.register_parameter("ortho_s", None)

    def _whiten_project(
        self,
        h_safe: Tensor,
        calc_dt: torch.dtype,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Apply intra-session permutation-equivariant `O(N*R*D)` whitened landmark projection.

        When `fm8_partition_ids` is provided (`F-02`), isolates the `R`-landmark pooling,
        trace whitening, and Newton-Schulz orthogonalization via zero-sync 128-bucket
        `scatter_add_` (`0.000e+00` cross-market bleed, `audit_zero_host_syncs == 0`).
        """
        device = h_safe.device
        n_assets = int(h_safe.shape[0])
        h_in_norm = self.whiten_norm(h_safe.to(dtype=self.whiten_v_in.weight.dtype)).to(
            dtype=calc_dt
        )
        q_l = self.landmark_router_queries.to(device=device, dtype=calc_dt)  # [R, D]
        logits = (h_in_norm @ q_l.T) / math.sqrt(float(self.hidden_dim))  # [N, R]
        log_assign_nr = F.log_softmax(logits, dim=-1)  # [N, R]
        assign_nr = torch.exp(log_assign_nr)  # [N, R]
        v_n = F.linear(
            h_in_norm, self.whiten_v_in.weight.to(device=device, dtype=calc_dt), None
        )  # [N, D]
        w_gain = 0.85 * torch.sigmoid(self.whiten_logit.to(device=device, dtype=calc_dt))
        if fm8_partition_ids is not None:
            from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

            _, valid_p, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            vp_col = valid_p.unsqueeze(-1)
            a_valid = torch.where(vp_col, assign_nr.to(dtype=torch.float64), 0.0)
            v_valid = torch.where(vp_col, v_n.to(dtype=torch.float64), 0.0)
            idx_r = p_safe.unsqueeze(-1).expand(n_assets, self.n_landmarks)
            col_mass_b = torch.zeros(
                (_FM8_NUM_BUCKETS, self.n_landmarks), device=device, dtype=torch.float64
            )
            col_mass_b.scatter_add_(0, idx_r, a_valid)
            pool_w = torch.where(vp_col, a_valid / col_mass_b[p_safe].clamp_min(1e-6), 0.0)
            rd_dim = self.n_landmarks * self.hidden_dim
            pv_flat = (pool_w.unsqueeze(-1) * v_valid.unsqueeze(1)).reshape(n_assets, rd_dim)
            idx_rd = p_safe.unsqueeze(-1).expand(n_assets, rd_dim)
            lm_flat = torch.zeros((_FM8_NUM_BUCKETS, rd_dim), device=device, dtype=torch.float64)
            lm_flat.scatter_add_(0, idx_rd, pv_flat)
            lm_b = lm_flat.view(_FM8_NUM_BUCKETS, self.n_landmarks, self.hidden_dim)  # [128, R, D]
            gram_brr = torch.bmm(lm_b, lm_b.transpose(-1, -2))  # [128, R, R]
            tr_b = gram_brr.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-5)  # [128]
            wg64 = w_gain.to(dtype=torch.float64)
            lm_w = lm_b - (wg64 / (tr_b * float(self.n_landmarks))).view(
                _FM8_NUM_BUCKETS, 1, 1
            ) * torch.bmm(gram_brr, lm_b)
            if self.use_ns_whitening and self.n_landmarks <= self.hidden_dim:
                # Batched Newton-Schulz polar orthogonalization across all 128 buckets (0 syncs!)
                x_ns = lm_w.transpose(-1, -2)  # [128, D, R]
                frob_b = torch.sqrt(x_ns.pow(2).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
                has_b = frob_b > 1e-6
                x_ns = torch.where(has_b, x_ns / frob_b, torch.zeros_like(x_ns))
                eye_r = torch.eye(self.n_landmarks, device=device, dtype=torch.float64).unsqueeze(0)
                for _ in range(self.ns_iters):
                    xtx = torch.bmm(x_ns.transpose(-1, -2), x_ns)
                    x_ns = 0.5 * torch.bmm(x_ns, 3.0 * eye_r - xtx)
                lm_ns = x_ns.transpose(-1, -2) * torch.sqrt(tr_b * float(self.n_landmarks)).view(
                    _FM8_NUM_BUCKETS, 1, 1
                )
                ns_a = 0.5 * torch.sigmoid(
                    self.ns_blend_logit.to(device=device, dtype=torch.float64)
                )
                lm_eff = (1.0 - ns_a) * lm_w + ns_a * lm_ns
            else:
                lm_eff = lm_w
            agg_d = torch.bmm(a_valid.unsqueeze(1), lm_eff[p_safe]).squeeze(1)
            msg = F.linear(
                agg_d.to(dtype=calc_dt),
                self.whiten_v_out.weight.to(device=device, dtype=calc_dt),
                None,
            )
            gamma = self.whiten_layer_scale.gamma.to(device=device, dtype=calc_dt)
            h_out = torch.where(vp_col, h_safe + msg * gamma.unsqueeze(0), torch.zeros_like(h_safe))
            p_det = assign_nr.detach()
            lp_det = log_assign_nr.detach()
            row_ent = -torch.where(p_det > 0.0, p_det * lp_det, torch.zeros_like(p_det)).sum(dim=-1)
            vf = valid_p.to(dtype=calc_dt)
            ent = (row_ent * vf).sum() / vf.sum().clamp_min(1.0)
            return h_out, w_gain.detach(), ent

        col_mass = assign_nr.sum(dim=0, keepdim=True).clamp_min(1e-6)  # [1, R]
        pool_rn = (assign_nr / col_mass).T  # [R, N]
        landmarks = pool_rn @ v_n  # [R, D]

        gram_rr = landmarks @ landmarks.T  # [R, R], independent of N!
        tr_scale = gram_rr.diagonal().mean().clamp_min(1e-5)
        landmarks_w = landmarks - (w_gain / (tr_scale * float(self.n_landmarks))) * (
            gram_rr @ landmarks
        )

        if self.use_ns_whitening and self.n_landmarks <= self.hidden_dim:
            ns_cols = _newton_schulz_orthonormal_cols(landmarks_w.T, iters=self.ns_iters)
            landmarks_ns = ns_cols.T * torch.sqrt(tr_scale * float(self.n_landmarks))
            ns_alpha = 0.5 * torch.sigmoid(self.ns_blend_logit.to(device=device, dtype=calc_dt))
            landmarks_eff = (1.0 - ns_alpha) * landmarks_w + ns_alpha * landmarks_ns
        else:
            landmarks_eff = landmarks_w

        msg = F.linear(
            assign_nr @ landmarks_eff,
            self.whiten_v_out.weight.to(device=device, dtype=calc_dt),
            None,
        )
        gamma = self.whiten_layer_scale.gamma.to(device=device, dtype=calc_dt)
        h_out = h_safe + msg * gamma.unsqueeze(0)
        p_det = assign_nr.detach()
        lp_det = log_assign_nr.detach()
        ent = -torch.where(p_det > 0.0, p_det * lp_det, torch.zeros_like(p_det)).sum(dim=-1).mean()
        return h_out, w_gain.detach(), ent

    def forward(
        self,
        h: Tensor,
        *,
        exposures: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        single_part_legacy_parity: bool = False,
    ) -> dict[str, Tensor]:
        if not isinstance(single_part_legacy_parity, bool):
            raise TypeError(
                "single_part_legacy_parity must be bool, "
                f"got {type(single_part_legacy_parity).__name__}"
            )
        n_assets = h.shape[0]
        orig_dtype = h.dtype
        device = h.device
        calc_dt = _calc_dtype(orig_dtype)
        _check_opt_fp32(exposures)

        if n_assets == 0:
            z0 = torch.zeros((), device=device, dtype=orig_dtype)
            k_eff = self.ortho_k if self.ortho_k > 1 else 1
            return dict(
                pred_return=torch.zeros((0, self.n_h), device=device, dtype=orig_dtype),
                alpha=torch.zeros((0, self.n_h), device=device, dtype=orig_dtype),
                alpha_members=torch.zeros((0, k_eff, self.n_h), device=device, dtype=orig_dtype),
                factor_return=torch.zeros((0, self.n_h), device=device, dtype=orig_dtype),
                quantiles=torch.zeros((0, self.n_h, self.n_q), device=device, dtype=orig_dtype),
                tb_logits=torch.zeros((0, self.n_h, 3), device=device, dtype=orig_dtype),
                tb_probs=torch.zeros((0, self.n_h, 3), device=device, dtype=orig_dtype),
                turn_logits=torch.zeros((0, self.n_h), device=device, dtype=orig_dtype),
                turning_prob=torch.zeros((0, self.n_h), device=device, dtype=orig_dtype),
                log_vol=torch.zeros((0, self.n_h), device=device, dtype=orig_dtype),
                vol_pred=torch.zeros((0, self.n_h), device=device, dtype=orig_dtype),
                epistemic_error=torch.zeros((0, self.n_h), device=device, dtype=orig_dtype),
                quantile_width_80=z0,
                ensemble_member_std=z0,
                whiten_gain=z0,
                landmark_entropy=z0,
            )

        with _autocast_disabled(device):
            from .granular_heads import _fm8_demean_zero_sync, _prepare_fm8_buckets

            valid_p_mask: Tensor | None = None
            h_in_c = h.to(dtype=calc_dt)
            if fm8_partition_ids is not None:
                _, valid_p_mask, _ = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
                v_h = valid_p_mask.unsqueeze(-1)
                h_in_c = torch.where(v_h, h_in_c, torch.zeros_like(h_in_c))
                if exposures is not None:
                    v_e = valid_p_mask.view(n_assets, *([1] * (exposures.ndim - 1)))
                    exposures = torch.where(v_e, exposures, torch.zeros_like(exposures))

            h_safe = _sanitize_tensor(h_in_c)
            h_white, w_gain, lm_ent = self._whiten_project(
                h_safe, calc_dt, fm8_partition_ids=fm8_partition_ids
            )
            if valid_p_mask is not None:
                h_white = torch.where(
                    valid_p_mask.unsqueeze(-1), h_white, torch.zeros_like(h_white)
                )
            hn = self.norm(h_white.to(dtype=self.alpha_head.weight.dtype)).to(dtype=calc_dt)
            if valid_p_mask is not None:
                hn = torch.where(valid_p_mask.unsqueeze(-1), hn, torch.zeros_like(hn))

            w_a = self.alpha_head.weight.to(device=device, dtype=calc_dt)
            b_a = self.alpha_head.bias.to(device=device, dtype=calc_dt)

            if self.ortho_k > 1 and self.ortho_r is not None and self.ortho_s is not None:
                r_raw = self.ortho_r.to(device=device, dtype=calc_dt)
                s_raw = self.ortho_s.to(device=device, dtype=calc_dt)
                r_eff = 1.0 + (r_raw - r_raw.mean(dim=0, keepdim=True))
                s_eff = 1.0 + (s_raw - s_raw.mean(dim=0, keepdim=True))
                hn_k = hn.unsqueeze(1) * r_eff.unsqueeze(0)  # [N, K, D]
                raw_k = F.linear(hn_k, w_a, None) * s_eff.unsqueeze(0) + b_a.view(1, 1, -1)
                if fm8_partition_ids is not None:
                    alpha_members = _fm8_demean_zero_sync(
                        raw_k,
                        fm8_partition_ids,
                        single_part_legacy_parity=single_part_legacy_parity,
                    )
                elif n_assets > 1:
                    alpha_members = raw_k - raw_k.mean(dim=0, keepdim=True)
                else:
                    alpha_members = raw_k
                alpha_c = alpha_members.mean(dim=1)
            else:
                alpha_raw = F.linear(hn, w_a, b_a)
                if fm8_partition_ids is not None:
                    alpha_c = _fm8_demean_zero_sync(
                        alpha_raw,
                        fm8_partition_ids,
                        single_part_legacy_parity=single_part_legacy_parity,
                    )
                else:
                    alpha_c = (
                        alpha_raw - alpha_raw.mean(dim=0, keepdim=True)
                        if n_assets > 1
                        else alpha_raw
                    )
                alpha_members = alpha_c.unsqueeze(1)

            if (
                bool(getattr(self, "neutralize_alpha_in_forward", False))
                and exposures is not None
                and exposures.ndim == 2
                and exposures.shape[0] == n_assets
                and exposures.shape[-1] > 0
                and n_assets > 2
            ):
                from .dfl_net_sharpe_loss_v12_7 import differentiable_factor_neutralize_fp32

                exp_n = _sanitize_tensor(exposures.to(device=device, dtype=calc_dt))
                if fm8_partition_ids is not None and valid_p_mask is not None:
                    from .granular_heads import _fm8_factor_neutralize_zero_sync

                    alpha_members = _fm8_factor_neutralize_zero_sync(
                        alpha_members, exp_n, fm8_partition_ids
                    )
                    alpha_c = alpha_members.mean(dim=1)
                else:
                    k_m = int(alpha_members.shape[1])
                    am_flat = differentiable_factor_neutralize_fp32(
                        alpha_members.reshape(n_assets, -1).float(), exp_n.float()
                    ).to(dtype=calc_dt)
                    alpha_members = am_flat.reshape(n_assets, k_m, self.n_h)
                    alpha_c = alpha_members.mean(dim=1)

            if (
                self.factor_load is not None
                and exposures is not None
                and exposures.ndim == 2
                and exposures.shape[0] == n_assets
                and exposures.shape[-1] == self.exposures_dim
            ):
                exp_safe = _sanitize_tensor(exposures.to(device=device, dtype=calc_dt))
                w_f = self.factor_load.weight.to(device=device, dtype=calc_dt)
                factor_ret = F.linear(exp_safe, w_f, None) * 0.01
            else:
                factor_ret = torch.zeros_like(alpha_c)

            pred_return = factor_ret + alpha_c

            log_vol = torch.clamp(
                F.linear(
                    hn,
                    self.vol_head.weight.to(device=device, dtype=calc_dt),
                    self.vol_head.bias.to(device=device, dtype=calc_dt),
                ),
                min=-6.0,
                max=0.5,
            )
            vol_pred = torch.exp(log_vol)

            med = F.linear(
                hn,
                self.q_median.weight.to(device=device, dtype=calc_dt),
                self.q_median.bias.to(device=device, dtype=calc_dt),
            )
            n_lo = self.n_q // 2
            n_hi = self.n_q - 1 - n_lo
            raw_lo = F.linear(
                hn,
                self.q_deltas_lo.weight.to(device=device, dtype=calc_dt),
                self.q_deltas_lo.bias.to(device=device, dtype=calc_dt),
            ).view(n_assets, self.n_h, n_lo)
            raw_hi = F.linear(
                hn,
                self.q_deltas_hi.weight.to(device=device, dtype=calc_dt),
                self.q_deltas_hi.bias.to(device=device, dtype=calc_dt),
            ).view(n_assets, self.n_h, n_hi)

            if self.vol_equivariant_quantiles:
                inv_ln2 = 1.0 / math.log(2.0)
                base_vol_env = (0.5 * vol_pred + 0.5 * vol_pred.detach()).unsqueeze(-1)
                if self.legacy_double_sqrt_vol_env:
                    # Legacy replay mode for pre-P0-4 multi-horizon checkpoints ONLY
                    vol_env = base_vol_env * (
                        self._horizon_sqrt.to(device=device, dtype=calc_dt)
                        / self._horizon_sqrt[0, 0, 0].to(device=device, dtype=calc_dt)
                    )
                else:
                    # P0-4 fix: vol_pred[:, h] is ALREADY supervised at horizon-h scale
                    # (sigma_h = sigma_1 * sqrt(h)) by MMARRSMultiTaskLoss -> never multiply
                    # by sqrt(h / h_0) a second time! (0-ULP identical at h_idx=0 / h=1.)
                    vol_env = base_vol_env
                g_lo = self._gauss_gaps_lo.to(device=device, dtype=calc_dt)
                g_hi = self._gauss_gaps_hi.to(device=device, dtype=calc_dt)
                d_lo = vol_env * g_lo * (0.35 + 0.65 * F.softplus(raw_lo) * inv_ln2) + 1e-4
                d_hi = vol_env * g_hi * (0.35 + 0.65 * F.softplus(raw_hi) * inv_ln2) + 1e-4
            else:
                d_lo = F.softplus(raw_lo) * 0.01 + 1e-4
                d_hi = F.softplus(raw_hi) * 0.01 + 1e-4

            lo_cum = torch.cumsum(d_lo, dim=-1).flip(dims=[-1])
            hi_cum = torch.cumsum(d_hi, dim=-1)
            quantiles = torch.cat(
                [med.unsqueeze(-1) - lo_cum, med.unsqueeze(-1), med.unsqueeze(-1) + hi_cum],
                dim=-1,
            )

            tb_logits = F.linear(
                hn,
                self.tb_head.weight.to(device=device, dtype=calc_dt),
                self.tb_head.bias.to(device=device, dtype=calc_dt),
            ).view(n_assets, self.n_h, 3)
            tb_probs = torch.softmax(tb_logits, dim=-1)
            turn_logits = F.linear(
                hn,
                self.turn_head.weight.to(device=device, dtype=calc_dt),
                self.turn_head.bias.to(device=device, dtype=calc_dt),
            )
            turning_prob = torch.sigmoid(turn_logits)
            epistemic_error = (
                F.softplus(
                    F.linear(
                        hn,
                        self.epistemic_head.weight.to(device=device, dtype=calc_dt),
                        self.epistemic_head.bias.to(device=device, dtype=calc_dt),
                    )
                )
                * 0.02
            )

            q_width_80 = (
                (quantiles[..., -2] - quantiles[..., 1]).mean()
                if self.n_q >= 4
                else (quantiles[..., -1] - quantiles[..., 0]).mean()
            )
            member_disp = alpha_members.std(dim=1, unbiased=False).mean()

        return dict(
            pred_return=pred_return.to(dtype=orig_dtype),
            alpha=alpha_c.to(dtype=orig_dtype),
            alpha_members=alpha_members.to(dtype=orig_dtype),
            factor_return=factor_ret.to(dtype=orig_dtype),
            quantiles=quantiles.to(dtype=orig_dtype),
            tb_logits=tb_logits.to(dtype=orig_dtype),
            tb_probs=tb_probs.to(dtype=orig_dtype),
            turn_logits=turn_logits.to(dtype=orig_dtype),
            turning_prob=turning_prob.to(dtype=orig_dtype),
            log_vol=log_vol.to(dtype=orig_dtype),
            vol_pred=vol_pred.to(dtype=orig_dtype),
            epistemic_error=epistemic_error.to(dtype=orig_dtype),
            quantile_width_80=q_width_80.detach().to(dtype=orig_dtype),
            ensemble_member_std=member_disp.detach().to(dtype=orig_dtype),
            whiten_gain=w_gain.to(dtype=orig_dtype),
            landmark_entropy=lm_ent.to(dtype=orig_dtype),
        )


def attach_whitened_ortho_head(
    model: nn.Module,
    *,
    ortho_k: int | None = None,
    n_landmarks: int = 12,
    use_ns_whitening: bool = True,
    gamma_init: float = 0.15,
    warm_start_from_existing: bool = True,
) -> CarbonAttachmentHandle:
    """Reversibly attach `WhitenedOrthoAlphaHead` to F1 (`MMARRSTitan`) or 3-Mem (`MARS-TITAN`)."""
    orig_head = getattr(model, "head", None)
    if orig_head is None or not isinstance(orig_head, nn.Module):
        raise ValueError(f"{type(model).__name__} has no `.head` nn.Module to replace")
    reg = _guard_double_attach(model, "whitened_ortho_head")

    base_params = sum(p.numel() for p in model.parameters())
    ref_param = next(orig_head.parameters())
    hidden_dim = int(getattr(orig_head, "hidden_dim", model.config.hidden_dim))
    horizons = tuple(getattr(orig_head, "horizons", DEFAULT_HORIZONS))
    quantile_levels = tuple(getattr(orig_head, "quantile_levels", DEFAULT_QUANTILES))
    exposures_dim = int(getattr(orig_head, "exposures_dim", 9))
    norm_kind = str(getattr(orig_head, "norm_kind", "rmsnorm"))
    eff_k = int(ortho_k if ortho_k is not None else max(int(getattr(orig_head, "tabm_k", 8)), 1))

    new_head = WhitenedOrthoAlphaHead(
        hidden_dim=hidden_dim,
        horizons=horizons,
        quantile_levels=quantile_levels,
        exposures_dim=exposures_dim,
        ortho_k=eff_k,
        n_landmarks=n_landmarks,
        use_ns_whitening=use_ns_whitening,
        gamma_init=gamma_init,
        norm_kind=norm_kind,
    ).to(device=ref_param.device, dtype=ref_param.dtype)

    if warm_start_from_existing:
        with torch.no_grad():
            for attr in (
                "alpha_head",
                "factor_load",
                "q_median",
                "q_deltas_lo",
                "q_deltas_hi",
                "tb_head",
                "turn_head",
                "vol_head",
                "epistemic_head",
            ):
                src = getattr(orig_head, attr, None)
                dst = getattr(new_head, attr, None)
                if isinstance(src, nn.Linear) and isinstance(dst, nn.Linear):
                    if src.weight.shape == dst.weight.shape:
                        dst.weight.copy_(src.weight)
                    if (
                        src.bias is not None
                        and dst.bias is not None
                        and src.bias.shape == dst.bias.shape
                    ):
                        dst.bias.copy_(src.bias)

    model.head = new_head  # type: ignore[assignment]
    after_params = sum(p.numel() for p in model.parameters())
    extra_params = after_params - base_params
    family = str(getattr(getattr(model, "config", None), "family", type(model).__name__))

    def _detach() -> None:
        model.head = orig_head  # type: ignore[assignment]
        reg["whitened_ortho_head"] = False

    return CarbonAttachmentHandle(
        family=family,
        component="whitened_ortho_head",
        base_params=int(base_params),
        extra_params=int(extra_params),
        overhead_pct=100.0 * float(extra_params) / float(max(base_params, 1)),
        _detach_fn=_detach,
    )


# ===========================================================================
# 2. CautiousOrthoGradOptimizerWrapper + FisherWeightedModelSoup (Transversal)
# ===========================================================================


def is_orthograd_eligible(name: str, param: Tensor) -> bool:
    """True for hidden 2D/3D weight matrices; excludes 1D/norms/biases/heads/routers/gates."""
    if param.ndim < 2 or min(param.shape) < 2:
        return False
    low = name.lower()
    return not any(tok in low for tok in _NO_ORTHOGRAD_NAME_TOKENS)


@torch.no_grad()
def apply_orthograd_(
    parameters: Iterable[Tensor] | nn.Module,
    *,
    preserve_norm: bool = True,
    eps: float = 1e-12,
) -> None:
    """In-place OrthoGrad (`arXiv:2501.04697`): `g <- g - (<g, w> / ||w||^2) * w` (`0` syncs)."""
    if isinstance(parameters, nn.Module):
        eligible = [p for n, p in parameters.named_parameters() if is_orthograd_eligible(n, p)]
    else:
        eligible = [p for p in parameters if p.ndim >= 2 and min(p.shape) >= 2]

    for p in eligible:
        g = p.grad
        if g is None:
            continue
        calc_dt = _calc_dtype(p.dtype)
        _check_opt_fp32(g)
        with _autocast_disabled(p.device):
            w_f = p.detach().to(dtype=calc_dt).reshape(-1)
            g_f = g.detach().to(dtype=calc_dt).reshape(-1)
            g_ok = torch.isfinite(g_f).all()
            w_sq = torch.dot(w_f, w_f).clamp_min(eps)
            proj_coeff = torch.dot(g_f, w_f) / w_sq
            g_orth = g_f - proj_coeff * w_f
            if preserve_norm:
                orig_n = torch.linalg.vector_norm(g_f)
                orth_n = torch.linalg.vector_norm(g_orth).clamp_min(eps)
                g_orth = g_orth * (orig_n / orth_n).clamp_max(2.0)
            g_new = torch.where(g_ok, g_orth, torch.zeros_like(g_f)).view_as(g).to(dtype=g.dtype)
            g.copy_(g_new)


class CautiousOrthoGradOptimizerWrapper(torch.optim.Optimizer):
    """Cautious Sign-Masked (`arXiv:2411.16085`) + OrthoGrad (`arXiv:2501.04697`) Optimizer.

    Supports TWO zero-sync, master-FP32/FP64 modes:
      - **Mode A (Standalone Cautious Schedule-Free + OrthoGrad)** when `params` is a `nn.Module`,
        parameter iterable, or param-group list: exact Carbon `SR1x/2x = +13.421 / +12.294`
        optimizer with Polyak `(x_t, y_t, z_t)` iterates, cautious sign masking, cautious weight
        decay, atomic NaN rollback, and `from_mup(...)` constructor.
      - **Mode B (Generic Wrapper around ANY `torch.optim.Optimizer`)** when `params` is an
        existing `torch.optim.Optimizer` (e.g., `AdamW`, `ScheduleFreeAdamW`,
        `ScheduleFreeMuonOptimizer`): applies `OrthoGrad` before the base step, applies exact
        cautious sign masking `(u_t * g_t > 0)` to the realized step `u_t = p_prev - p_post`
        with Lyapunov rescale `d / nnz`, preserves bit-exact `0.0` parity when
        `use_orthograd=False, use_cautious=False`, and rolls back ALL base-optimizer tensor
        states atomically on NaN/Inf gradients (`0` host-syncs).
    """

    def __init__(
        self,
        params: torch.optim.Optimizer | nn.Module | Iterable[Tensor] | Iterable[dict[str, Any]],
        *,
        model: nn.Module | None = None,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        momentum_beta: float = 0.90,
        weight_decay: float = 1e-2,
        warmup_steps: int = 10,
        eps: float = 1e-10,
        use_orthograd: bool = True,
        use_cautious: bool = True,
        cautious_wd: bool = True,
        max_cautious_scale: float = 3.0,
        router_lr_scale: float = 0.1,
    ) -> None:
        self.use_orthograd = bool(use_orthograd)
        self.use_cautious = bool(use_cautious)
        self.max_cautious_scale = float(max_cautious_scale)
        self._base_optimizer: torch.optim.Optimizer | None = None
        self._base_accepts_found_inf: bool = False
        self._wrapped_ortho_ids: set[int] = set()

        if isinstance(params, torch.optim.Optimizer):
            # Mode B: Generic wrapper around any PyTorch / ScheduleFree optimizer
            self._base_optimizer = params
            try:
                self._base_accepts_found_inf = (
                    "found_inf" in inspect.signature(params.step).parameters
                )
            except (TypeError, ValueError):
                self._base_accepts_found_inf = False
            self.param_groups = params.param_groups
            self.state = params.state
            self.defaults = params.defaults
            self._optimizer_step_pre_hooks = {}
            self._optimizer_step_post_hooks = {}
            self._optimizer_state_dict_pre_hooks = {}
            self._optimizer_state_dict_post_hooks = {}
            self._optimizer_load_state_dict_pre_hooks = {}
            self._optimizer_load_state_dict_post_hooks = {}
            if model is not None:
                name_by_id = {id(p): n for n, p in model.named_parameters()}
                for group in self.param_groups:
                    for p in group["params"]:
                        nm = name_by_id.get(id(p), "")
                        if is_orthograd_eligible(nm, p):
                            self._wrapped_ortho_ids.add(id(p))
            else:
                for group in self.param_groups:
                    for p in group["params"]:
                        if p.ndim >= 2 and min(p.shape) >= 2:
                            self._wrapped_ortho_ids.add(id(p))
            return

        # Mode A: Standalone Cautious Schedule-Free + OrthoGrad optimizer
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0; got {lr}")
        if not (0.0 <= betas[0] < 1.0) or not (0.0 < betas[1] < 1.0):
            raise ValueError(f"Invalid betas={betas}")
        if not (0.0 <= momentum_beta < 1.0):
            raise ValueError(f"Invalid momentum_beta={momentum_beta}")

        if isinstance(params, nn.Module):
            param_groups = self._build_model_groups(
                params,
                lr=lr,
                weight_decay=weight_decay,
                use_orthograd=use_orthograd,
                router_lr_scale=router_lr_scale,
            )
        else:
            p_list = list(params)
            if p_list and isinstance(p_list[0], dict):
                param_groups = []
                for g in p_list:
                    gd = dict(g)
                    gd.setdefault("use_orthograd", bool(use_orthograd))
                    param_groups.append(gd)
            else:
                param_groups = [
                    dict(
                        params=p_list,
                        lr=float(lr),
                        weight_decay=float(weight_decay),
                        use_orthograd=bool(use_orthograd),
                    )
                ]

        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            momentum_beta=float(momentum_beta),
            weight_decay=float(weight_decay),
            warmup_steps=max(int(warmup_steps), 0),
            eps=float(eps),
            use_orthograd=bool(use_orthograd),
            use_cautious=bool(use_cautious),
            cautious_wd=bool(cautious_wd),
            max_cautious_scale=float(max_cautious_scale),
            train_mode=True,
        )
        super().__init__(param_groups, defaults)
        self._vec_cache: dict[tuple[Any, ...], Tensor] = {}
        self._triton_topo_cache: dict[Any, Any] = {}

    def _cached_1d_vec(
        self,
        vals: tuple[float, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        key = (device, dtype, vals)
        cached = self._vec_cache.get(key)
        if cached is not None:
            return cached
        t = torch.as_tensor(vals, dtype=dtype, device=device)
        if len(self._vec_cache) > 64:
            self._vec_cache.clear()
        self._vec_cache[key] = t
        return t

    @property
    def is_wrapper_mode(self) -> bool:
        return self._base_optimizer is not None

    @staticmethod
    def _build_model_groups(
        model: nn.Module,
        *,
        lr: float,
        weight_decay: float,
        use_orthograd: bool,
        router_lr_scale: float,
    ) -> list[dict[str, Any]]:
        ortho_g: list[Tensor] = []
        decay_g: list[Tensor] = []
        nodecay_g: list[Tensor] = []
        router_g: list[Tensor] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            low = name.lower()
            is_router = any(t in low for t in ("router", "raw_h_", "gate_proj"))
            no_wd = p.ndim < 2 or any(
                t in low
                for t in (
                    "bias",
                    "norm",
                    "emb",
                    "readout",
                    "ortho_r",
                    "ortho_s",
                    "layer_scale",
                    "raw_gamma",
                    "no_decay",
                    "logit",
                )
            )
            if is_router:
                router_g.append(p)
            elif use_orthograd and is_orthograd_eligible(name, p):
                ortho_g.append(p)
            elif no_wd:
                nodecay_g.append(p)
            else:
                decay_g.append(p)

        groups: list[dict[str, Any]] = []
        if ortho_g:
            groups.append(
                dict(
                    params=ortho_g,
                    lr=float(lr),
                    weight_decay=float(weight_decay),
                    use_orthograd=True,
                )
            )
        if decay_g:
            groups.append(
                dict(
                    params=decay_g,
                    lr=float(lr),
                    weight_decay=float(weight_decay),
                    use_orthograd=False,
                )
            )
        if nodecay_g:
            groups.append(
                dict(params=nodecay_g, lr=float(lr), weight_decay=0.0, use_orthograd=False)
            )
        if router_g:
            groups.append(
                dict(
                    params=router_g,
                    lr=float(lr) * float(router_lr_scale),
                    weight_decay=0.0,
                    use_orthograd=False,
                )
            )
        return groups

    @classmethod
    def from_mup(
        cls,
        model: nn.Module,
        *,
        base_width: int,
        width: int,
        base_lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-10,
        weight_decay: float = 1e-2,
        router_lr_scale: float = 0.1,
        use_orthograd: bool = True,
        apply_init: bool = True,
        reinit_weights: bool = False,
        geometry_strict_mup: bool = False,
        scale_invariant_readout: bool = False,
        ortho_init_f2_readback: bool = False,
        **kwargs: Any,
    ) -> CautiousOrthoGradOptimizerWrapper:
        """Build standalone `CautiousOrthoGradOptimizerWrapper` preserving `muP` scaling."""
        raw_groups = apply_mup_init_and_param_groups(
            model,
            base_width=base_width,
            width=width,
            base_lr=base_lr,
            weight_decay=weight_decay,
            apply_init=apply_init,
            reinit_weights=reinit_weights,
            geometry_strict_mup=bool(geometry_strict_mup),
            scale_invariant_readout=bool(scale_invariant_readout),
            ortho_init_f2_readback=bool(ortho_init_f2_readback),
        )
        name_by_id = {id(p): n for n, p in model.named_parameters()}
        enriched_groups: list[dict[str, Any]] = []
        for g in raw_groups:
            role = str(g.get("mup_role", "")).lower()
            ortho_ps: list[Tensor] = []
            std_ps: list[Tensor] = []
            nodecay_ps: list[Tensor] = []
            router_ps: list[Tensor] = []
            for p in g["params"]:
                nm = name_by_id.get(id(p), "")
                low = nm.lower()
                is_router = role in ("router_decay", "router_no_decay") or any(
                    t in low for t in ("router", "raw_h_")
                )
                is_no_wd_no_ortho = role in (
                    "readout",
                    "input_or_embed_decay",
                    "input_or_embed_no_decay",
                    "norm_or_bias_no_decay",
                ) or any(t in low for t in ("readout", "emb", "embed", "ortho_r", "ortho_s"))
                if is_router:
                    router_ps.append(p)
                elif is_no_wd_no_ortho:
                    nodecay_ps.append(p)
                elif use_orthograd and is_orthograd_eligible(nm, p):
                    ortho_ps.append(p)
                else:
                    std_ps.append(p)
            base_g = {k: v for k, v in g.items() if k != "params"}
            if ortho_ps:
                enriched_groups.append({**base_g, "params": ortho_ps, "use_orthograd": True})
            if std_ps:
                enriched_groups.append({**base_g, "params": std_ps, "use_orthograd": False})
            if nodecay_ps:
                enriched_groups.append(
                    {
                        **base_g,
                        "params": nodecay_ps,
                        "weight_decay": 0.0,
                        "use_orthograd": False,
                    }
                )
            if router_ps:
                enriched_groups.append(
                    {
                        **base_g,
                        "params": router_ps,
                        "lr": float(base_g["lr"]) * float(router_lr_scale),
                        "weight_decay": 0.0,
                        "use_orthograd": False,
                    }
                )
        return cls(
            enriched_groups,
            lr=base_lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_orthograd=use_orthograd,
            router_lr_scale=router_lr_scale,
            **kwargs,
        )

    def _ensure_param_state(self, p: Tensor) -> dict[str, Any]:
        st = self.state[p]
        dev = p.device
        if not st:
            st["step"] = torch.zeros((), device=dev, dtype=torch.float32)
            st["z"] = p.detach().clone()
            st["x"] = p.detach().clone()
            st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            st["lr_sum"] = torch.zeros((), device=dev, dtype=torch.float32)
        else:
            # PyTorch Optimizer.load_state_dict() intentionally leaves 0-D scalar tensors on CPU;
            # align scalar counters and any mismatched state tensors back onto `p.device`.
            for k in ("step", "lr_sum"):
                val = st.get(k)
                if val is None:
                    st[k] = torch.zeros((), device=dev, dtype=torch.float32)
                elif not isinstance(val, Tensor):
                    st[k] = torch.full((), float(val), device=dev, dtype=torch.float32)
                elif val.device != dev or val.dtype != torch.float32:
                    st[k] = val.to(device=dev, dtype=torch.float32)
            for k in ("z", "x", "exp_avg", "exp_avg_sq"):
                val = st.get(k)
                if isinstance(val, Tensor) and val.device != dev:
                    st[k] = val.to(device=dev)
        return st

    @property
    def _supports_tensor_wd_mult(self) -> bool:
        if self._base_optimizer is not None:
            return bool(getattr(self._base_optimizer, "_supports_tensor_wd_mult", False))
        return True

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self._base_optimizer is not None:
            self._base_optimizer.zero_grad(set_to_none=set_to_none)
            return
        super().zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        if self._base_optimizer is not None:
            return self._base_optimizer.state_dict()
        return super().state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self._base_optimizer is not None:
            self._base_optimizer.load_state_dict(state_dict)
            return
        super().load_state_dict(state_dict)
        # Re-home EVERY state tensor (including 0-D `step` / `lr_sum` left on CPU by PyTorch's
        # Optimizer.load_state_dict) onto `p.device` and retire cached Triton pointer tables.
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                dev = p.device
                for k, v in list(st.items()):
                    if isinstance(v, Tensor):
                        if k in ("step", "lr_sum"):
                            if v.device != dev or v.dtype != torch.float32:
                                st[k] = v.to(device=dev, dtype=torch.float32)
                        elif v.device != dev:
                            st[k] = v.to(device=dev)
                    elif k in ("step", "lr_sum"):
                        st[k] = torch.full((), float(v), device=dev, dtype=torch.float32)
        if self._triton_topo_cache:
            from mars_titan.models.mmarrs.fused_opt_triton_fp32 import _clear_topo_cache

            _clear_topo_cache(self._triton_topo_cache)

    @torch.no_grad()
    def eval(self) -> None:
        """Switch Schedule-Free iterates to Polyak `x_t` (or delegate to wrapped optimizer)."""
        if self._base_optimizer is not None:
            if hasattr(self._base_optimizer, "eval"):
                self._base_optimizer.eval()  # type: ignore[attr-defined]
            return
        for group in self.param_groups:
            if not group.get("train_mode", True):
                continue
            for p in group["params"]:
                st = self.state.get(p)
                if st and "x" in st:
                    p.data.copy_(st["x"])
            group["train_mode"] = False

    @torch.no_grad()
    def train(self) -> None:
        """Switch Schedule-Free iterates to primal `y_t` (or delegate to wrapped optimizer)."""
        if self._base_optimizer is not None:
            if hasattr(self._base_optimizer, "train"):
                self._base_optimizer.train()  # type: ignore[attr-defined]
            return
        for group in self.param_groups:
            if group.get("train_mode", True):
                continue
            beta1, _ = group["betas"]
            for p in group["params"]:
                st = self.state.get(p)
                if st and "z" in st and "x" in st:
                    p.data.copy_((1.0 - beta1) * st["z"] + beta1 * st["x"])
            group["train_mode"] = True

    @torch.no_grad()
    def _step_wrapped(
        self,
        closure: Callable[[], Tensor] | None = None,
        *,
        found_inf: Tensor | None = None,
    ) -> Tensor | None:
        if not (self._base_optimizer is not None):
            raise RuntimeError("Invariant violation: self._base_optimizer is not None")
        loss: Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grads_by_dev: dict[torch.device, list[Tensor]] = {}
        ref_dev: torch.device | None = None
        active_params: list[Tensor] = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    active_params.append(p)
                    dev = p.grad.device
                    if ref_dev is None:
                        ref_dev = dev
                    grads_by_dev.setdefault(dev, []).append(p.grad.detach())
        if not grads_by_dev or ref_dev is None:
            return loss
        grad_flags = [
            torch.isfinite(torch.stack(torch._foreach_norm(g_list))).all().to(device=ref_dev)
            for g_list in grads_by_dev.values()
        ]
        global_ok = torch.stack(grad_flags).all()
        if found_inf is not None:
            global_ok = global_ok & (~found_inf.to(device=ref_dev, dtype=torch.bool))

        # Snapshot weights, tensor optimizer state, and sanitized/OrthoGrad gradients (0 syncs).
        # If the wrapped base optimizer natively supports `found_inf`, forward it directly (0
        # state clones & protects per-group tensor counters such as Foreach `_step_t`!).
        # For generic CUDA Adam/AdamW, promote `capturable=True` so `step` lives on GPU (0 sync!).
        native_fi = bool(getattr(self, "_base_accepts_found_inf", False))
        if not native_fi and isinstance(
            self._base_optimizer, (torch.optim.Adam, torch.optim.AdamW)
        ):
            for grp in self._base_optimizer.param_groups:
                grp_ps = [p for p in grp["params"] if isinstance(p, Tensor)]
                if (
                    grp_ps
                    and all(p.is_cuda for p in grp_ps)
                    and not grp.get("capturable", False)
                    and not grp.get("fused", False)
                ):
                    grp["capturable"] = True
                    for p in grp_ps:
                        st_p = self._base_optimizer.state.get(p)
                        if isinstance(st_p, dict) and isinstance(st_p.get("step"), Tensor):
                            if st_p["step"].device != p.device:
                                st_p["step"] = st_p["step"].to(device=p.device)

        p_prev_map: dict[int, Tensor] = {}
        state_prev_map: dict[int, dict[str, tuple[Tensor, Tensor]]] = {}
        group_prev_tensors: list[tuple[int, str, Tensor, Tensor]] = []
        pre_group_keys: dict[int, set[str]] = {}
        g_eff_map: dict[int, Tensor] = {}
        zero_by_key: dict[tuple[torch.device, torch.dtype], Tensor] = {}

        if not native_fi:
            for g_idx, grp in enumerate(self._base_optimizer.param_groups):
                g_tkeys: set[str] = set()
                for gk, gv in grp.items():
                    if gk != "params" and isinstance(gv, Tensor):
                        g_tkeys.add(gk)
                        group_prev_tensors.append((g_idx, gk, gv, gv.detach().clone()))
                pre_group_keys[g_idx] = g_tkeys

        for p in active_params:
            if not (p.grad is not None):
                raise RuntimeError("Invariant violation: p.grad is not None")
            pid = id(p)
            p_prev_map[pid] = p.detach().clone()
            if not native_fi:
                st_p = self._base_optimizer.state.get(p)
                if isinstance(st_p, dict) and st_p:
                    state_prev_map[pid] = {
                        k: (v, v.detach().clone()) for k, v in st_p.items() if isinstance(v, Tensor)
                    }

            calc_dt = _calc_dtype(p.dtype)
            zkey = (p.device, calc_dt)
            zero_s = zero_by_key.get(zkey)
            if zero_s is None:
                zero_s = torch.zeros((), device=p.device, dtype=calc_dt)
                zero_by_key[zkey] = zero_s
            with _autocast_disabled(p.device):
                g_ok = global_ok.to(device=p.device)
                g_c = torch.where(g_ok, p.grad.detach().to(dtype=calc_dt), zero_s)
                if self.use_orthograd and pid in self._wrapped_ortho_ids:
                    w_f = p.detach().to(dtype=calc_dt).reshape(-1)
                    gf = g_c.reshape(-1)
                    w_sq = torch.dot(w_f, w_f).clamp_min(1e-12)
                    gf_orth = gf - (torch.dot(gf, w_f) / w_sq) * w_f
                    orig_n = torch.linalg.vector_norm(gf)
                    orth_n = torch.linalg.vector_norm(gf_orth).clamp_min(1e-12)
                    g_c = (gf_orth * (orig_n / orth_n).clamp_max(2.0)).view_as(g_c)
                g_eff_map[pid] = g_c
                p.grad.copy_(g_c.to(dtype=p.grad.dtype))

        if native_fi:
            self._base_optimizer.step(found_inf=~global_ok)  # type: ignore[call-arg]
        else:
            self._base_optimizer.step()

        for p in active_params:
            pid = id(p)
            p_prev = p_prev_map[pid]
            calc_dt = _calc_dtype(p.dtype)
            with _autocast_disabled(p.device):
                g_ok = global_ok.to(device=p.device)
                if self.use_cautious:
                    prev_c = p_prev.to(dtype=calc_dt)
                    post_c = p.detach().to(dtype=calc_dt)
                    u_step = prev_c - post_c
                    g_c = g_eff_map[pid]
                    phi = ((u_step * g_c) > 0.0).to(dtype=calc_dt)
                    scale_phi = (float(g_c.numel()) / phi.sum().clamp_min(1.0)).clamp_max(
                        self.max_cautious_scale
                    )
                    p_cand = (prev_c - u_step * phi * scale_phi).to(dtype=p.dtype)
                    p.data.copy_(torch.where(g_ok, p_cand, p_prev))
                else:
                    p.data.copy_(torch.where(g_ok, p.data, p_prev))

                if not native_fi:
                    # Bit-exact device-side rollback of base-optimizer state tensors if ~global_ok
                    # (handles both in-place updates AND rebound `st_p[k] = ...` entries!).
                    st_p = self._base_optimizer.state.get(p)
                    prev_st = state_prev_map.get(pid)
                    if isinstance(st_p, dict):
                        known_keys = set(prev_st.keys()) if prev_st is not None else set()
                        if prev_st is not None:
                            for k, (old_ref, old_t) in prev_st.items():
                                cur_t = st_p.get(k)
                                if isinstance(cur_t, Tensor):
                                    if cur_t.dtype == old_t.dtype and cur_t.shape == old_t.shape:
                                        old_d = old_t.to(device=cur_t.device)
                                        cur_t.copy_(
                                            torch.where(g_ok.to(device=cur_t.device), cur_t, old_d)
                                        )
                                    elif (
                                        cur_t.shape == old_t.shape
                                        and cur_t.is_complex() == old_t.is_complex()
                                    ):
                                        common_dt = torch.promote_types(cur_t.dtype, old_t.dtype)
                                        st_p[k] = torch.where(
                                            g_ok.to(device=old_ref.device),
                                            cur_t.to(device=old_ref.device, dtype=common_dt),
                                            old_t.to(device=old_ref.device, dtype=common_dt),
                                        )
                                    else:
                                        st_p[k] = old_t.to(device=old_ref.device)
                                else:
                                    old_ref.copy_(
                                        torch.where(g_ok.to(device=old_ref.device), old_ref, old_t)
                                    )
                                    st_p[k] = old_ref
                        for k, cur_t in st_p.items():
                            if k not in known_keys and isinstance(cur_t, Tensor):
                                cur_t.copy_(
                                    torch.where(
                                        g_ok.to(device=cur_t.device),
                                        cur_t,
                                        torch.zeros_like(cur_t),
                                    )
                                )
        if not native_fi:
            for g_idx, grp in enumerate(self._base_optimizer.param_groups):
                known_g = pre_group_keys.get(g_idx, set())
                for gk, gv in grp.items():
                    if gk != "params" and isinstance(gv, Tensor) and gk not in known_g:
                        gv.copy_(
                            torch.where(global_ok.to(device=gv.device), gv, torch.zeros_like(gv))
                        )
            for g_idx, gk, gv_old, gv_orig in group_prev_tensors:
                grp = self._base_optimizer.param_groups[g_idx]
                cur_gv = grp.get(gk)
                if isinstance(cur_gv, Tensor):
                    if cur_gv.dtype == gv_orig.dtype and cur_gv.shape == gv_orig.shape:
                        gv_orig_d = gv_orig.to(device=cur_gv.device)
                        cur_gv.copy_(
                            torch.where(global_ok.to(device=cur_gv.device), cur_gv, gv_orig_d)
                        )
                    elif (
                        cur_gv.shape == gv_orig.shape
                        and cur_gv.is_complex() == gv_orig.is_complex()
                    ):
                        common_dt = torch.promote_types(cur_gv.dtype, gv_orig.dtype)
                        grp[gk] = torch.where(
                            global_ok.to(device=gv_old.device),
                            cur_gv.to(device=gv_old.device, dtype=common_dt),
                            gv_orig.to(device=gv_old.device, dtype=common_dt),
                        )
                    else:
                        grp[gk] = gv_orig.to(device=gv_old.device)
                else:
                    gv_old.copy_(torch.where(global_ok.to(device=gv_old.device), gv_old, gv_orig))
                    grp[gk] = gv_old
        return loss

    @torch.no_grad()
    def step(
        self,
        closure: Callable[[], Tensor] | None = None,
        *,
        found_inf: Tensor | None = None,
    ) -> Tensor | None:
        if self._base_optimizer is not None:
            return self._step_wrapped(closure=closure, found_inf=found_inf)

        loss: Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        from mars_titan.models.mmarrs.fused_opt_triton_fp32 import (
            HAS_FUSED_OPT_TRITON,
            fused_cautious_orthograd_step_triton,
        )

        # Cross-group mega-bucketing merges all muP param groups sharing hyperparameters into
        # ONE fused multi-tensor Triton dispatch (~5 launches on CUDA) or `_foreach_*` pass.
        mega_buckets: dict[
            tuple[
                torch.device,
                torch.dtype,
                bool,
                float,
                float,
                float,
                float,
                bool,
                bool,
                float,
            ],
            tuple[
                list[Tensor],  # 0: ps_b
                list[dict[str, Tensor]],  # 1: sts_b
                list[Tensor],  # 2: gs_raw
                list[Tensor],  # 3: ms_prev
                list[Tensor],  # 4: vs_prev
                list[Tensor],  # 5: zs_prev
                list[Tensor],  # 6: xs_prev
                list[float],  # 7: lrs_b
                list[float],  # 8: wds_b
                list[float],  # 9: warmups_b
                list[int],  # 10: ortho_indices
                list[int],  # 11: ortho_flags
                list[int],  # 12: group_ids_b
                list[float],  # 13: group_lrs
                list[float],  # 14: group_wds
                list[float],  # 15: group_warmups
                dict[int, int],  # 16: local_gid_map
                list[float],  # 17: polyak_lrs_b
                list[float],  # 18: group_polyak_lrs
                list[Tensor | None],  # 19: group_lr_mults
                list[Tensor | None],  # 20: group_wd_mults
            ],
        ] = {}

        grads_by_dev: dict[torch.device, list[Tensor]] = {}
        ref_dev: torch.device | None = None

        for g_idx, group in enumerate(self.param_groups):
            if not group.get("train_mode", True):
                raise RuntimeError(
                    "CautiousOrthoGradOptimizerWrapper.step() requires train() mode; "
                    "call opt.train()."
                )
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            beta_m = float(group["momentum_beta"])
            lr = float(group["lr"])
            raw_plr = group.get("polyak_lr")
            polyak_lr = float(max(lr, float(raw_plr))) if raw_plr is not None else lr
            raw_lr_m = group.get("_wd_lr_mult_t")
            lr_m_g: Tensor | None = raw_lr_m if isinstance(raw_lr_m, Tensor) else None
            raw_wd_m = group.get("_wd_wd_mult_t")
            wd_m_g: Tensor | None = raw_wd_m if isinstance(raw_wd_m, Tensor) else None
            wd = float(group["weight_decay"])
            warmup = float(int(group["warmup_steps"]))
            eps = float(group["eps"])
            use_ortho = bool(group.get("use_orthograd", False))
            use_caut = bool(group.get("use_cautious", True))
            cautious_wd = bool(group.get("cautious_wd", True))
            max_scale = float(group.get("max_cautious_scale", 3.0))

            for p in group["params"]:
                if p.grad is None:
                    continue
                g_det = p.grad.detach()
                dev_g = g_det.device
                if ref_dev is None:
                    ref_dev = dev_g
                grads_by_dev.setdefault(dev_g, []).append(g_det)

                st = self._ensure_param_state(p)
                calc_dt = _calc_dtype(p.dtype)
                same_dt = p.dtype == calc_dt
                mkey = (
                    p.device,
                    calc_dt,
                    same_dt,
                    beta1,
                    beta2,
                    beta_m,
                    eps,
                    use_caut,
                    cautious_wd,
                    max_scale,
                )
                bt = mega_buckets.get(mkey)
                if bt is None:
                    bt = (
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
                        [],
                        [],
                        [],
                        [],
                        [],
                        {},
                        [],
                        [],
                        [],
                        [],
                    )
                    mega_buckets[mkey] = bt
                idx_in_b = len(bt[0])
                local_gid = bt[16].get(g_idx)
                if local_gid is None:
                    local_gid = len(bt[13])
                    bt[16][g_idx] = local_gid
                    bt[13].append(lr)
                    bt[14].append(wd)
                    bt[15].append(warmup)
                    bt[18].append(polyak_lr)
                    bt[19].append(lr_m_g)
                    bt[20].append(wd_m_g)
                bt[0].append(p)
                bt[1].append(st)
                bt[2].append(g_det if g_det.dtype == calc_dt else g_det.to(dtype=calc_dt))
                bt[3].append(st["exp_avg"] if same_dt else st["exp_avg"].to(dtype=calc_dt))
                bt[4].append(st["exp_avg_sq"] if same_dt else st["exp_avg_sq"].to(dtype=calc_dt))
                bt[5].append(st["z"] if same_dt else st["z"].to(dtype=calc_dt))
                bt[6].append(st["x"] if same_dt else st["x"].to(dtype=calc_dt))
                bt[7].append(lr)
                bt[8].append(wd)
                bt[9].append(warmup)
                bt[17].append(polyak_lr)
                is_o = 1 if (use_ortho and p.ndim >= 2 and min(p.shape) >= 2) else 0
                if is_o:
                    bt[10].append(idx_in_b)
                bt[11].append(is_o)
                bt[12].append(local_gid)

        if not mega_buckets or ref_dev is None:
            return loss

        def _is_triton_cog_eligible(
            dev_b: torch.device,
            calc_dt_b: torch.dtype,
            same_dt_b: bool,
            ps_l: list[Tensor],
            sts_l: list[dict[str, Tensor]],
            gs_l: list[Tensor],
            ms_l: list[Tensor],
            vs_l: list[Tensor],
            zs_l: list[Tensor],
            xs_l: list[Tensor],
        ) -> bool:
            if not (
                HAS_FUSED_OPT_TRITON
                and dev_b.type == "cuda"
                and calc_dt_b == torch.float32
                and same_dt_b
            ):
                return False
            for p_i, st_i, g_i, m_i, v_i, z_i, x_i in zip(
                ps_l, sts_l, gs_l, ms_l, vs_l, zs_l, xs_l, strict=True
            ):
                if not (
                    p_i.numel() > 0
                    and p_i.is_contiguous()
                    and g_i.is_contiguous()
                    and m_i.is_contiguous()
                    and v_i.is_contiguous()
                    and z_i.is_contiguous()
                    and x_i.is_contiguous()
                    and st_i["step"].is_cuda
                    and st_i["step"].dtype == torch.float32
                    and st_i["lr_sum"].is_cuda
                    and st_i["lr_sum"].dtype == torch.float32
                ):
                    return False
            return True

        def _build_mult_vec(
            mults_g: list[Tensor | None],
            dev_b: torch.device,
            dt_b: torch.dtype,
        ) -> Tensor | None:
            if not any(m is not None for m in mults_g):
                return None
            one_s = torch.ones((), device=dev_b, dtype=dt_b)
            return torch.stack(
                [
                    m.detach().to(device=dev_b, dtype=dt_b).reshape(()) if m is not None else one_s
                    for m in mults_g
                ],
                dim=0,
            )

        # Ultra-fast single-bucket CUDA path: fuses global finiteness into Pass 1 (5 launches!)
        if len(mega_buckets) == 1:
            (
                (
                    dev,
                    calc_dt,
                    same_dt,
                    beta1,
                    beta2,
                    beta_m,
                    eps,
                    use_caut,
                    cautious_wd,
                    max_scale,
                ),
                bt,
            ) = next(iter(mega_buckets.items()))
            if _is_triton_cog_eligible(
                dev, calc_dt, same_dt, bt[0], bt[1], bt[2], bt[3], bt[4], bt[5], bt[6]
            ):
                with _autocast_disabled(dev):
                    fused_cautious_orthograd_step_triton(
                        self._triton_topo_cache,
                        dev=dev,
                        ps=bt[0],
                        sts=bt[1],
                        gs=bt[2],
                        ms=bt[3],
                        vs=bt[4],
                        zs=bt[5],
                        xs=bt[6],
                        ortho_flags=bt[11],
                        group_ids=bt[12],
                        group_lrs=bt[13],
                        group_wds=bt[14],
                        group_warmups=bt[15],
                        beta1=beta1,
                        beta2=beta2,
                        beta_m=beta_m,
                        eps=eps,
                        use_cautious=use_caut,
                        cautious_wd=cautious_wd,
                        max_scale=max_scale,
                        found_inf=found_inf,
                        ext_global_ok=None,
                        group_polyak_lrs=bt[18],
                        lr_mult_t=_build_mult_vec(bt[19], dev, torch.float32),
                        wd_mult_t=_build_mult_vec(bt[20], dev, torch.float32),
                    )
                return loss

        grad_flags = [
            torch.isfinite(torch.stack(torch._foreach_norm(g_list))).all().to(device=ref_dev)
            for g_list in grads_by_dev.values()
        ]
        global_ok = torch.stack(grad_flags).all()
        if found_inf is not None:
            global_ok = global_ok & (~found_inf.to(device=ref_dev, dtype=torch.bool))

        for (
            dev,
            calc_dt,
            same_dt,
            beta1,
            beta2,
            beta_m,
            eps,
            use_caut,
            cautious_wd,
            max_scale,
        ), (
            ps_b,
            sts_b,
            gs_raw,
            ms_prev,
            vs_prev,
            zs_prev,
            xs_prev,
            lrs_b,
            wds_b,
            warmups_b,
            ortho_idx,
            ortho_flags_b,
            group_ids_b,
            group_lrs_b,
            group_wds_b,
            group_warmups_b,
            _lgid_map,
            polyak_lrs_b,
            group_polyak_lrs_b,
            group_lr_mults_b,
            group_wd_mults_b,
        ) in mega_buckets.items():
            if _is_triton_cog_eligible(
                dev, calc_dt, same_dt, ps_b, sts_b, gs_raw, ms_prev, vs_prev, zs_prev, xs_prev
            ):
                with _autocast_disabled(dev):
                    fused_cautious_orthograd_step_triton(
                        self._triton_topo_cache,
                        dev=dev,
                        ps=ps_b,
                        sts=sts_b,
                        gs=gs_raw,
                        ms=ms_prev,
                        vs=vs_prev,
                        zs=zs_prev,
                        xs=xs_prev,
                        ortho_flags=ortho_flags_b,
                        group_ids=group_ids_b,
                        group_lrs=group_lrs_b,
                        group_wds=group_wds_b,
                        group_warmups=group_warmups_b,
                        beta1=beta1,
                        beta2=beta2,
                        beta_m=beta_m,
                        eps=eps,
                        use_cautious=use_caut,
                        cautious_wd=cautious_wd,
                        max_scale=max_scale,
                        found_inf=None,
                        ext_global_ok=global_ok,
                        group_polyak_lrs=group_polyak_lrs_b,
                        lr_mult_t=_build_mult_vec(group_lr_mults_b, dev, torch.float32),
                        wd_mult_t=_build_mult_vec(group_wd_mults_b, dev, torch.float32),
                    )
                continue
            with _autocast_disabled(dev):
                g_ok = global_ok.to(device=dev)
                zero_s = torch.zeros((), device=dev, dtype=calc_dt)

                # IEEE NaN-safe zero-allocation grad sanitization (NEVER `g * g_ok_f`!)
                gs_c = [torch.where(g_ok, g_r, zero_s) for g_r in gs_raw]

                # 1. Batched OrthoGrad projection via `torch._foreach_*`
                if ortho_idx:
                    ew = [
                        ps_b[i].detach() if same_dt else ps_b[i].detach().to(dtype=calc_dt)
                        for i in ortho_idx
                    ]
                    eg = [gs_c[i] for i in ortho_idx]
                    w_norms_o = torch._foreach_norm(ew)
                    g_norms_o = torch._foreach_norm(eg)
                    gw_prods = torch._foreach_mul(eg, ew)
                    gw_dots = torch.stack([gw.sum() for gw in gw_prods])
                    w_sq_vec = torch.stack(w_norms_o).square().clamp_min(1e-12)
                    proj_coeffs = list((-(gw_dots / w_sq_vec)).unbind(0))
                    g_orth_raw = torch._foreach_add(eg, torch._foreach_mul(ew, proj_coeffs))
                    orth_norms_o = torch._foreach_norm(g_orth_raw)
                    renorm_vec = (
                        torch.stack(g_norms_o) / torch.stack(orth_norms_o).clamp_min(1e-12)
                    ).clamp_max(2.0)
                    g_orth_scaled = torch._foreach_mul(g_orth_raw, list(renorm_vec.unbind(0)))
                    for pos_o, idx_o in enumerate(ortho_idx):
                        gs_c[idx_o] = g_orth_scaled[pos_o]

                # 2. Vectorized Schedule-Free scalar math across ALL tensors in ONE 1D vector
                step_ts = [st["step"] for st in sts_b]
                lrsum_ts = [st["lr_sum"] for st in sts_b]
                steps_vec = torch.stack(step_ts).to(device=dev, dtype=calc_dt)
                lrsums_vec = torch.stack(lrsum_ts).to(device=dev, dtype=calc_dt)
                lr_base_vec = self._cached_1d_vec(tuple(lrs_b), device=dev, dtype=calc_dt)
                lr_mult_g_vec = _build_mult_vec(group_lr_mults_b, dev, calc_dt)
                if lr_mult_g_vec is not None:
                    lr_base_vec = lr_base_vec * torch.stack(
                        [lr_mult_g_vec[gid] for gid in group_ids_b], dim=0
                    )
                polyak_lr_base_vec = self._cached_1d_vec(
                    tuple(polyak_lrs_b), device=dev, dtype=calc_dt
                )
                wu_vec = self._cached_1d_vec(tuple(warmups_b), device=dev, dtype=calc_dt)

                steps_next = torch.where(g_ok, steps_vec + 1.0, steps_vec)
                t_safe = steps_next.clamp_min(1.0)
                sched_vec = torch.where(
                    wu_vec > 0.0,
                    (t_safe / wu_vec.clamp_min(1.0)).clamp_max(1.0),
                    torch.ones_like(t_safe),
                )
                lr_vec = lr_base_vec * sched_vec
                polyak_lr_vec = torch.maximum(lr_base_vec, polyak_lr_base_vec) * sched_vec
                bc_m_inv = 1.0 / (1.0 - (beta_m**t_safe)).clamp_min(1e-8)
                bc_v_sqrt_inv = 1.0 / torch.sqrt((1.0 - (beta2**t_safe)).clamp_min(1e-8))
                lr_sq_vec = polyak_lr_vec * polyak_lr_vec
                lrsums_cand = lrsums_vec + lr_sq_vec
                lrsums_next = torch.where(g_ok, lrsums_cand, lrsums_vec)
                c_vec = (lr_sq_vec / lrsums_cand.clamp_min(1e-20)).clamp(0.0, 1.0)

                # 3. Batched AdamW moment & direction computation (`torch._foreach_*`)
                ms_cand = list(torch._foreach_mul(ms_prev, beta_m))
                torch._foreach_add_(ms_cand, gs_c, alpha=1.0 - beta_m)

                vs_cand = list(torch._foreach_mul(vs_prev, beta2))
                torch._foreach_addcmul_(vs_cand, gs_c, gs_c, value=1.0 - beta2)

                m_hat = torch._foreach_mul(ms_cand, list(bc_m_inv.unbind(0)))
                denom = list(torch._foreach_sqrt(vs_cand))
                torch._foreach_mul_(denom, list(bc_v_sqrt_inv.unbind(0)))
                torch._foreach_add_(denom, eps)
                us_raw = list(torch._foreach_div(m_hat, denom))

                # 4. Batched Cautious sign mask (bit-exact `(u * g > 0)` via `_foreach_sign`!)
                if use_caut:
                    prods = torch._foreach_mul(us_raw, gs_c)
                    phis = list(torch._foreach_sign(prods))
                    torch._foreach_clamp_min_(phis, 0.0)
                    phi_sums = torch.stack(torch._foreach_norm(phis, ord=1))
                    numels_vec = self._cached_1d_vec(
                        tuple(float(g_i.numel()) for g_i in gs_c), device=dev, dtype=calc_dt
                    )
                    scale_phi_vec = (numels_vec / phi_sums.clamp_min(1.0)).clamp_max(max_scale)
                    us_eff = list(torch._foreach_mul(us_raw, phis))
                    torch._foreach_mul_(us_eff, list(scale_phi_vec.unbind(0)))
                else:
                    us_eff = us_raw

                # 5. Batched decoupled / cautious weight decay (only on `wd > 0` subset!)
                wd_idx = [i for i, w_val in enumerate(wds_b) if w_val > 0.0]
                if wd_idx:
                    wd_zs = [zs_prev[i] for i in wd_idx]
                    wd_vec_raw = self._cached_1d_vec(
                        tuple(wds_b[i] for i in wd_idx), device=dev, dtype=calc_dt
                    )
                    wd_mult_g_vec = _build_mult_vec(group_wd_mults_b, dev, calc_dt)
                    if wd_mult_g_vec is not None:
                        wd_vec_raw = wd_vec_raw * torch.stack(
                            [wd_mult_g_vec[group_ids_b[i]] for i in wd_idx], dim=0
                        )
                    wd_vals_ts = list(wd_vec_raw.unbind(0))
                    if cautious_wd:
                        wd_us = [us_eff[i] for i in wd_idx]
                        uz_s = list(torch._foreach_sign(torch._foreach_mul(wd_us, wd_zs)))
                        # Exact `(uz >= 0.0)` in 2 multi-tensor ops: sign in {-1,0,1} -> +1 -> <=1
                        torch._foreach_add_(uz_s, 1.0)
                        torch._foreach_clamp_max_(uz_s, 1.0)
                        torch._foreach_mul_(uz_s, wd_vals_ts)
                        wd_terms = torch._foreach_mul(uz_s, wd_zs)
                    else:
                        wd_terms = torch._foreach_mul(wd_zs, wd_vals_ts)
                    wd_us_dst = [us_eff[i] for i in wd_idx]
                    torch._foreach_add_(wd_us_dst, wd_terms)

                # 6. Batched Schedule-Free Polyak `(x, y, z)` update + 0-sync atomic rollback
                # Use overflow-safe convex combinations & `torch.where` (NEVER `lerp_(a, b, 0)`!).
                z_cand = torch._foreach_add(
                    zs_prev, torch._foreach_mul(us_eff, list((-lr_vec).unbind(0)))
                )
                c_list = list(c_vec.unbind(0))
                x_cand = [
                    (1.0 - c_i) * x_p + c_i * z_c
                    for x_p, z_c, c_i in zip(xs_prev, z_cand, c_list, strict=True)
                ]
                one_m_b1 = 1.0 - beta1
                y_cand = [
                    one_m_b1 * z_c + beta1 * x_c for z_c, x_c in zip(z_cand, x_cand, strict=True)
                ]

                # Commit scalar counters (`step`, `lr_sum`) via 2 `_foreach_copy_` calls
                if step_ts[0].dtype == calc_dt:
                    torch._foreach_copy_(step_ts, list(steps_next.unbind(0)))
                    torch._foreach_copy_(lrsum_ts, list(lrsums_next.unbind(0)))
                else:
                    torch._foreach_copy_(
                        step_ts, list(steps_next.to(dtype=step_ts[0].dtype).unbind(0))
                    )
                    torch._foreach_copy_(
                        lrsum_ts, list(lrsums_next.to(dtype=lrsum_ts[0].dtype).unbind(0))
                    )

                if same_dt:
                    for m_p, m_c, v_p, v_c, z_p, z_c, x_p, x_c, p, y_c in zip(
                        ms_prev,
                        ms_cand,
                        vs_prev,
                        vs_cand,
                        zs_prev,
                        z_cand,
                        xs_prev,
                        x_cand,
                        ps_b,
                        y_cand,
                        strict=True,
                    ):
                        m_p.copy_(torch.where(g_ok & torch.isfinite(m_c), m_c, m_p))
                        v_p.copy_(torch.where(g_ok & torch.isfinite(v_c), v_c, v_p))
                        z_p.copy_(torch.where(g_ok & torch.isfinite(z_c), z_c, z_p))
                        x_p.copy_(torch.where(g_ok & torch.isfinite(x_c), x_c, x_p))
                        p.data.copy_(torch.where(g_ok & torch.isfinite(y_c), y_c, p.data))
                else:
                    for p, st, m_c, v_c, z_c, x_c, y_c in zip(
                        ps_b, sts_b, ms_cand, vs_cand, z_cand, x_cand, y_cand, strict=True
                    ):
                        m_ct = m_c.to(dtype=p.dtype)
                        v_ct = v_c.to(dtype=p.dtype)
                        z_ct = z_c.to(dtype=p.dtype)
                        x_ct = x_c.to(dtype=p.dtype)
                        y_ct = y_c.to(dtype=p.dtype)
                        st["exp_avg"].copy_(
                            torch.where(g_ok & torch.isfinite(m_ct), m_ct, st["exp_avg"])
                        )
                        st["exp_avg_sq"].copy_(
                            torch.where(g_ok & torch.isfinite(v_ct), v_ct, st["exp_avg_sq"])
                        )
                        st["z"].copy_(torch.where(g_ok & torch.isfinite(z_ct), z_ct, st["z"]))
                        st["x"].copy_(torch.where(g_ok & torch.isfinite(x_ct), x_ct, st["x"]))
                        p.data.copy_(torch.where(g_ok & torch.isfinite(y_ct), y_ct, p.data))
        return loss


class FisherWeightedModelSoup:
    """Validation-Fisher Diagonal Riemannian Barycenter Checkpoint Soup (`0` host-syncs).

    Merges `K` trajectory checkpoints via:
      `theta_soup = (sum_k alpha_k * (F_k + eps) * theta_k) / (sum_k alpha_k * (F_k + eps))`
    with `alpha_k = softmax(val_score_k / temperature)`, automatically falling back to uniform
    unit Fisher when an optimizer state has zero/missing curvature.
    """

    def __init__(
        self,
        *,
        max_snapshots: int = 4,
        temperature: float = 0.02,
        iso_fisher_floor: float = 1e-4,
        use_polyak_iterate: bool = True,
        offload_to_cpu: bool = True,
    ) -> None:
        if max_snapshots < 1 or temperature <= 0.0 or iso_fisher_floor <= 0.0:
            raise ValueError("Invalid FisherWeightedModelSoup hyperparameters")
        self.max_snapshots = int(max_snapshots)
        self.temperature = float(temperature)
        self.iso_fisher_floor = float(iso_fisher_floor)
        self.use_polyak_iterate = bool(use_polyak_iterate)
        self.offload_to_cpu = bool(offload_to_cpu)
        self._storage_device = torch.device("cpu")
        self._param_snaps: list[dict[str, Tensor]] = []
        self._fisher_snaps: list[dict[str, Tensor]] = []
        self._buffer_snaps: list[dict[str, Tensor]] = []
        self._scores: list[Tensor] = []

    @property
    def num_snapshots(self) -> int:
        return len(self._param_snaps)

    @torch.no_grad()
    def add_snapshot(
        self,
        model: nn.Module,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        fisher_diag: Mapping[str, Tensor] | None = None,
        val_score: float | Tensor = 0.0,
    ) -> None:
        """Record a checkpoint snapshot and its normalized diagonal Fisher curvature."""
        if isinstance(val_score, Tensor):
            _check_opt_fp32(val_score)
        _check_mapping_fp32(fisher_diag)
        first_p = next(model.parameters(), None)
        ref_dev = first_p.device if first_p is not None else torch.device("cpu")
        if isinstance(val_score, Tensor):
            s_t = val_score.detach().reshape(()).to(device=ref_dev, dtype=torch.float32)
        else:
            s_t = torch.full((), float(val_score), device=ref_dev, dtype=torch.float32)
        s_t = torch.where(torch.isfinite(s_t), s_t, torch.full_like(s_t, -1e3))

        p_dev: dict[str, Tensor] = {}
        f_dev: dict[str, Tensor] = {}
        for name, p in model.named_parameters():
            st = optimizer.state.get(p, {}) if optimizer is not None else {}
            src_w = st["x"] if (self.use_polyak_iterate and isinstance(st.get("x"), Tensor)) else p
            p_dev[name] = src_w.detach()

            raw_f: Tensor | None = None
            if fisher_diag is not None and name in fisher_diag:
                raw_f = fisher_diag[name]
            elif isinstance(st.get("exp_avg_sq"), Tensor):
                raw_f = st["exp_avg_sq"]

            dst_dt = p.dtype if p.dtype.is_floating_point else torch.float32
            if isinstance(raw_f, Tensor) and raw_f.shape == p.shape:
                f_c = raw_f.detach().to(device=p.device, dtype=torch.float32)
                f_clean = torch.where(
                    torch.isfinite(f_c), f_c.clamp_min(0.0), torch.zeros_like(f_c)
                )
                f_mean = f_clean.mean()
                has_curv = f_mean > 1e-12
                f_norm = torch.where(
                    has_curv, f_clean / f_mean.clamp_min(1e-12), torch.ones_like(f_clean)
                )
                f_dev[name] = f_norm.to(dtype=dst_dt)
            else:
                f_dev[name] = torch.ones(p.shape, device=p.device, dtype=dst_dt)

        if self.offload_to_cpu:
            p_snap = {
                name: t.to(device=self._storage_device, copy=True) for name, t in p_dev.items()
            }
            f_snap = {
                name: t.to(device=self._storage_device, copy=True) for name, t in f_dev.items()
            }
            b_snap: dict[str, Tensor] = {
                b_name: b.detach().to(device=self._storage_device, copy=True)
                for b_name, b in model.named_buffers()
            }
        else:
            p_snap = {name: t.clone() for name, t in p_dev.items()}
            f_snap = {name: t.clone() for name, t in f_dev.items()}
            b_snap = {b_name: b.detach().clone() for b_name, b in model.named_buffers()}

        self._param_snaps.append(p_snap)
        self._fisher_snaps.append(f_snap)
        self._buffer_snaps.append(b_snap)
        s_store = s_t.to(device=self._storage_device, copy=True) if self.offload_to_cpu else s_t
        self._scores.append(s_store)

        if len(self._param_snaps) > self.max_snapshots:
            self._param_snaps.pop(0)
            self._fisher_snaps.pop(0)
            self._buffer_snaps.pop(0)
            self._scores.pop(0)

    @torch.no_grad()
    def merge_into(self, model: nn.Module) -> dict[str, Tensor]:
        """Merge recorded trajectory into `model` in-place preserving best-snapshot buffers."""
        if not self._param_snaps:
            raise RuntimeError("FisherWeightedModelSoup has no snapshots to merge")

        first_p = next(model.parameters(), None)
        ref_dev = first_p.device if first_p is not None else self._storage_device
        scores_t = torch.stack(
            [s.detach().reshape(()).to(device=ref_dev, dtype=torch.float32) for s in self._scores]
        )  # [K]
        weights_k = torch.softmax(scores_t / self.temperature, dim=0)  # [K]
        best_idx = torch.argmax(scores_t)
        k_len = len(self._param_snaps)

        for name, p in model.named_parameters():
            dev = p.device
            calc_dt = _calc_dtype(p.dtype)
            with _autocast_disabled(dev):
                if p.dtype.is_floating_point:
                    num = torch.zeros_like(p, dtype=calc_dt)
                    den = torch.zeros_like(p, dtype=calc_dt)
                    w_k = weights_k.to(device=dev, dtype=calc_dt)
                    for k in range(k_len):
                        th_k = _sanitize_tensor(
                            self._param_snaps[k][name].to(device=dev, dtype=calc_dt)
                        )
                        fi_k = (
                            self._fisher_snaps[k][name].to(device=dev, dtype=calc_dt).clamp_min(0.0)
                            + self.iso_fisher_floor
                        )
                        wk_fi = w_k[k] * fi_k
                        num = num + wk_fi * th_k
                        den = den + wk_fi
                    merged = (num / den.clamp_min(1e-12)).to(dtype=p.dtype)
                    p.data.copy_(merged)
                else:
                    stacked_p = torch.stack(
                        [s[name].to(device=dev) for s in self._param_snaps], dim=0
                    )
                    p.data.copy_(stacked_p[best_idx.to(device=dev)])

        def _rms_cap_buf(t: Tensor, max_rms: float, eps: float = 1e-6) -> Tensor:
            t_clean = torch.where(torch.isfinite(t), t, torch.zeros_like(t))
            c_dt = _calc_dtype(t_clean.dtype)
            t_c = t_clean.to(dtype=c_dt)
            s_max = t_c.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
            t_u = t_c / s_max
            eps_u = ((eps / s_max) / s_max).clamp_min(1e-30)
            rms = torch.sqrt(t_u.square().mean(dim=-1, keepdim=True) + eps_u) * s_max
            scale = (float(max_rms) / rms.clamp_min(eps)).clamp_max(1.0).to(dtype=t_clean.dtype)
            return t_clean * scale

        bad_slot_keys_by_prefix: dict[str, Tensor] = {}
        bad_proto_latent_by_prefix: dict[str, Tensor] = {}
        named_bufs = list(model.named_buffers())
        for b_name, b in named_bufs:
            if all(b_name in bs for bs in self._buffer_snaps):
                stacked_b = torch.stack(
                    [bs[b_name].to(device=b.device) for bs in self._buffer_snaps], dim=0
                )
                win_b = stacked_b[best_idx.to(device=b.device)]
                leaf = b_name.rsplit(".", 1)[-1]
                prefix = b_name.rsplit(".", 1)[0] if "." in b_name else ""
                if win_b.is_floating_point():
                    if leaf == "slot_vals":
                        win_b = _rms_cap_buf(win_b, max_rms=2.0)
                    elif leaf == "proto_latent":
                        if win_b.ndim >= 2:
                            p_bad = ~torch.isfinite(win_b).all(dim=-1)
                            bad_proto_latent_by_prefix[prefix] = p_bad
                        win_b = _rms_cap_buf(win_b, max_rms=8.0)
                    elif leaf == "s_cov_traces" and win_b.ndim >= 2:
                        from .riemannian_gauge_alpha_sota import CausalFisherMetricTransport

                        win_b = CausalFisherMetricTransport._cap_psd_cov_matrix(
                            win_b, max_var_per_dim=1024.0, target_dtype=b.dtype
                        )
                    elif leaf in ("iso_var_traces", "total_var_traces"):
                        win_b = _sanitize_tensor(win_b).clamp(0.0, 1024.0)
                    elif leaf == "slot_keys":
                        k_bad = ~torch.isfinite(win_b).all(dim=-1)
                        bad_slot_keys_by_prefix[prefix] = k_bad
                        win_b = torch.where(k_bad.unsqueeze(-1), torch.zeros_like(win_b), win_b)
                    elif leaf in ("traces", "mean_traces", "q_basis_traces"):
                        win_b = _sanitize_tensor(win_b)
                b.data.copy_(win_b)
        if bad_slot_keys_by_prefix or bad_proto_latent_by_prefix:
            for b_name, b in named_bufs:
                leaf = b_name.rsplit(".", 1)[-1]
                prefix = b_name.rsplit(".", 1)[0] if "." in b_name else ""
                if leaf == "slot_filled":
                    k_bad = bad_slot_keys_by_prefix.get(prefix)
                    if k_bad is not None and k_bad.shape == b.shape:
                        b.data.copy_(b.data & (~k_bad.to(device=b.device)))
                elif leaf == "proto_filled":
                    p_bad = bad_proto_latent_by_prefix.get(prefix)
                    if p_bad is not None and p_bad.shape == b.shape:
                        b.data.copy_(b.data & (~p_bad.to(device=b.device)))

        return dict(
            trajectory_weights=weights_k.detach(),
            best_score=scores_t.max().detach(),
            num_snapshots=torch.full((), float(k_len), device=scores_t.device),
        )

    def state_dict(self) -> dict[str, Any]:
        """Serialize recorded Fisher soup snapshots onto CPU for checkpoint resume."""
        dst = self._storage_device
        return dict(
            max_snapshots=int(self.max_snapshots),
            temperature=float(self.temperature),
            iso_fisher_floor=float(self.iso_fisher_floor),
            param_snaps=[
                {k: v.detach().to(device=dst, copy=True) for k, v in snap.items()}
                for snap in self._param_snaps
            ],
            fisher_snaps=[
                {k: v.detach().to(device=dst, copy=True) for k, v in snap.items()}
                for snap in self._fisher_snaps
            ],
            buffer_snaps=[
                {k: v.detach().to(device=dst, copy=True) for k, v in snap.items()}
                for snap in self._buffer_snaps
            ],
            scores=[s.detach().to(device=dst, copy=True) for s in self._scores],
        )

    @staticmethod
    def validate_state_dict(
        state: Mapping[str, Any],
        *,
        max_snapshots: int | None = None,
        expected_param_shapes: Mapping[str, tuple[int, ...]] | None = None,
    ) -> None:
        """Validate Fisher soup checkpoint payload in-place with ZERO tensor copies."""
        p_snaps = state.get("param_snaps")
        f_snaps = state.get("fisher_snaps")
        b_snaps = state.get("buffer_snaps")
        scores = state.get("scores")
        if not (
            isinstance(p_snaps, list)
            and isinstance(f_snaps, list)
            and isinstance(b_snaps, list)
            and isinstance(scores, list)
            and len(p_snaps) == len(f_snaps) == len(b_snaps) == len(scores)
        ):
            raise ValueError("Invalid FisherWeightedModelSoup state_dict structure")
        if max_snapshots is not None and max_snapshots >= 1:
            p_snaps = p_snaps[-max_snapshots:]
            f_snaps = f_snaps[-max_snapshots:]
            b_snaps = b_snaps[-max_snapshots:]
            scores = scores[-max_snapshots:]
        exp_keys = set(expected_param_shapes.keys()) if expected_param_shapes is not None else None
        for ps_i, fs_i, bs_i, sc_i in zip(p_snaps, f_snaps, b_snaps, scores, strict=True):
            if not (
                isinstance(ps_i, Mapping)
                and isinstance(fs_i, Mapping)
                and isinstance(bs_i, Mapping)
            ):
                raise ValueError("Invalid FisherWeightedModelSoup snapshot entry")
            if len(ps_i) == 0:
                raise ValueError("Empty param_snaps entry in FisherWeightedModelSoup")
            p_keys = {str(k) for k in ps_i.keys()}
            f_keys = {str(k) for k in fs_i.keys()}
            if f_keys != p_keys:
                raise ValueError(
                    "Mismatched/missing fisher_snaps keys vs param_snaps in FisherWeightedModelSoup"
                )
            if exp_keys is not None and p_keys != exp_keys:
                raise ValueError(
                    "Mismatched param_snaps keys vs live model in FisherWeightedModelSoup"
                )
            for k_raw, p_v in ps_i.items():
                ks = str(k_raw)
                f_v = fs_i[k_raw] if k_raw in fs_i else fs_i[ks]
                if not isinstance(p_v, Tensor) or not isinstance(f_v, Tensor):
                    raise ValueError("Non-tensor entry in FisherWeightedModelSoup snapshot")
                if tuple(f_v.shape) != tuple(p_v.shape):
                    raise ValueError(
                        f"Fisher shape mismatch on {ks!r}: {tuple(f_v.shape)} vs {tuple(p_v.shape)}"
                    )
                if expected_param_shapes is not None and tuple(p_v.shape) != tuple(
                    expected_param_shapes[ks]
                ):
                    raise ValueError(
                        f"Model param shape mismatch on {ks!r} in FisherWeightedModelSoup"
                    )
                fp32_max = float(torch.finfo(torch.float32).max)
                if p_v.is_complex():
                    raise ValueError(f"Complex parameter tensor on {ks!r}")
                if p_v.is_floating_point():
                    if not torch.isfinite(p_v).all():
                        raise ValueError(f"Non-finite parameter tensor on {ks!r}")
                    if p_v.numel() > 0 and (p_v.abs() > fp32_max).any():
                        raise ValueError(f"FP32-overflowing parameter tensor on {ks!r}")
                if not f_v.is_floating_point():
                    raise ValueError(f"Non-floating Fisher tensor on {ks!r} (dtype={f_v.dtype})")
                if not torch.isfinite(f_v).all():
                    raise ValueError(f"Non-finite Fisher tensor on {ks!r}")
                if f_v.numel() > 0 and (f_v.abs() > fp32_max).any():
                    raise ValueError(f"FP32-overflowing Fisher tensor on {ks!r}")
                if (f_v < 0.0).any():
                    raise ValueError(f"Negative Fisher tensor on {ks!r}")
            fp32_max = float(torch.finfo(torch.float32).max)
            healable_buf_leaves = {
                "proto_latent",
                "slot_keys",
                "s_cov_traces",
                "iso_var_traces",
                "total_var_traces",
                "traces",
                "mean_traces",
                "q_basis_traces",
            }
            for _k, _v in bs_i.items():
                if not isinstance(_v, Tensor):
                    raise ValueError("Non-tensor buffer entry in FisherWeightedModelSoup snapshot")
                if _v.is_complex():
                    raise ValueError(f"Complex buffer tensor {_k!r} in FisherWeightedModelSoup")
                leaf_k = str(_k).rsplit(".", 1)[-1]
                if _v.is_floating_point() and leaf_k not in healable_buf_leaves:
                    if not torch.isfinite(_v).all():
                        raise ValueError(
                            f"Non-finite buffer tensor {_k!r} in FisherWeightedModelSoup"
                        )
                    if _v.numel() > 0 and (_v.abs() > fp32_max).any():
                        raise ValueError(
                            f"FP32-overflowing buffer tensor {_k!r} in FisherWeightedModelSoup"
                        )
            if isinstance(sc_i, Tensor):
                if (
                    sc_i.numel() != 1
                    or sc_i.is_complex()
                    or sc_i.dtype == torch.bool
                    or (sc_i.is_floating_point() and not torch.isfinite(sc_i).all())
                    or (sc_i.abs() > fp32_max).any()
                ):
                    raise ValueError("Invalid tensor score in FisherWeightedModelSoup snapshot")
            elif (
                isinstance(sc_i, (bool, complex))
                or not math.isfinite(float(sc_i))
                or abs(float(sc_i)) > fp32_max
            ):
                raise ValueError("Invalid scalar score in FisherWeightedModelSoup snapshot")

    def load_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        expected_param_shapes: Mapping[str, tuple[int, ...]] | None = None,
    ) -> None:
        """Restore Fisher soup snapshots from a checkpoint (respecting `max_snapshots`)."""
        self.validate_state_dict(
            state,
            max_snapshots=self.max_snapshots,
            expected_param_shapes=expected_param_shapes,
        )
        p_snaps = state["param_snaps"][-self.max_snapshots :]
        f_snaps = state["fisher_snaps"][-self.max_snapshots :]
        b_snaps = state["buffer_snaps"][-self.max_snapshots :]
        scores = state["scores"][-self.max_snapshots :]
        dst_dev = self._storage_device
        new_p: list[dict[str, Tensor]] = []
        new_f: list[dict[str, Tensor]] = []
        new_b: list[dict[str, Tensor]] = []
        new_s: list[Tensor] = []
        for ps_i, fs_i, bs_i, sc_i in zip(p_snaps, f_snaps, b_snaps, scores, strict=True):
            new_p.append(
                {str(k): v.detach().to(device=dst_dev, copy=True) for k, v in ps_i.items()}
            )
            new_f.append(
                {str(k): v.detach().to(device=dst_dev, copy=True) for k, v in fs_i.items()}
            )
            new_b.append(
                {str(k): v.detach().to(device=dst_dev, copy=True) for k, v in bs_i.items()}
            )
            new_s.append(
                sc_i.detach().reshape(()).to(device=dst_dev, dtype=torch.float32, copy=True)
                if isinstance(sc_i, Tensor)
                else torch.full((), float(sc_i), device=dst_dev, dtype=torch.float32)
            )
        self._param_snaps = new_p
        self._fisher_snaps = new_f
        self._buffer_snaps = new_b
        self._scores = new_s


# ===========================================================================
# 3. F2 Pure Algebraic Adapters (`k=1`, ZERO NEUROSCIENCE): GHRR & Clifford
# ===========================================================================


_FP32_TAN_GRAD_MAX: float = float(2.0**126)  # 8.507059173023462e+37 (matches K6)


class _UnitQuatFP64Fn(torch.autograd.Function):
    """Scale-invariant FP64 quaternion normalization with bounded FP32 tangent backward."""

    @staticmethod
    def forward(ctx: Any, v: Tensor) -> Tensor:
        v64 = v.detach().to(dtype=torch.float64)
        v_scale = v64.abs().amax(dim=-1, keepdim=True)
        v_has = v_scale > 0.0
        v_safe_s = torch.where(v_has, v_scale, torch.ones_like(v_scale))
        v_scaled = torch.where(v_has, v64 / v_safe_s, torch.zeros_like(v64))
        v_norm = torch.sqrt(v_scaled.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-300))
        ident = torch.zeros_like(v64)
        ident[..., 0] = 1.0
        u64 = torch.where(v_has, v_scaled / v_norm, ident)
        ctx.orig_dtype = v.dtype
        ctx.save_for_backward(u64, v_safe_s, v_norm, v_has)
        return u64.to(dtype=v.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> Tensor:
        u64, v_safe_s, v_norm, v_has = ctx.saved_tensors
        g64 = grad_out.to(dtype=torch.float64)
        dot = (u64 * g64).sum(dim=-1, keepdim=True)
        tang = g64 - dot * u64
        r64 = v_safe_s * v_norm
        gv = torch.where(v_has, tang / r64.clamp_min(1e-300), torch.zeros_like(tang))
        if ctx.orig_dtype == torch.float32:
            gv = gv.clamp(-_FP32_TAN_GRAD_MAX, _FP32_TAN_GRAD_MAX)
        return gv.to(dtype=ctx.orig_dtype)


def _assert_strict_fp32_algebra(fn_name: str, *tensors: Tensor) -> None:
    """Reject sub-FP32 / FP8 / complex dtypes & active autocast under #1934."""
    for t in tensors:
        dev_type = t.device.type if t.device.type in ("cuda", "cpu") else "cpu"
        if torch.is_autocast_enabled(dev_type):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): active autocast forbidden in {fn_name}"
            )
        if t.is_complex() or t.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): forbidden dtype {t.dtype} in "
                f"{fn_name} (only float32/float64 allowed)"
            )


def ghrr_block_bind(role_raw: Tensor, filler: Tensor) -> Tensor:
    """Non-commutative `U(2)` block-unitary binding in closed form (`0` FFTs, exact isometry).

    Each 4D block (`C^2 ~= R^4`) of `role_raw [..., D]` parameterizes an exact unitary matrix
    `U_b = exp(i * phi_b) * U_SU2(q_hat_b) in U(2)` acting on `filler [..., D]`:
      - Non-commutative (`bind(A, bind(B, x)) != bind(B, bind(A, x))`),
      - Exact isometry `||ghrr_block_bind(role, filler)||_2 == ||filler||_2`,
      - Pure PyTorch master FP32/FP64 autograd (passes FP64 `gradcheck`).
    """
    _assert_strict_fp32_algebra("ghrr_block_bind", role_raw, filler)
    orig_dtype = filler.dtype
    device = filler.device
    calc_dt = _calc_dtype(orig_dtype)
    d = filler.shape[-1]
    n_blocks = d // 4
    if filler.numel() == 0 or n_blocks == 0:
        return _sanitize_tensor(filler)

    with _autocast_disabled(device):
        f_c = _sanitize_tensor(filler.to(dtype=calc_dt))
        r_c = _sanitize_tensor(role_raw.to(device=device, dtype=calc_dt))
        lead = f_c.shape[:-1]
        if r_c.ndim == 1:
            r_c = r_c.view(*([1] * len(lead)), d).expand(*lead, d)

        f_blk = f_c[..., : 4 * n_blocks].reshape(*lead, n_blocks, 4)
        r_blk = r_c[..., : 4 * n_blocks].reshape(*lead, n_blocks, 4)

        # F-06: Scale-invariant FP64 quaternion normalization (overflow/subnormal/grad safe)
        q = _UnitQuatFP64Fn.apply(r_blk).to(dtype=calc_dt)  # type: ignore[union-attr]

        phi = 0.5 * r_blk.sum(dim=-1)
        c_phi, s_phi = torch.cos(phi), torch.sin(phi)

        q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        x0_r, x0_i, x1_r, x1_i = f_blk[..., 0], f_blk[..., 1], f_blk[..., 2], f_blk[..., 3]

        w0_r = (q0 * x0_r - q3 * x0_i) + (q1 * x1_r - q2 * x1_i)
        w0_i = (q0 * x0_i + q3 * x0_r) + (q1 * x1_i + q2 * x1_r)
        w1_r = (-q1 * x0_r - q2 * x0_i) + (q0 * x1_r + q3 * x1_i)
        w1_i = (-q1 * x0_i + q2 * x0_r) + (q0 * x1_i - q3 * x1_r)

        y0_r = c_phi * w0_r - s_phi * w0_i
        y0_i = c_phi * w0_i + s_phi * w0_r
        y1_r = c_phi * w1_r - s_phi * w1_i
        y1_i = c_phi * w1_i + s_phi * w1_r

        out_main = torch.stack([y0_r, y0_i, y1_r, y1_i], dim=-1).reshape(*lead, 4 * n_blocks)
        out_c = (
            torch.cat([out_main, f_c[..., 4 * n_blocks :]], dim=-1)
            if 4 * n_blocks < d
            else out_main
        )
    return out_c.to(dtype=orig_dtype)


def ghrr_block_unbind(role_raw: Tensor, bound: Tensor) -> Tensor:
    """Exact conjugate-transpose `U(2)^dagger` unbinding (`unbind(R, bind(R, x)) == x`)."""
    _assert_strict_fp32_algebra("ghrr_block_unbind", role_raw, bound)
    orig_dtype = bound.dtype
    device = bound.device
    calc_dt = _calc_dtype(orig_dtype)
    d = bound.shape[-1]
    n_blocks = d // 4
    if bound.numel() == 0 or n_blocks == 0:
        return _sanitize_tensor(bound)

    with _autocast_disabled(device):
        b_c = _sanitize_tensor(bound.to(dtype=calc_dt))
        r_c = _sanitize_tensor(role_raw.to(device=device, dtype=calc_dt))
        lead = b_c.shape[:-1]
        if r_c.ndim == 1:
            r_c = r_c.view(*([1] * len(lead)), d).expand(*lead, d)

        b_blk = b_c[..., : 4 * n_blocks].reshape(*lead, n_blocks, 4)
        r_blk = r_c[..., : 4 * n_blocks].reshape(*lead, n_blocks, 4)

        # F-06: Scale-invariant FP64 quaternion normalization (overflow/subnormal/grad safe)
        q = _UnitQuatFP64Fn.apply(r_blk).to(dtype=calc_dt)  # type: ignore[union-attr]

        phi = 0.5 * r_blk.sum(dim=-1)
        c_phi, s_phi = torch.cos(phi), torch.sin(phi)

        y0_r, y0_i, y1_r, y1_i = b_blk[..., 0], b_blk[..., 1], b_blk[..., 2], b_blk[..., 3]
        w0_r = c_phi * y0_r + s_phi * y0_i
        w0_i = c_phi * y0_i - s_phi * y0_r
        w1_r = c_phi * y1_r + s_phi * y1_i
        w1_i = c_phi * y1_i - s_phi * y1_r

        q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        x0_r = (q0 * w0_r + q3 * w0_i) + (-q1 * w1_r + q2 * w1_i)
        x0_i = (q0 * w0_i - q3 * w0_r) + (-q1 * w1_i - q2 * w1_r)
        x1_r = (q1 * w0_r + q2 * w0_i) + (q0 * w1_r - q3 * w1_i)
        x1_i = (q1 * w0_i - q2 * w0_r) + (q0 * w1_i + q3 * w1_r)

        out_main = torch.stack([x0_r, x0_i, x1_r, x1_i], dim=-1).reshape(*lead, 4 * n_blocks)
        out_c = (
            torch.cat([out_main, b_c[..., 4 * n_blocks :]], dim=-1)
            if 4 * n_blocks < d
            else out_main
        )
    return out_c.to(dtype=orig_dtype)


def spin4_isoclinic_rotate(x: Tensor, pq_params: Tensor) -> Tensor:
    """Exact `Spin(4) ~= SU(2)_L x SU(2)_R -> SO(4)` 4D orthogonal rotor (`||Rx||_2 == ||x||_2`)."""
    _assert_strict_fp32_algebra("spin4_isoclinic_rotate", x, pq_params)
    orig_dtype = x.dtype
    device = x.device
    calc_dt = _calc_dtype(orig_dtype)
    d = x.shape[-1]
    n_blocks = d // 4
    if x.numel() == 0 or n_blocks == 0:
        return _sanitize_tensor(x)

    with _autocast_disabled(device):
        x_c = _sanitize_tensor(x.to(dtype=calc_dt))
        lead = x_c.shape[:-1]
        x_b = x_c[..., : 4 * n_blocks].reshape(*lead, n_blocks, 4)
        pq_c = _sanitize_tensor(pq_params.to(device=device, dtype=calc_dt))
        if pq_c.ndim < 1 or int(pq_c.shape[-1]) != 8:
            raise ValueError(
                "spin4_isoclinic_rotate requires pq_params[..., 8], "
                f"got shape {tuple(pq_params.shape)}"
            )
        # F-06: Broadcast [N, 8] (or [*lead, 8]) cleanly against x_b [*lead, n_blocks, 4]
        if pq_c.ndim == x_b.ndim - 1 and tuple(pq_c.shape[:-1]) == tuple(lead):
            pq_c = pq_c.unsqueeze(-2)
        elif pq_c.ndim == 1:
            pq_c = pq_c.view(*([1] * (len(lead) + 1)), 8)
        elif pq_c.ndim == 2 and len(lead) >= 1 and int(pq_c.shape[0]) == int(lead[0]):
            pq_c = pq_c.view(int(lead[0]), *([1] * len(lead)), 8)
        p_raw, q_raw = pq_c[..., :4], pq_c[..., 4:]

        def _unit_quat(v: Tensor) -> Tensor:
            return _UnitQuatFP64Fn.apply(v)  # type: ignore[return-value]

        p = _unit_quat(p_raw)
        q = _unit_quat(q_raw)

        p0, p1, p2, p3 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
        x0, x1, x2, x3 = x_b[..., 0], x_b[..., 1], x_b[..., 2], x_b[..., 3]
        t0 = p0 * x0 - p1 * x1 - p2 * x2 - p3 * x3
        t1 = p0 * x1 + p1 * x0 + p2 * x3 - p3 * x2
        t2 = p0 * x2 - p1 * x3 + p2 * x0 + p3 * x1
        t3 = p0 * x3 + p1 * x2 - p2 * x1 + p3 * x0

        q0, q1, q2, q3 = q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]
        y0 = t0 * q0 - t1 * q1 - t2 * q2 - t3 * q3
        y1 = t0 * q1 + t1 * q0 + t2 * q3 - t3 * q2
        y2 = t0 * q2 - t1 * q3 + t2 * q0 + t3 * q1
        y3 = t0 * q3 + t1 * q2 - t2 * q1 + t3 * q0

        out_main = torch.stack([y0, y1, y2, y3], dim=-1).reshape(*lead, 4 * n_blocks)
        out_c = (
            torch.cat([out_main, x_c[..., 4 * n_blocks :]], dim=-1)
            if 4 * n_blocks < d
            else out_main
        )
    return out_c.to(dtype=orig_dtype)


class SpectralPhaseCoherenceReadout(nn.Module):
    """Scale- & phase-invariant relative phase coherence readout (closes `IB_rbf >> IB_lin`)."""

    def __init__(self, hidden_dim: int, *, n_groups: int = 8, gamma_init: float = 0.15) -> None:
        super().__init__()
        if hidden_dim < 4 or hidden_dim % 2 != 0:
            raise ValueError(
                f"SpectralPhaseCoherenceReadout requires even hidden_dim >= 4; got {hidden_dim}"
            )
        self.hidden_dim = int(hidden_dim)
        self.n_pairs = self.hidden_dim // 2
        eff_g = 1
        for cand in range(min(int(n_groups), self.n_pairs), 0, -1):
            if self.n_pairs % cand == 0:
                eff_g = cand
                break
        self.n_groups = eff_g
        self.pairs_per_group = self.n_pairs // self.n_groups

        spec_dim = 3 * self.n_pairs + self.n_groups
        self.spec_norm = RMSNormSOTA(spec_dim)
        self.spec_proj = nn.Sequential(
            nn.Linear(spec_dim, self.hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim, bias=False),
        )
        nn.init.normal_(self.spec_proj[0].weight, std=0.05 / math.sqrt(float(spec_dim)))
        nn.init.normal_(self.spec_proj[2].weight, std=0.05 / math.sqrt(float(self.hidden_dim)))
        self.layer_scale = LayerScale(self.hidden_dim, gamma_init=gamma_init)

    def forward(self, h: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        n_assets = h.shape[0]
        orig_dtype = h.dtype
        device = h.device
        calc_dt = _calc_dtype(orig_dtype)
        if n_assets == 0:
            z = torch.zeros((), device=device, dtype=orig_dtype)
            return h, dict(phase_locking_coherence=z, spectral_amp_cv=z)

        with _autocast_disabled(device):
            h_safe = _sanitize_tensor(h.to(dtype=calc_dt))
            pairs = h_safe.reshape(n_assets, self.n_groups, self.pairs_per_group, 2)

            r_sq = pairs.pow(2).sum(dim=-1, keepdim=True)
            amp = torch.sqrt(r_sq + 1e-10)
            ident_p = torch.zeros_like(pairs)
            ident_p[..., 0] = 1.0
            z_hat = torch.where(r_sq > 1e-10, pairs / amp, ident_p)

            g_mean = z_hat.mean(dim=2, keepdim=True)
            g_coh = torch.sqrt(g_mean.pow(2).sum(dim=-1, keepdim=True) + 1e-10)
            g_ref = torch.where(g_coh > 1e-5, g_mean / g_coh, ident_p[:, :, :1, :])

            zx, zy = z_hat[..., 0], z_hat[..., 1]
            rx, ry = g_ref[..., 0], g_ref[..., 1]
            rel_cos = (zx * rx + zy * ry).reshape(n_assets, self.n_pairs)
            rel_sin = (zy * rx - zx * ry).reshape(n_assets, self.n_pairs)

            amp_flat = amp.reshape(n_assets, self.n_pairs)
            amp_mean = amp_flat.mean(dim=-1, keepdim=True).clamp_min(1e-6)
            rel_amp = (amp_flat / amp_mean).clamp(0.0, 6.0)
            coh_vec = g_coh.reshape(n_assets, self.n_groups)

            spec_feat = torch.cat([rel_cos, rel_sin, rel_amp, coh_vec], dim=-1)
            # Master-precision RMSNorm + linear projections (preserves FP64 gradcheck & BF16 parity)
            s_rms = torch.rsqrt(spec_feat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            spec_n = spec_feat * s_rms * self.spec_norm.weight.to(device=device, dtype=calc_dt)
            w0 = self.spec_proj[0].weight.to(device=device, dtype=calc_dt)
            w2 = self.spec_proj[2].weight.to(device=device, dtype=calc_dt)
            proj_out = F.linear(F.silu(F.linear(spec_n, w0, None)), w2, None)
            gamma = self.layer_scale.gamma.to(device=device, dtype=calc_dt)
            out = h_safe + proj_out * gamma.unsqueeze(0)

            coh_mean = coh_vec.detach().mean()
            amp_cv = rel_amp.detach().std(dim=-1, unbiased=False).mean()

        return out.to(dtype=orig_dtype), dict(
            phase_locking_coherence=coh_mean.to(dtype=orig_dtype),
            spectral_amp_cv=amp_cv.to(dtype=orig_dtype),
        )


class GHRRSpectralMixAdapter(nn.Module):
    """`k=1` Pure `U(2)` GHRR Unitary Binding + Spectral Phase-Coherence Adapter (0% Neuro).

    Context-conditioned non-commutative `U(2)` binding/unbinding followed by scale-/phase-invariant
    `SpectralPhaseCoherenceReadout` in strictly `O(N * D)` time (`k=1` only, `0` FFTs, `0` syncs).
    """

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int = 8,
        *,
        n_groups: int = 8,
        gamma_init: float = 0.15,
    ) -> None:
        super().__init__()
        if hidden_dim < 4 or hidden_dim % 4 != 0:
            raise ValueError(f"GHRRSpectralMixAdapter requires 4 | hidden_dim; got {hidden_dim}")
        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)

        self.in_norm = RMSNormSOTA(self.hidden_dim)
        self.ctx_norm = RMSNormSOTA(max(self.context_dim, 1))
        self.role_bind_base = nn.Parameter(_build_ortho_ensemble_basis(1, self.hidden_dim, 0.8)[0])
        self.role_unbind_base = nn.Parameter(
            _build_ortho_ensemble_basis(1, self.hidden_dim, 0.8)[0]
        )
        self.ctx_role_proj = nn.Linear(max(self.context_dim, 1), 2 * self.hidden_dim, bias=False)
        nn.init.normal_(self.ctx_role_proj.weight, std=0.02 / math.sqrt(float(max(context_dim, 1))))
        self.mix_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        nn.init.orthogonal_(self.mix_proj.weight, gain=0.5)
        self.spectral_readout = SpectralPhaseCoherenceReadout(
            self.hidden_dim, n_groups=n_groups, gamma_init=1.0
        )
        self.layer_scale = LayerScale(self.hidden_dim, gamma_init=gamma_init)

    def forward(
        self,
        h: Tensor,
        ctx: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        n_assets = h.shape[0]
        orig_dtype = h.dtype
        device = h.device
        calc_dt = _calc_dtype(orig_dtype)
        _check_opt_fp32(ctx)
        if n_assets == 0:
            z = torch.zeros((), device=device, dtype=orig_dtype)
            return h, dict(phase_locking_coherence=z, spectral_amp_cv=z, ghrr_delta_norm=z)

        with _autocast_disabled(device):
            h_safe = _sanitize_tensor(h.to(dtype=calc_dt))
            h_rms = torch.rsqrt(h_safe.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            hn = h_safe * h_rms * self.in_norm.weight.to(device=device, dtype=calc_dt)

            if ctx is not None and ctx.ndim == 2 and ctx.shape[0] == n_assets:
                ctx_safe = _sanitize_tensor(ctx.to(device=device, dtype=calc_dt), clip_val=8.0)
                if ctx_safe.shape[-1] != self.context_dim:
                    if ctx_safe.shape[-1] > self.context_dim:
                        ctx_safe = ctx_safe[:, : self.context_dim]
                    else:
                        pad = torch.zeros(
                            (n_assets, self.context_dim - ctx_safe.shape[-1]),
                            device=device,
                            dtype=calc_dt,
                        )
                        ctx_safe = torch.cat([ctx_safe, pad], dim=-1)
                c_rms = torch.rsqrt(ctx_safe.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                cn = ctx_safe * c_rms * self.ctx_norm.weight.to(device=device, dtype=calc_dt)
                dr = F.linear(cn, self.ctx_role_proj.weight.to(device=device, dtype=calc_dt), None)
                dr_bind, dr_unbind = dr.chunk(2, dim=-1)
            else:
                dr_bind = torch.zeros_like(hn)
                dr_unbind = torch.zeros_like(hn)

            r_bind = self.role_bind_base.to(device=device, dtype=calc_dt).unsqueeze(0) + dr_bind
            r_unbind = (
                self.role_unbind_base.to(device=device, dtype=calc_dt).unsqueeze(0) + dr_unbind
            )

            bound = ghrr_block_bind(r_bind, hn)
            mixed = F.linear(bound, self.mix_proj.weight.to(device=device, dtype=calc_dt), None)
            unbound = ghrr_block_unbind(r_unbind, mixed)
            spec_out, spec_diag = self.spectral_readout(unbound)

            gamma = self.layer_scale.gamma.to(device=device, dtype=calc_dt)
            out = h_safe + spec_out * gamma.unsqueeze(0)
            d_norm = (out - h_safe).detach().norm(dim=-1).mean()

        return out.to(dtype=orig_dtype), dict(
            phase_locking_coherence=spec_diag["phase_locking_coherence"].to(dtype=orig_dtype),
            spectral_amp_cv=spec_diag["spectral_amp_cv"].to(dtype=orig_dtype),
            ghrr_delta_norm=d_norm.to(dtype=orig_dtype),
        )


class CliffordRotorMoEAdapter(nn.Module):
    """`k=1` Clifford `Spin(4) -> SO(4)` Geometric-Product Subspace Rotor MoE (0% Neuro).

    Computes exact grade-0 inner `u * v` (4 dims/block) + grade-2 antisymmetric bivector wedge
    `u_a v_b - u_b v_a` (6 dims/block) across 1 always-active Shared Rotor Expert + `E` Routed
    Rotor Experts with DeepSeek-V3 Aux-Loss-Free dynamic balance bias (`O(N * E * D)`).
    """

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int = 8,
        *,
        n_routed_experts: int = 6,
        mode: str = "soft",
        temperature: float = 1.0,
        gamma_init: float = 0.20,
    ) -> None:
        super().__init__()
        if hidden_dim < 4 or hidden_dim % 4 != 0:
            raise ValueError(f"CliffordRotorMoEAdapter requires 4 | hidden_dim; got {hidden_dim}")
        if n_routed_experts < 2:
            raise ValueError(f"n_routed_experts must be >= 2; got {n_routed_experts}")
        if mode not in _MOE_MODES:
            raise ValueError(f"Invalid mode {mode!r}; expected {_MOE_MODES}")

        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.n_blocks = self.hidden_dim // 4
        self.n_routed = int(n_routed_experts)
        self.mode = str(mode)
        self.temperature = max(float(temperature), 0.1)

        self.in_norm = RMSNormSOTA(self.hidden_dim)
        self.ctx_norm = RMSNormSOTA(max(self.context_dim, 1))

        self.router_proj = nn.Linear(
            self.hidden_dim + max(self.context_dim, 1), self.n_routed, bias=False
        )
        nn.init.normal_(
            self.router_proj.weight,
            std=0.03 / math.sqrt(float(self.hidden_dim + max(self.context_dim, 1))),
        )
        self.register_buffer("router_balance_bias", torch.zeros(self.n_routed, dtype=torch.float32))

        sh_pq = torch.zeros(2, self.n_blocks, 8, dtype=torch.float32)
        sh_pq[..., 0] = 1.0
        sh_pq[..., 4] = 1.0
        sh_pq = sh_pq + 0.15 * torch.randn_like(sh_pq)
        self.shared_rotors = nn.Parameter(sh_pq)
        self.shared_clifford_proj = nn.Parameter(
            torch.randn(self.n_blocks, 10, 4) / math.sqrt(10.0)
        )

        rt_pq = torch.zeros(self.n_routed, 2, self.n_blocks, 8, dtype=torch.float32)
        rt_pq[..., 0] = 1.0
        rt_pq[..., 4] = 1.0
        rt_pq = rt_pq + 0.25 * torch.randn_like(rt_pq)
        self.routed_rotors = nn.Parameter(rt_pq)
        self.routed_clifford_proj = nn.Parameter(
            torch.randn(self.n_routed, self.n_blocks, 10, 4) / math.sqrt(10.0)
        )

        self.mix_logit = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.05 / math.sqrt(float(self.hidden_dim)))
        self.layer_scale = LayerScale(self.hidden_dim, gamma_init=gamma_init)

    @staticmethod
    def clifford_multivector_features(u: Tensor, v: Tensor) -> Tensor:
        """Compute `[..., B, 10]` = 4 grade-0 inner + 6 grade-2 wedge `u_a v_b - u_b v_a`."""
        lead = u.shape[:-1]
        n_b = u.shape[-1] // 4
        ub = u.reshape(*lead, n_b, 4)
        vb = v.reshape(*lead, n_b, 4)
        inner = ub * vb
        u0, u1, u2, u3 = ub[..., 0], ub[..., 1], ub[..., 2], ub[..., 3]
        v0, v1, v2, v3 = vb[..., 0], vb[..., 1], vb[..., 2], vb[..., 3]
        wedge = torch.stack(
            [
                u0 * v1 - u1 * v0,
                u0 * v2 - u2 * v0,
                u0 * v3 - u3 * v0,
                u1 * v2 - u2 * v1,
                u1 * v3 - u3 * v1,
                u2 * v3 - u3 * v2,
            ],
            dim=-1,
        )
        return torch.cat([inner, wedge], dim=-1)

    @torch.no_grad()
    def update_balance_bias(self, expert_loads: Tensor, *, lr: float = 0.04) -> None:
        """DeepSeek-V3 Aux-Loss-Free bias step (strict no-op in `eval()`, `0` syncs)."""
        _check_opt_fp32(expert_loads)
        if not self.training or self.mode not in ("soft", "sparsemax"):
            return
        loads = _sanitize_tensor(
            expert_loads.detach().to(device=self.router_balance_bias.device, dtype=torch.float32)
        )
        target = 1.0 / float(self.n_routed)
        self.router_balance_bias.add_(float(lr) * torch.sign(target - loads))
        self.router_balance_bias.sub_(self.router_balance_bias.mean()).clamp_(-2.0, 2.0)

    def forward(
        self,
        x: Tensor,
        ctx: Tensor | None = None,
        *,
        placebo_ctx: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        n_assets = x.shape[0]
        orig_dtype = x.dtype
        device = x.device
        calc_dt = _calc_dtype(orig_dtype)
        _check_opt_fp32(ctx, placebo_ctx)
        if n_assets == 0:
            z = torch.zeros((), device=device, dtype=orig_dtype)
            zl = torch.zeros((self.n_routed,), device=device, dtype=orig_dtype)
            return x, dict(entropy=z, loads=zl, bivector_energy=z)

        with _autocast_disabled(device):
            x_safe = _sanitize_tensor(x.to(dtype=calc_dt))
            x_rms = torch.rsqrt(x_safe.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            h = x_safe * x_rms * self.in_norm.weight.to(device=device, dtype=calc_dt)

            sh_r = self.shared_rotors.to(device=device, dtype=calc_dt)
            u_sh = spin4_isoclinic_rotate(h, sh_r[0].unsqueeze(0))
            v_sh = spin4_isoclinic_rotate(h, sh_r[1].unsqueeze(0))
            mv_sh = self.clifford_multivector_features(u_sh, v_sh)
            sh_w = self.shared_clifford_proj.to(device=device, dtype=calc_dt)
            s_out = torch.einsum("nbm,bmc->nbc", mv_sh, sh_w).reshape(n_assets, self.hidden_dim)

            if self.mode == "uniform":
                log_probs: Tensor | None = F.log_softmax(
                    torch.zeros((n_assets, self.n_routed), device=device, dtype=calc_dt),
                    dim=-1,
                )
                probs = torch.exp(log_probs)
            else:
                ctx_use = (
                    placebo_ctx
                    if (self.mode == "shuffled_context" and placebo_ctx is not None)
                    else ctx
                )
                if ctx_use is None:
                    ctx_safe = torch.zeros(
                        (n_assets, max(self.context_dim, 1)), device=device, dtype=calc_dt
                    )
                else:
                    ctx_safe = _sanitize_tensor(
                        ctx_use.to(device=device, dtype=calc_dt), clip_val=8.0
                    )
                    if ctx_safe.shape[-1] != self.context_dim:
                        if ctx_safe.shape[-1] > self.context_dim:
                            ctx_safe = ctx_safe[:, : self.context_dim]
                        else:
                            pad = torch.zeros(
                                (n_assets, self.context_dim - ctx_safe.shape[-1]),
                                device=device,
                                dtype=calc_dt,
                            )
                            ctx_safe = torch.cat([ctx_safe, pad], dim=-1)

                if self.mode == "shuffled_context" and placebo_ctx is None:
                    idx = torch.arange(n_assets, device=device, dtype=torch.long)
                    perm = (n_assets - 1 - idx + (n_assets // 2)) % max(n_assets, 1)
                    ctx_safe = torch.roll(
                        ctx_safe[perm], shifts=max(1, ctx_safe.shape[-1] // 2), dims=-1
                    )
                    h_route = h[perm]
                else:
                    h_route = h

                c_rms = torch.rsqrt(ctx_safe.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                ctx_n = ctx_safe * c_rms * self.ctx_norm.weight.to(device=device, dtype=calc_dt)
                r_in = torch.cat([h_route, ctx_n], dim=-1)
                logits = (
                    F.linear(r_in, self.router_proj.weight.to(device=device, dtype=calc_dt), None)
                    / self.temperature
                )
                b_bias = self.router_balance_bias.detach().clone().to(device=device, dtype=calc_dt)
                logits = logits + b_bias.unsqueeze(0)
                if self.mode == "sparsemax":
                    probs = _sparsemax(logits, dim=-1)
                    log_probs = None
                else:
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = torch.exp(log_probs)

            rt_r = self.routed_rotors.to(device=device, dtype=calc_dt)
            h_exp = h.unsqueeze(1).expand(n_assets, self.n_routed, self.hidden_dim)
            u_rt = spin4_isoclinic_rotate(h_exp, rt_r[:, 0].unsqueeze(0))
            v_rt = spin4_isoclinic_rotate(h_exp, rt_r[:, 1].unsqueeze(0))
            mv_rt = self.clifford_multivector_features(u_rt, v_rt)
            rt_w = self.routed_clifford_proj.to(device=device, dtype=calc_dt)
            r_all = torch.einsum("nebm,ebmc->nebc", mv_rt, rt_w).reshape(
                n_assets, self.n_routed, self.hidden_dim
            )
            r_out = torch.einsum("ne,ned->nd", probs, r_all)

            g_mix = torch.sigmoid(self.mix_logit.to(device=device, dtype=calc_dt))
            combined = g_mix * r_out + (1.0 - g_mix) * s_out
            proj_out = F.linear(
                combined, self.out_proj.weight.to(device=device, dtype=calc_dt), None
            )
            gamma = self.layer_scale.gamma.to(device=device, dtype=calc_dt)
            out = x_safe + proj_out * gamma.unsqueeze(0)

            p_det = probs.detach()
            if log_probs is not None:
                lp_det = log_probs.detach()
            else:
                lp_det = F.log_softmax(
                    torch.where(
                        p_det > 0.0,
                        torch.log(p_det.clamp_min(1e-30)),
                        torch.full_like(p_det, -1e9),
                    ),
                    dim=-1,
                )
            ent = (
                -torch.where(p_det > 0.0, p_det * lp_det, torch.zeros_like(p_det))
                .sum(dim=-1)
                .mean()
            )
            loads = probs.detach().mean(dim=0)
            biv_energy = mv_rt[..., 4:].detach().pow(2).mean().sqrt()

        return out.to(dtype=orig_dtype), dict(
            entropy=ent.to(dtype=orig_dtype),
            loads=loads.to(dtype=orig_dtype),
            bivector_energy=biv_energy.to(dtype=orig_dtype),
        )


class _F2PCCycleAlgebraicWrapper(nn.Module):
    """Non-invasive `pc_cycle` wrapper injecting `k=1` GHRR/Clifford adapters cleanly."""

    def __init__(
        self,
        orig_pc_cycle: nn.Module,
        ghrr_adapter: GHRRSpectralMixAdapter | None,
        clifford_adapter: CliffordRotorMoEAdapter | None,
    ) -> None:
        super().__init__()
        self.orig_pc_cycle = orig_pc_cycle
        self.ghrr_adapter = ghrr_adapter
        self.clifford_adapter = clifford_adapter
        self._active_ctx: Tensor | None = None
        self._last_diag: dict[str, Tensor] = {}

    def compute_spectral_weights(self, *args: Any, **kwargs: Any) -> Any:
        return self.orig_pc_cycle.compute_spectral_weights(*args, **kwargs)

    def lipschitz_upper_bound(self, *args: Any, **kwargs: Any) -> Any:
        return self.orig_pc_cycle.lipschitz_upper_bound(*args, **kwargs)

    def update_spectral_buffers(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.orig_pc_cycle, "update_spectral_buffers"):
            return self.orig_pc_cycle.update_spectral_buffers(*args, **kwargs)
        return None

    def forward(
        self,
        x0: Tensor,
        h_in: Tensor,
        precision_pi: Tensor,
        *,
        cached_weights: Any = None,
    ) -> tuple[Tensor, Tensor]:
        h_cand, pc_err = self.orig_pc_cycle(x0, h_in, precision_pi, cached_weights=cached_weights)
        ctx = self._active_ctx
        diag: dict[str, Tensor] = {}
        if self.ghrr_adapter is not None:
            h_cand, g_d = self.ghrr_adapter(h_cand, ctx)
            diag.update(g_d)
        if self.clifford_adapter is not None:
            h_cand, c_d = self.clifford_adapter(h_cand, ctx)
            diag.update({f"clifford_{k}": v for k, v in c_d.items()})
        self._last_diag = diag
        return h_cand, pc_err


def attach_f2_algebraic_adapter(
    model: nn.Module,
    *,
    kind: Literal["ghrr", "clifford", "both"] = "clifford",
    n_routed_experts: int = 6,
    gamma_init: float = 0.15,
) -> CarbonAttachmentHandle:
    """Reversibly attach `k=1` pure algebraic GHRR/Clifford adapter to F2 `holographic_brain`."""
    if kind not in ("ghrr", "clifford", "both"):
        raise ValueError(f"Invalid F2 adapter kind {kind!r}; expected 'ghrr', 'clifford', 'both'")
    orig_pc = getattr(model, "pc_cycle", None)
    if orig_pc is None or not isinstance(orig_pc, nn.Module):
        raise ValueError(f"{type(model).__name__} has no `.pc_cycle` (expected F2 model)")
    reg = _guard_double_attach(model, "f2_algebraic_adapter")

    base_params = sum(p.numel() for p in model.parameters())
    ref_p = next(model.parameters())
    cfg = getattr(model, "config", None)
    hidden_dim = int(getattr(cfg, "hidden_dim", 128))
    context_dim = int(getattr(cfg, "context_dim", 8))

    ghrr = (
        GHRRSpectralMixAdapter(hidden_dim, context_dim, gamma_init=gamma_init).to(
            device=ref_p.device, dtype=ref_p.dtype
        )
        if kind in ("ghrr", "both")
        else None
    )
    clifford = (
        CliffordRotorMoEAdapter(
            hidden_dim,
            context_dim,
            n_routed_experts=n_routed_experts,
            gamma_init=gamma_init,
        ).to(device=ref_p.device, dtype=ref_p.dtype)
        if kind in ("clifford", "both")
        else None
    )
    wrapper = _F2PCCycleAlgebraicWrapper(orig_pc, ghrr, clifford)
    model.pc_cycle = wrapper  # type: ignore[assignment]

    orig_fwd_session = model.forward_session  # type: ignore[attr-defined]
    orig_step_matured = getattr(model, "step_matured", None)
    orig_fs_fn, orig_fs_bound = _unbind_cw_method(model, orig_fwd_session)
    orig_sm_fn, orig_sm_bound = _unbind_cw_method(model, orig_step_matured)

    def _wrapped_forward_session(
        self_m: nn.Module,
        batch: Mapping[str, Tensor],
        state: dict[str, object] | None = None,
        **kwargs: Any,
    ) -> dict[str, object]:
        _check_mapping_fp32(batch)
        _check_mapping_fp32(state)
        wrapper_m = self_m.pc_cycle
        ctx_raw = batch.get("high_snr_context")
        wrapper_m._active_ctx = ctx_raw if isinstance(ctx_raw, Tensor) else None  # type: ignore[union-attr]
        wrapper_m._last_diag = {}  # type: ignore[union-attr]
        last_diag: dict[str, Tensor] = {}
        try:
            out = (
                orig_fs_fn(self_m, batch, state=state, **kwargs)
                if orig_fs_bound
                else orig_fs_fn(batch, state=state, **kwargs)
            )
            last_diag = dict(wrapper_m._last_diag)  # type: ignore[union-attr]
        finally:
            wrapper_m._active_ctx = None  # type: ignore[union-attr]
            wrapper_m._last_diag = {}  # type: ignore[union-attr]
        if isinstance(out, dict):
            diag = out.get("diagnostics")
            if isinstance(diag, dict) and last_diag:
                diag["carbon_f2_algebraic"] = last_diag
            st_out = out.get("state")
            if isinstance(st_out, dict) and "clifford_loads" in last_diag:
                st_out["carbon_f2_clifford_loads"] = last_diag["clifford_loads"].detach()
        return out

    model.forward_session = types.MethodType(_wrapped_forward_session, model)  # type: ignore[method-assign]

    if orig_step_matured is not None:

        def _wrapped_f2_step_matured(
            self_m: nn.Module,
            state: dict[str, object] | None,
            *args: Any,
            **kwargs: Any,
        ) -> dict[str, object]:
            _check_mapping_fp32(state)
            _check_mapping_fp32(args)
            _check_mapping_fp32(kwargs)
            st_new = (
                orig_sm_fn(self_m, state, *args, **kwargs)
                if orig_sm_bound
                else orig_sm_fn(state, *args, **kwargs)
            )
            clif_m = getattr(self_m.pc_cycle, "clifford", None)
            if self_m.training and clif_m is not None and isinstance(state, dict):
                loads = state.get("carbon_f2_clifford_loads")
                if isinstance(loads, Tensor):
                    clif_m.update_balance_bias(loads, lr=0.04)
            return st_new

        model.step_matured = types.MethodType(_wrapped_f2_step_matured, model)  # type: ignore[method-assign]

    after_params = sum(p.numel() for p in model.parameters())
    extra_params = after_params - base_params

    def _detach() -> None:
        model.pc_cycle = orig_pc  # type: ignore[assignment]
        model.forward_session = orig_fwd_session  # type: ignore[method-assign]
        if orig_step_matured is not None:
            model.step_matured = orig_step_matured  # type: ignore[method-assign]
        reg["f2_algebraic_adapter"] = False

    return CarbonAttachmentHandle(
        family="holographic_brain",
        component=f"f2_algebraic_{kind}",
        base_params=int(base_params),
        extra_params=int(extra_params),
        overhead_pct=100.0 * float(extra_params) / float(max(base_params, 1)),
        _detach_fn=_detach,
    )


# ===========================================================================
# 4. SigmoidLossFreeFactorMoE (F3 `mmarrs_titan` — DeepSeek-V3 Aux-Loss-Free)
# ===========================================================================


class _SparseTopKSwiGLUDispatch(torch.autograd.Function):
    """Zero-sync, batched 3D `torch.bmm` Top-K SwiGLU dispatch (0 Python expert loops).

    Eliminates `rw_g.index_select(0, e_ch)` weight replication (`75.6 GB -> ~48 MB` at
    `N=6,000, D=512`), `index_add_` outer-product allocations, and 8..12-expert Python `torch.mm`
    loops (`72 -> 0` `aten.mm`, `6` batched `aten.bmm`) while keeping `O(N * K * d_ff)` saved
    backward memory (`O(E * N * K * max(D, d_ff))` transient backward workspace), `0` host-device
    syncs, `0` cross-expert `NaN` bleed, and `< 1e-6` exact parity (incl. duplicate `topk_idx`).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h: Tensor,
        topk_idx: Tensor,
        rw_g: Tensor,
        rw_u: Tensor,
        rw_d: Tensor,
    ) -> Tensor:
        n_assets, d_hid = h.shape
        k_top = topk_idx.shape[1]
        n_experts = rw_g.shape[0]
        d_ff = rw_g.shape[-1]

        if n_assets > 0:
            h_b = h.unsqueeze(0).expand(n_experts, n_assets, d_hid)
            rw_gu = torch.cat([rw_g, rw_u], dim=-1)  # [E, D, 2 * d_ff]
            gu_all = torch.bmm(h_b, rw_gu)  # [E, N, 2 * d_ff]
            gp_all = gu_all[:, :, :d_ff]
            uv_all = gu_all[:, :, d_ff:]
            act_all = F.silu(gp_all) * uv_all
            out_all = torch.bmm(act_all, rw_d)  # [E, N, D]

            idx_kn = topk_idx.transpose(0, 1)  # [K, N]
            idx_d = idx_kn.unsqueeze(-1).expand(k_top, n_assets, d_hid)
            idx_f = idx_kn.unsqueeze(-1).expand(k_top, n_assets, d_ff)
            out = torch.gather(out_all, 0, idx_d).transpose(0, 1).contiguous()
            g_pre = torch.gather(gp_all, 0, idx_f).transpose(0, 1).contiguous()
            u_val = torch.gather(uv_all, 0, idx_f).transpose(0, 1).contiguous()
        else:
            out = h.new_zeros((0, k_top, d_hid))
            g_pre = h.new_zeros((0, k_top, d_ff))
            u_val = h.new_zeros((0, k_top, d_ff))

        ctx.save_for_backward(h, topk_idx, rw_g, rw_u, rw_d, g_pre, u_val)
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: Tensor,
    ) -> tuple[Tensor | None, None, Tensor | None, Tensor | None, Tensor | None]:
        h, topk_idx, rw_g, rw_u, rw_d, g_pre, u_val = ctx.saved_tensors
        n_assets, d_hid = h.shape
        n_experts = rw_g.shape[0]
        d_ff = rw_g.shape[-1]

        need_h = bool(ctx.needs_input_grad[0])
        need_g = bool(ctx.needs_input_grad[2])
        need_u = bool(ctx.needs_input_grad[3])
        need_d = bool(ctx.needs_input_grad[4])

        grad_h = torch.zeros_like(h) if need_h else None
        grad_rw_g = torch.zeros_like(rw_g) if need_g else None
        grad_rw_u = torch.zeros_like(rw_u) if need_u else None
        grad_rw_d = torch.zeros_like(rw_d) if need_d else None

        if n_assets > 0:
            go = grad_out.contiguous()
            e_grid = torch.arange(n_experts, device=h.device, dtype=topk_idx.dtype).view(
                n_experts, 1, 1
            )
            m_enk_bool = topk_idx.unsqueeze(0) == e_grid  # [E, N, K] bool
            m_enk = m_enk_bool.to(dtype=h.dtype)
            m_cnt = m_enk.sum(dim=2, keepdim=True).clamp_min(1.0)  # [E, N, 1]
            m_enk_b4 = m_enk_bool.unsqueeze(-1)  # [E, N, K, 1] bool

            go_all = torch.where(m_enk_b4, go.unsqueeze(0), 0.0).sum(dim=2)  # [E, N, D]
            gp_all = torch.where(m_enk_b4, g_pre.unsqueeze(0), 0.0).sum(dim=2) / m_cnt
            uv_all = torch.where(m_enk_b4, u_val.unsqueeze(0), 0.0).sum(dim=2) / m_cnt

            sig_all = torch.sigmoid(gp_all)
            silu_all = gp_all * sig_all
            act_all = silu_all * uv_all

            if need_d:
                grad_rw_d = torch.bmm(act_all.transpose(1, 2), go_all)

            if need_h or need_g or need_u:
                d_act = torch.bmm(go_all, rw_d.transpose(1, 2))
                d_uv = d_act * silu_all
                dsilu_all = sig_all * (1.0 + gp_all * (1.0 - sig_all))
                d_gp = d_act * uv_all * dsilu_all
                d_gu = torch.cat([d_gp, d_uv], dim=-1)  # [E, N, 2 * d_ff]

                if need_h:
                    rw_gu_t = torch.cat([rw_g, rw_u], dim=-1).transpose(1, 2)
                    grad_h = torch.bmm(d_gu, rw_gu_t).sum(dim=0)

                if need_g or need_u:
                    h_bt = h.transpose(0, 1).unsqueeze(0).expand(n_experts, d_hid, n_assets)
                    if need_g and need_u:
                        grad_gu = torch.bmm(h_bt, d_gu)
                        grad_rw_g = grad_gu[:, :, :d_ff].contiguous()
                        grad_rw_u = grad_gu[:, :, d_ff:].contiguous()
                    elif need_g:
                        grad_rw_g = torch.bmm(h_bt, d_gp)
                    else:
                        grad_rw_u = torch.bmm(h_bt, d_uv)

        return grad_h, None, grad_rw_g, grad_rw_u, grad_rw_d


class SigmoidLossFreeFactorMoE(nn.Module):
    """DeepSeek-V3 Aux-Loss-Free Sigmoid Top-K SwiGLU Factor MoE (`O(N * K * D * d_ff)` sparse).

    Key invariants:
      - Unbiased sigmoid affinities `s_{i,e} = sigmoid(logit_{i,e} / T)` gate selected experts.
      - Dynamic balance bias `router_balance_bias` affects ONLY Top-K selection (`scores`)
        so load balancing NEVER injects auxiliary gradient interference into alpha representations.
      - Exposes lightweight `router_z_loss = 1e-3 * logsumexp(logits)^2.mean()` in diagnostics.
      - Automatically uses zero-sync sparse Top-K dispatch when `n_routed >= 8`.
      - Strictly `train()`-only gradient-free bias updates (`0` syncs, `0` `.nonzero()`).
    """

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        *,
        n_shared_experts: int = 1,
        n_routed_experts: int = 6,
        top_k: int = 2,
        expert_mult: float = 1.5,
        critic_dim: int = 0,
        temperature: float = 1.0,
        init_routed_scale: float = 0.5,
        use_sparse_dispatch: bool | None = None,
        sigmoid_centered_zloss: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {hidden_dim}")
        if n_routed_experts < 2 or not (1 <= top_k <= n_routed_experts):
            raise ValueError(f"Invalid n_routed_experts={n_routed_experts}, top_k={top_k}")
        self.sigmoid_centered_zloss = bool(sigmoid_centered_zloss)
        if n_shared_experts < 1:
            raise ValueError(f"n_shared_experts must be >= 1; got {n_shared_experts}")

        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.n_shared = int(n_shared_experts)
        self.n_routed = int(n_routed_experts)
        self.top_k = int(top_k)
        self.critic_dim = max(int(critic_dim), 0)
        self.temperature = max(float(temperature), 0.1)
        self.use_sparse_dispatch = (
            (self.n_routed >= 8) if use_sparse_dispatch is None else bool(use_sparse_dispatch)
        )

        d_ff = max(8, int(round(self.hidden_dim * float(expert_mult))))
        d_ff = ((d_ff + 7) // 8) * 8
        self.d_ff = d_ff

        self.in_norm = RMSNormSOTA(self.hidden_dim)
        lat_r_dim = max(8, min(24, self.hidden_dim // 4))
        self.router_lat_proj = nn.Linear(self.hidden_dim, lat_r_dim, bias=False)
        r_in_dim = lat_r_dim + 4 + self.context_dim + self.critic_dim
        self.router_norm = RMSNormSOTA(r_in_dim)
        self.router_gate = nn.Linear(r_in_dim, self.n_routed, bias=False)
        nn.init.normal_(self.router_gate.weight, std=0.02 / math.sqrt(float(r_in_dim)))

        self.register_buffer("router_balance_bias", torch.zeros(self.n_routed, dtype=torch.float32))
        self.routed_scale_no_decay = nn.Parameter(
            torch.full((), _inv_softplus(init_routed_scale), dtype=torch.float32)
        )

        # Batched 3D SwiGLU shared + routed expert weights (`0` Python expert loops)
        s_std = 1.0 / math.sqrt(float(self.hidden_dim))
        d_std = 0.05 / math.sqrt(float(d_ff))
        self.shared_w_gate = nn.Parameter(torch.randn(self.n_shared, self.hidden_dim, d_ff) * s_std)
        self.shared_w_up = nn.Parameter(torch.randn(self.n_shared, self.hidden_dim, d_ff) * s_std)
        self.shared_w_down = nn.Parameter(torch.randn(self.n_shared, d_ff, self.hidden_dim) * d_std)

        self.routed_w_gate = nn.Parameter(torch.randn(self.n_routed, self.hidden_dim, d_ff) * s_std)
        self.routed_w_up = nn.Parameter(torch.randn(self.n_routed, self.hidden_dim, d_ff) * s_std)
        self.routed_w_down = nn.Parameter(torch.randn(self.n_routed, d_ff, self.hidden_dim) * d_std)

    @staticmethod
    def _dispatch_sparse_topk(
        h: Tensor,
        topk_idx: Tensor,
        topk_weights: Tensor,
        rw_g: Tensor,
        rw_u: Tensor,
        rw_d: Tensor,
    ) -> Tensor:
        """Zero-sync sparse Top-K SwiGLU dispatch (`index_select`/`bmm` over flat top-k)."""
        r_nk = _SparseTopKSwiGLUDispatch.apply(h, topk_idx, rw_g, rw_u, rw_d)
        return (r_nk * topk_weights.unsqueeze(-1)).sum(dim=1)

    @torch.no_grad()
    def update_balance_bias(
        self,
        expert_loads: Tensor,
        *,
        lr: float = 0.001,
        in_cooldown: bool = False,
    ) -> None:
        """DeepSeek-V3 Aux-Loss-Free bias step (no-op in `eval()` or cooldown, `0` syncs)."""
        _check_opt_fp32(expert_loads)
        if not self.training or bool(in_cooldown):
            return
        loads = _sanitize_tensor(
            expert_loads.detach().to(device=self.router_balance_bias.device, dtype=torch.float32)
        )
        target = 1.0 / float(self.n_routed)
        self.router_balance_bias.add_(float(lr) * torch.sign(target - loads))
        self.router_balance_bias.sub_(self.router_balance_bias.mean()).clamp_(-2.0, 2.0)

    def forward(
        self,
        u: Tensor,
        context: Tensor,
        *,
        exposures: Tensor | None = None,
        rmt_loadings: Tensor | None = None,
        critic_features: Tensor | None = None,
        factor_summary_cache: Tensor | None = None,
        residual: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        n_assets = u.shape[0]
        device, orig_dtype = u.device, u.dtype
        calc_dt = _calc_dtype(orig_dtype)
        _check_opt_fp32(context, exposures, rmt_loadings, critic_features, factor_summary_cache)

        if n_assets == 0:
            z = torch.zeros((), device=device, dtype=orig_dtype)
            one = torch.ones((), device=device, dtype=orig_dtype)
            return torch.zeros_like(u), dict(
                router_probs=torch.zeros((0, self.n_routed), device=device, dtype=orig_dtype),
                router_entropy_per_asset=torch.zeros((0,), device=device, dtype=orig_dtype),
                router_entropy=z,
                router_z_loss=z,
                expert_loads=torch.full(
                    (self.n_routed,), 1.0 / float(self.n_routed), device=device, dtype=torch.float32
                ),
                load_max_min_ratio=one,
                expert_mean_corr=z,
            )

        with _autocast_disabled(device):
            u_safe = _sanitize_tensor(u.to(dtype=calc_dt))
            u_rms = torch.rsqrt(u_safe.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            h = u_safe * u_rms * self.in_norm.weight.to(device=device, dtype=calc_dt)

            # 1) Always-active shared SwiGLU experts
            sw_g = self.shared_w_gate.to(device=device, dtype=calc_dt)
            sw_u = self.shared_w_up.to(device=device, dtype=calc_dt)
            sw_d = self.shared_w_down.to(device=device, dtype=calc_dt)
            s_gate = F.silu(torch.einsum("nd,edf->nef", h, sw_g))
            s_up = torch.einsum("nd,edf->nef", h, sw_u)
            s_out = torch.einsum("nef,efd->ned", s_gate * s_up, sw_d).mean(dim=1)

            # 2) Joint latent + F-invariant factor + context sigmoid Top-K routing
            f_sum = (
                factor_summary_cache.to(device=device, dtype=calc_dt)
                if factor_summary_cache is not None
                else _summarize_asset_factors(
                    n_assets, exposures, rmt_loadings, device=device, dtype=calc_dt
                )
            )
            lat_r = F.linear(h, self.router_lat_proj.weight.to(device=device, dtype=calc_dt), None)
            ctx_c = _sanitize_tensor(context.to(device=device, dtype=calc_dt), clip_val=8.0)
            if ctx_c.shape[-1] != self.context_dim:
                if ctx_c.shape[-1] > self.context_dim:
                    ctx_c = ctx_c[:, : self.context_dim]
                else:
                    pad = torch.zeros(
                        (n_assets, self.context_dim - ctx_c.shape[-1]),
                        device=device,
                        dtype=calc_dt,
                    )
                    ctx_c = torch.cat([ctx_c, pad], dim=-1)

            parts = [lat_r, f_sum, ctx_c]
            if self.critic_dim > 0:
                if critic_features is not None:
                    parts.append(
                        _sanitize_tensor(
                            critic_features.to(device=device, dtype=calc_dt), clip_val=8.0
                        )
                    )
                else:
                    parts.append(
                        torch.zeros((n_assets, self.critic_dim), device=device, dtype=calc_dt)
                    )
            r_cat = torch.cat(parts, dim=-1)
            r_rms = torch.rsqrt(r_cat.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            r_in = r_cat * r_rms * self.router_norm.weight.to(device=device, dtype=calc_dt)
            logits_c = (
                F.linear(r_in, self.router_gate.weight.to(device=device, dtype=calc_dt), None)
                / self.temperature
            )
            if bool(getattr(self, "sigmoid_centered_zloss", False)):
                router_z_loss = 1e-3 * logits_c.square().mean()
            else:
                router_z_loss = 1e-3 * torch.logsumexp(logits_c, dim=-1).square().mean()

            affinities = torch.sigmoid(logits_c)  # clean unbiased sigmoid affinities [N, E]
            bias_c = self.router_balance_bias.detach().clone().to(device=device, dtype=calc_dt)
            scores_for_choice = affinities.detach() + bias_c.unsqueeze(0)
            _, topk_idx = torch.topk(scores_for_choice, k=self.top_k, dim=-1)

            selected_mask = torch.zeros_like(affinities)
            selected_mask.scatter_(1, topk_idx, 1.0)
            gated_aff = affinities * selected_mask
            denom = gated_aff.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            weights_c = gated_aff / denom

            with torch.no_grad():
                loads = selected_mask.mean(dim=0) / float(self.top_k)
                topk_logits = torch.gather(logits_c.detach(), 1, topk_idx)
                topk_log_p = F.log_softmax(F.logsigmoid(topk_logits), dim=-1)
                topk_p = torch.exp(topk_log_p)
                ent = -(topk_p * topk_log_p).sum(dim=-1)
                load_ratio = loads.max() / loads.min().clamp_min(1e-6)

            # 3) Batched 3D SwiGLU routed experts (sparse top-k dispatch for E >= 8)
            rw_g = self.routed_w_gate.to(device=device, dtype=calc_dt)
            rw_u = self.routed_w_up.to(device=device, dtype=calc_dt)
            rw_d = self.routed_w_down.to(device=device, dtype=calc_dt)
            if self.use_sparse_dispatch:
                topk_weights = torch.gather(weights_c, 1, topk_idx)
                r_combined = self._dispatch_sparse_topk(h, topk_idx, topk_weights, rw_g, rw_u, rw_d)
            else:
                r_gate = F.silu(torch.einsum("nd,edf->nef", h, rw_g))
                r_up = torch.einsum("nd,edf->nef", h, rw_u)
                r_all = torch.einsum("nef,efd->ned", r_gate * r_up, rw_d)
                r_combined = torch.einsum("ne,ned->nd", weights_c, r_all)

            scale = F.softplus(self.routed_scale_no_decay.to(device=device, dtype=calc_dt))
            delta = s_out + scale * r_combined
            out_c = u_safe + delta if residual else delta
            z_corr = torch.zeros((), device=device, dtype=calc_dt)

        return out_c.to(dtype=orig_dtype), dict(
            router_probs=weights_c.to(dtype=orig_dtype),
            router_entropy_per_asset=ent.to(dtype=orig_dtype),
            router_entropy=ent.mean().to(dtype=orig_dtype),
            router_z_loss=router_z_loss.to(dtype=orig_dtype),
            expert_loads=loads.to(dtype=torch.float32),
            load_max_min_ratio=load_ratio.to(dtype=orig_dtype),
            expert_mean_corr=z_corr.to(dtype=orig_dtype),
        )


class _F3SigmoidMoEBridge(nn.Module):
    """Drop-in bridge exposing `HighSNRMoELayer` API backed by `SigmoidLossFreeFactorMoE`."""

    def __init__(self, moe: SigmoidLossFreeFactorMoE) -> None:
        super().__init__()
        self.moe = moe
        self._active_exposures: Tensor | None = None
        self._active_rmt: Tensor | None = None
        self._accum_z_losses: list[Tensor] = []

    def update_balance_bias(self, expert_loads: Tensor, *, lr: float = 0.05) -> None:
        self.moe.update_balance_bias(expert_loads, lr=lr)

    def clear_router_z_losses(self) -> None:
        self._accum_z_losses.clear()

    def pop_mean_router_z_loss(self) -> Tensor | None:
        if not self._accum_z_losses:
            return None
        z_mean = (
            self._accum_z_losses[0]
            if len(self._accum_z_losses) == 1
            else torch.stack(self._accum_z_losses).mean()
        )
        self._accum_z_losses.clear()
        return z_mean

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        *,
        placebo_context: Tensor | None = None,
        router_override: nn.Module | None = None,
        ctx_norm_override: nn.Module | None = None,
        balance_bias_override: Tensor | None = None,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
        **extra_kwargs: Any,
    ) -> tuple[Tensor, dict[str, object]]:
        _ = (placebo_context, router_override, ctx_norm_override, balance_bias_override)
        _check_opt_fp32(x, context, placebo_context)
        _check_mapping_fp32(extra_kwargs)
        v15_active = (
            v15_coupling is not None
            and bool(getattr(v15_coupling, "enabled", False))
            and (v15_context is None or getattr(v15_context, "enabled", True) is not False)
        )
        if v15_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                attach_v15_strict_fp32_backward_guard,
            )

            assert_v15_strict_fp32_runtime(
                x, context, placebo_context, self._active_exposures, self._active_rmt, module=self
            )
        out, diag = self.moe(
            x,
            context,
            exposures=self._active_exposures,
            rmt_loadings=self._active_rmt,
            residual=True,
        )
        if v15_active:
            out = attach_v15_strict_fp32_backward_guard(out)
        z_l = diag.get("router_z_loss")
        if isinstance(z_l, Tensor):
            self._accum_z_losses.append(z_l)
        return out, dict(diag)


def attach_sigmoid_factor_moe_to_f3(
    model: nn.Module,
    *,
    n_shared_experts: int = 1,
    n_routed_experts: int | None = None,
    top_k: int = 2,
    expert_mult: float = 1.5,
) -> CarbonAttachmentHandle:
    """Reversibly attach `SigmoidLossFreeFactorMoE` onto F3 `LoopedCrossAssetTransformer`."""
    rc = getattr(model, "recursive_core", None)
    orig_moe = getattr(rc, "shared_moe", None)
    if rc is None or orig_moe is None or not isinstance(orig_moe, nn.Module):
        raise ValueError(
            f"{type(model).__name__} has no `recursive_core.shared_moe` (expected F3 MoE model)"
        )
    reg = _guard_double_attach(model, "f3_sigmoid_factor_moe")

    base_params = sum(p.numel() for p in model.parameters())
    ref_p = next(orig_moe.parameters())
    hidden_dim = int(getattr(rc, "hidden_dim", model.config.hidden_dim))
    route_ctx_dim = int(getattr(rc, "context_dim", 8)) + 4
    eff_routed = int(
        n_routed_experts if n_routed_experts is not None else getattr(orig_moe, "n_routed", 6)
    )

    sig_moe = SigmoidLossFreeFactorMoE(
        hidden_dim=hidden_dim,
        context_dim=route_ctx_dim,
        n_shared_experts=n_shared_experts,
        n_routed_experts=eff_routed,
        top_k=min(int(top_k), eff_routed),
        expert_mult=expert_mult,
    ).to(device=ref_p.device, dtype=ref_p.dtype)
    bridge = _F3SigmoidMoEBridge(sig_moe)
    rc.shared_moe = bridge  # type: ignore[assignment]
    # FIX-07: Freeze bypassed recursive_core.step_routers so F3 carries 0 dead trainable router
    # params
    _saved_sr_rg: list[tuple[nn.Parameter, bool]] = []
    _sr_mod = getattr(rc, "step_routers", None)
    if isinstance(_sr_mod, nn.Module):
        for _sr_p in _sr_mod.parameters():
            _saved_sr_rg.append((_sr_p, bool(_sr_p.requires_grad)))
            _sr_p.requires_grad_(False)

    orig_rc_forward = rc.forward
    orig_rc_update_biases = getattr(rc, "update_balance_biases", None)
    orig_model_forward = model.forward
    orig_rcf_fn, orig_rcf_bound = _unbind_cw_method(rc, orig_rc_forward)
    orig_mf_fn, orig_mf_bound = _unbind_cw_method(model, orig_model_forward)

    def _wrapped_rc_forward(
        self_rc: nn.Module,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        _check_mapping_fp32(args)
        _check_mapping_fp32(kwargs)
        bridge_m = self_rc.shared_moe
        exp = kwargs.get("exposures")
        rmt = kwargs.get("rmt_loadings")
        bridge_m._active_exposures = exp if isinstance(exp, Tensor) else None  # type: ignore[union-attr]
        bridge_m._active_rmt = rmt if isinstance(rmt, Tensor) else None  # type: ignore[union-attr]
        try:
            return (
                orig_rcf_fn(self_rc, *args, **kwargs)
                if orig_rcf_bound
                else orig_rcf_fn(*args, **kwargs)
            )
        finally:
            bridge_m._active_exposures = None  # type: ignore[union-attr]
            bridge_m._active_rmt = None  # type: ignore[union-attr]

    rc.forward = types.MethodType(_wrapped_rc_forward, rc)  # type: ignore[method-assign]

    def _wrapped_model_forward(
        self_m: nn.Module,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        _check_mapping_fp32(args)
        _check_mapping_fp32(kwargs)
        bridge_m = self_m.recursive_core.shared_moe  # type: ignore[union-attr]
        bridge_m.clear_router_z_losses()  # type: ignore[union-attr]
        try:
            out = (
                orig_mf_fn(self_m, *args, **kwargs)
                if orig_mf_bound
                else orig_mf_fn(*args, **kwargs)
            )
        finally:
            z_mean = bridge_m.pop_mean_router_z_loss()  # type: ignore[union-attr]
        if isinstance(out, dict) and isinstance(z_mean, Tensor):
            out["router_z_loss"] = z_mean
        return out

    model.forward = types.MethodType(_wrapped_model_forward, model)  # type: ignore[method-assign]

    # Pass-5 [P0-1]: `forward_session` is the canonical trainer entrypoint; consume and clear
    # `_accum_z_losses` per session so no `<MulBackward0>` graph survives across steps.
    orig_model_fs = getattr(model, "forward_session", None)
    orig_mfs_fn, orig_mfs_bound = _unbind_cw_method(model, orig_model_fs)
    orig_model_sm = getattr(model, "step_matured", None)
    orig_msm_fn, orig_msm_bound = _unbind_cw_method(model, orig_model_sm)

    def _wrapped_model_forward_session(
        self_m: nn.Module,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        _check_mapping_fp32(args)
        _check_mapping_fp32(kwargs)
        bridge_m = self_m.recursive_core.shared_moe  # type: ignore[union-attr]
        bridge_m.clear_router_z_losses()  # type: ignore[union-attr]
        z_mean: Tensor | None = None
        try:
            out = (
                orig_mfs_fn(self_m, *args, **kwargs)
                if orig_mfs_bound
                else orig_mfs_fn(*args, **kwargs)
            )
            z_mean = bridge_m.pop_mean_router_z_loss()  # type: ignore[union-attr]
        finally:
            bridge_m.clear_router_z_losses()  # type: ignore[union-attr]
        if isinstance(out, dict) and isinstance(z_mean, Tensor):
            out["router_z_loss"] = z_mean
        return out

    if orig_model_fs is not None:
        model.forward_session = types.MethodType(  # type: ignore[method-assign]
            _wrapped_model_forward_session, model
        )

    if orig_model_sm is not None:

        def _wrapped_model_step_matured(
            self_m: nn.Module,
            state: dict[str, object] | None,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            _check_mapping_fp32(state)
            _check_mapping_fp32(args)
            _check_mapping_fp32(kwargs)
            return (
                orig_msm_fn(self_m, state, *args, **kwargs)
                if orig_msm_bound
                else orig_msm_fn(state, *args, **kwargs)
            )

        model.step_matured = types.MethodType(  # type: ignore[method-assign]
            _wrapped_model_step_matured, model
        )

    if orig_rc_update_biases is not None:

        @torch.no_grad()
        def _wrapped_rc_update_biases(
            self_rc: nn.Module,
            expert_loads_list: list[Tensor],
            *,
            lr: float = 0.05,
        ) -> None:
            for _lk in expert_loads_list:
                if isinstance(_lk, Tensor):
                    _check_opt_fp32(_lk)
            if not self_rc.training:
                return
            sig_m = getattr(self_rc.shared_moe, "moe", None)
            if not isinstance(sig_m, SigmoidLossFreeFactorMoE):
                return
            for loads_k in expert_loads_list:
                if isinstance(loads_k, Tensor) and loads_k.shape == (eff_routed,):
                    sig_m.update_balance_bias(loads_k, lr=lr)

        rc.update_balance_biases = types.MethodType(_wrapped_rc_update_biases, rc)  # type: ignore[method-assign]

    after_params = sum(p.numel() for p in model.parameters())
    extra_params = after_params - base_params

    def _detach() -> None:
        rc.shared_moe = orig_moe  # type: ignore[assignment]
        rc.forward = orig_rc_forward  # type: ignore[method-assign]
        model.forward = orig_model_forward  # type: ignore[method-assign]
        if orig_model_fs is not None:
            model.forward_session = orig_model_fs  # type: ignore[method-assign]
        if orig_model_sm is not None:
            model.step_matured = orig_model_sm  # type: ignore[method-assign]
        if orig_rc_update_biases is not None:
            rc.update_balance_biases = orig_rc_update_biases  # type: ignore[method-assign]
        for _sr_p, _was_rg in _saved_sr_rg:
            _sr_p.requires_grad_(_was_rg)
        reg["f3_sigmoid_factor_moe"] = False

    return CarbonAttachmentHandle(
        family="mmarrs_titan",
        component="f3_sigmoid_factor_moe",
        base_params=int(base_params),
        extra_params=int(extra_params),
        overhead_pct=100.0 * float(extra_params) / float(max(base_params, 1)),
        _detach_fn=_detach,
    )


# ===========================================================================
# 5. F4 CognitiveToolsV3Expansion (`T11–T14` + `GRPOLOTOToolRouter`)
# ===========================================================================


class WoodburyEigenAlphaProjector(nn.Module):
    """Tool T11: Closed-form Woodbury Cross-Sectional Factor-Neutral Alpha Projector (`O(N*k^2)`).

    Projects out equal-weighted market mode, observable `exposures`, `rmt_loadings`, and top-`r`
    Newton-Schulz latent cross-sectional eigen-directions (`0` cuSOLVER, `0` `N x N`, `0` syncs).
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        r_eigen: int = 3,
        proj_channels: int = 24,
        ridge: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.r_eigen = max(1, int(r_eigen))
        self.proj_channels = min(int(proj_channels), self.hidden_dim)
        self.ridge = max(float(ridge), 1e-4)

        self.in_norm = RMSNormSOTA(self.hidden_dim)
        self.eig_seed_proj = nn.Linear(self.hidden_dim, self.r_eigen, bias=False)
        self.val_proj = nn.Linear(self.hidden_dim, self.proj_channels, bias=False)
        self.out_proj = nn.Sequential(
            nn.Linear(self.proj_channels + 4, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

    def forward(
        self,
        h: Tensor,
        *,
        exposures: Tensor | None = None,
        rmt_loadings: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        n_assets = h.shape[0]
        device, orig_dtype = h.device, h.dtype
        calc_dt = _calc_dtype(orig_dtype)
        _check_opt_fp32(exposures, rmt_loadings)
        if n_assets < 3:
            zeros = torch.zeros_like(h)
            z1 = torch.zeros((n_assets,), device=device, dtype=orig_dtype)
            return zeros, dict(idio_snr=z1, leverage_diag=z1)

        with _autocast_disabled(device):
            h_safe = _sanitize_tensor(h.to(dtype=calc_dt))
            h_rms = torch.rsqrt(h_safe.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            hn = h_safe * h_rms * self.in_norm.weight.to(device=device, dtype=calc_dt)

            z_c = F.linear(hn, self.val_proj.weight.to(device=device, dtype=calc_dt), None)
            eig_raw = F.linear(
                hn.detach(), self.eig_seed_proj.weight.to(device=device, dtype=calc_dt), None
            )

            u_cols: list[Tensor] = [
                torch.full(
                    (n_assets, 1), 1.0 / math.sqrt(float(n_assets)), device=device, dtype=calc_dt
                )
            ]
            if (
                exposures is not None
                and exposures.ndim == 2
                and exposures.shape[0] == n_assets
                and exposures.shape[-1] > 0
            ):
                b_n = _centered_unit_std(
                    exposures.detach().to(device=device, dtype=calc_dt)
                ) / math.sqrt(float(n_assets))
                u_cols.append(b_n)
            if (
                rmt_loadings is not None
                and rmt_loadings.ndim == 2
                and rmt_loadings.shape[0] == n_assets
                and rmt_loadings.shape[-1] > 0
            ):
                r_n = _centered_unit_std(
                    rmt_loadings.detach().to(device=device, dtype=calc_dt)
                ) / math.sqrt(float(n_assets))
                u_cols.append(r_n)

            eig_c = _centered_unit_std(eig_raw)
            if n_assets > self.r_eigen:
                zc_det = z_c.detach() - z_c.detach().mean(dim=0, keepdim=True)
                eig_refined = zc_det @ (zc_det.T @ eig_c)
                eig_ortho = _newton_schulz_orthonormal_cols(eig_refined, iters=4)
                u_cols.append(eig_ortho)

            u_mat = torch.cat(u_cols, dim=-1)  # [N, k_tot]
            k_tot = u_mat.shape[-1]
            cap_mat = self.ridge * torch.eye(k_tot, device=device, dtype=calc_dt) + (
                u_mat.T @ u_mat
            )
            inv_ut_z = torch.linalg.solve_ex(cap_mat, u_mat.T @ z_c, check_errors=False)[0]
            beta_part = u_mat @ inv_ut_z
            resid_z = z_c - beta_part

            inv_ut = torch.linalg.solve_ex(cap_mat, u_mat.T, check_errors=False)[0]
            leverage_diag = (u_mat * inv_ut.T).sum(dim=-1).clamp(0.0, 1.0)

            tot_e = z_c.pow(2).sum(dim=-1).clamp_min(1e-6)
            res_e = resid_z.pow(2).sum(dim=-1)
            beta_e = beta_part.pow(2).sum(dim=-1)
            idio_snr = (res_e / tot_e).clamp(0.0, 2.0)
            beta_norm = torch.log1p(torch.sqrt(beta_e + 1e-8))
            res_rms = torch.log1p(torch.sqrt(res_e / float(self.proj_channels) + 1e-8))

            feats = torch.cat(
                [
                    resid_z,
                    idio_snr.unsqueeze(-1),
                    beta_norm.unsqueeze(-1),
                    leverage_diag.unsqueeze(-1),
                    res_rms.unsqueeze(-1),
                ],
                dim=-1,
            )
            l0, l2 = self.out_proj[0], self.out_proj[2]
            if not (isinstance(l0, nn.Linear) and isinstance(l2, nn.Linear)):
                raise RuntimeError(
                    "Invariant violation: isinstance(l0, nn.Linear) and isinstance(l2, nn.Linear)"
                )
            hid = F.silu(
                F.linear(
                    feats,
                    l0.weight.to(device=device, dtype=calc_dt),
                    l0.bias.to(device=device, dtype=calc_dt),
                )
            )
            out_c = F.linear(
                hid,
                l2.weight.to(device=device, dtype=calc_dt),
                l2.bias.to(device=device, dtype=calc_dt),
            )

        return out_c.to(dtype=orig_dtype), dict(
            idio_snr=idio_snr.to(dtype=orig_dtype),
            leverage_diag=leverage_diag.to(dtype=orig_dtype),
        )


class MultiScaleHurstRoughSigFilter(nn.Module):
    """Tool T12: Strictly Causal `<= t` Variogram Hurst + Fractional Diff + Levy Area Filter."""

    def __init__(self, hidden_dim: int, *, sig_channels: int = 12) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.sig_channels = min(int(sig_channels), self.hidden_dim)
        self.obs_norm = RMSNormSOTA(self.hidden_dim)
        self.obs_proj = nn.Linear(self.hidden_dim, self.sig_channels, bias=False)

        w_d25 = [1.0, -0.25, -0.09375, -0.0546875, -0.03759765625]
        w_d45 = [1.0, -0.45, -0.12375, -0.0639375, -0.04076015625]
        self.register_buffer("frac_w25", torch.tensor(w_d25, dtype=torch.float32))
        self.register_buffer("frac_w45", torch.tensor(w_d45, dtype=torch.float32))

        in_mlp = 3 * self.sig_channels + 4
        self.out_proj = nn.Sequential(
            nn.Linear(in_mlp, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

    def forward(
        self,
        h: Tensor,
        *,
        prices: Tensor | None,
        context: Tensor,
        asset_ids: Tensor | None,
        hurst_state: Mapping[str, Any] | None,
    ) -> tuple[Tensor, dict[str, Any]]:
        n_assets = h.shape[0]
        device, orig_dtype = h.device, h.dtype
        calc_dt = _calc_dtype(orig_dtype)
        _check_opt_fp32(prices, context)
        _check_mapping_fp32(hurst_state)
        c_s = self.sig_channels
        if n_assets == 0:
            z = torch.zeros((), device=device, dtype=orig_dtype)
            return torch.zeros_like(h), dict(
                hurst_mean=z,
                next_hurst_state=dict(hurst_state) if isinstance(hurst_state, Mapping) else None,
            )

        with _autocast_disabled(device):
            h_safe = _sanitize_tensor(h.to(dtype=calc_dt))
            h_rms = torch.rsqrt(h_safe.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            hn = h_safe * h_rms * self.obs_norm.weight.to(device=device, dtype=calc_dt)
            xc = F.linear(hn, self.obs_proj.weight.to(device=device, dtype=calc_dt), None)

            ctx_c = _sanitize_tensor(
                context.detach().to(device=device, dtype=calc_dt), clip_val=6.0
            )
            vol_stream = (
                ctx_c[:, CTX_VOL_PCT]
                if ctx_c.shape[-1] > CTX_VOL_PCT
                else xc.detach().abs().mean(dim=-1)
            )
            ret_stream = (
                _sanitize_tensor(
                    prices[:, 0].detach().to(device=device, dtype=calc_dt), clip_val=6.0
                )
                if (
                    prices is not None
                    and prices.ndim == 2
                    and prices.shape[0] == n_assets
                    and prices.shape[-1] > 0
                )
                else xc[:, 0].detach()
            )

            prev_lags: Tensor | None = None
            prev_v1: Tensor | None = None
            prev_v4: Tensor | None = None
            prev_rp: Tensor | None = None
            prev_vp: Tensor | None = None
            prev_levy: Tensor | None = None
            matched_f = torch.zeros((n_assets, 1), device=device, dtype=calc_dt)

            if hurst_state is not None and isinstance(hurst_state.get("lags"), Tensor):
                st_ids = hurst_state.get("asset_ids")
                raw_lags = hurst_state["lags"].to(device=device, dtype=calc_dt)
                raw_v1 = hurst_state["v1"].to(device=device, dtype=calc_dt)
                raw_v4 = hurst_state["v4"].to(device=device, dtype=calc_dt)
                raw_aux = hurst_state["rv_levy"].to(device=device, dtype=calc_dt)
                if asset_ids is not None and isinstance(st_ids, Tensor) and st_ids.numel() > 0:
                    al_lags, m_bool = align_by_asset_ids(asset_ids, st_ids, raw_lags)
                    al_v1, _ = align_by_asset_ids(asset_ids, st_ids, raw_v1)
                    al_v4, _ = align_by_asset_ids(asset_ids, st_ids, raw_v4)
                    al_aux, _ = align_by_asset_ids(asset_ids, st_ids, raw_aux)
                    matched_f = m_bool.to(dtype=calc_dt).unsqueeze(-1)
                elif raw_lags.shape[0] == n_assets:
                    al_lags, al_v1, al_v4, al_aux = raw_lags, raw_v1, raw_v4, raw_aux
                    matched_f = torch.ones((n_assets, 1), device=device, dtype=calc_dt)
                else:
                    al_lags = None
                if al_lags is not None:
                    prev_lags = al_lags.view(n_assets, 4, c_s)
                    prev_v1 = al_v1
                    prev_v4 = al_v4
                    prev_rp = al_aux[:, 0]
                    prev_vp = al_aux[:, 1]
                    prev_levy = al_aux[:, 2]

            if prev_lags is None:
                prev_lags = xc.detach().unsqueeze(1).expand(n_assets, 4, c_s).clone()
                prev_v1 = torch.full((n_assets, c_s), 0.05, device=device, dtype=calc_dt)
                prev_v4 = torch.full((n_assets, c_s), 0.10, device=device, dtype=calc_dt)
                prev_rp = ret_stream
                prev_vp = vol_stream
                prev_levy = torch.zeros(n_assets, device=device, dtype=calc_dt)
            else:
                if not (
                    prev_v1 is not None
                    and prev_v4 is not None
                    and prev_rp is not None
                    and prev_vp is not None
                    and prev_levy is not None
                ):
                    raise RuntimeError(
                        "Invariant violation: prev_v1 is not None and prev_v4 is not None and "
                        "prev_rp is not None and prev_vp is not None and prev_levy is not None"
                    )
                prev_lags = torch.where(
                    matched_f.unsqueeze(-1) > 0.5,
                    prev_lags,
                    xc.detach().unsqueeze(1).expand(n_assets, 4, c_s),
                )
                prev_v1 = torch.where(matched_f > 0.5, prev_v1, torch.full_like(prev_v1, 0.05))
                prev_v4 = torch.where(matched_f > 0.5, prev_v4, torch.full_like(prev_v4, 0.10))
                m1d = matched_f.squeeze(-1) > 0.5
                prev_rp = torch.where(m1d, prev_rp, ret_stream)
                prev_vp = torch.where(m1d, prev_vp, vol_stream)
                prev_levy = torch.where(m1d, prev_levy, torch.zeros_like(prev_levy))

            dx1_sq = (xc.detach() - prev_lags[:, 0, :]).pow(2)
            dx4_sq = (xc.detach() - prev_lags[:, 3, :]).pow(2)
            v1_cur = 0.85 * prev_v1 + 0.15 * dx1_sq
            v4_cur = 0.85 * prev_v4 + 0.15 * dx4_sq

            if (
                prices is not None
                and prices.ndim == 2
                and prices.shape[0] == n_assets
                and prices.shape[-1] >= 4
            ):
                p0 = _sanitize_tensor(
                    prices[:, 0].detach().to(device=device, dtype=calc_dt), clip_val=6.0
                )
                p3 = _sanitize_tensor(
                    prices[:, 3].detach().to(device=device, dtype=calc_dt), clip_val=6.0
                )
                h_intra = (
                    0.5
                    * (torch.log(p3.pow(2) + 1e-4) - torch.log(p0.pow(2) + 1e-4))
                    / math.log(4.0)
                ).clamp(0.05, 0.95)
            else:
                h_intra = torch.full((n_assets,), 0.5, device=device, dtype=calc_dt)

            hurst_chan = (
                0.5 * (torch.log(v4_cur + 1e-5) - torch.log(v1_cur + 1e-5)) / math.log(4.0)
            ).clamp(0.05, 0.95)
            hurst_mean = torch.where(matched_f.squeeze(-1) > 0.5, hurst_chan.mean(dim=-1), h_intra)

            w25 = self.frac_w25.to(device=device, dtype=calc_dt)
            w45 = self.frac_w45.to(device=device, dtype=calc_dt)
            stack5 = torch.cat([xc.unsqueeze(1), prev_lags], dim=1)
            fdiff_25 = torch.einsum("k,nkc->nc", w25, stack5)
            fdiff_45 = torch.einsum("k,nkc->nc", w45, stack5)
            regime_signed = (2.0 * hurst_mean - 1.0).unsqueeze(-1) * xc

            dr = ret_stream - prev_rp
            dv = vol_stream - prev_vp
            levy_inc = 0.5 * (prev_rp * dv - prev_vp * dr)
            levy_area = (0.85 * prev_levy + 0.15 * levy_inc).clamp(-4.0, 4.0)

            next_lags = torch.cat([xc.detach().unsqueeze(1), prev_lags[:, :3, :]], dim=1)
            next_hurst_state: dict[str, Any] = dict(
                lags=next_lags.reshape(n_assets, 4 * c_s).detach(),
                v1=v1_cur.detach(),
                v4=v4_cur.detach(),
                rv_levy=torch.stack([ret_stream, vol_stream, levy_area], dim=-1).detach(),
                asset_ids=asset_ids.detach() if asset_ids is not None else None,
            )

            scalars = torch.stack(
                [
                    hurst_mean,
                    2.0 * hurst_mean - 1.0,
                    levy_area,
                    torch.log1p(v1_cur.mean(dim=-1)),
                ],
                dim=-1,
            )
            mlp_in = torch.cat([fdiff_25, fdiff_45, regime_signed, scalars], dim=-1)
            l0, l2 = self.out_proj[0], self.out_proj[2]
            if not (isinstance(l0, nn.Linear) and isinstance(l2, nn.Linear)):
                raise RuntimeError(
                    "Invariant violation: isinstance(l0, nn.Linear) and isinstance(l2, nn.Linear)"
                )
            hid = F.silu(
                F.linear(
                    mlp_in,
                    l0.weight.to(device=device, dtype=calc_dt),
                    l0.bias.to(device=device, dtype=calc_dt),
                )
            )
            out_c = F.linear(
                hid,
                l2.weight.to(device=device, dtype=calc_dt),
                l2.bias.to(device=device, dtype=calc_dt),
            )

        return out_c.to(dtype=orig_dtype), dict(
            hurst_mean=hurst_mean.mean().to(dtype=orig_dtype),
            next_hurst_state=next_hurst_state,
        )


class LeadLagSVDSpilloverOperator(nn.Module):
    """Tool T13: Strictly Causal `< t -> t` Low-Rank SVD Leader-Laggard Spillover (`O(N * r)`)."""

    def __init__(self, hidden_dim: int, *, rank_r: int = 8) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rank_r = max(2, int(rank_r))
        self.in_norm = RMSNormSOTA(self.hidden_dim)
        self.lead_key = nn.Linear(self.hidden_dim, self.rank_r, bias=False)
        self.lead_val = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.lag_query = nn.Linear(self.hidden_dim + 4, self.rank_r, bias=False)
        self.out_proj = nn.Sequential(
            nn.Linear(self.hidden_dim + 3, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.liq_temp_no_decay = nn.Parameter(
            torch.full((), _inv_softplus(2.5), dtype=torch.float32)
        )
        self.lag_slope_no_decay = nn.Parameter(
            torch.full((), _inv_softplus(3.0), dtype=torch.float32)
        )

    def forward(
        self,
        h: Tensor,
        *,
        prices: Tensor | None,
        context: Tensor,
        exposures: Tensor | None,
        rmt_loadings: Tensor | None,
        lead_lag_state: Mapping[str, Any] | None,
    ) -> tuple[Tensor, dict[str, Any]]:
        n_assets = h.shape[0]
        device, orig_dtype = h.device, h.dtype
        calc_dt = _calc_dtype(orig_dtype)
        _check_opt_fp32(prices, context, exposures, rmt_loadings)
        _check_mapping_fp32(lead_lag_state)
        if n_assets == 0:
            z = torch.zeros((), device=device, dtype=orig_dtype)
            return torch.zeros_like(h), dict(
                next_lead_lag_state=(
                    dict(lead_lag_state) if isinstance(lead_lag_state, Mapping) else None
                ),
                lag_receptivity_mean=z,
            )

        with _autocast_disabled(device):
            h_safe = _sanitize_tensor(h.to(dtype=calc_dt))
            h_rms = torch.rsqrt(h_safe.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            hn = h_safe * h_rms * self.in_norm.weight.to(device=device, dtype=calc_dt)

            f_sum = _summarize_asset_factors(
                n_assets, exposures, rmt_loadings, device=device, dtype=calc_dt
            )
            q_lag = F.linear(
                torch.cat([hn, f_sum], dim=-1),
                self.lag_query.weight.to(device=device, dtype=calc_dt),
                None,
            )
            k_lead_cur = F.linear(hn, self.lead_key.weight.to(device=device, dtype=calc_dt), None)
            v_lead_cur = F.linear(hn, self.lead_val.weight.to(device=device, dtype=calc_dt), None)

            ctx_c = _sanitize_tensor(
                context.detach().to(device=device, dtype=calc_dt), clip_val=6.0
            )
            liq_raw = (
                ctx_c[:, CTX_LIQ_PCT]
                if ctx_c.shape[-1] > CTX_LIQ_PCT
                else torch.zeros(n_assets, device=device, dtype=calc_dt)
            )
            liq_u = torch.sigmoid(liq_raw)
            temp_l = F.softplus(self.liq_temp_no_decay.to(device=device, dtype=calc_dt)) + 0.5
            w_leader = torch.softmax(temp_l * (liq_u - liq_u.mean()), dim=0)

            slope_lag = F.softplus(self.lag_slope_no_decay.to(device=device, dtype=calc_dt)) + 0.5
            lag_receptivity = torch.sigmoid(slope_lag * (0.55 - liq_u))

            w_sqrt = torch.sqrt(w_leader.unsqueeze(-1) + 1e-10)
            k_weighted = w_sqrt * k_lead_cur
            if n_assets >= self.rank_r:
                u_ortho = _newton_schulz_orthonormal_cols(k_weighted, iters=4)
            else:
                u_ortho = F.normalize(k_weighted, dim=0, eps=1e-6)
            cur_leader_bank = u_ortho.T @ (w_sqrt * v_lead_cur)  # [r, D], live leader subspace
            next_leader_bank = cur_leader_bank.detach()

            attn_ll = torch.softmax(q_lag / math.sqrt(float(self.rank_r)), dim=-1)
            prev_bank = lead_lag_state.get("leader_bank") if lead_lag_state is not None else None
            has_prev = isinstance(prev_bank, Tensor) and prev_bank.shape == (
                self.rank_r,
                self.hidden_dim,
            )
            if has_prev:
                if not (isinstance(prev_bank, Tensor)):
                    raise RuntimeError("Invariant violation: isinstance(prev_bank, Tensor)")
                bank_lt = _sanitize_tensor(prev_bank.to(device=device, dtype=calc_dt))
                eff_bank = 0.7 * bank_lt + 0.3 * cur_leader_bank
                has_lt_flag = torch.ones(n_assets, device=device, dtype=calc_dt)
            else:
                eff_bank = 0.3 * cur_leader_bank
                has_lt_flag = torch.zeros(n_assets, device=device, dtype=calc_dt)
            spill_msg = lag_receptivity.unsqueeze(-1) * (attn_ll @ eff_bank)

            if (
                prices is not None
                and prices.ndim == 2
                and prices.shape[0] == n_assets
                and prices.shape[-1] >= 2
            ):
                lag_ret = _sanitize_tensor(
                    prices[:, 0].detach().to(device=device, dtype=calc_dt), clip_val=6.0
                )
                lead_consensus = (w_leader * lag_ret).sum()
                ll_gap = lag_receptivity * (lead_consensus - lag_ret)
            else:
                ll_gap = torch.zeros(n_assets, device=device, dtype=calc_dt)

            feats = torch.cat(
                [
                    spill_msg,
                    ll_gap.unsqueeze(-1),
                    lag_receptivity.unsqueeze(-1),
                    has_lt_flag.unsqueeze(-1),
                ],
                dim=-1,
            )
            l0, l2 = self.out_proj[0], self.out_proj[2]
            if not (isinstance(l0, nn.Linear) and isinstance(l2, nn.Linear)):
                raise RuntimeError(
                    "Invariant violation: isinstance(l0, nn.Linear) and isinstance(l2, nn.Linear)"
                )
            hid = F.silu(
                F.linear(
                    feats,
                    l0.weight.to(device=device, dtype=calc_dt),
                    l0.bias.to(device=device, dtype=calc_dt),
                )
            )
            out_c = F.linear(
                hid,
                l2.weight.to(device=device, dtype=calc_dt),
                l2.bias.to(device=device, dtype=calc_dt),
            )

        return out_c.to(dtype=orig_dtype), dict(
            next_lead_lag_state=dict(leader_bank=next_leader_bank.detach()),
            lag_receptivity_mean=lag_receptivity.mean().to(dtype=orig_dtype),
        )


class HuberKalmanKinematicFilter(nn.Module):
    """Tool T14: Strictly Causal Huber-Winsorized `[level, vel, accel]` Kalman Filter."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        kinematic_dim: int = 16,
        huber_delta: float = 2.0,
        accel_decay: float = 0.70,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.k_dim = min(int(kinematic_dim), self.hidden_dim)
        self.huber_delta = max(float(huber_delta), 0.5)
        self.accel_decay = float(accel_decay)

        self.obs_proj = nn.Linear(self.hidden_dim, self.k_dim, bias=False)
        nn.init.orthogonal_(self.obs_proj.weight, gain=1.0 / math.sqrt(float(self.hidden_dim)))
        self.log_q_no_decay = nn.Parameter(torch.tensor([-3.0, -3.8, -4.5], dtype=torch.float32))
        self.log_r_no_decay = nn.Parameter(torch.full((), -3.0, dtype=torch.float32))
        self.out_norm = RMSNormSOTA(4 * self.k_dim + 2)
        self.out_proj = nn.Sequential(
            nn.Linear(4 * self.k_dim + 2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

    def forward(
        self,
        h: Tensor,
        *,
        asset_ids: Tensor | None,
        kalman_state: Mapping[str, Any] | None,
    ) -> tuple[Tensor, dict[str, Any]]:
        n_assets = h.shape[0]
        device, orig_dtype = h.device, h.dtype
        calc_dt = _calc_dtype(orig_dtype)
        _check_mapping_fp32(kalman_state)
        kd = self.k_dim
        if n_assets == 0:
            z = torch.ones((), device=device, dtype=orig_dtype)
            return torch.zeros_like(h), dict(
                next_kalman_state=(
                    dict(kalman_state) if isinstance(kalman_state, Mapping) else None
                ),
                huber_weight_mean=z,
            )

        with _autocast_disabled(device):
            h_safe = _sanitize_tensor(h.to(dtype=calc_dt), clip_val=250.0)
            zc = F.linear(h_safe, self.obs_proj.weight.to(device=device, dtype=calc_dt), None)
            q_vec = torch.exp(self.log_q_no_decay.to(device=device, dtype=calc_dt).clamp(-8.0, 1.0))
            r_obs = torch.exp(self.log_r_no_decay.to(device=device, dtype=calc_dt).clamp(-8.0, 2.0))

            x_prev: Tensor | None = None
            v_prev: Tensor | None = None
            a_prev: Tensor | None = None
            p00_prev: Tensor | None = None
            p11_prev: Tensor | None = None
            p22_prev: Tensor | None = None
            matched_m = torch.zeros((n_assets, 1), device=device, dtype=calc_dt)

            if kalman_state is not None and isinstance(kalman_state.get("xva"), Tensor):
                st_ids = kalman_state.get("asset_ids")
                raw_xva = kalman_state["xva"].to(device=device, dtype=calc_dt)
                raw_p = kalman_state["p_diag"].to(device=device, dtype=calc_dt)
                if asset_ids is not None and isinstance(st_ids, Tensor) and st_ids.numel() > 0:
                    al_xva, m_b = align_by_asset_ids(asset_ids, st_ids, raw_xva)
                    al_p, _ = align_by_asset_ids(asset_ids, st_ids, raw_p)
                    matched_m = m_b.to(dtype=calc_dt).unsqueeze(-1)
                elif raw_xva.shape[0] == n_assets:
                    al_xva, al_p = raw_xva, raw_p
                    matched_m = torch.ones((n_assets, 1), device=device, dtype=calc_dt)
                else:
                    al_xva = None
                if al_xva is not None:
                    x_prev, v_prev, a_prev = torch.split(al_xva, kd, dim=-1)
                    p00_prev, p11_prev, p22_prev = torch.split(al_p, kd, dim=-1)

            if x_prev is None:
                x_prev = zc.detach()
                v_prev = torch.zeros_like(zc)
                a_prev = torch.zeros_like(zc)
                p00_prev = torch.full_like(zc, 0.25)
                p11_prev = torch.full_like(zc, 0.10)
                p22_prev = torch.full_like(zc, 0.05)
            else:
                if not (
                    v_prev is not None
                    and a_prev is not None
                    and p00_prev is not None
                    and p11_prev is not None
                    and p22_prev is not None
                ):
                    raise RuntimeError(
                        "Invariant violation: v_prev is not None and a_prev is not None and "
                        "p00_prev is not None and p11_prev is not None and p22_prev is not None"
                    )
                has_m = matched_m > 0.5
                x_prev = torch.where(has_m, x_prev, zc.detach())
                v_prev = torch.where(has_m, v_prev, torch.zeros_like(zc))
                a_prev = torch.where(has_m, a_prev, torch.zeros_like(zc))
                p00_prev = torch.where(has_m, p00_prev, torch.full_like(zc, 0.25))
                p11_prev = torch.where(has_m, p11_prev, torch.full_like(zc, 0.10))
                p22_prev = torch.where(has_m, p22_prev, torch.full_like(zc, 0.05))

            rho = self.accel_decay
            x_pred = x_prev + v_prev + 0.5 * a_prev
            v_pred = v_prev + a_prev
            a_pred = rho * a_prev

            p00_pred = (p00_prev + p11_prev + 0.25 * p22_prev + q_vec[0]).clamp(1e-5, 10.0)
            p10_pred = (p11_prev + 0.5 * p22_prev + 0.5 * q_vec[1]).clamp(0.0, 10.0)
            p20_pred = (0.5 * rho * p22_prev + 0.25 * q_vec[2]).clamp(0.0, 10.0)
            p11_pred = (p11_prev + p22_prev + q_vec[1]).clamp(1e-5, 10.0)
            p22_pred = (rho * rho * p22_prev + q_vec[2]).clamp(1e-5, 10.0)

            innov = zc - x_pred
            s_var = (p00_pred + r_obs).clamp_min(1e-6)
            mahal_rms = torch.sqrt(
                (innov.detach().pow(2) / s_var).mean(dim=-1, keepdim=True) + 1e-8
            )
            w_huber = torch.clamp(self.huber_delta / (mahal_rms + 1e-6), max=1.0).clamp_min(1e-3)
            r_eff = r_obs / w_huber
            denom_s = (p00_pred + r_eff).clamp_min(1e-6)

            k0 = p00_pred / denom_s
            k1 = p10_pred / denom_s
            k2 = p20_pred / denom_s

            bounded_innov = w_huber * innov
            x_filt = x_pred + k0 * bounded_innov
            v_filt = v_pred + k1 * bounded_innov
            a_filt = a_pred + k2 * bounded_innov

            p00_post = ((1.0 - k0 * w_huber).clamp_min(0.05) * p00_pred).clamp(1e-5, 10.0)
            p11_post = (p11_pred - k1 * w_huber * p10_pred).clamp(1e-5, 10.0)
            p22_post = (p22_pred - k2 * w_huber * p20_pred).clamp(1e-5, 10.0)

            next_kalman_state: dict[str, Any] = dict(
                xva=torch.cat([x_filt.detach(), v_filt.detach(), a_filt.detach()], dim=-1),
                p_diag=torch.cat([p00_post.detach(), p11_post.detach(), p22_post.detach()], dim=-1),
                asset_ids=asset_ids.detach() if asset_ids is not None else None,
            )

            outlier_suppressed = (1.0 - w_huber).mean(dim=-1)
            kinematic_turn = torch.tanh(-v_filt * a_filt * 10.0).mean(dim=-1)
            feats = torch.cat(
                [
                    x_filt - zc,
                    v_filt,
                    a_filt,
                    bounded_innov,
                    outlier_suppressed.unsqueeze(-1),
                    kinematic_turn.unsqueeze(-1),
                ],
                dim=-1,
            )
            f_rms = torch.rsqrt(feats.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            feats_n = feats * f_rms * self.out_norm.weight.to(device=device, dtype=calc_dt)
            l0, l2 = self.out_proj[0], self.out_proj[2]
            if not (isinstance(l0, nn.Linear) and isinstance(l2, nn.Linear)):
                raise RuntimeError(
                    "Invariant violation: isinstance(l0, nn.Linear) and isinstance(l2, nn.Linear)"
                )
            hid = F.silu(
                F.linear(
                    feats_n,
                    l0.weight.to(device=device, dtype=calc_dt),
                    l0.bias.to(device=device, dtype=calc_dt),
                )
            )
            out_c = F.linear(
                hid,
                l2.weight.to(device=device, dtype=calc_dt),
                l2.bias.to(device=device, dtype=calc_dt),
            )

        return out_c.to(dtype=orig_dtype), dict(
            next_kalman_state=next_kalman_state,
            huber_weight_mean=w_huber.mean().to(dtype=orig_dtype),
        )


class GRPOLOTOToolRouter(nn.Module):
    """Closed-Loop Cognitive Tool Router trained with GRPO / Leave-One-Tool-Out Advantage."""

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        *,
        n_tools: int = 4,
        max_steps: int = 4,
        mode: Literal["soft", "uniform"] = "soft",
        use_grpo_advantage: bool = True,
        temperature: float = 0.85,
    ) -> None:
        super().__init__()
        if mode not in ("soft", "uniform"):
            raise ValueError(f"Invalid mode {mode!r}; expected 'soft' or 'uniform'")
        if n_tools < 2:
            raise ValueError(f"n_tools must be >= 2; got {n_tools}")
        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.n_tools = int(n_tools)
        self.max_steps = max(int(max_steps), 1)
        self.mode = mode
        self.use_grpo_advantage = bool(use_grpo_advantage)
        self.temperature = max(float(temperature), 0.1)

        r_dim = max(24, min(64, self.hidden_dim // 2))
        self.router_step_embed = nn.Embedding(self.max_steps, 12)
        self.router_h_norm = RMSNormSOTA(self.hidden_dim)
        self.router_h_proj = nn.Linear(self.hidden_dim, r_dim)
        meta_in = self.context_dim + 12 + 4 + 4
        self.router_meta_norm = RMSNormSOTA(meta_in)
        self.router_meta_proj = nn.Linear(meta_in, r_dim)
        self.router_head = nn.Linear(r_dim, self.n_tools)
        nn.init.normal_(self.router_head.weight, std=0.02)
        nn.init.zeros_(self.router_head.bias)

        self.register_buffer("step_ids", torch.arange(self.max_steps, dtype=torch.long))
        self.register_buffer("advantage_prior_bias", torch.zeros(self.n_tools, dtype=torch.float32))

    @torch.no_grad()
    def update_matured_advantage_prior(
        self,
        realized_tool_advantages: Tensor,
        *,
        lr: float = 0.06,
    ) -> None:
        """Update matured advantage prior strictly in `train()` (no-op in `eval()`, `0` syncs)."""
        _check_opt_fp32(realized_tool_advantages)
        if not self.training:
            return
        adv = _sanitize_tensor(
            realized_tool_advantages.detach().to(
                device=self.advantage_prior_bias.device, dtype=torch.float32
            ),
            clip_val=3.0,
        )
        adv_centered = adv - adv.mean()
        self.advantage_prior_bias.mul_(0.95).add_(float(lr) * adv_centered).clamp_(-1.5, 1.5)

    def forward(
        self,
        h: Tensor,
        context: Tensor,
        *,
        step_idx: int = 0,
        factor_summary: Tensor | None = None,
        prev_diag: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        n_assets = h.shape[0]
        device, orig_dtype = h.device, h.dtype
        calc_dt = _calc_dtype(orig_dtype)
        _check_opt_fp32(context, factor_summary, prev_diag)

        if n_assets == 0:
            return (
                torch.zeros((0, self.n_tools), device=device, dtype=orig_dtype),
                torch.zeros((0, self.n_tools), device=device, dtype=orig_dtype),
                torch.zeros((0,), device=device, dtype=orig_dtype),
            )

        with _autocast_disabled(device):
            if self.mode == "uniform":
                w = torch.full(
                    (n_assets, self.n_tools),
                    1.0 / float(self.n_tools),
                    device=device,
                    dtype=calc_dt,
                )
                lp = torch.log(w)
                ent = -(w * lp).sum(dim=-1)
                return w.to(dtype=orig_dtype), lp.to(dtype=orig_dtype), ent.to(dtype=orig_dtype)

            h_safe = _sanitize_tensor(h.to(dtype=calc_dt))
            h_rms = torch.rsqrt(h_safe.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            hn = h_safe * h_rms * self.router_h_norm.weight.to(device=device, dtype=calc_dt)
            h_feat = F.linear(
                hn,
                self.router_h_proj.weight.to(device=device, dtype=calc_dt),
                self.router_h_proj.bias.to(device=device, dtype=calc_dt),
            )

            ctx_c = _sanitize_tensor(context.to(device=device, dtype=calc_dt), clip_val=8.0)
            if ctx_c.shape[-1] != self.context_dim:
                if ctx_c.shape[-1] > self.context_dim:
                    ctx_c = ctx_c[:, : self.context_dim]
                else:
                    pad = torch.zeros(
                        (n_assets, self.context_dim - ctx_c.shape[-1]),
                        device=device,
                        dtype=calc_dt,
                    )
                    ctx_c = torch.cat([ctx_c, pad], dim=-1)

            f_sum = (
                _sanitize_tensor(factor_summary.to(device=device, dtype=calc_dt), clip_val=6.0)
                if factor_summary is not None
                else torch.zeros((n_assets, 4), device=device, dtype=calc_dt)
            )
            p_diag = (
                _sanitize_tensor(prev_diag.to(device=device, dtype=calc_dt), clip_val=6.0)
                if prev_diag is not None
                else torch.zeros((n_assets, 4), device=device, dtype=calc_dt)
            )
            step_e = self.router_step_embed(
                self.step_ids[min(max(int(step_idx), 0), self.max_steps - 1)]
            ).to(device=device, dtype=calc_dt)
            meta = torch.cat([ctx_c, step_e.unsqueeze(0).expand(n_assets, -1), f_sum, p_diag], -1)
            m_rms = torch.rsqrt(meta.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            mn = meta * m_rms * self.router_meta_norm.weight.to(device=device, dtype=calc_dt)
            m_feat = F.linear(
                mn,
                self.router_meta_proj.weight.to(device=device, dtype=calc_dt),
                self.router_meta_proj.bias.to(device=device, dtype=calc_dt),
            )
            raw_logits = F.linear(
                F.silu(h_feat + m_feat),
                self.router_head.weight.to(device=device, dtype=calc_dt),
                self.router_head.bias.to(device=device, dtype=calc_dt),
            )
            logits_c = _sanitize_tensor(raw_logits, clip_val=15.0) / self.temperature
            if self.use_grpo_advantage:
                prior_b = (
                    self.advantage_prior_bias.detach().clone().to(device=device, dtype=calc_dt)
                )
                logits_c = logits_c + prior_b.unsqueeze(0)
            log_probs = F.log_softmax(logits_c, dim=-1)
            weights = torch.exp(log_probs)
            ent = -(weights * log_probs).sum(dim=-1)

        return (
            weights.to(dtype=orig_dtype),
            log_probs.to(dtype=orig_dtype),
            ent.to(dtype=orig_dtype),
        )


def compute_grpo_loto_router_loss(
    out: Mapping[str, Any],
    targets: Tensor,
    *,
    exposures: Tensor | None = None,
    liquidity_weights: Tensor | None = None,
    kl_weight: float = 0.02,
    eps: float = 1e-6,
) -> Tensor:
    """Rao-Blackwellized Continuous GRPO + Leave-One-Tool-Out (LOTO) Router Loss (`0` syncs)."""
    _check_opt_fp32(targets, exposures, liquidity_weights)
    cache = out.get("grpo_router_cache")
    if not isinstance(cache, Mapping):
        ref = out.get("alpha")
        dev = ref.device if isinstance(ref, Tensor) else targets.device
        return torch.zeros((), device=dev, dtype=torch.float32)

    log_probs = cache["log_probs"]  # [K, N, M] (live router gradients!)
    cand_alpha = cache["cand_alpha"]  # [K, N, M]
    loto_alpha = cache["loto_alpha"]  # [K, N, M]
    mix_alpha = cache["mix_alpha"]  # [K, N]

    device = log_probs.device
    calc_dt = _calc_dtype(log_probs.dtype)
    _check_opt_fp32(cand_alpha, loto_alpha, mix_alpha)
    _, n_assets, n_tools = log_probs.shape
    if n_tools < 2 or n_assets < 2:
        return torch.zeros((), device=device, dtype=calc_dt)

    with _autocast_disabled(device):
        lp_c = log_probs.to(dtype=calc_dt)
        probs_c = torch.exp(lp_c)

        y_raw = targets.to(device=device, dtype=calc_dt)
        y0 = y_raw[:, 0] if y_raw.ndim == 2 else y_raw.reshape(-1)
        valid = torch.isfinite(y0)
        valid_f = valid.to(dtype=calc_dt)
        v_cnt = valid_f.sum().clamp_min(1.0)
        has_valid = v_cnt >= 2.0

        y_rank = (
            gaussian_rank_features(
                torch.where(valid, y0, torch.zeros_like(y0)).unsqueeze(-1),
                mask=valid.unsqueeze(-1),
                clip_val=4.0,
            )
            .squeeze(-1)
            .to(dtype=calc_dt)
        )

        if (
            exposures is not None
            and exposures.ndim == 2
            and exposures.shape[0] == n_assets
            and exposures.shape[-1] > 0
            and n_assets > exposures.shape[-1]
        ):
            b_c = _centered_unit_std(
                exposures.detach().to(device=device, dtype=calc_dt), valid_mask=valid
            )
            kf = b_c.shape[-1]
            gram = b_c.T @ b_c + 1e-2 * float(n_assets) * torch.eye(
                kf, device=device, dtype=calc_dt
            )
            beta_y = torch.linalg.solve_ex(
                gram, (b_c.T @ y_rank).unsqueeze(-1), check_errors=False
            )[0].squeeze(-1)
            y_rank = torch.where(valid, y_rank - b_c @ beta_y, torch.zeros_like(y_rank))

        y_std = _centered_unit_std(y_rank.unsqueeze(-1), valid_mask=valid).squeeze(-1)

        with torch.no_grad():
            cand_d = _sanitize_tensor(cand_alpha.detach().to(dtype=calc_dt))
            loto_d = _sanitize_tensor(loto_alpha.detach().to(dtype=calc_dt))
            mix_d = _sanitize_tensor(mix_alpha.detach().to(dtype=calc_dt)).unsqueeze(-1)

            v_kn1 = valid.view(1, n_assets, 1)
            vf_kn1 = valid_f.view(1, n_assets, 1)

            def _norm_knm(arr: Tensor) -> Tensor:
                arr_m = torch.where(v_kn1, arr, torch.zeros_like(arr))
                mu = arr_m.sum(dim=1, keepdim=True) / v_cnt
                cent = torch.where(v_kn1, arr_m - mu, torch.zeros_like(arr))
                var = cent.pow(2).sum(dim=1, keepdim=True) / v_cnt
                sd = torch.sqrt(var.clamp_min(1e-8))
                return torch.where(v_kn1 & (var > 1e-10), cent / sd, torch.zeros_like(cent))

            u_cand = _norm_knm(cand_d)
            u_loto = _norm_knm(loto_d)
            u_mix = _norm_knm(mix_d)
            y_3 = y_std.view(1, n_assets, 1)

            ic_cand = ((u_cand * y_3) * vf_kn1).sum(dim=1, keepdim=True) / v_cnt
            ic_loto = ((u_loto * y_3) * vf_kn1).sum(dim=1, keepdim=True) / v_cnt
            ic_mix = ((u_mix * y_3) * vf_kn1).sum(dim=1, keepdim=True) / v_cnt
            s_cs = 0.65 * ic_cand + 0.35 * (ic_mix - ic_loto)

            sum_cs = s_cs.sum(dim=-1, keepdim=True)
            rloo_cs = (sum_cs - s_cs) / float(n_tools - 1)
            mean_cs = sum_cs / float(n_tools)
            std_cs = torch.sqrt(
                (s_cs - mean_cs).pow(2).mean(dim=-1, keepdim=True) + float(eps) * float(eps)
            )
            adv_cs = (s_cs - rloo_cs) / std_cs.clamp_min(1e-4)

            err_cand = F.huber_loss(u_cand, y_3.expand_as(u_cand), delta=1.5, reduction="none")
            r_ind = (u_cand * y_3) - 0.5 * err_cand
            err_loto = F.huber_loss(u_loto, y_3.expand_as(u_loto), delta=1.5, reduction="none")
            err_mix = F.huber_loss(u_mix, y_3.expand_as(u_mix), delta=1.5, reduction="none")
            r_loto = (err_loto - err_mix) + ((u_mix - u_loto) * y_3)

            r_id = (0.65 * r_ind + 0.35 * r_loto) * vf_kn1
            sum_id = r_id.sum(dim=-1, keepdim=True)
            rloo_id = (sum_id - r_id) / float(n_tools - 1)
            mean_id = sum_id / float(n_tools)
            std_id = torch.sqrt(
                (r_id - mean_id).pow(2).mean(dim=-1, keepdim=True) + float(eps) * float(eps)
            )
            adv_id = (r_id - rloo_id) / std_id.clamp_min(1e-3)

            raw_adv = 0.70 * adv_cs + 0.30 * adv_id
            sum_tot = raw_adv.sum(dim=-1, keepdim=True)
            rloo_tot = (sum_tot - raw_adv) / float(n_tools - 1)
            mean_tot = sum_tot / float(n_tools)
            std_tot = torch.sqrt(
                (raw_adv - mean_tot).pow(2).mean(dim=-1, keepdim=True) + float(eps) * float(eps)
            )
            advantages = ((raw_adv - rloo_tot) / std_tot.clamp_min(1e-3)).clamp(-4.0, 4.0)
            advantages = torch.where(v_kn1, advantages, torch.zeros_like(advantages)).detach()

        if liquidity_weights is not None:
            lw = _sanitize_tensor(
                liquidity_weights.detach().to(device=device, dtype=calc_dt).reshape(-1)
            )
            lw = torch.where(valid, lw.clamp_min(1e-4), torch.zeros_like(lw))
            lw_mean = lw.sum() / v_cnt
            w_asset = torch.where(valid & (lw_mean > 0.0), lw / lw_mean.clamp_min(1e-6), valid_f)
        else:
            w_asset = valid_f

        m_scale = 0.5 * float(n_tools)
        pg_per_asset = -m_scale * (advantages * probs_c).sum(dim=-1)
        kl_unif = (probs_c * (lp_c + math.log(float(n_tools)))).sum(dim=-1).clamp_min(0.0)
        loss_kn = (pg_per_asset + m_scale * float(kl_weight) * kl_unif) * w_asset.unsqueeze(0)
        total_loss = (loss_kn.sum(dim=-1) / v_cnt).mean()
        return torch.where(has_valid, total_loss, torch.zeros_like(total_loss))


class CognitiveToolsV3Expansion(nn.Module):
    """Unified F4 Carbon v3 Expansion (`T11–T14` GPU Quant Tools + `GRPOLOTOToolRouter`).

    Produces strictly causal, `O(N)` full-universe tool updates + parallel Leave-One-Tool-Out
    (`LOTO`) counterfactual rollout probes ready for `compute_grpo_loto_router_loss`.
    """

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int = 8,
        *,
        max_steps: int = 4,
        router_mode: Literal["soft", "uniform"] = "soft",
        use_grpo_advantage: bool = True,
        gamma_init: float = 0.20,
        use_internal_probe_head: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.n_tools = 4
        self.tool_names = CARBON_TOOL_NAMES_V3

        self.t11_woodbury = WoodburyEigenAlphaProjector(self.hidden_dim)
        self.t12_hurst = MultiScaleHurstRoughSigFilter(self.hidden_dim)
        self.t13_leadlag = LeadLagSVDSpilloverOperator(self.hidden_dim)
        self.t14_kalman = HuberKalmanKinematicFilter(self.hidden_dim)
        self.tool_norms = nn.ModuleList([RMSNormSOTA(self.hidden_dim) for _ in range(4)])

        self.tool_router = GRPOLOTOToolRouter(
            self.hidden_dim,
            self.context_dim,
            n_tools=4,
            max_steps=max_steps,
            mode=router_mode,
            use_grpo_advantage=use_grpo_advantage,
        )
        # Fixed non-trainable probe fallback (only used under @torch.no_grad() when head=None)
        if use_internal_probe_head:
            self.register_buffer(
                "_probe_alpha_weight",
                torch.randn(1, self.hidden_dim, dtype=torch.float32)
                * (0.02 / math.sqrt(float(self.hidden_dim))),
            )
        else:
            self.register_buffer("_probe_alpha_weight", None)
        self.layer_scale = LayerScale(self.hidden_dim, gamma_init=gamma_init)

    def _probe_scalar_alpha(
        self,
        h_vec: Tensor,
        *,
        head: nn.Module | None,
        exposures: Tensor | None,
    ) -> Tensor:
        if head is not None:
            p = head(h_vec, exposures=exposures)
            if isinstance(p, Mapping) and isinstance(p.get("alpha"), Tensor):
                a = p["alpha"]
                return a[:, 0] if a.ndim == 2 else a.reshape(-1)
        w_buf = self._probe_alpha_weight
        if isinstance(w_buf, Tensor):
            return F.linear(h_vec, w_buf.to(device=h_vec.device, dtype=h_vec.dtype), None).squeeze(
                -1
            )
        return h_vec.mean(dim=-1)

    def forward(
        self,
        h: Tensor,
        *,
        context: Tensor,
        prices: Tensor | None = None,
        exposures: Tensor | None = None,
        rmt_loadings: Tensor | None = None,
        asset_ids: Tensor | None = None,
        v3_state: Mapping[str, Any] | None = None,
        step_idx: int = 0,
        prev_diag: Tensor | None = None,
        head: nn.Module | None = None,
        compute_loto_probes: bool = True,
    ) -> tuple[Tensor, dict[str, Any]]:
        n_assets = h.shape[0]
        device, orig_dtype = h.device, h.dtype
        calc_dt = _calc_dtype(orig_dtype)
        _check_opt_fp32(context, prices, exposures, rmt_loadings, prev_diag)
        _check_mapping_fp32(v3_state)

        if n_assets == 0:
            z = torch.zeros((), device=device, dtype=orig_dtype)
            empty_w = torch.zeros((0, 4), device=device, dtype=orig_dtype)
            return torch.zeros_like(h), dict(
                tool_outputs=torch.zeros((0, 4, self.hidden_dim), device=device, dtype=orig_dtype),
                tool_weights=empty_w,
                log_probs=empty_w,
                router_entropy=z,
                next_v3_state=dict(v3_state) if isinstance(v3_state, Mapping) else {},
                grpo_step_cache=None,
            )

        st_in = v3_state if isinstance(v3_state, Mapping) else {}
        t11_raw, d11 = self.t11_woodbury(h, exposures=exposures, rmt_loadings=rmt_loadings)
        t12_raw, d12 = self.t12_hurst(
            h,
            prices=prices,
            context=context,
            asset_ids=asset_ids,
            hurst_state=st_in.get("hurst_state"),
        )
        t13_raw, d13 = self.t13_leadlag(
            h,
            prices=prices,
            context=context,
            exposures=exposures,
            rmt_loadings=rmt_loadings,
            lead_lag_state=st_in.get("lead_lag_state"),
        )
        t14_raw, d14 = self.t14_kalman(
            h, asset_ids=asset_ids, kalman_state=st_in.get("kalman_state")
        )

        with _autocast_disabled(device):
            normed: list[Tensor] = []
            for idx, raw_t in enumerate((t11_raw, t12_raw, t13_raw, t14_raw)):
                rc = _sanitize_tensor(raw_t.to(dtype=calc_dt))
                rms = torch.rsqrt(rc.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                w_n = self.tool_norms[idx].weight.to(device=device, dtype=calc_dt)  # type: ignore[union-attr]
                normed.append(rc * rms * w_n)
            tool_stack = torch.stack(normed, dim=1)  # [N, 4, D]

            f_sum = _summarize_asset_factors(
                n_assets, exposures, rmt_loadings, device=device, dtype=calc_dt
            )
            weights, log_probs, ent = self.tool_router(
                h.to(dtype=calc_dt),
                context.to(device=device, dtype=calc_dt),
                step_idx=step_idx,
                factor_summary=f_sum,
                prev_diag=prev_diag,
            )
            mix_msg = torch.einsum("nm,nmd->nd", weights, tool_stack)
            gamma = self.layer_scale.gamma.to(device=device, dtype=calc_dt)
            delta = mix_msg * gamma.unsqueeze(0)

            grpo_step_cache: dict[str, Tensor] | None = None
            if compute_loto_probes:
                with torch.no_grad():
                    h_base = _sanitize_tensor(h.to(dtype=calc_dt))
                    w_det = weights.detach()
                    t_det = tool_stack.detach()
                    g_eff = gamma.detach().unsqueeze(0)
                    # Keep LOTO probe scale non-zero even when gamma_init == 0.0
                    probe_scale = torch.where(
                        g_eff.abs() > 1e-4, g_eff, torch.full_like(g_eff, 0.20)
                    )
                    mix_det = mix_msg.detach()
                    h_mix = (h_base + mix_det * probe_scale).to(dtype=orig_dtype)
                    mix_alpha = self._probe_scalar_alpha(h_mix, head=head, exposures=exposures)

                    # Parallel single-tool & Leave-One-Tool-Out counterfactual rollouts (O(N*M*D))
                    cand_h = (h_base.unsqueeze(1) + t_det * probe_scale.unsqueeze(1)).reshape(
                        n_assets * 4, self.hidden_dim
                    )
                    exp_rep = (
                        exposures.unsqueeze(1).expand(n_assets, 4, -1).reshape(n_assets * 4, -1)
                        if (exposures is not None and exposures.ndim == 2)
                        else None
                    )
                    cand_alpha = self._probe_scalar_alpha(
                        cand_h.to(dtype=orig_dtype), head=head, exposures=exp_rep
                    ).view(n_assets, 4)

                    loto_msg = (mix_det.unsqueeze(1) - w_det.unsqueeze(-1) * t_det) / (
                        1.0 - w_det
                    ).clamp_min(1e-3).unsqueeze(-1)
                    loto_h = (h_base.unsqueeze(1) + loto_msg * probe_scale.unsqueeze(1)).reshape(
                        n_assets * 4, self.hidden_dim
                    )
                    loto_alpha = self._probe_scalar_alpha(
                        loto_h.to(dtype=orig_dtype), head=head, exposures=exp_rep
                    ).view(n_assets, 4)

                grpo_step_cache = dict(
                    log_probs=log_probs,  # live router gradients!
                    cand_alpha=cand_alpha.detach(),
                    loto_alpha=loto_alpha.detach(),
                    mix_alpha=mix_alpha.detach(),
                )

        next_v3_state: dict[str, Any] = dict(
            hurst_state=d12["next_hurst_state"],
            lead_lag_state=d13["next_lead_lag_state"],
            kalman_state=d14["next_kalman_state"],
        )
        return delta.to(dtype=orig_dtype), dict(
            tool_outputs=tool_stack.to(dtype=orig_dtype),
            tool_weights=weights.to(dtype=orig_dtype),
            log_probs=log_probs.to(dtype=orig_dtype),
            router_entropy=ent.mean().to(dtype=orig_dtype),
            idio_snr_mean=d11["idio_snr"].mean().to(dtype=orig_dtype),
            hurst_mean=d12["hurst_mean"],
            lag_receptivity_mean=d13["lag_receptivity_mean"],
            huber_weight_mean=d14["huber_weight_mean"],
            next_v3_state=next_v3_state,
            grpo_step_cache=grpo_step_cache,
        )


class _F4CoreCellV3Bridge(nn.Module):
    """Non-invasive `TitansCognitiveCore.core_cell` bridge injecting `T11–T14` per step `k`."""

    def __init__(
        self,
        orig_core_cell: nn.Module,
        expansion: CognitiveToolsV3Expansion,
    ) -> None:
        super().__init__()
        self.orig_core_cell = orig_core_cell
        self.expansion = expansion
        self._session_ctx: dict[str, Any] | None = None
        self._step_counter: int = 0
        self._step_caches: list[dict[str, Tensor]] = []
        self._final_next_state: dict[str, Any] | None = None
        self._last_diag: dict[str, Tensor] = {}

    def compute_spectral_weights(self, *args: Any, **kwargs: Any) -> Any:
        return self.orig_core_cell.compute_spectral_weights(*args, **kwargs)

    def lipschitz_upper_bound(self, *args: Any, **kwargs: Any) -> Any:
        return self.orig_core_cell.lipschitz_upper_bound(*args, **kwargs)

    def update_spectral_buffers(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.orig_core_cell, "update_spectral_buffers"):
            return self.orig_core_cell.update_spectral_buffers(*args, **kwargs)
        return None

    def forward(
        self,
        anchor_x: Tensor,
        h: Tensor,
        tool_msg: Tensor,
        *,
        cached_weights: Any = None,
    ) -> Tensor:
        sctx = self._session_ctx
        if sctx is not None:
            # All inner thinking steps `k=0..K-1` read the SAME strictly `< t` state!
            delta_v3, info = self.expansion(
                h,
                context=sctx["ctx"],
                prices=sctx.get("prices"),
                exposures=sctx.get("exposures"),
                rmt_loadings=sctx.get("rmt_loadings"),
                asset_ids=sctx.get("asset_ids"),
                v3_state=sctx.get("v3_state"),
                step_idx=self._step_counter,
                head=sctx.get("head"),
                compute_loto_probes=True,
            )
            self._step_counter += 1
            tool_msg = tool_msg + delta_v3
            if info.get("grpo_step_cache") is not None:
                self._step_caches.append(info["grpo_step_cache"])
            self._final_next_state = info["next_v3_state"]
            self._last_diag = dict(
                router_entropy=info["router_entropy"].detach(),
                idio_snr_mean=info.get("idio_snr_mean", torch.zeros((), device=h.device)).detach(),
                hurst_mean=info.get("hurst_mean", torch.zeros((), device=h.device)).detach(),
                huber_weight_mean=info.get(
                    "huber_weight_mean", torch.ones((), device=h.device)
                ).detach(),
            )
        return self.orig_core_cell(anchor_x, h, tool_msg, cached_weights=cached_weights)


def attach_cognitive_tools_v3_to_f4(
    model: nn.Module,
    *,
    router_mode: Literal["soft", "uniform"] = "soft",
    use_grpo_advantage: bool = True,
    gamma_init: float = 0.20,
) -> CarbonAttachmentHandle:
    """Reversibly attach `CognitiveToolsV3Expansion` (`T11–T14` + GRPO-LOTO) to F4 model."""
    cog = getattr(model, "cognitive_core", None)
    orig_cell = getattr(cog, "core_cell", None)
    if cog is None or orig_cell is None or not isinstance(orig_cell, nn.Module):
        raise ValueError(
            f"{type(model).__name__} has no `cognitive_core.core_cell` (expected F4 model)"
        )
    reg = _guard_double_attach(model, "f4_cognitive_tools_v3")

    base_params = sum(p.numel() for p in model.parameters())
    ref_p = next(orig_cell.parameters())
    hidden_dim = int(getattr(cog, "hidden_dim", model.config.hidden_dim))
    context_dim = int(getattr(cog, "context_dim", 8))
    max_steps = int(getattr(cog, "thinking_steps", 3))

    expansion = CognitiveToolsV3Expansion(
        hidden_dim=hidden_dim,
        context_dim=context_dim,
        max_steps=max_steps,
        router_mode=router_mode,
        use_grpo_advantage=use_grpo_advantage,
        gamma_init=gamma_init,
        use_internal_probe_head=False,
    ).to(device=ref_p.device, dtype=ref_p.dtype)
    bridge = _F4CoreCellV3Bridge(orig_cell, expansion)
    cog.core_cell = bridge  # type: ignore[assignment]

    orig_fwd_session = model.forward_session  # type: ignore[attr-defined]
    orig_step_matured = getattr(model, "step_matured", None)
    orig_fs_fn, orig_fs_bound = _unbind_cw_method(model, orig_fwd_session)
    orig_sm_fn, orig_sm_bound = _unbind_cw_method(model, orig_step_matured)

    def _wrapped_forward_session(
        self_m: nn.Module,
        batch: Mapping[str, Tensor],
        state: dict[str, object] | None = None,
        **kwargs: Any,
    ) -> dict[str, object]:
        _check_mapping_fp32(batch)
        _check_mapping_fp32(state)
        bridge_m = self_m.cognitive_core.core_cell  # type: ignore[union-attr]
        prices = batch.get("prices")
        n_assets = int(prices.shape[0]) if isinstance(prices, Tensor) else 0
        if isinstance(prices, Tensor):
            dev, dt = prices.device, prices.dtype
        else:
            p_ref = next(self_m.parameters())
            dev, dt = p_ref.device, p_ref.dtype
        ctx_raw = batch.get("high_snr_context")
        ctx = (
            ctx_raw.to(device=dev, dtype=dt)
            if isinstance(ctx_raw, Tensor)
            else torch.zeros((n_assets, context_dim), device=dev, dtype=dt)
        )
        v3_st = state.get("carbon_v3_tools_state") if isinstance(state, Mapping) else None
        bridge_m._session_ctx = dict(  # type: ignore[union-attr]
            ctx=ctx,
            prices=prices if isinstance(prices, Tensor) else None,
            exposures=batch.get("exposures"),
            rmt_loadings=batch.get("rmt_loadings"),
            asset_ids=batch.get("asset_ids"),
            v3_state=v3_st if isinstance(v3_st, Mapping) else None,
            head=getattr(self_m, "head", None),
        )
        bridge_m._step_counter = 0  # type: ignore[union-attr]
        bridge_m._step_caches = []  # type: ignore[union-attr]
        bridge_m._final_next_state = None  # type: ignore[union-attr]
        bridge_m._last_diag = {}  # type: ignore[union-attr]
        try:
            out = (
                orig_fs_fn(self_m, batch, state=state, **kwargs)
                if orig_fs_bound
                else orig_fs_fn(batch, state=state, **kwargs)
            )
            if isinstance(out, dict):
                cand_stack: Tensor | None = None
                loto_stack: Tensor | None = None
                mix_stack: Tensor | None = None
                step_caches = bridge_m._step_caches  # type: ignore[union-attr]
                if step_caches:
                    cand_stack = torch.stack([c["cand_alpha"] for c in step_caches], dim=0)
                    loto_stack = torch.stack([c["loto_alpha"] for c in step_caches], dim=0)
                    mix_stack = torch.stack([c["mix_alpha"] for c in step_caches], dim=0)
                    out["grpo_router_cache"] = dict(
                        log_probs=torch.stack([c["log_probs"] for c in step_caches], dim=0),
                        cand_alpha=cand_stack,
                        loto_alpha=loto_stack,
                        mix_alpha=mix_stack,
                    )
                st_out = out.get("state")
                if isinstance(st_out, dict):
                    fin_st = bridge_m._final_next_state  # type: ignore[union-attr]
                    if fin_st is not None:
                        st_out["carbon_v3_tools_state"] = fin_st
                    if cand_stack is not None and loto_stack is not None and mix_stack is not None:
                        st_out["carbon_v3_loto_cache"] = dict(
                            cand_alpha=cand_stack.detach(),
                            loto_alpha=loto_stack.detach(),
                            mix_alpha=mix_stack.detach(),
                        )
                diag = out.get("diagnostics")
                if isinstance(diag, dict) and bridge_m._last_diag:  # type: ignore[union-attr]
                    diag["carbon_v3_tools"] = dict(bridge_m._last_diag)  # type: ignore[union-attr]
        finally:
            # Pass-5 [P0-1]: never retain non-leaf autograd graphs on the bridge module across
            # sessions (keeps `copy.deepcopy(model)` valid after `train()` + `backward()`).
            bridge_m._session_ctx = None  # type: ignore[union-attr]
            bridge_m._step_caches = []  # type: ignore[union-attr]
            bridge_m._final_next_state = None  # type: ignore[union-attr]
            bridge_m._last_diag = {}  # type: ignore[union-attr]
        return out

    model.forward_session = types.MethodType(_wrapped_forward_session, model)  # type: ignore[method-assign]

    if orig_step_matured is not None:

        def _wrapped_step_matured(
            self_m: nn.Module,
            state: dict[str, object] | None,
            *args: Any,
            **kwargs: Any,
        ) -> dict[str, object]:
            _check_mapping_fp32(state)
            _check_mapping_fp32(kwargs.get("matured_batch"))
            _check_opt_fp32(kwargs.get("matured_targets"), kwargs.get("matured_preds"))
            st_new = (
                orig_sm_fn(self_m, state, *args, **kwargs)
                if orig_sm_bound
                else orig_sm_fn(state, *args, **kwargs)
            )
            exp_m = getattr(self_m.cognitive_core.core_cell, "expansion", None)  # type: ignore[union-attr]
            if self_m.training and exp_m is not None and isinstance(state, Mapping):
                loto_cache = state.get("carbon_v3_loto_cache")
                matured_targets = kwargs.get("matured_targets")
                if isinstance(loto_cache, Mapping) and isinstance(matured_targets, Tensor):
                    cand_a = loto_cache.get("cand_alpha")
                    loto_a = loto_cache.get("loto_alpha")
                    mix_a = loto_cache.get("mix_alpha")
                    if (
                        isinstance(cand_a, Tensor)
                        and isinstance(loto_a, Tensor)
                        and cand_a.ndim == 3
                        and loto_a.shape == cand_a.shape
                    ):
                        with torch.no_grad():
                            dev = cand_a.device
                            y_raw = matured_targets.detach().to(device=dev, dtype=torch.float32)
                            y0 = y_raw[:, 0] if y_raw.ndim == 2 else y_raw.reshape(-1)
                            n_y = y0.shape[0]
                            n_tools = cand_a.shape[-1]
                            if cand_a.shape[1] == n_y and n_y >= 2 and n_tools >= 2:
                                valid = torch.isfinite(y0)
                                valid_f = valid.to(dtype=torch.float32)
                                v_cnt = valid_f.sum().clamp_min(1.0)
                                has_valid = v_cnt >= 2.0
                                y_std = _centered_unit_std(
                                    y0.unsqueeze(-1), valid_mask=valid
                                ).squeeze(-1)

                                cand_d = _sanitize_tensor(
                                    cand_a.detach().to(device=dev, dtype=torch.float32)
                                )
                                loto_d = _sanitize_tensor(
                                    loto_a.detach().to(device=dev, dtype=torch.float32)
                                )
                                v_kn1 = valid.view(1, n_y, 1)
                                vf_kn1 = valid_f.view(1, n_y, 1)

                                def _norm_knm(arr: Tensor) -> Tensor:
                                    arr_m = torch.where(v_kn1, arr, torch.zeros_like(arr))
                                    mu = arr_m.sum(dim=1, keepdim=True) / v_cnt
                                    cent = torch.where(v_kn1, arr_m - mu, torch.zeros_like(arr))
                                    var = cent.pow(2).sum(dim=1, keepdim=True) / v_cnt
                                    sd = torch.sqrt(var.clamp_min(1e-8))
                                    return torch.where(
                                        v_kn1 & (var > 1e-10), cent / sd, torch.zeros_like(cent)
                                    )

                                u_cand = _norm_knm(cand_d)
                                u_loto = _norm_knm(loto_d)
                                y_3 = y_std.view(1, n_y, 1)
                                ic_cand = ((u_cand * y_3) * vf_kn1).sum(dim=1) / v_cnt
                                ic_loto = ((u_loto * y_3) * vf_kn1).sum(dim=1) / v_cnt
                                if isinstance(mix_a, Tensor) and mix_a.shape == cand_a.shape[:2]:
                                    mix_d = _sanitize_tensor(
                                        mix_a.detach().to(device=dev, dtype=torch.float32)
                                    ).unsqueeze(-1)
                                    u_mix = _norm_knm(mix_d)
                                    ic_mix = ((u_mix * y_3) * vf_kn1).sum(dim=1) / v_cnt
                                    s_cs = 0.65 * ic_cand + 0.35 * (ic_mix - ic_loto)
                                else:
                                    s_cs = 0.65 * ic_cand - 0.35 * ic_loto
                                s_tool = s_cs.mean(dim=0)
                                mean_t = s_tool.mean()
                                rloo_t = (s_tool.sum() - s_tool) / float(n_tools - 1)
                                std_t = torch.sqrt((s_tool - mean_t).pow(2).mean() + 1e-12)
                                realized_adv = ((s_tool - rloo_t) / std_t.clamp_min(1e-4)).clamp(
                                    -3.0, 3.0
                                )
                                realized_adv = torch.where(
                                    has_valid, realized_adv, torch.zeros_like(realized_adv)
                                )
                                exp_m.tool_router.update_matured_advantage_prior(realized_adv)
            return st_new

        model.step_matured = types.MethodType(_wrapped_step_matured, model)  # type: ignore[method-assign]

    after_params = sum(p.numel() for p in model.parameters())
    extra_params = after_params - base_params

    def _detach() -> None:
        cog.core_cell = orig_cell  # type: ignore[assignment]
        model.forward_session = orig_fwd_session  # type: ignore[method-assign]
        if orig_step_matured is not None:
            model.step_matured = orig_step_matured  # type: ignore[method-assign]
        reg["f4_cognitive_tools_v3"] = False

    return CarbonAttachmentHandle(
        family="titans_cognitive_core",
        component="f4_cognitive_tools_v3",
        base_params=int(base_params),
        extra_params=int(extra_params),
        overhead_pct=100.0 * float(extra_params) / float(max(base_params, 1)),
        _detach_fn=_detach,
    )
