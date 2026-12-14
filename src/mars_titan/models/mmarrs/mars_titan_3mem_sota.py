"""TFM Crown-Jewel Original 3-Memory Causal MARS-TITAN v3 (`MarsTitanThreeMemoryV3`).

Systematically transfers and unifies the empirically proven mathematical & DL breakthroughs
from Families 2, 3, and 4 + Wave-3B/4 + DeepCrossAttention directly onto the original
3-Memory Causal MARS-TITAN architecture (Fast/Episodic + Medium/Semantic + Slow/Structural
causal Titans memories), with granular arm-by-arm ablation toggles (`M0..M6`) and Blackwell
(`sm_121` DGX GB10 & `sm_120` RTX PRO 6000) discipline.

Core architectural pillars (strictly pure DL/math, ZERO extra neuroscience):
  1. **`CausalThreeMemoryBank`**: True 3-timescale causal surprise-gated Dual-Axis Titans memory:
     - Memory 1 (Fast / Episodic): high plasticity, fast decay `alpha_1 in [0.18, 0.55]`.
     - Memory 2 (Medium / Semantic): multi-week rotation, medium decay `alpha_2 in [0.04, 0.14]`.
     - Memory 3 (Slow / Structural): long-horizon regime retention, slow decay
       `alpha_3 in [0.005, 0.025]`.
     - Axis 1 solves all 3 cohort proximal ridge normal equations in ONE batched FP32
       `torch.linalg.solve_ex` (`[3*H, d_h, d_h]`) with Row-Huber clipping, Tukey biweight
       outlier rejection (`c=4.685`), CSOS mean orthogonalization, and Frobenius projection.
     - Axis 2 maintains canonical `asset_ids`-indexed 3-timescale per-asset banks (`searchsorted`
       + scatter/merge, 0 host-syncs, ragged IPO/delisting safe).
     - Strict read-before-write causal order: `forward_session(t)` reads ONLY state from `<= t-1`;
       `step_matured` updates memories strictly after session `t` targets mature.
  2. **Wave-3B Data Immunity (`use_set_modality_fusion`)**:
     - `ObservedSlotEncoder` + `MissingnessAwareSetModalityFusion` (works seamlessly on BOTH
       `D0/D1/D2` real splits AND packed `78d/420d` `encoded_v31` triplets; exact `0.0` sensitivity
       and `0` NaNs at `50/90/100%` aux drop).
  3. **Family 2 Pure-Math Transfer (`use_f2_unitary_fhrr_pi`)**:
     - `UnitaryFHRRPhaseBinder`: real-pair 2D Givens orthogonal phase binding (`0` FFTs, exact L2
       norm preservation `<1e-5` FP32 / `<1e-12` FP64) binding `(key, timescale_role)` into
       Memories 2 & 3 to minimize cross-regime superposition crosstalk.
     - `EpistemicPrecisionWriteGate` (`Pi`): causal inverse-noise precision gate scaling write
       rates & diffusive consolidation of Memories 1/2/3 (strongest noise protection on Slow!).
  4. **Family 3 + Wave-4 + DCA Transfer (`use_f3_diffx_loops_routing`)**:
     - `DiffInducedFactorCrossAttention` (`O(N*R)` common-mode factor noise subtraction).
     - Bounded weight-tied refinement loops (`max_loops in {2, 3}`, cap `<= 4`) on
       `ManifoldHyperConnectionLoop` (`mHC` Birkhoff Sinkhorn `n=4`, `||H_res||_2 <= 1`)
       paired with `DynamicDepthMemoryRouter` (GRN-v3 / DCA-style per-asset dynamic routing over
       `[h_raw, mem_fast, mem_med, mem_slow, loop_1..k]`), breaking loop stagnation
       (`lCKA < 0.995`).
     - Optional `use_f3_counterfactual_stress`: `S=5` macro-stress `CounterfactualStressSimulator`.
  5. **Family 4 Transfer (`use_f4_quant_tool_adapter`)**:
     - `CompactQuantToolAdapter`: zero-init residual soft top-k (`k=2/4`) adapter calling 4
       verified zero-sync GPU quant tools (Cross-Sectional Neutralizer, Robust Vol/Tail Estimator,
       Factor Residualizer, Triton FISTA Proximal Shrinkage).

Numerical Stability & Hardware Contract (`write-numerically-stable-kernel`, `sm_120`/`sm_121`):
  - Exact `0` host-device syncs (`audit_zero_host_syncs == 0`), `0` runtime `torch.tensor()` calls.
  - All reductions, variances (two-pass centered), softmaxes (shift-by-max), Givens rotations,
    proximal ridge solves, Sinkhorn projections, and FISTA iterations execute in master FP32/FP64
    inside `_autocast_disabled`.
  - Pre-mask NaN/Inf isolation via `torch.where` prevents `0 * NaN` backward gradient leaks.
  - Strictly separate `US` vs `CN` markets (`FM-8`), exact `N=0` empty cross-section safety,
    full `full_history_train.py`, `DeepLearningGeometryProbe`, `muP`, and `torch.compile` support.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
from torch import nn
from torch.nn import functional as F

from mars_titan.data.market_physics_v4_gpu import gaussian_rank_features
from mars_titan.evaluation.metacognitive_agent import DifferentiablePortfolioLayer

from .blackwell_kernels import fused_cross_sectional_zscore_clip, fused_neuromod_update
from .cognitive_core import DifferentiableQuantToolbox
from .config import DEFAULT_HORIZONS, DEFAULT_QUANTILES, VALID_MARKETS
from .counterfactual_sim import CounterfactualStressSimulator, prepare_cf_factor_cache
from .deep_cross_attention_sota import (
    DeepCrossAttentionQKVRouter,
    DepthRoutingMixer,
    _run_xasset_attn_qkv,
)
from .dl_training_sota import RMSNormSOTA, SwiGLUFFN, build_norm_layer
from .frontier_modules_sota import (
    DiffInducedFactorCrossAttention,
    MissingnessAwareSetModalityFusion,
    ObservedSlotEncoder,
    _resolve_modality_mask_bool_zero_sync,
    _standardize_factor_concat_masked,
)
from .granular_heads import MultiHorizonGranularHead
from .mor_loom_pc import FinancialEnergyVerifier
from .wave4_innovations_sota import ManifoldHyperConnectionLoop

__all__ = [
    "MARS_TITAN_3MEM_ARMS",
    "CausalThreeMemoryBank",
    "CompactQuantToolAdapter",
    "DynamicDepthMemoryRouter",
    "EpistemicPrecisionWriteGate",
    "MarsTitan3MemConfig",
    "MarsTitanThreeMemoryV3",
    "UnitaryFHRRPhaseBinder",
    "build_mars_titan_3mem_v3",
    "fhrr_bind",
    "fhrr_unbind",
]

# CX-06: Separate sentinel (1 << 62) strictly above MAX_VALID_ASSET_UID = (1 << 62) - 1
_ASSET_ID_SENTINEL: int = 1 << 62
_DEFAULT_MAX_ASSET_TABLE: int = 32768
_MAX_LOOP_CAP: int = 4
_ASSET_BANK_KEYS: tuple[str, ...] = ("B_fast", "B_fast_mom", "B_med", "B_slow")


# ---------------------------------------------------------------------------
# Internal Master-Precision, Context & Masked Softmax Utilities (0 Host-Syncs)
# ---------------------------------------------------------------------------


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Promote BF16/FP16 to FP32 master precision while preserving FP64 references."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


def _inv_softplus(value: float) -> float:
    """Numerically stable inverse of `softplus` for positive parameter initialization."""
    v = max(float(value), 1e-6)
    return v if v > 20.0 else math.log(math.expm1(v))


def _stable_masked_softmax(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    dim: int = -1,
) -> torch.Tensor:
    """Shift-by-max masked softmax in master precision with zero `-inf + inf` NaN leaks."""
    has_any = valid_mask.any(dim=dim, keepdim=True)
    neg_inf = torch.full_like(logits, float("-inf"))
    raw_max = torch.where(valid_mask, logits, neg_inf).max(dim=dim, keepdim=True).values
    safe_max = torch.where(has_any, raw_max, torch.zeros_like(raw_max))
    shifted = torch.where(valid_mask, logits - safe_max, torch.zeros_like(logits))
    exp_s = torch.where(valid_mask, torch.exp(shifted), torch.zeros_like(logits))
    denom = exp_s.sum(dim=dim, keepdim=True).clamp_min(1e-12)
    return torch.where(valid_mask & has_any, exp_s / denom, torch.zeros_like(logits))


def _make_norm(norm_kind: str, dim: int, *, eps: float = 1e-6) -> nn.Module:
    if str(norm_kind).lower() == "layernorm":
        return nn.LayerNorm(int(dim), eps=float(eps))
    return build_norm_layer(str(norm_kind).lower(), int(dim), eps=float(eps))  # type: ignore[arg-type]


def _align_vector_by_asset_ids(
    cur_ids: torch.Tensor,
    prev_ids: torch.Tensor,
    prev_vec: torch.Tensor,
) -> torch.Tensor:
    """Align a 1D `[M]` vector (`w_prev`) to `cur_ids [N]` via `searchsorted` (IPOs -> 0)."""
    device, dtype = prev_vec.device, prev_vec.dtype
    c_ids = cur_ids.to(device=device, dtype=torch.long).reshape(-1)
    p_ids = prev_ids.to(device=device, dtype=torch.long).reshape(-1)
    if p_ids.shape[0] == 0 or c_ids.shape[0] == 0:
        return torch.zeros(c_ids.shape[0], device=device, dtype=dtype)
    sort_idx = torch.argsort(p_ids)
    p_sorted = p_ids[sort_idx]
    v_sorted = prev_vec[sort_idx]
    pos = torch.searchsorted(p_sorted, c_ids)
    pos_safe = pos.clamp(max=p_sorted.shape[0] - 1)
    c_real = (c_ids >= 0) & (c_ids < _ASSET_ID_SENTINEL)
    p_real = (p_sorted >= 0) & (p_sorted < _ASSET_ID_SENTINEL)
    matched = c_real & (pos < p_sorted.shape[0]) & p_real[pos_safe] & (p_sorted[pos_safe] == c_ids)
    return torch.where(matched, v_sorted[pos_safe], torch.zeros_like(v_sorted[pos_safe]))


# ---------------------------------------------------------------------------
# 1. Family 2 Pure-Math Transfers: Real-Pair Unitary FHRR & Epistemic Pi Gate
# ---------------------------------------------------------------------------


def _fhrr_unit_pairs(role: torch.Tensor) -> torch.Tensor:
    """Normalize real pairs `(re, im)` to unit-modulus 2D Givens cosines/sines (0 FFTs)."""
    d = role.shape[-1]
    n_pairs = d // 2
    if n_pairs == 0:
        return torch.ones((*role.shape[:-1], 0, 2), device=role.device, dtype=role.dtype)
    calc_dt = _calc_dtype(role.dtype)
    with _autocast_disabled(role.device):
        r_c = role[..., : 2 * n_pairs].to(dtype=calc_dt)
        r_c = torch.where(torch.isfinite(r_c), r_c, torch.zeros_like(r_c))
        pairs = r_c.reshape(*role.shape[:-1], n_pairs, 2)
        sq = (pairs * pairs).sum(dim=-1, keepdim=True)
        norm = torch.sqrt(sq.clamp_min(1e-12))
        unit = pairs / norm
        ident = torch.zeros_like(pairs)
        ident[..., 0] = 1.0
        out = torch.where(sq > 1e-12, unit, ident)
    return out.to(dtype=role.dtype)


def fhrr_bind(x: torch.Tensor, role: torch.Tensor) -> torch.Tensor:
    """Norm-preserving 2D Givens real-pair FHRR binding (`||bind(x, r)||_2 == ||x||_2`, 0 FFTs)."""
    d = x.shape[-1]
    n_pairs = d // 2
    if n_pairs == 0 or x.numel() == 0:
        return x
    orig_dt = x.dtype
    calc_dt = _calc_dtype(orig_dt)
    with _autocast_disabled(x.device):
        x_c = x.to(dtype=calc_dt)
        r_c = role.to(device=x.device, dtype=calc_dt)
        x_p = x_c[..., : 2 * n_pairs].reshape(*x_c.shape[:-1], n_pairs, 2)
        r_u = _fhrr_unit_pairs(r_c[..., : 2 * n_pairs])
        xr, xi = x_p[..., 0], x_p[..., 1]
        rr, ri = r_u[..., 0], r_u[..., 1]
        out_r = xr * rr - xi * ri
        out_i = xr * ri + xi * rr
        out_even = torch.stack([out_r, out_i], dim=-1).reshape(*x_c.shape[:-1], 2 * n_pairs)
        if 2 * n_pairs < d:
            out_c = torch.cat([out_even, x_c[..., 2 * n_pairs :]], dim=-1)
        else:
            out_c = out_even
    return out_c.to(dtype=orig_dt)


def fhrr_unbind(bound: torch.Tensor, role: torch.Tensor) -> torch.Tensor:
    """Exact transpose inverse of `fhrr_bind` (`fhrr_unbind(fhrr_bind(x, r), r) == x`, 0 FFTs)."""
    d = bound.shape[-1]
    n_pairs = d // 2
    if n_pairs == 0 or bound.numel() == 0:
        return bound
    orig_dt = bound.dtype
    calc_dt = _calc_dtype(orig_dt)
    with _autocast_disabled(bound.device):
        b_c = bound.to(dtype=calc_dt)
        r_c = role.to(device=bound.device, dtype=calc_dt)
        b_p = b_c[..., : 2 * n_pairs].reshape(*b_c.shape[:-1], n_pairs, 2)
        r_u = _fhrr_unit_pairs(r_c[..., : 2 * n_pairs])
        br, bi = b_p[..., 0], b_p[..., 1]
        rr, ri = r_u[..., 0], r_u[..., 1]
        out_r = br * rr + bi * ri
        out_i = bi * rr - br * ri
        out_even = torch.stack([out_r, out_i], dim=-1).reshape(*b_c.shape[:-1], 2 * n_pairs)
        if 2 * n_pairs < d:
            out_c = torch.cat([out_even, b_c[..., 2 * n_pairs :]], dim=-1)
        else:
            out_c = out_even
    return out_c.to(dtype=orig_dt)


class UnitaryFHRRPhaseBinder(nn.Module):
    """Orthogonal 2D-Givens phase binder for `(key, timescale_role, regime)` in Memories 2 & 3."""

    def __init__(
        self,
        head_dim: int,
        *,
        n_heads: int = 4,
        context_dim: int = 8,
    ) -> None:
        super().__init__()
        if head_dim < 2:
            raise ValueError(f"head_dim must be >= 2; got {head_dim}")
        self.head_dim = int(head_dim)
        self.n_heads = int(n_heads)
        self.context_dim = int(context_dim)

        # Deterministic orthogonal initial phase roles for Medium (Semantic) & Slow (Structural)
        n_pairs = self.head_dim // 2
        h_idx = torch.arange(self.n_heads, dtype=torch.float64).unsqueeze(1)
        p_idx = torch.arange(n_pairs, dtype=torch.float64).unsqueeze(0)
        theta_med = (math.pi * (0.25 + 0.37 * (p_idx + 1.0) + 0.19 * h_idx)) % (2.0 * math.pi)
        theta_slow = (math.pi * (0.75 + 0.61 * (p_idx + 1.0) + 0.43 * h_idx)) % (2.0 * math.pi)

        def _angles_to_role(angles: torch.Tensor) -> torch.Tensor:
            pairs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1).reshape(
                self.n_heads, 2 * n_pairs
            )
            if 2 * n_pairs < self.head_dim:
                pad = torch.ones((self.n_heads, self.head_dim - 2 * n_pairs), dtype=torch.float64)
                pairs = torch.cat([pairs, pad], dim=-1)
            return pairs.to(dtype=torch.float32)

        self.role_med_emb = nn.Parameter(_angles_to_role(theta_med))
        self.role_slow_emb = nn.Parameter(_angles_to_role(theta_slow))

        # Light regime phase modulation (small init -> orthogonal base roles dominate at step 0)
        if self.context_dim > 0:
            self.regime_phase_proj = nn.Linear(self.context_dim, 2 * self.n_heads * self.head_dim)
            nn.init.normal_(self.regime_phase_proj.weight, std=0.05 / math.sqrt(self.context_dim))
            nn.init.zeros_(self.regime_phase_proj.bias)
        else:
            self.regime_phase_proj = None

    def _effective_role(
        self,
        timescale: Literal["medium", "slow"],
        *,
        regime_vec: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
        n_seq: int | None = None,
    ) -> torch.Tensor:
        base = (self.role_med_emb if timescale == "medium" else self.role_slow_emb).to(
            device=device, dtype=dtype
        )
        if self.regime_phase_proj is not None and regime_vec is not None:
            calc_dt = _calc_dtype(dtype)
            with _autocast_disabled(device):
                rv_raw = regime_vec.detach().to(device=device, dtype=calc_dt)
                rv_clean = torch.where(
                    torch.isfinite(rv_raw), rv_raw.clamp(-8.0, 8.0), torch.zeros_like(rv_raw)
                )
                w = self.regime_phase_proj.weight.to(device=device, dtype=calc_dt)
                b = self.regime_phase_proj.bias.to(device=device, dtype=calc_dt)
                if (
                    rv_clean.ndim == 2
                    and n_seq is not None
                    and int(rv_clean.shape[0]) == int(n_seq)
                    and int(rv_clean.shape[1]) == self.context_dim
                ):
                    delta_2d = F.linear(rv_clean, w, b).view(
                        int(n_seq), 2, self.n_heads, self.head_dim
                    )
                    sel_2d = delta_2d[:, 0] if timescale == "medium" else delta_2d[:, 1]
                    d_role_2d = 0.25 * torch.tanh(sel_2d).transpose(0, 1)  # [H, N, d_h]
                    return (base.unsqueeze(1).to(dtype=calc_dt) + d_role_2d).to(dtype=dtype)
                rv = (
                    rv_clean.mean(dim=0)
                    if (rv_clean.ndim == 2 and int(rv_clean.shape[1]) == self.context_dim)
                    else rv_clean.reshape(-1)
                )
                if rv.shape[0] == self.context_dim:
                    delta = F.linear(rv, w, b).view(2, self.n_heads, self.head_dim)
                    d_role = 0.25 * torch.tanh(delta[0] if timescale == "medium" else delta[1])
                    base = (base.to(dtype=calc_dt) + d_role).to(dtype=dtype)
        return base.unsqueeze(1)  # [H, 1, d_h]

    def bind_timescale(
        self,
        k_h: torch.Tensor,
        *,
        timescale: Literal["medium", "slow"],
        regime_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bind multi-head keys/queries `[H, N, d_h]` with orthogonal timescale+regime phase."""
        n_seq = int(k_h.shape[1]) if k_h.ndim >= 3 else None
        role = self._effective_role(
            timescale, regime_vec=regime_vec, device=k_h.device, dtype=k_h.dtype, n_seq=n_seq
        )
        return fhrr_bind(k_h, role)

    def bind_flat(
        self,
        x: torch.Tensor,
        *,
        timescale: Literal["medium", "slow"],
        regime_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bind flat `[N, H*d_h]` vectors head-wise with orthogonal timescale+regime phase."""
        n_assets = x.shape[0]
        if n_assets == 0:
            return x
        x_h = x.view(n_assets, self.n_heads, self.head_dim).transpose(0, 1)
        b_h = self.bind_timescale(x_h, timescale=timescale, regime_vec=regime_vec)
        return b_h.transpose(0, 1).contiguous().view(n_assets, self.n_heads * self.head_dim)


class EpistemicPrecisionWriteGate(nn.Module):
    """Statistical inverse-noise precision gate `Pi` protecting Semantic & Structural memories.

    Strictly DL/statistical (ZERO neuroscience): computes timescale-ordered precision multipliers
    `pi_session [3]` and per-asset `pi_asset [N, 3]` in `[pi_min_m, 1.0]` with
    `sensitivity_slow > sensitivity_med > sensitivity_fast > 0` so high-noise / high-epistemic
    sessions suppress writes to Slow & Medium memories while letting Fast capture immediate shocks.
    """

    def __init__(
        self,
        context_dim: int = 8,
        *,
        n_modalities: int = 5,
        pi_mins: tuple[float, float, float] = (0.20, 0.08, 0.02),
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.n_modalities = int(n_modalities)
        self.register_buffer("pi_mins", torch.tensor(pi_mins, dtype=torch.float32))

        # Strictly positive timescale-ordered noise sensitivities: fast < med < slow
        self.noise_sens_raw = nn.Parameter(
            torch.tensor(
                [_inv_softplus(0.25), _inv_softplus(1.0), _inv_softplus(2.8)],
                dtype=torch.float32,
            )
        )
        self.epist_sens_raw = nn.Parameter(
            torch.tensor(
                [_inv_softplus(1.0), _inv_softplus(4.0), _inv_softplus(10.0)],
                dtype=torch.float32,
            )
        )
        self.miss_sens_raw = nn.Parameter(
            torch.tensor(
                [_inv_softplus(0.15), _inv_softplus(0.60), _inv_softplus(1.20)],
                dtype=torch.float32,
            )
        )

        # Lightweight bounded context gate (`router_` prefix -> 1.0x LR under muP)
        in_d = max(1, self.context_dim) + 2
        hid = max(8, min(32, in_d * 2))
        self.router_pi_norm = RMSNormSOTA(in_d)
        self.router_pi_fc1 = nn.Linear(in_d, hid)
        self.router_pi_fc2 = nn.Linear(hid, 3)
        nn.init.normal_(self.router_pi_fc2.weight, std=0.02)
        nn.init.constant_(self.router_pi_fc2.bias, 0.5)

    def forward(
        self,
        *,
        session_noise_ratio: torch.Tensor,
        epistemic_uncertainty: torch.Tensor | None = None,
        mod_mask: torch.Tensor | None = None,
        ctx: torch.Tensor | None = None,
        n_assets: int | None = None,
        row_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Return `(pi_session [3], pi_asset [N, 3], diag)` in FP32 master precision."""
        device = session_noise_ratio.device
        calc_dt = _calc_dtype(session_noise_ratio.dtype)
        with _autocast_disabled(device):
            if n_assets is None:
                if epistemic_uncertainty is not None:
                    n_assets = int(epistemic_uncertainty.shape[0])
                elif ctx is not None:
                    n_assets = int(ctx.shape[0])
                elif mod_mask is not None:
                    n_assets = int(mod_mask.shape[0])
                else:
                    n_assets = 0

            pi_min = self.pi_mins.to(device=device, dtype=calc_dt)  # [3]
            beta_noise = F.softplus(self.noise_sens_raw.to(device=device, dtype=calc_dt))
            beta_epist = F.softplus(self.epist_sens_raw.to(device=device, dtype=calc_dt))
            beta_miss = F.softplus(self.miss_sens_raw.to(device=device, dtype=calc_dt))

            # Enforce strict timescale ordering fast <= med <= slow monotonically
            b_fast = beta_noise[0]
            b_med = b_fast + beta_noise[1]
            b_slow = b_med + beta_noise[2]
            b_noise_ord = torch.stack([b_fast, b_med, b_slow], dim=0)

            e_fast = beta_epist[0]
            e_med = e_fast + beta_epist[1]
            e_slow = e_med + beta_epist[2]
            b_epist_ord = torch.stack([e_fast, e_med, e_slow], dim=0)

            nr_raw = session_noise_ratio.detach().to(device=device, dtype=calc_dt).reshape(())
            nr = torch.where(torch.isfinite(nr_raw), nr_raw, torch.ones_like(nr_raw)).clamp(
                0.0, 50.0
            )
            # Smooth softplus keeps live grads flowing into `noise_sens_raw` even on calm sessions
            excess_noise = F.softplus(nr - 1.0, beta=4.0)

            if n_assets == 0:
                pi_stat = 1.0 / (1.0 + b_noise_ord * excess_noise)
                pi_sess = pi_min + (1.0 - pi_min) * pi_stat
                pi_asset = torch.empty((0, 3), device=device, dtype=calc_dt)
                diag = dict(
                    pi_fast=pi_sess[0].detach(),
                    pi_med=pi_sess[1].detach(),
                    pi_slow=pi_sess[2].detach(),
                )
                return pi_sess, pi_asset, diag

            if epistemic_uncertainty is not None and epistemic_uncertainty.shape[0] == n_assets:
                ep_raw = epistemic_uncertainty.detach().to(device=device, dtype=calc_dt)
                ep_1d = ep_raw[:, 0] if ep_raw.ndim >= 2 else ep_raw.reshape(n_assets)
                ep_clean = torch.where(
                    torch.isfinite(ep_1d), ep_1d.clamp(0.0, 10.0), torch.zeros_like(ep_1d)
                )
            else:
                ep_clean = torch.zeros(n_assets, device=device, dtype=calc_dt)

            if mod_mask is not None and mod_mask.shape[0] == n_assets:
                mm = mod_mask.detach().to(device=device, dtype=calc_dt)
                mm_clean = torch.where(torch.isfinite(mm), mm.clamp(0.0, 1.0), torch.zeros_like(mm))
                miss_frac = (1.0 - mm_clean.mean(dim=-1)).clamp(0.0, 1.0)
            else:
                miss_frac = torch.zeros(n_assets, device=device, dtype=calc_dt)

            if ctx is not None and ctx.shape[0] == n_assets and ctx.shape[-1] == self.context_dim:
                ctx_raw = ctx.detach().to(device=device, dtype=calc_dt)
                ctx_c = torch.where(
                    torch.isfinite(ctx_raw), ctx_raw.clamp(-8.0, 8.0), torch.zeros_like(ctx_raw)
                )
            else:
                ctx_c = torch.zeros(
                    (n_assets, max(1, self.context_dim)), device=device, dtype=calc_dt
                )

            rm_1d: torch.Tensor | None = None
            rm_cnt: torch.Tensor | None = None
            if row_mask is not None and int(row_mask.shape[0]) == n_assets:
                rm_1d = row_mask.detach().to(device=device, dtype=calc_dt).reshape(n_assets)
                rm_cnt = rm_1d.sum().clamp_min(1.0)
                ep_sess = (ep_clean * rm_1d).sum() / rm_cnt
                miss_sess = (miss_frac * rm_1d).sum() / rm_cnt
            else:
                ep_sess = ep_clean.mean()
                miss_sess = miss_frac.mean()

            # Learned bounded context precision factor g_ctx in [0.5, 1.0]
            phi = torch.cat(
                [ctx_c, ep_clean.unsqueeze(-1), miss_frac.unsqueeze(-1)], dim=-1
            )  # [N, C+2]
            phi_n = self.router_pi_norm(phi)
            h_pi = F.silu(
                F.linear(
                    phi_n,
                    self.router_pi_fc1.weight.to(device=device, dtype=calc_dt),
                    self.router_pi_fc1.bias.to(device=device, dtype=calc_dt),
                )
            )
            g_asset = 0.5 + 0.5 * torch.sigmoid(
                F.linear(
                    h_pi,
                    self.router_pi_fc2.weight.to(device=device, dtype=calc_dt),
                    self.router_pi_fc2.bias.to(device=device, dtype=calc_dt),
                )
            )  # [N, 3]
            if rm_1d is not None and rm_cnt is not None:
                g_sess = (g_asset * rm_1d.unsqueeze(-1)).sum(dim=0) / rm_cnt
            else:
                g_sess = g_asset.mean(dim=0)  # [3]

            # Inverse-variance precision damping (strictly monotonic decreasing in noise/epist/miss)
            pi_stat_sess = 1.0 / (
                1.0 + b_noise_ord * excess_noise + b_epist_ord * ep_sess + beta_miss * miss_sess
            )
            pi_sess = pi_min + (1.0 - pi_min) * pi_stat_sess * g_sess

            pi_stat_asset = 1.0 / (
                1.0
                + b_noise_ord.unsqueeze(0) * excess_noise
                + b_epist_ord.unsqueeze(0) * ep_clean.unsqueeze(-1)
                + beta_miss.unsqueeze(0) * miss_frac.unsqueeze(-1)
            )
            pi_asset = pi_min.unsqueeze(0) + (1.0 - pi_min.unsqueeze(0)) * pi_stat_asset * g_asset

            diag = dict(
                pi_fast=pi_sess[0].detach(),
                pi_med=pi_sess[1].detach(),
                pi_slow=pi_sess[2].detach(),
                noise_ratio=nr.detach(),
            )
        return pi_sess, pi_asset, diag


# ---------------------------------------------------------------------------
# 2. Core: True 3-Timescale Causal Surprise-Gated Dual-Axis Titans Memory Bank
# ---------------------------------------------------------------------------


class CausalThreeMemoryBank(nn.Module):
    """True 3-Memory Causal Titans Core (Fast/Episodic, Medium/Semantic, Slow/Structural).

    Maintains 3 genuinely distinct timescale-ordered Dual-Axis causal memories:
      - **Axis 1 (Cohort Associative Fast Weights)**: `M_fast`, `M_med`, `M_slow [H, d_h, d_h]`
        solved jointly via a SINGLE batched FP32 proximal ridge normal equation (`solve_ex`)
        with Row-Huber clipping, Tukey biweight outlier rejection (`c=4.685`), CSOS mean
        orthogonalization, and Frobenius projection (`<= m_max`).
      - **Axis 2 (Per-Asset Ragged Banks)**: `B_fast`, `B_fast_mom`, `B_med`, `B_slow [M_tab, D]`
        indexed canonically by sorted `asset_ids` (`searchsorted` + scatter/merge, 0 host-syncs).
      - **Optional Family 2 Math Transfer (`use_f2_unitary_fhrr_pi`)**:
        * Real-pair unitary FHRR binding `(key, timescale_role, regime)` on Memories 2 & 3.
        * Epistemic precision write-gating `Pi` suppressing noisy writes & diffusive consolidation.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_heads: int = 4,
        context_dim: int = 8,
        alpha_fast_range: tuple[float, float] = (0.18, 0.55),
        alpha_med_range: tuple[float, float] = (0.04, 0.14),
        alpha_slow_range: tuple[float, float] = (0.005, 0.025),
        theta_max_fast: float = 0.30,
        theta_max_med: float = 0.16,
        theta_max_slow: float = 0.06,
        eta_hi: float = 0.90,
        huber_delta: float = 1.0,
        tukey_c: float = 4.685,
        m_max: float = 10.0,
        norm_kind: str = "rmsnorm",
        use_f2_unitary_fhrr_pi: bool = False,
        use_fused_blackwell_kernels: bool = True,
        max_asset_table: int = _DEFAULT_MAX_ASSET_TABLE,
        use_3mem_delta_erasure: bool = False,
        use_3mem_causal_consolidation: bool = False,
        use_3mem_peer_coldstart: bool = False,
        use_f1_semigroup_clock: bool = False,
        f1_write_ball_cap: float = 10.0,
    ) -> None:
        super().__init__()
        if n_heads < 1 or hidden_dim % n_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by n_heads={n_heads}")
        self.hidden_dim = int(hidden_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.hidden_dim // self.n_heads
        self.context_dim = int(context_dim)
        self.alpha_fast_range = (float(alpha_fast_range[0]), float(alpha_fast_range[1]))
        self.alpha_med_range = (float(alpha_med_range[0]), float(alpha_med_range[1]))
        self.alpha_slow_range = (float(alpha_slow_range[0]), float(alpha_slow_range[1]))
        self.theta_max_fast = float(theta_max_fast)
        self.theta_max_med = float(theta_max_med)
        self.theta_max_slow = float(theta_max_slow)
        self.eta_hi = float(eta_hi)
        self.huber_delta = float(huber_delta)
        self.tukey_c = float(tukey_c)
        self.m_max = float(m_max)
        self.use_f2_unitary_fhrr_pi = bool(use_f2_unitary_fhrr_pi)
        self.use_fused_blackwell_kernels = bool(use_fused_blackwell_kernels)
        self.max_asset_table = max(1, int(max_asset_table))
        self.use_3mem_delta_erasure = bool(use_3mem_delta_erasure)
        self.use_3mem_causal_consolidation = bool(use_3mem_causal_consolidation)
        self.use_3mem_peer_coldstart = bool(use_3mem_peer_coldstart)
        self.use_f1_semigroup_clock = bool(use_f1_semigroup_clock)
        self.f1_write_ball_cap = float(f1_write_ball_cap)

        self.register_buffer(
            "_alpha_lo",
            torch.tensor(
                [self.alpha_fast_range[0], self.alpha_med_range[0], self.alpha_slow_range[0]],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "_alpha_span",
            torch.tensor(
                [
                    self.alpha_fast_range[1] - self.alpha_fast_range[0],
                    self.alpha_med_range[1] - self.alpha_med_range[0],
                    self.alpha_slow_range[1] - self.alpha_slow_range[0],
                ],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "_theta_max",
            torch.tensor(
                [self.theta_max_fast, self.theta_max_med, self.theta_max_slow],
                dtype=torch.float32,
            ),
        )
        # Non-persistent continuous decay-rate bounds lambda = -log(1 - alpha) > 0
        # (persistent=False keeps strict=True frozen checkpoint compatibility!)
        _lam_lo = [
            -math.log1p(-self.alpha_fast_range[0]),
            -math.log1p(-self.alpha_med_range[0]),
            -math.log1p(-self.alpha_slow_range[0]),
        ]
        _lam_hi = [
            -math.log1p(-self.alpha_fast_range[1]),
            -math.log1p(-self.alpha_med_range[1]),
            -math.log1p(-self.alpha_slow_range[1]),
        ]
        self.register_buffer(
            "_lambda_lo",
            torch.tensor(_lam_lo, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_lambda_span",
            torch.tensor(
                [hi - lo for lo, hi in zip(_lam_lo, _lam_hi, strict=True)],
                dtype=torch.float32,
            ),
            persistent=False,
        )

        # Associative Q / K / V projections (BPTT-trainable)
        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)

        # Cohort gates for all 3 timescales x H heads (6 * H outputs: 3 alpha + 3 theta)
        self.router_mkt_gates = nn.Linear(self.hidden_dim, 6 * self.n_heads)
        nn.init.normal_(self.router_mkt_gates.weight, std=0.05)
        with torch.no_grad():
            self.router_mkt_gates.bias[: 3 * self.n_heads].fill_(0.0)
            self.router_mkt_gates.bias[3 * self.n_heads :].fill_(0.5)

        # Per-asset gates for Fast/Med/Slow (alpha/eta/theta_fast, theta_med, theta_slow)
        self.router_asset_gates = nn.Linear(self.hidden_dim, 5 * self.hidden_dim)
        nn.init.normal_(self.router_asset_gates.weight, std=0.05 / math.sqrt(self.hidden_dim))
        nn.init.zeros_(self.router_asset_gates.bias)

        # Shock-adaptive timescale readout blending weights (used when F3 dynamic routing is OFF)
        self.router_scale_logits = nn.Parameter(torch.tensor([0.5, 0.2, -0.1], dtype=torch.float32))
        self.shock_shift_gain = nn.Parameter(torch.tensor(0.65, dtype=torch.float32))

        # Per-timescale readout normalization & multiplicative asset gate
        self.mkt_read_norm = _make_norm(norm_kind, self.hidden_dim)
        self.asset_read_norm = _make_norm(norm_kind, self.hidden_dim)
        self.read_gate = nn.Linear(self.hidden_dim, self.hidden_dim)
        nn.init.normal_(self.read_gate.weight, std=0.05)
        nn.init.constant_(self.read_gate.bias, 1.0)

        self.fast_norm = _make_norm(norm_kind, self.hidden_dim)
        self.med_norm = _make_norm(norm_kind, self.hidden_dim)
        self.slow_norm = _make_norm(norm_kind, self.hidden_dim)

        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.05 / math.sqrt(self.hidden_dim))

        # Optional Family 2 pure-math modules: Unitary FHRR binder + Epistemic Precision Pi gate
        if self.use_f2_unitary_fhrr_pi:
            self.fhrr_binder: UnitaryFHRRPhaseBinder | None = UnitaryFHRRPhaseBinder(
                self.head_dim, n_heads=self.n_heads, context_dim=self.context_dim
            )
            self.pi_gate: EpistemicPrecisionWriteGate | None = EpistemicPrecisionWriteGate(
                context_dim=self.context_dim, n_modalities=5
            )
        else:
            self.fhrr_binder = None
            self.pi_gate = None

        # Frontier 2025-2026 3-Memory Core Upgrades (pure DL/neural-memory theory, 0 syncs):
        # Upgrade A: Gated DeltaNet Selective Erasure + Yaad fat-tail damping
        self.register_buffer("_delta_cap", torch.tensor([0.85, 0.55, 0.28], dtype=torch.float32))
        if self.use_3mem_delta_erasure:
            self.router_delta_gate: nn.Linear | None = nn.Linear(self.hidden_dim, 3 * self.n_heads)
            nn.init.normal_(self.router_delta_gate.weight, std=0.05)
            nn.init.constant_(self.router_delta_gate.bias, 0.4)
            self.router_asset_delta_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor([0.6, 0.2, -0.2], dtype=torch.float32)
            )
        else:
            self.router_delta_gate = None
            self.router_asset_delta_raw = None

        # Upgrade B: Hierarchical Causal Surprise Consolidation Fast -> Med -> Slow
        if self.use_3mem_causal_consolidation:
            self.router_cons_beta_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor([3.5, 3.5], dtype=torch.float32)
            )
            self.router_cons_bias: nn.Parameter | None = nn.Parameter(
                torch.tensor([-0.3, -0.3], dtype=torch.float32)
            )
        else:
            self.router_cons_beta_raw = None
            self.router_cons_bias = None

        # Upgrade C: Cross-Sectional Peer-Prior Cold-Start Blending for unseen/IPO assets
        if self.use_3mem_peer_coldstart:
            self.router_coldstart_tau_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(5.0, dtype=torch.float32)
            )
            self.peer_prior_proj: nn.Linear | None = nn.Linear(
                self.hidden_dim, self.hidden_dim, bias=False
            )
            with torch.no_grad():
                nn.init.eye_(self.peer_prior_proj.weight)
                self.peer_prior_proj.weight.mul_(0.5)
        else:
            self.router_coldstart_tau_raw = None
            self.peer_prior_proj = None

    def init_state(
        self,
        n_assets: int,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        asset_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Initialize all 3 causal timescale memory states (cohort + per-asset + error EMA)."""
        calc_dt = _calc_dtype(dtype)
        z_m = torch.zeros(
            (self.n_heads, self.head_dim, self.head_dim), device=device, dtype=calc_dt
        )
        z_b = torch.zeros((n_assets, self.hidden_dim), device=device, dtype=dtype)
        st: dict[str, torch.Tensor] = dict(
            M_fast=z_m.clone(),
            M_med=z_m.clone(),
            M_slow=z_m.clone(),
            B_fast=z_b.clone(),
            B_fast_mom=z_b.clone(),
            B_med=z_b.clone(),
            B_slow=z_b.clone(),
            err_ema=torch.zeros((), device=device, dtype=calc_dt),
            err_var=torch.full((), 1e-2, device=device, dtype=calc_dt),
            err_steps=torch.zeros((), device=device, dtype=calc_dt),
            last_shock_z=torch.zeros((), device=device, dtype=calc_dt),
            table_step=torch.zeros((), device=device, dtype=torch.long),
        )
        if asset_ids is not None:
            cur_ids = asset_ids.to(device=device, dtype=torch.long).reshape(-1)
            if cur_ids.shape[0] > 0:
                valid_init = (cur_ids >= 0) & (cur_ids < _ASSET_ID_SENTINEL)
                clean_init_ids = torch.where(
                    valid_init, cur_ids, torch.full_like(cur_ids, _ASSET_ID_SENTINEL)
                )
                sort_idx = torch.argsort(clean_init_ids, stable=True)
                sorted_ids = clean_init_ids[sort_idx]
                st["asset_ids"] = sorted_ids
                st["asset_last_seen"] = torch.where(
                    (sorted_ids >= 0) & (sorted_ids < _ASSET_ID_SENTINEL),
                    torch.ones_like(sorted_ids),
                    torch.zeros_like(sorted_ids),
                )
                st["asset_seen_count"] = torch.zeros(
                    (sorted_ids.shape[0],), device=device, dtype=calc_dt
                )
            else:
                st["asset_ids"] = cur_ids
                st["asset_last_seen"] = torch.empty((0,), device=device, dtype=torch.long)
                st["asset_seen_count"] = torch.empty((0,), device=device, dtype=calc_dt)
        return st

    @staticmethod
    def detach_state(state: dict[str, torch.Tensor] | None) -> dict[str, torch.Tensor] | None:
        if state is None:
            return None
        return {k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in state.items()}

    @staticmethod
    def _gather_asset_banks(
        state: dict[str, torch.Tensor],
        cur_ids: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
        hidden_dim: int,
        extra_keys: tuple[str, ...] = (),
    ) -> dict[str, torch.Tensor]:
        """Gather Axis-2 banks (+ optional seen_count & EMA banks) by `asset_ids` (0 syncs)."""
        n_assets = cur_ids.shape[0]
        zeros = torch.zeros((n_assets, hidden_dim), device=device, dtype=dtype)
        sc_dt = _calc_dtype(dtype)
        all_keys = _ASSET_BANK_KEYS + extra_keys
        table_ids = state["asset_ids"].to(device=device, dtype=torch.long).reshape(-1)
        if table_ids.shape[0] == 0 or n_assets == 0:
            out_z = {k: zeros.clone() for k in all_keys}
            out_z["asset_seen_count"] = torch.zeros((n_assets,), device=device, dtype=sc_dt)
            return out_z

        idx = torch.searchsorted(table_ids, cur_ids)
        idx_safe = idx.clamp(max=table_ids.shape[0] - 1)
        matched = (
            (cur_ids >= 0)
            & (cur_ids < _ASSET_ID_SENTINEL)
            & (idx < table_ids.shape[0])
            & (table_ids[idx_safe] == cur_ids)
        )
        m_col = matched.unsqueeze(-1)
        gathered: dict[str, torch.Tensor] = {}
        for k in all_keys:
            if k in state and isinstance(state[k], torch.Tensor):
                bank = state[k].to(device=device, dtype=dtype)
                gathered[k] = torch.where(m_col, bank[idx_safe], zeros)
            else:
                gathered[k] = zeros.clone()
        sc_raw = state.get("asset_seen_count")
        if isinstance(sc_raw, torch.Tensor) and sc_raw.shape[0] == table_ids.shape[0]:
            sc_t = sc_raw.to(device=device, dtype=sc_dt)
            gathered["asset_seen_count"] = torch.where(
                matched, sc_t[idx_safe], torch.zeros((n_assets,), device=device, dtype=sc_dt)
            )
        else:
            gathered["asset_seen_count"] = matched.to(dtype=sc_dt)
        return gathered

    def _compute_tukey_weights(
        self,
        raw_res_h: torch.Tensor,
        *,
        write_mask: torch.Tensor | None = None,
        quality_weights: torch.Tensor | None = None,
        asset_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute redescending Tukey biweight (`c=4.685`) over MAD-centered surprise norms.

        Strictly excludes invalid sentinel `asset_ids` (`< 0` or `>= _ASSET_ID_SENTINEL`) and
        zero `write_mask` rows from ALL median / MAD / `session_err` statistics with zero host
        syncs (`#2700 #5`).
        """
        device = raw_res_h.device
        calc_dt = _calc_dtype(raw_res_h.dtype)
        with _autocast_disabled(device):
            r_det = raw_res_h.detach().to(dtype=calc_dt)  # [H, N, d_h]
            n_h, n_rows, d_h = int(r_det.shape[0]), int(r_det.shape[1]), int(r_det.shape[2])
            if n_rows == 0:
                z_n = torch.zeros((0,), device=device, dtype=calc_dt)
                return z_n, z_n, torch.zeros((), device=device, dtype=calc_dt)

            valid_row = torch.isfinite(r_det).all(dim=(0, 2))
            wm_clean: torch.Tensor | None = None
            if write_mask is not None:
                wm = write_mask.detach().to(device=device, dtype=calc_dt).reshape(-1)
                wm_clean = torch.where(torch.isfinite(wm), wm, torch.zeros_like(wm)).clamp(0.0, 1.0)
                if int(wm_clean.shape[0]) == n_rows:
                    valid_row = valid_row & (wm_clean > 0.0)
            if asset_ids is not None and int(asset_ids.numel()) == n_rows:
                aid = asset_ids.detach().to(device=device, dtype=torch.long).reshape(-1)
                valid_row = valid_row & (aid >= 0) & (aid < _ASSET_ID_SENTINEL)

            has_valid = valid_row.any()
            n_val = valid_row.to(dtype=torch.long).sum()
            lo_pos = (n_val - 1).clamp_min(0) // 2
            hi_pos = n_val.clamp_min(1) // 2
            # Clamp hi_pos to n_val - 1 when n_val >= 1 so odd/even counts never read +inf.
            hi_pos = torch.minimum(hi_pos, (n_val - 1).clamp_min(0))

            lo_1 = lo_pos.reshape(1)
            hi_1 = hi_pos.reshape(1)

            def _masked_med_1d(v: torch.Tensor) -> torch.Tensor:
                v_inf = torch.where(valid_row, v, torch.full_like(v, float("inf")))
                vs, _ = torch.sort(v_inf, dim=0)
                m = 0.5 * (vs.gather(0, lo_1).squeeze(0) + vs.gather(0, hi_1).squeeze(0))
                return torch.where(has_valid, m, torch.zeros_like(m))

            pos_inf_r = torch.full_like(r_det, float("inf"))
            r_inf = torch.where(valid_row.view(1, n_rows, 1), r_det, pos_inf_r)
            r_sorted, _ = torch.sort(r_inf, dim=1)
            lo_idx = lo_pos.view(1, 1, 1).expand(n_h, 1, d_h)
            hi_idx = hi_pos.view(1, 1, 1).expand(n_h, 1, d_h)
            med_raw = 0.5 * (r_sorted.gather(1, lo_idx) + r_sorted.gather(1, hi_idx))
            med_coord = torch.where(has_valid, med_raw, torch.zeros_like(med_raw))

            r_safe = torch.where(valid_row.view(1, n_rows, 1), r_det, med_coord)
            r_cent = r_safe - med_coord
            err_i = torch.sqrt((r_cent * r_cent).sum(dim=-1) + 1e-12).mean(dim=0)  # [N]

            err_med = _masked_med_1d(err_i)
            mad = _masked_med_1d((err_i - err_med).abs())
            sigma_mad = (1.4826 * mad).clamp_min(1e-6)
            u = F.relu(err_i - err_med) / (self.tukey_c * sigma_mad)
            u_c = u.clamp(0.0, 1.0)
            w_tukey = torch.where(valid_row, (1.0 - u_c * u_c).pow(2), torch.zeros_like(u_c))

            w_raw = w_tukey
            if wm_clean is not None:
                w_raw = w_raw * wm_clean
            if quality_weights is not None:
                qw = quality_weights.detach().to(device=device, dtype=calc_dt).reshape(-1)
                qw = torch.where(torch.isfinite(qw), qw, torch.zeros_like(qw)).clamp_min(0.0)
                w_raw = w_raw * qw

            w_sum = w_raw.sum()
            c_weights = torch.where(
                w_sum > 1e-8, w_raw / w_sum.clamp_min(1e-8), torch.zeros_like(w_raw)
            )
            r_zero = torch.where(valid_row.view(1, n_rows, 1), r_det, torch.zeros_like(r_det))
            err_raw_i = torch.sqrt((r_zero * r_zero).sum(dim=-1) + 1e-12).mean(dim=0)
            session_err = torch.where(
                w_sum > 1e-8, (err_raw_i * c_weights).sum(), _masked_med_1d(err_raw_i)
            )
        return w_tukey, c_weights, session_err

    def _batched_proximal_3mem_step(
        self,
        m_prev_3: torch.Tensor,  # [3, H, d_h, d_h]
        k_3: torch.Tensor,  # [3, H, N, d_h]
        v_h: torch.Tensor,  # [H, N, d_h]
        c_weights: torch.Tensor,  # [N]
        alpha_3: torch.Tensor,  # [3, H]
        theta_3: torch.Tensor,  # [3, H]
        beta_delta_3: torch.Tensor | None = None,  # [3, H] (Upgrade A: Delta-rule selective erase)
        v15_coupling: Any | None = None,
        killswitch_signal: Any | None = None,
        as_of_ts_ns: Any | None = None,
        v15_context: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single batched FP32 `solve_ex` updating all 3 cohort memories `[3*H, d_h, d_h]`."""
        device = k_3.device
        calc_dt = _calc_dtype(k_3.dtype)
        n_tok = int(k_3.shape[-2])
        v15_ctx_eff = v15_context
        if v15_ctx_eff is None and killswitch_signal is not None:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import V15CouplingContext

            v15_ctx_eff = V15CouplingContext(
                killswitch_signal=killswitch_signal, as_of_ts_ns=as_of_ts_ns
            )
        v15_ks_active = False
        v15_lr_cohort: torch.Tensor | None = None
        v15_frz_cohort: torch.Tensor | None = None
        v15_sig_obj: Any | None = None
        if v15_coupling is not None and v15_ctx_eff is not None:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                is_v15_coupling_active,
                resolve_v15_ttt_scales,
            )

            if is_v15_coupling_active(v15_coupling, v15_ctx_eff):
                assert_v15_strict_fp32_runtime(m_prev_3, k_3, v_h, alpha_3, theta_3, module=self)
                ks_on, lr_t, _, frz_t, sig_o = resolve_v15_ttt_scales(
                    v15_coupling,
                    v15_ctx_eff,
                    device=device,
                    dtype=calc_dt,
                    n_assets=n_tok,
                    require_caller_clock=True,
                )
                if ks_on and sig_o is not None:
                    v15_ks_active = True
                    v15_lr_cohort = lr_t.amin() if lr_t.ndim > 0 else lr_t
                    v15_frz_cohort = frz_t.all() if frz_t.ndim > 0 else frz_t
                    v15_sig_obj = sig_o
        with _autocast_disabled(device):
            bh = 3 * self.n_heads
            m_p = m_prev_3.to(device=device, dtype=calc_dt).reshape(
                bh, self.head_dim, self.head_dim
            )
            k_c = k_3.to(device=device, dtype=calc_dt).reshape(bh, -1, self.head_dim)
            v_c = (
                v_h.to(device=device, dtype=calc_dt)
                .unsqueeze(0)
                .expand(3, -1, -1, -1)
                .reshape(bh, -1, self.head_dim)
            )
            c_col = c_weights.to(device=device, dtype=calc_dt).view(1, -1, 1)
            a_c = alpha_3.to(device=device, dtype=calc_dt).reshape(bh, 1, 1)
            t_c = theta_3.to(device=device, dtype=calc_dt).reshape(bh, 1, 1)

            m_p_t = m_p.transpose(-1, -2)  # [3H, d_h, d_h]
            pred_v = torch.bmm(k_c, m_p_t)  # [3H, N, d_h]
            raw_res = v_c - pred_v

            r_norm = torch.sqrt((raw_res * raw_res).sum(dim=-1, keepdim=True) + 1e-12)
            if self.use_3mem_delta_erasure and beta_delta_3 is not None:
                # Upgrade A (MIRAS-Yaad fat-tail damping + Gated DeltaNet selective key erasure):
                # Tighter timescale-ordered Huber thresholds + smooth Yaad damping on Med & Slow
                # so crash-day outliers never corrupt Medium/Slow causal memory!
                delta_scale = torch.cat(
                    [
                        torch.full((self.n_heads,), 1.0, device=device, dtype=calc_dt),
                        torch.full((self.n_heads,), 0.60, device=device, dtype=calc_dt),
                        torch.full((self.n_heads,), 0.35, device=device, dtype=calc_dt),
                    ],
                    dim=0,
                ).view(bh, 1, 1)
                delta_s = self.huber_delta * delta_scale
                huber_w = torch.clamp(delta_s / r_norm, max=1.0)
                # Yaad quadratic redescending damping strictly stronger on Med & Slow
                yaad_pow = torch.cat(
                    [
                        torch.zeros((self.n_heads,), device=device, dtype=calc_dt),
                        torch.full((self.n_heads,), 0.5, device=device, dtype=calc_dt),
                        torch.ones((self.n_heads,), device=device, dtype=calc_dt),
                    ],
                    dim=0,
                ).view(bh, 1, 1)
                yaad_w = 1.0 / (1.0 + yaad_pow * (r_norm / delta_s.clamp_min(1e-4)).pow(2))
                e_h = raw_res * huber_w * yaad_w
            else:
                e_h = raw_res * torch.clamp(self.huber_delta / r_norm, max=1.0)

            # CSOS: subtract weighted cross-sectional mean residual
            e_mean = (c_col * e_h).sum(dim=1, keepdim=True)
            e_tilde = e_h - e_mean

            v15_lr_ratio: torch.Tensor | None = None
            if v15_ks_active and v15_lr_cohort is not None and v15_frz_cohort is not None:
                a_c = a_c * v15_lr_cohort
                t_c = t_c * v15_lr_cohort
                v15_lr_ratio = v15_lr_cohort
                yaad_d = getattr(v15_sig_obj, "miras_yaad_delta", None)
                if yaad_d is None:
                    yaad_d = getattr(v15_sig_obj, "yaad_delta", None)
                if yaad_d is None:
                    yaad_d = float(
                        getattr(getattr(v15_coupling, "config", None), "yaad_huber_delta", 0.0)
                    )
                if isinstance(yaad_d, torch.Tensor):
                    if yaad_d.dtype not in (torch.float32, torch.float64):
                        raise TypeError(
                            "STRICT_FP32_POLICY_VIOLATION (#1934): miras_yaad_delta rejects "
                            f"forbidden dtype {yaad_d.dtype} (only float32/float64 allowed)"
                        )
                    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                        miras_yaad_clip_tensor_fp64,
                    )

                    yd_t = yaad_d.to(device=device, dtype=torch.float64)
                    if yd_t.ndim == 1 and int(yd_t.shape[0]) == int(e_tilde.shape[1]):
                        yd_t = yd_t.view(1, -1, 1)
                    yd_pos = yd_t > 0.0
                    yd_safe = torch.where(yd_t == 0.0, torch.ones_like(yd_t), yd_t)
                    e_clipped = miras_yaad_clip_tensor_fp64(e_tilde, delta=yd_safe).to(
                        dtype=calc_dt
                    )
                    e_tilde = torch.where(yd_pos, e_clipped, e_tilde)
                elif yaad_d is not None and float(yaad_d) > 0.0:
                    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                        miras_yaad_clip_tensor_fp64,
                    )

                    e_tilde = miras_yaad_clip_tensor_fp64(e_tilde, delta=float(yaad_d)).to(
                        dtype=calc_dt
                    )
                yaad_dmp = getattr(v15_sig_obj, "miras_yaad_damping_scale", None)
                if yaad_dmp is not None:
                    if isinstance(yaad_dmp, torch.Tensor):
                        dm_t = yaad_dmp.to(device=device, dtype=calc_dt)
                        if dm_t.ndim == 1 and int(dm_t.shape[0]) == int(e_tilde.shape[1]):
                            dm_t = dm_t.view(1, -1, 1)
                        e_tilde = e_tilde * dm_t
                    else:
                        e_tilde = e_tilde * float(yaad_dmp)

            # Batched proximal normal equation `(I + theta K^T C K) M^T = ...`
            c_k = k_c * c_col
            gram = torch.bmm(k_c.transpose(-1, -2), c_k)  # [3H, d_h, d_h]
            eye = torch.eye(self.head_dim, device=device, dtype=calc_dt).unsqueeze(0)
            a_mat = eye + t_c * gram
            rhs = (1.0 - a_c) * m_p_t + t_c * torch.bmm(c_k.transpose(-1, -2), pred_v + e_tilde)
            if self.use_3mem_delta_erasure and beta_delta_3 is not None:
                # Householder / Gated Delta-Rule selective erasure along weighted key subspace:
                # erases stale `M_p k` before writing Yaad-damped `v_new`, 0 orthogonal interference
                b_c = beta_delta_3.to(device=device, dtype=calc_dt).reshape(bh, 1, 1)
                if v15_lr_ratio is not None:
                    b_c = b_c * v15_lr_ratio
                rhs = rhs + b_c * (1.0 - a_c) * torch.bmm(c_k.transpose(-1, -2), e_tilde)
            m_next_t, _ = torch.linalg.solve_ex(a_mat, rhs, check_errors=False)
            if v15_frz_cohort is not None:
                m_next_t = torch.where(v15_frz_cohort, m_p_t, m_next_t)
            m_next = m_next_t.transpose(-1, -2)

            # Contractive Frobenius norm ball projection `||M||_F <= m_max`
            frob = torch.sqrt((m_next * m_next).sum(dim=(-2, -1), keepdim=True) + 1e-12)
            m_next = m_next * torch.clamp(self.m_max / frob, max=1.0)

            cond_ub = 1.0 + t_c.detach().max()
        return m_next.view(3, self.n_heads, self.head_dim, self.head_dim), cond_ub

    def fused_k5_deltanet_step(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha_decay: torch.Tensor,
        beta: torch.Tensor,
        *,
        initial_state: torch.Tensor | None = None,
        yaad_delta: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Wire certified `K5-DELTANET` (`fused_gated_deltanet_yaad_fp32`, `#2638` Table 2)."""
        from mars_titan.v15.kernels.triton_v15_geometry_kernels import (
            fused_gated_deltanet_yaad_fp32,
            gated_deltanet_yaad_fp64_reference,
        )

        eff_delta = float(self.huber_delta) if yaad_delta is None else yaad_delta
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

    def read(
        self,
        x: torch.Tensor,
        state: dict[str, torch.Tensor] | None,
        *,
        asset_ids: torch.Tensor | None = None,
        regime_vec: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor], dict[str, torch.Tensor]
    ]:
        """Read all 3 causal memories from state `<= t-1`.

        Returns:
          - `fused`: residual-fused `[N, D]` representation (`x + out_proj(blend)`).
          - `(mem_fast, mem_med, mem_slow)`: 3 distinct normalized `[N, D]` timescale readouts.
          - `diag`: device-only scalar telemetry tensors (`0` host-syncs).
        """
        n_assets = x.shape[0]
        device, orig_dt = x.device, x.dtype
        zero_s = torch.zeros((), device=device, dtype=orig_dt)

        if state is None or n_assets == 0:
            z = torch.zeros_like(x)
            return (
                x,
                (z, z, z),
                dict(
                    shock_slow_shift=zero_s,
                    mem_fast_norm=zero_s,
                    mem_med_norm=zero_s,
                    mem_slow_norm=zero_s,
                    cos_fm=zero_s,
                    cos_fs=zero_s,
                    cos_ms=zero_s,
                    mem_ortho_loss=zero_s,
                    coldstart_peer_frac=zero_s,
                ),
            )

        # 1) Axis 1: Multi-head associative reads from M_fast, M_med, M_slow
        q_raw = self.q_proj(x)
        q_h = F.normalize(
            q_raw.view(n_assets, self.n_heads, self.head_dim).transpose(0, 1),
            dim=-1,
            eps=1e-6,
        )  # [H, N, d_h]

        if self.fhrr_binder is not None:
            q_med = self.fhrr_binder.bind_timescale(q_h, timescale="medium", regime_vec=regime_vec)
            q_slow = self.fhrr_binder.bind_timescale(q_h, timescale="slow", regime_vec=regime_vec)
        else:
            q_med = q_h
            q_slow = q_h

        def _get_m(key: str) -> torch.Tensor:
            t = state.get(key)
            if isinstance(t, torch.Tensor):
                return t.to(device=device, dtype=orig_dt)
            return torch.zeros(
                (self.n_heads, self.head_dim, self.head_dim), device=device, dtype=orig_dt
            )

        m_fast = _get_m("M_fast")
        m_med = _get_m("M_med")
        m_slow = _get_m("M_slow")

        def _read_cohort(q_mat: torch.Tensor, m_mat: torch.Tensor) -> torch.Tensor:
            r_h = torch.bmm(q_mat, m_mat.transpose(-1, -2))  # [H, N, d_h]
            return r_h.transpose(0, 1).contiguous().view(n_assets, self.hidden_dim)

        mkt_fast = self.mkt_read_norm(_read_cohort(q_h, m_fast))
        mkt_med = self.mkt_read_norm(_read_cohort(q_med, m_med))
        mkt_slow = self.mkt_read_norm(_read_cohort(q_slow, m_slow))

        # 2) Axis 2: Per-asset 3-timescale banks gathered by `asset_ids` (+ seen_count Upgrade C)
        calc_dt = _calc_dtype(orig_dt)
        if asset_ids is not None and "asset_ids" in state:
            cur_ids = asset_ids.to(device=device, dtype=torch.long).reshape(-1)
            banks = self._gather_asset_banks(
                state, cur_ids, device=device, dtype=orig_dt, hidden_dim=self.hidden_dim
            )
            b_fast, b_med, b_slow = banks["B_fast"], banks["B_med"], banks["B_slow"]
            seen_cnt = banks["asset_seen_count"]
        elif "B_fast" in state and state["B_fast"].shape[0] == n_assets:
            b_fast = state["B_fast"].to(device=device, dtype=orig_dt)
            b_med = state["B_med"].to(device=device, dtype=orig_dt)
            b_slow = state["B_slow"].to(device=device, dtype=orig_dt)
            sc_raw = state.get("asset_seen_count")
            if isinstance(sc_raw, torch.Tensor) and sc_raw.shape[0] == n_assets:
                seen_cnt = sc_raw.to(device=device, dtype=calc_dt)
            else:
                seen_cnt = torch.ones((n_assets,), device=device, dtype=calc_dt)
        else:
            z_a = torch.zeros((n_assets, self.hidden_dim), device=device, dtype=orig_dt)
            b_fast = b_med = b_slow = z_a
            seen_cnt = torch.zeros((n_assets,), device=device, dtype=calc_dt)

        # Upgrade C: Cross-Sectional Peer-Prior Cold-Start Blending (`seen / (seen + tau)`)
        # Strictly causal: blends from cohort readouts (`<= t-1` memories + session `t` x) when
        # `seen_cnt == 0` (unseen IPOs), smoothly converging to asset bank as `seen_cnt` grows!
        if (
            self.use_3mem_peer_coldstart
            and self.router_coldstart_tau_raw is not None
            and self.peer_prior_proj is not None
        ):
            with _autocast_disabled(device):
                tau_c = F.softplus(
                    self.router_coldstart_tau_raw.to(device=device, dtype=calc_dt)
                ).clamp(0.5, 50.0)
                sc_pos = seen_cnt.clamp_min(0.0)
                w_own_c = (sc_pos / (sc_pos + tau_c)).unsqueeze(-1)
                peer_frac_diag = (1.0 - w_own_c).mean().detach()
            w_own = w_own_c.to(dtype=orig_dt)
            w_peer = 1.0 - w_own
            b_fast = w_own * b_fast + w_peer * self.peer_prior_proj(mkt_fast)
            b_med = w_own * b_med + w_peer * self.peer_prior_proj(mkt_med)
            b_slow = w_own * b_slow + w_peer * self.peer_prior_proj(mkt_slow)
        else:
            peer_frac_diag = torch.zeros((), device=device, dtype=calc_dt)

        rg = F.silu(self.read_gate(x))
        mem_fast = self.fast_norm(mkt_fast + rg * self.asset_read_norm(b_fast))
        mem_med = self.med_norm(mkt_med + rg * self.asset_read_norm(b_med))
        mem_slow = self.slow_norm(mkt_slow + rg * self.asset_read_norm(b_slow))

        # Upgrade D: Explicit 3-Memory Spectral Orthogonality Regularizer & 3x3 Cosine Telemetry
        # (#307 P0-8: square per-asset cosines BEFORE .mean() so +/-1 collinearity cannot cancel!)
        with _autocast_disabled(device):
            u_f = F.normalize(mem_fast.to(dtype=calc_dt), dim=-1, eps=1e-6)
            u_m = F.normalize(mem_med.to(dtype=calc_dt), dim=-1, eps=1e-6)
            u_s = F.normalize(mem_slow.to(dtype=calc_dt), dim=-1, eps=1e-6)
            c_fm_row = (u_f * u_m).sum(dim=-1)
            c_fs_row = (u_f * u_s).sum(dim=-1)
            c_ms_row = (u_m * u_s).sum(dim=-1)
            cos_fm = c_fm_row.mean()
            cos_fs = c_fs_row.mean()
            cos_ms = c_ms_row.mean()
            mem_ortho_loss = (
                c_fm_row.pow(2).mean() + c_fs_row.pow(2).mean() + c_ms_row.pow(2).mean()
            ) / 3.0

        # Shock-adaptive timescale blend for base residual path
        shock_raw = state.get("last_shock_z")
        shock_z = (
            shock_raw.to(device=device, dtype=orig_dt).reshape(())
            if isinstance(shock_raw, torch.Tensor)
            else zero_s
        )
        shock_gate = torch.sigmoid(shock_z)
        shift_amt = 0.8 * shock_gate * torch.sigmoid(self.shock_shift_gain.to(dtype=orig_dt))
        shift = torch.stack([-shift_amt, torch.zeros_like(shift_amt), shift_amt], dim=0)
        w = torch.softmax(self.router_scale_logits.to(device=device, dtype=orig_dt) + shift, dim=0)
        mem_blend = w[0] * mem_fast + w[1] * mem_med + w[2] * mem_slow
        fused = x + self.out_proj(mem_blend)

        diag = dict(
            shock_slow_shift=shock_gate.detach(),
            mem_fast_norm=mem_fast.detach().float().norm(dim=-1).mean().to(dtype=orig_dt),
            mem_med_norm=mem_med.detach().float().norm(dim=-1).mean().to(dtype=orig_dt),
            mem_slow_norm=mem_slow.detach().float().norm(dim=-1).mean().to(dtype=orig_dt),
            cos_fm=cos_fm.detach().to(dtype=orig_dt),
            cos_fs=cos_fs.detach().to(dtype=orig_dt),
            cos_ms=cos_ms.detach().to(dtype=orig_dt),
            mem_ortho_loss=mem_ortho_loss.to(dtype=orig_dt),
            coldstart_peer_frac=peer_frac_diag.to(dtype=orig_dt),
        )
        return fused, (mem_fast, mem_med, mem_slow), diag

    def compute_semigroup_alpha(
        self,
        a_raw: torch.Tensor,
        clock_a_t: torch.Tensor | float,
        *,
        bank_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Continuous semigroup decay `alpha = -expm1(-lam * A_t)` (0 NaN, |grad| <= A_t)."""
        device, dtype = a_raw.device, a_raw.dtype
        if bank_idx is None:
            lam_lo = self._lambda_lo.to(device=device, dtype=dtype).unsqueeze(1)
            lam_span = self._lambda_span.to(device=device, dtype=dtype).unsqueeze(1)
        else:
            lam_lo = self._lambda_lo[int(bank_idx)].to(device=device, dtype=dtype)
            lam_span = self._lambda_span[int(bank_idx)].to(device=device, dtype=dtype)
        lam = lam_lo + lam_span * torch.sigmoid(a_raw)
        if isinstance(clock_a_t, torch.Tensor):
            a_t = clock_a_t.to(device=device, dtype=dtype)
            a_dt = torch.where(torch.isfinite(a_t), a_t, torch.ones_like(a_t)).clamp(0.0, 10.0)
        else:
            val = float(clock_a_t)
            if not math.isfinite(val):
                val = 1.0
            a_dt_scalar = max(0.0, min(10.0, val))
            return -torch.expm1(-(lam * a_dt_scalar)), lam
        alpha = -torch.expm1(-(lam * a_dt))
        return alpha, lam

    def update(
        self,
        x: torch.Tensor,
        state: dict[str, torch.Tensor] | None,
        *,
        target_hint: torch.Tensor | None = None,
        asset_ids: torch.Tensor | None = None,
        write_mask: torch.Tensor | None = None,
        quality_weights: torch.Tensor | None = None,
        matured_error: torch.Tensor | None = None,
        epistemic_uncertainty: torch.Tensor | None = None,
        mod_mask: torch.Tensor | None = None,
        ctx: torch.Tensor | None = None,
        regime_vec: torch.Tensor | None = None,
        detach_state: bool = False,
        clock_a_t: torch.Tensor | float | None = None,
        row_mask: torch.Tensor | None = None,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Causally update all 3 memories using matured session `t` targets."""
        n_assets = x.shape[0]
        device, orig_dt = x.device, x.dtype
        calc_dt = _calc_dtype(orig_dt)
        v15_ks_active = False
        v15_lr_t = torch.ones((), device=device, dtype=calc_dt)
        v15_mom_t = torch.ones((), device=device, dtype=calc_dt)
        v15_frz_t = torch.zeros((), device=device, dtype=torch.bool)
        v15_sig_obj: Any | None = None
        v15_scalar_all_frozen = False
        if v15_coupling is not None and v15_context is not None:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                is_v15_coupling_active,
                resolve_v15_ttt_scales,
            )

            if is_v15_coupling_active(v15_coupling, v15_context):
                assert_v15_strict_fp32_runtime(x, target_hint, module=self)
                v15_ks_active, v15_lr_t, v15_mom_t, v15_frz_t, v15_sig_obj = resolve_v15_ttt_scales(
                    v15_coupling,
                    v15_context,
                    device=device,
                    dtype=calc_dt,
                    n_assets=n_assets,
                    require_caller_clock=True,
                )
                if (
                    v15_ks_active
                    and v15_sig_obj is not None
                    and not isinstance(v15_sig_obj.ttt_lr_scale, torch.Tensor)
                    and float(v15_sig_obj.ttt_lr_scale) == 0.0
                ):
                    v15_scalar_all_frozen = True

        if n_assets == 0:
            base = (
                self.init_state(0, device=device, dtype=orig_dt, asset_ids=asset_ids)
                if state is None
                else {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in state.items()}
            )
            zero_c = torch.zeros((), device=device, dtype=calc_dt)
            one_c = torch.ones((), device=device, dtype=calc_dt)
            return (
                self.detach_state(base) if detach_state else base,  # type: ignore[return-value]
                dict(
                    cond_upper_bound=one_c,
                    pi_fast=one_c,
                    pi_med=one_c,
                    pi_slow=one_c,
                    noise_ratio=one_c,
                    tukey_zero_frac=zero_c,
                ),
            )

        # 0) Gather previous Axis 2 & Axis 1 states (+ optional consolidation EMAs & seen_count)
        extra_bank_keys: tuple[str, ...] = (
            ("ema_b_fast", "ema_b_med") if self.use_3mem_causal_consolidation else ()
        )
        all_bank_keys = _ASSET_BANK_KEYS + extra_bank_keys
        prev_ids: torch.Tensor | None = None
        cur_ids: torch.Tensor | None = None
        if asset_ids is not None:
            cur_ids = asset_ids.to(device=device, dtype=torch.long).reshape(-1)
            if state is not None and "asset_ids" in state:
                prev_ids = state["asset_ids"].to(device=device, dtype=torch.long).reshape(-1)
                cur_banks = self._gather_asset_banks(
                    state,
                    cur_ids,
                    device=device,
                    dtype=orig_dt,
                    hidden_dim=self.hidden_dim,
                    extra_keys=extra_bank_keys,
                )
            elif state is not None and "B_fast" in state and state["B_fast"].shape[0] == n_assets:
                z = torch.zeros((n_assets, self.hidden_dim), device=device, dtype=orig_dt)
                cur_banks = {
                    k: (
                        state[k].to(device=device, dtype=orig_dt)
                        if (k in state and isinstance(state[k], torch.Tensor))
                        else z.clone()
                    )
                    for k in all_bank_keys
                }
                sc_raw = state.get("asset_seen_count")
                cur_banks["asset_seen_count"] = (
                    sc_raw.to(device=device, dtype=calc_dt)
                    if (isinstance(sc_raw, torch.Tensor) and sc_raw.shape[0] == n_assets)
                    else torch.ones((n_assets,), device=device, dtype=calc_dt)
                )
            else:
                z = torch.zeros((n_assets, self.hidden_dim), device=device, dtype=orig_dt)
                cur_banks = {k: z.clone() for k in all_bank_keys}
                cur_banks["asset_seen_count"] = torch.zeros(
                    (n_assets,), device=device, dtype=calc_dt
                )
        else:
            if (
                state is None
                or "asset_ids" in state
                or "B_fast" not in state
                or state["B_fast"].shape[0] != n_assets
            ):
                z = torch.zeros((n_assets, self.hidden_dim), device=device, dtype=orig_dt)
                cur_banks = {k: z.clone() for k in all_bank_keys}
                cur_banks["asset_seen_count"] = torch.zeros(
                    (n_assets,), device=device, dtype=calc_dt
                )
            else:
                z = torch.zeros((n_assets, self.hidden_dim), device=device, dtype=orig_dt)
                cur_banks = {
                    k: (
                        state[k].to(device=device, dtype=orig_dt)
                        if (k in state and isinstance(state[k], torch.Tensor))
                        else z.clone()
                    )
                    for k in all_bank_keys
                }
                sc_raw = state.get("asset_seen_count")
                cur_banks["asset_seen_count"] = (
                    sc_raw.to(device=device, dtype=calc_dt)
                    if (isinstance(sc_raw, torch.Tensor) and sc_raw.shape[0] == n_assets)
                    else torch.ones((n_assets,), device=device, dtype=calc_dt)
                )

        z_m = torch.zeros(
            (self.n_heads, self.head_dim, self.head_dim), device=device, dtype=calc_dt
        )

        def _prev_m(key: str) -> torch.Tensor:
            if state is not None and isinstance(state.get(key), torch.Tensor):
                return state[key].to(device=device, dtype=calc_dt)
            return z_m

        m_prev_3 = torch.stack(
            [_prev_m("M_fast"), _prev_m("M_med"), _prev_m("M_slow")], dim=0
        )  # [3, H, d_h, d_h]

        # 1) Keys & detached-value + matured-target hint (zero self-bootstrap trap on Axis 1!)
        k_raw = self.k_proj(x)
        v_raw = self.v_proj(x)
        k_fast = F.normalize(
            k_raw.view(n_assets, self.n_heads, self.head_dim).transpose(0, 1),
            dim=-1,
            eps=1e-6,
        )
        if self.fhrr_binder is not None:
            k_med = self.fhrr_binder.bind_timescale(
                k_fast, timescale="medium", regime_vec=regime_vec
            )
            k_slow = self.fhrr_binder.bind_timescale(
                k_fast, timescale="slow", regime_vec=regime_vec
            )
        else:
            k_med = k_fast
            k_slow = k_fast
        k_3 = torch.stack([k_fast, k_med, k_slow], dim=0)  # [3, H, N, d_h]

        hint_t = target_hint.to(device=device, dtype=orig_dt) if target_hint is not None else None
        v_mkt_flat = v_raw.detach() if hint_t is None else (v_raw.detach() + hint_t)
        v_h = v_mkt_flat.view(n_assets, self.n_heads, self.head_dim).transpose(0, 1)  # [H, N, d_h]

        # 2) Master-precision Tukey weights, causal noise ratio, Epistemic Pi gate & Axis 1 update
        with _autocast_disabled(device):
            k_fast_f = k_fast.to(dtype=calc_dt)
            v_h_f = v_h.to(dtype=calc_dt)
            raw_res_fast = v_h_f - torch.bmm(k_fast_f, m_prev_3[0].transpose(-1, -2))
            w_tukey, c_weights, session_err = self._compute_tukey_weights(
                raw_res_fast,
                write_mask=write_mask,
                quality_weights=quality_weights,
                asset_ids=asset_ids,
            )

            if matured_error is not None:
                me_raw = matured_error.detach().to(device=device, dtype=calc_dt).abs()
                me_ok = torch.isfinite(me_raw)
                if me_raw.ndim >= 1 and int(me_raw.shape[0]) == n_assets:
                    if asset_ids is not None and int(asset_ids.numel()) == n_assets:
                        _aid_e = asset_ids.detach().to(device=device, dtype=torch.long).reshape(-1)
                        _vm_e = (_aid_e >= 0) & (_aid_e < _ASSET_ID_SENTINEL)
                        while _vm_e.ndim < me_ok.ndim:
                            _vm_e = _vm_e.unsqueeze(-1)
                        me_ok = me_ok & _vm_e
                    if write_mask is not None and int(write_mask.numel()) == n_assets:
                        _wm_e = write_mask.detach().to(device=device, dtype=calc_dt).reshape(-1)
                        _wm_b = torch.isfinite(_wm_e) & (_wm_e > 0.0)
                        while _wm_b.ndim < me_ok.ndim:
                            _wm_b = _wm_b.unsqueeze(-1)
                        me_ok = me_ok & _wm_b
                me_safe = torch.where(me_ok, me_raw, torch.zeros_like(me_raw))
                e_cur = torch.where(
                    me_ok.any(),
                    me_safe.sum() / me_ok.to(dtype=calc_dt).sum().clamp_min(1.0),
                    session_err.detach(),
                )
            else:
                e_cur = session_err.detach()
            prev_steps = (
                state["err_steps"].detach().to(device=device, dtype=calc_dt)
                if (state is not None and isinstance(state.get("err_steps"), torch.Tensor))
                else torch.zeros((), device=device, dtype=calc_dt)
            )
            is_first = prev_steps < 0.5
            raw_prev_ema = (
                state["err_ema"].detach().to(device=device, dtype=calc_dt)
                if (state is not None and isinstance(state.get("err_ema"), torch.Tensor))
                else e_cur
            )
            prev_ema = torch.where(is_first, e_cur, raw_prev_ema)
            cold_var = torch.full((), 1e-2, device=device, dtype=calc_dt)
            raw_prev_var = (
                state["err_var"].detach().to(device=device, dtype=calc_dt)
                if (state is not None and isinstance(state.get("err_var"), torch.Tensor))
                else cold_var
            )
            prev_var = torch.where(is_first, cold_var, raw_prev_var)
            noise_ratio = torch.where(
                is_first,
                torch.ones_like(e_cur),
                e_cur / prev_ema.clamp_min(1e-4),
            ).clamp(0.0, 50.0)
            shock_z = torch.where(
                is_first,
                torch.zeros_like(e_cur),
                torch.clamp(
                    (e_cur - prev_ema) / (torch.sqrt(prev_var.clamp_min(1e-8)) + 1e-4),
                    min=-4.0,
                    max=4.0,
                ),
            )
            new_err_ema = torch.where(is_first, e_cur, 0.95 * prev_ema + 0.05 * e_cur)
            new_err_var = torch.where(
                is_first, prev_var, 0.95 * prev_var + 0.05 * (e_cur - prev_ema).pow(2)
            )
            new_err_steps = prev_steps + 1.0

            # Epistemic precision Pi write-gating (F2 pure-math transfer)
            if self.pi_gate is not None:
                pi_sess, pi_asset, pi_diag = self.pi_gate(
                    session_noise_ratio=noise_ratio,
                    epistemic_uncertainty=epistemic_uncertainty,
                    mod_mask=mod_mask,
                    ctx=ctx,
                    n_assets=n_assets,
                    row_mask=row_mask,
                )
            else:
                pi_sess = torch.ones((3,), device=device, dtype=calc_dt)
                pi_asset = torch.ones((n_assets, 3), device=device, dtype=calc_dt)
                pi_diag = dict(
                    pi_fast=torch.ones((), device=device, dtype=calc_dt),
                    pi_med=torch.ones((), device=device, dtype=calc_dt),
                    pi_slow=torch.ones((), device=device, dtype=calc_dt),
                    noise_ratio=noise_ratio.detach(),
                )

            # Timescale-boxed cohort gates `[3, H]`
            if row_mask is not None and int(row_mask.shape[0]) == n_assets:
                rm_x = row_mask.detach().to(device=device, dtype=calc_dt).reshape(n_assets, 1)
                x_sum = (x.to(dtype=calc_dt) * rm_x).sum(dim=0) / rm_x.sum().clamp_min(1.0)
            else:
                x_sum = x.to(dtype=calc_dt).mean(dim=0)
            g_raw = F.linear(
                x_sum,
                self.router_mkt_gates.weight.to(device=device, dtype=calc_dt),
                self.router_mkt_gates.bias.to(device=device, dtype=calc_dt),
            )
            a_raw_3h, t_raw_3h = g_raw.chunk(2, dim=-1)
            a_raw_3h = a_raw_3h.view(3, self.n_heads)
            t_raw_3h = t_raw_3h.view(3, self.n_heads)

            a_lo = self._alpha_lo.to(device=device, dtype=calc_dt).unsqueeze(1)
            a_span = self._alpha_span.to(device=device, dtype=calc_dt).unsqueeze(1)
            t_max = self._theta_max.to(device=device, dtype=calc_dt).unsqueeze(1)

            a_dt_row_c: torch.Tensor | None = None
            if self.use_f1_semigroup_clock:
                if clock_a_t is None:
                    a_dt_row_c = torch.ones((n_assets, 1), device=device, dtype=calc_dt)
                    a_dt_sess: torch.Tensor | float = 1.0
                elif isinstance(clock_a_t, torch.Tensor):
                    ct_c = clock_a_t.detach().to(device=device, dtype=calc_dt)
                    if ct_c.ndim == 0 or ct_c.numel() == 1:
                        ct_0 = ct_c.reshape(())
                        ct_s = torch.where(torch.isfinite(ct_0), ct_0, torch.ones_like(ct_0)).clamp(
                            0.0, 10.0
                        )
                        a_dt_row_c = ct_s.view(1, 1).expand(n_assets, 1)
                        a_dt_sess = ct_s
                    else:
                        ct_1 = ct_c.reshape(-1)[:n_assets].view(n_assets, 1)
                        a_dt_row_c = torch.where(
                            torch.isfinite(ct_1), ct_1, torch.ones_like(ct_1)
                        ).clamp(0.0, 10.0)
                        if row_mask is not None and int(row_mask.shape[0]) == n_assets:
                            rm_dt = (
                                row_mask.detach()
                                .to(device=device, dtype=calc_dt)
                                .reshape(n_assets, 1)
                            )
                            rm_dt_cnt = rm_dt.sum()
                            a_dt_sess = torch.where(
                                rm_dt_cnt > 0.5,
                                (a_dt_row_c * rm_dt).sum() / rm_dt_cnt.clamp_min(1.0),
                                torch.ones((), device=device, dtype=calc_dt),
                            )
                        else:
                            a_dt_sess = a_dt_row_c.mean()
                else:
                    cv = float(clock_a_t)
                    cv = 1.0 if not math.isfinite(cv) else max(0.0, min(10.0, cv))
                    a_dt_row_c = torch.full((n_assets, 1), cv, device=device, dtype=calc_dt)
                    a_dt_sess = cv
                alpha_3, _ = self.compute_semigroup_alpha(a_raw_3h, a_dt_sess)
            else:
                alpha_3 = a_lo + a_span * torch.sigmoid(a_raw_3h)
            theta_3 = t_max * torch.sigmoid(t_raw_3h) * pi_sess.unsqueeze(1)

            # Upgrade A: Gated Delta-Rule Selective Erasure gate `[3, H]` (timescale-ordered cap)
            beta_delta_3: torch.Tensor | None = None
            if self.use_3mem_delta_erasure and self.router_delta_gate is not None:
                d_raw = F.linear(
                    x_sum,
                    self.router_delta_gate.weight.to(device=device, dtype=calc_dt),
                    self.router_delta_gate.bias.to(device=device, dtype=calc_dt),
                ).view(3, self.n_heads)
                d_cap = self._delta_cap.to(device=device, dtype=calc_dt).unsqueeze(1)
                beta_delta_3 = d_cap * torch.sigmoid(d_raw) * pi_sess.unsqueeze(1)

            # Single batched proximal (+ Delta/Yaad) update for Fast, Medium, Slow cohort memories
            m_next_3, cond_ub = self._batched_proximal_3mem_step(
                m_prev_3,
                k_3.to(dtype=calc_dt),
                v_h_f,
                c_weights,
                alpha_3,
                theta_3,
                beta_delta_3=beta_delta_3,
                v15_coupling=v15_coupling if v15_ks_active else None,
                v15_context=v15_context if v15_ks_active else None,
            )

            v15_lr_col_o = (
                v15_lr_t.to(dtype=orig_dt).unsqueeze(-1)
                if v15_lr_t.ndim == 1
                else v15_lr_t.to(dtype=orig_dt)
            )
            v15_mom_col_o = (
                v15_mom_t.to(dtype=orig_dt).unsqueeze(-1)
                if v15_mom_t.ndim == 1
                else v15_mom_t.to(dtype=orig_dt)
            )
            v15_frz_col = v15_frz_t.unsqueeze(-1) if v15_frz_t.ndim == 1 else v15_frz_t
            v15_all_frozen_t = v15_frz_t.all() if v15_frz_t.ndim > 0 else v15_frz_t
            v15_lr_scale_f = (
                v15_lr_t.amin().to(dtype=calc_dt)
                if v15_lr_t.ndim > 0
                else v15_lr_t.to(dtype=calc_dt)
            )
            v15_frozen_write = v15_scalar_all_frozen

            # Upgrade B: Hierarchical Causal Surprise Consolidation Fast -> Med -> Slow (Axis 1)
            cons_gate_fm_diag = torch.zeros((), device=device, dtype=calc_dt)
            cons_gate_ms_diag = torch.zeros((), device=device, dtype=calc_dt)
            new_ema_g_fast: torch.Tensor | None = None
            new_ema_g_med: torch.Tensor | None = None
            if (
                self.use_3mem_causal_consolidation
                and self.router_cons_beta_raw is not None
                and self.router_cons_bias is not None
                and not v15_frozen_write
            ):
                beta_cons = F.softplus(
                    self.router_cons_beta_raw.to(device=device, dtype=calc_dt)
                ).clamp(0.5, 12.0)
                bias_cons = self.router_cons_bias.to(device=device, dtype=calc_dt)

                g_fast = m_next_3[0] - m_prev_3[0]
                prev_gf = (
                    state["ema_g_fast"].detach().to(device=device, dtype=calc_dt)
                    if (state is not None and isinstance(state.get("ema_g_fast"), torch.Tensor))
                    else torch.zeros_like(g_fast)
                )
                gf_n = torch.sqrt((g_fast * g_fast).sum() + 1e-12)
                pgf_n = torch.sqrt((prev_gf * prev_gf).sum() + 1e-12)
                has_gf = pgf_n > 1e-6
                cos_fm_g = torch.where(
                    has_gf,
                    (g_fast * prev_gf).sum() / (gf_n * pgf_n).clamp_min(1e-12),
                    torch.full((), 0.25, device=device, dtype=calc_dt),
                ).clamp(-1.0, 1.0)
                gate_fm = torch.sigmoid(beta_cons[0] * cos_fm_g + bias_cons[0])
                cons_gate_fm_diag = gate_fm.detach()

                if self.fhrr_binder is not None:
                    m_fast_in_med = self.fhrr_binder.bind_timescale(
                        m_next_3[0], timescale="medium", regime_vec=regime_vec
                    )
                else:
                    m_fast_in_med = m_next_3[0]
                m_med_cons = m_next_3[1] + (0.12 * v15_lr_scale_f * gate_fm * pi_sess[1]) * (
                    m_fast_in_med - m_next_3[1]
                )
                frob_m = torch.sqrt(
                    (m_med_cons * m_med_cons).sum(dim=(-2, -1), keepdim=True) + 1e-12
                )
                m_med_cons = m_med_cons * torch.clamp(self.m_max / frob_m, max=1.0)

                g_med = m_med_cons - m_prev_3[1]
                prev_gm = (
                    state["ema_g_med"].detach().to(device=device, dtype=calc_dt)
                    if (state is not None and isinstance(state.get("ema_g_med"), torch.Tensor))
                    else torch.zeros_like(g_med)
                )
                gm_n = torch.sqrt((g_med * g_med).sum() + 1e-12)
                pgm_n = torch.sqrt((prev_gm * prev_gm).sum() + 1e-12)
                has_gm = pgm_n > 1e-6
                cos_ms_g = torch.where(
                    has_gm,
                    (g_med * prev_gm).sum() / (gm_n * pgm_n).clamp_min(1e-12),
                    torch.full((), 0.25, device=device, dtype=calc_dt),
                ).clamp(-1.0, 1.0)
                gate_ms = torch.sigmoid(beta_cons[1] * cos_ms_g + bias_cons[1])
                cons_gate_ms_diag = gate_ms.detach()

                if self.fhrr_binder is not None:
                    role_med = self.fhrr_binder._effective_role(
                        "medium", regime_vec=regime_vec, device=device, dtype=calc_dt
                    )
                    m_med_in_slow = self.fhrr_binder.bind_timescale(
                        fhrr_unbind(m_med_cons, role_med),
                        timescale="slow",
                        regime_vec=regime_vec,
                    )
                else:
                    m_med_in_slow = m_med_cons
                m_slow_cons = m_next_3[2] + (0.04 * v15_lr_scale_f * gate_ms * pi_sess[2]) * (
                    m_med_in_slow - m_next_3[2]
                )
                frob_s = torch.sqrt(
                    (m_slow_cons * m_slow_cons).sum(dim=(-2, -1), keepdim=True) + 1e-12
                )
                m_slow_cons = m_slow_cons * torch.clamp(self.m_max / frob_s, max=1.0)

                m_next_3 = torch.stack([m_next_3[0], m_med_cons, m_slow_cons], dim=0)
                new_ema_g_fast = torch.where(
                    has_gf, 0.70 * prev_gf + 0.30 * g_fast.detach(), g_fast.detach()
                )
                new_ema_g_med = torch.where(
                    has_gm, 0.85 * prev_gm + 0.15 * g_med.detach(), g_med.detach()
                )
                if v15_ks_active:
                    new_ema_g_fast = torch.where(v15_all_frozen_t, prev_gf, new_ema_g_fast)
                    new_ema_g_med = torch.where(v15_all_frozen_t, prev_gm, new_ema_g_med)

        # 3) Axis 2: 3-timescale per-asset causal banks with timescale-ordered decay & Pi protection
        ag = self.router_asset_gates(x).chunk(5, dim=-1)
        if self.use_f1_semigroup_clock and a_dt_row_c is not None:
            alpha_a1, _ = self.compute_semigroup_alpha(
                ag[0], a_dt_row_c.to(dtype=orig_dt), bank_idx=0
            )
        else:
            a_lo_0 = self.alpha_fast_range[0]
            a_sp_0 = self.alpha_fast_range[1] - self.alpha_fast_range[0]
            alpha_a1 = a_lo_0 + a_sp_0 * torch.sigmoid(ag[0])
        eta_a1 = self.eta_hi * torch.sigmoid(ag[1])

        write_gate_a = w_tukey.to(dtype=orig_dt).unsqueeze(-1)
        if write_mask is not None:
            wm_a = write_mask.detach().to(device=device, dtype=orig_dt).reshape(-1, 1)
            wm_a = torch.where(torch.isfinite(wm_a), wm_a, torch.zeros_like(wm_a)).clamp(0.0, 1.0)
            write_gate_a = write_gate_a * wm_a

        pi_a_dt = pi_asset.to(dtype=orig_dt)
        theta_a1 = self.theta_max_fast * torch.sigmoid(ag[2]) * write_gate_a * pi_a_dt[:, 0:1]
        theta_a2 = (
            (0.75 * self.theta_max_med) * torch.sigmoid(ag[3]) * write_gate_a * pi_a_dt[:, 1:2]
        )
        theta_a3 = (
            (0.65 * self.theta_max_slow) * torch.sigmoid(ag[4]) * write_gate_a * pi_a_dt[:, 2:3]
        )

        key_unit = F.normalize(k_raw, dim=-1, eps=1e-6)
        target_vec = v_raw if hint_t is None else (v_raw + hint_t)

        # Fast bank surprise update (fused Blackwell Triton kernel or Gated Delta-Rule erasure)
        read_pred_fast = (cur_banks["B_fast"] * key_unit).sum(dim=-1, keepdim=True) * key_unit
        surp_fast = target_vec - read_pred_fast
        if v15_ks_active:
            alpha_a1 = alpha_a1 * v15_lr_col_o
            theta_a1 = theta_a1 * v15_lr_col_o
            eta_a1 = eta_a1 * v15_mom_col_o
            yaad_d_a = getattr(v15_sig_obj, "miras_yaad_delta", None)
            if yaad_d_a is None:
                yaad_d_a = getattr(v15_sig_obj, "yaad_delta", None)
            if yaad_d_a is None:
                yaad_d_a = float(
                    getattr(getattr(v15_coupling, "config", None), "yaad_huber_delta", 0.0)
                )
            if isinstance(yaad_d_a, torch.Tensor):
                if yaad_d_a.dtype not in (torch.float32, torch.float64):
                    raise TypeError(
                        "STRICT_FP32_POLICY_VIOLATION (#1934): miras_yaad_delta rejects "
                        f"forbidden dtype {yaad_d_a.dtype} (only float32/float64 allowed)"
                    )
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    miras_yaad_clip_tensor_fp64,
                )

                yd_a = yaad_d_a.to(device=device, dtype=torch.float64)
                if yd_a.ndim == 1 and int(yd_a.shape[0]) == int(surp_fast.shape[0]):
                    yd_a = yd_a.view(-1, 1)
                yd_a_pos = yd_a > 0.0
                yd_a_safe = torch.where(yd_a == 0.0, torch.ones_like(yd_a), yd_a)
                surp_clip = miras_yaad_clip_tensor_fp64(surp_fast, delta=yd_a_safe).to(
                    dtype=orig_dt
                )
                surp_fast = torch.where(yd_a_pos, surp_clip, surp_fast)
            elif yaad_d_a is not None and float(yaad_d_a) > 0.0:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    miras_yaad_clip_tensor_fp64,
                )

                surp_fast = miras_yaad_clip_tensor_fp64(surp_fast, delta=float(yaad_d_a)).to(
                    dtype=orig_dt
                )
            yaad_dmp_a = getattr(v15_sig_obj, "miras_yaad_damping_scale", None)
            if yaad_dmp_a is not None:
                if isinstance(yaad_dmp_a, torch.Tensor):
                    dm_a = yaad_dmp_a.to(device=device, dtype=orig_dt)
                    if dm_a.ndim == 1 and int(dm_a.shape[0]) == int(surp_fast.shape[0]):
                        dm_a = dm_a.view(-1, 1)
                    surp_fast = surp_fast * dm_a
                else:
                    surp_fast = surp_fast * float(yaad_dmp_a)
            theta_a2 = theta_a2 * v15_lr_col_o
            theta_a3 = theta_a3 * v15_lr_col_o

        if self.use_3mem_delta_erasure and self.router_asset_delta_raw is not None:
            b_a_raw = self.router_asset_delta_raw.to(device=device, dtype=orig_dt)
            beta_a1 = (
                0.80 * v15_lr_col_o * torch.sigmoid(b_a_raw[0]) * write_gate_a * pi_a_dt[:, 0:1]
            )
            s_abs = surp_fast.abs()
            surp_h = torch.where(
                s_abs <= self.huber_delta,
                surp_fast,
                self.huber_delta * torch.sign(surp_fast),
            )
            b_fast_erased = cur_banks["B_fast"] - beta_a1 * read_pred_fast
            mom_new = eta_a1 * cur_banks["B_fast_mom"] + theta_a1 * surp_h
            fast_new = (
                (1.0 - alpha_a1) * b_fast_erased + beta_a1 * (read_pred_fast + surp_h) + mom_new
            )
            fast_new = 10.0 * torch.tanh(fast_new / 10.0)
            mom_new = 5.0 * torch.tanh(mom_new / 5.0)
        elif self.use_fused_blackwell_kernels and x.is_cuda and not v15_ks_active:
            fast_new, mom_new = fused_neuromod_update(
                cur_banks["B_fast"],
                cur_banks["B_fast_mom"],
                surp_fast,
                alpha_a1,
                eta_a1,
                theta_a1,
                huber_delta=self.huber_delta,
                use_triton=True,
            )
            fast_new = 10.0 * torch.tanh(fast_new / 10.0)
            mom_new = 5.0 * torch.tanh(mom_new / 5.0)
        else:
            s_abs = surp_fast.abs()
            surp_h = torch.where(
                s_abs <= self.huber_delta,
                surp_fast,
                self.huber_delta * torch.sign(surp_fast),
            )
            mom_new = eta_a1 * cur_banks["B_fast_mom"] + theta_a1 * surp_h
            fast_new = (1.0 - alpha_a1) * cur_banks["B_fast"] + mom_new
            fast_new = 10.0 * torch.tanh(fast_new / 10.0)
            mom_new = 5.0 * torch.tanh(mom_new / 5.0)
        if self.use_f1_semigroup_clock:
            _b_cap = float(self.f1_write_ball_cap)
            fast_new = fast_new * torch.clamp(
                _b_cap / (fast_new.norm(dim=-1, keepdim=True) + 1e-6), max=1.0
            )
        if v15_ks_active:
            fast_new = torch.where(v15_frz_col, cur_banks["B_fast"], fast_new)
            mom_new = torch.where(v15_frz_col, cur_banks["B_fast_mom"], mom_new)

        # Medium & Slow banks: timescale decay + Pi/Causal-Persistence consolidation + Delta/Yaad
        if self.fhrr_binder is not None:
            k_med_flat = self.fhrr_binder.bind_flat(
                key_unit, timescale="medium", regime_vec=regime_vec
            )
            k_slow_flat = self.fhrr_binder.bind_flat(
                key_unit, timescale="slow", regime_vec=regime_vec
            )
        else:
            k_med_flat = key_unit
            k_slow_flat = key_unit

        # Upgrade B (Axis 2): Per-asset causal persistence gates for Fast->Med & Med->Slow
        cons_gate_a_fm: torch.Tensor | float = 1.0
        cons_gate_a_ms: torch.Tensor | float = 1.0
        new_ema_b_fast: torch.Tensor | None = None
        new_ema_b_med: torch.Tensor | None = None
        if (
            self.use_3mem_causal_consolidation
            and self.router_cons_beta_raw is not None
            and self.router_cons_bias is not None
        ):
            with _autocast_disabled(device):
                beta_ca = F.softplus(
                    self.router_cons_beta_raw.to(device=device, dtype=calc_dt)
                ).clamp(0.5, 12.0)
                bias_ca = self.router_cons_bias.to(device=device, dtype=calc_dt)
                g_bf = (fast_new - cur_banks["B_fast"]).to(dtype=calc_dt)
                p_bf = cur_banks["ema_b_fast"].detach().to(dtype=calc_dt)
                gbf_n = torch.sqrt((g_bf * g_bf).sum(dim=-1, keepdim=True) + 1e-12)
                pbf_n = torch.sqrt((p_bf * p_bf).sum(dim=-1, keepdim=True) + 1e-12)
                has_bf = pbf_n > 1e-6
                cos_bf = torch.where(
                    has_bf,
                    (g_bf * p_bf).sum(dim=-1, keepdim=True) / (gbf_n * pbf_n).clamp_min(1e-12),
                    torch.full_like(pbf_n, 0.25),
                ).clamp(-1.0, 1.0)
                cons_gate_a_fm = torch.sigmoid(beta_ca[0] * cos_bf + bias_ca[0]).to(dtype=orig_dt)
                new_ema_b_fast = torch.where(
                    has_bf, 0.70 * p_bf + 0.30 * g_bf.detach(), g_bf.detach()
                ).to(dtype=orig_dt)

        read_pred_med = (cur_banks["B_med"] * k_med_flat).sum(dim=-1, keepdim=True) * k_med_flat
        surp_med_raw = target_vec - read_pred_med
        if self.use_3mem_delta_erasure and self.router_asset_delta_raw is not None:
            b_a_raw = self.router_asset_delta_raw.to(device=device, dtype=orig_dt)
            # P1-P2A-4: scale beta_a2 by v15_lr_col_o consistently with beta_a1/beta_a3!
            beta_a2 = (
                0.50 * v15_lr_col_o * torch.sigmoid(b_a_raw[1]) * write_gate_a * pi_a_dt[:, 1:2]
            )
            dm_h = 0.60 * self.huber_delta
            sm_n = torch.sqrt((surp_med_raw * surp_med_raw).sum(dim=-1, keepdim=True) + 1e-12)
            yaad_m = torch.clamp(dm_h / sm_n, max=1.0) / (
                1.0 + 0.5 * (sm_n / max(dm_h, 1e-4)).pow(2)
            )
            surp_med = surp_med_raw * yaad_m
            b_med_base = cur_banks["B_med"] - beta_a2 * read_pred_med
            med_delta_write = beta_a2 * (read_pred_med + surp_med)
        else:
            surp_med = torch.clamp(surp_med_raw, -self.huber_delta, self.huber_delta)
            b_med_base = cur_banks["B_med"]
            med_delta_write = torch.zeros_like(surp_med)

        if self.use_f1_semigroup_clock and a_dt_row_c is not None:
            _lam_m = self._lambda_lo[1].to(device=device, dtype=orig_dt) + 0.5 * self._lambda_span[
                1
            ].to(device=device, dtype=orig_dt)
            alpha_a2 = (-torch.expm1(-(_lam_m * a_dt_row_c.to(dtype=orig_dt)))) * v15_lr_col_o
        else:
            alpha_a2 = 0.5 * (self.alpha_med_range[0] + self.alpha_med_range[1]) * v15_lr_col_o
        cons_med = 0.06 * v15_lr_col_o * write_gate_a * pi_a_dt[:, 1:2] * cons_gate_a_fm
        med_new = (
            (1.0 - alpha_a2) * b_med_base
            + med_delta_write
            + cons_med * fast_new
            + theta_a2 * surp_med
        )
        med_new = 10.0 * torch.tanh(med_new / 10.0)
        if self.use_f1_semigroup_clock:
            _b_cap_m = float(self.f1_write_ball_cap)
            med_new = med_new * torch.clamp(
                _b_cap_m / (med_new.norm(dim=-1, keepdim=True) + 1e-6), max=1.0
            )
        if v15_ks_active:
            med_new = torch.where(v15_frz_col, cur_banks["B_med"], med_new)

        if (
            self.use_3mem_causal_consolidation
            and self.router_cons_beta_raw is not None
            and self.router_cons_bias is not None
        ):
            with _autocast_disabled(device):
                beta_ca = F.softplus(
                    self.router_cons_beta_raw.to(device=device, dtype=calc_dt)
                ).clamp(0.5, 12.0)
                bias_ca = self.router_cons_bias.to(device=device, dtype=calc_dt)
                g_bm = (med_new - cur_banks["B_med"]).to(dtype=calc_dt)
                p_bm = cur_banks["ema_b_med"].detach().to(dtype=calc_dt)
                gbm_n = torch.sqrt((g_bm * g_bm).sum(dim=-1, keepdim=True) + 1e-12)
                pbm_n = torch.sqrt((p_bm * p_bm).sum(dim=-1, keepdim=True) + 1e-12)
                has_bm = pbm_n > 1e-6
                cos_bm = torch.where(
                    has_bm,
                    (g_bm * p_bm).sum(dim=-1, keepdim=True) / (gbm_n * pbm_n).clamp_min(1e-12),
                    torch.full_like(pbm_n, 0.25),
                ).clamp(-1.0, 1.0)
                cons_gate_a_ms = torch.sigmoid(beta_ca[1] * cos_bm + bias_ca[1]).to(dtype=orig_dt)
                cand_ema_bm = torch.where(
                    has_bm, 0.85 * p_bm + 0.15 * g_bm.detach(), g_bm.detach()
                ).to(dtype=orig_dt)
                new_ema_b_med = (
                    torch.where(v15_frz_col, cur_banks["ema_b_med"], cand_ema_bm)
                    if v15_ks_active
                    else cand_ema_bm
                )
                if new_ema_b_fast is not None and v15_ks_active:
                    new_ema_b_fast = torch.where(
                        v15_frz_col, cur_banks["ema_b_fast"], new_ema_b_fast
                    )

        read_pred_slow = (cur_banks["B_slow"] * k_slow_flat).sum(dim=-1, keepdim=True) * k_slow_flat
        surp_slow_raw = target_vec - read_pred_slow
        if self.use_3mem_delta_erasure and self.router_asset_delta_raw is not None:
            b_a_raw = self.router_asset_delta_raw.to(device=device, dtype=orig_dt)
            beta_a3 = (
                0.25 * v15_lr_col_o * torch.sigmoid(b_a_raw[2]) * write_gate_a * pi_a_dt[:, 2:3]
            )
            ds_h = 0.35 * self.huber_delta
            ss_n = torch.sqrt((surp_slow_raw * surp_slow_raw).sum(dim=-1, keepdim=True) + 1e-12)
            yaad_s = torch.clamp(ds_h / ss_n, max=1.0) / (1.0 + (ss_n / max(ds_h, 1e-4)).pow(2))
            surp_slow = surp_slow_raw * yaad_s
            b_slow_base = cur_banks["B_slow"] - beta_a3 * read_pred_slow
            slow_delta_write = beta_a3 * (read_pred_slow + surp_slow)
        else:
            surp_slow = torch.clamp(surp_slow_raw, -self.huber_delta, self.huber_delta)
            b_slow_base = cur_banks["B_slow"]
            slow_delta_write = torch.zeros_like(surp_slow)

        if self.use_f1_semigroup_clock and a_dt_row_c is not None:
            _lam_s = self._lambda_lo[2].to(device=device, dtype=orig_dt) + 0.5 * self._lambda_span[
                2
            ].to(device=device, dtype=orig_dt)
            alpha_a3 = (-torch.expm1(-(_lam_s * a_dt_row_c.to(dtype=orig_dt)))) * v15_lr_col_o
        else:
            alpha_a3 = 0.5 * (self.alpha_slow_range[0] + self.alpha_slow_range[1]) * v15_lr_col_o
        cons_slow = 0.015 * v15_lr_col_o * write_gate_a * pi_a_dt[:, 2:3] * cons_gate_a_ms
        slow_new = (
            (1.0 - alpha_a3) * b_slow_base
            + slow_delta_write
            + cons_slow * med_new
            + theta_a3 * surp_slow
        )
        slow_new = 10.0 * torch.tanh(slow_new / 10.0)
        if self.use_f1_semigroup_clock:
            _b_cap_s = float(self.f1_write_ball_cap)
            slow_new = slow_new * torch.clamp(
                _b_cap_s / (slow_new.norm(dim=-1, keepdim=True) + 1e-6), max=1.0
            )
        if v15_ks_active:
            slow_new = torch.where(v15_frz_col, cur_banks["B_slow"], slow_new)

        if v15_frozen_write and state is not None:
            frozen_state = {
                k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in state.items()
            }
            if detach_state:
                det_f = self.detach_state(frozen_state)
                if not (det_f is not None):
                    raise RuntimeError("Invariant violation: det_f is not None")
                frozen_state = det_f
            diag_frozen = dict(
                cond_upper_bound=cond_ub,
                tukey_zero_frac=(w_tukey.detach() <= 1e-8).to(dtype=calc_dt).mean(),
                cons_gate_fm=cons_gate_fm_diag,
                cons_gate_ms=cons_gate_ms_diag,
                shock_z=shock_z.detach(),
                **pi_diag,
            )
            return frozen_state, diag_frozen

        updated_active: dict[str, torch.Tensor] = dict(
            B_fast=fast_new, B_fast_mom=mom_new, B_med=med_new, B_slow=slow_new
        )
        if new_ema_b_fast is not None and new_ema_b_med is not None:
            updated_active["ema_b_fast"] = new_ema_b_fast
            updated_active["ema_b_med"] = new_ema_b_med

        # Update per-asset seen count (0-sync, incremented by active write mask)
        seen_inc = (
            torch.where(
                torch.isfinite(write_mask.detach().to(device=device, dtype=calc_dt).reshape(-1)),
                write_mask.detach().to(device=device, dtype=calc_dt).reshape(-1),
                torch.zeros((n_assets,), device=device, dtype=calc_dt),
            ).clamp(0.0, 1.0)
            if write_mask is not None
            else torch.ones((n_assets,), device=device, dtype=calc_dt)
        )
        if v15_ks_active:
            seen_inc = torch.where(v15_frz_t, torch.zeros_like(seen_inc), seen_inc)
        cur_seen_new = cur_banks["asset_seen_count"].detach().to(dtype=calc_dt) + seen_inc

        # 4) Pack canonical sorted `asset_ids` table with 0-sync LRU + sentinel compaction
        #    (never bloats on repeated panels, never drops active/new high-ID IPOs at cap!)
        prev_step = (
            state["table_step"].to(device=device, dtype=torch.long)
            if (state is not None and isinstance(state.get("table_step"), torch.Tensor))
            else torch.zeros((), device=device, dtype=torch.long)
        )
        cur_step = (
            prev_step + (~v15_all_frozen_t).to(dtype=torch.long) if v15_ks_active else prev_step + 1
        )

        if cur_ids is not None:
            if (
                prev_ids is None
                or prev_ids.shape[0] == 0
                or state is None
                or "asset_ids" not in state
            ):
                sort_idx = torch.argsort(cur_ids, stable=True)
                c_sorted = cur_ids[sort_idx]
                c_is_dup = torch.zeros_like(c_sorted, dtype=torch.bool)
                if c_sorted.shape[0] > 1:
                    c_is_dup[:-1] = c_sorted[:-1] == c_sorted[1:]
                sentinel_t = torch.full_like(c_sorted, _ASSET_ID_SENTINEL)
                c_invalid = (c_sorted < 0) | (c_sorted >= _ASSET_ID_SENTINEL)
                dedup_ids = torch.where(c_is_dup | c_invalid, sentinel_t, c_sorted)
                d_order = torch.argsort(dedup_ids, stable=True)
                sorted_ids = dedup_ids[d_order]
                is_real_1d = (sorted_ids >= 0) & (sorted_ids < _ASSET_ID_SENTINEL)
                is_real = is_real_1d.unsqueeze(-1)
                new_state: dict[str, torch.Tensor] = {}
                for k in all_bank_keys:
                    b_s = updated_active[k][sort_idx][d_order]
                    new_state[k] = torch.where(is_real, b_s, torch.zeros_like(b_s))
                new_state["asset_ids"] = sorted_ids
                new_state["asset_last_seen"] = torch.where(
                    is_real_1d, cur_step.expand_as(sorted_ids), torch.zeros_like(sorted_ids)
                )
                sc_s = cur_seen_new[sort_idx][d_order]
                new_state["asset_seen_count"] = torch.where(
                    is_real_1d, sc_s, torch.zeros_like(sc_s)
                ).detach()
            else:
                p_len = prev_ids.shape[0]
                c_order = torch.argsort(cur_ids, stable=True)
                c_sorted = cur_ids[c_order]
                c_is_dup = torch.zeros_like(c_sorted, dtype=torch.bool)
                if c_sorted.shape[0] > 1:
                    c_is_dup[:-1] = c_sorted[:-1] == c_sorted[1:]
                pos = torch.searchsorted(prev_ids, c_sorted)
                safe_pos = pos.clamp(max=p_len - 1)
                in_prev = (
                    (pos < p_len)
                    & (prev_ids[safe_pos] == c_sorted)
                    & (c_sorted >= 0)
                    & (c_sorted < _ASSET_ID_SENTINEL)
                )
                upd_mask = in_prev & (~c_is_dup)
                dummy_pos = torch.full_like(safe_pos, p_len)
                scatter_pos_1d = torch.where(upd_mask, safe_pos, dummy_pos)
                scatter_idx = scatter_pos_1d.unsqueeze(-1).expand(-1, self.hidden_dim)

                prev_real = (prev_ids >= 0) & (prev_ids < _ASSET_ID_SENTINEL)
                prev_ls_raw = state.get("asset_last_seen")
                if isinstance(prev_ls_raw, torch.Tensor) and prev_ls_raw.shape[0] == p_len:
                    prev_ls = prev_ls_raw.to(device=device, dtype=torch.long)
                else:
                    prev_ls = torch.where(
                        prev_real,
                        torch.ones_like(prev_ids),
                        torch.zeros_like(prev_ids),
                    )
                cur_step_vec = cur_step.expand_as(c_sorted)
                prev_ls_ext = torch.cat(
                    [prev_ls, torch.zeros((1,), device=device, dtype=torch.long)], dim=0
                )
                prev_ls_upd = prev_ls_ext.scatter(0, scatter_pos_1d, cur_step_vec)[:p_len]
                prev_ls_upd = torch.where(prev_real, prev_ls_upd, torch.zeros_like(prev_ls_upd))

                sentinel_t = torch.full_like(c_sorted, _ASSET_ID_SENTINEL)
                is_new_ipo = (
                    (~(in_prev | c_is_dup)) & (c_sorted >= 0) & (c_sorted < _ASSET_ID_SENTINEL)
                )
                add_ids = torch.where(is_new_ipo, c_sorted, sentinel_t)
                add_ls = torch.where(is_new_ipo, cur_step_vec, torch.zeros_like(c_sorted))

                prev_ids_clean = torch.where(
                    prev_real, prev_ids, torch.full_like(prev_ids, _ASSET_ID_SENTINEL)
                )
                merged_ids = torch.cat([prev_ids_clean, add_ids], dim=0)
                merged_ls = torch.cat([prev_ls_upd, add_ls], dim=0)

                hard_cap = max(int(self.max_asset_table), c_sorted.shape[0])
                cap = min(hard_cap, max(p_len, c_sorted.shape[0] * 4))
                if merged_ids.shape[0] > cap:
                    # Evict sentinels (ls == 0) FIRST, then oldest last_seen delisted rows;
                    # active & brand-new IPO rows (ls == cur_step) are NEVER dropped!
                    keep_idx = torch.argsort(merged_ls, descending=True, stable=True)[:cap]
                    kept_ids = merged_ids[keep_idx]
                    kept_ls = merged_ls[keep_idx]
                    id_sort = torch.argsort(kept_ids, stable=True)
                    m_order = keep_idx[id_sort]
                    sorted_ids = kept_ids[id_sort]
                    sorted_ls = kept_ls[id_sort]
                else:
                    m_order = torch.argsort(merged_ids, stable=True)
                    sorted_ids = merged_ids[m_order]
                    sorted_ls = merged_ls[m_order]

                is_real_1d = (sorted_ids >= 0) & (sorted_ids < _ASSET_ID_SENTINEL)
                is_real = is_real_1d.unsqueeze(-1)
                pad_row = torch.zeros((1, self.hidden_dim), device=device, dtype=orig_dt)
                add_keep = is_new_ipo.unsqueeze(-1)
                new_state = {}
                for k in all_bank_keys:
                    prev_raw_k = state.get(k)
                    prev_bank = (
                        prev_raw_k.to(device=device, dtype=orig_dt)
                        if (isinstance(prev_raw_k, torch.Tensor) and prev_raw_k.shape[0] == p_len)
                        else torch.zeros((p_len, self.hidden_dim), device=device, dtype=orig_dt)
                    )
                    cur_s_bank = updated_active[k][c_order]
                    prev_ext = torch.cat([prev_bank, pad_row], dim=0)
                    prev_upd = prev_ext.scatter(0, scatter_idx, cur_s_bank)[:p_len]
                    add_bank = torch.where(add_keep, cur_s_bank, torch.zeros_like(cur_s_bank))
                    merged_bank = torch.cat([prev_upd, add_bank], dim=0)
                    gathered_m = merged_bank[m_order]
                    new_state[k] = torch.where(is_real, gathered_m, torch.zeros_like(gathered_m))
                new_state["asset_ids"] = torch.where(
                    is_real_1d, sorted_ids, torch.full_like(sorted_ids, _ASSET_ID_SENTINEL)
                )
                new_state["asset_last_seen"] = torch.where(
                    is_real_1d, sorted_ls, torch.zeros_like(sorted_ls)
                )
                prev_sc_raw = state.get("asset_seen_count")
                if isinstance(prev_sc_raw, torch.Tensor) and prev_sc_raw.shape[0] == p_len:
                    prev_sc = prev_sc_raw.to(device=device, dtype=calc_dt)
                else:
                    prev_sc = ((prev_ids >= 0) & (prev_ids < _ASSET_ID_SENTINEL)).to(dtype=calc_dt)
                cur_sc_sorted = cur_seen_new[c_order]
                prev_sc_ext = torch.cat(
                    [prev_sc, torch.zeros((1,), device=device, dtype=calc_dt)], dim=0
                )
                prev_sc_upd = prev_sc_ext.scatter(0, scatter_pos_1d, cur_sc_sorted)[:p_len]
                add_sc = torch.where(is_new_ipo, cur_sc_sorted, torch.zeros_like(cur_sc_sorted))
                merged_sc = torch.cat([prev_sc_upd, add_sc], dim=0)[m_order]
                new_state["asset_seen_count"] = torch.where(
                    is_real_1d, merged_sc, torch.zeros_like(merged_sc)
                ).detach()
        else:
            new_state = updated_active
            new_state["asset_seen_count"] = cur_seen_new.detach()

        new_state["table_step"] = cur_step.detach()
        if new_ema_g_fast is not None and new_ema_g_med is not None:
            new_state["ema_g_fast"] = new_ema_g_fast.detach()
            new_state["ema_g_med"] = new_ema_g_med.detach()

        if v15_ks_active:
            m_next_3 = torch.where(
                v15_all_frozen_t, m_prev_3.to(device=device, dtype=m_next_3.dtype), m_next_3
            )
            prev_shock_raw = (
                state["last_shock_z"].detach().to(device=device, dtype=shock_z.dtype)
                if (state is not None and isinstance(state.get("last_shock_z"), torch.Tensor))
                else torch.zeros_like(shock_z)
            )
            new_err_ema = torch.where(v15_all_frozen_t, raw_prev_ema, new_err_ema)
            new_err_var = torch.where(v15_all_frozen_t, raw_prev_var, new_err_var)
            new_err_steps = torch.where(v15_all_frozen_t, prev_steps, new_err_steps)
            shock_z = torch.where(v15_all_frozen_t, prev_shock_raw, shock_z)
        new_state["M_fast"] = m_next_3[0]
        new_state["M_med"] = m_next_3[1]
        new_state["M_slow"] = m_next_3[2]
        new_state["err_ema"] = new_err_ema.detach()
        new_state["err_var"] = new_err_var.detach()
        new_state["err_steps"] = new_err_steps.detach()
        new_state["last_shock_z"] = shock_z.detach()

        if detach_state:
            det = self.detach_state(new_state)
            if not (det is not None):
                raise RuntimeError("Invariant violation: det is not None")
            new_state = det

        diag = dict(
            cond_upper_bound=cond_ub,
            tukey_zero_frac=(w_tukey.detach() <= 1e-8).to(dtype=calc_dt).mean(),
            cons_gate_fm=cons_gate_fm_diag,
            cons_gate_ms=cons_gate_ms_diag,
            **pi_diag,
        )
        return new_state, diag


# ---------------------------------------------------------------------------
# 3. Family 3 + DCA Transfer: Dynamic Depth / Cross-Memory Router (GRN-v3)
# ---------------------------------------------------------------------------


class DynamicDepthMemoryRouter(nn.Module):
    """GRN-v3 / DCA-style per-asset dynamic router over `[h_raw, mem_fast, mem_med, mem_slow, ...]`.

    Computes input-dependent per-asset routing weights over an arbitrary list of `L <= max_sources`
    source tensors `[N, D]` in master precision FP32/FP64 with exact near-identity initialization
    (dominant weight on `primary_idx`, zero-init dynamic projection -> smooth gradient wakeup).
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        context_dim: int = 8,
        max_sources: int = 8,
        primary_idx: int = 0,
        primary_bias: float = 2.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.max_sources = int(max_sources)
        self.primary_idx = int(primary_idx)

        init_static = torch.zeros(self.max_sources, dtype=torch.float32)
        if 0 <= self.primary_idx < self.max_sources:
            init_static[self.primary_idx] = float(primary_bias)
        self.router_static_logits = nn.Parameter(init_static)

        self.router_q_norm = RMSNormSOTA(self.hidden_dim, eps=eps)
        in_d = self.hidden_dim + max(0, self.context_dim)
        self.router_dyn_proj = nn.Linear(in_d, self.max_sources, bias=False)
        nn.init.zeros_(self.router_dyn_proj.weight)
        self.router_dyn_scale = nn.Parameter(torch.full((), 0.25, dtype=torch.float32))

    def forward(
        self,
        sources: list[torch.Tensor],
        *,
        query_h: torch.Tensor,
        ctx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route `sources` (`L` tensors `[N, D]`) per asset -> `(routed [N, D], probs [N, L])`."""
        n_src = len(sources)
        if n_src < 1 or n_src > self.max_sources:
            raise ValueError(f"Expected 1 <= len(sources) <= {self.max_sources}; got {n_src}")
        n_assets = query_h.shape[0]
        device, orig_dt = query_h.device, query_h.dtype
        if n_assets == 0:
            return (
                torch.empty((0, self.hidden_dim), device=device, dtype=orig_dt),
                torch.empty((0, n_src), device=device, dtype=orig_dt),
            )

        calc_dt = _calc_dtype(orig_dt)
        with _autocast_disabled(device):
            src_stack = torch.stack(
                [
                    torch.where(
                        torch.isfinite(s.to(dtype=calc_dt)),
                        s.to(dtype=calc_dt),
                        torch.zeros_like(s, dtype=calc_dt),
                    )
                    for s in sources
                ],
                dim=1,
            )  # [N, L, D]
            q_c = query_h.to(dtype=calc_dt)
            q_c = torch.where(torch.isfinite(q_c), q_c, torch.zeros_like(q_c))
            q_n = self.router_q_norm(q_c)

            if self.context_dim > 0:
                if ctx is not None and ctx.shape[-1] == self.context_dim:
                    c_c = ctx.to(device=device, dtype=calc_dt)
                    c_c = torch.where(
                        torch.isfinite(c_c), c_c.clamp(-8.0, 8.0), torch.zeros_like(c_c)
                    )
                else:
                    c_c = torch.zeros((n_assets, self.context_dim), device=device, dtype=calc_dt)
                r_in = torch.cat([q_n, c_c], dim=-1)
            else:
                r_in = q_n

            w_proj = self.router_dyn_proj.weight[:n_src].to(device=device, dtype=calc_dt)
            dyn_logits = F.linear(r_in, w_proj, None)  # [N, L]
            stat_logits = self.router_static_logits[:n_src].to(device=device, dtype=calc_dt)
            scale = self.router_dyn_scale.to(device=device, dtype=calc_dt)
            logits = stat_logits.unsqueeze(0) + scale * dyn_logits
            # Shift-by-max softmax
            probs = torch.softmax(logits - logits.max(dim=-1, keepdim=True).values, dim=-1)
            routed = torch.einsum("nl,nld->nd", probs, src_stack)
        return routed.to(dtype=orig_dt), probs.to(dtype=orig_dt)


# ---------------------------------------------------------------------------
# 4. Family 4 Transfer: Zero-Init Residual Soft Top-K GPU Quant Tool Adapter
# ---------------------------------------------------------------------------


class CompactQuantToolAdapter(nn.Module):
    """Zero-init residual soft top-k adapter calling 4 verified zero-sync GPU quant tools.

    Tools:
      - `T0_cs_neutralizer`: Cross-sectional median/MAD z-score & Gaussian rank neutralizer.
      - `T1_robust_vol_tail`: Robust vol/tail asymmetry & epistemic SNR estimator.
      - `T2_factor_residualizer`: Exact MAD-clipped ridge OLS factor residualizer (`solve_ex`).
      - `T3_triton_fista_shrinkage`: Verified 1-CTA Triton FISTA proximal shrinkage (`P+`).
    """

    TOOL_NAMES: tuple[str, ...] = (
        "cs_neutralizer",
        "robust_vol_tail",
        "factor_residualizer",
        "triton_fista_shrinkage",
    )

    def __init__(
        self,
        hidden_dim: int,
        *,
        context_dim: int = 8,
        top_k: int = 2,
        router_mode: Literal["soft", "uniform"] = "soft",
        fista_steps: int = 6,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.n_tools = 4
        self.top_k = max(1, min(int(top_k), self.n_tools))
        self.router_mode = str(router_mode)
        self.eps = float(eps)

        mid = max(16, self.hidden_dim // 2)
        cs_proj_dim = min(16, max(4, self.hidden_dim // 4))

        # T0: Cross-Sectional Neutralizer
        self.t0_down = nn.Linear(self.hidden_dim, cs_proj_dim, bias=False)
        self.t0_up = nn.Sequential(
            nn.Linear(2 * cs_proj_dim, mid),
            nn.SiLU(),
            nn.Linear(mid, self.hidden_dim),
        )

        # T1: Robust Vol/Tail Estimator (6 robust scalars -> mid -> D)
        self.t1_mlp = nn.Sequential(
            nn.Linear(6, mid),
            nn.SiLU(),
            nn.Linear(mid, self.hidden_dim),
        )

        # T2: Factor Residualizer (`[h_idio, sys_ratio]` -> D)
        self.t2_proj = nn.Linear(self.hidden_dim + 1, self.hidden_dim)

        # T3: Triton FISTA Proximal Shrinkage (6 proximal diagnostics -> mid -> D)
        self.portfolio_layer = DifferentiablePortfolioLayer(
            steps=int(fista_steps),
            risk_aversion=2.0,
            factor_penalty=8.0,
            l1_cost=0.001,
            gross_limit=1.0,
            pos_cap=0.10,
            holding_days=10.0,
        )
        self.t3_mlp = nn.Sequential(
            nn.Linear(6, mid),
            nn.SiLU(),
            nn.Linear(mid, self.hidden_dim),
        )

        # Equal-RMS norm per tool
        self.tool_norms = nn.ModuleList(
            [RMSNormSOTA(self.hidden_dim, eps=eps) for _ in range(self.n_tools)]
        )

        # Soft top-k router (`router_` prefix -> 1.0x LR in muP) + DeepSeek Aux-Loss-Free bias
        self.tool_router_h_norm = RMSNormSOTA(self.hidden_dim, eps=eps)
        self.tool_router_ctx_norm = RMSNormSOTA(max(1, self.context_dim), eps=eps)
        self.tool_router_proj = nn.Linear(self.hidden_dim + max(1, self.context_dim), self.n_tools)
        nn.init.normal_(self.tool_router_proj.weight, std=0.05 / math.sqrt(self.hidden_dim))
        nn.init.zeros_(self.tool_router_proj.bias)
        self.register_buffer("tool_balance_bias", torch.zeros(self.n_tools, dtype=torch.float32))

        # Zero-init residual projection -> bit-exact identity at init + live step-1 grad!
        self.tool_out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        nn.init.zeros_(self.tool_out_proj.weight)

    @torch.no_grad()
    def update_balance_bias(self, tool_loads: torch.Tensor, *, lr: float = 0.05) -> None:
        """DeepSeek-V3 Aux-Loss-Free balance bias update strictly in `train()` (0 syncs)."""
        if not self.training:
            return
        target = 1.0 / float(self.n_tools)
        loads = tool_loads.detach().to(device=self.tool_balance_bias.device, dtype=torch.float32)
        diff = target - loads
        step = lr * torch.sign(diff) * torch.clamp(diff.abs() * self.n_tools, 0.2, 2.0)
        self.tool_balance_bias.add_(step)
        self.tool_balance_bias.sub_(self.tool_balance_bias.mean())
        self.tool_balance_bias.clamp_(-3.0, 3.0)

    def forward(
        self,
        h: torch.Tensor,
        *,
        ctx: torch.Tensor | None = None,
        alpha0: torch.Tensor | None = None,
        vol0: torch.Tensor | None = None,
        epist0: torch.Tensor | None = None,
        quantiles: torch.Tensor | None = None,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        w_prev: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Execute all 4 GPU quant tools with soft top-k routing and zero-init residual."""
        n_assets = h.shape[0]
        device, orig_dt = h.device, h.dtype
        zero_s = torch.zeros((), device=device, dtype=orig_dt)
        if n_assets == 0:
            return (
                h,
                dict(
                    tool_probs=torch.empty((0, self.n_tools), device=device, dtype=orig_dt),
                    tool_loads=torch.full(
                        (self.n_tools,), 1.0 / float(self.n_tools), device=device, dtype=orig_dt
                    ),
                    tool_aux_loss=zero_s,
                    portfolio_weights=torch.empty((0,), device=device, dtype=orig_dt),
                ),
            )

        calc_dt = _calc_dtype(orig_dt)
        h_clean = torch.where(torch.isfinite(h), h, torch.zeros_like(h))

        # --- T0: Cross-Sectional Neutralizer ---
        with _autocast_disabled(device):
            z0 = F.linear(
                h_clean.to(dtype=calc_dt),
                self.t0_down.weight.to(device=device, dtype=calc_dt),
                None,
            )
            from .blackwell_fp32_kernels_v2 import deterministic_median

            if fm8_partition_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_gaussian_rank_features,
                    fm8_partitioned_median_and_mad,
                )

                med0, mad0 = fm8_partitioned_median_and_mad(
                    z0, fm8_partition_ids=fm8_partition_ids, mad_scale=1.4826
                )
                z_mad = ((z0 - med0) / mad0.clamp_min(1e-4)).clamp(-6.0, 6.0)
                g_rk = fm8_partitioned_gaussian_rank_features(
                    z0, fm8_partition_ids=fm8_partition_ids, clip_val=6.0
                ).to(dtype=calc_dt)
            elif n_assets >= 3:
                med0 = deterministic_median(z0, dim=0, keepdim=True)
                mad0 = deterministic_median((z0 - med0).abs(), dim=0, keepdim=True) * 1.4826
                z_mad = ((z0 - med0) / mad0.clamp_min(1e-4)).clamp(-6.0, 6.0)
                g_rk = gaussian_rank_features(z0, clip_val=6.0).to(dtype=calc_dt)
            else:
                z_mad = z0 - z0.mean(dim=0, keepdim=True)
                g_rk = torch.zeros_like(z0)
            t0_in = torch.cat([z_mad, g_rk], dim=-1).to(dtype=orig_dt)
        t0_out = self.tool_norms[0](self.t0_up(t0_in))

        # --- T1: Robust Vol/Tail Estimator ---
        with _autocast_disabled(device):
            a_c = (
                torch.where(
                    torch.isfinite(alpha0.to(device=device, dtype=calc_dt)),
                    alpha0.to(device=device, dtype=calc_dt),
                    torch.zeros((n_assets,), device=device, dtype=calc_dt),
                )
                if alpha0 is not None
                else torch.zeros((n_assets,), device=device, dtype=calc_dt)
            )
            v_c = (
                torch.where(
                    torch.isfinite(vol0.detach().to(device=device, dtype=calc_dt)),
                    vol0.detach().to(device=device, dtype=calc_dt),
                    torch.full((n_assets,), 0.02, device=device, dtype=calc_dt),
                ).clamp_min(1e-4)
                if vol0 is not None
                else torch.full((n_assets,), 0.02, device=device, dtype=calc_dt)
            )
            e_c = (
                torch.where(
                    torch.isfinite(epist0.detach().to(device=device, dtype=calc_dt)),
                    epist0.detach().to(device=device, dtype=calc_dt),
                    torch.full((n_assets,), 0.01, device=device, dtype=calc_dt),
                ).clamp_min(1e-5)
                if epist0 is not None
                else torch.full((n_assets,), 0.01, device=device, dtype=calc_dt)
            )
            if fm8_partition_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_median_and_mad,
                    fm8_partitioned_weighted_mean,
                    fm8_partitioned_zscore_clip,
                )

                v_med_p, _ = fm8_partitioned_median_and_mad(
                    v_c, fm8_partition_ids=fm8_partition_ids
                )
                v_med = v_med_p.clamp_min(1e-4)
                v_ratio = torch.log((v_c / v_med).clamp(0.1, 10.0))
                a_z = fm8_partitioned_zscore_clip(
                    a_c, fm8_partition_ids=fm8_partition_ids, clip_val=6.0, eps=1e-4
                )
                ones_v = torch.ones_like(v_c)
                v_mu_p = fm8_partitioned_weighted_mean(
                    v_c, ones_v, fm8_partition_ids=fm8_partition_ids
                )
                v_var_p = fm8_partitioned_weighted_mean(
                    (v_c - v_mu_p).pow(2), ones_v, fm8_partition_ids=fm8_partition_ids
                )
                v_sd_p = torch.sqrt(v_var_p.clamp_min(0.0))
            else:
                v_med = deterministic_median(v_c).clamp_min(1e-4)
                v_ratio = torch.log((v_c / v_med).clamp(0.1, 10.0))
                a_mean = a_c.mean()
                a_std = torch.sqrt((a_c - a_mean).pow(2).mean().clamp_min(1e-8))
                a_z = ((a_c - a_mean) / a_std).clamp(-6.0, 6.0)
                v_sd_p = torch.full_like(v_c, 0.0) + v_c.std(unbiased=False)
            snr = torch.tanh(a_c.abs() / (e_c + 0.25 * v_c + 1e-4))
            if quantiles is not None and quantiles.shape[-1] >= 9:
                q_raw = quantiles.detach().to(device=device, dtype=calc_dt)
                q_c = torch.where(
                    torch.isfinite(q_raw), q_raw.clamp(-10.0, 10.0), torch.zeros_like(q_raw)
                )
                q_0 = q_c[:, 0, :] if q_c.ndim == 3 else q_c
                q_lo, q_med_v, q_hi = q_0[:, 2], q_0[:, 4], q_0[:, 6]
                iqr = (q_hi - q_lo).clamp_min(1e-4)
                tail_skew = torch.tanh(((q_hi - q_med_v) - (q_med_v - q_lo)) / iqr)
                iqr_vol = torch.log((iqr / (2.5631 * v_c)).clamp(0.1, 10.0))
            else:
                tail_skew = torch.zeros_like(v_c)
                iqr_vol = torch.zeros_like(v_c)
            cs_disp = torch.log1p(v_sd_p * 20.0)
            t1_feats = torch.stack([v_ratio, a_z, snr, tail_skew, iqr_vol, cs_disp], dim=-1).to(
                dtype=orig_dt
            )
        t1_out = self.tool_norms[1](self.t1_mlp(t1_feats))

        # Pre-sanitize exposures / rmt_loadings so NaN/Inf never leak into T2 OLS or T3 FISTA
        exp_clean: torch.Tensor | None = None
        if exposures is not None:
            e_raw = exposures.detach().to(device=device, dtype=orig_dt)
            exp_clean = torch.where(
                torch.isfinite(e_raw), e_raw.clamp(-20.0, 20.0), torch.zeros_like(e_raw)
            )
        rmt_clean: torch.Tensor | None = None
        if rmt_loadings is not None:
            r_raw = rmt_loadings.detach().to(device=device, dtype=orig_dt)
            rmt_clean = torch.where(
                torch.isfinite(r_raw), r_raw.clamp(-20.0, 20.0), torch.zeros_like(r_raw)
            )

        # --- T2: Factor Residualizer (MAD-clipped ridge OLS; FM-8 isolated if partition IDs given)
        if fm8_partition_ids is not None:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                fm8_partitioned_factor_decompose,
            )

            h_sys, h_idio = fm8_partitioned_factor_decompose(
                h_clean,
                fm8_partition_ids=fm8_partition_ids,
                exposures=exp_clean,
                rmt_loadings=rmt_clean,
                ridge=1e-3,
            )
        else:
            h_sys, h_idio = DifferentiableQuantToolbox.decompose_factors(
                h_clean, exposures=exp_clean, rmt_loadings=rmt_clean, ridge=1e-3
            )
        with _autocast_disabled(device):
            sys_n = h_sys.detach().to(dtype=calc_dt).norm(dim=-1, keepdim=True)
            tot_n = h_clean.detach().to(dtype=calc_dt).norm(dim=-1, keepdim=True).clamp_min(1e-6)
            sys_ratio = (sys_n / tot_n).clamp(0.0, 2.0).to(dtype=orig_dt)
        t2_out = self.tool_norms[2](self.t2_proj(torch.cat([h_idio, sys_ratio], dim=-1)))

        # --- T3: Triton FISTA Proximal Shrinkage (fast 1-CTA Triton path with detached aux!) ---
        with _autocast_disabled(device):
            if n_assets >= 2 and fm8_partition_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_weighted_mean,
                )

                wp_d = (
                    torch.where(
                        torch.isfinite(w_prev.detach().to(device=device, dtype=calc_dt)),
                        w_prev.detach().to(device=device, dtype=calc_dt),
                        torch.zeros((n_assets,), device=device, dtype=calc_dt),
                    )
                    if w_prev is not None
                    else None
                )
                inv_v = 1.0 / (v_c * v_c + 1e-4)
                raw_s = a_c * inv_v
                s_mu = fm8_partitioned_weighted_mean(
                    raw_s, torch.ones_like(raw_s), fm8_partition_ids=fm8_partition_ids
                )
                s_c = raw_s - s_mu
                # Zero-sync per-partition gross normalization & cardinality (P1-P2A-R3)
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    _validate_fm8_part_idx_1d,
                )

                _p_idx_t3 = _validate_fm8_part_idx_1d(fm8_partition_ids, n_assets, device)
                _cnt_p_t3 = (
                    torch.zeros((n_assets,), device=device, dtype=calc_dt)
                    .scatter_add(
                        0, _p_idx_t3, torch.ones((n_assets,), device=device, dtype=calc_dt)
                    )
                    .gather(0, _p_idx_t3)
                    .clamp_min(1.0)
                )
                p_abs_mean = fm8_partitioned_weighted_mean(
                    s_c.abs(), torch.ones_like(s_c), fm8_partition_ids=fm8_partition_ids
                ).clamp_min(1e-6)
                pos_cap = float(getattr(self.portfolio_layer, "pos_cap", 0.05))
                w_opt = (s_c / (p_abs_mean * _cnt_p_t3)).clamp(-pos_cap, pos_cap)
            elif n_assets >= 2:
                _cnt_p_t3 = None
                exp_d = exp_clean.to(dtype=calc_dt) if exp_clean is not None else None
                wp_d = (
                    torch.where(
                        torch.isfinite(w_prev.detach().to(device=device, dtype=calc_dt)),
                        w_prev.detach().to(device=device, dtype=calc_dt),
                        torch.zeros((n_assets,), device=device, dtype=calc_dt),
                    )
                    if w_prev is not None
                    else None
                )
                w_opt = self.portfolio_layer(a_c, vol=v_c, exposures=exp_d, w_prev=wp_d)
            else:
                _cnt_p_t3 = None
                w_opt = torch.zeros((n_assets,), device=device, dtype=calc_dt)
                wp_d = None
            dw = w_opt if wp_d is None else (w_opt - wp_d)
            if _cnt_p_t3 is not None:
                dw = torch.where(_cnt_p_t3 > 1.0, dw, w_opt)
            w_scale: torch.Tensor | float = _cnt_p_t3 if _cnt_p_t3 is not None else float(n_assets)
            fista_feats = torch.stack(
                [
                    (w_opt * w_scale).clamp(-10.0, 10.0),
                    (dw * w_scale).clamp(-10.0, 10.0),
                    (w_opt.abs() * w_scale).clamp(0.0, 10.0),
                    (w_opt * v_c * w_scale * 10.0).clamp(-10.0, 10.0),
                    torch.tanh((a_c - 0.001 * torch.sign(w_opt)) * 20.0),
                    (w_opt.abs() > 1e-5).to(dtype=calc_dt),
                ],
                dim=-1,
            ).to(dtype=orig_dt)
        t3_out = self.tool_norms[3](self.t3_mlp(fista_feats))

        # --- Soft Top-K Router ---
        tools_stack = torch.stack([t0_out, t1_out, t2_out, t3_out], dim=1)  # [N, 4, D]
        with _autocast_disabled(device):
            if self.router_mode == "uniform":
                probs = torch.full(
                    (n_assets, self.n_tools),
                    1.0 / float(self.n_tools),
                    device=device,
                    dtype=calc_dt,
                )
            else:
                if ctx is not None and ctx.shape[-1] == self.context_dim:
                    c_c = ctx.to(device=device, dtype=calc_dt)
                    c_c = torch.where(
                        torch.isfinite(c_c), c_c.clamp(-8.0, 8.0), torch.zeros_like(c_c)
                    )
                else:
                    c_c = torch.zeros(
                        (n_assets, max(1, self.context_dim)), device=device, dtype=calc_dt
                    )
                r_in = torch.cat(
                    [
                        self.tool_router_h_norm(h_clean.to(dtype=calc_dt)),
                        self.tool_router_ctx_norm(c_c),
                    ],
                    dim=-1,
                )
                logits = F.linear(
                    r_in,
                    self.tool_router_proj.weight.to(device=device, dtype=calc_dt),
                    self.tool_router_proj.bias.to(device=device, dtype=calc_dt),
                )
                bb = self.tool_balance_bias.to(device=device, dtype=calc_dt)
                if torch.is_grad_enabled():
                    bb = bb.clone()
                logits = logits + bb.unsqueeze(0)
                if self.top_k < self.n_tools:
                    top_vals, _ = torch.topk(logits, k=self.top_k, dim=-1)
                    kth = top_vals[:, -1:].detach()
                    top_mask = logits >= kth - 1e-7
                    probs = _stable_masked_softmax(logits, top_mask, dim=-1)
                else:
                    probs = torch.softmax(logits - logits.max(dim=-1, keepdim=True).values, dim=-1)

            # Lightweight load-balance + decorrelation auxiliary loss
            loads = probs.mean(dim=0)
            target_l = 1.0 / float(self.n_tools)
            balance_loss = (loads - target_l).pow(2).sum() * float(self.n_tools)
            t_flat = tools_stack.to(dtype=calc_dt).permute(1, 0, 2).reshape(self.n_tools, -1)
            t_c = t_flat - t_flat.mean(dim=1, keepdim=True)
            t_n = t_c / t_c.norm(dim=1, keepdim=True).clamp_min(1e-6)
            corr = t_n @ t_n.T
            off_mask = 1.0 - torch.eye(self.n_tools, device=device, dtype=calc_dt)
            decor_loss = (corr.pow(2) * off_mask).sum() / float(self.n_tools * (self.n_tools - 1))
            aux_loss = (balance_loss + 0.5 * decor_loss).to(dtype=orig_dt)

        mixed = torch.einsum("nk,nkd->nd", probs.to(dtype=orig_dt), tools_stack)
        h_out = h_clean + self.tool_out_proj(mixed)
        diag = dict(
            tool_probs=probs.detach().to(dtype=orig_dt),
            tool_loads=loads.detach().to(dtype=orig_dt),
            tool_aux_loss=aux_loss,
            portfolio_weights=w_opt.detach().to(dtype=orig_dt),
        )
        return h_out, diag


# ---------------------------------------------------------------------------
# 5. Configuration, Preset Arms (M0..M6) & Full MarsTitanThreeMemoryV3 Model
# ---------------------------------------------------------------------------


MARS_TITAN_3MEM_ARMS: dict[str, dict[str, object]] = {
    "M0_orig_3mem_base": dict(
        description=(
            "Original 3-memory causal MARS-TITAN (Fast/Med/Slow + RMSNorm + SwiGLU + TabM K=8)."
        ),
        use_set_modality_fusion=False,
        use_f2_unitary_fhrr_pi=False,
        use_f3_diffx_loops_routing=False,
        max_loops=1,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=False,
    ),
    "M1_3mem_set_fusion": dict(
        description="M0 + Wave-3B ObservedSlotEncoder + MissingnessAwareSetModalityFusion.",
        use_set_modality_fusion=True,
        use_f2_unitary_fhrr_pi=False,
        use_f3_diffx_loops_routing=False,
        max_loops=1,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=False,
    ),
    "M2_3mem_f2_fhrr_pi": dict(
        description="M0 + F2 Unitary FHRR 2D-Givens binding + Epistemic Precision Pi write gating.",
        use_set_modality_fusion=False,
        use_f2_unitary_fhrr_pi=True,
        use_f3_diffx_loops_routing=False,
        max_loops=1,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=False,
    ),
    "M2b_3mem_super_core": dict(
        description=(
            "M0 + 4 Frontier 3-Memory Core Upgrades ONLY (A: Gated Delta/Yaad erasure, "
            "B: Causal Fast->Med->Slow consolidation, C: Peer cold-start, D: 3-Mem Ortho loss)."
        ),
        use_set_modality_fusion=False,
        use_f2_unitary_fhrr_pi=False,
        use_3mem_delta_erasure=True,
        use_3mem_causal_consolidation=True,
        use_3mem_peer_coldstart=True,
        w_mem_ortho=0.02,
        use_f3_diffx_loops_routing=False,
        max_loops=1,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=False,
    ),
    "M3_3mem_f3_diffx_loops": dict(
        description=(
            "M0 + F3 DiffInducedFactorCrossAttention + K=2 mHC Sinkhorn loops "
            "+ GRN-v3 cross-memory routing."
        ),
        use_set_modality_fusion=False,
        use_f2_unitary_fhrr_pi=False,
        use_f3_diffx_loops_routing=True,
        use_google_dca_qkv_3mem=False,
        max_loops=2,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=False,
    ),
    "M3_dca_qkv": dict(
        description=(
            "M3 + Authentic Google Research DeepCrossAttention (arXiv:2502.06785v2) "
            "3-way Q/K/V + FFN/readout GRN-v3 over 3 causal memories & loop states."
        ),
        use_set_modality_fusion=False,
        use_f2_unitary_fhrr_pi=False,
        use_f3_diffx_loops_routing=True,
        use_google_dca_qkv_3mem=True,
        max_loops=2,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=False,
    ),
    "M4_3mem_f4_tools": dict(
        description="M0 + F4 Zero-Init Soft Top-K GPU Quant Tool Adapter (incl. Triton FISTA).",
        use_set_modality_fusion=False,
        use_f2_unitary_fhrr_pi=False,
        use_f3_diffx_loops_routing=False,
        max_loops=1,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=True,
    ),
    "M5_mars_titan_v3_unified": dict(
        description=(
            "Crown-Jewel Unified 3-Memory Causal MARS-TITAN v3 "
            "(SetFusion + F2 FHRR/Pi + F3 DiffX/Loops/Routing + F4 Tools)."
        ),
        use_set_modality_fusion=True,
        use_f2_unitary_fhrr_pi=True,
        use_f3_diffx_loops_routing=True,
        use_google_dca_qkv_3mem=False,
        max_loops=2,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=True,
    ),
    "M5_v3_dca_qkv": dict(
        description=(
            "Crown-Jewel Unified 3-Memory Causal MARS-TITAN v3 + Authentic Google "
            "3-way Q/K/V DeepCrossAttention (arXiv:2502.06785v2, Triton-fused) over 3 memories."
        ),
        use_set_modality_fusion=True,
        use_f2_unitary_fhrr_pi=True,
        use_f3_diffx_loops_routing=True,
        use_google_dca_qkv_3mem=True,
        max_loops=2,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=True,
    ),
    "M5b_no_tools": dict(
        description=(
            "M5 unified without F4 quant tool adapter (isolates F4 tool lift on unified v3)."
        ),
        use_set_modality_fusion=True,
        use_f2_unitary_fhrr_pi=True,
        use_f3_diffx_loops_routing=True,
        max_loops=2,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=False,
    ),
    "M6_v3_mup_d256": dict(
        description="M5 unified scaled to D=256 under muP width transfer.",
        hidden_dim=256,
        use_set_modality_fusion=True,
        use_f2_unitary_fhrr_pi=True,
        use_f3_diffx_loops_routing=True,
        max_loops=2,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=True,
    ),
    "M7_mars_titan_v4_crown": dict(
        description=(
            "Full Crown-Jewel MARS-TITAN v4: M5 unified + 3-Memory Super Core (A+B+C+D) "
            "+ Authentic Google 3-way Q/K/V DeepCrossAttention (arXiv:2502.06785v2, Triton-fused)."
        ),
        use_set_modality_fusion=True,
        use_f2_unitary_fhrr_pi=True,
        use_3mem_delta_erasure=True,
        use_3mem_causal_consolidation=True,
        use_3mem_peer_coldstart=True,
        w_mem_ortho=0.02,
        use_f3_diffx_loops_routing=True,
        use_google_dca_qkv_3mem=True,
        max_loops=2,
        use_f3_counterfactual_stress=False,
        use_f4_quant_tool_adapter=True,
    ),
}


@dataclass(frozen=True)
class MarsTitan3MemConfig:
    """Immutable SHA-256-fingerprinted configuration for `MarsTitanThreeMemoryV3`."""

    arm: str = "M5_mars_titan_v3_unified"
    family: str = "titans_original"
    market: Literal["US", "CN"] = "US"
    seed: int = 42
    # Dynamic modality dimensions (never hardcoded; supports US_2013, CN_2013, US_2015)
    prices_dim: int = 46
    fundamentals_dim: int = 19
    macro_dim: int = 26
    news_dim: int = 9
    charts_dim: int = 33
    physics_dim: int = 55
    context_dim: int = 8
    exposures_dim: int = 4
    rmt_dim: int = 5
    # Core trunk & granular multi-horizon head
    hidden_dim: int = 128
    n_heads: int = 4
    ffn_expansion: float = 2.0
    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    quantile_levels: tuple[float, ...] = DEFAULT_QUANTILES
    norm_kind: str = "rmsnorm"
    use_dual_level_rank_input: bool = True
    use_tabm_skip: bool = True
    tabm_skip_members: int = 8
    tabm_k: int = 8
    use_gaussian_rank_targets: bool = True
    w_stab_downside: float = 0.05
    noic_pinball_twin: bool = False
    bptt_steps: int = 1
    use_fused_blackwell_kernels: bool = True
    # 3-Memory Causal Titans parameters
    alpha_fast_range: tuple[float, float] = (0.18, 0.55)
    alpha_med_range: tuple[float, float] = (0.04, 0.14)
    alpha_slow_range: tuple[float, float] = (0.005, 0.025)
    theta_max_fast: float = 0.30
    theta_max_med: float = 0.16
    theta_max_slow: float = 0.06
    eta_hi: float = 0.90
    huber_delta: float = 1.0
    tukey_c: float = 4.685
    m_max: float = 10.0
    # Modular Cross-Family Transfer Toggles
    use_set_modality_fusion: bool = False
    set_fusion_mnar_placebo: bool = False
    use_f2_unitary_fhrr_pi: bool = False
    use_3mem_delta_erasure: bool = False
    use_3mem_causal_consolidation: bool = False
    use_3mem_peer_coldstart: bool = False
    w_mem_ortho: float = 0.0
    use_f3_diffx_loops_routing: bool = False
    use_google_dca_qkv_3mem: bool = False
    max_loops: int = 1
    n_landmarks: int = 16
    mhc_n_streams: int = 4
    mhc_sinkhorn_iters: int = 20
    mhc_identity_control: bool = False
    diff_xasset_zero_lambda_control: bool = False
    use_f3_counterfactual_stress: bool = False
    w_cf_fragility: float = 0.05
    cf_placebo_mode: bool = False
    use_f4_quant_tool_adapter: bool = False
    tool_top_k: int = 2
    tool_router_mode: Literal["soft", "uniform"] = "soft"
    w_tool_aux: float = 0.01
    fista_steps: int = 6
    # Component 3B: Toggleable continuous semigroup clock + Euclidean write ball cap (0-ULP OFF!)
    use_f1_semigroup_clock: bool = False
    f1_clock_mode: Literal["session", "calendar", "vol_bounded"] = "calendar"
    f1_write_ball_cap: float = 10.0

    def __post_init__(self) -> None:
        if self.market not in VALID_MARKETS:
            raise ValueError(
                f"FM-8 violation: market must be strictly separate in {VALID_MARKETS}; "
                f"got {self.market!r}"
            )
        if self.hidden_dim < 8:
            raise ValueError(f"hidden_dim must be >= 8; got {self.hidden_dim}")
        if not (1 <= int(self.max_loops) <= _MAX_LOOP_CAP):
            raise ValueError(
                f"max_loops must satisfy 1 <= max_loops <= {_MAX_LOOP_CAP}; got {self.max_loops}"
            )
        if self.use_google_dca_qkv_3mem and not self.use_f3_diffx_loops_routing:
            raise ValueError(
                "use_google_dca_qkv_3mem=True requires use_f3_diffx_loops_routing=True"
            )
        if not (
            self.alpha_slow_range[1] < self.alpha_med_range[0]
            and self.alpha_med_range[1] < self.alpha_fast_range[0]
        ):
            raise ValueError(
                "3-memory timescale decay bands must be strictly separated (Slow < Med < Fast)"
            )
        if self.f1_clock_mode not in ("session", "calendar", "vol_bounded"):
            raise ValueError(
                f"f1_clock_mode inválido {self.f1_clock_mode!r}; "
                "válidos: ('session', 'calendar', 'vol_bounded')"
            )
        if self.f1_write_ball_cap <= 0.0:
            raise ValueError("f1_write_ball_cap must be > 0.0")

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class _SharedDynQKV3Mem(nn.Module):
    """Weight-tied dynamic Q/K/V vectors for 3-memory Google DCA (`*.depth_router*` -> 0-WD)."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        # Zero-init guarantees exact identity-at-init (`ReLU(1 + 0) = 1`) with live step-0 grads!
        self.q_dyn_weight = nn.Parameter(torch.zeros((hidden_dim,), dtype=torch.float32))
        self.k_dyn_weight = nn.Parameter(torch.zeros((hidden_dim,), dtype=torch.float32))
        self.v_dyn_weight = nn.Parameter(torch.zeros((hidden_dim,), dtype=torch.float32))


class _CompactModalityEncoder(nn.Module):
    """Single-projection `RMSNorm -> Linear -> SiLU` encoder (muP-clean input classification)."""

    def __init__(self, in_dim: int, hidden_dim: int, *, norm_kind: str = "rmsnorm") -> None:
        super().__init__()
        self.norm = _make_norm(norm_kind, in_dim)
        self.proj = nn.Linear(in_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.proj(self.norm(x)))


class _TabMSkipBranch(nn.Module):
    """Lightweight BatchEnsemble (`K` members) technical skip branch over `[prices, physics]`."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        *,
        n_members: int = 8,
        norm_kind: str = "rmsnorm",
    ) -> None:
        super().__init__()
        self.n_members = max(1, int(n_members))
        mid = max(8, hidden_dim // 2)
        self.in_norm = _make_norm(norm_kind, in_dim)
        self.r_in = nn.Parameter(
            torch.ones(self.n_members, in_dim) + 0.05 * torch.randn(self.n_members, in_dim)
        )
        self.s_mid = nn.Parameter(
            torch.ones(self.n_members, mid) + 0.05 * torch.randn(self.n_members, mid)
        )
        self.fc1 = nn.Linear(in_dim, mid)
        self.fc2 = nn.Linear(mid, hidden_dim)
        self.skip_scale = nn.Parameter(torch.full((), 0.15, dtype=torch.float32))

    def forward(self, tech_x: torch.Tensor) -> torch.Tensor:
        # Factored BatchEnsemble GEMM: avoids [N, K, F] (~1.5-2.7 GiB at V14) + K x fewer fc2 FLOPs.
        xn = self.in_norm(tech_x)
        lead_shape = xn.shape[:-1]
        in_dim = xn.shape[-1]
        k_m = self.n_members
        w1 = self.fc1.weight.to(dtype=xn.dtype)  # [M, F]
        r_in = self.r_in.to(dtype=xn.dtype)  # [K, F]
        mid = w1.shape[0]
        w_eff = (w1.unsqueeze(0) * r_in.unsqueeze(1)).reshape(k_m * mid, in_dim)
        b1 = self.fc1.bias
        b_eff = b1.to(dtype=xn.dtype).repeat(k_m) if b1 is not None else None
        xn_2d = xn.reshape(-1, in_dim)
        pre = F.linear(xn_2d, w_eff, b_eff).view(-1, k_m, mid)
        h_mean = (F.silu(pre) * self.s_mid.to(dtype=xn.dtype).unsqueeze(0)).mean(dim=1)
        out = self.fc2(h_mean).view(*lead_shape, self.fc2.out_features)
        return self.skip_scale.to(dtype=xn.dtype) * out


class MarsTitanThreeMemoryV3(nn.Module):
    """TFM Crown-Jewel Original 3-Memory Causal MARS-TITAN v3 (`M0..M6`).

    Drop-in compatible with `full_history_train.py`, `wave3_lab_core.py`, `ZeroCopySessionStore`,
    `MMARRSMultiTaskLoss`, `DeepLearningGeometryProbe`, `ScheduleFreeAdamW`,
    `PeriodicASAMController`, and `apply_mup_init_and_param_groups`.
    """

    def __init__(self, config: MarsTitan3MemConfig) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_dim
        nk = config.norm_kind
        rank_mult = 2 if config.use_dual_level_rank_input else 1

        # Resolve valid head count divisible by 2 * n_heads when DiffX is enabled
        n_heads = int(config.n_heads)
        while n_heads > 1 and (d % (2 * n_heads) != 0):
            n_heads //= 2
        self.n_heads = n_heads

        # 1) Modality Encoders (`enc_` prefix -> muP `input_or_embed_decay` 1.0x LR!)
        self.enc_prices = _CompactModalityEncoder(config.prices_dim * rank_mult, d, norm_kind=nk)
        self.enc_physics = _CompactModalityEncoder(config.physics_dim * rank_mult, d, norm_kind=nk)
        self.enc_news = _CompactModalityEncoder(config.news_dim, d, norm_kind=nk)
        self.enc_charts = _CompactModalityEncoder(config.charts_dim, d, norm_kind=nk)

        if config.use_set_modality_fusion:
            f_slots = 26 if config.fundamentals_dim == 78 else config.fundamentals_dim
            m_slots = 140 if config.macro_dim == 420 else config.macro_dim
            self.enc_fundamentals: nn.Module = ObservedSlotEncoder(n_slots=f_slots, hidden_dim=d)
            self.enc_macro: nn.Module = ObservedSlotEncoder(n_slots=m_slots, hidden_dim=d)
            self._fund_is_packed_v31 = config.fundamentals_dim == 78
            self._macro_is_packed_v31 = config.macro_dim == 420
        else:
            self.enc_fundamentals = _CompactModalityEncoder(
                config.fundamentals_dim * rank_mult, d, norm_kind=nk
            )
            self.enc_macro = _CompactModalityEncoder(config.macro_dim, d, norm_kind=nk)
            self._fund_is_packed_v31 = False
            self._macro_is_packed_v31 = False

        self.enc_tabm_skip: _TabMSkipBranch | None = (
            _TabMSkipBranch(
                (config.prices_dim + config.physics_dim) * rank_mult,
                d,
                n_members=config.tabm_skip_members,
                norm_kind=nk,
            )
            if config.use_tabm_skip
            else None
        )

        # Learned target encoder for causal matured memory write (`P0-2`, 1.0x LR in muP)
        self.target_encoder = nn.Linear(1, d)
        nn.init.normal_(self.target_encoder.weight, std=1.0 / math.sqrt(float(d)))
        nn.init.zeros_(self.target_encoder.bias)

        # 2) Modality Fusion: Wave-3B MissingnessAwareSetModalityFusion or clean masked mean
        self.fusion_norm = _make_norm(nk, d)
        self.fusion_proj = nn.Linear(2 * d, d)
        n_heads_mm = 4 if d % 4 == 0 else (2 if d % 2 == 0 else 1)
        self.set_modality_fusion: MissingnessAwareSetModalityFusion | None = (
            MissingnessAwareSetModalityFusion(
                hidden_dim=d,
                n_aux_modalities=4,
                n_heads=n_heads_mm,
                mnar_placebo_shuffle=config.set_fusion_mnar_placebo,
            )
            if config.use_set_modality_fusion
            else None
        )

        # 3) True 3-Timescale Causal Surprise-Gated Dual-Axis Titans Memory Core
        self.memory_bank = CausalThreeMemoryBank(
            d,
            n_heads=self.n_heads,
            context_dim=config.context_dim,
            alpha_fast_range=config.alpha_fast_range,
            alpha_med_range=config.alpha_med_range,
            alpha_slow_range=config.alpha_slow_range,
            theta_max_fast=config.theta_max_fast,
            theta_max_med=config.theta_max_med,
            theta_max_slow=config.theta_max_slow,
            eta_hi=config.eta_hi,
            huber_delta=config.huber_delta,
            tukey_c=config.tukey_c,
            m_max=config.m_max,
            norm_kind=nk,
            use_f2_unitary_fhrr_pi=config.use_f2_unitary_fhrr_pi,
            use_fused_blackwell_kernels=config.use_fused_blackwell_kernels,
            use_3mem_delta_erasure=config.use_3mem_delta_erasure,
            use_3mem_causal_consolidation=config.use_3mem_causal_consolidation,
            use_3mem_peer_coldstart=config.use_3mem_peer_coldstart,
            use_f1_semigroup_clock=config.use_f1_semigroup_clock,
            f1_write_ball_cap=config.f1_write_ball_cap,
        )
        # Alias for `full_history_train.py:has_bptt_state` auto-detection
        self.neuromod_memory = self.memory_bank

        # 4) Trunk: Base SwiGLU block (M0/M1/M2/M4) OR F3 DiffX + Tied mHC Loops + GRN-v3 Routing
        self.trunk_norm = _make_norm(nk, d)
        self.trunk_ffn = SwiGLUFFN(d, expansion=config.ffn_expansion, multiple_of=8, bias=False)

        self.eff_loops = int(config.max_loops) if config.use_f3_diffx_loops_routing else 1
        if config.use_f3_diffx_loops_routing:
            self.diff_xasset_attn: DiffInducedFactorCrossAttention | None = (
                DiffInducedFactorCrossAttention(
                    d,
                    n_landmarks=config.n_landmarks,
                    n_heads=self.n_heads,
                    context_dim=config.context_dim,
                    init_gate=0.25,
                    zero_lambda_control=config.diff_xasset_zero_lambda_control,
                )
            )
            self.mhc_loop: ManifoldHyperConnectionLoop | None = ManifoldHyperConnectionLoop(
                d,
                n_streams=config.mhc_n_streams,
                sinkhorn_iters=config.mhc_sinkhorn_iters,
                alpha_post=0.85,
                expand_phase_scale=0.12,
                identity_res_control=config.mhc_identity_control,
            )
            self.step_embed: nn.Embedding | None = nn.Embedding(self.eff_loops, 16)
            self.step_film: nn.Linear | None = nn.Linear(16, 2 * d)
            nn.init.normal_(self.step_film.weight, std=0.15)
            nn.init.zeros_(self.step_film.bias)

            # Per-step GRN-v3 / DCA-style routers over [h_raw, mem_fast/med/slow, loop_0..k-1]
            self.step_mem_routers: nn.ModuleList | None = nn.ModuleList(
                [
                    DynamicDepthMemoryRouter(
                        d,
                        context_dim=config.context_dim,
                        max_sources=4 + self.eff_loops,
                        primary_idx=0 if k == 0 else min(k, 3),
                        primary_bias=1.8 if k == 0 else 0.8,
                    )
                    for k in range(self.eff_loops)
                ]
            )
            self.loop_block_norm: nn.Module | None = _make_norm(nk, d)
            self.loop_ffn_scale: nn.Parameter | None = nn.Parameter(
                torch.full((), 0.75, dtype=torch.float32)
            )
            if config.use_google_dca_qkv_3mem:
                use_tri_dca = bool(config.use_fused_blackwell_kernels)
                self.depth_router_shared_qkv: _SharedDynQKV3Mem | None = _SharedDynQKV3Mem(d)
                ext_qkv = (
                    self.depth_router_shared_qkv.q_dyn_weight,
                    self.depth_router_shared_qkv.k_dyn_weight,
                    self.depth_router_shared_qkv.v_dyn_weight,
                )
                # 3-way authentic Google GRN-v3 Q/K/V routers over [h_raw, mem_fast/med/slow,
                # loop_0..k-1, u_in] (state-anchored `subtract_one=True`, Triton-fused, <0.13%!)
                self.dca_qkv_routers: nn.ModuleList | None = nn.ModuleList(
                    [
                        DeepCrossAttentionQKVRouter(
                            d,
                            max_depth=5 + k,
                            mode="grn_v3_dynamic",
                            dim_dependent_bias=False,
                            stack_repr="states",
                            max_weight=4.0,
                            use_triton=use_tri_dca,
                            external_dyn_weights=ext_qkv,
                        )
                        for k in range(self.eff_loops)
                    ]
                )
                self.dca_ffn_grn: DepthRoutingMixer | None = DepthRoutingMixer(
                    d,
                    max_depth=4 + self.eff_loops,
                    mode="grn_v3_dynamic",
                    dim_dependent_bias=False,
                    stack_repr="states",
                    max_weight=4.0,
                    use_triton=use_tri_dca,
                )
                self.dca_readout_grn: DepthRoutingMixer | None = DepthRoutingMixer(
                    d,
                    max_depth=4 + self.eff_loops,
                    mode="grn_v3_dynamic",
                    dim_dependent_bias=False,
                    stack_repr="states",
                    max_weight=4.0,
                    use_triton=use_tri_dca,
                )
            else:
                self.depth_router_shared_qkv = None
                self.dca_qkv_routers = None
                self.dca_ffn_grn = None
                self.dca_readout_grn = None
        else:
            self.diff_xasset_attn = None
            self.mhc_loop = None
            self.step_embed = None
            self.step_film = None
            self.step_mem_routers = None
            self.loop_block_norm = None
            self.loop_ffn_scale = None
            self.depth_router_shared_qkv = None
            self.dca_qkv_routers = None
            self.dca_ffn_grn = None
            self.dca_readout_grn = None

        self.cf_sim: CounterfactualStressSimulator | None = (
            CounterfactualStressSimulator(pos_cap=0.05, placebo_mode=config.cf_placebo_mode)
            if (config.use_f3_diffx_loops_routing and config.use_f3_counterfactual_stress)
            else None
        )

        # 5) Family 4 Transfer: Compact Zero-Init Residual Soft Top-K GPU Quant Tool Adapter
        self.quant_tool_adapter: CompactQuantToolAdapter | None = (
            CompactQuantToolAdapter(
                d,
                context_dim=config.context_dim,
                top_k=config.tool_top_k,
                router_mode=config.tool_router_mode,
                fista_steps=config.fista_steps,
            )
            if config.use_f4_quant_tool_adapter
            else None
        )
        # Lightweight draft probe used only when F4 tools run with eff_loops == 1 (avoids 2nd head)
        self.tool_draft_head: nn.Linear | None = (
            nn.Linear(d, 12) if (config.use_f4_quant_tool_adapter and self.eff_loops == 1) else None
        )
        if self.tool_draft_head is not None:
            nn.init.normal_(self.tool_draft_head.weight, std=0.02)
            nn.init.zeros_(self.tool_draft_head.bias)

        # 6) Structural Financial Verifier + Shared Multi-Horizon Granular Head (TabM K=8)
        self.verifier = FinancialEnergyVerifier(horizons=config.horizons)
        self.head = MultiHorizonGranularHead(
            hidden_dim=d,
            horizons=config.horizons,
            quantile_levels=config.quantile_levels,
            exposures_dim=config.exposures_dim,
            tabm_k=config.tabm_k,
            norm_kind=nk,
        )

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset any internal running buffers cleanly between splits/episodes (0 syncs)."""
        if self.quant_tool_adapter is not None:
            self.quant_tool_adapter.tool_balance_bias.zero_()

    @torch.no_grad()
    def update_spectral_buffers(self) -> None:
        """No-op hook preserving full trainer parity with `full_history_train.py`."""
        return None

    @staticmethod
    def detach_state(state: dict[str, object] | None) -> dict[str, object] | None:
        """Recursively detach all persistent state tensors at BPTT boundaries."""
        if state is None:
            return None
        out: dict[str, object] = {}
        for k, v in state.items():
            if isinstance(v, dict):
                out[k] = MarsTitanThreeMemoryV3.detach_state(v)
            elif isinstance(v, torch.Tensor):
                out[k] = v.detach()
            elif isinstance(v, list):
                out[k] = [t.detach() if isinstance(t, torch.Tensor) else t for t in v]
            else:
                out[k] = v
        return out

    def set_physics_rank_cols(
        self, cols: torch.Tensor | list[int] | tuple[int, ...] | None
    ) -> None:
        """Register static non-broadcast `physics_v4` column indices to skip constant-col sorts."""
        if cols is None:
            self.register_buffer("_physics_rank_cols", None, persistent=False)
            return
        dev = next(self.parameters()).device
        t = (
            cols.to(device=dev, dtype=torch.long).reshape(-1)
            if isinstance(cols, torch.Tensor)
            else torch.tensor([int(i) for i in cols], device=dev, dtype=torch.long)
        )
        self.register_buffer("_physics_rank_cols", t, persistent=False)

    def _preprocess_cross_section(
        self,
        x: torch.Tensor,
        *,
        apply_gaussian_rank: bool,
        present_row_mask: torch.Tensor | None = None,
        active_cols: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
        single_part_legacy_parity: bool = True,
    ) -> torch.Tensor:
        """Zero-sync NaN-isolated preprocessing: dual `[clipped_z, gaussian_rank]` or z-score."""
        is_fin = torch.isfinite(x)
        if present_row_mask is not None:
            row_m = present_row_mask.to(device=x.device, dtype=torch.bool).unsqueeze(-1)
            valid = is_fin & row_m
        else:
            valid = is_fin
        clean = torch.where(valid, x, torch.zeros_like(x))
        if apply_gaussian_rank and self.config.use_dual_level_rank_input:
            clipped_z = torch.where(valid, clean.clamp(-8.0, 8.0), torch.zeros_like(clean))
            if clean.shape[0] >= 2:
                if fm8_partition_ids is not None:
                    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                        fm8_partitioned_gaussian_rank_features,
                    )

                    g_rank = fm8_partitioned_gaussian_rank_features(
                        clean,
                        fm8_partition_ids=fm8_partition_ids,
                        mask=valid,
                        clip_val=8.0,
                        active_cols=active_cols,
                    ).to(dtype=x.dtype)
                else:
                    g_rank = gaussian_rank_features(
                        clean, mask=valid, clip_val=8.0, active_cols=active_cols
                    ).to(dtype=x.dtype)
            else:
                g_rank = torch.zeros_like(clean)
            return torch.cat([clipped_z, g_rank], dim=-1)
        if apply_gaussian_rank and clean.shape[0] >= 3:
            if fm8_partition_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_gaussian_rank_features,
                )

                return fm8_partitioned_gaussian_rank_features(
                    clean,
                    fm8_partition_ids=fm8_partition_ids,
                    mask=valid,
                    clip_val=8.0,
                    active_cols=active_cols,
                ).to(dtype=x.dtype)
            return gaussian_rank_features(
                clean, mask=valid, clip_val=8.0, active_cols=active_cols
            ).to(dtype=x.dtype)
        if clean.shape[0] >= 2:
            if fm8_partition_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_zscore_clip,
                )

                from .granular_heads import _prepare_fm8_buckets

                _, _vp_cs3, _ps_cs3 = _prepare_fm8_buckets(
                    fm8_partition_ids, int(clean.shape[0]), clean.device
                )
                valid_fm8 = valid & _vp_cs3.unsqueeze(-1)
                _z_part = fm8_partitioned_zscore_clip(
                    clean, fm8_partition_ids=fm8_partition_ids, mask=valid_fm8, clip_val=8.0
                ).to(dtype=x.dtype)
                if single_part_legacy_parity:
                    _p_single = _vp_cs3.all() & (_ps_cs3 == _ps_cs3[:1]).all()
                    _z_single = fused_cross_sectional_zscore_clip(
                        torch.where(_p_single, clean, torch.zeros_like(clean)),
                        clip_val=8.0,
                        use_triton=bool(self.config.use_fused_blackwell_kernels and x.is_cuda),
                    )
                    return torch.where(_p_single, _z_single, _z_part)
                return _z_part
            return fused_cross_sectional_zscore_clip(
                clean,
                clip_val=8.0,
                use_triton=bool(self.config.use_fused_blackwell_kernels and x.is_cuda),
            )
        return clean.clamp(-8.0, 8.0)

    def _encode_modalities(
        self,
        batch: dict[str, torch.Tensor],
        *,
        fm8_partition_ids: torch.Tensor | None = None,
        single_part_legacy_parity: bool | None = None,
        **_extra_kw: object,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Encode 5 modalities with strict NaN/Inf isolation before any linear/norm op."""
        _ = _extra_kw
        prices_raw = batch["prices"]
        n_assets = prices_raw.shape[0]
        device, dtype = prices_raw.device, prices_raw.dtype
        c = self.config

        raw_mode = batch.get("modality_mask_mode", "auto")
        mm_mode = str(raw_mode) if isinstance(raw_mode, str) else "auto"
        raw_mask = batch.get("modality_mask")
        if raw_mask is None:
            mask_bool = torch.ones((n_assets, 5), device=device, dtype=torch.bool)
            mask = torch.ones((n_assets, 5), device=device, dtype=dtype)
        elif raw_mask.is_floating_point() and mm_mode == "auto":
            rm = raw_mask.to(device=device, dtype=dtype)
            if rm.ndim == 2 and int(rm.shape[1]) == 6:
                rm = rm[:, :5]
            mask = torch.where(torch.isfinite(rm), rm.clamp(0.0, 1.0), torch.zeros_like(rm))
            mask_bool = mask > 0.5
        else:
            mask_bool_full = _resolve_modality_mask_bool_zero_sync(
                raw_mask, device=device, calc_dt=dtype, mode=mm_mode
            )
            mask_bool = (
                mask_bool_full[:, :5]
                if (mask_bool_full.ndim == 2 and int(mask_bool_full.shape[1]) == 6)
                else mask_bool_full
            )
            mask = mask_bool.to(dtype=dtype)
        if fm8_partition_ids is not None and n_assets > 0:
            from .granular_heads import _prepare_fm8_buckets

            _, _vp_mm3, _ = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
            mask_bool = mask_bool & _vp_mm3.unsqueeze(-1)
            mask = torch.where(_vp_mm3.unsqueeze(-1), mask, torch.zeros_like(mask))

        raw_age = batch.get("modality_age")
        age_clean: torch.Tensor | None = None
        if isinstance(raw_age, torch.Tensor) and raw_age.shape[0] == n_assets:
            ag = raw_age.to(device=device, dtype=dtype)
            age_clean = torch.where(
                mask_bool & torch.isfinite(ag), ag.clamp(0.0, 600.0), torch.zeros_like(ag)
            )

        def _get_clean(key: str, dim: int, mod_idx: int) -> torch.Tensor:
            val = batch.get(key)
            if val is None:
                return torch.zeros((n_assets, dim), device=device, dtype=dtype)
            t = val.to(device=device, dtype=dtype)
            ok = torch.isfinite(t) & mask_bool[:, mod_idx : mod_idx + 1]
            return torch.where(ok, t, torch.zeros_like(t))

        prices_clean = _get_clean("prices", c.prices_dim, 0)
        explicit_batch_fm8 = isinstance(batch.get("fm8_partition_ids"), torch.Tensor) or isinstance(
            batch.get("fm8_partition_id"), torch.Tensor
        )
        eff_legacy = (
            (not explicit_batch_fm8)
            if single_part_legacy_parity is None
            else bool(single_part_legacy_parity)
        )
        pp_kw: dict[str, object] = (
            {
                "fm8_partition_ids": fm8_partition_ids,
                "single_part_legacy_parity": eff_legacy,
            }
            if fm8_partition_ids is not None
            else {}
        )
        prices_in = self._preprocess_cross_section(
            prices_clean, apply_gaussian_rank=True, present_row_mask=mask_bool[:, 0], **pp_kw
        )
        m0 = self.enc_prices(prices_in)

        # Fundamentals (ObservedSlotEncoder when SetModalityFusion is enabled!)
        if isinstance(self.enc_fundamentals, ObservedSlotEncoder):
            f_raw = batch.get("fundamentals")
            if f_raw is None:
                f_zero = torch.zeros((n_assets, c.fundamentals_dim), device=device, dtype=dtype)
                m1 = self.enc_fundamentals(f_zero)
            else:
                f_t = f_raw.to(device=device, dtype=dtype)
                if self._fund_is_packed_v31:
                    f_safe = torch.where(
                        mask_bool[:, 1:2] & torch.isfinite(f_t), f_t, torch.zeros_like(f_t)
                    )
                    m1 = self.enc_fundamentals(f_safe)
                else:
                    f_obs = mask_bool[:, 1:2].expand(-1, c.fundamentals_dim) & torch.isfinite(f_t)
                    raw_f_om = batch.get("fundamentals_obs_mask")
                    if isinstance(raw_f_om, torch.Tensor) and raw_f_om.shape == f_t.shape:
                        f_obs = f_obs & _resolve_modality_mask_bool_zero_sync(
                            raw_f_om, device=device, calc_dt=dtype, mode=mm_mode
                        )
                    f_safe = torch.where(f_obs, f_t.clamp(-8.0, 8.0), torch.zeros_like(f_t))
                    f_la = (
                        torch.log1p(age_clean[:, 1:2]).expand(-1, c.fundamentals_dim)
                        if age_clean is not None
                        else None
                    )
                    m1 = self.enc_fundamentals(
                        f_safe, obs_mask=f_obs.to(dtype=dtype), log_ages=f_la
                    )
        else:
            f_clean = _get_clean("fundamentals", c.fundamentals_dim, 1)
            f_in = self._preprocess_cross_section(
                f_clean, apply_gaussian_rank=True, present_row_mask=mask_bool[:, 1], **pp_kw
            )
            m1 = self.enc_fundamentals(f_in)

        # Macro (ObservedSlotEncoder when SetModalityFusion is enabled; NEVER cross-section rank!)
        if isinstance(self.enc_macro, ObservedSlotEncoder):
            m_raw = batch.get("macro")
            if m_raw is None:
                m_zero = torch.zeros((n_assets, c.macro_dim), device=device, dtype=dtype)
                m2 = self.enc_macro(m_zero)
            else:
                m_t = m_raw.to(device=device, dtype=dtype)
                if self._macro_is_packed_v31:
                    m_safe = torch.where(
                        mask_bool[:, 2:3] & torch.isfinite(m_t), m_t, torch.zeros_like(m_t)
                    )
                    m2 = self.enc_macro(m_safe)
                else:
                    m_obs = mask_bool[:, 2:3].expand(-1, c.macro_dim) & torch.isfinite(m_t)
                    raw_m_om = batch.get("macro_obs_mask")
                    if isinstance(raw_m_om, torch.Tensor) and raw_m_om.shape == m_t.shape:
                        m_obs = m_obs & _resolve_modality_mask_bool_zero_sync(
                            raw_m_om, device=device, calc_dt=dtype, mode=mm_mode
                        )
                    m_safe = torch.where(m_obs, m_t.clamp(-8.0, 8.0), torch.zeros_like(m_t))
                    m_la = (
                        torch.log1p(age_clean[:, 2:3]).expand(-1, c.macro_dim)
                        if age_clean is not None
                        else None
                    )
                    m2 = self.enc_macro(m_safe, obs_mask=m_obs.to(dtype=dtype), log_ages=m_la)
        else:
            m2_in = _get_clean("macro", c.macro_dim, 2).clamp(-8.0, 8.0)
            m2 = torch.where(mask_bool[:, 2:3], self.enc_macro(m2_in), torch.zeros_like(m0))

        m3_in = _get_clean("news", c.news_dim, 3).clamp(-8.0, 8.0)
        m3 = torch.where(mask_bool[:, 3:4], self.enc_news(m3_in), torch.zeros_like(m0))
        m4_in = _get_clean("charts", c.charts_dim, 4).clamp(-8.0, 8.0)
        m4 = torch.where(mask_bool[:, 4:5], self.enc_charts(m4_in), torch.zeros_like(m0))

        tokens = torch.stack([m0, m1, m2, m3, m4], dim=1)  # [N, 5, D]
        tokens = torch.where(mask_bool.unsqueeze(-1), tokens, torch.zeros_like(tokens))
        return tokens, mask, prices_in, age_clean

    def _empty_forward_output(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        state: dict[str, object],
    ) -> dict[str, object]:
        """Exact shape-safe zero-asset (`N=0`) return dict (0 NaNs, 0 syncs)."""
        n_h = len(self.config.horizons)
        n_q = len(self.config.quantile_levels)
        d = self.config.hidden_dim
        z_nh = torch.empty((0, n_h), device=device, dtype=dtype)
        z_nhq = torch.empty((0, n_h, n_q), device=device, dtype=dtype)
        z_nh3 = torch.empty((0, n_h, 3), device=device, dtype=dtype)
        z_nd = torch.empty((0, d), device=device, dtype=dtype)
        z_s = torch.zeros((), device=device, dtype=dtype)
        empty_pred = dict(
            pred_return=z_nh,
            alpha=z_nh,
            alpha_members=torch.empty((0, self.config.tabm_k, n_h), device=device, dtype=dtype),
            factor_return=z_nh,
            quantiles=z_nhq,
            tb_logits=z_nh3,
            tb_probs=z_nh3,
            turn_logits=z_nh,
            turning_prob=z_nh,
            log_vol=z_nh,
            vol_pred=z_nh,
            epistemic_error=z_nh,
            hidden=z_nd,
        )
        energy = dict(
            total=z_s,
            per_asset=torch.empty((0,), device=device, dtype=dtype),
            e_horizon=z_s,
            e_cdf_vol=z_s,
            e_cross_section=z_s,
            e_ood=z_s,
        )
        return dict(
            pred_return=z_nh,
            alpha=z_nh,
            alpha_members=empty_pred["alpha_members"],
            factor_return=z_nh,
            quantiles=z_nhq,
            tb_logits=z_nh3,
            tb_probs=z_nh3,
            turning_prob=z_nh,
            log_vol=z_nh,
            vol_pred=z_nh,
            epistemic_error=z_nh,
            final_hidden=z_nd,
            loop_outputs=[empty_pred],
            energy=energy,
            diagnostics=dict(empty_session=z_s),
            agent_weights=None,
            state=state,
        )

    def _encode_pre_memory(
        self,
        batch: dict[str, torch.Tensor],
        *,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        """Shared pre-memory encoder used by BOTH `forward_session` and lagged `step_matured`."""
        prices_raw = batch["prices"]
        n_assets = int(prices_raw.shape[0])
        device, dtype = prices_raw.device, prices_raw.dtype
        c = self.config

        explicit_batch_fm8 = isinstance(batch.get("fm8_partition_ids"), torch.Tensor) or isinstance(
            batch.get("fm8_partition_id"), torch.Tensor
        )
        single_part_legacy_parity = not explicit_batch_fm8
        _vp_pre: torch.Tensor | None = None
        _ps_pre: torch.Tensor | None = None
        if fm8_partition_ids is not None and n_assets > 0:
            from .granular_heads import _FM8_NUM_BUCKETS, _prepare_fm8_buckets

            _, _vp_pre, _ps_pre = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)

        if fm8_partition_ids is not None:
            mod_tokens, mod_mask, prices_in, mod_age = self._encode_modalities(
                batch,
                fm8_partition_ids=fm8_partition_ids,
                single_part_legacy_parity=single_part_legacy_parity,
            )
        else:
            mod_tokens, mod_mask, prices_in, mod_age = self._encode_modalities(batch)

        raw_mm_pre = batch.get("modality_mask")
        raw_mode_pre = batch.get("modality_mask_mode", "auto")
        mm_mode_pre = str(raw_mode_pre) if isinstance(raw_mode_pre, str) else "auto"
        phys_row_mask: torch.Tensor | None = _vp_pre
        if (
            isinstance(raw_mm_pre, torch.Tensor)
            and raw_mm_pre.ndim == 2
            and int(raw_mm_pre.shape[0]) == n_assets
            and int(raw_mm_pre.shape[1]) == 6
        ):
            p_m6 = _resolve_modality_mask_bool_zero_sync(
                raw_mm_pre[:, 5], device=device, calc_dt=dtype, mode=mm_mode_pre
            ).reshape(n_assets)
            phys_row_mask = p_m6 if phys_row_mask is None else (phys_row_mask & p_m6)

        phys_raw = batch.get("physics_v4") if "physics_v4" in batch else batch.get("physics")
        if phys_raw is None:
            phys_zeros = torch.zeros((n_assets, c.physics_dim), device=device, dtype=dtype)
            phys_in = (
                torch.cat([phys_zeros, phys_zeros], dim=-1)
                if c.use_dual_level_rank_input
                else phys_zeros
            )
        else:
            p_cols = batch.get("physics_rank_cols")
            if not isinstance(p_cols, torch.Tensor):
                p_cols = getattr(self, "_physics_rank_cols", None)
            phys_t = phys_raw.to(device=device, dtype=dtype)
            if phys_row_mask is not None:
                phys_t = torch.where(phys_row_mask.unsqueeze(-1), phys_t, torch.zeros_like(phys_t))
            phys_kw: dict[str, object] = (
                {
                    "fm8_partition_ids": fm8_partition_ids,
                    "single_part_legacy_parity": single_part_legacy_parity,
                }
                if fm8_partition_ids is not None
                else {}
            )
            phys_in = self._preprocess_cross_section(
                phys_t,
                apply_gaussian_rank=True,
                present_row_mask=phys_row_mask,
                active_cols=p_cols,
                **phys_kw,
            )
        phys_emb = self.enc_physics(phys_in)
        if phys_row_mask is not None:
            phys_emb = torch.where(
                phys_row_mask.unsqueeze(-1), phys_emb, torch.zeros_like(phys_emb)
            )

        ctx_raw = (
            batch.get("high_snr_context") if "high_snr_context" in batch else batch.get("context")
        )
        if ctx_raw is None:
            ctx = torch.zeros((n_assets, c.context_dim), device=device, dtype=dtype)
        else:
            ct = ctx_raw.to(device=device, dtype=dtype)
            ctx = torch.where(torch.isfinite(ct), ct.clamp(-8.0, 8.0), torch.zeros_like(ct))
        if _vp_pre is not None:
            ctx = torch.where(_vp_pre.unsqueeze(-1), ctx, torch.zeros_like(ctx))

        regime_raw = batch.get("regime_vec")
        if isinstance(regime_raw, torch.Tensor):
            rv_t = regime_raw.to(device=device, dtype=dtype)
            if rv_t.ndim == 2 and int(rv_t.shape[0]) == n_assets:
                regime_vec = torch.where(
                    torch.isfinite(rv_t), rv_t.clamp(-8.0, 8.0), torch.zeros_like(rv_t)
                )
                if _vp_pre is not None:
                    regime_vec = torch.where(
                        _vp_pre.unsqueeze(-1), regime_vec, torch.zeros_like(regime_vec)
                    )
            else:
                rv = rv_t.reshape(-1)
                regime_vec = torch.where(
                    torch.isfinite(rv), rv.clamp(-8.0, 8.0), torch.zeros_like(rv)
                )
        elif _vp_pre is not None and _ps_pre is not None:
            if single_part_legacy_parity:
                _cnt_reg = _vp_pre.to(dtype=torch.float64).sum().clamp_min(1.0)
                _reg_masked = (ctx.to(dtype=torch.float64).sum(dim=0) / _cnt_reg).to(dtype=dtype)
                regime_vec = torch.where(_vp_pre.all(), ctx.mean(dim=0), _reg_masked)
            else:
                c_dim = int(ctx.shape[-1])
                cnt_b = torch.zeros((_FM8_NUM_BUCKETS, 1), device=device, dtype=torch.float64)
                cnt_b.scatter_add_(
                    0, _ps_pre.unsqueeze(-1), _vp_pre.unsqueeze(-1).to(torch.float64)
                )
                ctx64 = torch.where(
                    _vp_pre.unsqueeze(-1),
                    ctx.to(dtype=torch.float64),
                    torch.zeros((n_assets, c_dim), device=device, dtype=torch.float64),
                )
                rsum_b = torch.zeros((_FM8_NUM_BUCKETS, c_dim), device=device, dtype=torch.float64)
                rsum_b.scatter_add_(0, _ps_pre.unsqueeze(-1).expand(n_assets, c_dim), ctx64)
                reg_2d = (rsum_b / cnt_b.clamp_min(1.0))[_ps_pre].to(dtype=dtype)
                regime_vec = torch.where(_vp_pre.unsqueeze(-1), reg_2d, torch.zeros_like(reg_2d))
        else:
            regime_vec = ctx.mean(dim=0)

        set_fusion_diag: dict[str, torch.Tensor] = {}
        if self.set_modality_fusion is not None:
            core_anchor = self.fusion_norm(
                self.fusion_proj(torch.cat([mod_tokens[:, 0], phys_emb], dim=-1))
            )
            aux_age = (
                mod_age[:, 1:5]
                if mod_age is not None and mod_age.ndim == 2 and mod_age.shape[1] >= 5
                else None
            )
            h_raw, set_fusion_diag = self.set_modality_fusion(
                mod_tokens[:, 1:5], mod_mask[:, 1:5], core_anchor, modality_age=aux_age
            )
        else:
            denom = mod_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            mod_pooled = (mod_tokens * mod_mask.unsqueeze(-1)).sum(dim=1) / denom
            h_raw = self.fusion_norm(self.fusion_proj(torch.cat([mod_pooled, phys_emb], dim=-1)))

        if self.enc_tabm_skip is not None:
            h_raw = h_raw + self.enc_tabm_skip(torch.cat([prices_in, phys_in], dim=-1))
        if _vp_pre is not None:
            h_raw = torch.where(_vp_pre.unsqueeze(-1), h_raw, torch.zeros_like(h_raw))
        if n_assets >= 2:
            if fm8_partition_ids is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    fm8_partitioned_zscore_clip,
                )

                from .granular_heads import _prepare_fm8_buckets

                _, _vp_h3, _ps_h3 = _prepare_fm8_buckets(fm8_partition_ids, n_assets, h_raw.device)
                h_raw = torch.where(_vp_h3.unsqueeze(-1), h_raw, torch.zeros_like(h_raw))
                _z_part = fm8_partitioned_zscore_clip(
                    h_raw,
                    fm8_partition_ids=fm8_partition_ids,
                    mask=_vp_h3.unsqueeze(-1),
                    clip_val=8.0,
                )
                if single_part_legacy_parity:
                    _p_single = _vp_h3.all() & (_ps_h3 == _ps_h3[:1]).all()
                    _z_single = fused_cross_sectional_zscore_clip(
                        torch.where(_p_single, h_raw, torch.zeros_like(h_raw)),
                        clip_val=8.0,
                        use_triton=bool(c.use_fused_blackwell_kernels and h_raw.is_cuda),
                    )
                    h_raw = h_raw + 0.05 * torch.where(_p_single, _z_single, _z_part)
                else:
                    h_raw = h_raw + 0.05 * _z_part
                h_raw = torch.where(_vp_h3.unsqueeze(-1), h_raw, torch.zeros_like(h_raw))
            else:
                h_raw = h_raw + 0.05 * fused_cross_sectional_zscore_clip(
                    h_raw,
                    clip_val=8.0,
                    use_triton=bool(c.use_fused_blackwell_kernels and h_raw.is_cuda),
                )
        return h_raw, mod_mask, ctx, regime_vec, set_fusion_diag

    def forward_session(
        self,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        *,
        enable_early_exit: bool | None = None,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        v15_factor_bridge: Any | None = None,
        v15_factors: torch.Tensor | None = None,
        v15_factor_mask: torch.Tensor | None = None,
    ) -> dict[str, object]:
        """Strictly causal single-session forward pass (reads ONLY memory states `<= t-1`)."""
        _ = enable_early_exit  # accepted for 1:1 `MMARRSTitan` trainer signature parity
        st: dict[str, object] = {} if state is None else dict(state)
        prices_raw = batch["prices"]
        n_assets = int(prices_raw.shape[0])
        device, dtype = prices_raw.device, prices_raw.dtype
        c = self.config
        v15_active = (
            v15_coupling is not None
            and bool(getattr(v15_coupling, "enabled", False))
            and (v15_context is None or getattr(v15_context, "enabled", True) is not False)
        )
        v15_bridge_active = (
            v15_factor_bridge is not None
            and v15_factors is not None
            and bool(getattr(v15_factor_bridge, "enabled", True))
        )
        explicit_batch_fm8 = isinstance(batch.get("fm8_partition_ids"), torch.Tensor) or isinstance(
            batch.get("fm8_partition_id"), torch.Tensor
        )
        single_part_legacy_parity = not explicit_batch_fm8
        v15_fm8_ids: torch.Tensor | None = None
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                extract_v15_fm8_partition_ids,
                with_v15_context_fm8,
            )

            assert_v15_strict_fp32_runtime(prices_raw, v15_factors, module=self, batch=batch)
            v15_fm8_ids = extract_v15_fm8_partition_ids(v15_context, batch)
            if v15_active and v15_fm8_ids is not None:
                v15_context = with_v15_context_fm8(v15_context, v15_fm8_ids)
        elif explicit_batch_fm8:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                extract_v15_fm8_partition_ids,
            )

            v15_fm8_ids = extract_v15_fm8_partition_ids(None, batch)

        if n_assets == 0:
            return self._empty_forward_output(device=device, dtype=dtype, state=st)

        vp_sess: torch.Tensor | None = None
        ps_sess: torch.Tensor | None = None
        if v15_fm8_ids is not None:
            from .granular_heads import _prepare_fm8_buckets

            _, vp_sess, ps_sess = _prepare_fm8_buckets(v15_fm8_ids, n_assets, device)

        # 1-2) Shared pre-memory encoder (modalities + physics + context + SetFusion + TabM skip)
        if v15_fm8_ids is not None:
            h_raw, mod_mask, ctx, regime_vec, set_fusion_diag = self._encode_pre_memory(
                batch, fm8_partition_ids=v15_fm8_ids
            )
        else:
            h_raw, mod_mask, ctx, regime_vec, set_fusion_diag = self._encode_pre_memory(batch)

        # Pre-sanitize exposures & rmt_loadings so NaN/Inf never leak into factor head / attention
        raw_exp = batch.get("exposures")
        exposures: torch.Tensor | None = None
        if isinstance(raw_exp, torch.Tensor):
            e_t = raw_exp.to(device=device, dtype=dtype)
            exposures = torch.where(
                torch.isfinite(e_t), e_t.clamp(-20.0, 20.0), torch.zeros_like(e_t)
            )
            if vp_sess is not None:
                exposures = torch.where(
                    vp_sess.unsqueeze(-1), exposures, torch.zeros_like(exposures)
                )
        raw_rmt = batch.get("rmt_loadings")
        rmt_loadings: torch.Tensor | None = None
        if isinstance(raw_rmt, torch.Tensor):
            r_t = raw_rmt.to(device=device, dtype=dtype)
            rmt_loadings = torch.where(
                torch.isfinite(r_t), r_t.clamp(-20.0, 20.0), torch.zeros_like(r_t)
            )
            if vp_sess is not None:
                rmt_loadings = torch.where(
                    vp_sess.unsqueeze(-1), rmt_loadings, torch.zeros_like(rmt_loadings)
                )
        asset_ids = batch.get("asset_ids")
        horizon_mask = batch.get("horizon_mask")

        # Align previous portfolio weights for F4 Triton FISTA tool (NaN-isolated)
        w_prev_aligned: torch.Tensor | None = None
        raw_wp = batch.get("w_prev")
        if isinstance(raw_wp, torch.Tensor) and raw_wp.shape[0] == n_assets:
            wp_t = raw_wp.detach().to(device=device, dtype=dtype)
            w_prev_aligned = torch.where(torch.isfinite(wp_t), wp_t, torch.zeros_like(wp_t))
        elif isinstance(st.get("last_tool_w_prev"), torch.Tensor):
            wp_st = st["last_tool_w_prev"]
            wp_ids = st.get("last_tool_w_prev_ids")
            if asset_ids is not None and isinstance(wp_ids, torch.Tensor):
                w_prev_aligned = _align_vector_by_asset_ids(
                    asset_ids,
                    wp_ids,
                    wp_st.to(device=device, dtype=dtype),  # type: ignore[arg-type]
                )
            elif wp_st.shape[0] == n_assets:  # type: ignore[union-attr]
                w_prev_aligned = wp_st.to(device=device, dtype=dtype)  # type: ignore[union-attr]
            if w_prev_aligned is not None:
                w_prev_aligned = torch.where(
                    torch.isfinite(w_prev_aligned),
                    w_prev_aligned,
                    torch.zeros_like(w_prev_aligned),
                )
        if w_prev_aligned is not None and vp_sess is not None:
            w_prev_aligned = torch.where(vp_sess, w_prev_aligned, torch.zeros_like(w_prev_aligned))

        # 3) Strictly Causal Read from 3-Timescale Titans Memories (`state <= t-1`)
        mem_3_fm8 = st.get("mem_3_fm8")
        if (
            v15_fm8_ids is not None
            and not single_part_legacy_parity
            and vp_sess is not None
            and ps_sess is not None
            and isinstance(mem_3_fm8, dict)
        ):
            from .granular_heads import _FM8_CANONICAL_CODES

            mem_fused = torch.zeros_like(h_raw)
            mem_fast = torch.zeros_like(h_raw)
            mem_med = torch.zeros_like(h_raw)
            mem_slow = torch.zeros_like(h_raw)
            mem_diag: dict[str, torch.Tensor] = {}
            for code in _FM8_CANONICAL_CODES:
                mask_c = vp_sess & (ps_sess == code)
                mc_col = mask_c.unsqueeze(-1)
                x_c = torch.where(mc_col, h_raw, torch.zeros_like(h_raw))
                aids_c = (
                    torch.where(
                        mask_c,
                        asset_ids.to(device=device, dtype=torch.long),
                        torch.full(
                            (n_assets,), _ASSET_ID_SENTINEL, device=device, dtype=torch.long
                        ),
                    )
                    if asset_ids is not None
                    else None
                )
                reg_c = (
                    torch.where(mc_col, regime_vec, torch.zeros_like(regime_vec))
                    if regime_vec.ndim == 2
                    else regime_vec
                )
                st_code = mem_3_fm8.get(code)
                st_c_dict = st_code if isinstance(st_code, dict) else None
                mf_c, (m1_c, m2_c, m3_c), d_c = self.memory_bank.read(
                    x_c, st_c_dict, asset_ids=aids_c, regime_vec=reg_c
                )
                mem_fused = torch.where(mc_col, mf_c, mem_fused)
                mem_fast = torch.where(mc_col, m1_c, mem_fast)
                mem_med = torch.where(mc_col, m2_c, mem_med)
                mem_slow = torch.where(mc_col, m3_c, mem_slow)
                if not mem_diag:
                    mem_diag = d_c
        else:
            mem_3_st = st.get("mem_3_state")
            mem_3_dict = mem_3_st if isinstance(mem_3_st, dict) else None
            mem_fused, (mem_fast, mem_med, mem_slow), mem_diag = self.memory_bank.read(
                h_raw,
                mem_3_dict,
                asset_ids=asset_ids,
                regime_vec=regime_vec,
            )
        if vp_sess is not None:
            vp_col = vp_sess.unsqueeze(-1)
            mem_fused = torch.where(vp_col, mem_fused, torch.zeros_like(mem_fused))
            mem_fast = torch.where(vp_col, mem_fast, torch.zeros_like(mem_fast))
            mem_med = torch.where(vp_col, mem_med, torch.zeros_like(mem_med))
            mem_slow = torch.where(vp_col, mem_slow, torch.zeros_like(mem_slow))
        head_fm8_kw: dict[str, object] = (
            {
                "fm8_partition_ids": v15_fm8_ids,
                "single_part_legacy_parity": single_part_legacy_parity,
            }
            if (v15_fm8_ids is not None and isinstance(self.head, MultiHorizonGranularHead))
            else {}
        )

        # 4) Refinement Core: F3 DiffX + Tied mHC Sinkhorn Loops + GRN-v3 Cross-Memory Routing
        #    OR Base SwiGLU Trunk (M0/M1/M2/M4), with F4 Quant Tool Adapter invoked ONCE before
        #    the final head readout so `self.head` runs exactly `eff_loops` times (zero duplicate
        #    TabM K=8 pass & exact Loop-CKA pre-hook parity!).
        step_outputs: list[dict[str, torch.Tensor]] = []
        loop_diag: dict[str, object] = {}
        cf_fragility_loss: torch.Tensor | None = None
        tool_aux_loss: torch.Tensor | None = None
        tool_diag: dict[str, torch.Tensor] = {}

        def _apply_quant_tools(
            h_in: torch.Tensor, prev_pred: dict[str, torch.Tensor] | None
        ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
            if self.quant_tool_adapter is None:
                return h_in, None, {}
            if prev_pred is not None:
                a0 = prev_pred["alpha"][:, 0]
                v0 = prev_pred["vol_pred"][:, 0]
                e0 = prev_pred["epistemic_error"][:, 0]
                q0 = prev_pred["quantiles"]
            elif self.tool_draft_head is not None:
                draft = self.tool_draft_head(h_in)
                a0 = draft[:, 0]
                v0 = F.softplus(draft[:, 1]).clamp(1e-4, 2.0) + 1e-3
                e0 = F.softplus(draft[:, 2]).clamp(1e-5, 1.0) + 1e-4
                q0 = torch.sort(draft[:, 3:12], dim=-1).values.unsqueeze(1)
            else:
                a0, v0, e0, q0 = None, None, None, None
            qt_kw = {"fm8_partition_ids": v15_fm8_ids} if v15_fm8_ids is not None else {}
            h_t, t_diag = self.quant_tool_adapter(
                h_in,
                ctx=ctx,
                alpha0=a0,
                vol0=v0,
                epist0=e0,
                quantiles=q0,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                w_prev=w_prev_aligned,
                **qt_kw,
            )
            st["last_tool_loads"] = t_diag["tool_loads"].detach()
            st["last_tool_w_prev"] = t_diag["portfolio_weights"].detach()
            if asset_ids is not None:
                st["last_tool_w_prev_ids"] = asset_ids.detach()
            return h_t, t_diag["tool_aux_loss"], t_diag

        if (
            c.use_f3_diffx_loops_routing
            and self.diff_xasset_attn is not None
            and self.mhc_loop is not None
            and self.step_embed is not None
            and self.step_film is not None
            and self.step_mem_routers is not None
            and self.loop_block_norm is not None
            and self.loop_ffn_scale is not None
        ):
            sources: list[torch.Tensor] = [h_raw, mem_fast, mem_med, mem_slow]
            x_streams = self.mhc_loop.expand(mem_fused)
            mhc_row_errs: list[torch.Tensor] = []
            mhc_col_errs: list[torch.Tensor] = []
            diff_lambdas: list[torch.Tensor] = []
            cf_cache = (
                prepare_cf_factor_cache(
                    exposures=exposures, rmt_loadings=rmt_loadings, device=device, dtype=dtype
                )
                if self.cf_sim is not None
                else None
            )
            e_cf_k0: torch.Tensor | None = None
            e_cf_last: torch.Tensor | None = None
            use_dca_qkv = bool(
                c.use_google_dca_qkv_3mem
                and self.dca_qkv_routers is not None
                and self.dca_ffn_grn is not None
                and self.dca_readout_grn is not None
            )
            f_mat_dca: torch.Tensor | None = None
            if use_dca_qkv:
                if (
                    v15_fm8_ids is not None
                    and not single_part_legacy_parity
                    and vp_sess is not None
                    and ps_sess is not None
                ):
                    from .granular_heads import _FM8_NUM_BUCKETS

                    cnt_f = torch.zeros((_FM8_NUM_BUCKETS, 1), device=device, dtype=torch.float64)
                    cnt_f.scatter_add_(
                        0, ps_sess.unsqueeze(-1), vp_sess.unsqueeze(-1).to(torch.float64)
                    )
                    f_parts_dca: list[torch.Tensor] = []
                    for raw_f_dca in (exposures, rmt_loadings):
                        if (
                            raw_f_dca is not None
                            and raw_f_dca.ndim == 2
                            and int(raw_f_dca.shape[0]) == n_assets
                            and int(raw_f_dca.shape[1]) > 0
                        ):
                            kf_d = int(raw_f_dca.shape[1])
                            rf64 = torch.where(
                                vp_sess.unsqueeze(-1) & torch.isfinite(raw_f_dca),
                                raw_f_dca.to(dtype=torch.float64),
                                torch.zeros((n_assets, kf_d), device=device, dtype=torch.float64),
                            )
                            p_fk = ps_sess.unsqueeze(-1).expand(n_assets, kf_d)
                            fsum = torch.zeros(
                                (_FM8_NUM_BUCKETS, kf_d), device=device, dtype=torch.float64
                            )
                            fsum.scatter_add_(0, p_fk, rf64)
                            fmean = (fsum / cnt_f.clamp_min(1.0))[ps_sess]
                            fc = torch.where(
                                vp_sess.unsqueeze(-1), rf64 - fmean, torch.zeros_like(rf64)
                            )
                            fssq = torch.zeros(
                                (_FM8_NUM_BUCKETS, kf_d), device=device, dtype=torch.float64
                            )
                            fssq.scatter_add_(0, p_fk, fc * fc)
                            fstd = torch.sqrt(fssq / cnt_f.clamp_min(1.0) + 1e-6)[ps_sess]
                            f_parts_dca.append(
                                torch.where(
                                    vp_sess.unsqueeze(-1), fc / fstd, torch.zeros_like(fc)
                                ).clamp(-6.0, 6.0)
                            )
                    if f_parts_dca:
                        f_mat_dca = torch.cat(f_parts_dca, dim=-1).to(dtype=dtype)
                else:
                    f_mat_dca = _standardize_factor_concat_masked(
                        exposures=exposures,
                        rmt_loadings=rmt_loadings,
                        n_assets=n_assets,
                        asset_mask=vp_sess,
                        device=device,
                        dtype=dtype,
                    )

            for k in range(self.eff_loops):
                step_e = self.step_embed.weight[k].to(device=device, dtype=dtype)
                film_g, film_b = self.step_film(step_e).chunk(2, dim=-1)
                router_k = self.step_mem_routers[k]
                cur_sources = list(sources)
                dca_qkv_k = self.dca_qkv_routers[k] if use_dca_qkv else None  # type: ignore[index]

                def _loop_block(
                    u_stream: torch.Tensor,
                    *,
                    _router: nn.Module = router_k,
                    _sources: list[torch.Tensor] = cur_sources,
                    _film_g: torch.Tensor = film_g,
                    _film_b: torch.Tensor = film_b,
                    _dca_qkv: nn.Module | None = dca_qkv_k,
                ) -> torch.Tensor:
                    routed_mem, _ = _router(_sources, query_h=u_stream, ctx=ctx)
                    u_in = self.loop_block_norm(u_stream + 0.5 * routed_mem)  # type: ignore[misc]
                    u_in = u_in * (1.0 + _film_g.unsqueeze(0)) + _film_b.unsqueeze(0)
                    if _dca_qkv is not None and self.dca_ffn_grn is not None:
                        # Authentic Google Research 3-way Q/K/V DCA (arXiv:2502.06785v2) over
                        # [h_raw, mem_fast, mem_med, mem_slow, loop_0..k-1, u_in]
                        h_q, h_k_in, h_v_in = _dca_qkv([*_sources, u_in])
                        dca_fm8_id = (
                            v15_fm8_ids
                            if (v15_fm8_ids is not None and not single_part_legacy_parity)
                            else None
                        )
                        u_dx, dx_diag = _run_xasset_attn_qkv(
                            self.diff_xasset_attn,  # type: ignore[arg-type]
                            h_q,
                            h_k_in,
                            h_v_in,
                            factor_mat=f_mat_dca,
                            regime_vec=regime_vec,
                            fm8_partition_id=dca_fm8_id,
                        )
                        u_ffn_in = self.dca_ffn_grn([*_sources, u_dx])
                        if not (isinstance(u_ffn_in, torch.Tensor)):
                            raise RuntimeError(
                                "Invariant violation: isinstance(u_ffn_in, torch.Tensor)"
                            )
                        u_ffn = self.trunk_ffn(self.trunk_norm(u_ffn_in))
                    else:
                        dx_kw = (
                            {"fm8_partition_ids": v15_fm8_ids}
                            if (v15_fm8_ids is not None and not single_part_legacy_parity)
                            else {}
                        )
                        u_dx, dx_diag = self.diff_xasset_attn(  # type: ignore[misc]
                            u_in,
                            exposures=exposures,
                            rmt_loadings=rmt_loadings,
                            regime_vec=regime_vec,
                            **dx_kw,
                        )
                        u_ffn = self.trunk_ffn(self.trunk_norm(u_dx))
                    if "diff_lambda_mean" in dx_diag:
                        diff_lambdas.append(dx_diag["diff_lambda_mean"])
                    f_scale = self.loop_ffn_scale.to(device=device, dtype=dtype)  # type: ignore[union-attr]
                    return (u_dx - u_stream) + f_scale * u_ffn

                x_streams, mhc_d = self.mhc_loop.step(x_streams, _loop_block)
                mhc_row_errs.append(mhc_d["h_res_row_err"])
                mhc_col_errs.append(mhc_d["h_res_col_err"])
                h_k = self.mhc_loop.collapse(x_streams)

                if k == self.eff_loops - 1 and use_dca_qkv and self.dca_readout_grn is not None:
                    h_ro = self.dca_readout_grn([*sources, h_k])
                    if not (isinstance(h_ro, torch.Tensor)):
                        raise RuntimeError("Invariant violation: isinstance(h_ro, torch.Tensor)")
                    h_k = h_ro

                if k == self.eff_loops - 1 and self.quant_tool_adapter is not None:
                    prev_p = step_outputs[-1] if step_outputs else None
                    h_k, tool_aux_loss, tool_diag = _apply_quant_tools(h_k, prev_p)

                if vp_sess is not None:
                    h_k = torch.where(vp_sess.unsqueeze(-1), h_k, torch.zeros_like(h_k))
                sources.append(h_k)

                pred_k = self.head(h_k, exposures=exposures, **head_fm8_kw)
                pred_k["hidden"] = h_k
                step_outputs.append(pred_k)

                if self.cf_sim is not None:
                    cf_out = self.cf_sim(
                        pred_k["alpha"][:, 0],
                        pred_k["vol_pred"][:, 0],
                        high_snr_context=ctx,
                        exposures=exposures,
                        rmt_loadings=rmt_loadings,
                        w_opt=w_prev_aligned,
                        quantiles=pred_k.get("quantiles"),
                        factor_cache=cf_cache,
                    )
                    if k == 0:
                        e_cf_k0 = cf_out["e_cf"]
                    e_cf_last = cf_out["e_cf"]

            h_final = sources[-1]
            pred_final = step_outputs[-1]
            if self.cf_sim is not None and e_cf_k0 is not None and e_cf_last is not None:
                cf_fragility_loss = (
                    F.relu(e_cf_last - e_cf_k0.detach()).mean() + 0.1 * e_cf_last.mean()
                ).to(dtype=dtype)
            loop_diag = dict(
                mhc_row_err_max=torch.stack(mhc_row_errs).max(),
                mhc_col_err_max=torch.stack(mhc_col_errs).max(),
                diff_lambda_mean=(
                    torch.stack(diff_lambdas).mean()
                    if diff_lambdas
                    else torch.zeros((), device=device, dtype=dtype)
                ),
            )
        else:
            h_pre = mem_fused + 0.5 * self.trunk_ffn(self.trunk_norm(mem_fused))
            h_final, tool_aux_loss, tool_diag = _apply_quant_tools(h_pre, None)
            if vp_sess is not None:
                h_final = torch.where(vp_sess.unsqueeze(-1), h_final, torch.zeros_like(h_final))
            if not (v15_active or v15_bridge_active):
                pred_final = self.head(h_final, exposures=exposures, **head_fm8_kw)
                pred_final["hidden"] = h_final
                step_outputs.append(pred_final)

        v15_diag: dict[str, Any] | None = None
        if v15_active:
            h_final, v15_diag = v15_coupling(h_final, context=v15_context)
        if v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                apply_v15_optional_factor_bridge,
            )

            h_final = apply_v15_optional_factor_bridge(
                h_final,
                v15_factor_bridge,
                v15_factors,
                factor_mask=v15_factor_mask,
                fm8_partition_ids=v15_fm8_ids,
            )
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                attach_v15_strict_fp32_backward_guard,
            )

            if vp_sess is not None:
                h_final = torch.where(vp_sess.unsqueeze(-1), h_final, torch.zeros_like(h_final))
            h_final = attach_v15_strict_fp32_backward_guard(h_final)
            pred_final = self.head(h_final, exposures=exposures, **head_fm8_kw)
            pred_final["hidden"] = h_final
            if step_outputs:
                step_outputs[-1] = pred_final
            else:
                step_outputs.append(pred_final)

        ver_fm8_kw: dict[str, object] = (
            {"fm8_partition_ids": v15_fm8_ids}
            if (v15_fm8_ids is not None and isinstance(self.verifier, FinancialEnergyVerifier))
            else {}
        )
        energy = self.verifier(
            pred_final,
            exposures=exposures,
            ood_energy=None,
            horizon_mask=horizon_mask,
            **ver_fm8_kw,
        )

        # Persist strictly causal pre-memory features for deferred `step_matured`
        st["last_x0"] = h_raw.detach()
        st["last_batch_prices_id"] = id(prices_raw)
        if self.training:
            st["last_x0_grad"] = h_raw
        st["last_regime_vec"] = regime_vec.detach()
        st["last_mod_mask"] = mod_mask.detach()
        st["last_ctx"] = ctx.detach()
        st["last_epistemic_err"] = pred_final["epistemic_error"][:, 0].detach()
        if asset_ids is not None:
            st["last_asset_ids"] = asset_ids.detach()
        if v15_fm8_ids is not None and not single_part_legacy_parity:
            st["last_fm8_ids"] = v15_fm8_ids.detach()
        else:
            st.pop("last_fm8_ids", None)
        liq_w = batch.get("liquidity_weights")
        if isinstance(liq_w, torch.Tensor):
            st["last_liq_weights"] = liq_w.detach()
        if self.config.use_f1_semigroup_clock:
            st["last_clock_a_t"] = self._resolve_f1_clock_at(
                batch, n_assets=n_assets, device=device, dtype=dtype
            ).detach()
        st.setdefault("matured_steps", 0)

        diag: dict[str, object] = dict(
            memory_3=mem_diag,
            loop=loop_diag,
            set_modality_fusion=set_fusion_diag,
            quant_tools=tool_diag,
        )

        out: dict[str, object] = dict(
            pred_return=pred_final["pred_return"],
            alpha=pred_final["alpha"],
            alpha_members=pred_final["alpha_members"],
            factor_return=pred_final["factor_return"],
            quantiles=pred_final["quantiles"],
            tb_logits=pred_final["tb_logits"],
            tb_probs=pred_final["tb_probs"],
            turning_prob=pred_final["turning_prob"],
            log_vol=pred_final["log_vol"],
            vol_pred=pred_final["vol_pred"],
            epistemic_error=pred_final["epistemic_error"],
            final_hidden=h_final,
            loop_outputs=step_outputs,
            energy=energy,
            diagnostics=diag,
            agent_weights=None,
            state=st,
        )
        if cf_fragility_loss is not None:
            out["cf_fragility_loss"] = cf_fragility_loss
        if tool_aux_loss is not None:
            out["tool_aux_loss"] = tool_aux_loss
        if float(c.w_mem_ortho) > 0.0 and isinstance(mem_diag.get("mem_ortho_loss"), torch.Tensor):
            out["mem_ortho_loss"] = mem_diag["mem_ortho_loss"]
        if v15_diag is not None:
            out["v15_coupling"] = v15_diag
        return out

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        *,
        enable_early_exit: bool | None = None,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        v15_factor_bridge: Any | None = None,
        v15_factors: torch.Tensor | None = None,
        v15_factor_mask: torch.Tensor | None = None,
    ) -> dict[str, object]:
        """Standard `nn.Module.forward` delegation for `torch.compile` compatibility."""
        if (
            v15_coupling is None
            and v15_context is None
            and v15_factor_bridge is None
            and v15_factors is None
            and v15_factor_mask is None
        ):
            return self.forward_session(batch, state=state, enable_early_exit=enable_early_exit)
        return self.forward_session(
            batch,
            state=state,
            enable_early_exit=enable_early_exit,
            v15_coupling=v15_coupling,
            v15_context=v15_context,
            v15_factor_bridge=v15_factor_bridge,
            v15_factors=v15_factors,
            v15_factor_mask=v15_factor_mask,
        )

    def _resolve_f1_clock_at(
        self,
        batch: dict[str, torch.Tensor] | None,
        *,
        n_assets: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Resolve strictly causal `A_t` clock tensor `[N, 1]` for Component 3B."""
        mode = self.config.f1_clock_mode
        if mode == "session" or batch is None or n_assets == 0:
            return torch.ones((n_assets, 1), device=device, dtype=dtype)
        if mode == "vol_bounded":
            v_raw: torch.Tensor | None = None
            for v_key in ("realized_vol", "volatility", "hist_vol"):
                cand = batch.get(v_key)
                if isinstance(cand, torch.Tensor):
                    v_raw = cand
                    break
            if v_raw is None:
                return torch.ones((n_assets, 1), device=device, dtype=dtype)
            vt = v_raw.detach().to(device=device, dtype=dtype)
            if vt.ndim == 0 or vt.numel() == 1:
                vt = vt.reshape(1, 1).expand(n_assets, 1)
            elif vt.ndim >= 2:
                vt = vt[:n_assets, :1]
            else:
                vt = vt[:n_assets].view(n_assets, 1)
            ratio = vt / 0.02
            return torch.where(torch.isfinite(ratio), ratio, torch.ones_like(ratio)).clamp(
                0.25, 4.0
            )
        # Default "calendar" mode: causal elapsed days `session_dt_days` in [0.0, 10.0]
        dt_raw = batch.get("session_dt_days")
        if not isinstance(dt_raw, torch.Tensor):
            return torch.ones((n_assets, 1), device=device, dtype=dtype)
        dt_t = dt_raw.detach().to(device=device, dtype=dtype)
        if dt_t.ndim == 0 or dt_t.numel() == 1:
            dt_t = dt_t.reshape(1, 1).expand(n_assets, 1)
        elif dt_t.ndim == 1:
            dt_t = dt_t[:n_assets].view(n_assets, 1)
        else:
            dt_t = dt_t[:n_assets, :1]
        return torch.where(torch.isfinite(dt_t), dt_t, torch.ones_like(dt_t)).clamp(0.0, 10.0)

    def step_matured(
        self,
        state: dict[str, object] | None,
        *,
        matured_batch: dict[str, torch.Tensor] | None = None,
        matured_targets: torch.Tensor,
        matured_preds: torch.Tensor | None = None,
        matured_ach: torch.Tensor | None = None,
        matured_ne: torch.Tensor | None = None,
        asset_ids: torch.Tensor | None = None,
        keep_grad: bool = False,
        clock_a_t: torch.Tensor | float | None = None,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
    ) -> dict[str, object]:
        """Strictly causal post-maturation memory write (supports both trainer signatures)."""
        _ = (matured_ach, matured_ne)
        v15_active = False
        v15_fm8_ids_m: torch.Tensor | None = None
        explicit_batch_fm8_m = matured_batch is not None and (
            isinstance(matured_batch.get("fm8_partition_ids"), torch.Tensor)
            or isinstance(matured_batch.get("fm8_partition_id"), torch.Tensor)
        )
        if v15_coupling is not None:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                extract_v15_fm8_partition_ids,
                is_v15_coupling_active,
            )

            v15_active = is_v15_coupling_active(v15_coupling, v15_context)
            if v15_active:
                assert_v15_strict_fp32_runtime(
                    matured_targets, matured_preds, module=self, batch=matured_batch
                )
                v15_fm8_ids_m = extract_v15_fm8_partition_ids(v15_context, matured_batch)
        if v15_fm8_ids_m is None and explicit_batch_fm8_m:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                extract_v15_fm8_partition_ids,
            )

            v15_fm8_ids_m = extract_v15_fm8_partition_ids(None, matured_batch)
        st: dict[str, object] = {} if state is None else dict(state)
        if (
            v15_fm8_ids_m is None
            and matured_batch is None
            and isinstance(st.get("last_fm8_ids"), torch.Tensor)
        ):
            v15_fm8_ids_m = st["last_fm8_ids"]
            explicit_batch_fm8_m = True
        use_grad = bool(keep_grad and self.training and torch.is_grad_enabled())

        x0_grad = st.pop("last_x0_grad", None)
        x0_cached = (
            x0_grad if (use_grad and isinstance(x0_grad, torch.Tensor)) else st.get("last_x0")
        )
        reencoded_lagged = False
        reenc_mod_mask: torch.Tensor | None = None
        reenc_ctx: torch.Tensor | None = None
        reenc_reg: torch.Tensor | None = None

        if matured_batch is not None:
            mb_prices = matured_batch.get("prices")
            if not isinstance(mb_prices, torch.Tensor) or int(mb_prices.shape[0]) == 0:
                return st
            same_cached = (
                isinstance(x0_cached, torch.Tensor)
                and st.get("last_batch_prices_id") == id(mb_prices)
                and int(x0_cached.shape[0]) == int(mb_prices.shape[0])
            )
            if same_cached:
                x0_ref = x0_cached
            else:
                # Lagged `matured_batch` (t-H) or `state=None`: run the exact shared pre-memory
                # encoder (incl. SetModalityFusion & TabM skip) so writes never mismatch sessions!
                with torch.set_grad_enabled(use_grad):
                    if v15_fm8_ids_m is not None:
                        x0_ref, reenc_mod_mask, reenc_ctx, reenc_reg, _ = self._encode_pre_memory(
                            matured_batch, fm8_partition_ids=v15_fm8_ids_m
                        )
                    else:
                        x0_ref, reenc_mod_mask, reenc_ctx, reenc_reg, _ = self._encode_pre_memory(
                            matured_batch
                        )
                reencoded_lagged = True
        else:
            if not isinstance(x0_cached, torch.Tensor):
                return st
            x0_ref = x0_cached

        if int(x0_ref.shape[0]) == 0:
            return st

        master_dt = self.target_encoder.weight.dtype
        device = x0_ref.device
        x_in = x0_ref if x0_ref.dtype == master_dt else x0_ref.to(dtype=master_dt)

        y_raw = matured_targets.to(device=device, dtype=master_dt)
        y_1d = y_raw[:, 0] if y_raw.ndim >= 2 else y_raw.reshape(-1)
        if int(y_1d.shape[0]) != int(x_in.shape[0]):
            raise ValueError(
                f"step_matured asset count mismatch: features N={int(x_in.shape[0])} vs "
                f"matured_targets N={int(y_1d.shape[0])}; pass the matching `matured_batch`."
            )
        y_fin = torch.isfinite(y_1d).to(dtype=master_dt)
        y_clean = torch.where(torch.isfinite(y_1d), y_1d, torch.zeros_like(y_1d))

        if matured_preds is not None:
            p_m = matured_preds.detach().to(device=device, dtype=master_dt)
            p1 = p_m[:, 0] if p_m.ndim >= 2 else p_m.reshape(-1)
            p1 = torch.where(torch.isfinite(p1), p1, torch.zeros_like(p1))
            err_vec = (y_clean - p1).abs()
        else:
            err_vec = y_clean.abs()

        if reencoded_lagged and matured_batch is not None:
            eff_aids = asset_ids if asset_ids is not None else matured_batch.get("asset_ids")
            eff_mod_mask: object = reenc_mod_mask
            eff_ctx: object = reenc_ctx
            eff_liq = matured_batch.get("liquidity_weights")
            eff_epist: object = None
            eff_reg: object = reenc_reg
        else:
            eff_aids = asset_ids
            if eff_aids is None and matured_batch is not None:
                eff_aids = matured_batch.get("asset_ids")
            if eff_aids is None and isinstance(st.get("last_asset_ids"), torch.Tensor):
                eff_aids = st["last_asset_ids"]  # type: ignore[assignment]
            eff_mod_mask = (
                matured_batch.get("modality_mask")
                if (matured_batch is not None and "modality_mask" in matured_batch)
                else st.get("last_mod_mask")
            )
            eff_ctx = (
                matured_batch.get("high_snr_context")
                if (matured_batch is not None and "high_snr_context" in matured_batch)
                else (
                    matured_batch.get("context")
                    if (matured_batch is not None and "context" in matured_batch)
                    else st.get("last_ctx")
                )
            )
            eff_liq = (
                matured_batch.get("liquidity_weights")
                if (matured_batch is not None and "liquidity_weights" in matured_batch)
                else st.get("last_liq_weights")
            )
            eff_epist = st.get("last_epistemic_err")
            eff_reg = st.get("last_regime_vec")

        with torch.set_grad_enabled(use_grad):
            hint = self.target_encoder(torch.clamp(y_clean.unsqueeze(-1), -0.5, 0.5) * 10.0)
            if v15_fm8_ids_m is not None and explicit_batch_fm8_m:
                from .granular_heads import _FM8_CANONICAL_CODES, _prepare_fm8_buckets

                n_m = int(x_in.shape[0])
                _, vp_m, ps_m = _prepare_fm8_buckets(v15_fm8_ids_m, n_m, device)
                prev_fm8_raw = st.get("mem_3_fm8")
                prev_fm8_map = prev_fm8_raw if isinstance(prev_fm8_raw, dict) else {}
                new_fm8_map: dict[int, dict[str, torch.Tensor]] = {}
                mem_upd_diag: dict[str, torch.Tensor] = {}
                for code in _FM8_CANONICAL_CODES:
                    mask_c = vp_m & (ps_m == code)
                    has_c = mask_c.any()
                    mc_col = mask_c.unsqueeze(-1)
                    prev_c_raw = prev_fm8_map.get(code)
                    prev_c = prev_c_raw if isinstance(prev_c_raw, dict) else None
                    x_c = torch.where(mc_col, x_in, torch.zeros_like(x_in))
                    hint_c = torch.where(mc_col, hint, torch.zeros_like(hint))
                    wm_c = torch.where(mask_c, y_fin, torch.zeros_like(y_fin))
                    err_c = torch.where(mask_c, err_vec, torch.zeros_like(err_vec))
                    aids_c = (
                        torch.where(
                            mask_c,
                            eff_aids.to(device=device, dtype=torch.long),
                            torch.full((n_m,), _ASSET_ID_SENTINEL, device=device, dtype=torch.long),
                        )
                        if isinstance(eff_aids, torch.Tensor)
                        else None
                    )
                    liq_c = (
                        torch.where(mask_c, eff_liq, torch.zeros_like(eff_liq))
                        if isinstance(eff_liq, torch.Tensor) and int(eff_liq.shape[0]) == n_m
                        else None
                    )
                    ep_c = (
                        torch.where(mask_c, eff_epist, torch.zeros_like(eff_epist))
                        if isinstance(eff_epist, torch.Tensor) and int(eff_epist.shape[0]) == n_m
                        else None
                    )
                    mm_c = (
                        torch.where(mc_col, eff_mod_mask, torch.zeros_like(eff_mod_mask))
                        if isinstance(eff_mod_mask, torch.Tensor)
                        and eff_mod_mask.ndim == 2
                        and int(eff_mod_mask.shape[0]) == n_m
                        else None
                    )
                    ctx_c = (
                        torch.where(mc_col, eff_ctx, torch.zeros_like(eff_ctx))
                        if isinstance(eff_ctx, torch.Tensor)
                        and eff_ctx.ndim == 2
                        and int(eff_ctx.shape[0]) == n_m
                        else None
                    )
                    reg_c = (
                        torch.where(mc_col, eff_reg, torch.zeros_like(eff_reg))
                        if isinstance(eff_reg, torch.Tensor)
                        and eff_reg.ndim == 2
                        and int(eff_reg.shape[0]) == n_m
                        else (eff_reg if isinstance(eff_reg, torch.Tensor) else None)
                    )
                    eff_clock_c: torch.Tensor | float | None = None
                    if self.config.use_f1_semigroup_clock:
                        raw_clk = (
                            clock_a_t
                            if clock_a_t is not None
                            else (
                                self._resolve_f1_clock_at(
                                    matured_batch, n_assets=n_m, device=device, dtype=master_dt
                                )
                                if matured_batch is not None
                                else st.get("last_clock_a_t")
                            )
                        )
                        if (
                            isinstance(raw_clk, torch.Tensor)
                            and raw_clk.ndim >= 1
                            and int(raw_clk.shape[0]) == n_m
                        ):
                            rk_t = raw_clk.to(device=device, dtype=master_dt).reshape(n_m, -1)[
                                :, :1
                            ]
                            rk_fin = torch.where(
                                mc_col & torch.isfinite(rk_t), rk_t, torch.ones_like(rk_t)
                            ).clamp(0.0, 10.0)
                            mc_cnt = mc_col.to(dtype=master_dt).sum()
                            dt_mean_c = torch.where(
                                mc_cnt > 0.5,
                                torch.where(mc_col, rk_fin, torch.zeros_like(rk_fin)).sum()
                                / mc_cnt.clamp_min(1.0),
                                torch.ones((), device=device, dtype=master_dt),
                            )
                            eff_clock_c = torch.where(mc_col, rk_fin, dt_mean_c.expand_as(rk_fin))
                        elif isinstance(raw_clk, (torch.Tensor, int, float)):
                            eff_clock_c = raw_clk
                    upd_c, d_upd_c = self.memory_bank.update(
                        x_c,
                        prev_c,
                        target_hint=hint_c,
                        asset_ids=aids_c,
                        write_mask=wm_c,
                        quality_weights=liq_c,
                        matured_error=err_c,
                        epistemic_uncertainty=ep_c,
                        mod_mask=mm_c,
                        ctx=ctx_c,
                        regime_vec=reg_c,
                        detach_state=not use_grad,
                        clock_a_t=eff_clock_c,
                        row_mask=mask_c,
                        v15_coupling=v15_coupling,
                        v15_context=v15_context,
                    )
                    if prev_c is not None:
                        gated_c: dict[str, torch.Tensor] = {}
                        for k_s, v_s in upd_c.items():
                            p_s = prev_c.get(k_s)
                            if isinstance(p_s, torch.Tensor) and p_s.shape == v_s.shape:
                                gated_c[k_s] = torch.where(
                                    has_c, v_s, p_s.to(device=v_s.device, dtype=v_s.dtype)
                                )
                            else:
                                gated_c[k_s] = v_s
                        new_fm8_map[code] = gated_c
                    else:
                        cold_zero_keys = (
                            "M_fast",
                            "M_med",
                            "M_slow",
                            "err_ema",
                            "err_steps",
                            "last_shock_z",
                            "table_step",
                            "ema_g_fast",
                            "ema_g_med",
                            "asset_seen_count",
                            "asset_last_seen",
                            "B_fast",
                            "B_fast_mom",
                            "B_med",
                            "B_slow",
                            "ema_b_fast",
                            "ema_b_med",
                        )
                        cold_c: dict[str, torch.Tensor] = {}
                        for k_s, v_s in upd_c.items():
                            if k_s in cold_zero_keys:
                                cold_c[k_s] = torch.where(has_c, v_s, torch.zeros_like(v_s))
                            elif k_s == "asset_ids":
                                cold_c[k_s] = torch.where(
                                    has_c, v_s, torch.full_like(v_s, _ASSET_ID_SENTINEL)
                                )
                            else:
                                cold_c[k_s] = v_s
                        new_fm8_map[code] = cold_c
                    if not mem_upd_diag:
                        mem_upd_diag = d_upd_c
                st["mem_3_fm8"] = new_fm8_map
                st["last_mem_update_diag"] = mem_upd_diag
            else:
                mem_3_st_u = st.get("mem_3_state")
                mem_3_dict_u = mem_3_st_u if isinstance(mem_3_st_u, dict) else None
                eff_clock_u: torch.Tensor | float | None = None
                if self.config.use_f1_semigroup_clock:
                    raw_clk_u = (
                        clock_a_t
                        if clock_a_t is not None
                        else (
                            self._resolve_f1_clock_at(
                                matured_batch,
                                n_assets=int(x_in.shape[0]),
                                device=device,
                                dtype=master_dt,
                            )
                            if matured_batch is not None
                            else st.get("last_clock_a_t")
                        )
                    )
                    if isinstance(raw_clk_u, (torch.Tensor, int, float)):
                        eff_clock_u = raw_clk_u
                new_mem, mem_upd_diag = self.memory_bank.update(
                    x_in,
                    mem_3_dict_u,
                    target_hint=hint,
                    asset_ids=eff_aids,
                    write_mask=y_fin,
                    quality_weights=eff_liq if isinstance(eff_liq, torch.Tensor) else None,
                    matured_error=err_vec,
                    epistemic_uncertainty=eff_epist
                    if isinstance(eff_epist, torch.Tensor)
                    else None,
                    mod_mask=eff_mod_mask if isinstance(eff_mod_mask, torch.Tensor) else None,
                    ctx=eff_ctx if isinstance(eff_ctx, torch.Tensor) else None,
                    regime_vec=eff_reg if isinstance(eff_reg, torch.Tensor) else None,
                    detach_state=not use_grad,
                    clock_a_t=eff_clock_u,
                    v15_coupling=v15_coupling,
                    v15_context=v15_context,
                )
                st["mem_3_state"] = new_mem
                st["last_mem_update_diag"] = mem_upd_diag

        # Update F4 ToolRouter DeepSeek-V3 balance bias strictly in `train()`
        # (skip under FM-8 cross-market isolation; freeze via zero-sync torch.where on KS lr=0!)
        v15_fm8_isolated = v15_fm8_ids_m is not None
        v15_all_frozen_tb: torch.Tensor | None = None
        if (
            v15_coupling is not None
            and bool(getattr(v15_coupling, "enabled", False))
            and (v15_context is None or getattr(v15_context, "enabled", True) is not False)
        ):
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                extract_v15_fm8_partition_ids,
                resolve_v15_ttt_scales,
            )

            v15_fm8_isolated = extract_v15_fm8_partition_ids(v15_context, matured_batch) is not None
            _ks_tb, _, _, _frz_tb, _ = resolve_v15_ttt_scales(
                v15_coupling,
                v15_context,
                device=device,
                dtype=torch.float32,
                n_assets=int(x_in.shape[0]),
                require_caller_clock=True,
            )
            if _ks_tb:
                v15_all_frozen_tb = _frz_tb.all() if _frz_tb.ndim > 0 else _frz_tb
        if self.training and self.quant_tool_adapter is not None and not v15_fm8_isolated:
            t_loads = st.get("last_tool_loads")
            if isinstance(t_loads, torch.Tensor):
                _prev_tb = (
                    self.quant_tool_adapter.tool_balance_bias.detach().clone()
                    if v15_all_frozen_tb is not None
                    else None
                )
                self.quant_tool_adapter.update_balance_bias(t_loads, lr=0.05)
                if _prev_tb is not None and v15_all_frozen_tb is not None:
                    with torch.no_grad():
                        _tb = self.quant_tool_adapter.tool_balance_bias
                        _tb.copy_(
                            torch.where(v15_all_frozen_tb.to(device=_tb.device), _prev_tb, _tb)
                        )

        cur_ms = st.get("matured_steps", 0)
        st["matured_steps"] = (
            (cur_ms + 1) if isinstance(cur_ms, torch.Tensor) else (int(cur_ms) + 1)
        )
        return st

    def parameter_audit(self) -> dict[str, object]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        c = self.config
        return dict(
            variation=c.arm,
            arm=c.arm,
            family=c.family,
            market=c.market,
            fingerprint=c.fingerprint(),
            total_params=int(total),
            trainable_params=int(trainable),
            hidden_dim=int(c.hidden_dim),
            use_set_modality_fusion=bool(c.use_set_modality_fusion),
            use_f2_unitary_fhrr_pi=bool(c.use_f2_unitary_fhrr_pi),
            use_3mem_delta_erasure=bool(c.use_3mem_delta_erasure),
            use_3mem_causal_consolidation=bool(c.use_3mem_causal_consolidation),
            use_3mem_peer_coldstart=bool(c.use_3mem_peer_coldstart),
            w_mem_ortho=float(c.w_mem_ortho),
            use_f3_diffx_loops_routing=bool(c.use_f3_diffx_loops_routing),
            use_google_dca_qkv_3mem=bool(c.use_google_dca_qkv_3mem),
            max_loops=int(self.eff_loops),
            use_f3_counterfactual_stress=bool(c.use_f3_counterfactual_stress),
            use_f4_quant_tool_adapter=bool(c.use_f4_quant_tool_adapter),
            tabm_k=int(c.tabm_k),
            norm_kind=str(c.norm_kind),
            noic_pinball_twin=bool(c.noic_pinball_twin),
        )


def build_mars_titan_3mem_v3(
    cfg_or_arm: MarsTitan3MemConfig | str = "M5_mars_titan_v3_unified",
    *,
    market: Literal["US", "CN"] | None = None,
    **overrides: object,
) -> MarsTitanThreeMemoryV3:
    """Factory building any modular arm `M0..M6` or explicit `MarsTitan3MemConfig`."""
    if isinstance(cfg_or_arm, MarsTitan3MemConfig):
        if market is None and not overrides:
            return MarsTitanThreeMemoryV3(cfg_or_arm)
        kw = asdict(cfg_or_arm)
        if market is not None:
            kw["market"] = market
        kw.update(overrides)
        return MarsTitanThreeMemoryV3(MarsTitan3MemConfig(**kw))

    arm = str(cfg_or_arm)
    if arm not in MARS_TITAN_3MEM_ARMS:
        raise ValueError(
            f"Unknown MARS-TITAN 3-Memory v3 arm {arm!r}; valid: {sorted(MARS_TITAN_3MEM_ARMS)}"
        )
    spec = {k: v for k, v in MARS_TITAN_3MEM_ARMS[arm].items() if k != "description"}
    spec["arm"] = arm
    if market is not None:
        spec["market"] = market
    spec.update(overrides)
    return MarsTitanThreeMemoryV3(MarsTitan3MemConfig(**spec))
