"""Wave-11 Grand Unified 5-Family Flagship Architecture (`MARS_TITAN_OMNI_5FAM_APEX`).

Unifies strictly the empirically proven, non-redundant orthogonal core strength of ALL 5
MARS-TITAN families (`F1..F5`) + `3MEM` in a single cohesive `O(N * D * r)` strict-FP32
architecture with explicit traceable lineage:

  - **F1 (`Titans-MAC`) + `3MEM`:** Multi-timescale Continuum Memory (`Fast/Med/Slow` causal
    `*_traces` buffers, `< t` recall before update) + precision-filtered `MIRAS-Yaad` Huber
    fast-weight memory (reusing `MuPCPrecisionYaadMemory`, updated strictly in `step_matured(< t)`).
  - **F2 (`Holographic Brain` + `F2_holonic_apex`):** Parallel unitary complex FHRR 4-scale
    holographic phase tower (`MultiScaleHolonicPhaseTower(preset_f2_holonic_apex)`,
    `preserve_phase_norm=True`) kept strictly separated from real-valued covariance whitening
    so complex `(cos, sin)` phase geometry is NEVER scrambled!
  - **F3 (`MARS-TITAN`):** `W7A` Gavish-Donoho spectral denoising (`CausalOptimalSVShrinkage`)
    + `W8D` Woodbury Fisher gauge whitening (`CausalFisherMetricTransport`) on the real branch
    + `muPC` predictive-coding refinement + Birkhoff `mHC` (6-iter Sinkhorn) cross-branch fusion
    uniting `[F1/3MEM, F2_holonic_phase, F3_pc_gauge, F4_cognitive_router]`.
  - **F4 (`Cognitive Core`):** Sparse AGC-exempt cognitive specialist router (`router_*` names)
    + `InterLoop v2+` Huginn concatenated Prelude-Core adapter (`max_loops=2`, `tbptt_grad_steps=2`,
    CompleteP `K^{-1.0}` damping, Ouro uniform prior + Stage-II marginal-gain halting, strictly
    obeying Chapter 14 `total_loops <= 3`).
  - **F5 (`Apex Agentic` + Wave-11.3):** `ClosedLoopNoiseCoupledDualHead` (`beta-NLL beta=0.5`,
    disjoint `(z_sig, z_noise)` subspaces, closed-loop orthogonal noise subtraction, dual
    point-price + ranking outputs) + `SCRC + CA-OCRC` abstention hard-locked to
    `HARD_GROSS_FLOOR_MIN = 0.65` + §22.8 `LiquidityAmplitudeCalibratedHead`.

Hard Institutional Invariants:
  - Strict IEEE `FP32` (`FP64`-gradcheck safe via `_master_dtype`, `_no_autocast`).
  - `0` AST/live host/`cuSOLVER` syncs (`ZeroSyncAndCuSolverDispatchGuard`), `0` `torch.tensor`.
  - `0` `torch._dynamo` graph breaks on core `forward_latent`; `dead_params == []`.
  - Exact `0.00e+00` 4-step prefix causality (`±1e12` shock) & `0.00e+00` online==batch parity.
  - `O(N * D * r)` scaling to `N = 6,000+`; safe on `N = 0 / 1 / NaN / ±1e20`.
  - FM-8 strict isolation across `market in {"US", "CN", "CRYPTO"}`.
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

from .apex_synthesis_sota import (
    HARD_GROSS_FLOOR_MIN,
    ApexSynthesisConfig,
    ClosedLoopNoiseCoupledDualHead,
    LiquidityAmplitudeCalibratedHead,
    MuPCPrecisionYaadMemory,
    SCRCDelayedConformalGate,
    _master_dtype,
    _no_autocast,
    _sanitize,
)
from .extreme_noise_rejection_sota import (
    CausalOptimalSVShrinkage,
    OptimalSVShrinkageConfig,
)
from .holonic_multiscale_holographic_sota import (
    MultiScaleHolonicPhaseTower,
    preset_f2_holonic_apex,
)
from .intermediate_depth_compute_sota import (
    MAX_INTERLOOP_STEPS,
    IntermediateDeepSupervisionLoss,
    IntermediateDepthAggregator,
    IntermediateDepthComputeConfig,
    IntermediateLatentLoopCell,
    _RMSNormFP32,
)
from .riemannian_gauge_alpha_sota import (
    CausalFisherMetricTransport,
    RiemannianGaugeConfig,
)

__all__ = [
    "HARD_GROSS_FLOOR_MIN",
    "OMNI_VALID_MARKETS",
    "MarsTitanOmni5FamilyApex",
    "Omni5FamilyConfig",
    "build_omni_5family_apex",
    "exact_discrete_crps_oq_fp64",
    "sqf_linear_crps_fp64",
]

OMNI_VALID_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")


@dataclass(frozen=True)
class Omni5FamilyConfig:
    """Configuration for ``MarsTitanOmni5FamilyApex`` (`MARS_TITAN_OMNI_5FAM_APEX`)."""

    hidden_dim: int = 128
    n_horizons: int = 6
    n_quantiles: int = 9
    market: Literal["US", "CN", "CRYPTO"] = "US"

    # Canonical Stage-6 multi-modal input dims (matching US/CN/CRYPTO splits)
    prices_dim: int = 24
    fundamentals_dim: int = 19
    macro_dim: int = 18
    news_dim: int = 8
    charts_dim: int = 16
    physics_dim: int = 48
    context_dim: int = 8
    exposures_dim: int = 4
    rmt_dim: int = 5

    # F1 + 3MEM Multi-Timescale Continuum Memory (Fast / Med / Slow causal *_traces)
    mem_rank: int = 16
    mem_fast_decay: float = 0.55
    mem_med_decay: float = 0.85
    mem_slow_decay: float = 0.97
    mem_write_lr: float = 0.12
    mem_w_max: float = 2.0

    # F2 Holonic Complex FHRR Phase Tower (parallel to real whitening!)
    n_galaxies: int = 24
    holonic_gamma_init: float = 0.15
    w_holonic: float = 0.03

    # F3 Spectral Denoising + Fisher Gauge Whitening + Birkhoff mHC
    sv_rank: int = 16
    gauge_rank: int = 12
    birkhoff_sinkhorn_iters: int = 6

    # Opt-in V15 Wave-2 upgrades (default False => exact 0.000e+00 legacy parity!)
    use_softplus_quantile_cumsum: bool = False
    use_peri_ln_router: bool = False
    use_decoupled_router_v3: bool = False
    router_v3_top_k: int = 2
    router_v3_bias_lr: float = 1e-3

    # F4 Sparse Cognitive Router + InterLoop v2+ (Chapter 14: max_loops <= 3)
    n_specialists: int = 6
    specialist_bottleneck_ratio: float = 0.5
    w_router_balance: float = 0.02
    max_loops: int = 2
    tbptt_grad_steps: int | None = 2
    depth_scale_alpha: float = 1.0
    w_lcka: float = 0.05
    w_ponder: float = 0.02
    w_ortho: float = 0.05
    w_deep_sup: float = 0.12
    marginal_gain_weight: float = 0.05

    # F5 ClosedLoopNoiseCoupledDualHead + SCRC (gross_floor >= 0.65) + §22.8 Calibration
    gross_floor: float = HARD_GROSS_FLOOR_MIN
    noise_head_beta_nll: float = 0.5
    w_noise_beta_nll: float = 0.15
    w_noise_ortho: float = 0.10
    w_noise_micro_jump: float = 0.05
    w_free_energy: float = 0.05
    w_scrc_calib: float = 0.02
    enable_liquidity_amplitude_calibration: bool = True
    amplitude_clip_sigma: float = 2.5
    amplitude_abs_cap: float | None = 0.25
    liquidity_damp_floor: float = 0.35

    eps: float = 1e-6

    def __post_init__(self) -> None:
        if isinstance(self.hidden_dim, bool) or self.hidden_dim < 4:
            raise ValueError(f"hidden_dim must be int >= 4, got {self.hidden_dim!r}")
        if self.market not in OMNI_VALID_MARKETS:
            raise ValueError(
                f"FM-8 invalid market {self.market!r}; must be in {OMNI_VALID_MARKETS}"
            )
        if not (1 <= int(self.max_loops) <= MAX_INTERLOOP_STEPS):
            raise ValueError(
                f"max_loops={self.max_loops} violates Chapter 14: "
                f"must be in [1, {MAX_INTERLOOP_STEPS}]"
            )
        if not (HARD_GROSS_FLOOR_MIN <= float(self.gross_floor) <= 1.0):
            raise ValueError(
                f"Anti-cash-hiding lock violated: gross_floor={self.gross_floor} must be in "
                f"[{HARD_GROSS_FLOOR_MIN}, 1.0]"
            )
        if not (0.0 <= float(self.noise_head_beta_nll) <= 1.0):
            raise ValueError(
                f"noise_head_beta_nll must be in [0, 1], got {self.noise_head_beta_nll}"
            )
        if int(self.n_specialists) < 2:
            raise ValueError(f"n_specialists must be >= 2, got {self.n_specialists}")

    @property
    def base_model_market(self) -> Literal["US", "CN"]:
        return "CN" if self.market == "CN" else "US"


# =============================================================================
# Stage 0: Missingness-Resilient Multi-Modal Encoder (5 Modality Cells + Aux)
# =============================================================================


class _OmniMultiModalEncoder(nn.Module):
    """Encodes Stage-6 multi-modal dict batches into `h_base [N, D]` + `mod_latents [N, 5, D]`."""

    def __init__(self, cfg: Omni5FamilyConfig) -> None:
        super().__init__()
        d = int(cfg.hidden_dim)
        self.hidden_dim = d
        self.eps = float(cfg.eps)

        # 5 canonical modality slots aligned with F2 Scale-0 holonic cells
        self.slot_specs: tuple[tuple[str, int], ...] = (
            ("prices", max(1, int(cfg.prices_dim))),
            ("fundamentals", max(1, int(cfg.fundamentals_dim))),
            ("macro", max(1, int(cfg.macro_dim))),
            ("news", max(1, int(cfg.news_dim))),
            ("charts", max(1, int(cfg.charts_dim))),
        )
        self.slot_projs = nn.ModuleDict(
            {name: nn.Linear(in_d, d, bias=True) for name, in_d in self.slot_specs}
        )
        self.slot_norms = nn.ModuleDict(
            {name: _RMSNormFP32(d, eps=self.eps) for name, _ in self.slot_specs}
        )
        # Auxiliary institutional channels (physics, context, exposures, rmt)
        self.aux_specs: tuple[tuple[str, int], ...] = (
            ("physics", max(1, int(cfg.physics_dim))),
            ("context", max(1, int(cfg.context_dim))),
            ("exposures", max(1, int(cfg.exposures_dim))),
            ("rmt", max(1, int(cfg.rmt_dim))),
        )
        self.aux_projs = nn.ModuleDict(
            {name: nn.Linear(in_d, d, bias=True) for name, in_d in self.aux_specs}
        )
        self.fuse_norm = _RMSNormFP32(d, eps=self.eps)
        self.fuse_proj = nn.Linear(d, d, bias=True)

    def _project_field(
        self,
        raw: Tensor | None,
        proj: nn.Linear,
        *,
        n_assets: int,
        dev: torch.device,
        dt: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        in_dim = int(proj.in_features)
        if not isinstance(raw, Tensor) or int(raw.shape[0]) != n_assets:
            return (
                torch.zeros((n_assets, self.hidden_dim), device=dev, dtype=dt),
                torch.zeros((n_assets, 1), device=dev, dtype=dt),
            )
        x = raw.to(device=dev, dtype=dt)
        if x.ndim == 1:
            x = x.unsqueeze(-1)
        elif x.ndim > 2:
            x = x.reshape(n_assets, -1)
        cur_d = int(x.shape[-1])
        if cur_d < in_dim:
            x = F.pad(x, (0, in_dim - cur_d))
        elif cur_d > in_dim:
            x = x[:, :in_dim]
        fin = torch.isfinite(x)
        has_obs = fin.any(dim=-1, keepdim=True).to(dtype=dt)
        x_clean = torch.asinh(torch.where(fin, x, torch.zeros_like(x)).clamp(-1.0e6, 1.0e6))
        h = F.linear(
            x_clean,
            proj.weight.to(device=dev, dtype=dt),
            proj.bias.to(device=dev, dtype=dt),
        )
        return h * has_obs, has_obs

    @staticmethod
    def _resolve_field(batch: Mapping[str, Tensor], keys: tuple[str, ...]) -> Tensor | None:
        for key in keys:
            v = batch.get(key)
            if isinstance(v, Tensor):
                return v
        return None

    def forward(
        self,
        batch: Mapping[str, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        ref_t: Tensor | None = None
        for cand_k in (
            "prices",
            "fundamentals",
            "macro",
            "physics",
            "physics_v4",
            "charts",
            "news",
        ):
            v = batch.get(cand_k)
            if isinstance(v, Tensor) and v.ndim >= 1:
                ref_t = v
                break
        if ref_t is None:
            raise ValueError("Batch contains no recognized tensor features for OMNI encoder.")

        n_assets = int(ref_t.shape[0])
        dev = ref_t.device
        dt = _master_dtype(ref_t)
        if n_assets == 0:
            return (
                torch.zeros((0, self.hidden_dim), device=dev, dtype=dt),
                torch.zeros((0, 5, self.hidden_dim), device=dev, dtype=dt),
                torch.zeros((0, 5), device=dev, dtype=dt),
                torch.zeros((0, 1), device=dev, dtype=dt),
                torch.zeros((0,), device=dev, dtype=torch.bool),
            )

        mm_raw = batch.get("modality_mask")
        has_mm = (
            isinstance(mm_raw, Tensor)
            and mm_raw.ndim == 2
            and int(mm_raw.shape[0]) == n_assets
            and int(mm_raw.shape[-1]) >= 5
        )
        mm_ext = (
            _sanitize(mm_raw[:, :5].to(device=dev, dtype=dt)).clamp(0.0, 1.0)
            if has_mm and isinstance(mm_raw, Tensor)
            else None
        )

        slot_hs: list[Tensor] = []
        slot_obs_l: list[Tensor] = []
        for idx, (name, _) in enumerate(self.slot_specs):
            h_s, obs_s = self._project_field(
                batch.get(name), self.slot_projs[name], n_assets=n_assets, dev=dev, dt=dt
            )
            if mm_ext is not None:
                obs_s = obs_s * mm_ext[:, idx : idx + 1]
            h_s = self.slot_norms[name](h_s) * obs_s
            slot_hs.append(h_s)
            slot_obs_l.append(obs_s)

        mod_latents = torch.stack(slot_hs, dim=1)  # [N, 5, D]
        mod_mask = torch.cat(slot_obs_l, dim=-1)  # [N, 5]
        slot_sum = mod_latents.sum(dim=1)
        slot_cnt = mod_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        h_slots = slot_sum / slot_cnt

        aux_aliases: dict[str, tuple[str, ...]] = {
            "physics": ("physics", "physics_v4"),
            "context": ("context", "high_snr_context"),
            "exposures": ("exposures",),
            "rmt": ("rmt", "rmt_loadings"),
        }
        aux_sum = torch.zeros((n_assets, self.hidden_dim), device=dev, dtype=dt)
        aux_cnt = torch.zeros((n_assets, 1), device=dev, dtype=dt)
        for name, _ in self.aux_specs:
            raw_aux = self._resolve_field(batch, aux_aliases[name])
            h_a, obs_a = self._project_field(
                raw_aux, self.aux_projs[name], n_assets=n_assets, dev=dev, dt=dt
            )
            aux_sum = aux_sum + h_a
            aux_cnt = aux_cnt + obs_a

        h_aux = aux_sum / aux_cnt.clamp_min(1.0)
        h_raw = h_slots + 0.35 * h_aux
        h_base = F.silu(
            F.linear(
                self.fuse_norm(h_raw),
                self.fuse_proj.weight.to(device=dev, dtype=dt),
                self.fuse_proj.bias.to(device=dev, dtype=dt),
            )
        )
        mod_miss = (1.0 - mod_mask.mean(dim=-1, keepdim=True)).clamp(0.0, 1.0)
        valid_row = (mod_mask.sum(dim=-1) + aux_cnt.squeeze(-1)) > 0.5
        return h_base, mod_latents, mod_mask, mod_miss, valid_row


# =============================================================================
# Branch 1 (F1 + 3MEM): Multi-Timescale Causal Continuum Memory (`*_traces`)
# =============================================================================


class _OmniContinuumMemoryBank(nn.Module):
    """F1 (`Titans-MAC`) + `3MEM` 3-Timescale Causal Associative Continuum Memory (`O(N*D*r)`).

    Maintains Fast / Medium / Slow low-rank Hebbian-delta associative state tensors in strictly
    causal `*_traces` buffers (`< t` recall BEFORE update -> `0.00e+00` causality & online==batch).
    """

    def __init__(self, cfg: Omni5FamilyConfig) -> None:
        super().__init__()
        d = int(cfg.hidden_dim)
        r = min(int(cfg.mem_rank), d)
        self.hidden_dim = d
        self.mem_rank = r
        self.fast_decay = float(cfg.mem_fast_decay)
        self.med_decay = float(cfg.mem_med_decay)
        self.slow_decay = float(cfg.mem_slow_decay)
        self.write_lr = float(cfg.mem_write_lr)
        self.w_max = float(cfg.mem_w_max)
        self.eps = float(cfg.eps)

        self.in_norm = _RMSNormFP32(d, eps=self.eps)
        self.k_proj = nn.Linear(d, r, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.scale_gate = nn.Linear(d, 3, bias=True)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = _RMSNormFP32(d, eps=self.eps)
        # Titans-MAC learnable persistent memory priors for Fast / Med / Slow timescales
        self.mem_prior_bank = nn.Parameter(torch.empty(3, r, d))

        # Strictly causal < t buffers (auto-reset by reset_episodic_buffers via *_traces suffix!)
        self.register_buffer("mem_fast_traces", torch.zeros(r, d, dtype=torch.float32))
        self.register_buffer("mem_med_traces", torch.zeros(r, d, dtype=torch.float32))
        self.register_buffer("mem_slow_traces", torch.zeros(r, d, dtype=torch.float32))
        self.register_buffer("mem_step_traces", torch.zeros((), dtype=torch.float32))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.orthogonal_(self.k_proj.weight)
        nn.init.orthogonal_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.scale_gate.weight, gain=0.2)
        nn.init.zeros_(self.scale_gate.bias)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.5)
        nn.init.normal_(self.mem_prior_bank, mean=0.0, std=0.05 / math.sqrt(max(self.mem_rank, 1)))

    @torch.no_grad()
    def reset_memory(self) -> None:
        self.mem_fast_traces.zero_()
        self.mem_med_traces.zero_()
        self.mem_slow_traces.zero_()
        self.mem_step_traces.zero_()

    def _clip_frob(self, w: Tensor) -> Tensor:
        if w.numel() == 0:
            return w
        w64 = w.to(dtype=torch.float64)
        w_max = float(self.w_max)
        # Scale-invariant FP64 Frobenius clipping (AUDIT-32): prevents FP32/FP64 squaring
        # overflow on extreme finite weights (e.g. 2**70 -> 1.0, never 0.0), avoids sqrt(0)
        # VJP NaN, preserves 0-ULP identity when ||w||_F <= w_max, and performs 0 host syncs.
        m = w64.detach().abs().amax()
        pos = m > 0.0
        m_safe = torch.where(pos, m, 1.0)
        u = w64 / m_safe
        norm_u = torch.sqrt(torch.where(pos, u.square().sum(), 1.0))
        frob = torch.where(pos, m * norm_u, 0.0)
        exceed = pos & ((m > w_max) | (frob > w_max))
        clipped = (u / norm_u) * w_max
        return torch.where(exceed, clipped, w64).to(dtype=w.dtype)

    def forward(
        self,
        h: Tensor,
        *,
        precision: Tensor | None = None,
        valid_mask: Tensor | None = None,
        update_traces: bool = True,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        killswitch_signal: Any | None = None,
        as_of_ts_ns: Any | None = None,
    ) -> tuple[Tensor, Tensor]:
        dt = _master_dtype(h)
        dev = h.device
        n_assets = int(h.shape[0])
        if n_assets == 0:
            return (
                torch.zeros((0, self.hidden_dim), device=dev, dtype=dt),
                torch.full((3,), 1.0 / 3.0, device=dev, dtype=dt),
            )

        hn = self.in_norm(h)
        k_raw = F.linear(hn, self.k_proj.weight.to(device=dev, dtype=dt))
        k_norm = k_raw / torch.sqrt(k_raw.square().sum(dim=-1, keepdim=True) + self.eps)  # [N, r]
        v_cur = F.linear(hn, self.v_proj.weight.to(device=dev, dtype=dt))  # [N, D]

        # Strictly causal < t recall BEFORE updating buffers!
        # Clone immutable < t snapshots so post-recall trace updates stay autograd-safe.
        prior = self.mem_prior_bank.to(device=dev, dtype=dt)
        w_fast = prior[0] + self.mem_fast_traces.detach().clone().to(device=dev, dtype=dt)
        w_med = prior[1] + self.mem_med_traces.detach().clone().to(device=dev, dtype=dt)
        w_slow = prior[2] + self.mem_slow_traces.detach().clone().to(device=dev, dtype=dt)
        r_fast = torch.matmul(k_norm, w_fast)
        r_med = torch.matmul(k_norm, w_med)
        r_slow = torch.matmul(k_norm, w_slow)

        w_scales = F.softmax(
            F.linear(
                hn,
                self.scale_gate.weight.to(device=dev, dtype=dt),
                self.scale_gate.bias.to(device=dev, dtype=dt),
            ),
            dim=-1,
        )  # [N, 3]
        recall = w_scales[:, 0:1] * r_fast + w_scales[:, 1:2] * r_med + w_scales[:, 2:3] * r_slow
        h_mem = self.out_norm(
            h + F.linear(0.5 * v_cur + 0.5 * recall, self.out_proj.weight.to(device=dev, dtype=dt))
        )

        # Strictly causal post-recall update (visible ONLY to bars > t!)
        if update_traces:
            with torch.no_grad():
                v15_ks_active = False
                lr_t: Tensor | None = None
                all_frozen: Tensor | None = None
                ks_sig: Any | None = None
                eff_ts: Any | None = as_of_ts_ns
                if v15_coupling is not None and (
                    v15_context is not None or killswitch_signal is not None
                ):
                    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                        V15CouplingContext,
                        resolve_v15_ttt_scales,
                    )

                    eff_ctx = (
                        v15_context
                        if v15_context is not None
                        else V15CouplingContext(
                            killswitch_signal=killswitch_signal, as_of_ts_ns=as_of_ts_ns
                        )
                    )
                    eff_ts = getattr(eff_ctx, "as_of_ts_ns", as_of_ts_ns)
                    v15_ks_active, lr_t, _mom_t, frozen_t, ks_sig = resolve_v15_ttt_scales(
                        v15_coupling,
                        eff_ctx,
                        device=dev,
                        dtype=torch.float32,
                        n_assets=n_assets,
                        require_caller_clock=True,
                    )
                    if v15_ks_active:
                        all_frozen = frozen_t.all()
                if valid_mask is None:
                    wf = torch.isfinite(h).all(dim=-1).to(dtype=torch.float32).unsqueeze(-1)
                else:
                    vm = valid_mask.to(device=dev).reshape(n_assets)
                    wf = (
                        vm.to(dtype=torch.float32)
                        if vm.dtype == torch.bool
                        else (torch.isfinite(vm) & (vm > 0.5)).to(dtype=torch.float32)
                    ).unsqueeze(-1)
                if precision is not None:
                    pi_w = _sanitize(precision.detach().to(device=dev, dtype=torch.float32)).mean(
                        dim=-1, keepdim=True
                    )
                    wf = wf * pi_w.clamp(0.1, 1.0)
                denom = wf.sum().clamp_min(1.0)
                k_d = k_norm.detach().to(dtype=torch.float32) * wf
                v_d = v_cur.detach().to(dtype=torch.float32)
                # Delta-rule write: Delta = K^T (V - K W) / denom (with V15 KillSwitch TTT brake!)
                is_scalar_ctrl = False
                if v15_ks_active:
                    if not (lr_t is not None and ks_sig is not None):
                        raise RuntimeError(
                            "Invariant violation: lr_t is not None and ks_sig is not None"
                        )
                    is_scalar_ctrl = (
                        lr_t.ndim == 0
                        and not (isinstance(eff_ts, Tensor) and eff_ts.ndim >= 1)
                        and not (
                            isinstance(ks_sig.miras_yaad_delta, Tensor)
                            and ks_sig.miras_yaad_delta.ndim >= 1
                        )
                        and not (
                            isinstance(ks_sig.miras_yaad_damping_scale, Tensor)
                            and ks_sig.miras_yaad_damping_scale.ndim >= 1
                        )
                    )
                lr_base_t = (
                    torch.full((), float(self.write_lr), device=dev, dtype=torch.float32)
                    if (v15_ks_active and is_scalar_ctrl)
                    else None
                )
                mom_zero_t = (
                    torch.zeros((), device=dev, dtype=torch.float32)
                    if (v15_ks_active and is_scalar_ctrl)
                    else None
                )
                k_d_vec = k_d
                if v15_ks_active and not is_scalar_ctrl:
                    if not (lr_t is not None and ks_sig is not None):
                        raise RuntimeError(
                            "Invariant violation: lr_t is not None and ks_sig is not None"
                        )
                    lr_row = lr_t.reshape(-1, 1) if lr_t.ndim == 1 else lr_t
                    k_d_vec = k_d * lr_row
                    dmp = ks_sig.miras_yaad_damping_scale
                    if dmp is not None:
                        if isinstance(dmp, Tensor):
                            dmp_t = dmp.to(device=dev, dtype=torch.float32)
                            if dmp_t.ndim > 1 or (
                                dmp_t.ndim == 1 and int(dmp_t.shape[0]) not in (1, n_assets)
                            ):
                                raise ValueError(
                                    f"miras_yaad_damping_scale shape {tuple(dmp_t.shape)} "
                                    f"incompatible with n_assets={n_assets}"
                                )
                            k_d_vec = k_d_vec * (dmp_t.reshape(-1, 1) if dmp_t.ndim == 1 else dmp_t)
                        else:
                            k_d_vec = k_d_vec * float(dmp)
                for decay, buf in (
                    (self.fast_decay, self.mem_fast_traces),
                    (self.med_decay, self.mem_med_traces),
                    (self.slow_decay, self.mem_slow_traces),
                ):
                    pred_v = torch.matmul(k_norm.detach().to(dtype=torch.float32), buf)
                    err_v = (v_d - pred_v).clamp(-5.0, 5.0)
                    if v15_ks_active:
                        if not (lr_t is not None and all_frozen is not None and ks_sig is not None):
                            raise RuntimeError(
                                "Invariant violation: lr_t is not None and all_frozen is not None "
                                "and ks_sig is not None"
                            )
                        if is_scalar_ctrl:
                            if not (lr_base_t is not None and mom_zero_t is not None):
                                raise RuntimeError(
                                    "Invariant violation: lr_base_t is not None and mom_zero_t is "
                                    "not None"
                                )
                            delta = torch.matmul(k_d.transpose(0, 1), err_v) / denom
                            eff_lr, _, eff_delta = v15_coupling.modulate_ttt_write(
                                lr_base_t,
                                mom_zero_t,
                                delta,
                                killswitch_signal=ks_sig,
                                as_of_ts_ns=eff_ts,
                            )
                            dec_t = torch.full((), float(decay), device=dev, dtype=torch.float32)
                            eff_decay = v15_coupling.scale_retention_decay(
                                dec_t,
                                killswitch_signal=ks_sig,
                                as_of_ts_ns=eff_ts,
                            )
                            cand = self._clip_frob(eff_decay * buf + eff_lr * eff_delta)
                        else:
                            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                                miras_yaad_clip_tensor_fp64,
                            )

                            delta = torch.matmul(k_d_vec.transpose(0, 1), err_v) / denom
                            lr_mean = lr_t.mean()
                            rad = ks_sig.miras_yaad_delta
                            r_eff: float | Tensor | None = None
                            if rad is not None:
                                if isinstance(rad, Tensor):
                                    rad_t = rad.to(device=dev, dtype=torch.float64)
                                    if rad_t.ndim > 1 or (
                                        rad_t.ndim == 1 and int(rad_t.shape[0]) not in (1, n_assets)
                                    ):
                                        raise ValueError(
                                            f"miras_yaad_delta shape {tuple(rad_t.shape)} "
                                            f"incompatible with n_assets={n_assets}"
                                        )
                                    r_eff = rad_t.amin().clamp_min(1e-12)
                                else:
                                    r_eff = max(float(rad), 1e-12)
                            elif ks_sig.miras_yaad_damping_scale is None:
                                _cfg_vc = getattr(v15_coupling, "config", None)
                                _cfg_yd = getattr(_cfg_vc, "yaad_huber_delta", None)
                                r_eff = max(float(_cfg_yd), 1e-12) if _cfg_yd is not None else None
                            if ks_sig.miras_yaad_damping_scale is None and r_eff is not None:
                                r_scaled = (r_eff * lr_mean.to(dtype=torch.float64)).clamp_min(
                                    1e-30
                                )
                                delta = miras_yaad_clip_tensor_fp64(delta, delta=r_scaled).to(
                                    dtype=torch.float32
                                )
                            eff_decay = (1.0 - lr_mean) + lr_mean * float(decay)
                            cand = self._clip_frob(eff_decay * buf + float(self.write_lr) * delta)
                        updated = torch.where(all_frozen, buf, cand)
                    else:
                        delta = torch.matmul(k_d.transpose(0, 1), err_v) / denom
                        updated = self._clip_frob(decay * buf + self.write_lr * delta)
                    buf.copy_(updated)
                if v15_ks_active:
                    if not (all_frozen is not None):
                        raise RuntimeError("Invariant violation: all_frozen is not None")
                    self.mem_step_traces.add_((~all_frozen).to(dtype=self.mem_step_traces.dtype))
                else:
                    self.mem_step_traces.add_(1.0)

        return h_mem, w_scales.mean(dim=0)


# =============================================================================
# Branch 4 (F4): Sparse AGC-Exempt Cognitive Specialist Router (`router_*`)
# =============================================================================


class _OmniCognitiveSpecialistRouter(nn.Module):
    """F4 (`Cognitive Core`) Sparse Differentiable Cognitive Specialist MoE (`O(N * E * D)`).

    Uses `router_*` parameter naming so AGC (`exclude_f4`) and Complete(d)P router groups
    automatically preserve sharp specialist routing dynamics.
    """

    def __init__(self, cfg: Omni5FamilyConfig) -> None:
        super().__init__()
        d = int(cfg.hidden_dim)
        e = int(cfg.n_specialists)
        b = max(4, int(round(d * float(cfg.specialist_bottleneck_ratio))))
        self.hidden_dim = d
        self.n_specialists = e
        self.bottleneck = b
        self.eps = float(cfg.eps)
        self.use_peri_ln = bool(getattr(cfg, "use_peri_ln_router", False))
        self.use_decoupled_v3 = bool(getattr(cfg, "use_decoupled_router_v3", False))
        self.v3_top_k = max(1, min(int(getattr(cfg, "router_v3_top_k", 2)), e))
        self.v3_bias_lr = float(getattr(cfg, "router_v3_bias_lr", 1e-3))

        self.in_norm = _RMSNormFP32(d, eps=self.eps)
        self.router_gate = nn.Linear(d, e, bias=True)
        # Batched specialist parameters [E, D, B] and [E, B, D] -> O(1) kernel launch, 0 loops!
        self.spec_w1 = nn.Parameter(torch.empty(e, d, b))
        self.spec_w2 = nn.Parameter(torch.empty(e, b, d))
        self.out_norm = _RMSNormFP32(d, eps=self.eps)
        if self.use_decoupled_v3:
            # U-09: Always-on shared SwiGLU expert with Single-Zero W_down = 0 + decoupled bias
            self.shared_w_gate: nn.Linear | None = nn.Linear(d, b, bias=False)
            self.shared_w_up: nn.Linear | None = nn.Linear(d, b, bias=False)
            self.shared_w_down: nn.Linear | None = nn.Linear(b, d, bias=False)
            nn.init.zeros_(self.shared_w_down.weight)
            self.register_buffer("router_balance_bias", torch.zeros(e, dtype=torch.float32))
        else:
            self.shared_w_gate = None
            self.shared_w_up = None
            self.shared_w_down = None
            self.register_buffer("router_balance_bias", None)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.router_gate.weight, gain=0.25)
        nn.init.zeros_(self.router_gate.bias)
        s1 = 1.0 / math.sqrt(float(self.hidden_dim))
        s2 = 1.0 / math.sqrt(float(self.bottleneck))
        nn.init.normal_(self.spec_w1, mean=0.0, std=s1)
        nn.init.normal_(self.spec_w2, mean=0.0, std=0.5 * s2)

    def forward(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        dt = _master_dtype(h)
        dev = h.device
        n_assets = int(h.shape[0])
        if n_assets == 0:
            return (
                torch.zeros((0, self.hidden_dim), device=dev, dtype=dt),
                torch.zeros((0, self.n_specialists), device=dev, dtype=dt),
                torch.zeros((), device=dev, dtype=dt),
            )

        hn = self.in_norm(h)
        logits = F.linear(
            hn,
            self.router_gate.weight.to(device=dev, dtype=dt),
            self.router_gate.bias.to(device=dev, dtype=dt),
        )
        if valid_mask is None:
            wf = torch.isfinite(h).all(dim=-1).to(dtype=dt).unsqueeze(-1)
        else:
            vm = valid_mask.to(device=dev).reshape(n_assets)
            wf = (
                vm.to(dtype=dt)
                if vm.dtype == torch.bool
                else (torch.isfinite(vm) & (vm > 0.5)).to(dtype=dt)
            ).unsqueeze(-1)

        if self.use_decoupled_v3 and self.router_balance_bias is not None:
            # U-09: Decoupled DeepSeek-V3 aux-loss-free sigmoid routing + centered sigmoid z-loss
            aff = torch.sigmoid(logits)
            sel = aff.detach() + self.router_balance_bias.detach().to(
                device=dev, dtype=dt
            ).unsqueeze(0)
            _, top_idx = torch.topk(sel, k=self.v3_top_k, dim=-1)
            mask_k = torch.zeros_like(aff).scatter_(1, top_idx, 1.0)
            weights = (aff * mask_k) / (aff * mask_k).sum(dim=-1, keepdim=True).clamp_min(1e-6)
            w1 = self.spec_w1.to(device=dev, dtype=dt)
            w2 = self.spec_w2.to(device=dev, dtype=dt)
            hid = F.silu(torch.einsum("nd,edb->neb", hn, w1))
            spec_out = torch.einsum("neb,ebd->ned", hid, w2)
            routed = (spec_out * weights.unsqueeze(-1)).sum(dim=1)
            if (
                self.shared_w_gate is not None
                and self.shared_w_up is not None
                and self.shared_w_down is not None
            ):
                s_h = F.silu(self.shared_w_gate(hn)) * self.shared_w_up(hn)
                routed = routed + self.shared_w_down(s_h).to(dtype=dt)
            h_cog = (h + self.out_norm(routed)) if self.use_peri_ln else self.out_norm(h + routed)
            bal_loss = 1e-3 * logits.square().mean()
            if self.training and not bool(
                getattr(torch.utils.checkpoint, "_is_recomputing", False)
            ):
                with torch.no_grad():
                    load_raw = (mask_k * wf).sum(dim=0)
                    lsum = load_raw.sum()
                    has_v = (lsum > 0.5).to(dtype=torch.float32)
                    load_p = (load_raw / lsum.clamp_min(1.0)).to(dtype=torch.float32)
                    target = 1.0 / float(self.n_specialists)
                    self.router_balance_bias.add_(
                        (self.v3_bias_lr * has_v) * torch.sign(target - load_p)
                    )
                    self.router_balance_bias.sub_(self.router_balance_bias.mean()).clamp_(-1.5, 1.5)
            return h_cog, weights, bal_loss

        # Sharpened soft sparse routing (smooth everywhere for FP64 gradcheck, zero Dynamo breaks!)
        weights = F.softmax(logits * 1.5, dim=-1)  # [N, E]
        # Batched specialist evaluation: [N, E, B] -> [N, E, D]
        w1 = self.spec_w1.to(device=dev, dtype=dt)
        w2 = self.spec_w2.to(device=dev, dtype=dt)
        hid = F.silu(torch.einsum("nd,edb->neb", hn, w1))
        spec_out = torch.einsum("neb,ebd->ned", hid, w2)
        routed = (spec_out * weights.unsqueeze(-1)).sum(dim=1)  # [N, D]
        # U-11: Opt-in Peri-LN preserves clean identity shortcut h + Norm_post(routed)
        h_cog = (h + self.out_norm(routed)) if self.use_peri_ln else self.out_norm(h + routed)

        # Load-balancing penalty encouraging uniform specialist utilization across valid assets
        mean_w = (weights * wf).sum(dim=0) / wf.sum().clamp_min(1.0)
        bal_loss = (mean_w - (1.0 / float(self.n_specialists))).square().sum() * float(
            self.n_specialists
        )
        return h_cog, weights, bal_loss


# =============================================================================
# Grand Unified 5-Family Flagship (`MarsTitanOmni5FamilyApex`)
# =============================================================================


class MarsTitanOmni5FamilyApex(nn.Module):
    """Grand Unified 5-Family Flagship Architecture (`MARS_TITAN_OMNI_5FAM_APEX`, Champion `#37`).

    Fuses strictly proven, orthogonal mechanisms from ALL 5 MARS-TITAN families (`F1..F5`) + `3MEM`
    with explicit traceable lineage, strict IEEE `FP32`, `0` host/`cuSOLVER` syncs, `0` Dynamo
    graph breaks, `0` dead parameters, and FM-8 market isolation (`US`, `CN`, `CRYPTO`).
    """

    def __init__(self, config: Omni5FamilyConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.n_horizons = int(config.n_horizons)
        self.n_quantiles = int(config.n_quantiles)
        self.market = config.market
        self.eps = float(config.eps)

        # Stage 0: Missingness-resilient multi-modal encoder
        self.mm_encoder = _OmniMultiModalEncoder(config)

        # Shared ApexSynthesisConfig for reused W11 sub-modules (FM-8 base_model_market safe)
        sub_apex_cfg = ApexSynthesisConfig(
            hidden_dim=self.hidden_dim,
            n_horizons=self.n_horizons,
            n_quantiles=self.n_quantiles,
            market=config.base_model_market,
            sv_rank=min(int(config.sv_rank), self.hidden_dim),
            gauge_rank=min(int(config.gauge_rank), self.hidden_dim),
            max_loops=int(config.max_loops),
            tbptt_grad_steps=config.tbptt_grad_steps,
            depth_scale_alpha=float(config.depth_scale_alpha),
            birkhoff_sinkhorn_iters=int(config.birkhoff_sinkhorn_iters),
            gross_floor=float(config.gross_floor),
            enable_closed_loop_noise_head=True,
            noise_head_beta_nll=float(config.noise_head_beta_nll),
            w_noise_beta_nll=float(config.w_noise_beta_nll),
            w_noise_ortho=float(config.w_noise_ortho),
            w_noise_micro_jump=float(config.w_noise_micro_jump),
            enable_liquidity_amplitude_calibration=bool(
                config.enable_liquidity_amplitude_calibration
            ),
            amplitude_clip_sigma=float(config.amplitude_clip_sigma),
            amplitude_abs_cap=config.amplitude_abs_cap,
            liquidity_damp_floor=float(config.liquidity_damp_floor),
            eps=self.eps,
        )

        # Branch 1 (F1 + 3MEM): Multi-Timescale Continuum Memory + MIRAS-Yaad Fast-Weight Memory
        self.f1_3mem_continuum = _OmniContinuumMemoryBank(config)
        self.f1_3mem_pc_yaad = MuPCPrecisionYaadMemory(sub_apex_cfg)

        # Branch 2 (F2): Parallel Unitary Complex FHRR 4-Scale Holonic Phase Tower
        # Kept strictly separated from real-valued covariance whitening!
        n_gal = max(4, min(int(config.n_galaxies), max(4, self.hidden_dim // 2)))
        holo_cfg = preset_f2_holonic_apex(
            hidden_dim=self.hidden_dim,
            n_galaxies=n_gal,
            gamma_init=float(config.holonic_gamma_init),
            preserve_phase_norm=True,
        )
        self.f2_holonic_tower = MultiScaleHolonicPhaseTower(holo_cfg)

        # Branch 3 (F3): W7A Spectral Denoising + W8D Fisher Gauge Whitening (real branch ONLY!)
        sv_cfg = OptimalSVShrinkageConfig(
            max_rank=min(int(config.sv_rank), self.hidden_dim),
            eps=self.eps,
        )
        self.f3_spectral_denoiser = CausalOptimalSVShrinkage(self.hidden_dim, sv_cfg)
        gauge_cfg = RiemannianGaugeConfig(
            hidden_dim=self.hidden_dim,
            metric_rank=min(int(config.gauge_rank), self.hidden_dim),
            n_horizons=self.n_horizons,
            n_quantiles=self.n_quantiles,
            market=config.base_model_market,
            gross_floor=float(config.gross_floor),
            eps=self.eps,
        )
        self.f3_gauge_transport = CausalFisherMetricTransport(gauge_cfg)

        # Branch 4 (F4): Sparse AGC-Exempt Cognitive Specialist Router
        self.f4_cognitive_router = _OmniCognitiveSpecialistRouter(config)

        # F3 Birkhoff mHC Cross-Branch Fusion uniting [F1/3MEM, F2_holonic, F3_pc_gauge, F4_cog]
        self.f3_birkhoff_fusion = IntermediateDepthAggregator(
            self.hidden_dim,
            sinkhorn_iters=int(config.birkhoff_sinkhorn_iters),
            residual_gate_init=0.15,
            use_nonneg_mhc_readout=True,
            eps=self.eps,
        )

        # F4 InterLoop v2+ (Huginn concat + CompleteP + TBPTT + Ouro uniform/marginal-gain)
        il_cfg = IntermediateDepthComputeConfig(
            hidden_dim=self.hidden_dim,
            max_loops=int(config.max_loops),
            birkhoff_sinkhorn_iters=int(config.birkhoff_sinkhorn_iters),
            n_horizons=self.n_horizons,
            n_quantiles=self.n_quantiles,
            depth_scale_alpha=float(config.depth_scale_alpha),
            tbptt_grad_steps=config.tbptt_grad_steps,
            use_huginn_concat_adapter=True,
            use_nonneg_mhc_readout=True,
            prior_kind="uniform",
            marginal_gain_weight=float(config.marginal_gain_weight),
            preserve_phase_norm=False,
            w_lcka=float(config.w_lcka),
            w_ponder=float(config.w_ponder),
            w_ortho=float(config.w_ortho),
            w_deep_sup=float(config.w_deep_sup),
            eps=self.eps,
        )
        self.f4_interloop_cell = IntermediateLatentLoopCell(il_cfg)
        self.f4_deep_supervision = IntermediateDeepSupervisionLoss(
            self.hidden_dim,
            n_horizons=self.n_horizons,
            n_quantiles=self.n_quantiles,
            eps=self.eps,
        )

        # Branch 5 (F5 + Wave-11.3): ClosedLoopNoiseCoupledDualHead + SCRC + §22.8 Calibration
        self.f5_noise_dual_head = ClosedLoopNoiseCoupledDualHead(sub_apex_cfg)
        self.f5_scrc_gate = SCRCDelayedConformalGate(sub_apex_cfg)
        self.f5_liq_amp_head = LiquidityAmplitudeCalibratedHead(
            amplitude_clip_sigma=float(config.amplitude_clip_sigma),
            amplitude_abs_cap=config.amplitude_abs_cap,
            liquidity_damp_floor=float(config.liquidity_damp_floor),
            enabled=bool(config.enable_liquidity_amplitude_calibration),
            eps=self.eps,
        )

        # Final calibrated multi-horizon quantile & Stage-6 multi-task heads
        self.out_norm = _RMSNormFP32(self.hidden_dim, eps=self.eps)
        self.quantile_head = nn.Linear(
            self.hidden_dim, self.n_horizons * self.n_quantiles, bias=True
        )
        self.tb_head = nn.Linear(self.hidden_dim, self.n_horizons * 3, bias=True)
        self.turn_head = nn.Linear(self.hidden_dim, self.n_horizons, bias=True)
        nn.init.xavier_uniform_(self.quantile_head.weight, gain=0.12)
        nn.init.zeros_(self.quantile_head.bias)
        nn.init.xavier_uniform_(self.tb_head.weight, gain=0.12)
        nn.init.zeros_(self.tb_head.bias)
        nn.init.xavier_uniform_(self.turn_head.weight, gain=0.12)
        nn.init.zeros_(self.turn_head.bias)

    @property
    def base_config(self) -> Omni5FamilyConfig:
        return self.config

    @staticmethod
    def omni_lineage_manifest() -> dict[str, dict[str, str]]:
        """Explicit traceable architectural lineage across all 5 MARS-TITAN families + 3MEM."""
        return {
            "F1_titans_mac_plus_3mem": {
                "module": "f1_3mem_continuum + f1_3mem_pc_yaad",
                "mechanism": (
                    "3-timescale causal Continuum Memory (Fast/Med/Slow *_traces) + "
                    "precision-gated MIRAS-Yaad Huber fast-weight memory (step_matured < t)"
                ),
            },
            "F2_holographic_brain_holonic_apex": {
                "module": "f2_holonic_tower",
                "mechanism": (
                    "Parallel unitary complex FHRR 4-scale MultiScaleHolonicPhaseTower "
                    "(preserve_phase_norm=True, strictly separated from real covariance whitening)"
                ),
            },
            "F3_mmarrs_titan": {
                "module": "f3_spectral_denoiser + f3_gauge_transport + f3_birkhoff_fusion",
                "mechanism": (
                    "W7A Gavish-Donoho SV shrinkage + W8D Woodbury Fisher gauge whitening "
                    "(real branch) + muPC predictive coding + 6-iter Sinkhorn Birkhoff mHC fusion"
                ),
            },
            "F4_cognitive_core": {
                "module": "f4_cognitive_router + f4_interloop_cell + f4_deep_supervision",
                "mechanism": (
                    "Sparse AGC-exempt cognitive specialist MoE router (router_*) + "
                    "InterLoop v2+ Huginn concat adapter (K<=3, CompleteP, TBPTT, Ouro halting)"
                ),
            },
            "F5_apex_agentic_wave11_3": {
                "module": "f5_noise_dual_head + f5_scrc_gate + f5_liq_amp_head",
                "mechanism": (
                    "ClosedLoopNoiseCoupledDualHead (beta-NLL=0.5, orthogonal noise subtraction, "
                    "dual point-price + rank) + SCRC (gross_floor>=0.65) + §22.8 Liq/Amp head"
                ),
            },
        }

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Reset all causal `< t` state buffers across F1/3MEM, F2, F3, and F5."""
        self.f1_3mem_continuum.reset_memory()
        self.f1_3mem_pc_yaad.reset_memory()
        self.f3_gauge_transport.reset_memory()
        self.f5_scrc_gate.reset_memory()
        for reset_name in ("reset_persistence", "reset_memory"):
            fn = getattr(self.f2_holonic_tower, reset_name, None)
            if callable(fn):
                fn()
        for bname, buf in self.f2_holonic_tower.named_buffers():
            if bname.endswith("_traces") or "persistence" in bname or "hyst" in bname:
                buf.zero_()

    @torch.no_grad()
    def step_matured(self, *args: Any, **kwargs: Any) -> Any:
        """Execute strictly causal `< t` matured updates for Stage-3 Yaad & Stage-5 CA-OCRC."""
        state_in = kwargs.get("state") if "state" in kwargs else (args[0] if args else None)
        matured_targets = kwargs.get("matured_targets")
        matured_preds = kwargs.get("matured_preds")
        matured_valid = kwargs.get("valid_mask")
        st_out: dict[str, Any] = dict(state_in) if isinstance(state_in, Mapping) else {}

        if isinstance(matured_targets, Tensor) and isinstance(state_in, Mapping):
            last_k = state_in.get("omni_last_k")
            last_ht = state_in.get("omni_last_h_tilde")
            last_pi = state_in.get("omni_last_pi")
            last_valid = state_in.get("omni_last_valid")
            last_att = state_in.get("omni_last_attenuation")
            last_pred = state_in.get("omni_last_pred")
            if (
                isinstance(last_k, Tensor)
                and isinstance(last_ht, Tensor)
                and isinstance(last_pi, Tensor)
                and int(last_k.shape[0]) == int(matured_targets.shape[0])
            ):
                eff_valid = (
                    matured_valid
                    if isinstance(matured_valid, Tensor)
                    else (last_valid if isinstance(last_valid, Tensor) else None)
                )
                yaad_d = self.f1_3mem_pc_yaad.step_matured(
                    last_k, last_ht, last_pi, matured_targets, valid_mask=eff_valid
                )
                st_out["omni_last_yaad_w_norm"] = yaad_d["yaad_w_norm"]
                eff_pred = (
                    matured_preds
                    if isinstance(matured_preds, Tensor)
                    else (last_pred if isinstance(last_pred, Tensor) else None)
                )
                if eff_pred is not None:
                    ocrc_d = self.f5_scrc_gate.step_matured(
                        eff_pred,
                        matured_targets,
                        matured_attenuation=last_att if isinstance(last_att, Tensor) else None,
                        valid_mask=eff_valid,
                    )
                    st_out["omni_last_ocrc_tau"] = ocrc_d["ocrc_tau"]
        return st_out

    def detach_state(self, state: Any) -> Any:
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
        return None

    def agc_excluded_param_ids(self) -> frozenset[int]:
        """Return exact `id(param)` set for `[ROI #4]` `exclude_f4` AGC router protection."""
        return frozenset(id(p) for p in self.f4_cognitive_router.parameters())

    def forward_latent(
        self,
        h_in: Tensor,
        *,
        modality_latents: Tensor | None = None,
        modality_mask: Tensor | None = None,
        mod_miss: Tensor | None = None,
        valid_mask: Tensor | None = None,
        target_returns: Tensor | None = None,
        micro_noise_target: Tensor | None = None,
        adv_usd: Tensor | None = None,
        horizon_mask: Tensor | None = None,
        update_traces: bool = True,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        v15_unified_horizon_head: nn.Module | None = None,
        v15_factor_bridge: Any | None = None,
        v15_factors: Tensor | None = None,
        v15_factor_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """Core strict-FP32/FP64 5-family latent synthesis (O(N*D*r), 0 syncs, 0 Dynamo breaks)."""
        v15_active = False
        v15_bridge_active = False
        if (
            v15_coupling is not None
            or v15_factor_bridge is not None
            or v15_unified_horizon_head is not None
        ):
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                is_v15_coupling_active,
                is_v15_factor_bridge_active,
            )

            v15_active = is_v15_coupling_active(v15_coupling, v15_context)
            v15_bridge_active = is_v15_factor_bridge_active(v15_factor_bridge, v15_factors)
            if v15_active or v15_bridge_active or v15_unified_horizon_head is not None:
                assert_v15_strict_fp32_runtime(
                    h_in,
                    modality_latents,
                    modality_mask,
                    mod_miss,
                    target_returns,
                    micro_noise_target,
                    adv_usd,
                    v15_factors,
                    module=self,
                )
        v15_ks_sig = getattr(v15_context, "killswitch_signal", None) if v15_active else None
        v15_ts_ns = getattr(v15_context, "as_of_ts_ns", None) if v15_active else None
        orig_dt = h_in.dtype
        dt = _master_dtype(h_in)
        dev = h_in.device
        n_assets = int(h_in.shape[0])

        # Resolve KillSwitch gross cap & TTT freeze up front (strict caller clock even when
        # update_traces=False; 0 host syncs; freezes non-TTT EMA traces too when lr_scale==0).
        ks_cap_t: Tensor | None = None
        v15_ema_all_frozen: Tensor | None = None
        if v15_active and v15_ks_sig is not None:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                resolve_v15_gross_cap,
                resolve_v15_ttt_scales,
            )

            ks_cap_t = resolve_v15_gross_cap(
                v15_coupling,
                v15_context,
                device=dev,
                dtype=torch.float64,
                n_assets=n_assets,
                require_caller_clock=True,
            )
            if update_traces:
                _ttt_on, _lr_s, _mom_s, _frz_t, _ = resolve_v15_ttt_scales(
                    v15_coupling,
                    v15_context,
                    device=dev,
                    dtype=torch.float32,
                    n_assets=n_assets,
                    require_caller_clock=True,
                )
                if _ttt_on:
                    v15_ema_all_frozen = _frz_t.all()

        with _no_autocast(dev):
            hf = _sanitize(h_in.to(dtype=dt))
            if valid_mask is None:
                fin_row = torch.isfinite(h_in).all(dim=-1)
            else:
                vm = valid_mask.to(device=dev).reshape(n_assets)
                fin_row = torch.isfinite(h_in).all(dim=-1) & (
                    vm if vm.dtype == torch.bool else (torch.isfinite(vm) & (vm > 0.5))
                )
            wf = fin_row.to(dtype=dt).unsqueeze(-1)  # [N, 1]

            # -----------------------------------------------------------------
            # BRANCH 2 (F2): Parallel Unitary Complex FHRR Holonic Phase Tower
            # Strictly separated from W8D real covariance whitening!
            # -----------------------------------------------------------------
            eff_mod_lat = (
                modality_latents.to(device=dev, dtype=dt)
                if modality_latents is not None
                else hf.unsqueeze(1).expand(n_assets, 5, self.hidden_dim)
            )
            eff_mod_mask = (
                modality_mask.to(device=dev, dtype=dt)
                if modality_mask is not None
                else wf.expand(n_assets, 5)
            )
            _f2_prev_bufs = (
                [(b, b.detach().clone()) for _, b in self.f2_holonic_tower.named_buffers()]
                if v15_ema_all_frozen is not None
                else None
            )
            h_b2_holo_raw, holo_diag = self.f2_holonic_tower(
                hf,
                valid_mask=fin_row,
                modality_mask=eff_mod_mask,
                modality_latents=eff_mod_lat,
                update_persistence=update_traces,
            )
            if _f2_prev_bufs is not None and v15_ema_all_frozen is not None:
                with torch.no_grad():
                    for _buf, _prev in _f2_prev_bufs:
                        _buf.copy_(torch.where(v15_ema_all_frozen, _prev, _buf))
            h_b2_holo = _sanitize(h_b2_holo_raw.to(dtype=dt))

            # -----------------------------------------------------------------
            # BRANCH 3 (F3): W7A Spectral Denoising + W8D Fisher Gauge Whitening
            # -----------------------------------------------------------------
            h_sv_raw, sv_diag = self.f3_spectral_denoiser(hf, valid_mask=fin_row)
            h_sv = _sanitize(h_sv_raw.to(dtype=dt))

            diff_sv = hf - h_sv
            sv_sc = torch.maximum(hf.abs(), diff_sv.abs()).amax(dim=-1, keepdim=True).clamp(min=1.0)
            e_diff_rms = torch.sqrt(
                (diff_sv / sv_sc).square().mean(dim=-1, keepdim=True)
                + (self.eps / sv_sc) * (self.eps / sv_sc)
            )
            e_base_rms = torch.sqrt(
                (hf / sv_sc).square().mean(dim=-1, keepdim=True)
                + (self.eps / sv_sc) * (self.eps / sv_sc)
            )
            e_bulk = (e_diff_rms / e_base_rms.clamp_min(1e-4)).clamp(0.0, 4.0)

            _f3_prev_bufs = (
                [(b, b.detach().clone()) for _, b in self.f3_gauge_transport.named_buffers()]
                if v15_ema_all_frozen is not None
                else None
            )
            h_gauge_raw, gauge_diag = self.f3_gauge_transport(
                h_sv, valid_mask=fin_row, update_traces=update_traces
            )
            if _f3_prev_bufs is not None and v15_ema_all_frozen is not None:
                with torch.no_grad():
                    for _buf, _prev in _f3_prev_bufs:
                        _buf.copy_(torch.where(v15_ema_all_frozen, _prev, _buf))
            h_gauge = _sanitize(h_gauge_raw.to(dtype=dt))

            # -----------------------------------------------------------------
            # BRANCH 1 (F1 + 3MEM): muPC Precision-Yaad + 3-Timescale Continuum
            # -----------------------------------------------------------------
            pc_out = self.f1_3mem_pc_yaad(
                h_gauge,
                e_bulk=e_bulk,
                mod_miss=mod_miss,
                valid_mask=fin_row,
            )
            h_b3_pc: Tensor = pc_out["h_pc"]
            pi: Tensor = pc_out["precision"]

            h_b1_mem, mem_scale_w = self.f1_3mem_continuum(
                h_b3_pc,
                precision=pi,
                valid_mask=fin_row,
                update_traces=update_traces,
                v15_coupling=v15_coupling if v15_active else None,
                v15_context=v15_context if v15_active else None,
                killswitch_signal=v15_ks_sig,
                as_of_ts_ns=v15_ts_ns,
            )

            # -----------------------------------------------------------------
            # BRANCH 4 (F4): Sparse AGC-Exempt Cognitive Specialist Router
            # -----------------------------------------------------------------
            h_b4_cog, router_w, router_bal_loss = self.f4_cognitive_router(
                h_b3_pc, valid_mask=fin_row
            )

            # -----------------------------------------------------------------
            # F3 Birkhoff mHC Cross-Branch Fusion + F4 InterLoop v2+ Refinement
            # -----------------------------------------------------------------
            branch_stack = torch.stack((h_b1_mem, h_b2_holo, h_b3_pc, h_b4_cog), dim=0)
            h_fused, branch_weights, birkhoff_mat = self.f3_birkhoff_fusion.forward_with_birkhoff(
                branch_stack, h_final=h_b3_pc
            )

            ext_noise = e_bulk
            if mod_miss is not None:
                mm_c = _sanitize(mod_miss.to(device=dev, dtype=dt)).clamp(0.0, 5.0)
                mm_2d = mm_c.unsqueeze(-1) if mm_c.ndim == 1 else mm_c
                ext_noise = ext_noise + mm_2d

            loop_out = self.f4_interloop_cell(
                h_fused,
                h_anchor=h_b3_pc,
                valid_mask=wf,
                noise_energy=ext_noise,
            )
            z_loop: Tensor = loop_out["z_out"]
            step_latents: list[Tensor] = loop_out["step_latents"]

            # V15 opt-in intra-OMNI deep coupling + optional B8 factor bridge
            v15_diag: dict[str, Any] | None = None
            if v15_active:
                z_loop, v15_diag = v15_coupling(z_loop, context=v15_context)
            if v15_bridge_active:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    apply_v15_optional_factor_bridge,
                    extract_v15_fm8_partition_ids,
                )

                z_loop = apply_v15_optional_factor_bridge(
                    z_loop,
                    v15_factor_bridge,
                    v15_factors,
                    factor_mask=v15_factor_mask,
                    preserve_phase_norm=False,
                    fm8_partition_ids=extract_v15_fm8_partition_ids(v15_context),
                    strict_fp32=True,
                )

            # -----------------------------------------------------------------
            # BRANCH 5 (F5 + W11.3): ClosedLoopNoiseCoupledDualHead + SCRC + §22.8
            # -----------------------------------------------------------------
            cl_out = self.f5_noise_dual_head(
                z_loop,
                target_returns=target_returns,
                micro_noise_target=micro_noise_target,
                valid_mask=fin_row,
                horizon_mask=horizon_mask,
            )
            h_clean_final: Tensor = cl_out["h_clean"]

            p_noise_scrc = (
                0.35 * torch.tanh(e_bulk.squeeze(-1))
                + 0.35 * pc_out["haar_jitter"]
                + 0.30 * cl_out["p_noise"]
            ).clamp(0.0, 1.0)
            denom_k = float(max(int(self.config.max_loops) - 1, 1))
            if int(self.config.max_loops) >= 2:
                loop_conflict = ((loop_out["expected_depth"] - 1.0) / denom_k).clamp(0.0, 1.0)
            else:
                loop_conflict = (1.0 - loop_out["halt_lambdas"].squeeze(-1)).clamp(0.0, 1.0)

            scrc_out = self.f5_scrc_gate(
                pi,
                pc_out["free_energy_per_asset"],
                p_noise_scrc,
                loop_conflict,
                valid_mask=fin_row,
            )
            base_gf = max(float(self.config.gross_floor), HARD_GROSS_FLOOR_MIN)
            base_span = max(1.0 - base_gf, 1e-6)
            scrc_u = ((scrc_out["attenuation"] - base_gf) / base_span).clamp(0.0, 1.0)
            noise_u = ((cl_out["noise_scale"] - base_gf) / base_span).clamp(0.0, 1.0)
            gf_diag: float | Tensor
            if ks_cap_t is not None:
                base_gf_t = torch.full((), base_gf, device=dev, dtype=dt)
                one_t = torch.ones((), device=dev, dtype=dt)
                ks_cap_dt = ks_cap_t.to(dtype=dt)
                gf_t = torch.minimum(base_gf_t, ks_cap_dt)
                upper_cap_t = torch.minimum(one_t, ks_cap_dt)
                span_t = (upper_cap_t - gf_t).clamp_min(0.0)
                att_cand = torch.maximum(
                    gf_t, torch.minimum(upper_cap_t, gf_t + span_t * scrc_u * noise_u)
                )
                attenuation = torch.where(
                    upper_cap_t <= 0.0,
                    torch.zeros_like(scrc_out["attenuation"]),
                    torch.where(
                        span_t > 1e-6,
                        att_cand,
                        gf_t.expand_as(scrc_out["attenuation"]),
                    ),
                )
                _raw_cap = (
                    v15_ks_sig.get("gross_exposure_cap", 1.0)
                    if isinstance(v15_ks_sig, Mapping)
                    else getattr(v15_ks_sig, "gross_exposure_cap", 1.0)
                )
                if not isinstance(_raw_cap, bool) and isinstance(_raw_cap, (int, float)):
                    gf_diag = min(base_gf, max(0.0, min(1.0, float(_raw_cap))))
                else:
                    gf_diag = torch.minimum(
                        torch.full((), base_gf, device=dev, dtype=torch.float64), ks_cap_t
                    )
            else:
                gf_diag = base_gf
                span = max(1.0 - base_gf, 0.0)
                if span > 1e-6:
                    attenuation = (base_gf + span * scrc_u * noise_u).clamp(base_gf, 1.0)
                else:
                    attenuation = torch.full_like(scrc_out["attenuation"], base_gf)
            gross_exposure = (
                (attenuation * wf.squeeze(-1)).sum() / wf.sum().clamp(min=1.0)
                if n_assets > 0
                else scrc_out["gross_exposure"]
            )

            # Final calibrated alpha, pred_return, non-crossing quantiles & Stage-6 multi-task keys
            raw_pred = (cl_out["mu_point"] + 0.25 * cl_out["rank_score"]) * attenuation.unsqueeze(
                -1
            )
            cal_pred, liq_diag = self.f5_liq_amp_head(raw_pred, adv_usd=adv_usd, valid_mask=fin_row)
            h_out_n = self.out_norm(h_clean_final)
            v15_ho: Any | None = None
            if v15_unified_horizon_head is not None:
                # [ROI #1] Replace dead torch.cummax with UnifiedHorizonHead (10/12H x 19Q + ruin)
                v15_ho = v15_unified_horizon_head(h_out_n)
                quantiles = v15_ho.quantiles_log.to(device=dev, dtype=dt)
                if v15_active and v15_coupling._hook_active(
                    "compute_end_to_end_decision_head",
                    enabled=True,
                    context_enabled=getattr(v15_context, "enabled", None),
                ):
                    dec_out = v15_coupling.compute_end_to_end_decision_head(
                        h_out_n,
                        horizon_output=v15_ho,
                        horizon_idx=getattr(v15_context, "horizon_idx", None),
                        w_prev=getattr(v15_context, "w_prev", None),
                        adv_ctx=getattr(v15_context, "adv_ctx", None),
                        killswitch_signal=v15_ks_sig,
                        as_of_ts_ns=v15_ts_ns,
                        realized_returns=getattr(v15_context, "realized_returns", None),
                        factor_loadings=getattr(v15_context, "factor_loadings", None),
                        tradable_mask=getattr(v15_context, "tradable_mask", None),
                        market_ids=getattr(v15_context, "market_ids", None),
                        instrument_types=getattr(v15_context, "instrument_types", None),
                        fm8_partition_id=getattr(v15_context, "fm8_partition_id", None),
                        partition_gross_budgets=getattr(
                            v15_context, "partition_gross_budgets", None
                        ),
                        enabled=True,
                    )
                    v15_diag = dict(v15_diag or {})
                    v15_diag["decision"] = dec_out
            else:
                q_raw = F.linear(
                    h_out_n,
                    self.quantile_head.weight.to(device=dev, dtype=dt),
                    self.quantile_head.bias.to(device=dev, dtype=dt),
                ).view(n_assets, self.n_horizons, self.n_quantiles)
                if bool(getattr(self.config, "use_softplus_quantile_cumsum", False)):
                    # U-07: Strictly ordered softplus-cumsum quantiles (0 extra params, live grad on
                    # all Q!)
                    n_lo = self.n_quantiles // 2
                    n_hi = self.n_quantiles - 1 - n_lo
                    q_med = cal_pred + 0.05 * q_raw[..., 0]
                    d_lo = F.softplus(q_raw[..., 1 : 1 + n_lo]) * 0.02 + 1e-4
                    d_hi = F.softplus(q_raw[..., 1 + n_lo : 1 + n_lo + n_hi]) * 0.02 + 1e-4
                    parts_q: list[Tensor] = []
                    if n_lo > 0:
                        parts_q.append(q_med.unsqueeze(-1) - torch.cumsum(d_lo, dim=-1).flip(-1))
                    parts_q.append(q_med.unsqueeze(-1))
                    if n_hi > 0:
                        parts_q.append(q_med.unsqueeze(-1) + torch.cumsum(d_hi, dim=-1))
                    quantiles = torch.cat(parts_q, dim=-1)
                else:
                    quantiles = torch.cummax(cal_pred.unsqueeze(-1) + 0.25 * q_raw, dim=-1).values
            tb_logits = F.linear(
                h_out_n,
                self.tb_head.weight.to(device=dev, dtype=dt),
                self.tb_head.bias.to(device=dev, dtype=dt),
            ).view(n_assets, self.n_horizons, 3)
            turn_logits = F.linear(
                h_out_n,
                self.turn_head.weight.to(device=dev, dtype=dt),
                self.turn_head.bias.to(device=dev, dtype=dt),
            )
            log_vol = cl_out["log_sigma_noise"]
            epistemic_error = cl_out["sigma_noise"]

            # Strictly causal aux losses (targets NEVER touch predictions!)
            aux_base = (
                float(self.config.w_free_energy) * pc_out["free_energy_loss"]
                + float(self.config.w_holonic) * holo_diag["holonic_loss"].to(dtype=dt)
                + float(self.config.w_router_balance) * router_bal_loss
                + float(self.config.w_lcka) * loop_out["lcka_loss"]
                + float(self.config.w_ponder) * loop_out["ponder_kl"]
                + float(self.config.w_ortho) * loop_out["ortho_loss"]
                + float(self.config.w_scrc_calib) * scrc_out["scrc_calib_loss"]
                + cl_out["total_loss"]
            )
            use_targets = (
                self.training
                and isinstance(target_returns, Tensor)
                and int(target_returns.shape[0]) == n_assets
            )
            if use_targets and target_returns is not None:
                ds_out = self.f4_deep_supervision(step_latents, target_returns, valid_mask=wf)
                ds_loss = ds_out["loss"]
                omni_aux_loss = aux_base + float(self.config.w_deep_sup) * ds_loss
                if (
                    float(self.config.marginal_gain_weight) > 0.0
                    and int(self.config.max_loops) >= 2
                ):
                    l_stop = ds_out["per_asset_step_losses"].detach()
                    gain = F.relu(l_stop[:, :-1] - l_stop[:, 1:])
                    cont_tgt = torch.sigmoid((50.0 * (gain - 0.005)).clamp(-15.0, 15.0))
                    cont_prob = (1.0 - loop_out["halt_lambdas"]).clamp(1e-5, 1.0 - 1e-5)
                    mg_loss = (
                        F.binary_cross_entropy(cont_prob, cont_tgt, reduction="none").mean(
                            dim=-1, keepdim=True
                        )
                        * wf
                    ).sum() / wf.sum().clamp(min=1.0)
                    omni_aux_loss = (
                        omni_aux_loss + float(self.config.marginal_gain_weight) * mg_loss
                    )
            else:
                ds_out = self.f4_deep_supervision(step_latents, cal_pred.detach(), valid_mask=wf)
                ds_loss = ds_out["loss"]
                omni_aux_loss = aux_base + (0.05 * float(self.config.w_deep_sup)) * ds_loss

            interloop_aux = (
                float(self.config.w_lcka) * loop_out["lcka_loss"]
                + float(self.config.w_ponder) * loop_out["ponder_kl"]
                + float(self.config.w_ortho) * loop_out["ortho_loss"]
                + float(self.config.w_deep_sup) * ds_loss
            )

            st_next: dict[str, Tensor] = {
                "omni_last_k": pc_out["yaad_k"].detach(),
                "omni_last_h_tilde": h_gauge.detach(),
                "omni_last_pi": pi.detach(),
                "omni_last_valid": fin_row.detach(),
                "omni_last_attenuation": attenuation.detach(),
                "omni_last_pred": cal_pred.detach(),
            }
            mean_prec = (pi.mean(dim=-1) * wf.squeeze(-1)).sum() / wf.sum().clamp(min=1.0)

            out_dict: dict[str, Any] = {
                "alpha": cal_pred.to(dtype=orig_dt),
                "pred_return": cal_pred.to(dtype=orig_dt),
                "quantiles": quantiles.to(dtype=orig_dt),
                "tb_logits": tb_logits.to(dtype=orig_dt),
                "turn_logits": turn_logits.to(dtype=orig_dt),
                "log_vol": log_vol.to(dtype=orig_dt),
                "vol_pred": epistemic_error.clamp(1e-4, 5.0).to(dtype=orig_dt),
                "epistemic_error": epistemic_error.to(dtype=orig_dt),
                "final_hidden": h_clean_final.to(dtype=orig_dt),
                "h_b2_holo": h_b2_holo.to(dtype=orig_dt),
                "state": st_next,
                "omni_aux_loss": omni_aux_loss.to(dtype=orig_dt),
                "apex_aux_loss": omni_aux_loss.to(dtype=orig_dt),
                "interloop_aux_loss": interloop_aux.to(dtype=orig_dt),
                "apex_attenuation": attenuation.to(dtype=orig_dt),
                "apex_gross_exposure": gross_exposure.to(dtype=orig_dt),
                "apex_mean_precision": mean_prec.to(dtype=orig_dt),
                "apex_spectral_snr": sv_diag["spectral_snr"].to(dtype=orig_dt),
                "apex_mean_depth": loop_out["mean_depth"].to(dtype=orig_dt),
                "apex_lcka": loop_out["lcka"].to(dtype=orig_dt),
                "apex_noise_mu_point": cl_out["mu_point"].to(dtype=orig_dt),
                "apex_noise_rank_score": cl_out["rank_score"].to(dtype=orig_dt),
                "apex_noise_log_sigma": cl_out["log_sigma_noise"].to(dtype=orig_dt),
                "apex_noise_p_noise": cl_out["p_noise"].to(dtype=orig_dt),
                "apex_noise_ortho_loss": cl_out["ortho_loss"].to(dtype=orig_dt),
                "apex_noise_beta_nll_loss": cl_out["beta_nll_loss"].to(dtype=orig_dt),
                "omni_branch_weights": branch_weights.to(dtype=orig_dt),
                "omni_mem_scale_weights": mem_scale_w.to(dtype=orig_dt),
                "omni_router_weights": router_w.to(dtype=orig_dt),
                "omni_birkhoff_matrix": birkhoff_mat.to(dtype=orig_dt),
                "diagnostics": {
                    "omni_family": "MARS_TITAN_OMNI_5FAM_APEX",
                    "omni_market": self.market,
                    "omni_gross_floor": gf_diag,
                    "omni_gross_exposure": gross_exposure.to(dtype=orig_dt),
                    "omni_metric_cond": gauge_diag["metric_condition_proxy"].to(dtype=orig_dt),
                    "omni_r_universe": holo_diag["r_scale3_universe"].to(dtype=orig_dt),
                    "omni_liq_damp": liq_diag["liquidity_damp_factor"].to(dtype=orig_dt),
                },
            }
            if v15_diag is not None:
                out_dict["v15_coupling"] = v15_diag
            if v15_ho is not None:
                out_dict["v15_horizon_output"] = v15_ho
            if v15_active or v15_bridge_active or v15_unified_horizon_head is not None:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    attach_v15_strict_fp32_backward_guard,
                )

                for _gk in ("alpha", "pred_return", "quantiles", "final_hidden"):
                    _gv = out_dict.get(_gk)
                    if isinstance(_gv, Tensor) and _gv.is_floating_point() and _gv.requires_grad:
                        out_dict[_gk] = attach_v15_strict_fp32_backward_guard(_gv)
            return out_dict

    def forward_sequence(
        self,
        h_seq: Tensor,
        *,
        valid_mask_seq: Tensor | None = None,
        update_traces: bool = True,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        v15_unified_horizon_head: nn.Module | None = None,
        v15_factor_bridge: Any | None = None,
        v15_factors: Tensor | None = None,
        v15_factor_mask: Tensor | None = None,
    ) -> list[dict[str, Any]]:
        """Run exact sequential online forward over `[T, N, D]` (`0.00e+00` online==batch)."""
        t_len = int(h_seq.shape[0])
        has_v15 = (
            v15_coupling is not None
            or v15_context is not None
            or v15_unified_horizon_head is not None
            or v15_factor_bridge is not None
            or v15_factors is not None
            or v15_factor_mask is not None
        )
        if has_v15 and isinstance(v15_context, (list, tuple)) and len(v15_context) != t_len:
            raise ValueError(
                f"v15_context sequence length {len(v15_context)} != h_seq time length T={t_len}"
            )
        outs: list[dict[str, Any]] = []
        for t in range(t_len):
            vm_t = valid_mask_seq[t] if valid_mask_seq is not None else None
            if not has_v15:
                outs.append(
                    self.forward_latent(
                        h_seq[t],
                        valid_mask=vm_t,
                        update_traces=update_traces,
                    )
                )
            else:
                ctx_t = v15_context[t] if isinstance(v15_context, (list, tuple)) else v15_context
                fac_t = (
                    v15_factors[t]
                    if (
                        isinstance(v15_factors, Tensor)
                        and v15_factors.ndim == 3
                        and int(v15_factors.shape[0]) == t_len
                    )
                    else v15_factors
                )
                fmask_t = (
                    v15_factor_mask[t]
                    if (
                        isinstance(v15_factor_mask, Tensor)
                        and v15_factor_mask.ndim == 3
                        and int(v15_factor_mask.shape[0]) == t_len
                    )
                    else v15_factor_mask
                )
                outs.append(
                    self.forward_latent(
                        h_seq[t],
                        valid_mask=vm_t,
                        update_traces=update_traces,
                        v15_coupling=v15_coupling,
                        v15_context=ctx_t,
                        v15_unified_horizon_head=v15_unified_horizon_head,
                        v15_factor_bridge=v15_factor_bridge,
                        v15_factors=fac_t,
                        v15_factor_mask=fmask_t,
                    )
                )
        return outs

    def forward(
        self,
        batch: Mapping[str, Tensor] | Tensor,
        state: dict[str, object] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Canonical Stage-6 dict-batch forward (also accepts direct `[N, D]` latent tensor)."""
        _ = state, args
        if isinstance(batch, Tensor):
            return self.forward_latent(batch, **kwargs)
        if not isinstance(batch, Mapping):
            raise TypeError(f"Expected Mapping or Tensor, got {type(batch).__name__}")

        _vc = kwargs.get("v15_coupling")
        _vctx = kwargs.get("v15_context")
        _vuh = kwargs.get("v15_unified_horizon_head")
        _vfb = kwargs.get("v15_factor_bridge")
        _vf = kwargs.get("v15_factors")
        if _vc is not None or _vfb is not None or _vuh is not None:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                extract_v15_fm8_partition_ids,
                is_v15_coupling_active,
                is_v15_factor_bridge_active,
                with_v15_context_fm8,
            )

            _on = is_v15_coupling_active(_vc, _vctx)
            _br_on = is_v15_factor_bridge_active(_vfb, _vf)
            if _on or _br_on or _vuh is not None:
                assert_v15_strict_fp32_runtime(_vf, module=self, batch=batch)
            if _on or _br_on:
                _fm8 = extract_v15_fm8_partition_ids(_vctx, batch)
                if _fm8 is not None:
                    _vctx = with_v15_context_fm8(_vctx, _fm8)

        h_base, mod_lat, mod_mask, mod_miss, valid_row = self.mm_encoder(batch)
        target_returns = batch.get("target_returns")
        micro_noise_tgt = batch.get("micro_noise_target")
        adv_usd = batch.get("adv_usd")
        h_mask = batch.get("horizon_mask")
        return self.forward_latent(
            h_base,
            modality_latents=mod_lat,
            modality_mask=mod_mask,
            mod_miss=mod_miss,
            valid_mask=valid_row,
            target_returns=target_returns if isinstance(target_returns, Tensor) else None,
            micro_noise_target=micro_noise_tgt if isinstance(micro_noise_tgt, Tensor) else None,
            adv_usd=adv_usd if isinstance(adv_usd, Tensor) else None,
            horizon_mask=h_mask if isinstance(h_mask, Tensor) else None,
            update_traces=bool(kwargs.get("update_traces", True)),
            v15_coupling=_vc,
            v15_context=_vctx,
            v15_unified_horizon_head=_vuh,
            v15_factor_bridge=_vfb,
            v15_factors=_vf,
            v15_factor_mask=kwargs.get("v15_factor_mask"),
        )


def _crps_host_validation_allowed(q: Tensor) -> bool:
    """Pass-5 P2-1: eager host-side ValueError only on plain CPU (no dispatch mode, no compile).

    On CUDA, under ``torch.compile`` or under any ``TorchDispatchMode`` (e.g. the zero-sync
    guard) the monotonic/NaN check is enforced purely on-device by NaN-poisoning the CRPS output
    (``0`` host syncs, still fail-closed).
    """
    if q.device.type != "cpu" or torch.compiler.is_compiling():
        return False
    return int(torch._C._len_torch_dispatch_stack()) == 0


def exact_discrete_crps_oq_fp64(
    quantiles: Tensor,
    masses: Tensor,
    target: Tensor,
    *,
    sort_quantiles: bool = False,
    eps: float = 1e-12,
) -> Tensor:
    """Exact ``O(Q)`` discrete CRPS in ``FP64`` matching ``O(Q^2)`` Gneiting-Raftery to ``<1e-14``.

    Computes ``integral_{-inf}^{inf} (F(x) - 1[x >= y])^2 dx`` for a discrete law placing
    non-negative probability masses ``masses`` (normalized to sum to 1 along ``dim=-1``) at
    non-decreasing knots ``quantiles[..., 0] <= ... <= quantiles[..., Q-1]``.

    Args:
        quantiles: ``[..., Q]`` ordered quantile support points (strict FP32/FP64).
        masses: ``[..., Q]`` or ``[Q]`` non-negative probability weights.
        target: ``[...]`` realized scalar target (same leading shape as ``quantiles[..., 0]``).
        sort_quantiles: If ``True``, sort ``quantiles`` (and permute ``masses``) along ``dim=-1``.
        eps: Positive floor for normalizing ``masses``.

    Returns:
        ``[...]`` per-element exact CRPS tensor in ``FP64`` (differentiable w.r.t.
        both ``quantiles`` and ``masses``).
    """
    if (
        quantiles.dtype not in (torch.float32, torch.float64)
        or masses.dtype not in (torch.float32, torch.float64)
        or target.dtype not in (torch.float32, torch.float64)
    ):
        raise TypeError(
            "STRICT_FP32_POLICY_VIOLATION (#1934): exact_discrete_crps_oq_fp64 rejects "
            f"forbidden dtypes ({quantiles.dtype}, {masses.dtype}, {target.dtype})"
        )
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "STRICT_FP32_POLICY_VIOLATION (#1934): active autocast forbidden in "
            "exact_discrete_crps_oq_fp64"
        )
    if quantiles.ndim < 1 or quantiles.shape[-1] < 1:
        raise ValueError(f"quantiles must have shape [..., Q>=1]; got {tuple(quantiles.shape)}")
    with _no_autocast(quantiles.device):
        q = quantiles.to(dtype=torch.float64)
        m = masses.to(device=q.device, dtype=torch.float64).expand_as(q).clamp_min(0.0)
        y = target.to(device=q.device, dtype=torch.float64)
        if y.shape != q.shape[:-1]:
            raise ValueError(
                f"target shape {tuple(y.shape)} must match quantiles[..., 0] {tuple(q.shape[:-1])}"
            )
        mono_ok: Tensor | None = None
        if sort_quantiles and q.shape[-1] > 1:
            q, order = torch.sort(q, dim=-1)
            m = torch.gather(m, dim=-1, index=order)
        elif q.shape[-1] > 1:
            # `>=` is False on NaN, so NaN-masked inversions can never bypass the check.
            mono_ok = (q[..., 1:] >= q[..., :-1]).all(dim=-1)
            if _crps_host_validation_allowed(q) and not bool(mono_ok.all()):
                raise ValueError(
                    "exact_discrete_crps_oq_fp64 requires monotonically non-decreasing "
                    "(non-NaN) quantiles when sort_quantiles=False"
                )
        m_sum = m.sum(dim=-1, keepdim=True).clamp_min(float(eps))
        p = m / m_sum
        q_cnt = int(q.shape[-1])
        d_k = q - y.unsqueeze(-1)
        f_hi = torch.cumsum(p, dim=-1)
        f_lo = f_hi - p
        f_mid = f_lo + 0.5 * p
        if q_cnt > 1:
            # P1-2 / #2695 P1-4: O(Q) live tie-block midpoint propagation (NO .detach() on
            # f_lo/f_hi!) so BOTH dCRPS/dq AND dCRPS/dmasses match exact O(Q^2) Gneiting-Raftery
            # to <=1e-15 even on collapsed quantiles (e.g. q=[0]*5 => dCRPS/dm == [0]*5).
            q_det = q.detach()
            fl_cols: list[Tensor] = [f_lo[..., 0]]
            for k in range(1, q_cnt):
                fl_cols.append(
                    torch.where(q_det[..., k] == q_det[..., k - 1], fl_cols[-1], f_lo[..., k])
                )
            f_tie_lo = torch.stack(fl_cols, dim=-1)
            fh_cols: list[Tensor] = [f_hi[..., q_cnt - 1]]
            for k in range(q_cnt - 2, -1, -1):
                fh_cols.append(
                    torch.where(q_det[..., k] == q_det[..., k + 1], fh_cols[-1], f_hi[..., k])
                )
            fh_cols.reverse()
            f_tie_hi = torch.stack(fh_cols, dim=-1)
            eff_f = 0.5 * (f_tie_lo + f_tie_hi)
        else:
            eff_f = f_mid
        crps_oq = (p * (d_k.abs() - d_k * (2.0 * eff_f - 1.0))).sum(dim=-1)
        if mono_ok is not None:
            crps_oq = torch.where(mono_ok, crps_oq, crps_oq.new_full((), float("nan")))
        return crps_oq


def sqf_linear_crps_fp64(
    quantiles: Tensor,
    taus: Tensor,
    target: Tensor,
    *,
    sort_quantiles: bool = False,
) -> Tensor:
    """Exact ``O(Q)`` piecewise-linear spline quantile CRPS (U-07) in ``FP64``.

    Integrates ``(F(x) - 1[x >= y])^2`` analytically where ``F`` interpolates linearly
    between ``(quantiles[..., k], taus[..., k])`` on ``[q_0, q_{Q-1}]``, with ``F(x)=0``
    for ``x < q_0`` and ``F(x)=1`` for ``x > q_{Q-1}]``. Distributes tie-block knot
    subgradients symmetrically by trapezoidal spline mass so collapsed quantiles never starve.
    """
    if (
        quantiles.dtype not in (torch.float32, torch.float64)
        or taus.dtype not in (torch.float32, torch.float64)
        or target.dtype not in (torch.float32, torch.float64)
    ):
        raise TypeError(
            "STRICT_FP32_POLICY_VIOLATION (#1934): sqf_linear_crps_fp64 rejects "
            f"forbidden dtypes ({quantiles.dtype}, {taus.dtype}, {target.dtype})"
        )
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError(
            "STRICT_FP32_POLICY_VIOLATION (#1934): active autocast forbidden in "
            "sqf_linear_crps_fp64"
        )
    if quantiles.ndim < 1 or quantiles.shape[-1] < 1:
        raise ValueError(f"quantiles must have shape [..., Q>=1]; got {tuple(quantiles.shape)}")
    with _no_autocast(quantiles.device):
        q = quantiles.to(dtype=torch.float64)
        t = taus.to(device=q.device, dtype=torch.float64).expand_as(q).clamp(0.0, 1.0)
        y = target.to(device=q.device, dtype=torch.float64)
        if y.shape != q.shape[:-1]:
            raise ValueError(
                f"target shape {tuple(y.shape)} must match quantiles[..., 0] {tuple(q.shape[:-1])}"
            )
        sqf_mono_ok: Tensor | None = None
        if sort_quantiles and q.shape[-1] > 1:
            q, order = torch.sort(q, dim=-1)
            t = torch.gather(t, dim=-1, index=order)
        elif q.shape[-1] > 1:
            sqf_mono_ok = (q[..., 1:] >= q[..., :-1]).all(dim=-1)
            if _crps_host_validation_allowed(q) and not bool(sqf_mono_ok.all()):
                raise ValueError(
                    "sqf_linear_crps_fp64 requires monotonically non-decreasing "
                    "(non-NaN) quantiles when sort_quantiles=False"
                )
        q_cnt = int(q.shape[-1])
        if q_cnt == 1:
            return (q[..., 0] - y).clamp_min(0.0) + (y - q[..., -1]).clamp_min(0.0)
        # Trapezoidal spline knot weights (strictly positive floor 1e-6/Q, summing to 1)
        t_det = t.detach()
        m_cols: list[Tensor] = [t_det[..., 0] + 0.5 * (t_det[..., 1] - t_det[..., 0])]
        for k in range(1, q_cnt - 1):
            m_cols.append(0.5 * (t_det[..., k + 1] - t_det[..., k - 1]))
        m_cols.append((1.0 - t_det[..., -1]) + 0.5 * (t_det[..., -1] - t_det[..., -2]))
        m_trap = torch.stack(m_cols, dim=-1).clamp_min(1e-6 / float(q_cnt))
        m_trap = m_trap / m_trap.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        # Pool tied knots in O(Q) using m_trap so collapsed tie-blocks share boundary grads
        # with exact 0.0 forward diff and exact 0.0 grad diff on strictly increasing knots.
        q_det = q.detach()
        mq = m_trap * q
        sum_mq_l: list[Tensor] = [mq[..., 0]]
        sum_m_l: list[Tensor] = [m_trap[..., 0]]
        for k in range(1, q_cnt):
            same_p = q_det[..., k] == q_det[..., k - 1]
            sum_mq_l.append(torch.where(same_p, sum_mq_l[-1] + mq[..., k], mq[..., k]))
            sum_m_l.append(torch.where(same_p, sum_m_l[-1] + m_trap[..., k], m_trap[..., k]))
        tot_mq_cols: list[Tensor] = [sum_mq_l[-1]]
        tot_m_cols: list[Tensor] = [sum_m_l[-1]]
        for k in range(q_cnt - 2, -1, -1):
            same_n = q_det[..., k] == q_det[..., k + 1]
            tot_mq_cols.append(torch.where(same_n, tot_mq_cols[-1], sum_mq_l[k]))
            tot_m_cols.append(torch.where(same_n, tot_m_cols[-1], sum_m_l[k]))
        tot_mq_cols.reverse()
        tot_m_cols.reverse()
        q_eff = torch.stack(tot_mq_cols, dim=-1) / torch.stack(tot_m_cols, dim=-1).clamp_min(1e-30)

        tail_left = (q_eff[..., 0] - y).clamp_min(0.0)
        tail_right = (y - q_eff[..., -1]).clamp_min(0.0)
        q0 = q_eff[..., :-1]
        q1 = q_eff[..., 1:]
        t0 = t[..., :-1]
        t1 = t[..., 1:]
        dq = (q1 - q0).clamp_min(0.0)
        y_exp = y.unsqueeze(-1)
        y_c = torch.minimum(torch.maximum(y_exp, q0), q1)
        l1 = (y_c - q0).clamp_min(0.0)
        l2 = (q1 - y_c).clamp_min(0.0)
        pos = dq > 0.0
        u = torch.where(pos, l1 / dq.clamp_min(1e-30), torch.zeros_like(dq)).clamp(0.0, 1.0)
        ty = t0 + u * (t1 - t0)
        gy = ty - 1.0
        g1 = t1 - 1.0
        int_left = (l1 / 3.0) * (t0 * t0 + t0 * ty + ty * ty)
        int_right = (l2 / 3.0) * (gy * gy + gy * g1 + g1 * g1)
        crps_sqf = tail_left + (int_left + int_right).sum(dim=-1) + tail_right
        if sqf_mono_ok is not None:
            crps_sqf = torch.where(sqf_mono_ok, crps_sqf, crps_sqf.new_full((), float("nan")))
        return crps_sqf


def build_omni_5family_apex(
    *,
    market: Literal["US", "CN", "CRYPTO"] = "US",
    hidden_dim: int = 128,
    n_horizons: int = 6,
    n_quantiles: int = 9,
    seed: int | None = None,
    **kwargs: Any,
) -> MarsTitanOmni5FamilyApex:
    """Construct `MARS_TITAN_OMNI_5FAM_APEX` with deterministic optional seeding."""
    cfg_fields = {f for f in Omni5FamilyConfig.__dataclass_fields__}
    filtered = {k: v for k, v in kwargs.items() if k in cfg_fields}
    cfg = Omni5FamilyConfig(
        hidden_dim=int(hidden_dim),
        n_horizons=int(n_horizons),
        n_quantiles=int(n_quantiles),
        market=market,
        **filtered,
    )
    ctx = torch.random.fork_rng(devices=[]) if seed is not None else contextlib.nullcontext()
    with ctx:
        if seed is not None:
            torch.manual_seed(int(seed))
        model = MarsTitanOmni5FamilyApex(cfg)
    return model
